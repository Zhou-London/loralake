import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from rich.text import Text

from ..core.buckets import BucketPlan
from ..core.config import Config
from ..core.console import console, hint, info, kv_table, ok, section, status, warn
from ..core.dataset import available_records, require_dataset
from ..core.errors import CommandError, ExitCode
from ..preprocess.passes.action import format_action_display, migrate_legacy_curation
from ..preprocess.passes.aesthetic import QualityTags
from ..preprocess.pipeline import DatasetState, PassRuntime, PassTrace, Selection, trace_passes
from ..preprocess.state import Curation, SelectOptions
from ..preprocess.strategies.anima import (
    AnimaCaptionOptions,
    anima_compile_passes,
    anima_curation_passes,
    materialize_anima_view,
    run_anima_curation,
)
from ..presets import Preset
from ..train import diffpipe
from .runtime import PassProgressTracker, build_pass_runtime

VIEW_NAME = "anima"


def training_view_dir(dataset_dir: Path, config: Config) -> Path:
    return config.derived_dir / dataset_dir.name / VIEW_NAME


def _print_selection(dataset_dir: Path, available: int, selection: Selection) -> None:
    cropped_count = sum(record.is_crop for record in selection.records)
    crop_suffix = f" (incl. {cropped_count:,} crop(s))" if cropped_count else ""
    rows: list[tuple[str, str]] = [
        ("dataset", f"{dataset_dir} ({len(selection.records):,} / {available:,} kept{crop_suffix})"),
    ]
    if selection.excluded_count:
        details = ", ".join(f"{detail} {count:,}" for detail, count in selection.excluded_by_detail.most_common())
        suffix = f" ({details})" if details else ""
        rows.append(("excluded", f"{selection.excluded_count:,}{suffix}"))
    if selection.edited_count:
        rows.append(("edited", f"{selection.edited_count:,} (tags / quality / white-bg)"))
    if selection.dedup is not None and (selection.dedup.auto_dropped or selection.dedup.auto_resolved_kept):
        dedup_parts: list[str] = []
        if selection.dedup.auto_dropped:
            dedup_parts.append(f"{len(selection.dedup.auto_dropped):,} exact duplicate(s) auto-dropped")
        if selection.dedup.auto_resolved_kept:
            dedup_parts.append(f"{len(selection.dedup.auto_resolved_kept):,} visual variant(s) auto-resolved")
        rows.append(("dedup", " · ".join(dedup_parts)))
    kv_table(rows)
    if selection.images_without_predicted_tags:
        warn(f"{selection.images_without_predicted_tags:,} image(s) missing predicted tags "
             f"(run 'llk --review {dataset_dir.name}')")
    if selection.images_without_quality_score:
        warn(f"{selection.images_without_quality_score:,} image(s) missing aesthetic scores "
             f"(run 'llk --review {dataset_dir.name}')")
    if selection.dedup is not None and (pending := selection.dedup.pending):
        images = sum(len(group.keys) for group in pending)
        warn(f"{len(pending):,} pending duplicate group(s) ({images:,} images, kept until reviewed: "
             f"'llk --review {dataset_dir.name}')")


def what_does_not_fill_a_batch(buckets: BucketPlan) -> str | None:
    if not buckets.dropped:
        return None
    if buckets.uses_of_each_image_in_an_epoch == 1:
        return f"{buckets.dropped:,} image(s) dropped (partial batch)"
    return f"{buckets.dropped:,} sample(s)/epoch dropped (partial batch)"


def with_options_of_the_last_review(dataset_dir: Path, preset: Preset) -> Preset:
    curation = Curation.load(dataset_dir)
    if (buckets := curation.bucket_options) is not None:
        ds = preset.train.dataset
        updated_ds = replace(ds, max_buckets=buckets.max_buckets, min_bucket_size=buckets.min_bucket_size,
                             ar_buckets=buckets.ar_buckets)
        if updated_ds != ds:
            warn(f"using bucket settings saved by --review (preset bucket fields ignored; "
                 f"update via 'llk --review {dataset_dir.name}')")
            preset = replace(preset, train=replace(preset.train, dataset=updated_ds))
    return preset


@contextmanager
def _curation_runtime(
    config: Config | None,
    white_bg_loss_weight: float,
    *,
    compute_missing: bool,
) -> Iterator[PassRuntime]:
    if config is not None and compute_missing:
        tracker = PassProgressTracker()
        try:
            yield build_pass_runtime(config, white_bg_loss_weight, compute_missing=True, tracker=tracker)
        finally:
            tracker.close()
        return
    runtime = (
        build_pass_runtime(config, white_bg_loss_weight, compute_missing=False)
        if config is not None
        else PassRuntime(white_bg_loss_weight=white_bg_loss_weight)
    )
    with status("curating dataset..."):
        yield runtime


def curate_dataset(
    dataset_dir: Path,
    options: SelectOptions,
    caption_options: AnimaCaptionOptions | None = None,
    *,
    quality_tags: QualityTags | None = None,
    white_bg_loss_weight: float = 1.0,
    config: Config | None = None,
) -> tuple[DatasetState, Selection]:
    available = available_records(dataset_dir)
    with _curation_runtime(config, white_bg_loss_weight, compute_missing=options.needs_headless_compute) as runtime:
        state = run_anima_curation(
            dataset_dir,
            available,
            options,
            caption_options,
            quality_tags=quality_tags,
            white_bg_loss_weight=white_bg_loss_weight,
            runtime=runtime,
        )
        selection = state.to_selection()
    _print_selection(dataset_dir, len(available), selection)
    if not selection.records:
        raise CommandError("no available images")
    return state, selection


def select_images(dataset_dir: Path, options: SelectOptions,
                  quality_tags: QualityTags | None = None,
                  caption_options: AnimaCaptionOptions | None = None,
                  white_bg_loss_weight: float = 1.0) -> Selection:
    _, selection = curate_dataset(
        dataset_dir,
        options,
        caption_options,
        quality_tags=quality_tags,
        white_bg_loss_weight=white_bg_loss_weight,
    )
    return selection


def _format_pass_trace_for_key(trace: PassTrace, key: str) -> str | None:
    before_record = next((record for record in trace.before.records if record.key == key), None)
    after_record = next((record for record in trace.after.records if record.key == key), None)
    before_tags = before_record.all_tags if before_record is not None else set()
    after_tags = after_record.all_tags if after_record is not None else set()
    added = sorted(after_tags - before_tags)
    removed = sorted(before_tags - after_tags)
    parts: list[str] = []
    if before_record is None and after_record is not None and after_record.is_crop:
        parts.append(f"cropped({after_record.width}x{after_record.height})")
    elif (
        before_record is not None
        and after_record is not None
        and after_record.crop_box != before_record.crop_box
        and after_record.crop_box is not None
    ):
        parts.append(f"logo_cropped({after_record.width}x{after_record.height})")
    if removed:
        parts.append("-" + ", -".join(removed))
    if added:
        parts.append("+" + ", +".join(added))

    before_excluded = key in trace.before.excluded_keys
    after_excluded = key in trace.after.excluded_keys
    if after_excluded != before_excluded:
        parts.append("excluded" if after_excluded else "kept")

    before_quality = trace.before.quality_raw_by_key.get(key)
    after_quality = trace.after.quality_raw_by_key.get(key)
    if after_quality != before_quality:
        parts.append(f"quality=[{after_quality or 'none'}]")

    before_cleaned = trace.before.cleaned_image_paths.get(key)
    after_cleaned = trace.after.cleaned_image_paths.get(key)
    if after_cleaned != before_cleaned and after_cleaned is not None:
        parts.append("logo_inpainted")

    before_logo_mask = trace.before.logo_mask_paths.get(key)
    after_logo_mask = trace.after.logo_mask_paths.get(key)
    before_mask = trace.before.mask_paths.get(key)
    after_mask = trace.after.mask_paths.get(key)
    if after_logo_mask != before_logo_mask and after_logo_mask is not None:
        parts.append("logo_mask=on")
    elif after_mask != before_mask:
        prefix = "mask" if trace.name in ("logo_clean", "subject_crop") else "white_bg"
        parts.append(f"{prefix}={'on' if after_mask is not None else 'off'}")

    before_sample = trace.before.compiled.get(key)
    after_sample = trace.after.compiled.get(key)
    if after_sample is not None and after_sample != before_sample:
        if before_sample is None or after_sample.fixed != before_sample.fixed:
            parts.append(f"fixed({len(after_sample.fixed)})=[{', '.join(after_sample.fixed)}]")
        if before_sample is None or after_sample.shufflable != before_sample.shufflable:
            parts.append(f"shufflable={len(after_sample.shufflable)}")
        if after_sample.protected_tags and (before_sample is None or after_sample.protected_tags != before_sample.protected_tags):
            parts.append(f"protected({len(after_sample.protected_tags)})=[{', '.join(after_sample.protected_tags)}]")
    return f"  [{trace.name}] {'; '.join(parts)}" if parts else None


def preprocess(dataset: str, preset: Preset, preview_count: int, output: Path | None, config: Config,
               trace: bool = False) -> ExitCode:
    dataset_dir = require_dataset(dataset, config.dataset_dir)
    preset = with_options_of_the_last_review(dataset_dir, preset)
    available = available_records(dataset_dir)
    curation = migrate_legacy_curation(Curation.load(dataset_dir), available)
    quality_tags = QualityTags.of(
        dataset_dir, preset.caption.quality_tags, preset.caption.include_quality,
        thresholds=preset.caption.quality_thresholds,
    )
    white_bg_loss_weight = preset.train.dataset.white_bg_loss_weight
    initial = DatasetState.from_records(dataset_dir, available, curation, preset.select)
    passes = (
        *anima_curation_passes(
            preset.select, preset.caption, curation=curation, raw_records=available,
            quality_tags=quality_tags,
            white_bg_loss_weight=white_bg_loss_weight,
        ),
        *anima_compile_passes(preset.caption),
    )
    with _curation_runtime(config, white_bg_loss_weight, compute_missing=preset.select.needs_headless_compute) as runtime:
        final_state, traces = trace_passes(initial, passes, runtime)
    selection = final_state.to_selection()
    _print_selection(dataset_dir, len(available), selection)
    if trace and final_state.action_outcomes:
        section("Actions")
        for outcome in final_state.action_outcomes:
            tag = "preset" if outcome.source == "preset" else "review"
            console.print(f"  [dim]{tag:<6}[/] {format_action_display(outcome.command)}  [dim]({outcome.summary})[/]")
    if not selection.records:
        raise CommandError("no available images")

    console.print()
    for record in random.sample(selection.records, min(preview_count, len(selection.records))):
        sample = final_state.compiled[record.key]
        label = f"{record.key} ({record.width}x{record.height} crop)" if record.is_crop else record.file
        console.print(Text(label, style="bold"))
        console.print(Text(sample.caption_text))
        if trace:
            for step in traces:
                if line := _format_pass_trace_for_key(step, record.key):
                    console.print(Text(line, style="dim"))
        console.print()
    if missing_year := sum(record.year is None for record in selection.records):
        warn(f"{missing_year:,} image(s) missing publish date (year tag omitted)")

    if output is None:
        view_dir = training_view_dir(dataset_dir, config)
        hint(f"preview only; materialize view with: llk -p {dataset} --output {view_dir}")
        return ExitCode.OK
    with status("materializing training view..."), diffpipe.exclusive_view_access(output) as acquired:
        if not acquired:
            raise CommandError(f"{output} is locked by an active training run")
        summary = materialize_anima_view(
            dataset_dir, selection.records, output, preset.caption,
            quality_tags=quality_tags,
            white_bg_loss_weight=white_bg_loss_weight,
            state=final_state,
        )
    ok(f"view written -> {summary.path}")
    info(f"{summary.images:,} images ({summary.linked:,} linked, {summary.copied:,} copied), "
         f"{summary.captions_written:,} captions written, {summary.removed:,} stale removed")
    return ExitCode.OK
