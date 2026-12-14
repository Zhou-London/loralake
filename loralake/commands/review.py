from dataclasses import replace
from pathlib import Path

from ..core.config import Config
from ..core.console import console, hint, kv_table, ok
from ..core.dataset import available_records, require_dataset
from ..core.errors import CommandError, ExitCode
from ..preprocess.passes.action import migrate_legacy_curation
from ..preprocess.passes.dedup import DedupPass, RelatedPairs, find_related_pairs
from ..preprocess.pipeline import DatasetPass, DatasetState, run_passes
from ..preprocess.review import ReviewSession, bind_to_first_free_port
from ..preprocess.state import DEDUP_AUTO, REVIEW_FILE, BucketOptions, Curation, DedupMode, SelectOptions
from ..preprocess.strategies.anima import (
    anima_action_passes,
    anima_compile_passes,
    anima_post_dedup_passes,
    anima_signal_passes,
)
from ..presets import Preset
from .preprocess import what_does_not_fill_a_batch
from .runtime import PassProgressTracker, build_pass_runtime

THUMBNAIL_DIR = ".thumbs"


def _on_or_off(on: bool) -> str:
    return "on" if on else "off"


def _dedup_label(mode: DedupMode) -> str:
    return DEDUP_AUTO if mode == DEDUP_AUTO else _on_or_off(bool(mode))


def _pipeline_summary(options: SelectOptions, include_quality: bool, white_bg_loss_weight: float) -> str:
    return (
        f"{len(options.actions)} preset action(s) · dedup {_dedup_label(options.dedup)} · "
        f"tagger {_on_or_off(options.add_missing_tags)} · aesthetic {_on_or_off(include_quality)} · "
        f"white-bg {white_bg_loss_weight:g} · logo-clean {options.logo_clean} · "
        f"subject-crop {_on_or_off(options.subject_crop)}"
    )


def _bucket_summary(session: ReviewSession) -> str:
    buckets = session.buckets
    not_filling = what_does_not_fill_a_batch(buckets)
    dropped = f"[yellow]{not_filling}[/]" if not_filling else "no drops"
    return (
        f"batch {buckets.batch_size} · {buckets.uses_of_each_image_in_an_epoch}x/epoch · "
        f"{len(buckets.aspect_ratios)} ARs · {dropped}"
    )


def _start_session(dataset_dir: Path, preset: Preset, config: Config) -> ReviewSession:
    options, settings = preset.select, preset.train
    records = available_records(dataset_dir)
    curation = Curation.load(dataset_dir)
    tracker = PassProgressTracker()
    runtime = build_pass_runtime(
        config,
        settings.dataset.white_bg_loss_weight,
        compute_missing=True,
        tracker=tracker,
    )
    related_pairs: RelatedPairs | None = None
    post_dedup_passes = anima_post_dedup_passes(options)
    try:
        initial = DatasetState.from_records(dataset_dir, records, curation, options)
        base_state = run_passes(
            initial,
            anima_signal_passes(
                options, preset.caption,
                white_bg_loss_weight=settings.dataset.white_bg_loss_weight,
            ),
            runtime,
        )
        if options.dedup:
            pre_dedup = DedupPass(mode=True).run(base_state, runtime)
            base_state = replace(base_state, raw_records=pre_dedup.raw_records, records=pre_dedup.records)
            related_pairs = find_related_pairs(dataset_dir, list(base_state.records))
        if post_dedup_passes:
            migrated = migrate_legacy_curation(curation, records)
            preview_passes: list[DatasetPass] = list(anima_action_passes(options.actions, migrated.actions))
            if options.dedup:
                preview_passes.append(DedupPass(mode=options.dedup, related=related_pairs))
            preview_seed = run_passes(
                replace(base_state, curation=migrated),
                preview_passes,
                replace(runtime, compute_missing=False),
            )
            run_passes(preview_seed, post_dedup_passes, runtime)
    finally:
        tracker.close()

    default_buckets = BucketOptions(
        max_buckets=settings.dataset.max_buckets,
        min_bucket_size=settings.dataset.min_bucket_size,
        ar_buckets=settings.dataset.ar_buckets,
    )
    session = ReviewSession(
        base_state,
        config.derived_dir / dataset_dir.name / THUMBNAIL_DIR,
        settings.batch_size,
        settings.repeats.uses_of_each_image,
        settings.dataset.resolutions,
        post_dedup_passes=post_dedup_passes,
        compile_passes=anima_compile_passes(preset.caption),
        related_pairs=related_pairs,
        default_buckets=default_buckets,
        runtime=runtime,
    )
    rows: list[tuple[str, str]] = [
        ("pipeline", _pipeline_summary(options, preset.caption.include_quality, settings.dataset.white_bg_loss_weight)),
        ("dataset", f"{dataset_dir} ({len(session.state.active_records):,} active, "
                    f"{session.kept_count:,} kept, {session.excluded_count:,} excluded)"),
    ]
    if (dedup := session.state.dedup) is not None:
        rows.append(("dedup", f"{len(dedup.auto_dropped):,} auto-dropped · "
                              f"{len(dedup.groups):,} groups ({len(dedup.pending):,} pending)"))
    rows.append(("buckets", _bucket_summary(session)))
    kv_table(rows)
    return session


def review(dataset: str, preset: Preset, port: int, config: Config) -> ExitCode:
    dataset_dir = require_dataset(dataset, config.dataset_dir)
    if not available_records(dataset_dir):
        raise CommandError("no available images")
    session = _start_session(dataset_dir, preset, config)
    try:
        server = bind_to_first_free_port(port, session)
    except OSError as e:
        raise CommandError(f"failed to start review server: {e}") from e

    ok(f"review UI -> [bold]http://localhost:{server.port}/[/]")
    hint(f"changes save live to {dataset_dir / REVIEW_FILE}; press Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    edited_count = sum(session.state.is_edited(record.key) for record in session.state.active_records)
    console.print()
    kv_table([
        ("summary", f"{session.kept_count:,} kept · {session.excluded_count:,} excluded · "
                    f"{edited_count:,} edited · {len(session.curation.actions)} actions · "
                    f"{len(session.unsettled_groups):,} pending dedup"),
        ("buckets", _bucket_summary(session)),
    ])
    return ExitCode.OK
