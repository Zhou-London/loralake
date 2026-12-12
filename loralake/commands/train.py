from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from ..core.buckets import BucketPlan, record_aspect_ratio
from ..core.config import Config
from ..core.console import confirm_or_cancel, info, kv_table, ok, status, warn
from ..core.dataset import METADATA_FILE, dataset_name, find_dataset, require_dataset
from ..core.errors import CommandError, ExitCode
from ..core.files import human_size
from ..manifest import read_manifest, write_manifest
from ..preprocess.passes.aesthetic import QualityTags
from ..preprocess.pipeline import DatasetState, Selection
from ..preprocess.strategies.anima import AnimaCaptionPass, materialize_anima_view
from ..presets import Preset, PresetOverrides
from ..train import diffpipe, preview
from ..train.layout import MANIFEST_FILE, RunLayout
from ..train.metrics import METRICS
from ..train.models import AnimaModels, locate_anima_models
from ..train.preview import Previewer
from ..train.session import print_loras, run_session
from ..train.settings import (DEFAULT_LR_SCHEDULER, SettingsError, check_settings, dataset_config,
                              plan_dataset_buckets, to_toml, training_config)
from ..transfer.auto_upload import AutoUploader
from ..visual.settings import VisualSettingsError, check_visual_settings
from .preprocess import (curate_dataset, training_view_dir, what_does_not_fill_a_batch,
                         with_options_of_the_last_review)

UNKNOWN_IMAGE_COUNT = "?"


@dataclass(frozen=True)
class TrainingJob:
    layout: RunLayout
    dataset_dir: Path
    preset: Preset
    state: DatasetState
    selection: Selection
    buckets: BucketPlan
    models: AnimaModels
    uploader: AutoUploader | None
    previewer: Previewer | None

    def print_plan(self) -> None:
        settings, buckets = self.preset.train, self.buckets
        epochs = settings.max_steps / buckets.steps_per_epoch
        batch_detail = (f" ({settings.micro_batch_size_per_gpu}x{settings.gradient_accumulation_steps})"
                        if settings.gradient_accumulation_steps > 1 else "")
        repeats = settings.repeats
        if not settings.model.cache_text_embeddings:
            online_parts = ["online text enc"]
            if settings.dataset.shuffle_tags:
                online_parts.append("prefix-safe shuffle")
            if settings.dataset.tag_dropout > 0:
                online_parts.append(f"tag dropout {settings.dataset.tag_dropout:.0%}")
            caption_mode = ", " + ", ".join(online_parts)
        elif repeats.cache_shuffle_num:
            caption_mode = f", {repeats.cache_shuffle_num} cached shuffles"
        else:
            caption_mode = ""
        resolutions = settings.dataset.resolutions
        in_each_resolution = f", {len(resolutions)} resolutions" if len(resolutions) > 1 else ""
        warmup = f", warmup {settings.warmup_steps:,}" if settings.warmup_steps else ""
        schedule = f", {settings.lr_scheduler}" if settings.lr_scheduler != DEFAULT_LR_SCHEDULER else ""
        ema = f", ema {settings.ema_decay:g}" if settings.ema_decay > 0 else ""
        excluded = (f", excl {', '.join(settings.adapter.exclude_modules)}"
                    if settings.adapter.exclude_modules else "")
        learning_rate = (f"auto lr (d_coef {settings.optimizer.d_coef:g})"
                         if settings.optimizer.estimates_step_size else f"lr {settings.optimizer.lr:g}")
        shift_text = "flux shift" if settings.model.flux_shift else f"shift {settings.model.shift:g}"
        huber_text = f", huber d={settings.huber_delta:g}" if settings.huber_delta > 0 else ""
        if isinstance(settings.activation_checkpointing, str):
            ckpt_label = f", {settings.activation_checkpointing} ckpt"
        elif settings.activation_checkpointing:
            ckpt_label = ", ckpt"
        else:
            ckpt_label = ""
        if ckpt_label and settings.activation_checkpoint_interval > 1:
            ckpt_label += f" (every {settings.activation_checkpoint_interval})"
        compile_label = (", compile" if settings.compile_dynamic else ", static compile") if settings.compile else ""
        fp8_label = ", fp8 matmul" if settings.model.fp8_matmul else ""

        rows: list[tuple[str, str]] = [
            ("images", f"{len(self.selection.records):,}"),
            ("trigger", self.preset.caption.trigger or "[dim]none[/]"),
            ("steps", f"{settings.max_steps:,} x batch {settings.batch_size}{batch_detail} "
                      f"(~{epochs * buckets.uses_of_each_image_in_an_epoch:.1f} views/img, "
                      f"~{epochs:.1f} epochs @ {buckets.steps_per_epoch:,} steps/ep)"),
            ("repeats", f"{buckets.uses_of_each_image_in_an_epoch}x/epoch "
                        f"(num_repeats {repeats.num_repeats}{caption_mode}{in_each_resolution})"),
            ("buckets", f"{len(buckets.aspect_ratios)} ARs · "
                        f"{what_does_not_fill_a_batch(buckets) or 'no drops'} · mean crop {buckets.mean_crop:.1%}"),
            ("lora", f"rank {settings.adapter.rank}{excluded}, {learning_rate}{warmup}{schedule}{ema}, "
                     f"{settings.optimizer.type}, {settings.adapter.dtype}"),
            ("resolution", ", ".join(map(str, resolutions)) + f", {shift_text}{huber_text}"
                           + ckpt_label + compile_label + fp8_label),
            ("attention", settings.attention_backend),
            ("save", f"every {settings.save_every_n_steps:,} steps (lora + state)"),
            ("model", self.models.dit.name),
            ("output", str(self.layout.root)),
        ]
        if self.previewer is not None:
            width, height = self.previewer.size
            from_step = f" from step {settings.sample_start_step:,}" if settings.sample_start_step else ""
            with_baseline = " + baseline" if settings.renders_baseline_previews else ""
            rows.append(("previews", f"{settings.sample_count} per save{from_step}{with_baseline} ({width}x{height}, "
                                     f"{settings.sample_steps} steps, cfg {settings.sample_cfg:g}) -> samples/"))
        elif settings.sample_count > 0:
            rows.append(("previews", f"[dim]skipped (from step {settings.sample_start_step:,} > {settings.max_steps:,})[/]"))
        if self.uploader is not None:
            rows.append(("upload", f"auto -> {self.uploader.url}"))
        kv_table(rows)
        if buckets.dropped and buckets.uses_of_each_image_in_an_epoch == 1:
            warn(f"{buckets.dropped:,} image(s) cannot fill a batch and will be unused; "
                 f"adjust in 'llk --review {self.dataset_dir.name}' or set dataset.num_repeats: auto")
        elif buckets.dropped:
            warn("dataset.num_repeats is not a multiple of batch size; "
                 "partial buckets will be truncated (set dataset.num_repeats: auto to avoid)")
        if small := buckets.buckets_smaller_than_a_batch:
            info(f"{small} bucket(s) smaller than batch size (images will repeat within a batch)")

    def _write_view_and_configs(self, view_dir: Path) -> None:
        with status("materializing training view..."):
            view = materialize_anima_view(
                self.dataset_dir, self.selection.records, view_dir, self.preset.caption,
                white_bg_loss_weight=self.preset.train.dataset.white_bg_loss_weight,
                state=self.state,
            )
        info(f"view: {view.path} ({view.captions_written:,} captions written)")

        layout, settings = self.layout, self.preset.train
        layout.checkpoints.mkdir(parents=True, exist_ok=True)
        layout.dataset_config.write_text(dataset_config(view.path, settings, self.buckets), encoding="utf-8")
        layout.train_config.write_text(
            to_toml(training_config(self.models, settings, self.buckets, layout.dataset_config, layout.checkpoints)),
            encoding="utf-8")

    def _run_with_locked_view(self, view_dir: Path, resume_from: diffpipe.TrainingState | None) -> int | None:
        with diffpipe.prepare_and_hold_view(view_dir, lambda: self._write_view_and_configs(view_dir),
                                            self.buckets) as removed:
            if removed is None:
                return None
            if removed.directories:
                info(f"cleaned stale encoding cache: {human_size(removed.size)}")
            return run_session(self.layout, self.preset.train, self.preset.visual, self.buckets, resume_from,
                               self.uploader, self.previewer)

    def run(self, config: Config, resume_from: diffpipe.TrainingState | None) -> int:
        shared_view = training_view_dir(self.dataset_dir, config)
        if not (resume_from is not None and self.layout.isolated_view.is_dir()):
            exit_code = self._run_with_locked_view(shared_view, resume_from)
            if exit_code is not None:
                return exit_code
            info(f"{shared_view} is in use; using isolated view {self.layout.isolated_view}")
        exit_code = self._run_with_locked_view(self.layout.isolated_view, resume_from)
        if exit_code is None:
            raise CommandError(f"training view {self.layout.isolated_view} is locked by another process")
        return exit_code


def _locate_models(config: Config) -> AnimaModels:
    diffpipe.ensure_installed()
    return locate_anima_models(config)


def _select_and_bucket(dataset_dir: Path, preset: Preset, config: Config) -> tuple[DatasetState, Selection, BucketPlan]:
    quality_tags = QualityTags.of(
        dataset_dir, preset.caption.quality_tags, preset.caption.include_quality,
        thresholds=preset.caption.quality_thresholds,
    )
    state, selection = curate_dataset(
        dataset_dir,
        preset.select,
        preset.caption,
        quality_tags=quality_tags,
        white_bg_loss_weight=preset.train.dataset.white_bg_loss_weight,
        config=config,
    )
    buckets = plan_dataset_buckets((record_aspect_ratio(dataset_dir, record) for record in selection.records),
                                   preset.train)
    if buckets.steps_per_epoch == 0:
        raise CommandError(f"fewer images than batch size {preset.train.batch_size}; "
                           "reduce micro_batch_size_per_gpu in preset")
    return state, selection, buckets


def _previewer(layout: RunLayout, preset: Preset, state: DatasetState, selection: Selection, buckets: BucketPlan,
               models: AnimaModels, uploader: AutoUploader | None) -> Previewer:
    preview.ensure_installed()
    settings = preset.train
    without_image_quality = replace(preset.caption, include_quality=False)
    compiled_state = AnimaCaptionPass(without_image_quality).run(state)
    captions = [compiled_state.compiled[record.key].caption_text for record in selection.records]
    return Previewer(layout, models, settings, preview.preview_size(buckets),
                     preview.pick_prompts(settings, captions), on_rendered=uploader.request if uploader else None)


def _job(layout: RunLayout, dataset_dir: Path, preset: Preset, state: DatasetState, selection: Selection,
         buckets: BucketPlan, models: AnimaModels, config: Config) -> TrainingJob:
    uploader = AutoUploader.connect(config, layout.root) if preset.train.auto_upload else None
    previewer = (_previewer(layout, preset, state, selection, buckets, models, uploader)
                 if preset.train.renders_previews else None)
    return TrainingJob(layout, dataset_dir, preset, state, selection, buckets, models, uploader, previewer)


def _check_settings(preset: Preset) -> None:
    try:
        check_settings(preset.train)
    except SettingsError as e:
        raise CommandError(f"invalid training settings: {e}") from e
    try:
        check_visual_settings(preset.visual, METRICS)
    except VisualSettingsError as e:
        raise CommandError(f"invalid visual settings: {e}") from e


def train(dataset: str, preset: Preset, name: str | None, assume_yes: bool, config: Config) -> int:
    _check_settings(preset)
    models = _locate_models(config)
    dataset_dir = require_dataset(dataset, config.dataset_dir)

    run_name = dataset_name(name or f"{dataset_dir.name}_{datetime.now():%Y%m%d-%H%M}")
    layout = RunLayout(config.output_dir / run_name)
    if layout.root.exists():
        raise CommandError(f"output directory already exists: {layout.root}",
                           hint=f"pass --name <name>, or resume with 'llk -r {layout.name}'")
    preset = with_options_of_the_last_review(dataset_dir, preset)
    state, selection, buckets = _select_and_bucket(dataset_dir, preset, config)
    job = _job(layout, dataset_dir, preset, state, selection, buckets, models, config)
    job.print_plan()
    confirm_or_cancel("Start training?", assume_yes)

    layout.root.mkdir(parents=True)
    write_manifest(layout, dataset_dir, len(selection.records), preset, buckets, models)
    return job.run(config, resume_from=None)


def _find_run(run: str, output_dir: Path) -> RunLayout | None:
    candidates = [Path(run), output_dir / run, output_dir / dataset_name(run)]
    layouts = map(RunLayout, candidates)
    return next((layout for layout in layouts if layout.manifest.is_file()), None)


def _dataset_of_recorded_run(recorded_dataset: Path, config: Config) -> Path:
    if (recorded_dataset / METADATA_FILE).exists():
        return recorded_dataset
    moved_with_the_data_root = find_dataset(recorded_dataset.name, config.dataset_dir)
    if moved_with_the_data_root is None:
        raise CommandError(f"dataset not found: {recorded_dataset}")
    return moved_with_the_data_root


def resume(run: str, changed_since_started: PresetOverrides, assume_yes: bool, config: Config) -> int:
    models = _locate_models(config)
    layout = _find_run(run, config.output_dir)
    if layout is None:
        raise CommandError(f"run not found: {run} (expected {MANIFEST_FILE} under {config.output_dir})")
    state = diffpipe.latest_training_state(layout)
    if state is None:
        if layout.final_lora.exists():
            ok(f"{layout.name} already completed")
            print_loras(layout)
            return ExitCode.OK
        raise CommandError(f"no saved training state in {layout.root}; cannot resume")

    recorded = read_manifest(layout)
    if recorded.preset.source:
        info(f"preset: {recorded.preset.source} (inherited from run start)")
    if models.dit.name != recorded.dit_name:
        raise CommandError(f"base model changed ({recorded.dit_name} -> {models.dit.name}); cannot resume")
    dataset_dir = _dataset_of_recorded_run(recorded.dataset, config)

    curated_state, selection, buckets = _select_and_bucket(dataset_dir, recorded.preset, config)
    if not recorded.same_buckets(buckets):
        images_when_recorded = UNKNOWN_IMAGE_COUNT if recorded.images is None else recorded.images
        raise CommandError(f"dataset changed ({images_when_recorded} -> {len(selection.records):,} images); cannot resume")
    preset = changed_since_started.apply_to(recorded.preset)
    _check_settings(preset)
    job = _job(layout, dataset_dir, preset, curated_state, selection, buckets, models, config)
    job.print_plan()
    info(f"resuming from step {state.step:,} / {preset.train.max_steps:,}")
    confirm_or_cancel("Resume training?", assume_yes)
    return job.run(config, state)
