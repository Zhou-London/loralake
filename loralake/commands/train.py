from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from rich.table import Table

from ..core.buckets import BucketPlan, image_aspect_ratio
from ..core.config import Config
from ..core.console import confirm_or_cancel, console
from ..core.dataset import METADATA_FILE, dataset_name, find_dataset, require_dataset
from ..core.errors import CommandError, ExitCode
from ..core.files import human_size
from ..manifest import read_manifest, write_manifest
from ..preprocess.aesthetic import QualityTags
from ..preprocess.anima import anima_caption, materialize_anima_view
from ..preprocess.selection import Selection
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
from .preprocess import (select_images, training_view_dir, what_does_not_fill_a_batch,
                         with_options_of_the_last_review)

UNKNOWN_IMAGE_COUNT = "?"


@dataclass(frozen=True)
class TrainingJob:
    layout: RunLayout
    dataset_dir: Path
    preset: Preset
    selection: Selection
    buckets: BucketPlan
    models: AnimaModels
    uploader: AutoUploader | None
    previewer: Previewer | None

    def print_plan(self) -> None:
        settings, buckets = self.preset.train, self.buckets
        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_column(no_wrap=True)
        table.add_column(overflow="fold")
        table.add_row("图片", f"{len(self.selection.records):,} 张")
        table.add_row("触发词", self.preset.caption.trigger or "[dim]无[/]")
        epochs = settings.max_steps / buckets.steps_per_epoch
        batch_detail = (f"（微批 {settings.micro_batch_size_per_gpu} × 累积 {settings.gradient_accumulation_steps}）"
                        if settings.gradient_accumulation_steps > 1 else "")
        table.add_row("训练量", f"{settings.max_steps:,} 步 × batch {settings.batch_size}{batch_detail}"
                                f"（每张图约用 {epochs * buckets.uses_of_each_image_in_an_epoch:.1f} 次；"
                                f"约 {epochs:.1f} 个 epoch，每个 epoch {buckets.steps_per_epoch:,} 步）")
        repeats = settings.repeats
        if not settings.model.cache_text_embeddings:
            online_parts = ["在线文本编码"]
            if settings.dataset.shuffle_tags:
                online_parts.append("每步保前缀打乱 tag")
            if settings.dataset.tag_dropout > 0:
                online_parts.append(f"tag 丢弃 {settings.dataset.tag_dropout:.0%}")
            caption_mode = "、" + "、".join(online_parts)
        elif repeats.cache_shuffle_num:
            caption_mode = f"、{repeats.cache_shuffle_num} 种保前缀打乱的缓存 caption"
        else:
            caption_mode = ""
        resolutions = settings.dataset.resolutions
        in_each_resolution = f"、{len(resolutions)} 个分辨率各一遍" if len(resolutions) > 1 else ""
        table.add_row("重复", f"每个 epoch 每张图用 {buckets.uses_of_each_image_in_an_epoch} 次"
                              f"（num_repeats {repeats.num_repeats}{caption_mode}{in_each_resolution}）")
        table.add_row("分桶", f"{len(buckets.aspect_ratios)} 种宽高比，"
                              f"{what_does_not_fill_a_batch(buckets) or '不丢图'}，平均裁切 {buckets.mean_crop:.1%}")
        warmup = f"，预热 {settings.warmup_steps:,} 步" if settings.warmup_steps else ""
        schedule = f"，{settings.lr_scheduler} 退火" if settings.lr_scheduler != DEFAULT_LR_SCHEDULER else ""
        ema = f"，EMA {settings.ema_decay:g}" if settings.ema_decay > 0 else ""
        excluded = (f"，排除 {', '.join(settings.adapter.exclude_modules)}"
                    if settings.adapter.exclude_modules else "")
        learning_rate = (f"学习率由 {settings.optimizer.type} 估计（d_coef {settings.optimizer.d_coef:g}）"
                         if settings.optimizer.estimates_step_size else f"学习率 {settings.optimizer.lr:g}")
        table.add_row("LoRA", f"rank {settings.adapter.rank}{excluded}，{learning_rate}{warmup}{schedule}{ema}，"
                              f"{settings.optimizer.type}，训练时权重 {settings.adapter.dtype}")
        shift_text = "自适应 shift" if settings.model.flux_shift else f"shift {settings.model.shift:g}"
        huber_text = f"，Huber δ={settings.huber_delta:g}" if settings.huber_delta > 0 else ""
        if settings.activation_checkpointing == "selective":
            ckpt_label = "，选择性激活检查点"
        elif settings.activation_checkpointing:
            ckpt_label = "，激活检查点"
        else:
            ckpt_label = ""
        if ckpt_label and settings.activation_checkpoint_interval > 1:
            ckpt_label += f"（间隔 {settings.activation_checkpoint_interval}）"
        compile_label = ("，编译" if settings.compile_dynamic else "，静态编译") if settings.compile else ""
        fp8_label = "，FP8 矩阵乘" if settings.model.fp8_matmul else ""
        table.add_row("分辨率", "、".join(map(str, resolutions)) + f"，{shift_text}{huber_text}"
                                + ckpt_label + compile_label + fp8_label)
        table.add_row("注意力后端", settings.attention_backend)
        table.add_row("保存", f"每 {settings.save_every_n_steps:,} 步保存 LoRA 和训练状态（用于续训）")
        table.add_row("底模", self.models.dit.name)
        table.add_row("输出", str(self.layout.root))
        if self.previewer is not None:
            width, height = self.previewer.size
            table.add_row("预览图", f"每次保存后出 {settings.sample_count} 张（{width}×{height}，"
                                    f"{settings.sample_steps} 步，CFG {settings.sample_cfg:g}），放在 samples/")
        if self.uploader is not None:
            table.add_row("自动上传", f"每次保存后上传到 {self.uploader.url}")
        console.print(table)
        if buckets.dropped and buckets.uses_of_each_image_in_an_epoch == 1:
            console.print(f"[yellow]{buckets.dropped} 张图片凑不满 batch，整个训练都用不上，具体哪几张由 diffusion-pipe 决定；"
                          f"想自己挑: llk --review {self.dataset_dir.name}，或把预设的 dataset.num_repeats 设成 auto")
        elif buckets.dropped:
            console.print("[yellow]num_repeats × cache_shuffle_num 不是 batch 的倍数，每个桶的零头会被截掉；"
                          "把预设的 dataset.num_repeats 设成 auto 就不会")
        if small := buckets.buckets_smaller_than_a_batch:
            console.print(f"[dim]{small} 个桶的图片不足一个 batch，它们的 batch 里会重复出现同一张图")

    def _write_view_and_configs(self, view_dir: Path) -> None:
        with console.status("正在生成训练视图 ..."):
            view = materialize_anima_view(self.dataset_dir, self.selection.records, view_dir, self.preset.caption)
        console.print(f"训练视图: {view.path}（更新 caption {view.captions_written:,} 个）")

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
                console.print(f"[dim]清理了分桶或分辨率变化后不再用到的编码缓存: {human_size(removed.size)}")
            return run_session(self.layout, self.preset.train, self.preset.visual, self.buckets, resume_from,
                               self.uploader, self.previewer)

    def run(self, config: Config, resume_from: diffpipe.TrainingState | None) -> int:
        shared_view = training_view_dir(self.dataset_dir, config)
        if not (resume_from is not None and self.layout.isolated_view.is_dir()):
            exit_code = self._run_with_locked_view(shared_view, resume_from)
            if exit_code is not None:
                return exit_code
            console.print(f"[dim]另一个训练正在使用 {shared_view}，本次使用独立训练视图 {self.layout.isolated_view}")
        exit_code = self._run_with_locked_view(self.layout.isolated_view, resume_from)
        if exit_code is None:
            raise CommandError(f"训练视图 {self.layout.isolated_view} 正被另一个进程占用")
        return exit_code


def _locate_models(config: Config) -> AnimaModels:
    diffpipe.ensure_installed()
    return locate_anima_models(config)


def _select_and_bucket(dataset_dir: Path, preset: Preset) -> tuple[Selection, BucketPlan]:
    quality_tags = QualityTags.of(
        dataset_dir, preset.caption.quality_tags, preset.caption.include_quality,
        thresholds=preset.caption.quality_thresholds,
    )
    selection = select_images(dataset_dir, preset.select, quality_tags)
    buckets = plan_dataset_buckets((image_aspect_ratio(dataset_dir / record.file) for record in selection.records),
                                   preset.train)
    if buckets.steps_per_epoch == 0:
        raise CommandError(f"图片数少于 batch 大小 {preset.train.batch_size}，请用 --micro-batch-size-per-gpu 调小")
    return selection, buckets


def _previewer(layout: RunLayout, preset: Preset, selection: Selection, buckets: BucketPlan,
               models: AnimaModels, uploader: AutoUploader | None) -> Previewer:
    preview.ensure_installed()
    settings = preset.train
    # sample_positive 会统一加在每条预览提示词前面，兜底抽训练集 caption 时不再叠一层单图质量词
    without_image_quality = replace(preset.caption, include_quality=False)
    captions = [anima_caption(record, without_image_quality) for record in selection.records]
    return Previewer(layout, models, settings, preview.preview_size(buckets),
                     preview.pick_prompts(settings, captions), on_rendered=uploader.request if uploader else None)


def _job(layout: RunLayout, dataset_dir: Path, preset: Preset, selection: Selection, buckets: BucketPlan,
         models: AnimaModels, config: Config) -> TrainingJob:
    uploader = AutoUploader.connect(config, layout.root) if preset.train.auto_upload else None
    previewer = (_previewer(layout, preset, selection, buckets, models, uploader)
                 if preset.train.renders_previews else None)
    return TrainingJob(layout, dataset_dir, preset, selection, buckets, models, uploader, previewer)


def _check_settings(preset: Preset) -> None:
    try:
        check_settings(preset.train)
    except SettingsError as e:
        raise CommandError(f"训练设置有误: {e}") from e
    try:
        check_visual_settings(preset.visual, METRICS)
    except VisualSettingsError as e:
        raise CommandError(f"visual 设置有误: {e}") from e


def train(dataset: str, preset: Preset, name: str | None, assume_yes: bool, config: Config) -> int:
    _check_settings(preset)
    models = _locate_models(config)
    dataset_dir = require_dataset(dataset, config.dataset_dir)

    run_name = dataset_name(name or f"{dataset_dir.name}_{datetime.now():%Y%m%d-%H%M}")
    layout = RunLayout(config.output_dir / run_name)
    if layout.root.exists():
        raise CommandError(f"输出目录已存在: {layout.root}，请用 --name 指定其他名称；"
                           f"继续中断的训练用 --resume {layout.name}")
    preset = with_options_of_the_last_review(dataset_dir, preset)
    selection, buckets = _select_and_bucket(dataset_dir, preset)
    job = _job(layout, dataset_dir, preset, selection, buckets, models, config)
    job.print_plan()
    confirm_or_cancel("是否开始训练?", assume_yes)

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
        raise CommandError(f"找不到数据集 {recorded_dataset}")
    return moved_with_the_data_root


def resume(run: str, changed_since_started: PresetOverrides, assume_yes: bool, config: Config) -> int:
    models = _locate_models(config)
    layout = _find_run(run, config.output_dir)
    if layout is None:
        raise CommandError(f"找不到训练输出 {run}（{config.output_dir} 下需要包含 {MANIFEST_FILE} 的目录）")
    state = diffpipe.latest_training_state(layout)
    if state is None:
        if layout.final_lora.exists():
            console.print(f"[green]{layout.name} 已经训练完成")
            print_loras(layout)
            return ExitCode.OK
        raise CommandError(f"{layout.root} 中没有保存的训练状态，无法续训")

    recorded = read_manifest(layout)
    if recorded.preset.source:
        console.print(f"[dim]预设: {recorded.preset.source}（沿用开始训练时的设置）")
    if models.dit.name != recorded.dit_name:
        raise CommandError(f"底模与开始训练时不同（原来 {recorded.dit_name}，现在 {models.dit.name}），无法续训")
    dataset_dir = _dataset_of_recorded_run(recorded.dataset, config)

    selection, buckets = _select_and_bucket(dataset_dir, recorded.preset)
    if not recorded.same_buckets(buckets):
        images_when_recorded = UNKNOWN_IMAGE_COUNT if recorded.images is None else recorded.images
        raise CommandError(f"数据集与开始训练时不同（原来选用 {images_when_recorded} 张，"
                           f"现在 {len(selection.records):,} 张），无法续训")
    preset = changed_since_started.apply_to(recorded.preset)
    _check_settings(preset)
    job = _job(layout, dataset_dir, preset, selection, buckets, models, config)
    job.print_plan()
    console.print(f"从第 {state.step:,} / {preset.train.max_steps:,} 步继续")
    confirm_or_cancel("是否继续训练?", assume_yes)
    return job.run(config, state)
