"""llk --train / --resume：选图、分桶、生成训练视图和 diffusion-pipe 配置，然后交给 session.py 训练。"""

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from rich.table import Table

from ..core.config import Config
from ..core.console import confirm, console
from ..core.dataset import METADATA_FILE, dataset_name, locate_dataset, resolve_dataset
from ..preprocess.anima import anima_caption
from ..preprocess.commands import default_view_dir, load_selection
from ..preprocess.selection import Selection
from ..preprocess.views import materialize_view
from ..presets import Preset
from ..transfer.auto_upload import AutoUploader
from . import diffpipe
from .buckets import BucketPlan, image_aspect_ratio, plan_buckets
from .manifest import MANIFEST_FILE, ManifestError, read_manifest, write_manifest
from .models import AnimaModels, ModelNotFoundError, locate_anima_models
from .preview import PreviewError, Previewer, ensure_installed, pick_prompts, preview_size
from .session import CHECKPOINT_DIR, print_lora, run_session
from .settings import SettingsError, check_settings, dataset_config, to_toml, training_config

DATASET_CONFIG_FILE = "dataset.toml"
TRAIN_CONFIG_FILE = "train.toml"


@dataclass
class _Job:
    """一次训练（或续训）要用到的全部东西。"""
    run_dir: Path
    dataset_dir: Path
    preset: Preset
    selection: Selection
    buckets: BucketPlan
    models: AnimaModels
    uploader: AutoUploader | None = None
    previewer: Previewer | None = None

    def print_plan(self) -> None:
        settings, buckets = self.preset.train, self.buckets
        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_column(no_wrap=True)
        table.add_column(overflow="fold")
        table.add_row("图片", f"{len(self.selection.records):,} 张")
        table.add_row("触发词", self.preset.caption.trigger or "[dim]无[/]")
        table.add_row("训练量", f"{settings.steps:,} 步 × batch {settings.batch_size}"
                                f"（约 {settings.steps / buckets.steps_per_epoch:.1f} 个 epoch，"
                                f"每个 epoch {buckets.steps_per_epoch:,} 步）")
        table.add_row("分桶", f"{len(buckets.aspect_ratios)} 种宽高比，每个 epoch 丢弃 {buckets.dropped} 张，"
                              f"平均裁切 {buckets.mean_crop:.1%}")
        warmup = f"，预热 {settings.warmup_steps:,} 步" if settings.warmup_steps else ""
        table.add_row("LoRA", f"rank {settings.rank}，学习率 {settings.learning_rate:g}{warmup}，{settings.optimizer}")
        table.add_row("分辨率", f"{settings.resolution}" + ("，梯度检查点" if settings.gradient_checkpointing else ""))
        table.add_row("保存", f"每 {settings.save_every_steps:,} 步保存 LoRA 和训练状态（用于续训和 NaN 回退）")
        table.add_row("底模", self.models.dit.name)
        table.add_row("输出", str(self.run_dir))
        if self.previewer is not None:
            width, height = self.previewer.size
            table.add_row("预览图", f"每次保存后出 {settings.sample_count} 张（{width}×{height}，"
                                    f"{settings.sample_steps} 步，CFG {settings.sample_cfg:g}），放在 samples/")
        if self.uploader is not None:
            table.add_row("自动上传", f"每次保存后上传到 {self.uploader.url}")
        console.print(table)

    def write_configs(self, config: Config) -> Path:
        """生成训练视图和 diffusion-pipe 的两个配置文件，返回 train.toml 的路径。"""
        with console.status("正在生成训练视图 ..."):
            view = materialize_view(self.dataset_dir, self.selection.records,
                                    default_view_dir(self.dataset_dir, config),
                                    lambda record: anima_caption(record, self.preset.caption))
        console.print(f"训练视图: {view.path}（更新 caption {view.captions_written:,} 个）")

        checkpoint_dir = self.run_dir / CHECKPOINT_DIR
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        dataset_config_file = self.run_dir / DATASET_CONFIG_FILE
        train_config_file = self.run_dir / TRAIN_CONFIG_FILE
        dataset_config_file.write_text(dataset_config(view.path, self.preset.train, self.buckets), encoding="utf-8")
        train_config_file.write_text(
            to_toml(training_config(self.models, self.preset.train, self.buckets, dataset_config_file,
                                    checkpoint_dir)),
            encoding="utf-8")
        return train_config_file

    def run(self, config: Config, resume_from: diffpipe.TrainingState | None = None) -> int:
        train_config_file = self.write_configs(config)
        return run_session(self.run_dir, train_config_file, self.preset.train, self.buckets, resume_from,
                           self.uploader, self.previewer)


def _locate_models(config: Config) -> AnimaModels | None:
    try:
        diffpipe.ensure_installed()
        return locate_anima_models(config)
    except (diffpipe.DiffusionPipeError, ModelNotFoundError) as e:
        console.print(f"[red]{e}")
        return None


def _plan(dataset_dir: Path, preset: Preset) -> tuple[Selection, BucketPlan] | None:
    selection = load_selection(dataset_dir, preset.select)
    if not selection.records:
        console.print("[yellow]没有可用的图片")
        return None
    buckets = plan_buckets((image_aspect_ratio(dataset_dir / record.file) for record in selection.records),
                           preset.train.batch_size)
    if buckets.steps_per_epoch == 0:
        console.print(f"[red]图片数少于 batch 大小 {preset.train.batch_size}，请用 --batch-size 调小")
        return None
    return selection, buckets


def _connect_uploader(job: _Job, config: Config) -> bool:
    """开启 auto_upload 时先连上 Hugging Face，连不上就不开始训练。"""
    if job.preset.train.auto_upload:
        job.uploader = AutoUploader.connect(config, job.run_dir)
        return job.uploader is not None
    return True


def _prepare_previews(job: _Job) -> bool:
    """开启 sample_count 时准备好出预览图，缺东西就不开始训练。"""
    settings = job.preset.train
    if settings.sample_count == 0:
        return True
    try:
        ensure_installed()
    except PreviewError as e:
        console.print(f"[red]{e}")
        return False
    captions = [anima_caption(record, job.preset.caption) for record in job.selection.records]
    job.previewer = Previewer(job.run_dir, job.models, settings, preview_size(job.buckets, settings.resolution),
                              pick_prompts(settings, captions))
    return True


def train(dataset: str, preset: Preset, name: str | None, yes: bool, config: Config) -> int:
    try:
        check_settings(preset.train)
    except SettingsError as e:
        console.print(f"[red]训练设置有误: {e}")
        return 1
    if (models := _locate_models(config)) is None:
        return 1
    dataset_dir = locate_dataset(dataset, config.dataset_dir)
    if dataset_dir is None:
        return 1

    run_dir = config.output_dir / dataset_name(name or f"{dataset_dir.name}_{datetime.now():%Y%m%d-%H%M}")
    if run_dir.exists():
        console.print(f"[red]输出目录已存在: {run_dir}，请用 --name 指定其他名称；继续中断的训练用 --resume {run_dir.name}")
        return 1
    if (plan := _plan(dataset_dir, preset)) is None:
        return 1
    job = _Job(run_dir, dataset_dir, preset, *plan, models)
    if not _connect_uploader(job, config) or not _prepare_previews(job):
        return 1
    job.print_plan()
    if not yes and not confirm("是否开始训练?"):
        console.print("已取消")
        return 0

    run_dir.mkdir(parents=True)
    write_manifest(run_dir, dataset_dir, len(job.selection.records), preset, job.buckets, models)
    return job.run(config)


def _resolve_run(run: str, output_dir: Path) -> Path | None:
    candidates = [Path(run), output_dir / run, output_dir / dataset_name(run)]
    return next((path for path in candidates if (path / MANIFEST_FILE).is_file()), None)


def resume(run: str, yes: bool, config: Config, auto_upload: bool | None = None) -> int:
    """从最近一次保存的训练状态继续。设置都沿用 run.json，只有 auto_upload 不为 None 时可以覆盖。"""
    if (models := _locate_models(config)) is None:
        return 1
    run_dir = _resolve_run(run, config.output_dir)
    if run_dir is None:
        console.print(f"[red]找不到训练输出 {run}（{config.output_dir} 下需要包含 {MANIFEST_FILE} 的目录）")
        return 1
    state = diffpipe.latest_training_state(run_dir / CHECKPOINT_DIR)
    if state is None:
        if (run_dir / f"{run_dir.name}.safetensors").exists():
            console.print(f"[green]{run_dir.name} 已经训练完成")
            print_lora(run_dir)
            return 0
        console.print(f"[red]{run_dir} 中没有保存的训练状态，无法续训")
        return 1

    try:
        recorded = read_manifest(run_dir)
    except ManifestError as e:
        console.print(f"[red]{e}")
        return 1
    preset = recorded.preset
    if preset.source:
        console.print(f"[dim]预设: {preset.source}（沿用开始训练时的设置）")
    if models.dit.name != recorded.dit_name:
        console.print(f"[red]底模与开始训练时不同（原来 {recorded.dit_name}，现在 {models.dit.name}），无法续训")
        return 1
    dataset_dir = (recorded.dataset if (recorded.dataset / METADATA_FILE).exists()
                   else resolve_dataset(recorded.dataset.name, config.dataset_dir))
    if dataset_dir is None:
        console.print(f"[red]找不到数据集 {recorded.dataset}")
        return 1

    if (plan := _plan(dataset_dir, preset)) is None:
        return 1
    if auto_upload is not None:
        preset = replace(preset, train=replace(preset.train, auto_upload=auto_upload))
    job = _Job(run_dir, dataset_dir, preset, *plan, models)
    if not recorded.same_buckets(job.buckets):
        console.print(f"[red]数据集与开始训练时不同（原来选用 {recorded.images} 张，"
                      f"现在 {len(job.selection.records):,} 张），无法续训")
        return 1
    if not _connect_uploader(job, config) or not _prepare_previews(job):
        return 1
    job.print_plan()
    console.print(f"从第 {state.step:,} / {preset.train.steps:,} 步继续")
    if not yes and not confirm("是否继续训练?"):
        console.print("已取消")
        return 0
    return job.run(config, state)
