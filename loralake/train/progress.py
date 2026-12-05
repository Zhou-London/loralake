from dataclasses import dataclass
from enum import Enum
from types import TracebackType
from typing import Self

from rich.console import Console
from rich.progress import (BarColumn, Progress, ProgressColumn, SpinnerColumn, Task, TaskID, TextColumn,
                           TimeElapsedColumn)
from rich.text import Text

from ..core.buckets import BucketPlan
from ..visual.settings import VisualSettings
from ..visual.stats import StepStats
from .logparse import (CacheLengthReported, DatasetLoading, Encoded, EncodingBucket, EncodingStarted,
                       GuardStepLogged, LogEvent, PausedForPreviews, SavingLora, SavingState, StatusText,
                       StepFinished, TqdmBar, UpdateSkipped)
from .metrics import LOSS

STATUS_WIDTH = 50
SCAN_LABEL_WIDTH = STATUS_WIDTH - 12
BAR_WIDTH = 28
ASPECT_RATIO_DIGITS = 3
ASPECT_RATIO_TOLERANCE = 1e-3
UNLABELLED_SCAN_BAR = "列出文件"


class Phase(Enum):
    LAUNCH = "启动"
    SCAN = "扫描数据集"
    ENCODE_IMAGES = "编码图片"
    ENCODE_CAPTIONS = "编码 caption"
    LOAD = "加载模型"
    TRAIN = "训练"


ENCODING_PHASES = {Encoded.IMAGES: Phase.ENCODE_IMAGES, Encoded.CAPTIONS: Phase.ENCODE_CAPTIONS}
PHASES_SHOWING_LOG_TEXT = (Phase.LAUNCH, Phase.LOAD, Phase.SCAN)


class RemainingColumn(ProgressColumn):
    def render(self, task: Task) -> Text:
        if task.finished or task.total is None or task.time_remaining is None:
            return Text("")
        minutes, seconds = divmod(int(task.time_remaining), 60)
        hours, minutes = divmod(minutes, 60)
        return Text(f"剩余 {hours}:{minutes:02d}:{seconds:02d}", style="progress.remaining")


@dataclass
class _EncodingBucketProgress:
    aspect_ratio: float
    planned_images: int
    fraction: float = 0.0

    @property
    def encoded_images(self) -> int:
        return round(self.planned_images * self.fraction)


class TrainingProgress:
    def __init__(self, console: Console, buckets: BucketPlan, total_steps: int, stats: StepStats,
                 visual: VisualSettings, resume_step: int = 0, captions_of_each_image: int = 1) -> None:
        self.total_steps = total_steps
        self.stats = stats
        self.visual = visual
        self.captions_of_each_image = captions_of_each_image
        self.resume_step = resume_step
        self.images = sum(buckets.images)
        self.planned_images_by_ratio = {round(ratio, ASPECT_RATIO_DIGITS): count
                                        for ratio, count in zip(buckets.aspect_ratios, buckets.images)}
        self.progress = Progress(
            SpinnerColumn(finished_text="[green]✓"),
            TextColumn("[bold]{task.description}"),
            BarColumn(bar_width=BAR_WIDTH),
            TextColumn("{task.fields[count]}"),
            TimeElapsedColumn(),
            RemainingColumn(),
            TextColumn("[dim]{task.fields[status]}"),
            console=console,
        )
        self.tasks: dict[Phase, TaskID] = {}
        self.current: Phase | None = None
        self.done: set[Phase] = set()
        self.images_in_finished_buckets = 0
        self.bucket: _EncodingBucketProgress | None = None
        self.grad_norm = ""
        self.step_size_estimate: str | None = None
        self.skipped_updates = 0
        self.epoch: int | None = None

    def __enter__(self) -> Self:
        self.progress.__enter__()
        self._start(Phase.LAUNCH)
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self.progress.__exit__(exc_type, exc, traceback)

    @property
    def _is_encoding(self) -> bool:
        return self.current in ENCODING_PHASES.values()

    def _start(self, phase: Phase) -> None:
        if phase == self.current or phase in self.done:
            return
        if self.current is not None:
            self._finish(self.current)
        self.current = phase
        if phase in ENCODING_PHASES.values():
            self.images_in_finished_buckets, self.bucket = 0, None
            self.tasks[phase] = self.progress.add_task(phase.value, total=self.images or None,
                                                       count=self._images_text(0), status="")
        elif phase == Phase.TRAIN:
            self.tasks[phase] = self.progress.add_task(phase.value, total=self.total_steps,
                                                       completed=self.resume_step,
                                                       count=self._steps_text(self.resume_step), status="")
        else:
            self.tasks[phase] = self.progress.add_task(phase.value, total=None, count="", status="")

    def _finish(self, phase: Phase) -> None:
        task_id = self.tasks[phase]
        task = self.progress.tasks[task_id]
        if task.total is None:
            self.progress.update(task_id, total=1, completed=1, status="")
        elif phase in ENCODING_PHASES.values():
            self.progress.update(task_id, completed=task.total, count=self._images_text(int(task.total)), status="")
        elif phase == Phase.TRAIN:
            self.progress.update(task_id, status=self._training_status())
        self.done.add(phase)

    def finish(self, success: bool) -> None:
        if success and self.current is not None and self.current not in self.done:
            if self.current == Phase.TRAIN:
                task_id = self.tasks[Phase.TRAIN]
                completed = int(self.progress.tasks[task_id].completed)
                self.total_steps = completed
                self.progress.update(task_id, total=completed, count=self._steps_text(completed))
            self._finish(self.current)

    def _steps_text(self, done: int) -> str:
        return f"{done:,}/{self.total_steps:,} 步"

    def _images_text(self, done: int) -> str:
        return f"{done:,}/{self.images:,} 张" if self.images else ""

    def handle(self, event: LogEvent | None) -> None:
        match event:
            case StepFinished(step):
                self._on_step(step)
            case GuardStepLogged(epoch, grad_norm, _, step_size_estimate):
                self.epoch = self.epoch if epoch is None else epoch
                self.grad_norm = grad_norm
                self.step_size_estimate = step_size_estimate
            case PausedForPreviews():
                self._note_while_training("出预览图，训练暂停中")
            case UpdateSkipped():
                self.skipped_updates += 1
            case DatasetLoading():
                # 第一次出现是扫描数据集；编码完 latent 之后 diffusion-pipe 会再读一遍缓存，那时已经在准备训练
                images_encoded = Phase.ENCODE_IMAGES in self.done or self.current == Phase.ENCODE_IMAGES
                self._start(Phase.LOAD if images_encoded else Phase.SCAN)
            case EncodingStarted(encoded):
                self._start(ENCODING_PHASES[encoded] if self._is_before_loading() else Phase.LOAD)
            case EncodingBucket(aspect_ratio, width, height) if self._is_encoding:
                self._on_bucket(aspect_ratio, width, height)
            case CacheLengthReported(length) if self._is_encoding and self.bucket and self.bucket.planned_images:
                entries_of_each_image = self.captions_of_each_image if self.current == Phase.ENCODE_CAPTIONS else 1
                self._on_bucket_fraction(min(length / (self.bucket.planned_images * entries_of_each_image), 1.0))
            case SavingLora(directory):
                self._note_while_training(f"保存 LoRA {directory}")
            case SavingState(directory):
                self._note_while_training(f"保存训练状态 {directory}")
            case TqdmBar():
                self._on_tqdm(event)
            case StatusText(text) if self.current in PHASES_SHOWING_LOG_TEXT:
                self.progress.update(self.tasks[self.current], status=text[:STATUS_WIDTH])

    def _is_before_loading(self) -> bool:
        return (Phase.LOAD not in self.done and self.current != Phase.LOAD
                and Phase.ENCODE_CAPTIONS not in self.done)

    def _on_bucket(self, aspect_ratio: float, width: str | None, height: str | None) -> None:
        if self.bucket is None or aspect_ratio != self.bucket.aspect_ratio:
            if self.bucket is not None:
                self.images_in_finished_buckets += self.bucket.planned_images
            self.bucket = _EncodingBucketProgress(aspect_ratio, self._planned_images_with(aspect_ratio))
        size = f"（{width}×{height}）" if width and height else ""
        self._show_encoded_images(status=f"宽高比 {aspect_ratio:g}{size}")

    def _planned_images_with(self, aspect_ratio: float) -> int:
        return next((count for planned_ratio, count in self.planned_images_by_ratio.items()
                     if abs(planned_ratio - aspect_ratio) < ASPECT_RATIO_TOLERANCE), 0)

    def _on_bucket_fraction(self, fraction: float) -> None:
        if self.bucket is not None:
            self.bucket.fraction = max(self.bucket.fraction, fraction)
            self._show_encoded_images()

    def _show_encoded_images(self, status: str | None = None) -> None:
        if self.current is None:
            return
        task_id = self.tasks[self.current]
        encoded = self.images_in_finished_buckets + (self.bucket.encoded_images if self.bucket else 0)
        encoded = min(encoded, self.images)
        self.progress.update(task_id, completed=encoded, count=self._images_text(encoded))
        if status is not None:
            self.progress.update(task_id, status=status)

    def _on_tqdm(self, bar: TqdmBar) -> None:
        if self._is_encoding:
            if bar.total and bar.counts_batches_of_one_bucket:
                self._on_bucket_fraction(bar.done / bar.total)
        elif self.current == Phase.SCAN:
            label = (bar.label or UNLABELLED_SCAN_BAR)[:SCAN_LABEL_WIDTH]
            self.progress.update(self.tasks[Phase.SCAN], status=f"{label} {bar.done:,}/{bar.total:,}")

    def _on_step(self, step: int) -> None:
        self._start(Phase.TRAIN)
        self.progress.update(self.tasks[Phase.TRAIN], completed=step, count=self._steps_text(step),
                             status=self._training_status())

    def _training_status(self) -> str:
        parts = []
        if self.epoch is not None:
            parts.append(f"epoch {self.epoch}")
        averaged_steps = self.visual.averaged_steps(len(self.stats))
        if (loss := self.stats.recent_mean(LOSS, averaged_steps)) is not None:
            parts.append(f"近 {averaged_steps:,} 步 loss {loss:.4f}")
        if self.grad_norm:
            parts.append(f"梯度 {self.grad_norm}")
        if self.step_size_estimate:
            parts.append(f"d {self.step_size_estimate}")
        if self.skipped_updates:
            parts.append(f"NaN 跳过 {self.skipped_updates:,} 步")
        return " · ".join(parts)

    def _note_while_training(self, note: str) -> None:
        if self.current == Phase.TRAIN:
            self.progress.update(self.tasks[Phase.TRAIN], status=f"{self._training_status()} · {note}")
