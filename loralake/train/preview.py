import importlib.util
import json
import math
import subprocess
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..core.background import BackgroundQueue
from ..core.buckets import BucketPlan
from ..core.console import console
from ..core.errors import LoralakeError
from . import diffpipe, sample
from .layout import RunLayout
from .models import AnimaModels
from .settings import TrainSettings

SAMPLE_SCRIPT = Path(sample.__file__).resolve()
COMFYUI_DIR = diffpipe.DIFFUSION_PIPE_DIR / "submodules" / "ComfyUI"
# Anima 模型卡里作者常用的采样器之一
SAMPLER = "er_sde"
SCHEDULER = "simple"
SIZE_MULTIPLE = 16

type ImageSize = tuple[int, int]
type SampleProcess = subprocess.Popen[str]


class PreviewError(LoralakeError):
    pass


@dataclass(frozen=True)
class RenderLora:
    lora: Path
    label: str


@dataclass(frozen=True)
class ReleaseTraining:
    pass


def ensure_installed() -> None:
    if not (COMFYUI_DIR / "comfy").is_dir():
        raise PreviewError(f"找不到 diffusion-pipe 自带的 ComfyUI（{COMFYUI_DIR}），请运行 ./install.sh")
    if importlib.util.find_spec("torchsde") is None:
        raise PreviewError("出预览图需要 torchsde（ComfyUI 的采样器要用），请重新运行 ./install.sh；"
                           "不需要预览图时把预设里的 sample_count 设为 0")


def _multiple_of_latent_patch(length: float) -> int:
    return max(round(length / SIZE_MULTIPLE), 1) * SIZE_MULTIPLE


def preview_size(buckets: BucketPlan, resolution: int) -> ImageSize:
    ratio = buckets.most_common_aspect_ratio
    return (_multiple_of_latent_patch(resolution * math.sqrt(ratio)),
            _multiple_of_latent_patch(resolution / math.sqrt(ratio)))


def pick_prompts(settings: TrainSettings, captions: Sequence[str]) -> list[str]:
    count = settings.sample_count
    if settings.sample_prompts:
        prompts = [settings.sample_prompts[i % len(settings.sample_prompts)] for i in range(count)]
    else:
        prompts = [captions[i * len(captions) // count] for i in range(count)]
    shared = settings.sample_positive.strip().rstrip(",").rstrip()
    return [", ".join(part for part in (shared, prompt.strip()) if part) for prompt in prompts]


class Previewer:
    def __init__(self, layout: RunLayout, models: AnimaModels, settings: TrainSettings, size: ImageSize,
                 prompts: Sequence[str], on_rendered: diffpipe.SavedCallback | None) -> None:
        # 出图进程在 ComfyUI 的目录里运行，交给它的路径都得是绝对路径
        self.layout = layout.resolved()
        self.models = models
        self.settings = settings
        self.size = size
        self.prompts = list(prompts)
        self._on_rendered = on_rendered
        self._tasks: BackgroundQueue[RenderLora | ReleaseTraining] = BackgroundQueue("preview", self._perform)
        self._lock = threading.Lock()
        self._sample_process: SampleProcess | None = None
        self._stopped = False

    def request(self, lora: Path, label: str) -> None:
        self._enqueue(RenderLora(lora, label))

    def release_training_after_queued_previews(self) -> None:
        self._enqueue(ReleaseTraining())

    def _enqueue(self, task: RenderLora | ReleaseTraining) -> None:
        with self._lock:
            if not self._stopped:
                self._tasks.put(task)

    def wait_for_queued_previews(self) -> None:
        self._tasks.wait_until_idle()

    def stop_notifying(self) -> None:
        self._on_rendered = None

    def start(self) -> None:
        self._release_training()
        if self.settings.sample_preload:
            with self._lock:
                if not self._stopped:
                    self._start_sample_process_while_locked()

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            self._tasks.discard_pending()
            process = self._sample_process
        if process is not None and process.poll() is None:
            process.terminate()
        self.wait_for_queued_previews()
        self._release_training()

    def _release_training(self) -> None:
        self.layout.preview_hold.unlink(missing_ok=True)

    def _perform(self, task: RenderLora | ReleaseTraining) -> None:
        if isinstance(task, ReleaseTraining):
            self._release_training()
            return
        try:
            self._render(task.lora, task.label)
        except Exception as e:  # 后台线程里出错不能打断训练
            console.print(f"[yellow]{task.label}的预览图没有出成功：{e}")

    def _job(self, lora: Path) -> sample.SampleJob:
        width, height = self.size
        return {
            "lora": str(lora.resolve()),
            "width": width, "height": height,
            "steps": self.settings.sample_steps, "cfg": self.settings.sample_cfg,
            "sampler": SAMPLER, "scheduler": SCHEDULER, "negative": self.settings.sample_negative,
            "images": [{"prompt": prompt, "seed": seed, "file": str(self.layout.sample_image(lora, number))}
                       for number, (prompt, seed) in enumerate(zip(self.prompts, self.settings.preview_seeds), 1)],
        }

    def _start_sample_process_while_locked(self) -> SampleProcess:
        self.layout.samples.mkdir(exist_ok=True)
        command = [sys.executable, str(SAMPLE_SCRIPT), str(COMFYUI_DIR),
                   *(str(path.resolve()) for path in (self.models.dit, self.models.qwen3, self.models.vae))]
        with self.layout.sample_log.open("ab") as log:
            self._sample_process = subprocess.Popen(
                command, cwd=COMFYUI_DIR, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                env=diffpipe.subprocess_environment())
        return self._sample_process

    def _running_sample_process(self) -> SampleProcess | None:
        with self._lock:
            if self._stopped:
                return None
            if self._sample_process is not None and self._sample_process.poll() is None:
                return self._sample_process
            return self._start_sample_process_while_locked()

    @staticmethod
    def _render_job(process: SampleProcess, job_file: Path) -> bool:
        if process.stdin is None or process.stdout is None:
            return False
        try:
            process.stdin.write(f"{job_file}\n")
            process.stdin.flush()
            while line := process.stdout.readline():
                if line.strip() in (sample.DONE, sample.FAILED):
                    return line.strip() == sample.DONE
        except OSError:
            pass
        return False

    def _render(self, lora: Path, label: str) -> None:
        self.layout.samples.mkdir(exist_ok=True)
        self.layout.sample_job.write_text(json.dumps(self._job(lora), ensure_ascii=False, indent=2),
                                          encoding="utf-8")
        process = self._running_sample_process()
        if process is None:
            return
        succeeded = self._render_job(process, self.layout.sample_job)
        if not self.settings.sample_preload and process.stdin is not None:
            process.stdin.close()
            process.wait()
        if self._stopped:
            return
        if not succeeded:
            console.print(f"[yellow]{label}的预览图没有出成功，不影响训练。日志: {self.layout.sample_log}")
            return
        console.print(f"[dim]已出{label}的预览图 → {self.layout.samples}")
        if self._on_rendered is not None:
            self._on_rendered(f"{label}的预览图")
