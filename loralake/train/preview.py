import importlib.util
import json
import re
import subprocess
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..core.background import BackgroundQueue
from ..core.buckets import BucketPlan, bucket_size
from ..core.console import info, warn
from ..core.errors import LoralakeError
from ..core.images import ImageSize
from . import diffpipe, sample
from .layout import RunLayout
from .models import AnimaModels
from .settings import TrainSettings

SAMPLE_SCRIPT = Path(sample.__file__).resolve()
COMFYUI_DIR = diffpipe.DIFFUSION_PIPE_DIR / "submodules" / "ComfyUI"
# Anima 模型卡里作者常用的采样器之一
SAMPLER = "er_sde"
SCHEDULER = "simple"

type SampleProcess = subprocess.Popen[str]


class PreviewError(LoralakeError):
    pass


@dataclass(frozen=True)
class RenderPreview:
    lora: Path | None
    label: str


@dataclass(frozen=True)
class ReleaseTraining:
    pass


def ensure_installed() -> None:
    if not (COMFYUI_DIR / "comfy").is_dir():
        raise PreviewError(f"ComfyUI submodule not found at {COMFYUI_DIR}", hint="run ./install.sh")
    if importlib.util.find_spec("torchsde") is None:
        raise PreviewError(
            "preview rendering requires torchsde",
            hint="run ./install.sh, or set train.sample_count: 0 to disable previews",
        )


def preview_size(buckets: BucketPlan) -> ImageSize:
    return bucket_size(buckets.most_common_aspect_ratio, max(buckets.resolutions))


_EXPLICIT_WEIGHT_SUFFIX = re.compile(r":[+-]?\d+(?:\.\d+)?\s*$")


def _is_comfy_weight_group(
    prompt: str,
    open_idx: int,
    close_idx: int,
    matched_pair_set: set[tuple[int, int]],
) -> bool:
    inner = prompt[open_idx + 1:close_idx]
    has_numeric_weight = _EXPLICIT_WEIGHT_SUFFIX.search(inner) is not None
    is_nested_emphasis = (
        (open_idx + 1, close_idx - 1) in matched_pair_set
        or (open_idx - 1, close_idx + 1) in matched_pair_set
    )
    prev_comma = prompt.rfind(",", 0, open_idx)
    next_comma = prompt.find(",", close_idx + 1)
    before_in_segment = prompt[prev_comma + 1:open_idx]
    after_in_segment = prompt[close_idx + 1:] if next_comma == -1 else prompt[close_idx + 1:next_comma]
    is_standalone_segment = not before_in_segment.strip() and not after_in_segment.strip()
    return has_numeric_weight or is_nested_emphasis or is_standalone_segment


def escape_comfy_parentheses(prompt: str, *, allow_weights: bool = True) -> str:
    if "(" not in prompt and ")" not in prompt:
        return prompt
    to_escape: set[int] = set()
    open_stack: list[int] = []
    matched_pairs: list[tuple[int, int]] = []
    index = 0
    while index < len(prompt):
        char = prompt[index]
        if char == "\\" and index + 1 < len(prompt) and prompt[index + 1] in "()":
            index += 2
            continue
        if char == "(":
            open_stack.append(index)
        elif char == ")":
            if open_stack:
                matched_pairs.append((open_stack.pop(), index))
            else:
                to_escape.add(index)
        index += 1
    to_escape.update(open_stack)

    if not allow_weights:
        for open_idx, close_idx in matched_pairs:
            to_escape.add(open_idx)
            to_escape.add(close_idx)
    else:
        matched_pair_set = set(matched_pairs)
        for open_idx, close_idx in matched_pairs:
            if not _is_comfy_weight_group(prompt, open_idx, close_idx, matched_pair_set):
                to_escape.add(open_idx)
                to_escape.add(close_idx)

    if not to_escape:
        return prompt
    return "".join(f"\\{char}" if i in to_escape else char for i, char in enumerate(prompt))


def pick_prompts(settings: TrainSettings, captions: Sequence[str]) -> list[str]:
    count = settings.sample_count
    if settings.sample_prompts:
        prompts = [
            escape_comfy_parentheses(settings.sample_prompts[i % len(settings.sample_prompts)], allow_weights=True)
            for i in range(count)
        ]
    else:
        prompts = [
            escape_comfy_parentheses(captions[i * len(captions) // count], allow_weights=False)
            for i in range(count)
        ]
    shared = escape_comfy_parentheses(settings.sample_positive.strip().rstrip(",").rstrip(), allow_weights=True)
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
        self._tasks: BackgroundQueue[RenderPreview | ReleaseTraining] = BackgroundQueue("preview", self._perform)
        self._lock = threading.Lock()
        self._sample_process: SampleProcess | None = None
        self._stopped = False

    def request(self, lora: Path | None, label: str) -> None:
        self._enqueue(RenderPreview(lora, label))

    def release_training_after_queued_previews(self) -> None:
        self._enqueue(ReleaseTraining())

    def _enqueue(self, task: RenderPreview | ReleaseTraining) -> None:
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

    def _perform(self, task: RenderPreview | ReleaseTraining) -> None:
        if isinstance(task, ReleaseTraining):
            self._release_training()
            return
        try:
            self._render(task.lora, task.label)
        except Exception as e:
            warn(f"preview render ({task.label}) failed: {e}")

    def _job(self, lora: Path | None) -> sample.SampleJob:
        width, height = self.size
        return {
            "lora": None if lora is None else str(lora.resolve()),
            "width": width, "height": height,
            "steps": self.settings.sample_steps, "cfg": self.settings.sample_cfg,
            "sampler": SAMPLER, "scheduler": SCHEDULER,
            "negative": escape_comfy_parentheses(self.settings.sample_negative, allow_weights=True),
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

    def _render(self, lora: Path | None, label: str) -> None:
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
            warn(f"preview render ({label}) failed (training unaffected; log: {self.layout.sample_log})")
            return
        info(f"rendered previews ({label}) -> {self.layout.samples}")
        if self._on_rendered is not None:
            self._on_rendered(f"{label} previews")
