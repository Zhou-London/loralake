"""训练中的预览图（预设的 sample_count）：每保存一次 LoRA，就另起一个进程用它出几张图，放在训练输出目录的 samples/ 下。

  samples/<LoRA 文件名>-<序号>.png   例如 miku_v1-000400-1.png；练完的是 miku_v1-1.png
  samples/job.json                  最近一次出图用的正向和负向提示词、种子和采样参数
  samples/sample.log                出图进程的输出

出图用 diffusion-pipe 自带的 ComfyUI（sample.py），和在 ComfyUI 里用同样参数出的图一致。每张图的提示词和种子
（预设的 sample_seeds，默认 1, 2, 3, ...）在各次保存之间不变，方便对比。一次只出一个 LoRA 的图；出图失败只提示，不影响训练。sample_pause 开着（默认）时训练在每次保存后停下来，
等这次的图出完再继续（见 guard.py 的 pause），这样出图和训练不抢显存；关掉就是出图和训练同时进行。

出图进程（sample.py）启动时加载底模、文本编码器和 VAE，之后一个任务一个任务地出图：
- sample_preload 开着（默认）：训练一开始就启动它，一直留到训练结束，每次保存不用重新加载模型。模型常驻
  内存，只在出图的那一会儿占显存。
- sample_preload 关掉：每次出图临时启动，出完就结束，平时不占内存和显存，但每次都要重新加载模型。
"""

import importlib.util
import json
import math
import subprocess
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..core.console import console
from . import diffpipe, guard
from .buckets import BucketPlan
from .models import AnimaModels
from .settings import TrainSettings

SAMPLE_SCRIPT = Path(__file__).with_name("sample.py")
COMFYUI_DIR = diffpipe.DIFFUSION_PIPE_DIR / "submodules" / "ComfyUI"
SAMPLES_DIR = "samples"
JOB_FILE = "job.json"
LOG_FILE = "sample.log"
# Anima 模型卡里作者常用的采样器之一
SAMPLER = "er_sde"
SCHEDULER = "simple"
SIZE_MULTIPLE = 16


class PreviewError(Exception):
    pass


def ensure_installed() -> None:
    if not (COMFYUI_DIR / "comfy").is_dir():
        raise PreviewError(f"找不到 diffusion-pipe 自带的 ComfyUI（{COMFYUI_DIR}），请运行 ./install.sh")
    if importlib.util.find_spec("torchsde") is None:
        raise PreviewError("出预览图需要 torchsde（ComfyUI 的采样器要用），请重新运行 ./install.sh；"
                           "不需要预览图时把预设里的 sample_count 设为 0")


def preview_size(buckets: BucketPlan, resolution: int) -> tuple[int, int]:
    """预览图的宽高：训练集里图片最多的那个宽高比，面积和训练分辨率一样。"""
    ratio = buckets.aspect_ratios[max(range(len(buckets.images)), key=buckets.images.__getitem__)]

    def side(length: float) -> int:
        return max(round(length / SIZE_MULTIPLE), 1) * SIZE_MULTIPLE
    return side(resolution * math.sqrt(ratio)), side(resolution / math.sqrt(ratio))


def pick_prompts(settings: TrainSettings, captions: Sequence[str]) -> list[str]:
    """每张预览图的正向提示词：预设里写了 sample_prompts 就轮流用，没写就从训练集的 caption 里等间隔挑；
    前面都加上共用的 sample_positive。"""
    count = settings.sample_count
    if settings.sample_prompts:
        prompts = [settings.sample_prompts[i % len(settings.sample_prompts)] for i in range(count)]
    else:
        prompts = [captions[i * len(captions) // count] for i in range(count)]
    shared = settings.sample_positive.strip().rstrip(",").rstrip()
    return [", ".join(part for part in (shared, prompt.strip()) if part) for prompt in prompts]


def pick_seeds(settings: TrainSettings) -> list[int]:
    """每张预览图的种子：预设里的 sample_seeds，没写就是 1, 2, 3, ...。"""
    return list(settings.sample_seeds) or list(range(1, settings.sample_count + 1))


class Previewer:
    """在后台按保存的先后顺序给 LoRA 出预览图。"""

    def __init__(self, run_dir: Path, models: AnimaModels, settings: TrainSettings, size: tuple[int, int],
                 prompts: Sequence[str]) -> None:
        # 出图进程在 ComfyUI 的目录里运行，交给它的路径都得是绝对路径
        self.run_dir = run_dir.resolve()
        self.models = models
        self.settings = settings
        self.size = size
        self.prompts = list(prompts)
        # 一个 LoRA 的图出完后调用，参数是说明（如「第 400 步的预览图」）；自动上传用它把图传上去
        self.on_done: diffpipe.SavedCallback | None = None
        # 训练暂停等预览图时 guard.py 建的文件，删掉它训练就继续
        self.hold_file = self.run_dir / diffpipe.CHECKPOINT_DIR / guard.HOLD_FILE
        self._lock = threading.Lock()
        # 排着队要出图的（LoRA, 说明）；None 表示排到这里时让暂停着的训练继续
        self._queue: list[tuple[Path, str] | None] = []
        self._thread: threading.Thread | None = None
        self._worker: subprocess.Popen[str] | None = None
        self._stopped = False

    @property
    def samples_dir(self) -> Path:
        return self.run_dir / SAMPLES_DIR

    def request(self, lora: Path, label: str) -> None:
        """排队给 lora 出图，label 是这次保存的说明（如「第 400 步」）。"""
        with self._lock:
            if self._stopped:
                return
            self._enqueue((lora, label))

    def resume_training(self) -> None:
        """排在前面的图都出完后，让暂停着等预览图的训练继续。"""
        with self._lock:
            if not self._stopped:
                self._enqueue(None)

    def _enqueue(self, item: "tuple[Path, str] | None") -> None:
        """调用时要拿着 self._lock。"""
        self._queue.append(item)
        if self._thread is None:
            self._thread = threading.Thread(target=self._work, name="preview", daemon=True)
            self._thread.start()

    def wait(self) -> None:
        """等排着队的图都出完。"""
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join()

    def start(self) -> None:
        """sample_preload 开着时，训练一开始就启动出图进程，让它趁训练在准备的时候把模型加载好。"""
        self.hold_file.unlink(missing_ok=True)  # 上次没正常结束时可能留下的
        if self.settings.sample_preload:
            with self._lock:
                if not self._stopped:
                    self._start_worker()

    def stop(self) -> None:
        """不再出图：丢掉排队的，结束出图进程，训练在等预览图的话让它继续。"""
        with self._lock:
            self._stopped = True
            self._queue.clear()
            worker = self._worker
        if worker is not None and worker.poll() is None:
            worker.terminate()
        self.wait()
        self.hold_file.unlink(missing_ok=True)

    def _work(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    self._thread = None
                    return
                item = self._queue.pop(0)
            if item is None:
                self.hold_file.unlink(missing_ok=True)
                continue
            lora, label = item
            try:
                self._render(lora, label)
            except Exception as e:  # 后台线程里出错不能打断训练
                console.print(f"[yellow]{label}的预览图没有出成功：{e}")

    def _job(self, lora: Path) -> dict[str, Any]:
        """交给 sample.py 的任务。"""
        width, height = self.size
        return {
            "lora": str(lora.resolve()),
            "width": width, "height": height,
            "steps": self.settings.sample_steps, "cfg": self.settings.sample_cfg,
            "sampler": SAMPLER, "scheduler": SCHEDULER, "negative": self.settings.sample_negative,
            "images": [{"prompt": prompt, "seed": seed, "file": str(self.samples_dir / f"{lora.stem}-{i + 1}.png")}
                       for i, (prompt, seed) in enumerate(zip(self.prompts, pick_seeds(self.settings)))],
        }

    def _start_worker(self) -> "subprocess.Popen[str]":
        """启动出图进程（sample.py）。调用时要拿着 self._lock。"""
        self.samples_dir.mkdir(exist_ok=True)
        command = [sys.executable, str(SAMPLE_SCRIPT), str(COMFYUI_DIR),
                   *(str(path.resolve()) for path in (self.models.dit, self.models.qwen3, self.models.vae))]
        with (self.samples_dir / LOG_FILE).open("ab") as log:
            self._worker = subprocess.Popen(command, cwd=COMFYUI_DIR, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=log, text=True, env=diffpipe.environment())
        return self._worker

    @staticmethod
    def _run_job(worker: "subprocess.Popen[str]", job_file: Path) -> bool:
        """把任务交给出图进程，等它报告结果；进程中途退出也算失败。"""
        assert worker.stdin is not None and worker.stdout is not None
        try:
            worker.stdin.write(f"{job_file}\n")
            worker.stdin.flush()
            while line := worker.stdout.readline():
                if line.strip() in ("done", "failed"):
                    return line.strip() == "done"
        except OSError:
            pass
        return False

    def _render(self, lora: Path, label: str) -> None:
        self.samples_dir.mkdir(exist_ok=True)
        job_file = self.samples_dir / JOB_FILE
        job_file.write_text(json.dumps(self._job(lora), ensure_ascii=False, indent=2), encoding="utf-8")
        with self._lock:
            if self._stopped:
                return
            # 预加载的进程一直留着；没有（没开预加载，或者它中途退出了）就现在启动一个
            worker = self._worker if self._worker is not None and self._worker.poll() is None else self._start_worker()
        succeeded = self._run_job(worker, job_file)
        if not self.settings.sample_preload:  # 不预加载：出完就结束进程，把内存和显存都还回去
            assert worker.stdin is not None
            worker.stdin.close()
            worker.wait()
        if self._stopped:
            return
        if not succeeded:
            console.print(f"[yellow]{label}的预览图没有出成功，不影响训练。日志: {self.samples_dir / LOG_FILE}")
            return
        console.print(f"[dim]已出{label}的预览图 → {self.samples_dir}")
        if self.on_done is not None:
            self.on_done(f"{label}的预览图")
