import fcntl
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from ..core.buckets import ASPECT_RATIO_DIGITS, BucketPlan
from ..core.config import REPO_ROOT
from ..core.errors import LoralakeError
from ..core.files import folder_size
from . import guard
from .layout import RunLayout
from .logparse import (GuardStepLogged, LogEvent, PausedForPreviews, SavingLora, SavingState, StepFinished,
                       parse_line, strip_ansi)

DIFFUSION_PIPE_DIR = REPO_ROOT / "third_party" / "diffusion-pipe"
TRAIN_SCRIPT = "train.py"
GUARD_SCRIPT = Path(guard.__file__).resolve()
# 用 python -m 启动，不依赖 deepspeed 脚本装在哪个 bin 目录（conda 环境和 Colab 的系统 Python 不同）
DEEPSPEED = [sys.executable, "-m", "deepspeed.launcher.runner"]
ADAPTER_FILE = "adapter_model.safetensors"
# diffusion-pipe 保存 LoRA 期间目录里有 tmp/，写完才删
ADAPTER_BEING_WRITTEN_MARKER = "tmp"
STEP_ADAPTER_DIR_PREFIX = "step"
ADAPTER_DIR = re.compile(rf"^({STEP_ADAPTER_DIR_PREFIX}|epoch)(\d+)$")
STATE_DIR = re.compile(r"^global_step(\d+)$")
STATE_DIR_GLOB = "global_step*"
# 内容是最新一份训练状态的目录名，新状态写完后 DeepSpeed 才更新它
LATEST_FILE = "latest"
CACHE_DIR = "cache"
CACHE_LOCK_FILE = "in_use.lock"
CACHE_METADATA_DIR = "metadata"
# 每个桶的缓存目录名里带着三位小数的宽高比：ar_frames_0.703_1、cache_0.703x864x1216x1、grouped_metadata_0.703_1。
# latent 缓存（cache_ 开头）每个分辨率各一个，名字里还带着这个分辨率下的宽高
CACHE_OF_A_BUCKET = re.compile(rf"^(?:ar_frames|cache|grouped_metadata)_(\d+\.\d{{{ASPECT_RATIO_DIGITS}}})[_x]")
LATENT_CACHE_PREFIX = "cache_"
IMAGE_FRAMES = 1
# diffusion-pipe 每次训练都把图片重新列一遍，按进程数分片写成 metadata_00000_of_00008.arrow 这样的文件（只有一片时是
# metadata.arrow）。datasets 见到上次留下的分片就沿用它的片数，图片比片数少时切片越界，报 IndexError
FILE_LIST_CACHES = ("metadata.arrow", "metadata_*_of_*.arrow")
READ_CHUNK = 1 << 16
LOG_TAIL_LINES = 25
UNKNOWN_COMMIT = "unknown"

type SavedCallback = Callable[[str], None]


class DiffusionPipeError(LoralakeError):
    pass


def ensure_installed() -> None:
    if not (DIFFUSION_PIPE_DIR / TRAIN_SCRIPT).is_file():
        raise DiffusionPipeError(f"diffusion-pipe not found at {DIFFUSION_PIPE_DIR}", hint="run ./install.sh")
    if importlib.util.find_spec("deepspeed") is None:
        raise DiffusionPipeError(
            f"deepspeed not found in {sys.executable}",
            hint="run ./install.sh or activate conda environment: conda activate loralake",
        )


def installed_commit() -> str:
    try:
        result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=DIFFUSION_PIPE_DIR,
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return UNKNOWN_COMMIT


def subprocess_environment() -> dict[str, str]:
    return {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
            "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1"}


@dataclass(frozen=True)
class TrainingState:
    session_dir_name: str
    step: int


def _state_step(directory_name: str) -> int | None:
    match = STATE_DIR.match(Path(directory_name).name)
    return int(match[1]) if match else None


def _latest_files(layout: RunLayout) -> list[Path]:
    return list(layout.checkpoints.glob(f"*/{LATEST_FILE}"))


def latest_training_state(layout: RunLayout) -> TrainingState | None:
    states = []
    for latest in _latest_files(layout):
        state_dir_name = latest.read_text(encoding="utf-8").strip()
        step = _state_step(state_dir_name)
        if step is not None and (latest.parent / state_dir_name).is_dir():
            states.append((latest.stat().st_mtime, TrainingState(latest.parent.name, step)))
    return max(states, key=lambda modified_and_state: modified_and_state[0])[1] if states else None


def prune_superseded_training_states(layout: RunLayout) -> None:
    for latest in _latest_files(layout):
        latest_step = _state_step(latest.read_text(encoding="utf-8").strip())
        if latest_step is None:
            continue
        for state_dir in latest.parent.glob(STATE_DIR_GLOB):
            step = _state_step(state_dir.name)
            if step is not None and step < latest_step and state_dir.is_dir():
                shutil.rmtree(state_dir, ignore_errors=True)


def remove_training_states(layout: RunLayout) -> None:
    for state_dir in layout.checkpoints.glob(f"*/{STATE_DIR_GLOB}"):
        shutil.rmtree(state_dir)
    for latest in _latest_files(layout):
        latest.unlink()


def nan_event_files(layout: RunLayout) -> set[Path]:
    return set(layout.nan_events.glob("*.json"))


def _save_label(adapter_dir_name: str) -> str:
    match = ADAPTER_DIR.match(adapter_dir_name)
    if match and match[1] == STEP_ADAPTER_DIR_PREFIX:
        return f"step {int(match[2]):,}"
    return adapter_dir_name


@dataclass(frozen=True)
class RemovedCaches:
    directories: int
    size: int


def _cache_lock_file(view_dir: Path) -> Path:
    lock_file = view_dir / CACHE_DIR / CACHE_LOCK_FILE
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    return lock_file


@contextmanager
def caches_in_use(view_dir: Path) -> Iterator[None]:
    with _cache_lock_file(view_dir).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        yield


def _aspect_ratio_in_cache_names(aspect_ratio: float) -> str:
    return f"{round(aspect_ratio, ASPECT_RATIO_DIGITS):.{ASPECT_RATIO_DIGITS}f}"


def _latent_caches_in_use(buckets: BucketPlan) -> set[str]:
    return {f"{LATENT_CACHE_PREFIX}{_aspect_ratio_in_cache_names(ratio)}x{width}x{height}x{IMAGE_FRAMES}"
            for ratio in buckets.aspect_ratios for width, height in buckets.sizes_of(ratio)}


def _caches_of_other_buckets(view_dir: Path, buckets: BucketPlan) -> list[Path]:
    ratios_in_use = set(map(_aspect_ratio_in_cache_names, buckets.aspect_ratios))
    latents_in_use = _latent_caches_in_use(buckets)

    def is_in_use(name: str, ratio: str) -> bool:
        return name in latents_in_use if name.startswith(LATENT_CACHE_PREFIX) else ratio in ratios_in_use

    candidates = [*(view_dir / CACHE_DIR).glob("*/*"), *(view_dir / CACHE_DIR).glob(f"*/{CACHE_METADATA_DIR}/*")]
    return [directory for directory in candidates
            if directory.is_dir() and (bucket := CACHE_OF_A_BUCKET.match(directory.name))
            and not is_in_use(directory.name, bucket[1])]


def _file_lists_of_the_last_training(view_dir: Path) -> list[Path]:
    return [file for pattern in FILE_LIST_CACHES
            for file in (view_dir / CACHE_DIR).glob(f"*/{CACHE_METADATA_DIR}/{pattern}")]


def _remove_stale_caches_unlocked(view_dir: Path, buckets: BucketPlan) -> RemovedCaches:
    for file in _file_lists_of_the_last_training(view_dir):
        file.unlink()
    unused = _caches_of_other_buckets(view_dir, buckets)
    size = sum(map(folder_size, unused))
    for directory in unused:
        shutil.rmtree(directory)
    return RemovedCaches(len(unused), size)


@contextmanager
def _try_exclusive_lock(view_dir: Path) -> Iterator[IO[str] | None]:
    with _cache_lock_file(view_dir).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
            return
        yield lock


def remove_stale_caches(view_dir: Path, buckets: BucketPlan) -> RemovedCaches | None:
    with _try_exclusive_lock(view_dir) as lock:
        return None if lock is None else _remove_stale_caches_unlocked(view_dir, buckets)


@contextmanager
def exclusive_view_access(view_dir: Path) -> Iterator[bool]:
    with _try_exclusive_lock(view_dir) as lock:
        yield lock is not None


@contextmanager
def prepare_and_hold_view(view_dir: Path, prepare: Callable[[], None],
                          buckets: BucketPlan) -> Iterator[RemovedCaches | None]:
    with _try_exclusive_lock(view_dir) as lock:
        if lock is None:
            yield None
            return
        prepare()
        removed = _remove_stale_caches_unlocked(view_dir, buckets)
        fcntl.flock(lock, fcntl.LOCK_SH)
        yield removed


class SaveWatcher:
    def __init__(self, layout: RunLayout, on_saved: SavedCallback | None) -> None:
        self.layout = layout
        self.on_saved = on_saved
        self.unannounced_save: str | None = None

    def handle(self, event: LogEvent | None) -> None:
        match event:
            case SavingLora(directory):
                self.unannounced_save = _save_label(directory)
            case SavingState():
                self.unannounced_save = self.unannounced_save or "checkpoint"
            # diffusion-pipe 保存完 LoRA 和训练状态才开始下一步（或者被 guard.py 暂停），所以这些输出说明保存完了
            case StepFinished() | GuardStepLogged() | PausedForPreviews():
                prune_superseded_training_states(self.layout)
                if self.unannounced_save and self.on_saved is not None:
                    self.on_saved(self.unannounced_save)
                self.unannounced_save = None


def run_training(layout: RunLayout, resume_from: TrainingState | None, keep_existing_log: bool,
                 on_event: Callable[[LogEvent | None], None]) -> int:
    command = [*DEEPSPEED, "--num_gpus=1", str(GUARD_SCRIPT), "--deepspeed", "--config", str(layout.train_config)]
    if resume_from is not None:
        command += ["--resume_from_checkpoint", resume_from.session_dir_name]
    with layout.log.open("ab" if keep_existing_log else "wb") as log:
        process = subprocess.Popen(command, cwd=DIFFUSION_PIPE_DIR, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, env=subprocess_environment())
        if process.stdout is None:
            raise DiffusionPipeError("failed to capture training process stdout")
        unfinished_line = b""
        try:
            while chunk := os.read(process.stdout.fileno(), READ_CHUNK):
                log.write(chunk)
                log.flush()
                *lines, unfinished_line = re.split(rb"[\r\n]", unfinished_line + chunk)
                for line in lines:
                    on_event(parse_line(line.decode("utf-8", "replace")))
            return process.wait()
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            raise


@dataclass(frozen=True)
class CollectedAdapter:
    path: Path
    step: int | None


def collect_adapters(layout: RunLayout, final_step: int) -> list[CollectedAdapter]:
    collected: list[CollectedAdapter] = []
    for adapter in sorted(layout.checkpoints.glob(f"*/*/{ADAPTER_FILE}")):
        match = ADAPTER_DIR.match(adapter.parent.name)
        if match is None or (adapter.parent / ADAPTER_BEING_WRITTEN_MARKER).exists():
            continue
        saved_at = int(match[2])
        is_step = match[1] == STEP_ADAPTER_DIR_PREFIX
        is_final = is_step and saved_at == final_step
        target = layout.final_lora if is_final else layout.intermediate_lora(saved_at)
        shutil.move(adapter, target)
        collected.append(CollectedAdapter(target, saved_at if is_step else None))
    return collected


def log_tail(log_file: Path, lines: int = LOG_TAIL_LINES) -> str:
    text = strip_ansi(log_file.read_bytes().decode("utf-8", "replace"))
    non_empty = [line for line in re.split(r"[\r\n]+", text) if line.strip()]
    return "\n".join(non_empty[-lines:])
