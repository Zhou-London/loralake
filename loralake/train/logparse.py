import re
from dataclasses import dataclass
from enum import Enum

from . import guard

ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
STEP_FINISHED = re.compile(r"steps: (\d+) loss: (\S+)")
GUARD_STEP = re.compile(re.escape(guard.LOG_PREFIX)
                        + r" step (\d+) (?:epoch (\d+) )?.*?grad_norm (\S+)(?: lora_max \S+(?: d (\S+))? t (\S+))?")
GUARD_PAUSED = re.compile(re.escape(guard.LOG_PREFIX) + r" paused step (\d+)")
GUARD_SKIPPED = re.compile(re.escape(guard.LOG_PREFIX) + r" skipped step (\d+)")
DATASET_LOADING = re.compile(r"Grouped metadata is not cached|Found grouped metadata cache")
ENCODING_STARTED = re.compile(r"caching (latents|text embeddings): (?![\[(])")
ENCODING_BUCKET = re.compile(r"caching (latents|text embeddings): [\[(]([0-9.]+),(?: (\d+), (\d+),)?")
CACHE_LENGTH = re.compile(r"\[CACHE\] Existing cache length: (\d+)")
SAVING_LORA = re.compile(r"Saving model to directory (\S+)")
SAVING_STATE = re.compile(r"Checkpoint (global_step\d+) is about to be saved")
TQDM_BAR = re.compile(r"(\d+)/(\d+) \[")
TQDM_BAR_MARKERS = ("%|", "it/s]", "s/it]")
TIMESTAMP_AND_LEVEL = re.compile(
    r"^\s*(?:\[[^]]*\]\s*)*(?:\[?(?:INFO|WARNING|ERROR|DEBUG)\]?\s*)?(?:\[[^]]*\]\s*)*")


class Encoded(Enum):
    IMAGES = "latents"
    CAPTIONS = "text embeddings"


@dataclass(frozen=True)
class StepFinished:
    step: int
    loss: str


@dataclass(frozen=True)
class GuardStepLogged:
    epoch: int | None
    grad_norm: str
    # 这一步 batch 里每个样本的时间步，和日志里一样用逗号隔开
    timesteps: str = guard.NO_TIMESTEPS
    # 优化器估计的步长，只有 Prodigy 这类自己估计步长的优化器有
    step_size_estimate: str | None = None


@dataclass(frozen=True)
class PausedForPreviews:
    pass


@dataclass(frozen=True)
class UpdateSkipped:
    step: int


@dataclass(frozen=True)
class DatasetLoading:
    pass


@dataclass(frozen=True)
class EncodingStarted:
    encoded: Encoded


@dataclass(frozen=True)
class EncodingBucket:
    aspect_ratio: float
    width: str | None
    height: str | None


@dataclass(frozen=True)
class CacheLengthReported:
    length: int


@dataclass(frozen=True)
class SavingLora:
    directory: str


@dataclass(frozen=True)
class SavingState:
    directory: str


@dataclass(frozen=True)
class TqdmBar:
    done: int
    total: int
    label: str | None
    counts_batches_of_one_bucket: bool


@dataclass(frozen=True)
class StatusText:
    text: str


type LogEvent = (StepFinished | GuardStepLogged | PausedForPreviews | UpdateSkipped | DatasetLoading
                 | EncodingStarted | EncodingBucket | CacheLengthReported | SavingLora | SavingState | TqdmBar
                 | StatusText)


def strip_ansi(text: str) -> str:
    return ANSI_ESCAPE.sub("", text)


def _tqdm_bar(done: str, total: str, line: str) -> TqdmBar:
    before_bar = line.split("|")[0]
    before_percent = line.lstrip().split("%")[0]
    return TqdmBar(
        done=int(done), total=int(total),
        label=before_bar.rsplit(":", 1)[0].strip() if ":" in before_bar else None,
        # 编码时的 tqdm 没有前缀；Map / Adding size bucket 等带前缀的是准备工作
        counts_batches_of_one_bucket=not before_percent.strip(" 0123456789"),
    )


def _status_text(line: str) -> StatusText | None:
    if guard.LOG_PREFIX in line:
        return None
    text = TIMESTAMP_AND_LEVEL.sub("", line).strip()
    return StatusText(text) if text and not any(marker in text for marker in TQDM_BAR_MARKERS) else None


def parse_line(raw_line: str) -> LogEvent | None:
    line = strip_ansi(raw_line)
    if match := STEP_FINISHED.search(line):
        return StepFinished(int(match[1]), match[2])
    if match := GUARD_STEP.search(line):
        return GuardStepLogged(int(match[2]) if match[2] else None, match[3], match[5] or guard.NO_TIMESTEPS, match[4])
    if GUARD_PAUSED.search(line):
        return PausedForPreviews()
    if match := GUARD_SKIPPED.search(line):
        return UpdateSkipped(int(match[1]))
    if DATASET_LOADING.search(line):
        return DatasetLoading()
    if match := ENCODING_STARTED.search(line):
        return EncodingStarted(Encoded(match[1]))
    if match := ENCODING_BUCKET.search(line):
        return EncodingBucket(float(match[2]), match[3], match[4])
    if match := CACHE_LENGTH.search(line):
        return CacheLengthReported(int(match[1]))
    if match := SAVING_LORA.search(line):
        return SavingLora(match[1])
    if match := SAVING_STATE.search(line):
        return SavingState(match[1])
    if match := TQDM_BAR.search(line):
        return _tqdm_bar(match[1], match[2], line)
    return _status_text(line)
