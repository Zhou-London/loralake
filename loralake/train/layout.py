from dataclasses import dataclass
from pathlib import Path

from . import guard

LORA_SUFFIX = ".safetensors"
MANIFEST_FILE = "run.json"
BASELINE_STEP = 0


@dataclass(frozen=True)
class RunLayout:
    root: Path

    @property
    def name(self) -> str:
        return self.root.name

    @property
    def manifest(self) -> Path:
        return self.root / MANIFEST_FILE

    @property
    def dataset_config(self) -> Path:
        return self.root / "dataset.toml"

    @property
    def train_config(self) -> Path:
        return self.root / "train.toml"

    @property
    def log(self) -> Path:
        return self.root / "train.log"

    @property
    def step_stats(self) -> Path:
        return self.root / "stats.csv"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def isolated_view(self) -> Path:
        return self.root / "view"

    @property
    def nan_events(self) -> Path:
        return self.checkpoints / guard.EVENTS_DIR

    @property
    def preview_hold(self) -> Path:
        return self.checkpoints / guard.HOLD_FILE

    @property
    def samples(self) -> Path:
        return self.root / "samples"

    @property
    def sample_job(self) -> Path:
        return self.samples / "job.json"

    @property
    def sample_log(self) -> Path:
        return self.samples / "sample.log"

    @property
    def final_lora(self) -> Path:
        return self.root / f"{self.name}{LORA_SUFFIX}"

    def intermediate_lora(self, step_or_epoch: int) -> Path:
        return self.root / f"{self.name}-{step_or_epoch:06d}{LORA_SUFFIX}"

    def loras(self) -> list[Path]:
        return sorted(self.root.glob(f"*{LORA_SUFFIX}"))

    def sample_image(self, lora: Path | None, number: int) -> Path:
        stem = self.intermediate_lora(BASELINE_STEP).stem if lora is None else lora.stem
        return self.samples / f"{stem}-{number}.png"

    def resolved(self) -> "RunLayout":
        return RunLayout(self.root.resolve())
