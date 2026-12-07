import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Self, TypedDict

from ..core.dataset import Record
from ..core.errors import LoralakeError
from ..core.files import write_text_atomically
from ..core.jsonio import parse_json
from ..core.net import Progress, RemoteFile
from .curation import Curation
from .fingerprint import file_signature
from .tags import QUALITY_CATEGORY, canonical_tag

REPO_AT_A_FIXED_COMMIT = ("https://huggingface.co/NeoChen1024/aesthetic-shadow-v2-backup/resolve/"
                          "87b428deaba5c7ceae0e32d93c9d86e6df9ef07e")
WEIGHTS_FILE = "model.safetensors"
MODEL_FILES = {
    WEIGHTS_FILE: RemoteFile(f"{REPO_AT_A_FIXED_COMMIT}/{WEIGHTS_FILE}",
                             sha256="7e272b91db321fcaa28aa4aa7c2b3403a1a2839be484d2ecb30ee599071ee43e"),
}
SCORE_FILE = ".aesthetic_cache.json"
SCORE_VERSION = 1
SCORE_DECIMALS = 4
# aesthetic-shadow-v2（Animagine XL 3.1）的固定四档阈值：> 0.71、> 0.45、> 0.27、<= 0.27
QUALITY_THRESHOLDS = (0.71, 0.45, 0.27)
DEFAULT_QUALITY_TAGS = ("very aesthetic", "aesthetic", "displeasing", "very displeasing")
QUALITY_TIER_COUNT = len(QUALITY_THRESHOLDS) + 1

type QualityTiers = tuple[str, ...]


class AestheticError(LoralakeError):
    pass


class ImageAesthetic(TypedDict):
    sig: str
    score: float


class AestheticsJson(TypedDict):
    version: int
    images: dict[str, ImageAesthetic]


def model_dir(cache_dir: Path) -> Path:
    return cache_dir / "aesthetic_shadow_v2"


def model_files_to_download(cache_dir: Path) -> dict[Path, RemoteFile]:
    return {file: remote for name, remote in MODEL_FILES.items() if not (file := model_dir(cache_dir) / name).exists()}


def quality_tier_for(score: float, thresholds: tuple[float, ...] = QUALITY_THRESHOLDS) -> int:
    for index, threshold in enumerate(thresholds, start=1):
        if score > threshold:
            return index
    return len(thresholds) + 1


def quality_tag_for(score: float, quality_tags: QualityTiers = DEFAULT_QUALITY_TAGS,
                    thresholds: tuple[float, ...] = QUALITY_THRESHOLDS) -> str:
    return quality_tags[quality_tier_for(score, thresholds) - 1].strip()


def split_quality_parts(raw: str) -> list[str]:
    return list(dict.fromkeys(part.strip() for part in raw.replace("，", ",").split(",") if part.strip()))


def normalize_quality_tier(raw: str) -> str:
    return ", ".join(split_quality_parts(raw))


def canonical_quality_tags(raw: str) -> list[str]:
    return list(dict.fromkeys(tag for part in split_quality_parts(raw) if (tag := canonical_tag(part))))


def tier_score_ranges(thresholds: tuple[float, ...] = QUALITY_THRESHOLDS) -> list[str]:
    if not thresholds:
        return ["0 – 1"]
    ranges = [f"> {thresholds[0]:g}"]
    for upper, lower in zip(thresholds, thresholds[1:]):
        ranges.append(f"{lower:g} – {upper:g}")
    ranges.append(f"≤ {thresholds[-1]:g}")
    return ranges


@dataclass
class AestheticScores:
    of_image: dict[str, ImageAesthetic] = field(default_factory=dict)

    @classmethod
    def load(cls, dataset_dir: Path) -> Self:
        try:
            saved = parse_json((dataset_dir / SCORE_FILE).read_text(encoding="utf-8"), AestheticsJson)
            if saved["version"] == SCORE_VERSION:
                return cls(saved["images"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return cls()

    def save(self, dataset_dir: Path) -> None:
        saved: AestheticsJson = {"version": SCORE_VERSION, "images": self.of_image}
        write_text_atomically(dataset_dir / SCORE_FILE,
                              json.dumps(saved, ensure_ascii=False, separators=(",", ":")))

    def of(self, key: str, image: Path) -> float | None:
        entry = self.of_image.get(key)
        return float(entry["score"]) if entry and entry["sig"] == file_signature(image) else None

    def for_record(self, dataset_dir: Path, record: Record) -> float | None:
        return self.of(record.key, dataset_dir / record.file)


@dataclass(frozen=True)
class QualityTags:
    dataset_dir: Path
    scores: AestheticScores
    quality_tags: QualityTiers = DEFAULT_QUALITY_TAGS
    curation: Curation | None = None
    thresholds: tuple[float, ...] = QUALITY_THRESHOLDS

    @classmethod
    def of(cls, dataset_dir: Path,
           quality_tags: QualityTiers = DEFAULT_QUALITY_TAGS,
           enabled: bool = False,
           curation: Curation | None = None,
           thresholds: tuple[float, ...] = QUALITY_THRESHOLDS) -> Self | None:
        if not enabled:
            return None
        active_curation = Curation.load(dataset_dir) if curation is None else curation
        return cls(dataset_dir, AestheticScores.load(dataset_dir), quality_tags, active_curation, thresholds)

    @property
    def tier_count(self) -> int:
        return len(self.quality_tags)

    def raw_of_tier(self, tier: int) -> str:
        if 1 <= tier <= len(self.quality_tags):
            return normalize_quality_tier(self.quality_tags[tier - 1])
        return ""

    def score_for(self, record: Record) -> float | None:
        return self.scores.for_record(self.dataset_dir, record)

    def default_tier_for(self, record: Record) -> int | None:
        score = self.score_for(record)
        return None if score is None else quality_tier_for(score, self.thresholds)

    def default_raw_for(self, record: Record) -> str | None:
        tier = self.default_tier_for(record)
        return None if tier is None else self.raw_of_tier(tier)

    def is_edited(self, record: Record) -> bool:
        return self.curation is not None and record.key in self.curation.edited_quality

    def tier_for(self, record: Record) -> int | None:
        if self.curation is not None and record.key in self.curation.edited_quality:
            override = self.curation.edited_quality[record.key]
            if isinstance(override, int):
                return override if 0 <= override <= len(self.quality_tags) else self.default_tier_for(record)
            normalized = normalize_quality_tier(override)
            if not normalized:
                return 0
            for tier in range(1, len(self.quality_tags) + 1):
                if self.raw_of_tier(tier) == normalized:
                    return tier
            return None
        return self.default_tier_for(record)

    def raw_for(self, record: Record) -> str | None:
        if self.curation is not None and record.key in self.curation.edited_quality:
            override = self.curation.edited_quality[record.key]
            if isinstance(override, int):
                return (self.raw_of_tier(override)
                        if 0 <= override <= len(self.quality_tags)
                        else self.default_raw_for(record))
            return normalize_quality_tier(override)
        return self.default_raw_for(record)

    def tags_for(self, record: Record) -> list[str]:
        raw = self.raw_for(record)
        return canonical_quality_tags(raw) if raw else []

    def added_to(self, record: Record) -> Record:
        tags = self.tags_for(record)
        return replace(record, tags={**record.tags, QUALITY_CATEGORY: tags}) if tags else record


def images_without_aesthetic_score(dataset_dir: Path, paths: Mapping[str, Path]) -> list[str]:
    scores = AestheticScores.load(dataset_dir)
    return [key for key, path in paths.items() if scores.of(key, path) is None]


def score_new_images(dataset_dir: Path, paths: Mapping[str, Path], cache_dir: Path, on_progress: Progress) -> None:
    scores = AestheticScores.load(dataset_dir)
    new = [key for key, path in paths.items() if scores.of(key, path) is None]
    if not new:
        return
    try:
        from . import aesthetic_model
    except ImportError as e:
        raise AestheticError("美学打分需要 PyTorch 和 safetensors",
                             hint="训练环境里已经带有，在那个环境里运行即可") from e

    scored = 0
    try:
        for batch in aesthetic_model.hq_probabilities([paths[key] for key in new],
                                                      model_dir(cache_dir) / WEIGHTS_FILE):
            for key, score in zip(new[scored:scored + len(batch)], batch):
                scores.of_image[key] = {
                    "sig": file_signature(paths[key]),
                    "score": round(float(score), SCORE_DECIMALS),
                }
            scored += len(batch)
            on_progress(scored, len(new))
    except aesthetic_model.OutOfMemoryError as e:
        raise AestheticError("显存不够，美学打分没有做完",
                             hint="等显卡空出来后重新运行，已经打过分的图片不会重算") from e
    finally:
        if scored:
            scores.save(dataset_dir)
