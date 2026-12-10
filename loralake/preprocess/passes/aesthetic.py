import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Self, TypedDict

from ...core.dataset import Record
from ...core.errors import LoralakeError
from ...core.files import write_text_atomically
from ...core.jsonio import parse_json
from ...core.net import Progress, RemoteFile, RequestError
from ..fingerprint import file_signature
from ..pipeline import DatasetState, PassRuntime
from ..tags import QUALITY_CATEGORY, canonical_tag, split_quality_parts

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
        write_text_atomically(
            dataset_dir / SCORE_FILE,
            json.dumps(saved, ensure_ascii=False, separators=(",", ":")),
        )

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
    thresholds: tuple[float, ...] = QUALITY_THRESHOLDS

    @classmethod
    def of(cls, dataset_dir: Path,
           quality_tags: QualityTiers = DEFAULT_QUALITY_TAGS,
           enabled: bool = False,
           thresholds: tuple[float, ...] = QUALITY_THRESHOLDS) -> Self | None:
        if not enabled:
            return None
        return cls(dataset_dir, AestheticScores.load(dataset_dir), quality_tags, thresholds)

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

    def tags_for(self, record: Record) -> list[str]:
        raw = self.default_raw_for(record)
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
        raise AestheticError("aesthetic scoring requires PyTorch and safetensors",
                             hint="run inside the training environment") from e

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
        raise AestheticError("out of VRAM during aesthetic scoring",
                             hint="re-run once VRAM is free; already scored images are cached") from e
    finally:
        if scored:
            scores.save(dataset_dir)


@dataclass(frozen=True)
class AestheticPass:
    quality_tags: QualityTiers = DEFAULT_QUALITY_TAGS
    thresholds: tuple[float, ...] = QUALITY_THRESHOLDS
    scores: AestheticScores | None = None
    name: str = "aesthetic"

    def _compute_missing(self, state: DatasetState, runtime: PassRuntime) -> None:
        paths = state.image_paths
        if runtime.cache_dir is None or not images_without_aesthetic_score(state.dataset_dir, paths):
            return
        try:
            if (to_download := model_files_to_download(runtime.cache_dir)) and runtime.ensure_files is not None:
                runtime.ensure_files("aesthetic model", to_download)
            score_new_images(state.dataset_dir, paths, runtime.cache_dir, runtime.progress_callback("aesthetic"))
        except (LoralakeError, RequestError) as e:
            if runtime.on_warning is not None:
                runtime.on_warning(f"aesthetic scoring skipped: {e}")

    def run(self, state: DatasetState, runtime: PassRuntime = PassRuntime()) -> DatasetState:
        if runtime.compute_missing and self.scores is None:
            self._compute_missing(state, runtime)
        active_scores = AestheticScores.load(state.dataset_dir) if self.scores is None else self.scores
        resolver = QualityTags(state.dataset_dir, active_scores, self.quality_tags, self.thresholds)

        quality_scores = dict(state.quality_scores)
        default_tier_by_key = dict(state.default_quality_tier_by_key)
        default_raw_by_key = dict(state.default_quality_raw_by_key)
        quality_tier_by_key = dict(state.quality_tier_by_key)
        quality_raw_by_key = dict(state.quality_raw_by_key)
        missing_keys = set(state.missing_quality_keys)
        updated_records: list[Record] = []
        for record in state.records:
            score = resolver.score_for(record)
            if score is None:
                missing_keys.add(record.key)
                updated_records.append(record)
                continue
            tier = quality_tier_for(score, self.thresholds)
            quality_raw = resolver.raw_of_tier(tier)
            quality_scores[record.key] = score
            default_tier_by_key[record.key] = tier
            default_raw_by_key[record.key] = quality_raw
            quality_tier_by_key[record.key] = tier
            quality_raw_by_key[record.key] = quality_raw
            updated_records.append(resolver.added_to(record))

        return replace(
            state,
            records=tuple(updated_records),
            quality_scores=quality_scores,
            quality_tiers=self.quality_tags,
            quality_thresholds=self.thresholds,
            default_quality_tier_by_key=default_tier_by_key,
            default_quality_raw_by_key=default_raw_by_key,
            quality_tier_by_key=quality_tier_by_key,
            quality_raw_by_key=quality_raw_by_key,
            missing_quality_keys=frozenset(missing_keys),
        )
