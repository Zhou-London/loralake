import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, NotRequired, Self, TypedDict

from ..core.buckets import MAX_BUCKETS
from ..core.dataset import TAG_CATEGORIES, TagsByCategory
from ..core.files import write_text_atomically
from ..core.jsonio import parse_json
from .fingerprint import KeyPair
from .tags import canonical_tag, split_quality_parts

REVIEW_FILE = "review.json"
LEGACY_REVIEW_FILE = "duplicates.json"
REVIEW_VERSION = 2

type QualityOverride = int | str
type ActionCommands = tuple[str, ...]
type DedupMode = bool | Literal["auto"]
type LogoCleanMode = Literal["off", "mask", "inpaint_and_mask"]

DEDUP_AUTO: Literal["auto"] = "auto"
LOGO_CLEAN_OFF: Literal["off"] = "off"
LOGO_CLEAN_MASK: Literal["mask"] = "mask"
LOGO_CLEAN_INPAINT_AND_MASK: Literal["inpaint_and_mask"] = "inpaint_and_mask"
LOGO_CLEAN_MODES: tuple[LogoCleanMode, ...] = (
    LOGO_CLEAN_OFF,
    LOGO_CLEAN_MASK,
    LOGO_CLEAN_INPAINT_AND_MASK,
)
DEFAULT_LOGO_CLEAN_MAX_CROP_LOSS = 0.15
MAX_LOGO_CLEAN_CROP_LOSS = 0.5


class BucketOptionsJson(TypedDict, total=False):
    max_buckets: int
    min_bucket_size: int
    ar_buckets: list[float]


class LegacySelectionJson(TypedDict):
    include_images: NotRequired[list[str]]
    exclude_images: list[str]
    min_size: NotRequired[int]
    dedup: bool
    add_missing_tags: bool


class ReviewJson(TypedDict, total=False):
    version: int
    actions: list[str]
    reviewed: list[list[str]]
    buckets: BucketOptionsJson
    dropped: list[str]
    dropped_as_duplicates: list[str]
    tags: dict[str, TagsByCategory]
    quality: dict[str, QualityOverride]
    rejected_tags: dict[str, list[str]]
    selection: LegacySelectionJson


def ordered_pair(a: str, b: str) -> KeyPair:
    return (a, b) if a < b else (b, a)


def _clean_quality_text(text: str) -> str:
    return ", ".join(split_quality_parts(text))


def _parse_quality_override(value: object) -> QualityOverride:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        return _clean_quality_text(value)
    raise ValueError(f"invalid quality value: {value!r}")


def _danbooru_category_rank(category: str) -> tuple[int, str]:
    known = category in TAG_CATEGORIES
    return (TAG_CATEGORIES.index(category) if known else len(TAG_CATEGORIES), category)


def normalize_tags(tags: Mapping[str, Iterable[str]]) -> TagsByCategory:
    seen: set[str] = set()
    normalized: TagsByCategory = {}
    for category in sorted(tags, key=_danbooru_category_rank):
        unseen = []
        for tag in map(canonical_tag, tags[category]):
            if tag and tag not in seen:
                seen.add(tag)
                unseen.append(tag)
        if unseen:
            normalized[category] = unseen
    return normalized


@dataclass(frozen=True)
class SelectOptions:
    actions: ActionCommands = ()
    dedup: DedupMode = True
    add_missing_tags: bool = True
    logo_clean: LogoCleanMode = LOGO_CLEAN_OFF
    logo_clean_max_crop_loss: float = DEFAULT_LOGO_CLEAN_MAX_CROP_LOSS
    subject_crop: bool = False
    subject_crop_min_aspect: float = 1.5
    subject_crop_min_size: int = 768
    subject_crop_max_per_image: int = 2
    subject_crop_keep_original: bool = True

    @property
    def needs_headless_compute(self) -> bool:
        return (
            self.dedup == DEDUP_AUTO
            or self.logo_clean != LOGO_CLEAN_OFF
            or self.subject_crop
        )


@dataclass(frozen=True)
class BucketOptions:
    max_buckets: int = MAX_BUCKETS
    min_bucket_size: int = 0
    ar_buckets: tuple[float, ...] = ()

    @classmethod
    def from_json(cls, data: BucketOptionsJson) -> Self:
        return cls(
            max_buckets=int(data.get("max_buckets", MAX_BUCKETS)),
            min_bucket_size=int(data.get("min_bucket_size", 0)),
            ar_buckets=tuple(float(ratio) for ratio in data.get("ar_buckets", [])),
        )

    def to_json(self) -> BucketOptionsJson:
        result: BucketOptionsJson = {"max_buckets": self.max_buckets, "min_bucket_size": self.min_bucket_size}
        if self.ar_buckets:
            result["ar_buckets"] = list(self.ar_buckets)
        return result


@dataclass(frozen=True)
class LegacyCuration:
    dropped_keys: frozenset[str] = frozenset()
    dropped_as_duplicates: frozenset[str] = frozenset()
    edited_tags: Mapping[str, TagsByCategory] = field(default_factory=dict)
    edited_quality: Mapping[str, QualityOverride] = field(default_factory=dict)
    rejected_tags: Mapping[str, frozenset[str]] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not (
            self.dropped_keys
            or self.dropped_as_duplicates
            or self.edited_tags
            or self.edited_quality
            or self.rejected_tags
        )


@dataclass
class Curation:
    actions: list[str] = field(default_factory=list)
    confirmed_pairs: set[KeyPair] = field(default_factory=set)
    bucket_options: BucketOptions | None = None
    legacy: LegacyCuration | None = None

    @classmethod
    def load(cls, dataset_dir: Path) -> Self:
        existing = next(
            (path for name in (REVIEW_FILE, LEGACY_REVIEW_FILE) if (path := dataset_dir / name).exists()),
            None,
        )
        if existing is None:
            return cls()
        data = parse_json(existing.read_text(encoding="utf-8"), ReviewJson)
        buckets = data.get("buckets")
        confirmed = {ordered_pair(a, b) for a, b in data.get("reviewed", [])}
        bucket_options = None if buckets is None else BucketOptions.from_json(buckets)
        if "actions" in data:
            return cls(
                actions=list(data.get("actions", [])),
                confirmed_pairs=confirmed,
                bucket_options=bucket_options,
            )
        legacy = LegacyCuration(
            dropped_keys=frozenset(data.get("dropped", [])),
            dropped_as_duplicates=frozenset(data.get("dropped_as_duplicates", [])),
            edited_tags={key: normalize_tags(tags) for key, tags in data.get("tags", {}).items()},
            edited_quality={
                key: _parse_quality_override(value)
                for key, value in data.get("quality", {}).items()
            },
            rejected_tags={key: frozenset(tags) for key, tags in data.get("rejected_tags", {}).items()},
        )
        return cls(
            actions=[],
            confirmed_pairs=confirmed,
            bucket_options=bucket_options,
            legacy=None if legacy.is_empty else legacy,
        )

    def save(self, dataset_dir: Path) -> None:
        data: ReviewJson = {
            "version": REVIEW_VERSION,
            "actions": list(self.actions),
            "reviewed": sorted([a, b] for a, b in self.confirmed_pairs),
        }
        if self.bucket_options is not None:
            data["buckets"] = self.bucket_options.to_json()
        write_text_atomically(dataset_dir / REVIEW_FILE, json.dumps(data, ensure_ascii=False, indent=1) + "\n")
        (dataset_dir / LEGACY_REVIEW_FILE).unlink(missing_ok=True)

    def has_confirmed(self, pairs: Iterable[KeyPair]) -> bool:
        return all(pair in self.confirmed_pairs for pair in pairs)
