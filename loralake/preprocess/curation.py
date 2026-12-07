import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import NotRequired, Self, TypedDict

from ..core.buckets import MAX_BUCKETS
from ..core.dataset import TAG_CATEGORIES, Record, TagsByCategory
from ..core.files import write_text_atomically
from ..core.jsonio import parse_json
from .tags import TagSet, canonical_tag

REVIEW_FILE = "review.json"
LEGACY_REVIEW_FILE = "duplicates.json"

type KeyPair = tuple[str, str]
type QualityOverride = int | str


class SelectionJson(TypedDict):
    include_images: NotRequired[list[str]]
    exclude_images: list[str]
    min_size: NotRequired[int]
    dedup: bool
    add_missing_tags: bool


class BucketOptionsJson(TypedDict, total=False):
    max_buckets: int
    min_bucket_size: int
    ar_buckets: list[float]


class ReviewJson(TypedDict, total=False):
    dropped: list[str]
    dropped_as_duplicates: list[str]
    reviewed: list[list[str]]
    tags: dict[str, TagsByCategory]
    quality: dict[str, QualityOverride]
    rejected_tags: dict[str, list[str]]
    selection: SelectionJson
    buckets: BucketOptionsJson


def ordered_pair(a: str, b: str) -> KeyPair:
    return (a, b) if a < b else (b, a)


def _clean_quality_text(text: str) -> str:
    return ", ".join(part.strip() for part in text.replace("，", ",").split(",") if part.strip())


def _parse_quality_override(value: object) -> QualityOverride:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        return _clean_quality_text(value)
    raise ValueError(f"quality 的值 {value!r} 无效")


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
    # 两个条件里的 tag 都可以带通配符 *；一张图要带齐 include_images 的每一项，且不带 exclude_images 的任何一项
    include_images: TagSet = frozenset()
    exclude_images: TagSet = frozenset()
    # 等效正方形边长下限（width × height >= min_size²），0 表示不限制
    min_size: int = 0
    dedup: bool = True
    add_missing_tags: bool = True

    @classmethod
    def from_json(cls, data: SelectionJson) -> Self:
        return cls(include_images=frozenset(data.get("include_images", [])),
                   exclude_images=frozenset(data["exclude_images"]),
                   min_size=int(data.get("min_size", 0)),
                   dedup=bool(data["dedup"]),
                   add_missing_tags=bool(data["add_missing_tags"]))

    def to_json(self) -> SelectionJson:
        result: SelectionJson = {
            "include_images": sorted(self.include_images),
            "exclude_images": sorted(self.exclude_images),
            "dedup": self.dedup,
            "add_missing_tags": self.add_missing_tags,
        }
        if self.min_size > 0:
            result["min_size"] = self.min_size
        return result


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


@dataclass
class Curation:
    dropped_keys: set[str] = field(default_factory=set)
    # dropped_keys 里在「去重」步骤丢掉的；页面把它们算作已排除，「反选」不动它们
    dropped_as_duplicates: set[str] = field(default_factory=set)
    # 以前的 review.json 没记丢弃的原因，这时是 False，由 --review 按疑似重复的分组补上
    knows_why_dropped: bool = field(default=True, compare=False)
    confirmed_pairs: set[KeyPair] = field(default_factory=set)
    edited_tags: dict[str, TagsByCategory] = field(default_factory=dict)
    edited_quality: dict[str, QualityOverride] = field(default_factory=dict)
    rejected_tags: dict[str, set[str]] = field(default_factory=dict)
    # --review 时生效的筛选条件（页面上改过就是改过之后的），-p / -t 沿用它而不是预设里的；没 --review 过是 None
    reviewed_with: SelectOptions | None = None
    # 在 --review 的「分桶」页面手动调过或合并过的分桶设置，-t 沿用它；没改过是 None
    bucket_options: BucketOptions | None = None

    @classmethod
    def load(cls, dataset_dir: Path) -> Self:
        existing = next((path for name in (REVIEW_FILE, LEGACY_REVIEW_FILE) if (path := dataset_dir / name).exists()),
                        None)
        if existing is None:
            return cls()
        data = parse_json(existing.read_text(encoding="utf-8"), ReviewJson)
        reviewed_with = data.get("selection")
        buckets = data.get("buckets")
        return cls(dropped_keys=set(data.get("dropped", [])),
                   dropped_as_duplicates=set(data.get("dropped_as_duplicates", [])),
                   knows_why_dropped="dropped_as_duplicates" in data,
                   confirmed_pairs={ordered_pair(a, b) for a, b in data.get("reviewed", [])},
                   edited_tags={key: normalize_tags(tags) for key, tags in data.get("tags", {}).items()},
                   edited_quality={
                       key: _parse_quality_override(value)
                       for key, value in data.get("quality", {}).items()
                   },
                   rejected_tags={key: set(tags) for key, tags in data.get("rejected_tags", {}).items()},
                   reviewed_with=None if reviewed_with is None else SelectOptions.from_json(reviewed_with),
                   bucket_options=None if buckets is None else BucketOptions.from_json(buckets))

    def save(self, dataset_dir: Path) -> None:
        data: ReviewJson = {"dropped": sorted(self.dropped_keys),
                            "dropped_as_duplicates": sorted(self.dropped_as_duplicates),
                            "reviewed": sorted([a, b] for a, b in self.confirmed_pairs),
                            "tags": dict(sorted(self.edited_tags.items())),
                            "rejected_tags": {key: sorted(tags) for key, tags in sorted(self.rejected_tags.items())}}
        if self.edited_quality:
            data["quality"] = dict(sorted(self.edited_quality.items()))
        if self.reviewed_with is not None:
            data["selection"] = self.reviewed_with.to_json()
        if self.bucket_options is not None:
            data["buckets"] = self.bucket_options.to_json()
        write_text_atomically(dataset_dir / REVIEW_FILE, json.dumps(data, ensure_ascii=False, indent=1) + "\n")
        (dataset_dir / LEGACY_REVIEW_FILE).unlink(missing_ok=True)

    def drop(self, keys: set[str], as_duplicates: bool) -> None:
        self.dropped_keys |= keys
        if as_duplicates:
            self.dropped_as_duplicates |= keys

    def restore(self, keys: set[str]) -> None:
        self.dropped_keys -= keys
        self.dropped_as_duplicates -= keys

    def with_edited_tags(self, record: Record) -> Record:
        tags = self.edited_tags.get(record.key)
        return record if tags is None else replace(record, tags=tags)

    def edit_tags(self, original: Record, tags: Mapping[str, Iterable[str]]) -> None:
        normalized = normalize_tags(tags)
        if normalized == normalize_tags(original.tags):
            self.edited_tags.pop(original.key, None)
        else:
            self.edited_tags[original.key] = normalized

    def edit_quality(self, key: str, value: QualityOverride | None,
                     default_quality: str | None = None,
                     default_tier: int | None = None) -> None:
        if value is None:
            self.edited_quality.pop(key, None)
            return
        if isinstance(value, str):
            cleaned = _clean_quality_text(value)
            if cleaned == (default_quality or ""):
                self.edited_quality.pop(key, None)
            else:
                self.edited_quality[key] = cleaned
            return
        if value == default_tier or (value == 0 and not default_quality):
            self.edited_quality.pop(key, None)
        else:
            self.edited_quality[key] = value

    def reject_tags(self, key: str, tags: Iterable[str], rejected: bool) -> None:
        remaining = self.rejected_tags.get(key, set()) | set(tags) if rejected else (
            self.rejected_tags.get(key, set()) - set(tags))
        if remaining:
            self.rejected_tags[key] = remaining
        else:
            self.rejected_tags.pop(key, None)

    def has_confirmed(self, pairs: Iterable[KeyPair]) -> bool:
        return all(pair in self.confirmed_pairs for pair in pairs)
