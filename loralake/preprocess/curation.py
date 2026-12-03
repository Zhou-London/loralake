import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Self, TypedDict

from ..core.dataset import TAG_CATEGORIES, Record, TagsByCategory
from ..core.files import write_text_atomically
from ..core.jsonio import parse_json
from .tags import canonical_tag

REVIEW_FILE = "review.json"
LEGACY_REVIEW_FILE = "duplicates.json"

type KeyPair = tuple[str, str]


class ReviewJson(TypedDict, total=False):
    dropped: list[str]
    reviewed: list[list[str]]
    tags: dict[str, TagsByCategory]
    rejected_tags: dict[str, list[str]]


def ordered_pair(a: str, b: str) -> KeyPair:
    return (a, b) if a < b else (b, a)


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


@dataclass
class Curation:
    dropped_keys: set[str] = field(default_factory=set)
    confirmed_pairs: set[KeyPair] = field(default_factory=set)
    edited_tags: dict[str, TagsByCategory] = field(default_factory=dict)
    rejected_tags: dict[str, set[str]] = field(default_factory=dict)

    @classmethod
    def load(cls, dataset_dir: Path) -> Self:
        existing = next((path for name in (REVIEW_FILE, LEGACY_REVIEW_FILE) if (path := dataset_dir / name).exists()),
                        None)
        if existing is None:
            return cls()
        data = parse_json(existing.read_text(encoding="utf-8"), ReviewJson)
        return cls(dropped_keys=set(data.get("dropped", [])),
                   confirmed_pairs={ordered_pair(a, b) for a, b in data.get("reviewed", [])},
                   edited_tags={key: normalize_tags(tags) for key, tags in data.get("tags", {}).items()},
                   rejected_tags={key: set(tags) for key, tags in data.get("rejected_tags", {}).items()})

    def save(self, dataset_dir: Path) -> None:
        data: ReviewJson = {"dropped": sorted(self.dropped_keys),
                            "reviewed": sorted([a, b] for a, b in self.confirmed_pairs),
                            "tags": dict(sorted(self.edited_tags.items())),
                            "rejected_tags": {key: sorted(tags) for key, tags in sorted(self.rejected_tags.items())}}
        write_text_atomically(dataset_dir / REVIEW_FILE, json.dumps(data, ensure_ascii=False, indent=1) + "\n")
        (dataset_dir / LEGACY_REVIEW_FILE).unlink(missing_ok=True)

    def with_edited_tags(self, record: Record) -> Record:
        tags = self.edited_tags.get(record.key)
        return record if tags is None else replace(record, tags=tags)

    def edit_tags(self, original: Record, tags: Mapping[str, Iterable[str]]) -> None:
        normalized = normalize_tags(tags)
        if normalized == normalize_tags(original.tags):
            self.edited_tags.pop(original.key, None)
        else:
            self.edited_tags[original.key] = normalized

    def reject_tags(self, key: str, tags: Iterable[str], rejected: bool) -> None:
        remaining = self.rejected_tags.get(key, set()) | set(tags) if rejected else (
            self.rejected_tags.get(key, set()) - set(tags))
        if remaining:
            self.rejected_tags[key] = remaining
        else:
            self.rejected_tags.pop(key, None)

    def has_confirmed(self, pairs: Iterable[KeyPair]) -> bool:
        return all(pair in self.confirmed_pairs for pair in pairs)
