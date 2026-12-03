from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from ..core.dataset import Record
from .curation import Curation
from .dedup import DEFAULT_THRESHOLD, DedupResult, deduplicate
from .tags import TagSet


@dataclass(frozen=True)
class SelectOptions:
    exclude_images: TagSet = frozenset()
    dedup: bool = True
    dedup_threshold: int = DEFAULT_THRESHOLD


@dataclass(frozen=True)
class Selection:
    records: list[Record] = field(default_factory=list)
    excluded_count: int = 0
    hits_by_tag: Counter[str] = field(default_factory=Counter)
    dropped_count: int = 0
    edited_count: int = 0
    dedup: DedupResult | None = None


def select_and_dedup(dataset_dir: Path, records: Iterable[Record], options: SelectOptions) -> Selection:
    curation = Curation.load(dataset_dir)
    curated = [curation.with_edited_tags(record) for record in records]
    excluding_hits = [record.all_tags & options.exclude_images for record in curated]
    candidates = [record for record, hits in zip(curated, excluding_hits) if not hits]

    dedup = None
    if options.dedup and candidates:
        dedup = deduplicate(dataset_dir, candidates, curation.confirmed_pairs, curation.dropped_keys,
                            options.dedup_threshold)
        candidates = dedup.records
    kept = [record for record in candidates if record.key not in curation.dropped_keys]
    return Selection(
        records=kept,
        excluded_count=sum(map(bool, excluding_hits)),
        hits_by_tag=Counter(tag for hits in excluding_hits for tag in hits),
        dropped_count=len(candidates) - len(kept),
        edited_count=sum(record.key in curation.edited_tags for record in kept),
        dedup=dedup,
    )
