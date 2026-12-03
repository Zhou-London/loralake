from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from ..core.dataset import Record
from .curation import Curation
from .dedup import DedupResult, deduplicate
from .missing_tags import MissingTags
from .tags import TagSet


@dataclass(frozen=True)
class SelectOptions:
    exclude_images: TagSet = frozenset()
    dedup: bool = True
    add_missing_tags: bool = True


@dataclass(frozen=True)
class Selection:
    records: list[Record] = field(default_factory=list)
    excluded_count: int = 0
    hits_by_tag: Counter[str] = field(default_factory=Counter)
    dropped_count: int = 0
    edited_count: int = 0
    dedup: DedupResult | None = None
    images_without_predicted_tags: int = 0


def select_and_dedup(dataset_dir: Path, records: Iterable[Record], options: SelectOptions) -> Selection:
    as_downloaded = list(records)
    curation = Curation.load(dataset_dir)
    missing_tags = MissingTags.of(dataset_dir, curation)
    curated = [missing_tags.added_to(record) if options.add_missing_tags else curation.with_edited_tags(record)
               for record in as_downloaded]
    excluding_hits = [record.all_tags & options.exclude_images for record in curated]
    candidates = [record for record, hits in zip(curated, excluding_hits) if not hits]

    dedup = None
    if options.dedup and candidates:
        dedup = deduplicate(dataset_dir, candidates, curation.confirmed_pairs, curation.dropped_keys)
        candidates = dedup.records
    kept = [record for record in candidates if record.key not in curation.dropped_keys]
    return Selection(
        records=kept,
        excluded_count=sum(map(bool, excluding_hits)),
        hits_by_tag=Counter(tag for hits in excluding_hits for tag in hits),
        dropped_count=len(candidates) - len(kept),
        edited_count=sum(record.key in curation.edited_tags for record in kept),
        dedup=dedup,
        images_without_predicted_tags=sum(
            options.add_missing_tags and not missing_tags.has_prediction_for(record) for record in kept),
    )
