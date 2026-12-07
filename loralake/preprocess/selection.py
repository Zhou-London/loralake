from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

from ..core.dataset import Record
from ..core.images import try_image_size
from .aesthetic import QualityTags
from .curation import Curation, SelectOptions
from .dedup import DedupResult, deduplicate
from .missing_tags import MissingTags
from .tags import tags_matching


@dataclass(frozen=True)
class Selection:
    records: list[Record] = field(default_factory=list)
    excluded_count: int = 0
    hits_by_tag: Counter[str] = field(default_factory=Counter)
    images_without_required_tag: Counter[str] = field(default_factory=Counter)
    dropped_count: int = 0
    edited_count: int = 0
    dedup: DedupResult | None = None
    images_without_predicted_tags: int = 0
    images_without_quality_score: int = 0


# --review 的页面和 -p / -t 都用下面几个函数决定一张图用不用、带哪些 tag，两边的结果因此相同


def with_curated_tags(as_downloaded: Record, options: SelectOptions, missing_tags: MissingTags,
                      quality_tags: QualityTags | None = None) -> Record:
    curated = (missing_tags.added_to(as_downloaded)
               if options.add_missing_tags
               else missing_tags.curation.with_edited_tags(as_downloaded))
    return quality_tags.added_to(curated) if quality_tags is not None else curated


def tags_that_exclude(curated: Record, options: SelectOptions) -> set[str]:
    tags = curated.all_tags
    return {tag for excluding in options.exclude_images for tag in tags_matching(excluding, tags)}


def is_below_min_size(record: Record, options: SelectOptions, dataset_dir: Path | None = None) -> bool:
    if options.min_size <= 0:
        return False
    width, height = record.width, record.height
    if (width <= 0 or height <= 0) and dataset_dir is not None:
        measured = try_image_size(dataset_dir / record.file)
        if measured is not None:
            width, height = measured
    return width > 0 and height > 0 and width * height < options.min_size**2


def exclusion_reasons(curated: Record, options: SelectOptions, dataset_dir: Path | None = None) -> set[str]:
    reasons = tags_that_exclude(curated, options)
    if is_below_min_size(curated, options, dataset_dir):
        reasons.add(f"<{options.min_size}px")
    return reasons


def required_tags_missing(curated: Record, options: SelectOptions) -> set[str]:
    tags = curated.all_tags
    return {required for required in options.include_images if not tags_matching(required, tags)}


def is_excluded(curated: Record, options: SelectOptions, dataset_dir: Path | None = None) -> bool:
    return bool(exclusion_reasons(curated, options, dataset_dir) or required_tags_missing(curated, options))


def find_duplicates(dataset_dir: Path, curated: list[Record], excluded_keys: set[str], curation: Curation,
                    options: SelectOptions) -> DedupResult | None:
    if not options.dedup or not curated:
        return None
    # 一组疑似重复里只剩一张没被丢弃或排除时不用再确认
    return deduplicate(dataset_dir, curated, curation.confirmed_pairs, curation.dropped_keys | excluded_keys)


def select_and_dedup(dataset_dir: Path, records: Iterable[Record], options: SelectOptions,
                     quality_tags: QualityTags | None = None) -> Selection:
    curation = Curation.load(dataset_dir)
    if quality_tags is not None and quality_tags.curation is None:
        quality_tags = replace(quality_tags, curation=curation)
    missing_tags = MissingTags.of(dataset_dir, curation)
    curated = [with_curated_tags(record, options, missing_tags, quality_tags) for record in records]
    excluded_keys = {record.key for record in curated if is_excluded(record, options, dataset_dir)}

    dedup = find_duplicates(dataset_dir, curated, excluded_keys, curation, options)
    not_duplicates = curated if dedup is None else dedup.records
    excluded = [record for record in not_duplicates if record.key in excluded_keys]
    candidates = [record for record in not_duplicates if record.key not in excluded_keys]
    kept = [record for record in candidates if record.key not in curation.dropped_keys]
    return Selection(
        records=kept,
        excluded_count=len(excluded),
        hits_by_tag=Counter(reason for record in excluded for reason in exclusion_reasons(record, options, dataset_dir)),
        images_without_required_tag=Counter(
            tag for record in excluded for tag in required_tags_missing(record, options)),
        dropped_count=len(candidates) - len(kept),
        edited_count=sum(
            record.key in curation.edited_tags or record.key in curation.edited_quality for record in kept),
        dedup=dedup,
        images_without_predicted_tags=sum(
            options.add_missing_tags and not missing_tags.has_prediction_for(record) for record in kept),
        images_without_quality_score=sum(
            quality_tags is not None and quality_tags.raw_for(record) is None for record in kept),
    )
