"""从数据集里选出参与训练的图片：应用 llk --review 的整理结果，按 tag 排除，去重。"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from ..core.dataset import Record
from .curation import Curation
from .dedup import DEFAULT_THRESHOLD, DedupResult, deduplicate
from .tags import all_tags


@dataclass(frozen=True)
class SelectOptions:
    """预设 preprocess 一节里决定选图的部分（其余的键是 caption 的选项，见 anima.py）。"""
    exclude_images: frozenset[str] = frozenset()  # 带这些 tag 的图片不参与训练
    dedup: bool = True
    dedup_threshold: int = DEFAULT_THRESHOLD  # 疑似重复的 pHash 距离上限，见 dedup.py


@dataclass
class Selection:
    records: list[Record] = field(default_factory=list)
    excluded_count: int = 0
    hits_by_tag: dict[str, int] = field(default_factory=dict)
    dropped_count: int = 0
    edited_count: int = 0
    dedup: DedupResult | None = None


def select_records(records: Iterable[Record], exclude_images: frozenset[str]) -> Selection:
    selection = Selection()
    for record in records:
        if hits := all_tags(record) & exclude_images:
            selection.excluded_count += 1
            for tag in hits:
                selection.hits_by_tag[tag] = selection.hits_by_tag.get(tag, 0) + 1
        else:
            selection.records.append(record)
    return selection


def select_and_dedup(dataset_dir: Path, records: Iterable[Record], options: SelectOptions) -> Selection:
    """先应用 llk --review 的整理结果（改过的 tag），再按 tag 排除、去重，最后去掉人工丢弃的图片。"""
    curation = Curation.load(dataset_dir)
    selection = select_records((curation.apply(record) for record in records), options.exclude_images)
    if options.dedup and selection.records:
        selection.dedup = deduplicate(dataset_dir, selection.records, curation.reviewed, curation.dropped,
                                      options.dedup_threshold)
        selection.records = selection.dedup.records
    kept = [record for record in selection.records if record.key not in curation.dropped]
    selection.dropped_count = len(selection.records) - len(kept)
    selection.edited_count = sum(record.key in curation.tags for record in kept)
    selection.records = kept
    return selection
