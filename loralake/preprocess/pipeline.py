from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Protocol, Self

from ..core.dataset import CropBox, Record
from ..core.net import Progress, RemoteFile
from .fingerprint import KeyPair
from .state import Curation, SelectOptions

type Confidences = dict[str, float]
ORIGINAL_EXCLUDE_DETAIL = "original"


@dataclass(frozen=True)
class ExclusionReason:
    source: str
    detail: str


@dataclass(frozen=True)
class ActionOutcome:
    command: str
    source: str
    matched_keys: frozenset[str]
    changed_keys: frozenset[str]
    summary: str


class Relation(Enum):
    SAME_PIXELS = "same_pixels"
    SIMILAR_HASH = "similar_hash"
    SIMILAR_FEATURES = "similar_features"
    SAME_PARENT_POST = "same_parent_post"


@dataclass(frozen=True)
class ReviewGroup:
    keys: list[str]
    pairs: list[KeyPair]
    relations: frozenset[Relation]
    settled: bool


@dataclass(frozen=True)
class DedupResult:
    records: list[Record]
    kept_instead_of: dict[str, str]
    groups: list[ReviewGroup]
    auto_resolved_kept: Mapping[str, str] = field(default_factory=dict)

    @property
    def auto_dropped(self) -> frozenset[str]:
        return frozenset(self.kept_instead_of)

    @property
    def pending(self) -> list[ReviewGroup]:
        return [group for group in self.groups if not group.settled]


@dataclass
class ViewSummary:
    path: Path
    images: int = 0
    linked: int = 0
    copied: int = 0
    captions_written: int = 0
    removed: int = 0


@dataclass(frozen=True)
class CompiledSample:
    fixed: tuple[str, ...] = ()
    shufflable: tuple[str, ...] = ()
    protected_tags: tuple[str, ...] = ()
    mask_path: Path | None = None
    source_path: Path | None = None
    crop_box: CropBox | None = None

    @property
    def caption_text(self) -> str:
        return ", ".join((*self.fixed, *self.shufflable))

    @property
    def prefix_count(self) -> int:
        return len(", ".join(self.fixed).split(", ")) if self.fixed else 0


@dataclass(frozen=True)
class Selection:
    records: list[Record] = field(default_factory=list)
    excluded_count: int = 0
    excluded_by_detail: Counter[str] = field(default_factory=Counter)
    edited_count: int = 0
    dedup: DedupResult | None = None
    images_without_predicted_tags: int = 0
    images_without_quality_score: int = 0
    action_outcomes: tuple[ActionOutcome, ...] = ()


@dataclass(frozen=True)
class PassRuntime:
    cache_dir: Path | None = None
    compute_missing: bool = False
    white_bg_loss_weight: float = 0.25
    ensure_files: Callable[[str, dict[Path, RemoteFile]], None] | None = None
    on_progress: Callable[[str, int, int], None] | None = None
    on_warning: Callable[[str], None] | None = None
    resolve_parent_posts: Callable[[list[Record]], dict[str, int | None]] | None = None
    resolve_current_tag_names: Callable[[list[str]], dict[str, str | None]] | None = None

    def progress_callback(self, label: str) -> Progress:
        callback = self.on_progress
        if callback is None:
            return lambda _done, _total: None
        return lambda done, total: callback(label, done, total)


@dataclass(frozen=True)
class DatasetState:
    dataset_dir: Path
    raw_records: tuple[Record, ...]
    records: tuple[Record, ...]
    curation: Curation
    options: SelectOptions
    suggested_tags: Mapping[str, Confidences] = field(default_factory=dict)
    missing_tagger_keys: frozenset[str] = frozenset()
    quality_scores: Mapping[str, float] = field(default_factory=dict)
    quality_tiers: tuple[str, ...] = ()
    quality_thresholds: tuple[float, ...] = ()
    default_quality_tier_by_key: Mapping[str, int] = field(default_factory=dict)
    default_quality_raw_by_key: Mapping[str, str] = field(default_factory=dict)
    quality_tier_by_key: Mapping[str, int] = field(default_factory=dict)
    quality_raw_by_key: Mapping[str, str] = field(default_factory=dict)
    quality_edited_keys: frozenset[str] = frozenset()
    missing_quality_keys: frozenset[str] = frozenset()
    detected_white_bg_keys: frozenset[str] = frozenset()
    transparent_background_keys: frozenset[str] = frozenset()
    detected_mask_paths: Mapping[str, Path] = field(default_factory=dict)
    white_bg_override: Mapping[str, bool] = field(default_factory=dict)
    mask_paths: Mapping[str, Path] = field(default_factory=dict)
    cleaned_image_paths: Mapping[str, Path] = field(default_factory=dict)
    logo_mask_paths: Mapping[str, Path] = field(default_factory=dict)
    excluded_reasons: Mapping[str, frozenset[ExclusionReason]] = field(default_factory=dict)
    removed_tags_by_key: Mapping[str, frozenset[str]] = field(default_factory=dict)
    added_tags_by_key: Mapping[str, Mapping[str, tuple[str, ...]]] = field(default_factory=dict)
    edited_keys: frozenset[str] = frozenset()
    action_outcomes: tuple[ActionOutcome, ...] = ()
    dedup: DedupResult | None = None
    compiled: Mapping[str, CompiledSample] = field(default_factory=dict)
    view_summary: ViewSummary | None = None

    @classmethod
    def from_records(
        cls,
        dataset_dir: Path,
        records: Iterable[Record],
        curation: Curation | None = None,
        options: SelectOptions = SelectOptions(),
    ) -> Self:
        active_curation = Curation.load(dataset_dir) if curation is None else curation
        raw = tuple(records)
        return cls(
            dataset_dir=dataset_dir,
            raw_records=raw,
            records=raw,
            curation=active_curation,
            options=options,
        )

    @property
    def image_paths(self) -> dict[str, Path]:
        return {record.key: self.dataset_dir / record.file for record in self.raw_records}

    @property
    def excluded_keys(self) -> frozenset[str]:
        return frozenset(key for key, reasons in self.excluded_reasons.items() if reasons)

    @property
    def active_records(self) -> tuple[Record, ...]:
        if self.dedup is None:
            return self.records
        return tuple(self.dedup.records)

    @property
    def kept_records(self) -> tuple[Record, ...]:
        excluded = self.excluded_keys
        return tuple(record for record in self.active_records if record.key not in excluded)

    def is_excluded_original_only(self, key: str) -> bool:
        reasons = self.excluded_reasons.get(key)
        return bool(reasons) and reasons is not None and all(
            reason.detail == ORIGINAL_EXCLUDE_DETAIL for reason in reasons
        )

    @property
    def crop_parent_records(self) -> tuple[Record, ...]:
        excluded = self.excluded_keys
        return tuple(
            record
            for record in self.active_records
            if not record.is_crop and (record.key not in excluded or self.is_excluded_original_only(record.key))
        )

    def source_image_path(self, record: Record) -> Path:
        lookup_key = record.parent_key or record.key
        return self.cleaned_image_paths.get(lookup_key) or (self.dataset_dir / record.file)

    def is_white_bg(self, key: str) -> bool:
        if key in self.white_bg_override:
            return self.white_bg_override[key]
        return key in self.detected_white_bg_keys or key in self.transparent_background_keys

    def is_edited(self, key: str) -> bool:
        return (
            key in self.edited_keys
            or key in self.quality_edited_keys
            or key in self.white_bg_override
        )

    def to_selection(self) -> Selection:
        excluded_keys = self.excluded_keys
        active = list(self.active_records)
        excluded = [record for record in active if record.key in excluded_keys]
        kept = [record for record in active if record.key not in excluded_keys]
        return Selection(
            records=kept,
            excluded_count=len(excluded),
            excluded_by_detail=Counter(
                reason.detail
                for record in excluded
                for reason in self.excluded_reasons.get(record.key, frozenset())
            ),
            edited_count=sum(self.is_edited(record.key) for record in kept),
            dedup=self.dedup,
            images_without_predicted_tags=sum(record.key in self.missing_tagger_keys for record in kept),
            images_without_quality_score=sum(record.key in self.missing_quality_keys for record in kept),
            action_outcomes=self.action_outcomes,
        )


class DatasetPass(Protocol):
    @property
    def name(self) -> str: ...

    def run(self, state: DatasetState, runtime: PassRuntime = PassRuntime()) -> DatasetState: ...


@dataclass(frozen=True)
class PassTrace:
    name: str
    before: DatasetState
    after: DatasetState


def run_passes(
    state: DatasetState,
    passes: Sequence[DatasetPass],
    runtime: PassRuntime = PassRuntime(),
) -> DatasetState:
    current = state
    for dataset_pass in passes:
        current = dataset_pass.run(current, runtime)
    return current


def trace_passes(
    state: DatasetState,
    passes: Sequence[DatasetPass],
    runtime: PassRuntime = PassRuntime(),
) -> tuple[DatasetState, list[PassTrace]]:
    current = state
    traces: list[PassTrace] = []
    for dataset_pass in passes:
        updated = dataset_pass.run(current, runtime)
        traces.append(PassTrace(name=dataset_pass.name, before=current, after=updated))
        current = updated
    return current, traces
