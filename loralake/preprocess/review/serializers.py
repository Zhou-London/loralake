import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict

from ...core.buckets import BucketPlan
from ...core.dataset import TAG_CATEGORIES, CropBox, Record, TagsByCategory
from ...core.images import ImageSize
from ..passes.aesthetic import canonical_quality_tags, normalize_quality_tier, tier_score_ranges
from ..passes.action import DUPLICATE_EXCLUDE_DETAIL, format_action_display
from ..passes.white_background import RAW_MASKS_DIR
from ..pipeline import Confidences, DatasetState, Relation
from ..state import BucketOptions, normalize_tags

TAGS_THAT_HELP_CHOOSING_BETWEEN_DUPLICATES = (
    "textless_version", "english_text", "japanese_text", "chinese_text", "korean_text", "speech_bubble", "logo",
    "watermark", "sample_watermark", "signature", "artist_name", "copyright_notice", "dated", "cropped",
    "variant_set", "revision", "md5_mismatch", "downscaled", "resized", "jpeg_artifacts",
)
POST_URLS = {"danbooru": "https://danbooru.donmai.us/posts/{id}"}
WHY_GROUPED = {
    Relation.SAME_PARENT_POST: "父子帖",
    Relation.SIMILAR_HASH: "画面几乎相同",
    Relation.SIMILAR_FEATURES: "画面相似",
}
TYPED_TAG_CATEGORIES = frozenset(TAG_CATEGORIES)


class CopyJson(TypedDict):
    key: str
    id: int
    url: str
    w: int
    h: int
    kb: int


class CompiledJson(TypedDict):
    fixed: list[str]
    shufflable: list[str]
    protected: list[str]
    hasLossMask: bool


class ImageJson(CopyJson):
    rating: str
    tags: TagsByCategory
    edited: bool
    suggested: Confidences | None
    rejected: list[str]
    removedTags: list[str]
    excluded: bool
    excludedReasons: list[str]
    duplicate: bool
    quality: list[str]
    qualityTier: int | None
    qualityDefaultTier: int | None
    qualityRaw: str | None
    qualityDefault: str | None
    qualityEdited: bool
    qualityScore: float | None
    whiteBg: bool
    whiteBgDetected: bool
    whiteBgOverride: bool | None
    hasTransparentBg: bool
    hasMask: bool
    compiled: CompiledJson | None


class AutoDroppedJson(TypedDict):
    kept: str
    copies: list[CopyJson]


class GroupJson(TypedDict):
    keys: list[str]
    why: list[str]
    confirmed: bool
    settled: bool


class ActionEntryJson(TypedDict):
    index: int
    command: str
    displayCommand: str
    matched: int
    changed: int
    summary: str


class ActionsJson(TypedDict):
    preset: list[ActionEntryJson]
    review: list[ActionEntryJson]
    canUndo: bool
    canRedo: bool


class OptionsJson(TypedDict):
    dedup: bool
    addMissingTags: bool
    includeQuality: bool
    whiteBgLossWeight: float
    logoClean: str
    subjectCrop: bool


class FinalSampleJson(TypedDict):
    key: str
    parentKey: str
    id: int
    url: str
    w: int
    h: int
    origW: int
    origH: int
    isSubjectCrop: bool
    excluded: bool
    logoCropped: bool
    logoInpainted: bool
    hasLogoMask: bool
    whiteBg: bool
    hasLossMask: bool
    cropBox: list[int] | None
    caption: str
    fixed: list[str]
    shufflable: list[str]
    protected: list[str]
    bucketSize: str
    imageVersion: str


class QualityChoiceJson(TypedDict):
    tier: int
    range: str
    raw: str
    tags: list[str]


class BucketsJson(TypedDict):
    revision: int
    batch: int
    uses: int
    resolutions: int
    ratios: list[float]
    sizes: list[list[ImageSize]]
    of: dict[str, int]
    dropped: int
    stepsPerEpoch: int
    meanCrop: float
    maxBuckets: int
    minBucketSize: int
    customized: bool


class PageJson(TypedDict):
    dataset: str
    options: OptionsJson
    qualityChoices: list[QualityChoiceJson]
    images: list[ImageJson]
    actions: ActionsJson
    groups: list[GroupJson]
    autoDropped: list[AutoDroppedJson]
    infoTags: tuple[str, ...]
    buckets: BucketsJson
    finalPreview: list[FinalSampleJson]


class DeltaJson(TypedDict):
    images: dict[str, ImageJson]
    actions: ActionsJson
    groups: list[GroupJson]
    buckets: BucketsJson
    finalPreview: list[FinalSampleJson]
    summary: str


def serialize_copy(record: Record, kb: int) -> CopyJson:
    return {
        "key": record.key,
        "id": record.id,
        "url": POST_URLS.get(record.site, "").format(id=record.id),
        "w": record.width,
        "h": record.height,
        "kb": kb,
    }


def _typed_tags(record: Record) -> TagsByCategory:
    filtered = {cat: tags for cat, tags in record.tags.items() if cat in TYPED_TAG_CATEGORIES}
    return normalize_tags(filtered)


def _has_mask_file(dataset_dir: Path, state: DatasetState, key: str) -> bool:
    if key in state.mask_paths or key in state.detected_mask_paths:
        return True
    return (dataset_dir / RAW_MASKS_DIR / f"{key}.png").is_file()


def serialize_image(record: Record, state: DatasetState, kb: int) -> ImageJson:
    key = record.key
    reasons = sorted({reason.detail for reason in state.excluded_reasons.get(key, frozenset())})
    removed = state.removed_tags_by_key.get(key, frozenset())
    suggested_map: Confidences | None = None
    if state.options.add_missing_tags:
        if key not in state.missing_tagger_keys or key in state.suggested_tags:
            suggested_map = dict(state.suggested_tags.get(key, {}))
    rejected = sorted(tag for tag in (suggested_map or {}) if tag in removed)
    quality_raw = state.quality_raw_by_key.get(key)
    compiled_sample = state.compiled.get(key)
    compiled_json: CompiledJson | None = None
    if compiled_sample is not None:
        compiled_json = {
            "fixed": list(compiled_sample.fixed),
            "shufflable": list(compiled_sample.shufflable),
            "protected": list(compiled_sample.protected_tags),
            "hasLossMask": compiled_sample.mask_path is not None,
        }
    return {
        **serialize_copy(record, kb),
        "rating": record.rating,
        "tags": _typed_tags(record),
        "edited": state.is_edited(key),
        "suggested": suggested_map,
        "rejected": rejected,
        "removedTags": sorted(removed),
        "excluded": key in state.excluded_keys,
        "excludedReasons": reasons,
        "duplicate": DUPLICATE_EXCLUDE_DETAIL in reasons,
        "quality": canonical_quality_tags(quality_raw) if quality_raw else [],
        "qualityTier": state.quality_tier_by_key.get(key),
        "qualityDefaultTier": state.default_quality_tier_by_key.get(key),
        "qualityRaw": quality_raw,
        "qualityDefault": state.default_quality_raw_by_key.get(key),
        "qualityEdited": key in state.quality_edited_keys,
        "qualityScore": state.quality_scores.get(key),
        "whiteBg": state.is_white_bg(key),
        "whiteBgDetected": key in state.detected_white_bg_keys,
        "whiteBgOverride": state.white_bg_override.get(key),
        "hasTransparentBg": key in state.transparent_background_keys,
        "hasMask": _has_mask_file(state.dataset_dir, state, key),
        "compiled": compiled_json,
    }


def serialize_quality_choices(state: DatasetState) -> list[QualityChoiceJson]:
    if not state.quality_tiers:
        return []
    ranges = tier_score_ranges(state.quality_thresholds)
    choices: list[QualityChoiceJson] = []
    for index, raw_tier in enumerate(state.quality_tiers, start=1):
        normalized = normalize_quality_tier(raw_tier)
        score_range = ranges[index - 1] if index - 1 < len(ranges) else ""
        choices.append({
            "tier": index,
            "range": score_range,
            "raw": normalized,
            "tags": canonical_quality_tags(normalized) if normalized else [],
        })
    return choices


def serialize_actions(state: DatasetState, *, can_undo: bool, can_redo: bool) -> ActionsJson:
    preset_entries: list[ActionEntryJson] = []
    review_entries: list[ActionEntryJson] = []
    for outcome in state.action_outcomes:
        if outcome.source == "preset":
            preset_entries.append({
                "index": len(preset_entries),
                "command": outcome.command,
                "displayCommand": format_action_display(outcome.command),
                "matched": len(outcome.matched_keys),
                "changed": len(outcome.changed_keys),
                "summary": outcome.summary,
            })
        else:
            review_entries.append({
                "index": len(review_entries),
                "command": outcome.command,
                "displayCommand": format_action_display(outcome.command),
                "matched": len(outcome.matched_keys),
                "changed": len(outcome.changed_keys),
                "summary": outcome.summary,
            })
    return {
        "preset": preset_entries,
        "review": review_entries,
        "canUndo": can_undo,
        "canRedo": can_redo,
    }


def serialize_groups(state: DatasetState) -> list[GroupJson]:
    if state.dedup is None:
        return []
    return [
        {
            "keys": list(group.keys),
            "confirmed": state.curation.has_confirmed(group.pairs),
            "settled": group.settled,
            "why": [label for relation, label in WHY_GROUPED.items() if relation in group.relations],
        }
        for group in state.dedup.groups
    ]


def serialize_auto_dropped(
    state: DatasetState,
    records_by_key: Mapping[str, Record],
    kb_by_key: Mapping[str, int],
) -> list[AutoDroppedJson]:
    if state.dedup is None:
        return []
    copies_of: dict[str, list[CopyJson]] = {}
    for key, kept in sorted(state.dedup.kept_instead_of.items()):
        copy_record = records_by_key[key]
        copies_of.setdefault(kept, []).append(serialize_copy(copy_record, kb_by_key[key]))
    return [
        {"kept": kept, "copies": copies}
        for kept, copies in sorted(copies_of.items(), key=lambda item: -records_by_key[item[0]].id)
    ]


def final_preview_version(source: Path, crop_box: CropBox | None) -> str:
    try:
        stat = source.stat()
        token = f"{source.name}:{stat.st_size}:{stat.st_mtime_ns}:{crop_box}"
    except OSError:
        token = f"{source.name}:{crop_box}"
    return hashlib.sha1(token.encode("utf-8")).hexdigest()[:12]


def serialize_final_preview(
    final_state: DatasetState,
    raw_by_key: Mapping[str, Record],
    bucket_sizes_by_key: Mapping[str, str],
) -> list[FinalSampleJson]:
    excluded_keys = final_state.excluded_keys
    visible_records = [
        record
        for record in final_state.active_records
        if (
            record.key not in excluded_keys
            or record.is_crop
            or final_state.is_excluded_original_only(record.key)
        )
    ]
    ordered = sorted(
        visible_records,
        key=lambda record: (-record.id, -1 if record.crop_index is None else record.crop_index),
    )
    items: list[FinalSampleJson] = []
    for record in ordered:
        key = record.key
        parent_key = record.parent_key or key
        orig = raw_by_key.get(parent_key, record)
        compiled = final_state.compiled.get(key)
        source = final_state.source_image_path(record)
        items.append({
            "key": key,
            "parentKey": parent_key,
            "id": record.id,
            "url": POST_URLS.get(record.site, "").format(id=record.id),
            "w": record.width,
            "h": record.height,
            "origW": orig.width or record.width,
            "origH": orig.height or record.height,
            "isSubjectCrop": record.is_crop,
            "excluded": key in excluded_keys,
            "logoCropped": not record.is_crop and record.crop_box is not None,
            "logoInpainted": parent_key in final_state.cleaned_image_paths,
            "hasLogoMask": key in final_state.logo_mask_paths,
            "whiteBg": final_state.is_white_bg(parent_key),
            "hasLossMask": compiled is not None and compiled.mask_path is not None,
            "cropBox": list(record.crop_box) if record.crop_box is not None else None,
            "caption": compiled.caption_text if compiled is not None else "",
            "fixed": list(compiled.fixed) if compiled is not None else [],
            "shufflable": list(compiled.shufflable) if compiled is not None else [],
            "protected": list(compiled.protected_tags) if compiled is not None else [],
            "bucketSize": bucket_sizes_by_key.get(key, ""),
            "imageVersion": final_preview_version(source, record.crop_box),
        })
    return items


def serialize_buckets(
    plan: BucketPlan,
    revision: int,
    aspect_ratios: Mapping[str, float],
    bucket_options: BucketOptions,
    default_bucket_options: BucketOptions,
) -> BucketsJson:
    bucket_of = plan.buckets_of(list(aspect_ratios.values())) if plan.aspect_ratios else []
    return {
        "revision": revision,
        "batch": plan.batch_size,
        "uses": plan.uses_of_each_image,
        "resolutions": len(plan.resolutions),
        "ratios": list(plan.aspect_ratios),
        "sizes": [plan.sizes_of(ratio) for ratio in plan.aspect_ratios],
        "of": dict(zip(aspect_ratios, bucket_of)),
        "dropped": plan.dropped,
        "stepsPerEpoch": plan.steps_per_epoch,
        "meanCrop": plan.mean_crop,
        "maxBuckets": bucket_options.max_buckets,
        "minBucketSize": bucket_options.min_bucket_size,
        "customized": bucket_options != default_bucket_options,
    }
