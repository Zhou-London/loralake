from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from ...core.dataset import CropBox, Record
from ..passes.action import CropActionsPass, action_passes_for, migrate_legacy_curation
from ..passes.aesthetic import (
    DEFAULT_QUALITY_TAGS,
    QUALITY_THRESHOLDS,
    AestheticPass,
    AestheticScores,
    QualityTags,
    QualityTiers,
    quality_tag_for,
)
from ..passes.anchors import AnchorProtectionPass
from ..passes.dedup import DedupPass, RelatedPairs
from ..passes.logo_clean import LogoCleanPass
from ..passes.materialize import MaterializeViewPass
from ..passes.subject_crop import SubjectCropPass
from ..passes.tagger import TaggerPass
from ..passes.white_background import (
    WhiteBackgroundPass,
    mask_dir_name_for_weight,
    reconcile_white_background_tags,
)
from ..pipeline import (
    CompiledSample,
    DatasetPass,
    DatasetState,
    PassRuntime,
    Selection,
    ViewSummary,
    run_passes,
)
from ..state import LOGO_CLEAN_OFF, Curation, SelectOptions
from ..tags import TAGGER_CATEGORY, TagSet, is_count_tag, readable_tag, split_quality_parts

ANIMA_RATINGS = {"general": "safe", "sensitive": "sensitive", "questionable": "nsfw", "explicit": "explicit"}
ANIMA_META_TAGS = frozenset({
    "highres", "absurdres", "incredibly_absurdres", "lowres", "official_art", "anime_screenshot",
    "game_cg", "scan", "traditional_media", "novel_illustration", "jpeg_artifacts",
})


@dataclass(frozen=True)
class AnimaCaptionOptions:
    trigger: str = ""
    prefix_tags: tuple[str, ...] = ()
    meta_tags: TagSet = ANIMA_META_TAGS
    include_rating: bool = True
    include_year: bool = True
    include_artist: bool = True
    include_quality: bool = False
    shuffle_characters: bool = False
    quality_thresholds: tuple[float, ...] = QUALITY_THRESHOLDS
    quality_tags: QualityTiers = DEFAULT_QUALITY_TAGS


def _compile_anima_sample(
    record: Record,
    options: AnimaCaptionOptions,
    *,
    blocked_tags: frozenset[str] = frozenset(),
    quality_raw: str | None = None,
    has_transparent_background: bool = False,
    mask_path: Path | None = None,
    source_path: Path | None = None,
    crop_box: CropBox | None = None,
) -> CompiledSample:
    def pick(category: str) -> list[str]:
        return [tag for tag in record.tags.get(category, []) if tag not in blocked_tags]

    raw_general = (*record.tags.get("general", ()), *record.tags.get(TAGGER_CATEGORY, ()))
    filtered_general = tuple(tag for tag in raw_general if tag not in blocked_tags)
    general = reconcile_white_background_tags(
        filtered_general, raw_general, blocked_tags, has_transparent_background=has_transparent_background,
    )

    leading = list(options.prefix_tags)
    if options.include_quality and quality_raw:
        leading.extend(split_quality_parts(quality_raw))
    leading += [readable_tag(tag) for tag in pick("meta") if tag in options.meta_tags]
    if options.include_year and record.year:
        leading.append(f"year {record.year}")
    if options.include_rating and record.rating in ANIMA_RATINGS:
        leading.append(ANIMA_RATINGS[record.rating])

    characters = [readable_tag(tag) for tag in pick("character")]
    fixed_candidates = (
        *([options.trigger] if options.trigger else ()),
        *leading,
        *(readable_tag(tag) for tag in general if is_count_tag(tag)),
        *(characters if not options.shuffle_characters else ()),
        *(readable_tag(tag) for tag in pick("copyright")),
        *(f"@{readable_tag(tag)}" for tag in pick("artist") if options.include_artist),
    )
    fixed = tuple(dict.fromkeys(tag for tag in fixed_candidates if tag))
    seen = set(fixed)
    shufflable: list[str] = []
    if options.shuffle_characters:
        for text in characters:
            if not text or text in seen:
                continue
            seen.add(text)
            shufflable.append(text)
    for tag in general:
        if is_count_tag(tag):
            continue
        text = readable_tag(tag)
        if not text or text in seen:
            continue
        seen.add(text)
        shufflable.append(text)
    return CompiledSample(
        fixed=fixed,
        shufflable=tuple(shufflable),
        mask_path=mask_path,
        source_path=source_path,
        crop_box=crop_box,
    )


@dataclass(frozen=True)
class AnimaCaptionPass:
    options: AnimaCaptionOptions = AnimaCaptionOptions()
    name: str = "anima_caption"

    def run(self, state: DatasetState, runtime: PassRuntime = PassRuntime()) -> DatasetState:
        del runtime
        compiled: dict[str, CompiledSample] = {}
        for record in state.active_records:
            blocked_tags = state.removed_tags_by_key.get(record.key, frozenset())
            quality_raw = state.quality_raw_by_key.get(record.key) if self.options.include_quality else None
            has_transparent_background = (
                record.key in state.transparent_background_keys
                and state.white_bg_override.get(record.key, True)
            )
            compiled[record.key] = _compile_anima_sample(
                record,
                self.options,
                blocked_tags=blocked_tags,
                quality_raw=quality_raw,
                has_transparent_background=has_transparent_background,
                mask_path=state.mask_paths.get(record.key),
                source_path=state.source_image_path(record),
                crop_box=record.crop_box,
            )
        return replace(state, compiled=compiled)


def anima_signal_passes(
    options: SelectOptions,
    caption_options: AnimaCaptionOptions | None = None,
    *,
    quality_tags: QualityTags | None = None,
    white_bg_loss_weight: float = 1.0,
) -> tuple[DatasetPass, ...]:
    passes: list[DatasetPass] = []
    if options.add_missing_tags:
        passes.append(TaggerPass())
    passes.append(WhiteBackgroundPass(loss_weight=white_bg_loss_weight))
    if quality_tags is not None:
        passes.append(AestheticPass(quality_tags.quality_tags, quality_tags.thresholds, scores=quality_tags.scores))
    elif caption_options is not None and caption_options.include_quality:
        passes.append(AestheticPass(caption_options.quality_tags, caption_options.quality_thresholds))
    return tuple(passes)


def anima_action_passes(
    preset_actions: Sequence[str],
    review_actions: Sequence[str],
) -> tuple[DatasetPass, ...]:
    return (
        *action_passes_for(preset_actions, source="preset"),
        *action_passes_for(review_actions, source="review"),
    )


def anima_post_dedup_passes(options: SelectOptions) -> tuple[DatasetPass, ...]:
    passes: list[DatasetPass] = []
    if options.logo_clean != LOGO_CLEAN_OFF:
        passes.append(LogoCleanPass(mode=options.logo_clean, max_crop_loss=options.logo_clean_max_crop_loss))
    if options.subject_crop:
        passes.append(SubjectCropPass(
            min_aspect=options.subject_crop_min_aspect,
            min_size=options.subject_crop_min_size,
            max_per_image=options.subject_crop_max_per_image,
            keep_original=options.subject_crop_keep_original,
        ))
        passes.append(CropActionsPass())
    return tuple(passes)


def anima_curation_passes(
    options: SelectOptions,
    caption_options: AnimaCaptionOptions | None = None,
    *,
    curation: Curation | None = None,
    raw_records: Sequence[Record] = (),
    quality_tags: QualityTags | None = None,
    white_bg_loss_weight: float = 1.0,
    related: RelatedPairs | None = None,
) -> tuple[DatasetPass, ...]:
    review_actions: Sequence[str] = ()
    if curation is not None:
        migrated = migrate_legacy_curation(curation, raw_records)
        review_actions = migrated.actions
    passes: list[DatasetPass] = [
        *anima_signal_passes(
            options,
            caption_options,
            quality_tags=quality_tags,
            white_bg_loss_weight=white_bg_loss_weight,
        ),
        *anima_action_passes(options.actions, review_actions),
    ]
    if options.dedup:
        passes.append(DedupPass(mode=options.dedup, related=related))
    passes.extend(anima_post_dedup_passes(options))
    return tuple(passes)


def anima_compile_passes(
    caption_options: AnimaCaptionOptions = AnimaCaptionOptions(),
    view_dir: Path | None = None,
    *,
    masks_dir_name: str | None = None,
) -> tuple[DatasetPass, ...]:
    passes: list[DatasetPass] = [
        AnimaCaptionPass(caption_options),
        AnchorProtectionPass(),
    ]
    if view_dir is not None:
        passes.append(
            MaterializeViewPass(view_dir)
            if masks_dir_name is None
            else MaterializeViewPass(view_dir, masks_dir_name=masks_dir_name)
        )
    return tuple(passes)


def run_anima_curation(
    dataset_dir: Path,
    records: Iterable[Record],
    options: SelectOptions,
    caption_options: AnimaCaptionOptions | None = None,
    *,
    curation: Curation | None = None,
    quality_tags: QualityTags | None = None,
    white_bg_loss_weight: float = 1.0,
    runtime: PassRuntime = PassRuntime(),
) -> DatasetState:
    raw = tuple(records)
    active_curation = migrate_legacy_curation(Curation.load(dataset_dir) if curation is None else curation, raw)
    initial = DatasetState.from_records(dataset_dir, raw, active_curation, options)
    passes = anima_curation_passes(
        options,
        caption_options,
        curation=active_curation,
        raw_records=raw,
        quality_tags=quality_tags,
        white_bg_loss_weight=white_bg_loss_weight,
    )
    return run_passes(initial, passes, replace(runtime, white_bg_loss_weight=white_bg_loss_weight))


def select_and_dedup(
    dataset_dir: Path,
    records: Iterable[Record],
    options: SelectOptions,
    quality_tags: QualityTags | None = None,
    *,
    caption_options: AnimaCaptionOptions | None = None,
    curation: Curation | None = None,
    white_bg_loss_weight: float = 1.0,
) -> Selection:
    return run_anima_curation(
        dataset_dir,
        records,
        options,
        caption_options,
        curation=curation,
        quality_tags=quality_tags,
        white_bg_loss_weight=white_bg_loss_weight,
    ).to_selection()


def _resolve_quality_raw(options: AnimaCaptionOptions,
                         quality_score: float | None,
                         quality_raw: str | None) -> str | None:
    if not options.include_quality:
        return None
    if quality_raw is not None:
        return quality_raw
    if quality_score is not None:
        return quality_tag_for(quality_score, options.quality_tags, options.quality_thresholds)
    return None


def compile_anima_record(
    record: Record,
    options: AnimaCaptionOptions = AnimaCaptionOptions(),
    quality_score: float | None = None,
    quality_raw: str | None = None,
    *,
    blocked_tags: frozenset[str] = frozenset(),
    has_transparent_background: bool = False,
) -> CompiledSample:
    resolved_quality = _resolve_quality_raw(options, quality_score, quality_raw)
    state = DatasetState(
        dataset_dir=Path(),
        raw_records=(record,),
        records=(record,),
        curation=Curation(),
        options=SelectOptions(dedup=False, add_missing_tags=False),
        quality_raw_by_key={record.key: resolved_quality} if resolved_quality is not None else {},
        removed_tags_by_key={record.key: blocked_tags} if blocked_tags else {},
        transparent_background_keys=frozenset({record.key}) if has_transparent_background else frozenset(),
    )
    final = run_passes(state, anima_compile_passes(options))
    return final.compiled[record.key]


def anima_caption_parts(record: Record,
                        options: AnimaCaptionOptions = AnimaCaptionOptions(),
                        quality_score: float | None = None,
                        quality_raw: str | None = None) -> tuple[list[str], list[str]]:
    sample = compile_anima_record(record, options, quality_score, quality_raw)
    return list(sample.fixed), list(sample.shufflable)


def anima_caption(record: Record, options: AnimaCaptionOptions = AnimaCaptionOptions(),
                  quality_score: float | None = None,
                  quality_raw: str | None = None) -> str:
    return compile_anima_record(record, options, quality_score, quality_raw).caption_text


def anima_prefix_count(record: Record, options: AnimaCaptionOptions = AnimaCaptionOptions(),
                       quality_score: float | None = None,
                       quality_raw: str | None = None) -> int:
    return compile_anima_record(record, options, quality_score, quality_raw).prefix_count


def anima_protected_tags(record: Record, options: AnimaCaptionOptions = AnimaCaptionOptions(),
                         quality_score: float | None = None,
                         quality_raw: str | None = None) -> list[str]:
    return list(compile_anima_record(record, options, quality_score, quality_raw).protected_tags)


def materialize_anima_view(dataset_dir: Path, records: Iterable[Record], view_dir: Path,
                           options: AnimaCaptionOptions = AnimaCaptionOptions(),
                           scores: AestheticScores | None = None,
                           quality_tags: QualityTags | None = None,
                           white_bg_loss_weight: float = 1.0,
                           *,
                           select_options: SelectOptions | None = None,
                           state: DatasetState | None = None) -> ViewSummary:
    masks_dir_name = mask_dir_name_for_weight(white_bg_loss_weight) if 0.0 < white_bg_loss_weight < 1.0 else None
    if state is not None:
        final = run_passes(state, anima_compile_passes(options, view_dir=view_dir, masks_dir_name=masks_dir_name))
        assert final.view_summary is not None
        return final.view_summary

    record_tuple = tuple(records)
    curation = migrate_legacy_curation(Curation.load(dataset_dir), record_tuple)
    active_quality = (
        quality_tags if quality_tags is not None
        else QualityTags(
            dataset_dir,
            AestheticScores.load(dataset_dir) if scores is None else scores,
            options.quality_tags,
            options.quality_thresholds,
        )
        if options.include_quality else None
    )
    active_select = (
        SelectOptions(dedup=False, add_missing_tags=False) if select_options is None
        else replace(select_options, dedup=False)
    )
    initial = DatasetState.from_records(dataset_dir, record_tuple, curation, active_select)
    passes: list[DatasetPass] = [
        *anima_signal_passes(
            active_select,
            options,
            quality_tags=active_quality,
            white_bg_loss_weight=white_bg_loss_weight,
        ),
        *anima_action_passes(active_select.actions, curation.actions),
    ]
    passes.extend(anima_post_dedup_passes(active_select))
    passes.extend(anima_compile_passes(options, view_dir=view_dir, masks_dir_name=masks_dir_name))
    final = run_passes(initial, passes, PassRuntime(white_bg_loss_weight=white_bg_loss_weight))
    assert final.view_summary is not None
    return final.view_summary
