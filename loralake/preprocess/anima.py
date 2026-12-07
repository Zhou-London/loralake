from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ..core.dataset import Record
from .aesthetic import (
    DEFAULT_QUALITY_TAGS,
    QUALITY_THRESHOLDS,
    AestheticScores,
    QualityTags,
    QualityTiers,
    quality_tag_for,
    split_quality_parts,
)
from .curation import Curation
from .tags import TAGGER_CATEGORY, TagSet, is_count_tag, readable_tag
from .views import ViewSummary, materialize_view

ANIMA_RATINGS = {"general": "safe", "sensitive": "sensitive", "questionable": "nsfw", "explicit": "explicit"}
ANIMA_META_TAGS = frozenset({
    "highres", "absurdres", "incredibly_absurdres", "lowres", "official_art", "anime_screenshot",
    "game_cg", "scan", "traditional_media", "novel_illustration", "jpeg_artifacts",
})


@dataclass(frozen=True)
class AnimaCaptionOptions:
    trigger: str = ""
    prefix_tags: tuple[str, ...] = ()
    remove_tags: TagSet = frozenset()
    meta_tags: TagSet = ANIMA_META_TAGS
    include_rating: bool = True
    include_year: bool = True
    include_artist: bool = True
    include_quality: bool = False
    quality_thresholds: tuple[float, ...] = QUALITY_THRESHOLDS
    quality_tags: QualityTiers = DEFAULT_QUALITY_TAGS


def anima_caption_parts(record: Record,
                        options: AnimaCaptionOptions = AnimaCaptionOptions(),
                        quality_score: float | None = None,
                        quality_tag: str | None = None) -> tuple[list[str], list[str]]:
    def pick(category: str) -> list[str]:
        return [tag for tag in record.tags.get(category, []) if tag not in options.remove_tags]

    general = [*pick("general"), *pick(TAGGER_CATEGORY)]
    leading = list(options.prefix_tags)
    if options.include_quality:
        raw_quality = (quality_tag if quality_tag is not None
                       else quality_tag_for(quality_score, options.quality_tags, options.quality_thresholds)
                       if quality_score is not None
                       else None)
        if raw_quality:
            leading.extend(split_quality_parts(raw_quality))
    leading += [readable_tag(tag) for tag in pick("meta") if tag in options.meta_tags]
    if options.include_year and record.year:
        leading.append(f"year {record.year}")
    if options.include_rating and record.rating in ANIMA_RATINGS:
        leading.append(ANIMA_RATINGS[record.rating])

    fixed_candidates = [
        *([options.trigger] if options.trigger else []),
        *leading,
        *(readable_tag(tag) for tag in general if is_count_tag(tag)),
        *(readable_tag(tag) for tag in pick("character")),
        *(readable_tag(tag) for tag in pick("copyright")),
        *(f"@{readable_tag(tag)}" for tag in pick("artist") if options.include_artist),
    ]
    fixed = list(dict.fromkeys(tag for tag in fixed_candidates if tag))
    seen = set(fixed)
    shufflable = list(dict.fromkeys(
        text for tag in general if not is_count_tag(tag) and (text := readable_tag(tag)) and text not in seen))
    return fixed, shufflable


def anima_caption(record: Record, options: AnimaCaptionOptions = AnimaCaptionOptions(),
                  quality_score: float | None = None,
                  quality_tag: str | None = None) -> str:
    fixed, shufflable = anima_caption_parts(record, options, quality_score, quality_tag)
    return ", ".join([*fixed, *shufflable])


def anima_prefix_count(record: Record, options: AnimaCaptionOptions = AnimaCaptionOptions(),
                       quality_score: float | None = None,
                       quality_tag: str | None = None) -> int:
    fixed, _ = anima_caption_parts(record, options, quality_score, quality_tag)
    return len(", ".join(fixed).split(", ")) if fixed else 0


def materialize_anima_view(dataset_dir: Path, records: Iterable[Record], view_dir: Path,
                           options: AnimaCaptionOptions = AnimaCaptionOptions(),
                           scores: AestheticScores | None = None,
                           quality_tags: QualityTags | None = None) -> ViewSummary:
    active_quality = (
        quality_tags if quality_tags is not None
        else QualityTags(dataset_dir,
                         AestheticScores.load(dataset_dir) if scores is None else scores,
                         options.quality_tags,
                         Curation.load(dataset_dir),
                         options.quality_thresholds)
        if options.include_quality else None
    )

    def raw_quality_of(record: Record) -> str | None:
        return None if active_quality is None else active_quality.raw_for(record)

    return materialize_view(dataset_dir, records, view_dir,
                            lambda record: anima_caption(record, options, quality_tag=raw_quality_of(record)),
                            lambda record: anima_prefix_count(record, options, quality_tag=raw_quality_of(record)))
