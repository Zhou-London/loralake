from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ..core.dataset import Record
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


def anima_caption_parts(record: Record,
                        options: AnimaCaptionOptions = AnimaCaptionOptions()) -> tuple[list[str], list[str]]:
    def pick(category: str) -> list[str]:
        return [tag for tag in record.tags.get(category, []) if tag not in options.remove_tags]

    general = [*pick("general"), *pick(TAGGER_CATEGORY)]
    leading = list(options.prefix_tags)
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


def anima_caption(record: Record, options: AnimaCaptionOptions = AnimaCaptionOptions()) -> str:
    fixed, shufflable = anima_caption_parts(record, options)
    return ", ".join([*fixed, *shufflable])


def anima_prefix_count(record: Record, options: AnimaCaptionOptions = AnimaCaptionOptions()) -> int:
    fixed, _ = anima_caption_parts(record, options)
    return len(", ".join(fixed).split(", ")) if fixed else 0


def materialize_anima_view(dataset_dir: Path, records: Iterable[Record], view_dir: Path,
                           options: AnimaCaptionOptions = AnimaCaptionOptions()) -> ViewSummary:
    return materialize_view(dataset_dir, records, view_dir,
                            lambda record: anima_caption(record, options),
                            lambda record: anima_prefix_count(record, options))
