import re
from collections.abc import Collection, Iterable

type TagSet = frozenset[str]

KAOMOJI = frozenset({
    "0_0", "(o)_(o)", "+_+", "+_-", "._.", "<o>_<o>", "<|>_<|>", "=_=", ">_<", "3_3", "6_9",
    ">_o", "@_@", "^_^", "o_o", "u_u", "x_x", "|_|", "||_||",
})
TAGGER_CATEGORY = "tagger"
QUALITY_CATEGORY = "quality"
WILDCARD = "*"
TRANSPARENT_BACKGROUND_TAG = "transparent_background"
WHITE_COMPOSITE_BACKGROUND_TAGS = ("simple_background", "white_background")
COUNT_TAG = re.compile(r"^(?:\d+\+?(?:girls?|boys?|others?)|multiple_(?:girls|boys|others)|no_humans)$")
PROTECTED_ANCHOR_SUFFIXES = ("_background", "_border", "_text", "_watermark")
FRAMING_ANCHOR_TAGS = frozenset({
    "full_body", "upper_body", "lower_body", "cowboy_shot", "portrait", "close-up", "wide_shot",
    "cropped", "cropped_legs", "cropped_torso", "cropped_arms", "cropped_shoulders",
    "head_out_of_frame", "feet_out_of_frame", "out_of_frame",
    "from_behind", "from_side", "from_above", "from_below", "dutch_angle", "pov", "fisheye", "upside-down",
    "split_screen",
})
MEDIUM_AND_LAYOUT_ANCHOR_TAGS = frozenset({
    "monochrome", "greyscale", "spot_color", "sketch", "rough_sketch", "lineart", "flat_color", "pixel_art",
    "chibi", "comic", "4koma", "silent_comic", "multiple_views", "reference_sheet", "character_sheet",
    "concept_art", "turnaround", "expressions", "chart", "inset", "collage",
})
BORDER_ANCHOR_TAGS = frozenset({"border", "framed", "letterboxed", "pillarboxed"})
TEXT_AND_ARTIFACT_ANCHOR_TAGS = frozenset({
    "watermark", "signature", "dated", "artist_name", "character_name", "copyright_name", "company_name",
    "logo", "text", "speech_bubble", "thought_bubble", "sound_effects", "subtitles", "credits",
    "bar_code", "qr_code", "price_tag", "page_number", "web_address",
})
PROTECTED_ANCHOR_TAGS = (
    FRAMING_ANCHOR_TAGS
    | MEDIUM_AND_LAYOUT_ANCHOR_TAGS
    | BORDER_ANCHOR_TAGS
    | TEXT_AND_ARTIFACT_ANCHOR_TAGS
)


def canonical_tag(tag: str) -> str:
    return "_".join(tag.strip().lower().split())


def canonical_tags(tags: Iterable[str]) -> TagSet:
    return frozenset(canonical_tag(tag) for tag in tags if tag.strip())


def tags_matching(tag_or_pattern: str, tags: Collection[str]) -> set[str]:
    if WILDCARD not in tag_or_pattern:
        return {tag_or_pattern} if tag_or_pattern in tags else set()
    pattern = re.compile(".*".join(map(re.escape, tag_or_pattern.split(WILDCARD))))
    return {tag for tag in tags if pattern.fullmatch(tag)}


def readable_tag(tag: str) -> str:
    return tag if tag in KAOMOJI else tag.replace("_", " ")


def is_count_tag(tag: str) -> bool:
    return COUNT_TAG.match(tag) is not None


def is_protected_anchor_tag(tag: str) -> bool:
    normalized = canonical_tag(tag)
    return normalized in PROTECTED_ANCHOR_TAGS or normalized.endswith(PROTECTED_ANCHOR_SUFFIXES)


def split_quality_parts(raw: str) -> list[str]:
    return list(dict.fromkeys(part.strip() for part in raw.replace("，", ",").split(",") if part.strip()))
