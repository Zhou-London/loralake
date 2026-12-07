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
COUNT_TAG = re.compile(r"^(?:\d+\+?(?:girls?|boys?|others?)|multiple_(?:girls|boys|others)|no_humans)$")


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
