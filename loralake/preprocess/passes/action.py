import shlex
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

from ...core.dataset import TAG_CATEGORIES, Record, is_crop_key
from ...core.errors import LoralakeError
from ...core.images import try_image_size
from ..pipeline import ActionOutcome, DatasetState, ExclusionReason, PassRuntime
from ..state import Curation, LegacyCuration, normalize_tags
from ..tags import (
    QUALITY_CATEGORY,
    TAGGER_CATEGORY,
    WHITE_COMPOSITE_BACKGROUND_TAGS,
    WILDCARD,
    canonical_tag,
    tags_matching,
)
from .aesthetic import canonical_quality_tags, normalize_quality_tier
from .white_background import ensure_white_background_mask

DEFAULT_TAG_CATEGORY = "general"
VALID_TAG_CATEGORIES = frozenset(TAG_CATEGORIES)
DUPLICATE_REASON = "duplicate"
MANUAL_EXCLUDE_DETAIL = "manual"
DUPLICATE_EXCLUDE_DETAIL = "duplicate"
AUTO_KEYWORD = "auto"
NONE_KEYWORDS = frozenset({"none", "off", "clear"})
ON_KEYWORDS = frozenset({"on", "true", "1", "yes"})
OFF_KEYWORDS = frozenset({"off", "false", "0", "no"})
SHLEX_SPECIAL_CHARS = frozenset({" ", "\t", "\r", "\n", "'", '"', "\\"})


class ActionError(LoralakeError):
    pass


class ActionVerb(Enum):
    EXCLUDE = "exclude"
    KEEP = "keep"
    ADD_TAG = "add-tag"
    REMOVE_TAG = "remove-tag"
    SET_QUALITY = "set-quality"
    SET_WHITE_BG = "set-white-bg"


@dataclass(frozen=True)
class Selector:
    keys: frozenset[str] = frozenset()
    tags_any: tuple[str, ...] = ()
    tags_all: tuple[str, ...] = ()
    tags_none: tuple[str, ...] = ()
    missing_tags: tuple[str, ...] = ()
    smaller_than: int = 0
    quality_tiers: frozenset[int] = frozenset()
    white_bg: bool | None = None
    excluded: bool | None = None
    invert: bool = False

    @property
    def is_key_only(self) -> bool:
        return (
            bool(self.keys)
            and not self.tags_any
            and not self.tags_all
            and not self.tags_none
            and not self.missing_tags
            and self.smaller_than <= 0
            and not self.quality_tiers
            and self.white_bg is None
            and self.excluded is None
            and not self.invert
        )


@dataclass(frozen=True)
class ActionCommand:
    verb: ActionVerb
    selector: Selector = Selector()
    tags: tuple[str, ...] = ()
    category: str = DEFAULT_TAG_CATEGORY
    reason: str = ""
    quality_value: int | str | None = None
    white_bg_value: bool | None = None


def _split_csv(value: str) -> list[str]:
    return [part.strip() for part in value.replace("，", ",").split(",") if part.strip()]


def _parse_tag_list(raw_values: Iterable[str]) -> tuple[str, ...]:
    seen: list[str] = []
    for raw in raw_values:
        for item in _split_csv(raw):
            tag = canonical_tag(item)
            if tag and tag not in seen:
                seen.append(tag)
    return tuple(seen)


def _parse_int_list(raw: str, flag: str) -> set[int]:
    result: set[int] = set()
    for part in _split_csv(raw):
        try:
            value = int(part)
        except ValueError as e:
            raise ActionError(f"{flag} expects integers, got {part!r}") from e
        if value < 0:
            raise ActionError(f"{flag} must be >= 0, got {value}")
        result.add(value)
    if not result:
        raise ActionError(f"{flag} cannot be empty")
    return result


def _parse_positive_int(raw: str, flag: str) -> int:
    try:
        value = int(raw)
    except ValueError as e:
        raise ActionError(f"{flag} expects a positive integer, got {raw!r}") from e
    if value <= 0:
        raise ActionError(f"{flag} must be > 0, got {value}")
    return value


def _parse_quality_arg(raw: str) -> int | str | None:
    stripped = raw.strip()
    lowered = stripped.lower()
    if lowered == AUTO_KEYWORD:
        return None
    if lowered in NONE_KEYWORDS:
        return 0
    try:
        tier = int(stripped)
    except ValueError:
        cleaned = normalize_quality_tier(stripped)
        if not cleaned:
            return 0
        return cleaned
    if tier < 0:
        raise ActionError(f"set-quality tier must be >= 0, got {tier}")
    return tier


def _parse_white_bg_arg(raw: str) -> bool | None:
    lowered = raw.strip().lower()
    if lowered == AUTO_KEYWORD:
        return None
    if lowered in ON_KEYWORDS:
        return True
    if lowered in OFF_KEYWORDS:
        return False
    raise ActionError(f"set-white-bg expects on, off, or auto, got {raw!r}")


def _take_value(tokens: Sequence[str], index: int, flag: str) -> tuple[str, int]:
    if index + 1 >= len(tokens):
        raise ActionError(f"missing value for {flag}")
    return tokens[index + 1], index + 2


def parse_action_tokens(tokens: Sequence[str]) -> ActionCommand:
    if not tokens:
        raise ActionError("action command cannot be empty")
    try:
        verb = ActionVerb(tokens[0].strip().lower())
    except ValueError as e:
        valid = ", ".join(item.value for item in ActionVerb)
        raise ActionError(f"unknown action {tokens[0]!r} (valid: {valid})") from e

    positionals: list[str] = []
    keys: set[str] = set()
    tags_any: list[str] = []
    tags_all: list[str] = []
    tags_none: list[str] = []
    missing_tags: list[str] = []
    smaller_than = 0
    quality_tiers: set[int] = set()
    white_bg: bool | None = None
    excluded: bool | None = None
    invert = False
    category = DEFAULT_TAG_CATEGORY
    reason = ""

    index = 1
    while index < len(tokens):
        token = tokens[index]
        if token == "--keys":
            raw, index = _take_value(tokens, index, token)
            keys.update(_split_csv(raw))
        elif token == "--tag-any":
            raw, index = _take_value(tokens, index, token)
            tags_any.append(raw)
        elif token == "--tag-all":
            raw, index = _take_value(tokens, index, token)
            tags_all.append(raw)
        elif token == "--tag-none":
            raw, index = _take_value(tokens, index, token)
            tags_none.append(raw)
        elif token == "--missing-tag":
            raw, index = _take_value(tokens, index, token)
            missing_tags.append(raw)
        elif token == "--smaller-than":
            raw, index = _take_value(tokens, index, token)
            smaller_than = _parse_positive_int(raw, token)
        elif token == "--quality-tier":
            raw, index = _take_value(tokens, index, token)
            quality_tiers |= _parse_int_list(raw, token)
        elif token == "--white-bg":
            if white_bg is False:
                raise ActionError("--white-bg and --no-white-bg are mutually exclusive")
            white_bg = True
            index += 1
        elif token == "--no-white-bg":
            if white_bg is True:
                raise ActionError("--white-bg and --no-white-bg are mutually exclusive")
            white_bg = False
            index += 1
        elif token == "--excluded":
            if excluded is False:
                raise ActionError("--excluded and --kept are mutually exclusive")
            excluded = True
            index += 1
        elif token == "--kept":
            if excluded is True:
                raise ActionError("--excluded and --kept are mutually exclusive")
            excluded = False
            index += 1
        elif token == "--invert":
            invert = not invert
            index += 1
        elif token == "--category":
            if verb is not ActionVerb.ADD_TAG:
                raise ActionError(f"{verb.value} does not accept --category")
            raw, index = _take_value(tokens, index, token)
            cat = raw.strip().lower()
            if cat not in VALID_TAG_CATEGORIES:
                raise ActionError(f"invalid --category: {raw!r} (valid: {', '.join(TAG_CATEGORIES)})")
            category = cat
        elif token == "--reason":
            if verb is not ActionVerb.EXCLUDE:
                raise ActionError(f"{verb.value} does not accept --reason")
            raw, index = _take_value(tokens, index, token)
            reason = raw.strip()
        elif token.startswith("--"):
            raise ActionError(f"unknown option: {token!r}")
        else:
            positionals.append(token)
            index += 1

    selector = Selector(
        keys=frozenset(keys),
        tags_any=_parse_tag_list(tags_any),
        tags_all=_parse_tag_list(tags_all),
        tags_none=_parse_tag_list(tags_none),
        missing_tags=_parse_tag_list(missing_tags),
        smaller_than=smaller_than,
        quality_tiers=frozenset(quality_tiers),
        white_bg=white_bg,
        excluded=excluded,
        invert=invert,
    )

    if verb in (ActionVerb.EXCLUDE, ActionVerb.KEEP):
        if positionals:
            raise ActionError(f"{verb.value} takes no positional arguments: {' '.join(positionals)}")
        return ActionCommand(verb=verb, selector=selector, reason=reason)
    if verb in (ActionVerb.ADD_TAG, ActionVerb.REMOVE_TAG):
        tags = _parse_tag_list(positionals)
        if not tags:
            raise ActionError(f"{verb.value} requires at least one tag")
        if verb is ActionVerb.ADD_TAG and any(WILDCARD in tag for tag in tags):
            raise ActionError("add-tag does not support '*' wildcards")
        return ActionCommand(verb=verb, selector=selector, tags=tags, category=category)
    if verb is ActionVerb.SET_QUALITY:
        if len(positionals) != 1:
            raise ActionError("set-quality requires one value (auto, 0/none, tier index, or quoted text)")
        return ActionCommand(verb=verb, selector=selector, quality_value=_parse_quality_arg(positionals[0]))
    if len(positionals) != 1:
        raise ActionError("set-white-bg requires one value (on, off, or auto)")
    return ActionCommand(verb=verb, selector=selector, white_bg_value=_parse_white_bg_arg(positionals[0]))


def parse_action(text: str) -> ActionCommand:
    try:
        tokens = shlex.split(text)
    except ValueError as e:
        raise ActionError(f"unmatched quotes in action: {e}") from e
    return parse_action_tokens(tokens)


def _quote_token(value: str) -> str:
    if not value:
        return "''"
    if not any(char in SHLEX_SPECIAL_CHARS for char in value):
        return value
    if "'" in value and '"' not in value and "\\" not in value:
        return f'"{value}"'
    return shlex.quote(value)


def format_selector(selector: Selector) -> list[str]:
    parts: list[str] = []
    if selector.keys:
        parts += ["--keys", _quote_token(",".join(sorted(selector.keys)))]
    if selector.tags_any:
        parts += ["--tag-any", _quote_token(",".join(selector.tags_any))]
    if selector.tags_all:
        parts += ["--tag-all", _quote_token(",".join(selector.tags_all))]
    if selector.tags_none:
        parts += ["--tag-none", _quote_token(",".join(selector.tags_none))]
    if selector.missing_tags:
        parts += ["--missing-tag", _quote_token(",".join(selector.missing_tags))]
    if selector.smaller_than > 0:
        parts += ["--smaller-than", str(selector.smaller_than)]
    if selector.quality_tiers:
        parts += ["--quality-tier", ",".join(str(tier) for tier in sorted(selector.quality_tiers))]
    if selector.white_bg is True:
        parts.append("--white-bg")
    elif selector.white_bg is False:
        parts.append("--no-white-bg")
    if selector.excluded is True:
        parts.append("--excluded")
    elif selector.excluded is False:
        parts.append("--kept")
    if selector.invert:
        parts.append("--invert")
    return parts


def format_action(command: ActionCommand) -> str:
    parts: list[str] = [command.verb.value]
    if command.verb is ActionVerb.EXCLUDE:
        if command.reason:
            parts += ["--reason", _quote_token(command.reason)]
    elif command.verb is ActionVerb.ADD_TAG:
        parts.append(_quote_token(",".join(command.tags)))
        if command.category != DEFAULT_TAG_CATEGORY:
            parts += ["--category", command.category]
    elif command.verb is ActionVerb.REMOVE_TAG:
        parts.append(_quote_token(",".join(command.tags)))
    elif command.verb is ActionVerb.SET_QUALITY:
        if command.quality_value is None:
            parts.append(AUTO_KEYWORD)
        elif isinstance(command.quality_value, int):
            parts.append(str(command.quality_value))
        else:
            parts.append(_quote_token(command.quality_value))
    elif command.verb is ActionVerb.SET_WHITE_BG:
        if command.white_bg_value is None:
            parts.append(AUTO_KEYWORD)
        else:
            parts.append("on" if command.white_bg_value else "off")
    parts.extend(format_selector(command.selector))
    return " ".join(parts)


def action_help_text() -> str:
    return "\n".join((
        "Actions (shared across YAML preprocess.actions, llk --act, and --review):",
        "  exclude [--reason <label>] [selector]              exclude matching images",
        "  keep [selector]                                    restore matching images",
        "  add-tag <t1,t2> [--category general|...] [selector] add tags to matching images",
        "  remove-tag <t1,t2> [selector]                      remove tags (* wildcard supported)",
        "  set-quality <auto|0|1..N|\"text\"> [selector]        set quality tier or custom text",
        "  set-white-bg <on|off|auto> [selector]              override white-bg loss mask",
        "",
        "Selectors (AND-combined; omit to match all images):",
        "  --keys k1,k2               match exact image keys",
        "  --tag-any t1,t2            match any tag (* wildcard supported)",
        "  --tag-all t1,t2            match all tags (* wildcard supported)",
        "  --tag-none t1,t2           match none of these tags",
        "  --missing-tag t1,t2        match images missing any required tag",
        "  --smaller-than N           match area < N*N pixels",
        "  --quality-tier 0,1,2       match quality tier (0 = none)",
        "  --white-bg / --no-white-bg match white-bg status",
        "  --excluded / --kept        match exclusion status",
        "  --invert                   invert the selector match",
    ))


def _is_below_min_size(record: Record, min_size: int, dataset_dir: Path | None) -> bool:
    if min_size <= 0:
        return False
    width, height = record.width, record.height
    if (width <= 0 or height <= 0) and dataset_dir is not None:
        measured = try_image_size(dataset_dir / record.file)
        if measured is not None:
            width, height = measured
    return width > 0 and height > 0 and width * height < min_size**2


def matches_selector(record: Record, state: DatasetState, selector: Selector) -> bool:
    matched = True
    if selector.keys and record.key not in selector.keys:
        matched = False
    tags = record.all_tags if matched else set()
    if matched and selector.tags_any and not any(tags_matching(pat, tags) for pat in selector.tags_any):
        matched = False
    if matched and selector.tags_all and not all(tags_matching(pat, tags) for pat in selector.tags_all):
        matched = False
    if matched and selector.tags_none and any(tags_matching(pat, tags) for pat in selector.tags_none):
        matched = False
    if matched and selector.missing_tags and all(tags_matching(pat, tags) for pat in selector.missing_tags):
        matched = False
    if matched and selector.smaller_than > 0 and not _is_below_min_size(record, selector.smaller_than, state.dataset_dir):
        matched = False
    if matched and selector.quality_tiers:
        if state.quality_tier_by_key.get(record.key, 0) not in selector.quality_tiers:
            matched = False
    if matched and selector.white_bg is not None and state.is_white_bg(record.key) is not selector.white_bg:
        matched = False
    if matched and selector.excluded is not None and (record.key in state.excluded_keys) is not selector.excluded:
        matched = False
    return not matched if selector.invert else matched


def _exclusion_details_for(record: Record, state: DatasetState, command: ActionCommand) -> set[str]:
    if command.reason == DUPLICATE_REASON:
        return {DUPLICATE_EXCLUDE_DETAIL}
    if command.reason:
        return {command.reason}
    selector = command.selector
    if selector.invert:
        return {format_action(command)}
    tags = record.all_tags
    details: set[str] = set()
    for pattern in (*selector.tags_any, *selector.tags_all):
        details.update(tags_matching(pattern, tags))
    for required in selector.missing_tags:
        if not tags_matching(required, tags):
            details.add(f"missing {required}")
    if selector.smaller_than > 0 and _is_below_min_size(record, selector.smaller_than, state.dataset_dir):
        details.add(f"<{selector.smaller_than}px")
    if selector.quality_tiers:
        tier = state.quality_tier_by_key.get(record.key, 0)
        details.add("no quality" if tier == 0 else f"tier {tier}")
    if selector.white_bg is True:
        details.add("white_bg")
    elif selector.white_bg is False:
        details.add("non_white_bg")
    return details or {MANUAL_EXCLUDE_DETAIL}


def _apply_quality_to_record(record: Record, quality_raw: str) -> Record:
    quality_tags = canonical_quality_tags(quality_raw) if quality_raw else []
    updated_tags = dict(record.tags)
    if quality_tags:
        updated_tags[QUALITY_CATEGORY] = quality_tags
    else:
        updated_tags.pop(QUALITY_CATEGORY, None)
    return replace(record, tags=updated_tags)


def _resolve_quality_target(
    value: int | str | None,
    key: str,
    state: DatasetState,
) -> tuple[int | None, str | None, bool]:
    default_tier = state.default_quality_tier_by_key.get(key)
    default_raw = state.default_quality_raw_by_key.get(key)
    if value is None:
        return default_tier, default_raw, False
    if isinstance(value, int):
        if value == 0:
            edited = bool(default_raw)
            return 0, "", edited
        if 1 <= value <= len(state.quality_tiers):
            raw = normalize_quality_tier(state.quality_tiers[value - 1])
            return value, raw, value != default_tier
        return default_tier, default_raw, False
    cleaned = normalize_quality_tier(value)
    if not cleaned:
        return 0, "", bool(default_raw)
    matched_tier: int | None = None
    for index, tier_raw in enumerate(state.quality_tiers, start=1):
        if normalize_quality_tier(tier_raw) == cleaned:
            matched_tier = index
            break
    edited = cleaned != (default_raw or "")
    return matched_tier, cleaned, edited


def _add_tags_to_record(
    record: Record,
    tags_to_add: tuple[str, ...],
    category: str,
) -> tuple[Record, list[str]]:
    updated = {cat: list(values) for cat, values in record.tags.items()}
    actually_added: list[str] = []
    for tag in tags_to_add:
        existing_in_target = tag in updated.get(category, [])
        if existing_in_target:
            continue
        if tag in updated.get(TAGGER_CATEGORY, []):
            updated[TAGGER_CATEGORY] = [item for item in updated[TAGGER_CATEGORY] if item != tag]
            if not updated[TAGGER_CATEGORY]:
                updated.pop(TAGGER_CATEGORY, None)
        already_elsewhere = any(
            cat != QUALITY_CATEGORY and tag in values for cat, values in updated.items()
        )
        if already_elsewhere:
            continue
        updated.setdefault(category, []).append(tag)
        actually_added.append(tag)
    if not actually_added:
        return record, []
    return replace(record, tags=normalize_tags(updated)), actually_added


def _remove_tags_from_record(
    record: Record,
    patterns: tuple[str, ...],
    suggested: Mapping[str, float],
    *,
    has_transparent_background: bool,
) -> tuple[Record, set[str], bool]:
    present = {
        tag
        for cat, values in record.tags.items()
        if cat != QUALITY_CATEGORY
        for tag in values
    }
    matched_present = {tag for pat in patterns for tag in tags_matching(pat, present)}
    matched_suggested = {tag for pat in patterns for tag in tags_matching(pat, suggested)}
    white_bg_targets = (
        {pat for pat in patterns if pat in WHITE_COMPOSITE_BACKGROUND_TAGS}
        if has_transparent_background
        else set()
    )
    blocked = matched_present | matched_suggested | white_bg_targets
    if not matched_present:
        return record, blocked, False
    updated: dict[str, list[str]] = {}
    for cat, values in record.tags.items():
        if cat == QUALITY_CATEGORY:
            updated[cat] = list(values)
            continue
        kept = [tag for tag in values if tag not in matched_present]
        if kept:
            updated[cat] = kept
    return replace(record, tags=updated), blocked, True


def format_action_display(command_text: str, *, max_keys: int = 4) -> str:
    try:
        command = parse_action(command_text)
    except ActionError:
        return command_text
    if len(command.selector.keys) <= max_keys:
        return command_text
    sorted_keys = sorted(command.selector.keys)
    preview = ",".join(sorted_keys[:max_keys])
    replacement = f"--keys <{len(sorted_keys)} keys: {preview},...>"
    return command_text.replace(f"--keys {','.join(sorted_keys)}", replacement, 1)


def _strip_auto_white_bg_tagger_tags(record: Record) -> tuple[Record, bool]:
    tagger_tags = record.tags.get(TAGGER_CATEGORY)
    if not tagger_tags:
        return record, False
    kept = [tag for tag in tagger_tags if tag not in WHITE_COMPOSITE_BACKGROUND_TAGS]
    if len(kept) == len(tagger_tags):
        return record, False
    updated = dict(record.tags)
    if kept:
        updated[TAGGER_CATEGORY] = kept
    else:
        updated.pop(TAGGER_CATEGORY, None)
    return replace(record, tags=updated), True


def _summarize_outcome(command: ActionCommand, matched: int, changed: int) -> str:
    verb = command.verb
    if verb is ActionVerb.EXCLUDE:
        return f"{matched} matched, {changed} excluded"
    if verb is ActionVerb.KEEP:
        return f"{matched} matched, {changed} kept"
    if verb is ActionVerb.ADD_TAG:
        return f"{matched} matched, +{','.join(command.tags)} on {changed}"
    if verb is ActionVerb.REMOVE_TAG:
        return f"{matched} matched, -{','.join(command.tags)} on {changed}"
    if verb is ActionVerb.SET_QUALITY:
        return f"{matched} matched, quality updated on {changed}"
    return f"{matched} matched, white-bg updated on {changed}"


@dataclass(frozen=True)
class ActionPass:
    command: ActionCommand
    source: str = "preset"
    crops_only: bool = False

    @property
    def name(self) -> str:
        return f"act:{format_action(self.command)}"

    def run(self, state: DatasetState, runtime: PassRuntime = PassRuntime()) -> DatasetState:
        command = self.command
        command_text = format_action(command)
        matched_keys: set[str] = set()
        changed_keys: set[str] = set()

        excluded_reasons = dict(state.excluded_reasons)
        removed_by_key = {key: set(tags) for key, tags in state.removed_tags_by_key.items()}
        added_by_key: dict[str, dict[str, list[str]]] = {
            key: {cat: list(tags) for cat, tags in by_cat.items()}
            for key, by_cat in state.added_tags_by_key.items()
        }
        quality_tier_by_key = dict(state.quality_tier_by_key)
        quality_raw_by_key = dict(state.quality_raw_by_key)
        quality_edited_keys = set(state.quality_edited_keys)
        white_bg_override = dict(state.white_bg_override)
        mask_paths = dict(state.mask_paths)
        edited_keys = set(state.edited_keys)
        updated_records: list[Record] = []

        for record in state.records:
            if (self.crops_only and not record.is_crop) or not matches_selector(record, state, command.selector):
                updated_records.append(record)
                continue
            key = record.key
            matched_keys.add(key)

            if command.verb is ActionVerb.EXCLUDE:
                details = _exclusion_details_for(record, state, command)
                added_reasons = {ExclusionReason(source=command_text, detail=detail) for detail in details}
                previous = excluded_reasons.get(key, frozenset())
                combined = previous | added_reasons
                if not previous:
                    changed_keys.add(key)
                excluded_reasons[key] = combined
                updated_records.append(record)

            elif command.verb is ActionVerb.KEEP:
                if excluded_reasons.pop(key, None):
                    changed_keys.add(key)
                updated_records.append(record)

            elif command.verb is ActionVerb.ADD_TAG:
                removed_before = removed_by_key.get(key)
                unblocked = False
                if removed_before:
                    for tag in command.tags:
                        if tag in removed_before:
                            removed_before.discard(tag)
                            unblocked = True
                    if not removed_before:
                        removed_by_key.pop(key, None)
                next_record, added_tags = _add_tags_to_record(record, command.tags, command.category)
                if added_tags or unblocked:
                    changed_keys.add(key)
                if added_tags:
                    cat_bucket = added_by_key.setdefault(key, {}).setdefault(command.category, [])
                    for tag in added_tags:
                        if tag not in cat_bucket:
                            cat_bucket.append(tag)
                updated_records.append(next_record)

            elif command.verb is ActionVerb.REMOVE_TAG:
                suggested = state.suggested_tags.get(key, {})
                next_record, blocked, removed_from_record = _remove_tags_from_record(
                    record,
                    command.tags,
                    suggested,
                    has_transparent_background=key in state.transparent_background_keys,
                )
                prev_removed = removed_by_key.get(key, set())
                new_blocked = blocked - prev_removed
                if blocked:
                    removed_by_key[key] = prev_removed | blocked
                if key in added_by_key:
                    for cat in list(added_by_key[key]):
                        remaining = [tag for tag in added_by_key[key][cat] if tag not in blocked]
                        if remaining:
                            added_by_key[key][cat] = remaining
                        else:
                            added_by_key[key].pop(cat, None)
                    if not added_by_key[key]:
                        added_by_key.pop(key, None)
                if removed_from_record or new_blocked:
                    changed_keys.add(key)
                updated_records.append(next_record)

            elif command.verb is ActionVerb.SET_QUALITY:
                target_tier, target_raw, is_edited = _resolve_quality_target(command.quality_value, key, state)
                prev_tier = quality_tier_by_key.get(key)
                prev_raw = quality_raw_by_key.get(key)
                prev_edited = key in quality_edited_keys
                if target_tier is None:
                    quality_tier_by_key.pop(key, None)
                else:
                    quality_tier_by_key[key] = target_tier
                if target_raw is None:
                    quality_raw_by_key.pop(key, None)
                else:
                    quality_raw_by_key[key] = target_raw
                if is_edited:
                    quality_edited_keys.add(key)
                else:
                    quality_edited_keys.discard(key)
                next_record = _apply_quality_to_record(record, target_raw or "")
                if (target_tier != prev_tier or target_raw != prev_raw or is_edited != prev_edited
                        or next_record != record):
                    changed_keys.add(key)
                updated_records.append(next_record)

            elif command.verb is ActionVerb.SET_WHITE_BG:
                prev_override = white_bg_override.get(key)
                prev_mask = mask_paths.get(key)
                next_record = record
                if command.white_bg_value is None:
                    white_bg_override.pop(key, None)
                    if (detected := state.detected_mask_paths.get(key)) is not None:
                        mask_paths[key] = detected
                    else:
                        mask_paths.pop(key, None)
                elif command.white_bg_value is False:
                    white_bg_override[key] = False
                    mask_paths.pop(key, None)
                    next_record, _ = _strip_auto_white_bg_tagger_tags(record)
                else:
                    white_bg_override[key] = True
                    detected = state.detected_mask_paths.get(key)
                    if detected is not None:
                        mask_paths[key] = detected
                    elif 0.0 < runtime.white_bg_loss_weight < 1.0:
                        ensured = ensure_white_background_mask(
                            state.dataset_dir,
                            record,
                            runtime.cache_dir,
                            runtime.white_bg_loss_weight,
                            ensure_files=runtime.ensure_files,
                        )
                        if ensured is not None:
                            mask_paths[key] = ensured
                if (white_bg_override.get(key) != prev_override or mask_paths.get(key) != prev_mask
                        or next_record != record):
                    changed_keys.add(key)
                updated_records.append(next_record)

        if self.source == "review" and command.verb in (ActionVerb.ADD_TAG, ActionVerb.REMOVE_TAG):
            edited_keys |= changed_keys
        outcome = ActionOutcome(
            command=command_text,
            source=self.source,
            matched_keys=frozenset(matched_keys),
            changed_keys=frozenset(changed_keys),
            summary=_summarize_outcome(command, len(matched_keys), len(changed_keys)),
        )
        frozen_removed = {key: frozenset(tags) for key, tags in removed_by_key.items() if tags}
        frozen_added: dict[str, Mapping[str, tuple[str, ...]]] = {
            key: {cat: tuple(tags) for cat, tags in by_cat.items() if tags}
            for key, by_cat in added_by_key.items()
            if by_cat
        }
        updated_dedup = state.dedup
        if updated_dedup is not None:
            by_key = {record.key: record for record in updated_records}
            updated_dedup = replace(
                updated_dedup,
                records=[by_key[record.key] for record in updated_dedup.records if record.key in by_key],
            )
        return replace(
            state,
            records=tuple(updated_records),
            dedup=updated_dedup,
            excluded_reasons=excluded_reasons,
            removed_tags_by_key=frozen_removed,
            added_tags_by_key=frozen_added,
            edited_keys=frozenset(edited_keys),
            quality_tier_by_key=quality_tier_by_key,
            quality_raw_by_key=quality_raw_by_key,
            quality_edited_keys=frozenset(quality_edited_keys),
            white_bg_override=white_bg_override,
            mask_paths=mask_paths,
            action_outcomes=(*state.action_outcomes, outcome),
        )


@dataclass(frozen=True)
class CropActionsPass:
    name: str = "crop_actions"

    def run(self, state: DatasetState, runtime: PassRuntime = PassRuntime()) -> DatasetState:
        if not any(record.is_crop for record in state.records):
            return state
        outcomes = list(state.action_outcomes)
        current = state
        changed_any = False
        for index, outcome in enumerate(state.action_outcomes):
            command = parse_action(outcome.command)
            if not any(is_crop_key(key) for key in command.selector.keys):
                continue
            next_state = ActionPass(command=command, source=outcome.source, crops_only=True).run(current, runtime)
            crop_outcome = next_state.action_outcomes[-1]
            merged_matched = outcome.matched_keys | crop_outcome.matched_keys
            merged_changed = outcome.changed_keys | crop_outcome.changed_keys
            outcomes[index] = ActionOutcome(
                command=outcome.command,
                source=outcome.source,
                matched_keys=merged_matched,
                changed_keys=merged_changed,
                summary=_summarize_outcome(command, len(merged_matched), len(merged_changed)),
            )
            current = replace(next_state, action_outcomes=tuple(outcomes))
            changed_any = True
        return current if changed_any else state


def action_passes_for(commands: Sequence[str], *, source: str = "preset") -> tuple[ActionPass, ...]:
    return tuple(ActionPass(parse_action(command), source=source) for command in commands)


def _is_compactable(command: ActionCommand) -> bool:
    if not command.selector.is_key_only:
        return False
    if command.verb is ActionVerb.REMOVE_TAG and any(WILDCARD in tag for tag in command.tags):
        return False
    return True


def _compact_key_segment(
    segment: Sequence[ActionCommand],
    baseline_excluded: frozenset[str] | None,
    *,
    preserve_auto_resets: bool,
) -> list[ActionCommand]:
    excl_state: dict[str, tuple[str, str]] = {}
    added_tags: dict[str, dict[str, str]] = defaultdict(dict)
    removed_tags: dict[str, set[str]] = defaultdict(set)
    quality_state: dict[str, int | str | None] = {}
    white_bg_state: dict[str, bool | None] = {}

    for command in segment:
        for key in command.selector.keys:
            if command.verb is ActionVerb.EXCLUDE:
                excl_state[key] = ("exclude", command.reason)
            elif command.verb is ActionVerb.KEEP:
                if baseline_excluded is not None and key not in baseline_excluded:
                    excl_state.pop(key, None)
                else:
                    excl_state[key] = ("keep", "")
            elif command.verb is ActionVerb.ADD_TAG:
                for tag in command.tags:
                    removed_tags[key].discard(tag)
                    added_tags[key][tag] = command.category
            elif command.verb is ActionVerb.REMOVE_TAG:
                for tag in command.tags:
                    added_tags[key].pop(tag, None)
                    removed_tags[key].add(tag)
            elif command.verb is ActionVerb.SET_QUALITY:
                if command.quality_value is None and not preserve_auto_resets:
                    quality_state.pop(key, None)
                else:
                    quality_state[key] = command.quality_value
            elif command.verb is ActionVerb.SET_WHITE_BG:
                if command.white_bg_value is None and not preserve_auto_resets:
                    white_bg_state.pop(key, None)
                else:
                    white_bg_state[key] = command.white_bg_value

    emitted: list[ActionCommand] = []

    by_excl: dict[tuple[str, str], set[str]] = defaultdict(set)
    for key, pair in excl_state.items():
        by_excl[pair].add(key)
    for (kind, reason), keys in sorted(by_excl.items()):
        verb = ActionVerb.EXCLUDE if kind == "exclude" else ActionVerb.KEEP
        emitted.append(ActionCommand(verb=verb, selector=Selector(keys=frozenset(keys)), reason=reason))

    by_removed: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for key, tags in removed_tags.items():
        if tags:
            by_removed[tuple(sorted(tags))].add(key)
    for tag_tuple, keys in sorted(by_removed.items()):
        emitted.append(ActionCommand(verb=ActionVerb.REMOVE_TAG, selector=Selector(keys=frozenset(keys)), tags=tag_tuple))

    by_added: dict[tuple[str, tuple[str, ...]], set[str]] = defaultdict(set)
    for key, tag_to_cat in added_tags.items():
        by_cat: dict[str, list[str]] = defaultdict(list)
        for tag, category in sorted(tag_to_cat.items()):
            by_cat[category].append(tag)
        for category, tag_list in by_cat.items():
            by_added[(category, tuple(tag_list))].add(key)
    for (category, tag_tuple), keys in sorted(by_added.items()):
        emitted.append(ActionCommand(
            verb=ActionVerb.ADD_TAG,
            selector=Selector(keys=frozenset(keys)),
            tags=tag_tuple,
            category=category,
        ))

    by_quality: dict[tuple[str, int | str | None], set[str]] = defaultdict(set)
    for key, value in quality_state.items():
        by_quality[(type(value).__name__, value)].add(key)
    for (_, value), keys in sorted(by_quality.items(), key=lambda item: (item[0][0], str(item[0][1]))):
        emitted.append(ActionCommand(
            verb=ActionVerb.SET_QUALITY,
            selector=Selector(keys=frozenset(keys)),
            quality_value=value,
        ))

    by_white_bg: dict[bool | None, set[str]] = defaultdict(set)
    for key, mode in white_bg_state.items():
        by_white_bg[mode].add(key)
    for mode, keys in sorted(by_white_bg.items(), key=lambda item: (-1 if item[0] is None else int(item[0]))):
        emitted.append(ActionCommand(
            verb=ActionVerb.SET_WHITE_BG,
            selector=Selector(keys=frozenset(keys)),
            white_bg_value=mode,
        ))

    return emitted


def compact_actions(
    commands: Sequence[ActionCommand],
    *,
    baseline_excluded: frozenset[str] | None = None,
    preserve_auto_resets: bool = False,
) -> list[ActionCommand]:
    result: list[ActionCommand] = []
    segment: list[ActionCommand] = []
    seen_predicate = False

    def flush() -> None:
        if not segment:
            return
        baseline = None if seen_predicate else baseline_excluded
        result.extend(_compact_key_segment(segment, baseline, preserve_auto_resets=preserve_auto_resets or seen_predicate))
        segment.clear()

    for command in commands:
        if _is_compactable(command):
            segment.append(command)
        else:
            flush()
            result.append(command)
            seen_predicate = True
    flush()
    return result


def append_and_compact(
    existing: Sequence[str],
    additions: Sequence[str],
    *,
    baseline_excluded: frozenset[str] | None = None,
    preserve_auto_resets: bool = False,
) -> list[str]:
    parsed = [parse_action(cmd) for cmd in (*existing, *additions)]
    compacted = compact_actions(
        parsed,
        baseline_excluded=baseline_excluded,
        preserve_auto_resets=preserve_auto_resets,
    )
    return [format_action(cmd) for cmd in compacted]


def legacy_preset_actions(
    *,
    include_images: Iterable[str] = (),
    exclude_images: Iterable[str] = (),
    min_size: int = 0,
    remove_tags: Iterable[str] = (),
) -> tuple[str, ...]:
    commands: list[ActionCommand] = []
    excluded = _parse_tag_list(exclude_images)
    if excluded:
        commands.append(ActionCommand(verb=ActionVerb.EXCLUDE, selector=Selector(tags_any=excluded)))
    required = _parse_tag_list(include_images)
    if required:
        commands.append(ActionCommand(verb=ActionVerb.EXCLUDE, selector=Selector(missing_tags=required)))
    if min_size > 0:
        commands.append(ActionCommand(verb=ActionVerb.EXCLUDE, selector=Selector(smaller_than=min_size)))
    stripped = _parse_tag_list(remove_tags)
    if stripped:
        commands.append(ActionCommand(verb=ActionVerb.REMOVE_TAG, tags=stripped))
    return tuple(format_action(cmd) for cmd in commands)


def _legacy_actions_from(legacy: LegacyCuration, raw_records: Sequence[Record]) -> list[str]:
    commands: list[ActionCommand] = []
    by_key = {record.key: record for record in raw_records}

    dup_keys = legacy.dropped_as_duplicates
    manual_keys = legacy.dropped_keys - dup_keys
    if dup_keys:
        commands.append(ActionCommand(
            verb=ActionVerb.EXCLUDE,
            selector=Selector(keys=dup_keys),
            reason=DUPLICATE_REASON,
        ))
    if manual_keys:
        commands.append(ActionCommand(verb=ActionVerb.EXCLUDE, selector=Selector(keys=manual_keys)))

    for key, edited_by_cat in sorted(legacy.edited_tags.items()):
        raw_record = by_key.get(key)
        if raw_record is None:
            continue
        raw_norm = normalize_tags(raw_record.tags)
        raw_all = {tag for tags in raw_norm.values() for tag in tags}
        edited_all = {tag for tags in edited_by_cat.values() for tag in tags}
        removed = sorted(raw_all - edited_all)
        if removed:
            commands.append(ActionCommand(
                verb=ActionVerb.REMOVE_TAG,
                selector=Selector(keys=frozenset({key})),
                tags=tuple(removed),
            ))
        for category, tags in edited_by_cat.items():
            if category not in VALID_TAG_CATEGORIES:
                continue
            added = [tag for tag in tags if tag not in raw_all]
            if added:
                commands.append(ActionCommand(
                    verb=ActionVerb.ADD_TAG,
                    selector=Selector(keys=frozenset({key})),
                    tags=tuple(added),
                    category=category,
                ))

    for key, rejected in sorted(legacy.rejected_tags.items()):
        rejected_list = _parse_tag_list(rejected)
        if rejected_list:
            commands.append(ActionCommand(
                verb=ActionVerb.REMOVE_TAG,
                selector=Selector(keys=frozenset({key})),
                tags=rejected_list,
            ))

    for key, value in sorted(legacy.edited_quality.items()):
        commands.append(ActionCommand(
            verb=ActionVerb.SET_QUALITY,
            selector=Selector(keys=frozenset({key})),
            quality_value=value,
        ))

    return [format_action(cmd) for cmd in compact_actions(commands)]


def migrate_legacy_curation(curation: Curation, raw_records: Sequence[Record]) -> Curation:
    if curation.legacy is None:
        return curation
    migrated = _legacy_actions_from(curation.legacy, raw_records)
    return Curation(
        actions=[*migrated, *curation.actions],
        confirmed_pairs=set(curation.confirmed_pairs),
        bucket_options=curation.bucket_options,
        legacy=None,
    )
