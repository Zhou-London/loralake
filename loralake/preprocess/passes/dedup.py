import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path

import numpy as np

from ...core.dataset import Record, record_key, record_parents
from ...core.errors import LoralakeError
from ...core.net import RequestError
from ..fingerprint import CACHE_FILE as DEDUP_CACHE_FILE, Fingerprints, KeyPair, file_signature, hash_words
from ..pipeline import DatasetState, DedupResult, ExclusionReason, PassRuntime, Relation, ReviewGroup
from ..state import DEDUP_AUTO, DedupMode, ordered_pair
from .lookalike import (
    EMBEDDING_FILE,
    MODEL,
    cached_embeddings,
    embed_new_images,
    images_without_embedding,
    lookalike_above_usual,
    lookalike_pairs,
    model_path,
)

# 256 位里无关图片距离几乎在 90 以上，同图变体基本在 80 以内
MAX_HASH_DISTANCE = 80
AUTO_DEDUP_PARENT_MAX_HASH_DISTANCE = 96
AUTO_DEDUP_PARENT_MIN_SSCD_ABOVE_USUAL = 0.10
SAME_IMAGE_ASPECT_TOLERANCE = 0.02
SAME_IMAGE_MAX_BLOCK_DIFF = 10.0

AUTO_DUPLICATE_EXCLUDE_DETAIL = "auto_duplicate"
AUTO_DEDUP_SOURCE_PREFIX = "dedup:auto"

DEGRADED_TAGS = frozenset({
    "md5_mismatch", "downscaled", "resized", "jpeg_artifacts",
    "bad_source", "lossy-lossless", "lowres", "scan", "photo_(medium)", "blurry",
})
HEAVY_OVERLAY_TAGS = frozenset({
    "english_text", "chinese_text", "japanese_text", "korean_text", "text_focus",
    "speech_bubble", "thought_bubble", "watermark", "sample_watermark", "dated",
    "character_name", "border", "white_border", "black_border", "letterboxed",
    "pillarboxed", "framed", "magazine_cover", "censored", "mosaic_censoring", "bar_censor",
})
LIGHT_OVERLAY_TAGS = frozenset({"logo", "copyright_notice", "company_name", "signature"})
TEXTLESS_BONUS_TAGS = frozenset({"textless_version", "no_text"})
CROPPED_TAGS = frozenset({"cropped"})

DEGRADED_PENALTY = -2.5
HEAVY_OVERLAY_BASE_PENALTY = 1.5
HEAVY_OVERLAY_EXTRA_PENALTY = 0.5
HEAVY_OVERLAY_MAX_PENALTY = 2.5
LIGHT_OVERLAY_PENALTY = -0.5
TEXTLESS_BONUS = 0.4
CROPPED_PENALTY = -0.6
WHITE_BG_SIBLING_PENALTY = -0.5
RESOLUTION_BASELINE_SIDE = 512.0
RESOLUTION_MIN_LOG = -1.0
RESOLUTION_MAX_LOG = 2.0
RESOLUTION_WEIGHT = 0.8
AESTHETIC_SCORE_WEIGHT = 1.5
TAG_RICHNESS_CAP = 40.0
TAG_RICHNESS_WEIGHT = 0.15

type RelatedPairs = dict[KeyPair, frozenset[Relation]]


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a: str, b: str) -> None:
        self.parent[self.find(a)] = self.find(b)

    def groups(self) -> list[list[str]]:
        groups: dict[str, list[str]] = {}
        for item in self.parent:
            groups.setdefault(self.find(item), []).append(item)
        return list(groups.values())


def _pairs_with_similar_hash(fingerprints: Fingerprints) -> list[KeyPair]:
    keys = sorted(fingerprints.of_image)
    if len(keys) < 2:
        return []
    hashes = np.stack([hash_words(fingerprints.of_image[key]["phash"]) for key in keys])
    similar: list[KeyPair] = []
    for i in range(len(keys) - 1):
        distances = np.bitwise_count(hashes[i] ^ hashes[i + 1:]).sum(axis=1)
        similar += [(keys[i], keys[i + 1 + j]) for j in np.nonzero(distances <= MAX_HASH_DISTANCE)[0]]
    return similar


def _hash_distance(fingerprints: Fingerprints, a: str, b: str) -> int | None:
    entry_a = fingerprints.of_image.get(a)
    entry_b = fingerprints.of_image.get(b)
    if entry_a is None or entry_b is None:
        return None
    words_a = hash_words(entry_a["phash"])
    words_b = hash_words(entry_b["phash"])
    return int(np.bitwise_count(words_a ^ words_b).sum())


def _pairs_with_same_pixels(similar_hash: list[KeyPair], fingerprints: Fingerprints) -> set[KeyPair]:
    def same_aspect(a: str, b: str) -> bool:
        ratio = fingerprints.aspect_ratio(a) / fingerprints.aspect_ratio(b)
        return bool(abs(np.log(ratio)) <= SAME_IMAGE_ASPECT_TOLERANCE)

    same_aspect_pairs = [pair for pair in similar_hash if same_aspect(*pair)]
    fingerprints.compare_pixels(same_aspect_pairs)
    return {pair for pair in same_aspect_pairs
            if (block_diff := fingerprints.block_diff(*pair)) is not None and block_diff <= SAME_IMAGE_MAX_BLOCK_DIFF}


def _families_under_the_same_parent_post(records: list[Record]) -> list[list[str]]:
    present = {record.key for record in records}
    families = _UnionFind()
    for record in records:
        if record.parent_id is not None:
            families.union(record.key, record_key(record.site, record.parent_id))
    return [members for family in families.groups() if len(members := sorted(present.intersection(family))) > 1]


def find_related_pairs(dataset_dir: Path, records: list[Record]) -> RelatedPairs:
    fingerprints = Fingerprints(dataset_dir, {record.key: dataset_dir / record.file for record in records})
    similar_hash = _pairs_with_similar_hash(fingerprints)
    same_pixels = _pairs_with_same_pixels(similar_hash, fingerprints)
    fingerprints.save()
    families = _families_under_the_same_parent_post(records)
    family_of = {key: index for index, family in enumerate(families) for key in family}

    def joins_two_families(pair: KeyPair) -> bool:
        joined = {family_of.get(key) for key in pair}
        return len(joined) == 2 and None not in joined

    similar_features = [pair for pair in lookalike_pairs(cached_embeddings(dataset_dir, fingerprints.signatures))
                        if not joins_two_families(pair)]

    relations: defaultdict[KeyPair, set[Relation]] = defaultdict(set)
    for relation, pairs in ((Relation.SIMILAR_HASH, similar_hash), (Relation.SAME_PIXELS, same_pixels),
                            (Relation.SIMILAR_FEATURES, similar_features),
                            (Relation.SAME_PARENT_POST, [pair for family in families
                                                         for pair in combinations(family, 2)])):
        for a, b in pairs:
            relations[ordered_pair(a, b)].add(relation)
    return {pair: frozenset(found) for pair, found in relations.items()}


def _preference_as_keeper(record: Record) -> tuple[int, bool, int]:
    return (-record.width * record.height, bool(record.all_tags & DEGRADED_TAGS), record.id)


def auto_keep_score(
    record: Record,
    *,
    quality_score: float | None = None,
    is_white_bg: bool = False,
    group_has_non_white_bg: bool = False,
) -> float:
    tags = record.all_tags
    score = 0.0
    if tags & DEGRADED_TAGS:
        score += DEGRADED_PENALTY
    if heavy_hits := len(tags & HEAVY_OVERLAY_TAGS):
        score -= min(
            HEAVY_OVERLAY_MAX_PENALTY,
            HEAVY_OVERLAY_BASE_PENALTY + HEAVY_OVERLAY_EXTRA_PENALTY * (heavy_hits - 1),
        )
    if tags & LIGHT_OVERLAY_TAGS:
        score += LIGHT_OVERLAY_PENALTY
    if tags & TEXTLESS_BONUS_TAGS:
        score += TEXTLESS_BONUS
    if tags & CROPPED_TAGS:
        score += CROPPED_PENALTY
    if is_white_bg and group_has_non_white_bg:
        score += WHITE_BG_SIBLING_PENALTY

    area = max(1, record.width * record.height)
    effective_side = math.sqrt(area)
    log_scale = min(max(math.log2(effective_side / RESOLUTION_BASELINE_SIDE), RESOLUTION_MIN_LOG), RESOLUTION_MAX_LOG)
    score += log_scale * RESOLUTION_WEIGHT

    if quality_score is not None:
        score += quality_score * AESTHETIC_SCORE_WEIGHT

    general_count = len(record.tags.get("general", ()))
    score += min(general_count / TAG_RICHNESS_CAP, 1.0) * TAG_RICHNESS_WEIGHT
    return score


def _keepers_of_same_images(related: RelatedPairs, by_key: dict[str, Record]) -> dict[str, str]:
    same = _UnionFind()
    for (a, b), relations in related.items():
        if Relation.SAME_PIXELS in relations:
            same.union(a, b)
    return {key: min(members, key=lambda member: _preference_as_keeper(by_key[member]))
            for members in same.groups() for key in members}


def _collapsed_relations(related: RelatedPairs, keeper_of: Mapping[str, str]) -> dict[KeyPair, frozenset[Relation]]:
    relations_of: defaultdict[KeyPair, set[Relation]] = defaultdict(set)
    for (a, b), relations in related.items():
        kept_a, kept_b = keeper_of.get(a, a), keeper_of.get(b, b)
        if Relation.SAME_PIXELS in relations or kept_a == kept_b:
            continue
        relations_of[ordered_pair(kept_a, kept_b)] |= relations
    return {pair: frozenset(rels) for pair, rels in relations_of.items()}


def _review_groups(
    collapsed: Mapping[KeyPair, frozenset[Relation]],
    by_key: dict[str, Record],
    confirmed_pairs: set[KeyPair],
    dropped_keys: set[str],
    *,
    auto_settled: bool = False,
) -> list[ReviewGroup]:
    connected = _UnionFind()
    for a, b in collapsed:
        connected.union(a, b)
    pairs_by_root: dict[str, list[KeyPair]] = {}
    for pair in sorted(collapsed):
        pairs_by_root.setdefault(connected.find(pair[0]), []).append(pair)

    groups = []
    for pairs in pairs_by_root.values():
        keys = sorted({key for pair in pairs for key in pair}, key=lambda key: by_key[key].id)
        at_most_one_kept = sum(key not in dropped_keys for key in keys) <= 1
        all_confirmed = all(pair in confirmed_pairs for pair in pairs)
        relations = frozenset().union(*(collapsed[pair] for pair in pairs))
        groups.append(ReviewGroup(keys, pairs, relations, settled=auto_settled or at_most_one_kept or all_confirmed))
    return sorted(groups, key=lambda group: by_key[group.keys[0]].id)


type _ParentVisualCacheKey = tuple[str, str, str, frozenset[KeyPair]]
_PARENT_VISUAL_MATCH_CACHE: dict[_ParentVisualCacheKey, frozenset[KeyPair]] = {}


def _optional_file_signature(path: Path) -> str:
    return file_signature(path) if path.is_file() else ""


def _parent_visual_matches(
    dataset_dir: Path,
    records: list[Record],
    parent_only_pairs: frozenset[KeyPair],
) -> frozenset[KeyPair]:
    if not parent_only_pairs:
        return frozenset()
    cache_key: _ParentVisualCacheKey = (
        str(dataset_dir.resolve()),
        _optional_file_signature(dataset_dir / DEDUP_CACHE_FILE),
        _optional_file_signature(dataset_dir / EMBEDDING_FILE),
        parent_only_pairs,
    )
    if (cached := _PARENT_VISUAL_MATCH_CACHE.get(cache_key)) is not None:
        return cached
    involved = {key for pair in parent_only_pairs for key in pair}
    paths = {
        record.key: dataset_dir / record.file
        for record in records
        if record.key in involved and (dataset_dir / record.file).is_file()
    }
    if len(paths) < 2:
        _PARENT_VISUAL_MATCH_CACHE[cache_key] = frozenset()
        return frozenset()
    fingerprints = Fingerprints(dataset_dir, paths)
    embeddings = cached_embeddings(dataset_dir, fingerprints.signatures)
    sscd_scores = lookalike_above_usual(embeddings, min_above_usual=AUTO_DEDUP_PARENT_MIN_SSCD_ABOVE_USUAL)
    matched = frozenset(
        pair
        for pair in parent_only_pairs
        if (
            ((distance := _hash_distance(fingerprints, *pair)) is not None
             and distance <= AUTO_DEDUP_PARENT_MAX_HASH_DISTANCE)
            or sscd_scores.get(pair, -1.0) >= AUTO_DEDUP_PARENT_MIN_SSCD_ABOVE_USUAL
        )
    )
    _PARENT_VISUAL_MATCH_CACHE[cache_key] = matched
    return matched


def _resolve_auto_duplicates(
    state: DatasetState,
    active_records: list[Record],
    collapsed: Mapping[KeyPair, frozenset[Relation]],
) -> tuple[dict[str, str], dict[str, frozenset[ExclusionReason]]]:
    by_key = {record.key: record for record in active_records}
    kept_keys = {key for key in by_key if key not in state.excluded_keys}
    confirmed = state.curation.confirmed_pairs

    all_parent_only_pairs = frozenset(
        pair
        for pair, rels in collapsed.items()
        if Relation.SIMILAR_HASH not in rels
        and Relation.SIMILAR_FEATURES not in rels
        and Relation.SAME_PARENT_POST in rels
    )
    candidate_pairs = [
        (pair, rels)
        for pair, rels in collapsed.items()
        if pair[0] in kept_keys and pair[1] in kept_keys and pair not in confirmed
    ]
    visual_parent_pairs = (
        _parent_visual_matches(state.dataset_dir, active_records, all_parent_only_pairs)
        if any(pair in all_parent_only_pairs for pair, _ in candidate_pairs)
        else frozenset()
    )

    visual_clusters = _UnionFind()
    for pair, rels in candidate_pairs:
        has_direct_visual = Relation.SIMILAR_HASH in rels or Relation.SIMILAR_FEATURES in rels
        if not has_direct_visual and Relation.SAME_PARENT_POST in rels:
            has_direct_visual = pair in visual_parent_pairs
        if has_direct_visual:
            visual_clusters.union(pair[0], pair[1])

    auto_resolved_kept: dict[str, str] = {}
    excluded_reasons = dict(state.excluded_reasons)
    for members in visual_clusters.groups():
        if len(members) < 2:
            continue
        group_has_non_white_bg = any(not state.is_white_bg(key) for key in members)
        winner = max(
            members,
            key=lambda key: (
                auto_keep_score(
                    by_key[key],
                    quality_score=state.quality_scores.get(key),
                    is_white_bg=state.is_white_bg(key),
                    group_has_non_white_bg=group_has_non_white_bg,
                ),
                -by_key[key].id,
            ),
        )
        reason = ExclusionReason(source=f"{AUTO_DEDUP_SOURCE_PREFIX} (kept {winner})", detail=AUTO_DUPLICATE_EXCLUDE_DETAIL)
        for member in members:
            if member == winner:
                continue
            auto_resolved_kept[member] = winner
            excluded_reasons[member] = excluded_reasons.get(member, frozenset()) | {reason}
    return auto_resolved_kept, excluded_reasons


def _exact_dedup(
    dataset_dir: Path,
    records: list[Record],
    related: RelatedPairs | None,
) -> tuple[dict[str, Record], list[Record], dict[str, str], dict[KeyPair, frozenset[Relation]]]:
    by_key = {record.key: record for record in records}
    pairs = find_related_pairs(dataset_dir, records) if related is None else related
    keeper_of = _keepers_of_same_images(pairs, by_key)
    kept_instead_of = {key: keeper for key, keeper in keeper_of.items() if key != keeper}
    active_records = [record for record in records if record.key not in kept_instead_of]
    return by_key, active_records, kept_instead_of, _collapsed_relations(pairs, keeper_of)


def deduplicate(dataset_dir: Path, records: list[Record], confirmed_pairs: set[KeyPair],
                excluded_keys: set[str], related: RelatedPairs | None = None) -> DedupResult:
    by_key, active_records, kept_instead_of, collapsed = _exact_dedup(dataset_dir, records, related)
    return DedupResult(
        records=active_records,
        kept_instead_of=kept_instead_of,
        groups=_review_groups(collapsed, by_key, confirmed_pairs, excluded_keys),
    )


def _with_parent_ids(records: tuple[Record, ...], parent_of: dict[str, int | None]) -> tuple[Record, ...]:
    return tuple(
        replace(record, parent_id=parent_of[record.key], parent_is_recorded=True)
        if record.key in parent_of else record
        for record in records
    )


@dataclass(frozen=True)
class DedupPass:
    mode: DedupMode = True
    related: RelatedPairs | None = None
    name: str = "dedup"

    def _compute_missing(self, state: DatasetState, runtime: PassRuntime) -> DatasetState:
        current = state
        if runtime.resolve_parent_posts is not None and not all(r.parent_is_recorded for r in state.raw_records):
            try:
                parent_of = runtime.resolve_parent_posts(list(state.raw_records))
                record_parents(state.dataset_dir, parent_of)
                current = replace(
                    current,
                    raw_records=_with_parent_ids(current.raw_records, parent_of),
                    records=_with_parent_ids(current.records, parent_of),
                )
            except (LoralakeError, RequestError) as e:
                if runtime.on_warning is not None:
                    runtime.on_warning(f"parent-post lookup failed ({e}); skipping parent grouping")
        paths = current.image_paths
        if runtime.cache_dir is not None and images_without_embedding(current.dataset_dir, paths):
            model_file = model_path(runtime.cache_dir)
            try:
                if not model_file.exists() and runtime.ensure_files is not None:
                    runtime.ensure_files("dedup model", {model_file: MODEL})
                embed_new_images(current.dataset_dir, paths, model_file, runtime.progress_callback("dedup"))
            except (LoralakeError, RequestError) as e:
                if runtime.on_warning is not None:
                    runtime.on_warning(f"visual similarity skipped: {e}")
        return current

    def run(self, state: DatasetState, runtime: PassRuntime = PassRuntime()) -> DatasetState:
        current = self._compute_missing(state, runtime) if runtime.compute_missing else state
        if not current.records:
            return current
        by_key, active_records, kept_instead_of, collapsed = _exact_dedup(
            current.dataset_dir, list(current.records), self.related,
        )
        auto_resolved_kept: dict[str, str] = {}
        is_auto = self.mode == DEDUP_AUTO
        if is_auto:
            auto_resolved_kept, excluded_reasons = _resolve_auto_duplicates(current, active_records, collapsed)
            current = replace(current, excluded_reasons=excluded_reasons)

        dedup = DedupResult(
            records=active_records,
            kept_instead_of=kept_instead_of,
            groups=_review_groups(
                collapsed,
                by_key,
                current.curation.confirmed_pairs,
                set(current.excluded_keys),
                auto_settled=is_auto,
            ),
            auto_resolved_kept=auto_resolved_kept,
        )
        return replace(current, dedup=dedup)
