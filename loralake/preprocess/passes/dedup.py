from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path

import numpy as np

from ...core.dataset import Record, record_key, record_parents
from ...core.errors import LoralakeError
from ...core.net import RequestError
from ..fingerprint import Fingerprints, KeyPair, hash_words
from ..pipeline import DatasetState, DedupResult, PassRuntime, Relation, ReviewGroup
from ..state import ordered_pair
from .lookalike import MODEL, cached_embeddings, embed_new_images, images_without_embedding, lookalike_pairs, model_path

# 256 位里无关图片距离几乎在 90 以上，同图变体基本在 80 以内
MAX_HASH_DISTANCE = 80
SAME_IMAGE_ASPECT_TOLERANCE = 0.02
SAME_IMAGE_MAX_BLOCK_DIFF = 10.0
DEGRADED_TAGS = frozenset({"md5_mismatch", "downscaled", "resized", "jpeg_artifacts"})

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


def _keepers_of_same_images(related: RelatedPairs, by_key: dict[str, Record]) -> dict[str, str]:
    same = _UnionFind()
    for (a, b), relations in related.items():
        if Relation.SAME_PIXELS in relations:
            same.union(a, b)
    return {key: min(members, key=lambda member: _preference_as_keeper(by_key[member]))
            for members in same.groups() for key in members}


def _review_groups(related: RelatedPairs, keeper_of: dict[str, str], by_key: dict[str, Record],
                   confirmed_pairs: set[KeyPair], dropped_keys: set[str]) -> list[ReviewGroup]:
    connected = _UnionFind()
    relations_of: defaultdict[KeyPair, set[Relation]] = defaultdict(set)
    for (a, b), relations in related.items():
        kept_a, kept_b = keeper_of.get(a, a), keeper_of.get(b, b)
        if Relation.SAME_PIXELS in relations or kept_a == kept_b:
            continue
        connected.union(kept_a, kept_b)
        relations_of[ordered_pair(kept_a, kept_b)] |= relations
    pairs_by_root: dict[str, list[KeyPair]] = {}
    for pair in sorted(relations_of):
        pairs_by_root.setdefault(connected.find(pair[0]), []).append(pair)

    groups = []
    for pairs in pairs_by_root.values():
        keys = sorted({key for pair in pairs for key in pair}, key=lambda key: by_key[key].id)
        at_most_one_kept = sum(key not in dropped_keys for key in keys) <= 1
        all_confirmed = all(pair in confirmed_pairs for pair in pairs)
        relations = frozenset().union(*(relations_of[pair] for pair in pairs))
        groups.append(ReviewGroup(keys, pairs, relations, settled=at_most_one_kept or all_confirmed))
    return sorted(groups, key=lambda group: by_key[group.keys[0]].id)


def deduplicate(dataset_dir: Path, records: list[Record], confirmed_pairs: set[KeyPair],
                excluded_keys: set[str], related: RelatedPairs | None = None) -> DedupResult:
    by_key = {record.key: record for record in records}
    pairs = find_related_pairs(dataset_dir, records) if related is None else related
    keeper_of = _keepers_of_same_images(pairs, by_key)
    kept_instead_of = {key: keeper for key, keeper in keeper_of.items() if key != keeper}
    return DedupResult(
        records=[record for record in records if record.key not in kept_instead_of],
        kept_instead_of=kept_instead_of,
        groups=_review_groups(pairs, keeper_of, by_key, confirmed_pairs, excluded_keys),
    )


def _with_parent_ids(records: tuple[Record, ...], parent_of: dict[str, int | None]) -> tuple[Record, ...]:
    return tuple(
        replace(record, parent_id=parent_of[record.key], parent_is_recorded=True)
        if record.key in parent_of else record
        for record in records
    )


@dataclass(frozen=True)
class DedupPass:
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
        dedup = deduplicate(
            current.dataset_dir,
            list(current.records),
            current.curation.confirmed_pairs,
            set(current.excluded_keys),
            related=self.related,
        )
        return replace(current, dedup=dedup)
