from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from pathlib import Path

import numpy as np

from ..core.dataset import Record, record_key
from .curation import KeyPair, ordered_pair
from .fingerprint import Fingerprints, hash_words
from .lookalike import cached_embeddings, lookalike_pairs

# 256 位里无关图片的距离几乎都在 90 以上（集中在 110～140），同一张图的各种版本和小改动基本在 80 以内
MAX_HASH_DISTANCE = 80
SAME_IMAGE_ASPECT_TOLERANCE = 0.02
SAME_IMAGE_MAX_BLOCK_DIFF = 10.0
DEGRADED_TAGS = frozenset({"md5_mismatch", "downscaled", "resized", "jpeg_artifacts"})


class Relation(Enum):
    SAME_PIXELS = "same_pixels"
    SIMILAR_HASH = "similar_hash"
    SIMILAR_FEATURES = "similar_features"
    SAME_PARENT_POST = "same_parent_post"


type RelatedPairs = dict[KeyPair, frozenset[Relation]]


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

    @property
    def auto_dropped(self) -> frozenset[str]:
        return frozenset(self.kept_instead_of)

    @property
    def pending(self) -> list[ReviewGroup]:
        return [group for group in self.groups if not group.settled]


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

    # 各自已有父子帖亲属的两张图如果只是画面相似，基本是同一套模板（表情差分表、立绘卡片、线稿），不是同一张图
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
                dropped_keys: set[str]) -> DedupResult:
    by_key = {record.key: record for record in records}
    related = find_related_pairs(dataset_dir, records)
    keeper_of = _keepers_of_same_images(related, by_key)
    kept_instead_of = {key: keeper for key, keeper in keeper_of.items() if key != keeper}
    return DedupResult(
        records=[record for record in records if record.key not in kept_instead_of],
        kept_instead_of=kept_instead_of,
        groups=_review_groups(related, keeper_of, by_key, confirmed_pairs, dropped_keys),
    )
