import asyncio
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

from loralake.core.config import Config
from loralake.core.dataset import METADATA_FILE, Record, available_records, record_parents
from loralake.download.booru import Danbooru
from loralake.preprocess.fingerprint import KeyPair
from loralake.preprocess.passes import dedup
from loralake.preprocess.passes.dedup import DedupPass, auto_keep_score, deduplicate
from loralake.preprocess.passes.lookalike import (
    MIN_SIMILARITY_ABOVE_USUAL,
    Embedding,
    cached_embeddings,
    embed_new_images,
    images_without_embedding,
    lookalike_pairs,
)
from loralake.preprocess.pipeline import DatasetState, DedupResult, ExclusionReason, Relation
from loralake.preprocess.state import DEDUP_AUTO, Curation, SelectOptions

NO_PARENT_RECORDED = "unrecorded"
EMBEDDING_SIZE = 1024


def _noise(seed: int, width: int = 64, height: int = 96) -> Image.Image:
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8))


def _dataset(tmp_path: Path, images: dict[int, Image.Image], parents: dict[int, int | None | str]) -> Path:
    dataset_dir = tmp_path / "miku"
    dataset_dir.mkdir()
    with (dataset_dir / METADATA_FILE).open("w", encoding="utf-8") as metadata:
        for post_id, image in images.items():
            image.save(dataset_dir / f"danbooru_{post_id}.png")
            record = {"site": "danbooru", "id": post_id, "file": f"danbooru_{post_id}.png", "width": image.width,
                      "height": image.height, "tags": {"general": ["1girl"]}, "parent_id": parents.get(post_id)}
            if parents.get(post_id, NO_PARENT_RECORDED) == NO_PARENT_RECORDED:
                del record["parent_id"]
            metadata.write(json.dumps(record) + "\n")
    return dataset_dir


def _deduplicated(dataset_dir: Path) -> DedupResult:
    return deduplicate(dataset_dir, available_records(dataset_dir), confirmed_pairs=set(), excluded_keys=set())


def _unit_vectors(count: int, seed: int = 0) -> Embedding:
    vectors = np.random.default_rng(seed).normal(size=(count, EMBEDDING_SIZE)).astype(np.float32)
    normalized: Embedding = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return normalized


def test_the_same_image_at_another_size_is_removed_keeping_the_largest(tmp_path: Path) -> None:
    large = _noise(1, 256, 384).resize((512, 768), Image.Resampling.BICUBIC)
    small = large.resize((256, 384), Image.Resampling.LANCZOS)
    result = _deduplicated(_dataset(tmp_path, {1: small, 2: large, 3: _noise(3)}, {}))
    assert result.auto_dropped == {"danbooru_1"}
    assert [record.key for record in result.records] == ["danbooru_2", "danbooru_3"]
    assert result.groups == []


def test_posts_under_the_same_parent_are_grouped_for_review_but_all_kept(tmp_path: Path) -> None:
    images = {post_id: _noise(post_id) for post_id in (1, 2, 3, 4, 5)}
    result = _deduplicated(_dataset(tmp_path, images, {1: None, 2: 1, 3: 99, 4: 99, 5: None}))
    assert result.auto_dropped == frozenset()
    assert [group.keys for group in result.groups] == [["danbooru_1", "danbooru_2"], ["danbooru_3", "danbooru_4"]]
    assert all(group.relations == {Relation.SAME_PARENT_POST} and not group.settled for group in result.groups)


def test_a_slightly_changed_image_is_grouped_for_review(tmp_path: Path) -> None:
    original = _noise(1, 16, 24).resize((256, 384), Image.Resampling.BICUBIC)
    with_a_logo = original.copy()
    with_a_logo.paste((255, 255, 255), (150, 280, 250, 360))
    result = _deduplicated(_dataset(tmp_path, {1: original, 2: with_a_logo, 3: _noise(3)}, {}))
    assert result.auto_dropped == frozenset()
    assert [(group.keys, group.relations) for group in result.groups] == [
        (["danbooru_1", "danbooru_2"], frozenset({Relation.SIMILAR_HASH}))]


def test_images_that_only_look_alike_do_not_merge_two_families(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    images = {post_id: _noise(post_id) for post_id in range(1, 8)}
    dataset_dir = _dataset(tmp_path, images, {1: None, 2: 1, 3: None, 4: 3, 5: None, 6: None, 7: None})
    lookalikes: list[KeyPair] = [("danbooru_2", "danbooru_3"), ("danbooru_4", "danbooru_5"),
                                 ("danbooru_6", "danbooru_7")]
    monkeypatch.setattr(dedup, "lookalike_pairs", lambda embeddings: lookalikes)
    assert [group.keys for group in _deduplicated(dataset_dir).groups] == [
        ["danbooru_1", "danbooru_2"], ["danbooru_3", "danbooru_4", "danbooru_5"], ["danbooru_6", "danbooru_7"]]


def test_a_pair_far_more_alike_than_the_rest_is_found() -> None:
    vectors = _unit_vectors(40)
    vectors[7] = vectors[3] + 0.2 * vectors[7]
    vectors[7] /= np.linalg.norm(vectors[7])
    embeddings = {f"danbooru_{index:02d}": vector for index, vector in enumerate(vectors)}
    assert lookalike_pairs(embeddings) == [("danbooru_03", "danbooru_07")]


def test_images_that_all_look_alike_are_not_paired() -> None:
    shared_style = _unit_vectors(1, seed=1)[0]
    same_series = _unit_vectors(15) * 0.3 + shared_style
    same_series /= np.linalg.norm(same_series, axis=1, keepdims=True)
    unrelated = _unit_vectors(30, seed=2)
    assert float((same_series @ same_series.T).min()) > MIN_SIMILARITY_ABOVE_USUAL * 3
    embeddings = {f"danbooru_{index:02d}": vector for index, vector in enumerate([*same_series, *unrelated])}
    assert lookalike_pairs(embeddings) == []


def test_too_few_images_to_tell_what_is_usual_gives_no_pairs() -> None:
    assert lookalike_pairs({}) == []
    assert lookalike_pairs({"danbooru_1": _unit_vectors(1)[0]}) == []


def test_embeddings_are_cached_until_the_image_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    mean_colour = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    model_file = tmp_path / "mean_colour.torchscript.pt"
    torch.jit.script(mean_colour).save(str(model_file))
    colours = {"danbooru_1": (255, 0, 0), "danbooru_2": (0, 255, 0), "danbooru_3": (0, 0, 255)}
    paths = {key: tmp_path / f"{key}.png" for key in colours}
    for key, colour in colours.items():
        Image.new("RGB", (40, 30), colour).save(paths[key])
    progress: list[tuple[int, int]] = []

    assert images_without_embedding(tmp_path, paths) == list(paths)
    embed_new_images(tmp_path, paths, model_file, lambda embedded, total: progress.append((embedded, total)))
    assert progress[-1] == (3, 3)
    assert images_without_embedding(tmp_path, paths) == []
    signatures = {key: f"{path.stat().st_size}-{path.stat().st_mtime_ns}" for key, path in paths.items()}
    embeddings = cached_embeddings(tmp_path, signatures)
    assert sorted(embeddings) == sorted(paths)
    assert all(abs(float(np.linalg.norm(vector)) - 1) < 1e-2 for vector in embeddings.values())
    assert int(np.argmax(embeddings["danbooru_2"])) == 1

    Image.new("RGB", (41, 30), (9, 9, 9)).save(paths["danbooru_3"])
    assert images_without_embedding(tmp_path, paths) == ["danbooru_3"]


def test_parents_are_added_to_records_downloaded_before_they_were_recorded(tmp_path: Path) -> None:
    dataset_dir = _dataset(tmp_path, {1: _noise(1), 2: _noise(2), 3: _noise(3)}, {3: None})
    assert [record.parent_is_recorded for record in available_records(dataset_dir)] == [False, False, True]
    record_parents(dataset_dir, {"danbooru_1": None, "danbooru_2": 1, "danbooru_404": 7})
    records = {record.id: record for record in available_records(dataset_dir)}
    assert sorted(records) == [1, 2, 3]
    assert all(record.parent_is_recorded for record in records.values())
    assert [records[post_id].parent_id for post_id in (1, 2, 3)] == [None, 1, None]
    assert records[2].tags == {"general": ["1girl"]}
    assert (records[2].width, records[2].height) == (64, 96)


def test_only_posts_without_a_recorded_parent_are_looked_up(tmp_path: Path) -> None:
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.params["tags"])
        return httpx.Response(200, json=[{"id": 1, "parent_id": None}, {"id": 2, "parent_id": 1}])

    async def look_up(records: list[Record]) -> dict[str, int | None]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            return await Danbooru(client, Config.load(tmp_path / "no_config")).parents_not_yet_recorded(records)

    records = [Record("danbooru", 1, "1.png"), Record("danbooru", 2, "2.png"), Record("danbooru", 3, "3.png"),
               Record("danbooru", 4, "4.png", parent_id=3, parent_is_recorded=True), Record("elsewhere", 5, "5.png")]
    assert asyncio.run(look_up(records)) == {"danbooru_1": None, "danbooru_2": 1}
    assert asked == ["id:1,2,3 status:any"]
    assert asyncio.run(look_up(records[3:])) == {}
    assert len(asked) == 1


def test_auto_keep_score_prefers_clean_full_scene_high_aesthetic_over_watermarked_or_cropped() -> None:
    clean_1440p = Record(
        "danbooru", 1, "danbooru_1.png", width=2560, height=1440,
        tags={"general": ["1girl", "scenery", "outdoors"]},
    )
    watermarked_4k = Record(
        "danbooru", 2, "danbooru_2.png", width=3840, height=2160,
        tags={"general": ["1girl", "scenery", "watermark", "logo", "copyright_notice"]},
    )
    cropped_white_bg = Record(
        "danbooru", 3, "danbooru_3.png", width=1024, height=1024,
        tags={"general": ["1girl", "cropped", "white_background"]},
    )
    clean_score = auto_keep_score(clean_1440p, quality_score=0.80, is_white_bg=False, group_has_non_white_bg=True)
    clean_lower_aes = auto_keep_score(clean_1440p, quality_score=0.40, is_white_bg=False, group_has_non_white_bg=True)
    watermarked_score = auto_keep_score(watermarked_4k, quality_score=0.80, is_white_bg=False, group_has_non_white_bg=True)
    cropped_score = auto_keep_score(cropped_white_bg, quality_score=0.80, is_white_bg=True, group_has_non_white_bg=True)
    full_1024 = Record("danbooru", 4, "danbooru_4.png", width=1024, height=1024, tags={"general": ["1girl", "scenery"]})
    full_1024_score = auto_keep_score(full_1024, quality_score=0.80, is_white_bg=False, group_has_non_white_bg=True)
    assert clean_score > watermarked_score
    assert clean_score > cropped_score
    assert clean_score > clean_lower_aes
    assert full_1024_score > cropped_score


def test_auto_dedup_resolves_visual_variants_but_keeps_unrelated_same_parent_posts(tmp_path: Path) -> None:
    base = _noise(1, 16, 24).resize((256, 384), Image.Resampling.BICUBIC)
    with_logo = base.copy()
    with_logo.paste((255, 255, 255), (150, 280, 250, 360))
    sibling_a = _noise(10, 256, 384)
    sibling_b = _noise(20, 256, 384)

    dataset_dir = tmp_path / "auto_dedup"
    dataset_dir.mkdir()
    entries = [
        (1, base, {"general": ["1girl", "outdoors"]}, None),
        (2, with_logo, {"general": ["1girl", "outdoors", "logo", "watermark"]}, None),
        (3, sibling_a, {"general": ["1girl"]}, None),
        (4, sibling_b, {"general": ["1girl"]}, 3),
    ]
    with (dataset_dir / METADATA_FILE).open("w", encoding="utf-8") as metadata:
        for post_id, image, tags, parent_id in entries:
            image.save(dataset_dir / f"danbooru_{post_id}.png")
            metadata.write(json.dumps({
                "site": "danbooru", "id": post_id, "file": f"danbooru_{post_id}.png",
                "width": image.width, "height": image.height, "tags": tags, "parent_id": parent_id,
            }) + "\n")

    records = available_records(dataset_dir)
    initial = DatasetState.from_records(
        dataset_dir, records, Curation(), SelectOptions(dedup=DEDUP_AUTO),
    )
    after = DedupPass(mode=DEDUP_AUTO).run(initial)
    assert after.dedup is not None
    assert after.dedup.auto_resolved_kept == {"danbooru_2": "danbooru_1"}
    assert [record.key for record in after.kept_records] == ["danbooru_1", "danbooru_3", "danbooru_4"]
    assert after.dedup.pending == []


def test_auto_dedup_respects_confirmed_pairs_and_skips_already_excluded_siblings(tmp_path: Path) -> None:
    base = _noise(1, 16, 24).resize((256, 384), Image.Resampling.BICUBIC)
    variant = base.copy()
    variant.paste((255, 255, 255), (150, 280, 250, 360))
    dataset_dir = _dataset(tmp_path, {1: base, 2: variant}, {})
    records = available_records(dataset_dir)

    confirmed = Curation(confirmed_pairs={("danbooru_1", "danbooru_2")})
    after_confirmed = DedupPass(mode=DEDUP_AUTO).run(
        DatasetState.from_records(dataset_dir, records, confirmed, SelectOptions(dedup=DEDUP_AUTO)),
    )
    assert after_confirmed.dedup is not None
    assert after_confirmed.dedup.auto_resolved_kept == {}
    assert [record.key for record in after_confirmed.kept_records] == ["danbooru_1", "danbooru_2"]

    state_with_excluded = DatasetState(
        dataset_dir=dataset_dir,
        raw_records=tuple(records),
        records=tuple(records),
        curation=Curation(),
        options=SelectOptions(dedup=DEDUP_AUTO),
        excluded_reasons={"danbooru_1": frozenset({ExclusionReason("preset", "bad_hands")})},
    )
    after_excluded = DedupPass(mode=DEDUP_AUTO).run(state_with_excluded)
    assert after_excluded.dedup is not None
    assert after_excluded.dedup.auto_resolved_kept == {}
    assert [record.key for record in after_excluded.kept_records] == ["danbooru_2"]
