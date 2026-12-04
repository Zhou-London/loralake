import asyncio
import hashlib
import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import httpx
import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from loralake.core.config import Config
from loralake.core.dataset import METADATA_FILE, Record, available_records
from loralake.core.net import RemoteFile, RequestError, download_verified
from loralake.download.booru import Danbooru
from loralake.preprocess.anima import AnimaCaptionOptions, anima_caption
from loralake.preprocess.curation import Curation, SelectOptions
from loralake.preprocess.missing_tags import (
    MissingTags,
    predicted_names_not_checked_yet,
    record_current_names,
    suggested_tags,
)
from loralake.preprocess.selection import select_and_dedup
from loralake.preprocess.tagger import (
    MODEL_FILES,
    TAG_LIST_FILE,
    TagPredictions,
    TaggerError,
    images_without_prediction,
    model_dir,
    model_files_to_download,
    predict_new_images,
)
from loralake.preprocess.tags import TAGGER_CATEGORY

TAG_LIST = "tag_id,name,category,count\n0,1girl,0,0\n1,smile,0,0\n2,hat,0,0\n3,hatsune_miku,4,0\n4,blush,0,0\n"
TAG_LIST_SIZE = 5


def _record(**tags: list[str]) -> Record:
    return Record("danbooru", 1, "danbooru_1.png", tags=tags)


def _dataset(tmp_path: Path, tags_of_post: dict[int, list[str]]) -> Path:
    dataset_dir = tmp_path / "miku"
    dataset_dir.mkdir()
    with (dataset_dir / METADATA_FILE).open("w", encoding="utf-8") as metadata:
        for post_id, tags in tags_of_post.items():
            pixels = np.random.default_rng(post_id).integers(0, 256, (96, 64, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(dataset_dir / f"danbooru_{post_id}.png")
            metadata.write(json.dumps({"site": "danbooru", "id": post_id, "file": f"danbooru_{post_id}.png",
                                       "width": 64, "height": 96, "tags": {"general": tags}}) + "\n")
    return dataset_dir


def _predicted(dataset_dir: Path, confidences_of_post: dict[int, dict[str, float]]) -> None:
    predictions = TagPredictions.load(dataset_dir)
    for record in available_records(dataset_dir):
        if record.id in confidences_of_post:
            file = dataset_dir / record.file
            predictions.of_image[record.key] = {"sig": f"{file.stat().st_size}-{file.stat().st_mtime_ns}",
                                                "tags": confidences_of_post[record.id]}
    predictions.save(dataset_dir)


def test_confident_predictions_that_are_not_tagged_yet_are_missing_tags() -> None:
    record = _record(general=["1girl", "smile"], character=["hatsune_miku"])
    predicted = {"smile": 0.99, "hat": 0.6, "blush": 0.9, "hatsune_miku": 0.95, "tail": 0.49}
    assert list(suggested_tags(record, predicted, {})) == ["blush", "hat"]


def test_the_number_of_characters_is_left_to_danbooru() -> None:
    predicted = {"2girls": 0.9, "multiple_girls": 0.9, "solo": 0.9, "no_humans": 0.9, "hat": 0.9}
    assert list(suggested_tags(_record(general=["1girl"]), predicted, {})) == ["hat"]


def test_a_colour_other_than_the_tagged_one_is_not_added() -> None:
    record = _record(general=["grey_hair", "long_hair"])
    predicted = {"white_hair": 0.9, "brown_eyes": 0.8, "yellow_eyes": 0.7, "hair_ribbon": 0.6}
    assert list(suggested_tags(record, predicted, {})) == ["brown_eyes", "hair_ribbon"]


def test_renamed_tags_are_added_under_their_current_name() -> None:
    record = _record(general=["qipao"])
    predicted = {"china_dress": 0.9, "holding_shoes": 0.8, "pot": 0.7, "hat": 0.6}
    current_names = {"china_dress": "qipao", "holding_shoes": "holding_unworn_shoes", "pot": None, "hat": "hat"}
    assert list(suggested_tags(record, predicted, current_names)) == ["holding_unworn_shoes", "hat"]


def _tags_with_missing_ones_added(dataset_dir: Path) -> list[dict[str, list[str]]]:
    missing_tags = MissingTags.of(dataset_dir, Curation.load(dataset_dir))
    return [missing_tags.added_to(record).tags for record in available_records(dataset_dir)]


def test_the_most_confident_suggestion_comes_first() -> None:
    assert suggested_tags(_record(general=["1girl"]), {"hat": 0.6, "blush": 0.9}, {}) == {"blush": 0.9, "hat": 0.6}


def test_missing_tags_are_kept_apart_from_the_tags_of_the_post(tmp_path: Path) -> None:
    dataset_dir = _dataset(tmp_path, {1: ["1girl"], 2: ["1girl"], 3: ["1girl", "hat"]})
    _predicted(dataset_dir, {1: {"hat": 0.9}, 3: {"hat": 0.9}})
    assert _tags_with_missing_ones_added(dataset_dir) == [
        {"general": ["1girl"], TAGGER_CATEGORY: ["hat"]}, {"general": ["1girl"]}, {"general": ["1girl", "hat"]}]
    missing_tags = MissingTags.of(dataset_dir, Curation())
    assert [missing_tags.suggested_for(record) for record in available_records(dataset_dir)] == [
        {"hat": 0.9}, None, {}]


def test_predictions_of_an_image_that_changed_are_not_used(tmp_path: Path) -> None:
    dataset_dir = _dataset(tmp_path, {1: ["1girl"]})
    _predicted(dataset_dir, {1: {"hat": 0.9}})
    Image.new("RGB", (65, 96)).save(dataset_dir / "danbooru_1.png")
    assert _tags_with_missing_ones_added(dataset_dir) == [{"general": ["1girl"]}]
    [record] = available_records(dataset_dir)
    assert not MissingTags.of(dataset_dir, Curation()).has_prediction_for(record)


def test_missing_tags_follow_the_general_tags_in_the_caption() -> None:
    record = _record(general=["1girl", "smile"], character=["hatsune_miku"], **{TAGGER_CATEGORY: ["hat", "blush"]})
    assert anima_caption(record, AnimaCaptionOptions(remove_tags=frozenset({"blush"}))) == (
        "1girl, hatsune miku, smile, hat")


def test_rejected_suggestions_are_not_added_but_stay_suggested(tmp_path: Path) -> None:
    dataset_dir = _dataset(tmp_path, {1: ["1girl"]})
    _predicted(dataset_dir, {1: {"hat": 0.9, "blush": 0.8}})
    [record] = available_records(dataset_dir)
    curation = Curation()
    curation.reject_tags(record.key, ["hat"], rejected=True)
    missing_tags = MissingTags.of(dataset_dir, curation)
    assert missing_tags.added_to(record).tags == {"general": ["1girl"], TAGGER_CATEGORY: ["blush"]}
    assert missing_tags.suggested_for(record) == {"hat": 0.9, "blush": 0.8}
    curation.reject_tags(record.key, ["hat", "tail"], rejected=False)
    assert curation == Curation()


def test_tags_removed_or_added_by_hand_are_not_suggested(tmp_path: Path) -> None:
    dataset_dir = _dataset(tmp_path, {1: ["1girl", "hat"]})
    _predicted(dataset_dir, {1: {"hat": 0.9, "blush": 0.8, "smile": 0.7}})
    [record] = available_records(dataset_dir)
    curation = Curation()
    curation.edit_tags(record, {"general": ["1girl", "smile"]})
    missing_tags = MissingTags.of(dataset_dir, curation)
    assert missing_tags.suggested_for(record) == {"blush": 0.8}
    assert missing_tags.added_to(record).tags == {"general": ["1girl", "smile"], TAGGER_CATEGORY: ["blush"]}


def test_training_uses_the_missing_tags_unless_the_preset_turns_them_off(tmp_path: Path) -> None:
    dataset_dir = _dataset(tmp_path, {1: ["1girl"], 2: ["1girl"], 3: ["1girl"]})
    _predicted(dataset_dir, {1: {"hat": 0.9, "blush": 0.9}, 2: {"hat": 0.9}})
    records = available_records(dataset_dir)
    curation = Curation()
    curation.reject_tags("danbooru_1", ["hat"], rejected=True)
    curation.save(dataset_dir)

    selection = select_and_dedup(dataset_dir, records, SelectOptions(dedup=False))
    assert [record.tags.get(TAGGER_CATEGORY) for record in selection.records] == [["blush"], ["hat"], None]
    assert selection.images_without_predicted_tags == 1

    without = select_and_dedup(dataset_dir, records, SelectOptions(dedup=False, add_missing_tags=False))
    assert [record.tags for record in without.records] == [{"general": ["1girl"]}] * 3
    assert without.images_without_predicted_tags == 0


def test_only_new_names_among_the_confident_predictions_need_checking(tmp_path: Path) -> None:
    dataset_dir = _dataset(tmp_path, {1: ["1girl", "qipao"], 2: ["1girl", "hat"]})
    _predicted(dataset_dir, {1: {"hat": 0.9, "china_dress": 0.8, "tail": 0.3}, 2: {"pot": 0.7, "blush": 0.6}})
    records = available_records(dataset_dir)
    assert predicted_names_not_checked_yet(dataset_dir, records) == ["blush", "china_dress", "pot"]
    record_current_names(dataset_dir, {"blush": "blush", "china_dress": "qipao", "pot": None})
    assert predicted_names_not_checked_yet(dataset_dir, records) == []
    assert [tags.get(TAGGER_CATEGORY) for tags in _tags_with_missing_ones_added(dataset_dir)] == [["hat"], ["blush"]]


def test_danbooru_tells_which_tags_were_renamed_or_retired(tmp_path: Path) -> None:
    asked: list[tuple[str, str]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        if request.url.path == "/tags.json":
            asked.append(("tags", params["search[name_comma]"]))
            return httpx.Response(200, json=[
                {"name": "hat", "post_count": 9, "is_deprecated": False},
                {"name": "pot", "post_count": 9, "is_deprecated": True},
                {"name": "china_dress", "post_count": 0, "is_deprecated": False}])
        asked.append(("aliases", params["search[antecedent_name_comma]"]))
        return httpx.Response(200, json=[{"antecedent_name": "china_dress", "consequent_name": "qipao"}])

    async def look_up(tags: list[str]) -> dict[str, str | None]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            return await Danbooru(client, Config.load(tmp_path / "no_config")).current_tag_names(tags)

    names = ["china_dress", "hat", "pot", "unheard_of"]
    assert asyncio.run(look_up(names)) == {"china_dress": "qipao", "hat": "hat", "pot": None, "unheard_of": None}
    assert asked == [("tags", ",".join(names)), ("aliases", ",".join(names))]


def _tagger_that_sees(probabilities: npt.NDArray[np.float32], monkeypatch: pytest.MonkeyPatch,
                      cache_dir: Path) -> list[list[Path]]:
    tagger_model = pytest.importorskip("loralake.preprocess.tagger_model")
    calls: list[list[Path]] = []

    def tag_probabilities(paths: list[Path], weights: Path) -> Iterator[npt.NDArray[np.float32]]:
        calls.append(paths)
        for start in range(0, len(paths), 2):
            if start >= len(probabilities):
                raise tagger_model.OutOfMemoryError
            yield probabilities[start:start + 2]

    monkeypatch.setattr(tagger_model, "tag_probabilities", tag_probabilities)
    model_dir(cache_dir).mkdir(parents=True)
    (model_dir(cache_dir) / TAG_LIST_FILE).write_text(TAG_LIST, encoding="utf-8")
    return calls


def test_general_tags_the_model_is_fairly_sure_of_are_kept_per_image(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset_dir = _dataset(tmp_path, {1: ["1girl"], 2: ["1girl"], 3: ["1girl"]})
    seen = np.array([[0.99, 0.61, 0.1, 0.9, 0.2], [0.0] * TAG_LIST_SIZE, [0.5] * TAG_LIST_SIZE], dtype=np.float32)
    calls = _tagger_that_sees(seen, monkeypatch, tmp_path / "cache")
    paths = {record.key: dataset_dir / record.file for record in available_records(dataset_dir)}
    progress: list[tuple[int, int]] = []

    assert images_without_prediction(dataset_dir, paths) == list(paths)
    predict_new_images(dataset_dir, paths, tmp_path / "cache", lambda done, total: progress.append((done, total)))
    assert progress == [(2, 3), (3, 3)]
    assert images_without_prediction(dataset_dir, paths) == []
    predictions = TagPredictions.load(dataset_dir)
    assert predictions.of("danbooru_1", paths["danbooru_1"]) == {"1girl": 0.99, "smile": 0.61, "blush": 0.2}
    assert predictions.of("danbooru_2", paths["danbooru_2"]) == {}

    predict_new_images(dataset_dir, paths, tmp_path / "cache", lambda done, total: None)
    assert len(calls) == 1
    Image.new("RGB", (65, 96)).save(paths["danbooru_3"])
    predict_new_images(dataset_dir, paths, tmp_path / "cache", lambda done, total: None)
    assert calls[1] == [paths["danbooru_3"]]


def test_images_predicted_before_memory_ran_out_are_not_predicted_again(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset_dir = _dataset(tmp_path, {1: ["1girl"], 2: ["1girl"], 3: ["1girl"]})
    _tagger_that_sees(np.full((2, TAG_LIST_SIZE), 0.9, dtype=np.float32), monkeypatch, tmp_path / "cache")
    paths = {record.key: dataset_dir / record.file for record in available_records(dataset_dir)}
    with pytest.raises(TaggerError, match="显存"):
        predict_new_images(dataset_dir, paths, tmp_path / "cache", lambda done, total: None)
    assert images_without_prediction(dataset_dir, paths) == ["danbooru_3"]


def test_only_model_files_that_are_not_there_are_downloaded(tmp_path: Path) -> None:
    assert [file.name for file in model_files_to_download(tmp_path)] == list(MODEL_FILES)
    model_dir(tmp_path).mkdir()
    (model_dir(tmp_path) / TAG_LIST_FILE).write_text(TAG_LIST, encoding="utf-8")
    assert [file.name for file in model_files_to_download(tmp_path)] == [
        name for name in MODEL_FILES if name != TAG_LIST_FILE]


CONTENT = bytes(range(256)) * 40
REMOTE = RemoteFile("https://example.com/model.bin", hashlib.sha256(CONTENT).hexdigest())


def _downloaded(target: Path, remote: RemoteFile, served: bytes = CONTENT) -> list[str]:
    ranges_asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked = request.headers.get("Range", "")
        ranges_asked.append(asked)
        if not asked:
            return httpx.Response(200, content=served)
        return httpx.Response(206, content=served[int(asked.removeprefix("bytes=").removesuffix("-")):])

    async def download() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            await download_verified(client, remote, target, lambda received, total: None)

    asyncio.run(download())
    return ranges_asked


def test_a_download_is_kept_only_when_its_checksum_matches(tmp_path: Path) -> None:
    target = tmp_path / "models" / "model.bin"
    assert _downloaded(target, REMOTE) == [""]
    assert target.read_bytes() == CONTENT
    with pytest.raises(RequestError, match="校验值"):
        _downloaded(tmp_path / "other.bin", replace(REMOTE, sha256="0" * 64))
    assert list(tmp_path.glob("other.bin*")) == []


def test_an_interrupted_download_continues_where_it_stopped(tmp_path: Path) -> None:
    target = tmp_path / "model.bin"
    (tmp_path / "model.bin.part").write_bytes(CONTENT[:1000])
    assert _downloaded(target, REMOTE) == ["bytes=1000-"]
    assert target.read_bytes() == CONTENT
    assert not (tmp_path / "model.bin.part").exists()
