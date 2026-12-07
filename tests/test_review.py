import json
import os
import re
import threading
from collections.abc import Iterator
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
import pytest
from PIL import Image

from loralake.commands.preprocess import with_options_of_the_last_review
from loralake.commands.review import _with_conditions_of_the_last_review
from loralake.core.console import console
from loralake.core.dataset import METADATA_FILE, available_records
from loralake.preprocess.aesthetic import AestheticScores, QualityTags
from loralake.preprocess.curation import REVIEW_FILE, Curation, SelectOptions
from loralake.preprocess.fingerprint import file_signature
from loralake.preprocess.missing_tags import MissingTags
from loralake.preprocess.review import PAGE_DIR, PAGE_FILE, ReviewServer, ReviewSession, bind_to_first_free_port
from loralake.preprocess.selection import find_duplicates, is_excluded, select_and_dedup, with_curated_tags
from loralake.preprocess.tagger import TagPredictions
from loralake.presets import Preset

ANY_FREE_PORT = 0
OPTIONS = SelectOptions(exclude_images=frozenset({"lowres"}))
BATCH_SIZE = 2
PORTRAIT, LANDSCAPE = 64 / 96, 96 / 64
WEBP_MAGIC = b"RIFF"
MODULE_IMPORTED_BY_A_SCRIPT = re.compile(r'''(?:from|import)\s+"(\.[^"]+)"''')
directly = build_opener(ProxyHandler({}))


def _noise_image(path: Path, seed: int, width: int = 64, height: int = 96) -> None:
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path, "WEBP", lossless=True)


def _add_post(dataset_dir: Path, post_id: int, seed: int, width: int = 64, height: int = 96,
              parent_id: int | None = None) -> None:
    _noise_image(dataset_dir / f"danbooru_{post_id}.webp", seed, width, height)
    with (dataset_dir / METADATA_FILE).open("a", encoding="utf-8") as metadata:
        metadata.write(json.dumps({"site": "danbooru", "id": post_id, "file": f"danbooru_{post_id}.webp",
                                   "width": width, "height": height, "tags": {"general": ["1girl"]},
                                   "parent_id": parent_id}) + "\n")


@pytest.fixture
def dataset_dir(tmp_path: Path) -> Path:
    dataset_dir = tmp_path / "miku"
    dataset_dir.mkdir()
    for post_id, seed in ((1, 1), (2, 2), (3, 1)):
        _add_post(dataset_dir, post_id, seed, parent_id=1 if post_id == 2 else None)
    predicted = dataset_dir / "danbooru_2.webp"
    TagPredictions({"danbooru_2": {"sig": file_signature(predicted), "tags": {"hat": 0.9, "blush": 0.6}}}).save(
        dataset_dir)
    return dataset_dir


def _session(dataset_dir: Path, options: SelectOptions = OPTIONS, batch_size: int = BATCH_SIZE,
             uses_of_each_image: int = 1, resolutions: tuple[int, ...] = (1024,),
             quality_tags: QualityTags | None = None) -> ReviewSession:
    records = available_records(dataset_dir)
    curation = Curation.load(dataset_dir)
    missing_tags = MissingTags.of(dataset_dir, curation)
    curated = [with_curated_tags(record, options, missing_tags, quality_tags) for record in records]
    excluded_keys = {record.key for record in curated if is_excluded(record, options)}
    dedup = find_duplicates(dataset_dir, curated, excluded_keys, curation, options)
    return ReviewSession(dataset_dir, records, dedup, missing_tags, dataset_dir.parent / "thumbnails", options,
                         batch_size, uses_of_each_image, resolutions, quality_tags=quality_tags)


def _used_for_training(session: ReviewSession) -> list[str]:
    selection = select_and_dedup(session.dataset_dir, available_records(session.dataset_dir), session.options,
                                 session.quality_tags)
    return [record.key for record in selection.records]


@pytest.fixture
def server(dataset_dir: Path) -> Iterator[ReviewServer]:
    session = _session(dataset_dir)
    review_server = bind_to_first_free_port(ANY_FREE_PORT, session)
    threading.Thread(target=review_server.serve_forever, daemon=True).start()
    yield review_server
    review_server.shutdown()
    review_server.server_close()


def _get(server: ReviewServer, path: str) -> bytes:
    with directly.open(f"http://127.0.0.1:{server.port}{path}", timeout=5) as response:
        return bytes(response.read())


def _post(server: ReviewServer, path: str, body: object) -> dict[str, object]:
    request = Request(f"http://127.0.0.1:{server.port}{path}", data=json.dumps(body).encode(), method="POST")
    with directly.open(request, timeout=5) as response:
        reply: dict[str, object] = json.loads(response.read())
    return reply


def test_identical_images_are_removed_before_review_but_can_still_be_looked_at(server: ReviewServer) -> None:
    assert sorted(server.session.records) == ["danbooru_1", "danbooru_2"]
    [removed] = server.session.page_data()["autoDropped"]
    assert removed["kept"] == "danbooru_1"
    [copy] = removed["copies"]
    assert (copy["key"], copy["id"], copy["w"], copy["h"]) == ("danbooru_3", 3, 64, 96)
    assert _get(server, "/thumb/danbooru_3").startswith(WEBP_MAGIC)
    with pytest.raises(HTTPError, match="400"):
        _post(server, "/api/drop", {"keys": ["danbooru_3"], "dropped": True})


def test_groups_say_why_they_were_grouped_until_confirmed(server: ReviewServer) -> None:
    page = server.session.page_data()
    assert page["groups"] == [{"keys": ["danbooru_1", "danbooru_2"], "why": ["父子帖"], "confirmed": False}]
    assert len(server.session.unsettled_groups) == 1
    assert _post(server, "/api/confirm", {"group": 0}) == {"ok": True}
    assert server.session.page_data()["groups"][0]["confirmed"]
    assert server.session.unsettled_groups == []


def test_the_page_and_images_are_served(server: ReviewServer) -> None:
    assert '"dataset": "miku"' in _get(server, "/").decode()
    assert _get(server, "/img/danbooru_1").startswith(WEBP_MAGIC)
    assert _get(server, "/thumb/danbooru_1").startswith(WEBP_MAGIC)
    assert (server.session.thumbnail_dir / "danbooru_1.webp").exists()
    with pytest.raises(HTTPError, match="404"):
        _get(server, "/img/danbooru_999")


def test_every_script_the_page_imports_is_served(server: ReviewServer) -> None:
    scripts = {file.relative_to(PAGE_DIR) for file in PAGE_DIR.rglob("*.js")}
    assert 'src="/static/main.js"' in PAGE_FILE.read_text(encoding="utf-8")
    for script in scripts:
        source = _get(server, f"/static/{script.as_posix()}").decode()
        imported = {(script.parent / module).as_posix() for module in MODULE_IMPORTED_BY_A_SCRIPT.findall(source)}
        assert {Path(os.path.normpath(module)) for module in imported} <= scripts
    for not_part_of_the_page in ("index.html", "../review.py", "missing.js"):
        with pytest.raises(HTTPError, match="404"):
            _get(server, f"/static/{not_part_of_the_page}")


def test_dropping_and_editing_tags_are_saved_to_the_dataset(server: ReviewServer) -> None:
    session = server.session
    assert _post(server, "/api/drop", {"keys": ["danbooru_2"], "dropped": True})["ok"]
    assert session.kept_count == 1
    reply = _post(server, "/api/tags", {"tags": {"danbooru_1": {"general": ["1girl", "Blue Hair"]}}})
    assert reply["images"] == {"danbooru_1": {"tags": {"general": ["1girl", "blue_hair"]}, "edited": True,
                                              "suggested": None, "rejected": [], "excluded": [], "missing": []}}

    saved = Curation.load(session.dataset_dir)
    assert saved.dropped_keys == {"danbooru_2"}
    assert saved.edited_tags == {"danbooru_1": {"general": ["1girl", "blue_hair"]}}

    _post(server, "/api/drop", {"keys": ["danbooru_2"], "dropped": False})
    _post(server, "/api/tags", {"revert": ["danbooru_1"]})
    assert Curation.load(session.dataset_dir) == Curation()


def test_images_dropped_as_duplicates_are_told_apart_from_the_ones_dropped_by_hand(server: ReviewServer) -> None:
    session = server.session
    _post(server, "/api/drop", {"keys": ["danbooru_2"], "dropped": True, "asDuplicates": True})
    _post(server, "/api/drop", {"keys": ["danbooru_1"], "dropped": True})
    as_shown = {image["key"]: image for image in session.page_data()["images"]}
    assert (as_shown["danbooru_1"]["dropped"], as_shown["danbooru_1"]["duplicate"]) == (True, False)
    assert (as_shown["danbooru_2"]["dropped"], as_shown["danbooru_2"]["duplicate"]) == (True, True)
    saved = Curation.load(session.dataset_dir)
    assert (saved.dropped_keys, saved.dropped_as_duplicates) == ({"danbooru_1", "danbooru_2"}, {"danbooru_2"})
    assert _used_for_training(session) == []

    _post(server, "/api/drop", {"keys": ["danbooru_1", "danbooru_2"], "dropped": False})
    assert Curation.load(session.dataset_dir) == Curation()


def test_drops_recorded_before_the_reason_was_kept_count_as_duplicates_inside_a_group(dataset_dir: Path) -> None:
    _add_post(dataset_dir, 4, seed=4)
    (dataset_dir / REVIEW_FILE).write_text(json.dumps({"dropped": ["danbooru_2", "danbooru_4"]}), encoding="utf-8")
    assert not Curation.load(dataset_dir).knows_why_dropped
    session = _session(dataset_dir)
    assert session.curation.dropped_as_duplicates == {"danbooru_2"}

    session.drop({"keys": ["danbooru_4"], "dropped": False})
    saved = Curation.load(dataset_dir)
    assert saved.knows_why_dropped
    assert (saved.dropped_keys, saved.dropped_as_duplicates) == ({"danbooru_2"}, {"danbooru_2"})


def test_suggested_tags_are_added_unless_rejected(server: ReviewServer) -> None:
    session = server.session
    suggested = {"hat": 0.9, "blush": 0.6}
    as_shown = {image["key"]: image for image in session.page_data()["images"]}
    assert (as_shown["danbooru_2"]["suggested"], as_shown["danbooru_2"]["rejected"]) == (suggested, [])
    assert as_shown["danbooru_1"]["suggested"] is None

    reply = _post(server, "/api/suggestions", {"keys": ["danbooru_2"], "tags": ["hat"], "rejected": True})
    assert reply["images"] == {"danbooru_2": {"tags": {"general": ["1girl"]}, "edited": False,
                                              "suggested": suggested, "rejected": ["hat"], "excluded": [], "missing": []}}
    saved = Curation.load(session.dataset_dir)
    assert saved.rejected_tags == {"danbooru_2": {"hat"}}
    used_for_training = MissingTags.of(session.dataset_dir, saved).added_to(session.records["danbooru_2"])
    assert used_for_training.tags == {"general": ["1girl"], "tagger": ["blush"]}

    _post(server, "/api/tags", {"tags": {"danbooru_2": {"general": ["1girl", "blush"]}}})
    assert session.page_data()["images"][0]["suggested"] == {"hat": 0.9}
    _post(server, "/api/tags", {"revert": ["danbooru_2"]})
    _post(server, "/api/suggestions", {"keys": ["danbooru_2"], "tags": ["hat"], "rejected": False})
    assert Curation.load(session.dataset_dir) == Curation()


def test_images_with_an_excluding_tag_are_left_out_until_the_tag_is_removed(dataset_dir: Path) -> None:
    session = _session(dataset_dir)
    reply = session.set_tags({"tags": {"danbooru_1": {"general": ["1girl"], "meta": ["lowres"]}}})
    assert reply["images"]["danbooru_1"]["excluded"] == ["lowres"]  # type: ignore[index]
    assert (session.kept_keys, session.excluded_count) == (["danbooru_2"], 1)
    assert session.unsettled_groups == []
    assert _used_for_training(session) == ["danbooru_2"]

    reply = session.set_tags({"revert": ["danbooru_1"]})
    assert reply["images"]["danbooru_1"]["excluded"] == []  # type: ignore[index]
    assert _used_for_training(session) == session.kept_keys == ["danbooru_1", "danbooru_2"]


def test_a_tag_added_by_the_model_excludes_the_image_unless_rejected(dataset_dir: Path) -> None:
    session = _session(dataset_dir, SelectOptions(exclude_images=frozenset({"hat"})))
    assert _used_for_training(session) == session.kept_keys == ["danbooru_1"]
    session.reject_suggestions({"keys": ["danbooru_2"], "tags": ["hat"], "rejected": True})
    assert _used_for_training(session) == session.kept_keys == ["danbooru_1", "danbooru_2"]

    without_missing_tags = _session(dataset_dir, SelectOptions(exclude_images=frozenset({"blush"}), add_missing_tags=False))
    assert without_missing_tags.page_data()["images"][0]["suggested"] is None
    assert _used_for_training(without_missing_tags) == without_missing_tags.kept_keys == ["danbooru_1", "danbooru_2"]


def test_only_images_with_every_required_tag_are_used(dataset_dir: Path) -> None:
    session = _session(dataset_dir, SelectOptions(include_images=frozenset({"1girl", "hat"})))
    as_shown = {image["key"]: image for image in session.page_data()["images"]}
    assert (as_shown["danbooru_1"]["missing"], as_shown["danbooru_2"]["missing"]) == (["hat"], [])
    assert (session.kept_keys, session.excluded_count) == (["danbooru_2"], 1)
    assert _used_for_training(session) == ["danbooru_2"]

    reply = session.set_tags({"tags": {"danbooru_1": {"general": ["1girl", "hat"]}}})
    assert reply["images"]["danbooru_1"]["missing"] == []  # type: ignore[index]
    assert _used_for_training(session) == session.kept_keys == ["danbooru_1", "danbooru_2"]


def test_conditions_may_use_wildcards(dataset_dir: Path) -> None:
    requiring = _session(dataset_dir, SelectOptions(include_images=frozenset({"h*t"})))
    assert _used_for_training(requiring) == requiring.kept_keys == ["danbooru_2"]
    assert requiring.page_data()["images"][1]["missing"] == ["h*t"]

    excluding = _session(dataset_dir, SelectOptions(exclude_images=frozenset({"*a*"})))
    assert _used_for_training(excluding) == excluding.kept_keys == ["danbooru_1"]
    assert excluding.page_data()["images"][0]["excluded"] == ["hat"]


def test_conditions_changed_on_the_page_decide_what_training_uses(server: ReviewServer) -> None:
    session = server.session
    reply = _post(server, "/api/conditions", {"include": ["Hat"], "exclude": ["low res", ""]})
    assert reply["options"] == {"includeImages": ["hat"], "excludeImages": ["low_res"], "dedup": True,
                                "addMissingTags": True}
    assert reply["images"]["danbooru_1"]["missing"] == ["hat"]  # type: ignore[index]
    assert reply["buckets"]["of"] == {"danbooru_1": 0, "danbooru_2": 0}  # type: ignore[index]
    assert _used_for_training(session) == session.kept_keys == ["danbooru_2"]

    saved = Curation.load(session.dataset_dir).reviewed_with
    assert saved == SelectOptions(include_images=frozenset({"hat"}), exclude_images=frozenset({"low_res"}))
    with pytest.raises(HTTPError, match="400"):
        _post(server, "/api/conditions", {"include": "hat", "exclude": []})

    _post(server, "/api/conditions", {"include": [], "exclude": []})
    assert _used_for_training(session) == session.kept_keys == ["danbooru_1", "danbooru_2"]


def test_the_next_review_starts_from_the_conditions_left_on_the_page(dataset_dir: Path) -> None:
    in_preset = Preset(select=SelectOptions(exclude_images=frozenset({"lowres"}), dedup=False))
    assert _with_conditions_of_the_last_review(dataset_dir, in_preset, frozenset()) == in_preset

    _session(dataset_dir).set_conditions({"include": ["hat"], "exclude": []})
    with console.capture() as printed:
        started_with = _with_conditions_of_the_last_review(dataset_dir, in_preset, frozenset()).select
    assert started_with == SelectOptions(include_images=frozenset({"hat"}), dedup=False)
    assert "include_images、exclude_images沿用上次在页面上定的" in "".join(printed.get().split())

    with console.capture() as printed:
        overridden = _with_conditions_of_the_last_review(dataset_dir, in_preset, frozenset({"exclude_images"})).select
    assert overridden == SelectOptions(include_images=frozenset({"hat"}), exclude_images=frozenset({"lowres"}),
                                       dedup=False)
    assert "exclude_images" not in printed.get()


def test_without_dedup_nothing_is_removed_or_grouped(dataset_dir: Path) -> None:
    session = _session(dataset_dir, SelectOptions(dedup=False))
    page = session.page_data()
    assert (page["groups"], page["autoDropped"], page["options"]["dedup"]) == ([], [], False)
    assert _used_for_training(session) == session.kept_keys == ["danbooru_1", "danbooru_2", "danbooru_3"]


def test_buckets_are_planned_again_whenever_the_kept_images_change(dataset_dir: Path) -> None:
    _add_post(dataset_dir, 4, seed=4, width=96, height=64)
    session = _session(dataset_dir)
    buckets = session.page_data()["buckets"]
    assert (buckets["batch"], buckets["ratios"], buckets["dropped"], buckets["stepsPerEpoch"]) == (
        BATCH_SIZE, [PORTRAIT, LANDSCAPE], 1, 1)
    assert buckets["of"] == {"danbooru_1": 0, "danbooru_2": 0, "danbooru_4": 1}

    after_dropping = session.drop({"keys": ["danbooru_4"], "dropped": True})["buckets"]
    assert (after_dropping["ratios"], after_dropping["dropped"]) == ([PORTRAIT], 0)  # type: ignore[index]
    assert after_dropping["of"]["danbooru_4"] == 0  # type: ignore[index]
    assert after_dropping["revision"] > buckets["revision"]  # type: ignore[index]

    nothing_left = session.drop({"keys": ["danbooru_1", "danbooru_2"], "dropped": True})["buckets"]
    assert (nothing_left["ratios"], nothing_left["of"], nothing_left["dropped"]) == ([], {}, 0)  # type: ignore[index]


def test_repeating_images_leaves_no_image_out_of_the_buckets(dataset_dir: Path) -> None:
    _add_post(dataset_dir, 4, seed=4, width=96, height=64)
    buckets = _session(dataset_dir, uses_of_each_image=BATCH_SIZE).page_data()["buckets"]
    assert (buckets["uses"], buckets["dropped"], buckets["stepsPerEpoch"]) == (BATCH_SIZE, 0, 3)
    assert buckets["ratios"] == [PORTRAIT]


def test_every_resolution_goes_through_all_the_images_once_more(dataset_dir: Path) -> None:
    _add_post(dataset_dir, 4, seed=4, width=96, height=64)
    at_one = _session(dataset_dir, uses_of_each_image=BATCH_SIZE).page_data()["buckets"]
    at_two = _session(dataset_dir, uses_of_each_image=BATCH_SIZE, resolutions=(512, 1024)).page_data()["buckets"]
    assert (at_one["resolutions"], at_one["stepsPerEpoch"], at_one["sizes"]) == (1, 3, [[(832, 1248)]])
    assert (at_two["resolutions"], at_two["stepsPerEpoch"]) == (2, 6)
    assert at_two["sizes"] == [[(416, 624), (832, 1248)]]
    assert (at_two["uses"], at_two["ratios"]) == (at_one["uses"], at_one["ratios"])


def test_training_keeps_using_the_options_of_the_last_review(dataset_dir: Path) -> None:
    in_preset = Preset(select=SelectOptions(exclude_images=frozenset({"1girl"}), dedup=False))
    assert with_options_of_the_last_review(dataset_dir, in_preset) == in_preset

    _session(dataset_dir).remember_options()
    assert Curation.load(dataset_dir).reviewed_with == OPTIONS
    with console.capture() as printed:
        assert with_options_of_the_last_review(dataset_dir, in_preset).select == OPTIONS
    assert "exclude_images、dedup不生效" in "".join(printed.get().split())
    with console.capture() as printed:
        with_options_of_the_last_review(dataset_dir, Preset(select=OPTIONS))
    assert printed.get() == ""


def test_images_below_min_size_are_excluded_in_both_review_and_selection(dataset_dir: Path) -> None:
    _add_post(dataset_dir, 4, seed=4, width=600, height=800)
    options = SelectOptions(min_size=512, dedup=False)
    session = _session(dataset_dir, options)
    assert session.kept_keys == ["danbooru_4"]
    assert _used_for_training(session) == ["danbooru_4"]
    by_key = {image["key"]: image for image in session.page_data()["images"]}
    assert by_key["danbooru_1"]["excluded"] == ["<512px"]
    assert by_key["danbooru_4"]["excluded"] == []


def test_buckets_can_be_merged_and_configured_on_the_review_page_and_reused_by_training(server: ReviewServer) -> None:
    session = server.session
    _add_post(session.dataset_dir, 4, seed=4, width=96, height=64)
    _add_post(session.dataset_dir, 5, seed=5, width=96, height=64)
    reloaded = _session(session.dataset_dir, uses_of_each_image=BATCH_SIZE)
    assert reloaded.page_data()["buckets"]["ratios"] == [PORTRAIT, LANDSCAPE]

    # 在页面上点击把横图桶并入竖图桶：只留 PORTRAIT，结果记入 review.json 并被训练沿用
    merged = reloaded.set_buckets({"ratios": [PORTRAIT]})["buckets"]
    assert (merged["ratios"], merged["customized"]) == ([PORTRAIT], True)  # type: ignore[index]
    with console.capture() as printed:
        carried = with_options_of_the_last_review(session.dataset_dir, Preset())
    assert carried.train.dataset.ar_buckets == (PORTRAIT,)
    assert "分桶设置沿用" in printed.get()

    # 调整最多桶数 / 每桶最少张数，再恢复默认
    limited = reloaded.set_buckets({"maxBuckets": 1, "minBucketSize": 4})["buckets"]
    assert (limited["ratios"], limited["maxBuckets"], limited["minBucketSize"]) == ([PORTRAIT], 1, 4)  # type: ignore[index]
    reset = reloaded.set_buckets({"reset": True})["buckets"]
    assert (reset["ratios"], reset["customized"]) == ([PORTRAIT, LANDSCAPE], False)  # type: ignore[index]
    assert Curation.load(session.dataset_dir).bucket_options is None

    with pytest.raises(HTTPError, match="400"):
        _post(server, "/api/buckets", {"ratios": []})


def test_quality_tags_and_scores_are_shown_on_the_review_page_and_can_filter_images(dataset_dir: Path) -> None:
    _add_post(dataset_dir, 4, seed=4)
    AestheticScores({
        "danbooru_1": {"sig": file_signature(dataset_dir / "danbooru_1.webp"), "score": 0.8421},
        "danbooru_2": {"sig": file_signature(dataset_dir / "danbooru_2.webp"), "score": 0.21},
    }).save(dataset_dir)

    disabled = _session(dataset_dir, quality_tags=QualityTags.of(dataset_dir, enabled=False))
    assert disabled.page_data()["qualityChoices"] == []
    for image in disabled.page_data()["images"]:
        assert (image["quality"], image["qualityScore"]) == ([], None)
    with pytest.raises(ValueError, match="quality"):
        disabled.set_quality({"keys": ["danbooru_1"], "quality": "aesthetic"})

    enabled = _session(dataset_dir, quality_tags=QualityTags.of(dataset_dir, enabled=True))
    page = enabled.page_data()
    assert [choice["raw"] for choice in page["qualityChoices"]] == [
        "very aesthetic", "aesthetic", "displeasing", "very displeasing",
    ]
    by_key = {image["key"]: image for image in page["images"]}
    assert (by_key["danbooru_1"]["quality"], by_key["danbooru_1"]["qualityScore"]) == (["very_aesthetic"], 0.8421)
    assert (by_key["danbooru_2"]["quality"], by_key["danbooru_2"]["qualityScore"]) == (["very_displeasing"], 0.21)
    assert (by_key["danbooru_4"]["quality"], by_key["danbooru_4"]["qualityScore"]) == ([], None)

    reply = enabled.set_conditions({"include": [], "exclude": ["very displeasing"]})
    assert reply["images"]["danbooru_2"]["excluded"] == ["very_displeasing"]  # type: ignore[index]
    assert _used_for_training(enabled) == enabled.kept_keys == ["danbooru_1", "danbooru_4"]

    # 手动把 danbooru_2 的质量词改成第 2 档（aesthetic）后，立即脱离排除条件并按档位记入 review.json
    edited = enabled.set_quality({"keys": ["danbooru_2"], "tier": 2})["images"]["danbooru_2"]  # type: ignore[index]
    assert (edited["quality"], edited["qualityTier"], edited["qualityDefaultTier"], edited["qualityEdited"]) == (
        ["aesthetic"], 2, 4, True,
    )
    assert (edited["qualityRaw"], edited["qualityDefault"]) == ("aesthetic", "very displeasing")
    assert edited["excluded"] == []
    assert Curation.load(dataset_dir).edited_quality == {"danbooru_2": 2}
    assert _used_for_training(enabled) == enabled.kept_keys == ["danbooru_1", "danbooru_2", "danbooru_4"]

    # 之后在预设里把各档改成多词组合时，之前按档位改过的图片会自动应用新档位词
    multi_word_tiers = ("aesthetic, best quality, masterpiece", "good quality, aesthetic",
                        "displeasing", "very displeasing, worst quality")
    reloaded = _session(dataset_dir, quality_tags=QualityTags.of(dataset_dir, multi_word_tiers, enabled=True))
    reloaded_by_key = {image["key"]: image for image in reloaded.page_data()["images"]}
    assert reloaded_by_key["danbooru_1"]["quality"] == ["aesthetic", "best_quality", "masterpiece"]
    assert reloaded_by_key["danbooru_2"]["quality"] == ["good_quality", "aesthetic"]

    # 清空单张图的质量词（tier=0，不加质量词），以及还原为模型默认打分
    cleared = enabled.set_quality({"keys": ["danbooru_1"], "tier": 0})["images"]["danbooru_1"]  # type: ignore[index]
    assert (cleared["quality"], cleared["qualityTier"], cleared["qualityRaw"], cleared["qualityEdited"]) == (
        [], 0, "", True,
    )
    reverted = enabled.set_quality({"keys": ["danbooru_1", "danbooru_2"], "tier": None})["images"]  # type: ignore[index]
    assert (reverted["danbooru_1"]["quality"], reverted["danbooru_1"]["qualityEdited"]) == (["very_aesthetic"], False)
    assert (reverted["danbooru_2"]["quality"], reverted["danbooru_2"]["excluded"]) == (
        ["very_displeasing"], ["very_displeasing"],
    )
    assert Curation.load(dataset_dir).edited_quality == {}

    with pytest.raises(ValueError, match="quality"):
        enabled.set_quality({"keys": ["danbooru_1"], "tier": 9})
    with pytest.raises(ValueError, match="quality"):
        enabled.set_quality({"keys": ["danbooru_1"], "quality": "not a valid tier"})


@pytest.mark.parametrize(("path", "body", "status"), [
    ("/api/drop", {"keys": ["danbooru_999"]}, "400"),
    ("/api/tags", {"tags": {"danbooru_1": {"general": "1girl"}}}, "400"),
    ("/api/confirm", {"group": 5}, "400"),
    ("/api/suggestions", {"keys": ["danbooru_1"], "tags": "hat", "rejected": True}, "400"),
    ("/api/drop", ["not", "an", "object"], "400"),
    ("/api/unknown", {}, "404"),
])
def test_bad_requests_are_refused(server: ReviewServer, path: str, body: object, status: str) -> None:
    with pytest.raises(HTTPError, match=status):
        _post(server, path, body)
    assert Curation.load(server.session.dataset_dir) == Curation()
