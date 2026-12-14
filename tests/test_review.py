import io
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
from loralake.core.console import console
from loralake.core.dataset import METADATA_FILE, available_records
from loralake.preprocess.fingerprint import file_signature
from loralake.preprocess.passes.aesthetic import AestheticScores, QualityTags
from loralake.preprocess.passes.dedup import find_related_pairs
from loralake.preprocess.passes.logo_clean import CLEAN_IMAGES_DIR, RAW_LOGO_MASKS_DIR, LogoCleanCache
from loralake.preprocess.passes.subject_crop import CropCache, _crop_cache_signature
from loralake.preprocess.passes.tagger import TagPredictions
from loralake.preprocess.pipeline import DatasetState, PassRuntime, run_passes
from loralake.preprocess.review import (
    PAGE_DIR,
    PAGE_FILE,
    ReviewServer,
    ReviewSession,
    bind_to_first_free_port,
)
from loralake.preprocess.state import (
    LOGO_CLEAN_INPAINT_AND_MASK,
    REVIEW_FILE,
    Curation,
    SelectOptions,
)
from loralake.preprocess.strategies.anima import (
    AnimaCaptionOptions,
    anima_compile_passes,
    anima_post_dedup_passes,
    anima_signal_passes,
    select_and_dedup,
)
from loralake.presets import Preset

ANY_FREE_PORT = 0
OPTIONS = SelectOptions(actions=("exclude --tag-any lowres",))
BATCH_SIZE = 2
PORTRAIT, LANDSCAPE = 64 / 96, 96 / 64
WEBP_MAGIC = b"RIFF"
PNG_MAGIC = b"\x89PNG"
MODULE_IMPORTED_BY_A_SCRIPT = re.compile(r'''(?:from|import)\s+"(\.[^"]+)"''')
NAMED_IMPORT = re.compile(r'''import\s+\{([^}]+)\}\s+from\s+"(\.[^"]+)"''')
EXPORTED_NAME = re.compile(r'''export\s+(?:async\s+)?(?:function|const|let|var|class)\s+([\w$]+)''')
EXPORTED_LIST = re.compile(r'''export\s*\{([^}]+)\}''')
DOM_ID_LOOKUP = re.compile(r'''\$\("([^"]+)"\)''')
HTML_ID_ATTR = re.compile(r'''id="([^"]+)"''')
directly = build_opener(ProxyHandler({}))


def _noise_image(path: Path, seed: int, width: int = 64, height: int = 96) -> None:
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path, "WEBP", lossless=True)


def _add_post(dataset_dir: Path, post_id: int, seed: int, width: int = 64, height: int = 96,
              parent_id: int | None = None, tags: list[str] | None = None) -> None:
    _noise_image(dataset_dir / f"danbooru_{post_id}.webp", seed, width, height)
    with (dataset_dir / METADATA_FILE).open("a", encoding="utf-8") as metadata:
        metadata.write(json.dumps({"site": "danbooru", "id": post_id, "file": f"danbooru_{post_id}.webp",
                                   "width": width, "height": height,
                                   "tags": {"general": tags or ["1girl"]},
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
             quality_tags: QualityTags | None = None,
             white_bg_loss_weight: float = 0.25) -> ReviewSession:
    records = available_records(dataset_dir)
    curation = Curation.load(dataset_dir)
    caption_options = AnimaCaptionOptions(
        include_quality=quality_tags is not None,
        quality_tags=quality_tags.quality_tags if quality_tags is not None else AnimaCaptionOptions().quality_tags,
        quality_thresholds=(
            quality_tags.thresholds if quality_tags is not None else AnimaCaptionOptions().quality_thresholds
        ),
    )
    runtime = PassRuntime(white_bg_loss_weight=white_bg_loss_weight)
    base_state = run_passes(
        DatasetState.from_records(dataset_dir, records, curation, options),
        anima_signal_passes(options, caption_options, quality_tags=quality_tags, white_bg_loss_weight=white_bg_loss_weight),
        runtime,
    )
    related = find_related_pairs(dataset_dir, list(base_state.records)) if options.dedup else None
    return ReviewSession(
        base_state,
        dataset_dir.parent / "thumbnails",
        batch_size,
        uses_of_each_image,
        resolutions,
        post_dedup_passes=anima_post_dedup_passes(options),
        compile_passes=anima_compile_passes(caption_options),
        related_pairs=related,
        runtime=runtime,
    )


def _used_for_training(session: ReviewSession, quality_tags: QualityTags | None = None) -> list[str]:
    selection = select_and_dedup(
        session.dataset_dir,
        available_records(session.dataset_dir),
        session.base_state.options,
        quality_tags=quality_tags,
    )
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
    assert sorted(server.session.active_by_key) == ["danbooru_1", "danbooru_2"]
    [removed] = server.session.page_data()["autoDropped"]
    assert removed["kept"] == "danbooru_1"
    [copy] = removed["copies"]
    assert (copy["key"], copy["id"], copy["w"], copy["h"]) == ("danbooru_3", 3, 64, 96)
    assert _get(server, "/thumb/danbooru_3").startswith(WEBP_MAGIC)


def test_groups_say_why_they_were_grouped_until_confirmed(server: ReviewServer) -> None:
    page = server.session.page_data()
    assert page["groups"] == [
        {"keys": ["danbooru_1", "danbooru_2"], "why": ["父子帖"], "confirmed": False, "settled": False}
    ]
    assert len(server.session.unsettled_groups) == 1
    reply = _post(server, "/api/confirm", {"group": 0})
    assert reply["ok"] is True
    assert server.session.page_data()["groups"][0]["confirmed"] is True
    assert server.session.page_data()["groups"][0]["settled"] is True
    assert server.session.unsettled_groups == []


def test_the_page_images_and_masks_are_served(tmp_path: Path) -> None:
    ds = tmp_path / "wb_serve"
    ds.mkdir()
    cutout = np.zeros((64, 64, 4), dtype=np.uint8)
    cutout[16:48, 16:48] = (120, 80, 200, 255)
    Image.fromarray(cutout, mode="RGBA").save(ds / "danbooru_1.png")
    (ds / METADATA_FILE).write_text(json.dumps({
        "site": "danbooru", "id": 1, "file": "danbooru_1.png",
        "width": 64, "height": 64, "tags": {"general": ["1girl", "upper_body"]},
    }) + "\n", encoding="utf-8")

    session = _session(ds, SelectOptions(dedup=False), white_bg_loss_weight=0.25)
    srv = bind_to_first_free_port(ANY_FREE_PORT, session)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert '"dataset": "wb_serve"' in _get(srv, "/").decode()
        assert _get(srv, "/img/danbooru_1").startswith(PNG_MAGIC)
        assert _get(srv, "/thumb/danbooru_1").startswith(WEBP_MAGIC)
        assert _get(srv, "/mask/danbooru_1").startswith(PNG_MAGIC)
        page_img = session.page_data()["images"][0]
        assert page_img["whiteBg"] is True
        assert page_img["hasMask"] is True
        assert page_img["compiled"] is not None
        assert "upper body" in page_img["compiled"]["protected"]
        assert page_img["compiled"]["hasLossMask"] is True
        with pytest.raises(HTTPError, match="404"):
            _get(srv, "/img/danbooru_999")
    finally:
        srv.shutdown()
        srv.server_close()


def test_every_script_the_page_imports_is_served(server: ReviewServer) -> None:
    scripts = {file.relative_to(PAGE_DIR) for file in PAGE_DIR.rglob("*.js")}
    html = PAGE_FILE.read_text(encoding="utf-8")
    assert 'src="/static/main.js"' in html
    html_ids = set(HTML_ID_ATTR.findall(html))
    sources: dict[Path, str] = {}
    exports: dict[Path, set[str]] = {}
    for script in scripts:
        source = _get(server, f"/static/{script.as_posix()}").decode()
        sources[script] = source
        exported = set(EXPORTED_NAME.findall(source))
        for block in EXPORTED_LIST.findall(source):
            for entry in block.split(","):
                if stripped := entry.strip():
                    exported.add(stripped.split(" as ")[-1].strip())
        exports[script] = exported

    for script, source in sources.items():
        imported = {(script.parent / module).as_posix() for module in MODULE_IMPORTED_BY_A_SCRIPT.findall(source)}
        assert {Path(os.path.normpath(module)) for module in imported} <= scripts
        for names_block, module in NAMED_IMPORT.findall(source):
            target = Path(os.path.normpath((script.parent / module).as_posix()))
            names = [part.strip().split(" as ")[0].strip() for part in names_block.split(",") if part.strip()]
            assert set(names) <= exports[target], f"{script} imports missing {set(names) - exports[target]} from {target}"
        for dom_id in DOM_ID_LOOKUP.findall(source):
            assert dom_id in html_ids, f"{script} references missing HTML id #{dom_id}"

    for not_part_of_the_page in ("index.html", "../review/server.py", "missing.js"):
        with pytest.raises(HTTPError, match="404"):
            _get(server, f"/static/{not_part_of_the_page}")


def test_act_endpoint_executes_actions_persists_and_supports_undo_redo(server: ReviewServer) -> None:
    session = server.session
    reply = _post(server, "/api/act", {"command": "exclude --keys danbooru_2"})
    assert reply["ok"] is True
    assert session.kept_count == 1
    assert _used_for_training(session) == ["danbooru_1"]

    tag_reply = _post(server, "/api/act", {"command": "add-tag blue_hair --keys danbooru_1,danbooru_2"})
    assert tag_reply["ok"] is True
    images_map = tag_reply["images"]
    assert isinstance(images_map, dict)
    assert images_map["danbooru_1"]["tags"] == {"general": ["1girl", "blue_hair"]}
    assert images_map["danbooru_1"]["edited"] is True

    saved = Curation.load(session.dataset_dir)
    assert saved.actions == [
        "exclude --keys danbooru_2",
        "add-tag blue_hair --keys danbooru_1,danbooru_2",
    ]

    undo_reply = _post(server, "/api/history", {"op": "undo"})
    assert undo_reply["ok"] is True
    assert Curation.load(session.dataset_dir).actions == ["exclude --keys danbooru_2"]
    assert session.active_by_key["danbooru_1"].tags["general"] == ["1girl"]

    redo_reply = _post(server, "/api/history", {"op": "redo"})
    assert redo_reply["ok"] is True
    assert "blue_hair" in session.active_by_key["danbooru_1"].tags["general"]

    _post(server, "/api/history", {"op": "clear"})
    assert Curation.load(session.dataset_dir).actions == []
    assert session.kept_count == 2


def test_duplicate_reason_and_keep_override_preset_exclusions(dataset_dir: Path) -> None:
    _add_post(dataset_dir, 4, seed=4, tags=["1girl", "lowres"])
    session = _session(dataset_dir)
    by_key = {img["key"]: img for img in session.page_data()["images"]}
    assert by_key["danbooru_4"]["excluded"] is True
    assert by_key["danbooru_4"]["excludedReasons"] == ["lowres"]

    session.act({"command": "keep --keys danbooru_4"})
    assert "danbooru_4" in session.kept_keys
    assert "danbooru_4" in _used_for_training(session)

    session.act({"command": "exclude --reason duplicate --keys danbooru_2"})
    after = {img["key"]: img for img in session.page_data()["images"]}
    assert after["danbooru_2"]["excluded"] is True
    assert after["danbooru_2"]["duplicate"] is True
    assert after["danbooru_2"]["excludedReasons"] == ["duplicate"]


def test_legacy_review_json_is_migrated_seamlessly_in_session(dataset_dir: Path) -> None:
    (dataset_dir / REVIEW_FILE).write_text(json.dumps({
        "dropped": ["danbooru_2"],
        "dropped_as_duplicates": ["danbooru_2"],
        "tags": {"danbooru_1": {"general": ["1girl", "smile"]}},
        "rejected_tags": {"danbooru_2": ["hat"]},
    }), encoding="utf-8")

    session = _session(dataset_dir)
    by_key = {img["key"]: img for img in session.page_data()["images"]}
    assert by_key["danbooru_2"]["excluded"] is True
    assert by_key["danbooru_2"]["duplicate"] is True
    assert by_key["danbooru_2"]["rejected"] == ["hat"]
    assert by_key["danbooru_1"]["tags"] == {"general": ["1girl", "smile"]}
    assert _used_for_training(session) == ["danbooru_1"]


def test_suggested_tags_are_removed_and_restored_via_act(server: ReviewServer) -> None:
    session = server.session
    as_shown = {image["key"]: image for image in session.page_data()["images"]}
    assert (as_shown["danbooru_2"]["suggested"], as_shown["danbooru_2"]["rejected"]) == (
        {"hat": 0.9, "blush": 0.6}, [],
    )
    assert as_shown["danbooru_1"]["suggested"] is None

    _post(server, "/api/act", {"command": "remove-tag hat --keys danbooru_2"})
    after_remove = {image["key"]: image for image in session.page_data()["images"]}
    assert after_remove["danbooru_2"]["rejected"] == ["hat"]
    assert "hat" not in session.active_by_key["danbooru_2"].all_tags

    _post(server, "/api/act", {"command": "add-tag hat --keys danbooru_2"})
    after_restore = {image["key"]: image for image in session.page_data()["images"]}
    assert after_restore["danbooru_2"]["rejected"] == []
    assert "hat" in session.active_by_key["danbooru_2"].all_tags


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

    after_dropping = session.act({"command": "exclude --keys danbooru_4"})["buckets"]
    assert (after_dropping["ratios"], after_dropping["dropped"]) == ([PORTRAIT], 0)
    assert after_dropping["of"]["danbooru_4"] == 0
    assert after_dropping["revision"] > buckets["revision"]

    nothing_left = session.act({"command": "exclude --keys danbooru_1,danbooru_2"})["buckets"]
    assert (nothing_left["ratios"], nothing_left["of"], nothing_left["dropped"]) == ([], {}, 0)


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


def test_images_below_min_size_are_excluded_in_both_review_and_selection(dataset_dir: Path) -> None:
    _add_post(dataset_dir, 4, seed=4, width=600, height=800)
    options = SelectOptions(actions=("exclude --smaller-than 512",), dedup=False)
    session = _session(dataset_dir, options)
    assert session.kept_keys == ["danbooru_4"]
    assert _used_for_training(session) == ["danbooru_4"]
    by_key = {image["key"]: image for image in session.page_data()["images"]}
    assert by_key["danbooru_1"]["excludedReasons"] == ["<512px"]
    assert by_key["danbooru_4"]["excludedReasons"] == []


def test_buckets_can_be_merged_and_configured_on_the_review_page_and_reused_by_training(server: ReviewServer) -> None:
    session = server.session
    _add_post(session.dataset_dir, 4, seed=4, width=96, height=64)
    _add_post(session.dataset_dir, 5, seed=5, width=96, height=64)
    reloaded = _session(session.dataset_dir, uses_of_each_image=BATCH_SIZE)
    assert reloaded.page_data()["buckets"]["ratios"] == [PORTRAIT, LANDSCAPE]

    merged = reloaded.set_buckets({"ratios": [PORTRAIT]})["buckets"]
    assert isinstance(merged, dict)
    assert (merged["ratios"], merged["customized"]) == ([PORTRAIT], True)
    with console.capture() as printed:
        carried = with_options_of_the_last_review(session.dataset_dir, Preset())
    assert carried.train.dataset.ar_buckets == (PORTRAIT,)
    assert "using bucket settings saved by --review" in printed.get()

    limited = reloaded.set_buckets({"maxBuckets": 1, "minBucketSize": 4})["buckets"]
    assert isinstance(limited, dict)
    assert (limited["ratios"], limited["maxBuckets"], limited["minBucketSize"]) == ([PORTRAIT], 1, 4)
    reset = reloaded.set_buckets({"reset": True})["buckets"]
    assert isinstance(reset, dict)
    assert (reset["ratios"], reset["customized"]) == ([PORTRAIT, LANDSCAPE], False)
    assert Curation.load(session.dataset_dir).bucket_options is None

    with pytest.raises(HTTPError, match="400"):
        _post(server, "/api/buckets", {"ratios": []})


def test_quality_and_white_bg_can_be_overridden_via_act_in_review(dataset_dir: Path) -> None:
    _add_post(dataset_dir, 4, seed=4)
    AestheticScores({
        "danbooru_1": {"sig": file_signature(dataset_dir / "danbooru_1.webp"), "score": 0.8421},
        "danbooru_2": {"sig": file_signature(dataset_dir / "danbooru_2.webp"), "score": 0.21},
    }).save(dataset_dir)

    qt = QualityTags.of(dataset_dir, enabled=True)
    enabled = _session(dataset_dir, quality_tags=qt)
    page = enabled.page_data()
    assert [choice["raw"] for choice in page["qualityChoices"]] == [
        "very aesthetic", "aesthetic", "displeasing", "very displeasing",
    ]
    by_key = {image["key"]: image for image in page["images"]}
    assert (by_key["danbooru_1"]["quality"], by_key["danbooru_1"]["qualityScore"]) == (["very_aesthetic"], 0.8421)
    assert (by_key["danbooru_2"]["quality"], by_key["danbooru_2"]["qualityScore"]) == (["very_displeasing"], 0.21)
    assert (by_key["danbooru_4"]["quality"], by_key["danbooru_4"]["qualityScore"]) == ([], None)

    edited = enabled.act({"command": "set-quality 2 --keys danbooru_2"})["images"]["danbooru_2"]
    assert (edited["quality"], edited["qualityTier"], edited["qualityDefaultTier"], edited["qualityEdited"]) == (
        ["aesthetic"], 2, 4, True,
    )
    assert (edited["qualityRaw"], edited["qualityDefault"]) == ("aesthetic", "very displeasing")

    multi_word_tiers = ("aesthetic, best quality, masterpiece", "good quality, aesthetic",
                        "displeasing", "very displeasing, worst quality")
    reloaded = _session(dataset_dir, quality_tags=QualityTags.of(dataset_dir, multi_word_tiers, enabled=True))
    reloaded_by_key = {image["key"]: image for image in reloaded.page_data()["images"]}
    assert reloaded_by_key["danbooru_1"]["quality"] == ["aesthetic", "best_quality", "masterpiece"]
    assert reloaded_by_key["danbooru_2"]["quality"] == ["good_quality", "aesthetic"]

    cleared = enabled.act({"command": "set-quality 0 --keys danbooru_1"})["images"]["danbooru_1"]
    assert (cleared["quality"], cleared["qualityTier"], cleared["qualityRaw"], cleared["qualityEdited"]) == (
        [], 0, "", True,
    )
    reverted = enabled.act({"command": "set-quality auto --keys danbooru_1,danbooru_2"})["images"]
    assert (reverted["danbooru_1"]["quality"], reverted["danbooru_1"]["qualityEdited"]) == (["very_aesthetic"], False)
    assert (reverted["danbooru_2"]["quality"], reverted["danbooru_2"]["qualityEdited"]) == (["very_displeasing"], False)
    assert Curation.load(dataset_dir).actions == []

    wb = enabled.act({"command": "set-white-bg off --keys danbooru_1"})["images"]["danbooru_1"]
    assert wb["whiteBg"] is False
    assert wb["whiteBgOverride"] is False
    wb_auto = enabled.act({"command": "set-white-bg auto --keys danbooru_1"})["images"]["danbooru_1"]
    assert wb_auto["whiteBgOverride"] is None


def test_final_preview_serves_cropped_inpainted_and_subject_cropped_samples(tmp_path: Path) -> None:
    ds = tmp_path / "final_preview_ds"
    ds.mkdir()
    img1 = ds / "danbooru_1.png"
    img2 = ds / "danbooru_2.png"
    img3 = ds / "danbooru_3.png"
    Image.new("RGB", (1000, 500), (40, 80, 120)).save(img1)
    Image.new("RGB", (600, 600), (50, 70, 90)).save(img2)
    Image.new("RGB", (600, 600), (30, 30, 30)).save(img3)
    with (ds / METADATA_FILE).open("w", encoding="utf-8") as metadata:
        metadata.write(json.dumps({
            "site": "danbooru", "id": 1, "file": "danbooru_1.png",
            "width": 1000, "height": 500,
            "tags": {"general": ["1girl", "logo", "outdoors"]},
        }) + "\n")
        metadata.write(json.dumps({
            "site": "danbooru", "id": 2, "file": "danbooru_2.png",
            "width": 600, "height": 600,
            "tags": {"general": ["1girl", "watermark", "indoors"]},
        }) + "\n")
        metadata.write(json.dumps({
            "site": "danbooru", "id": 3, "file": "danbooru_3.png",
            "width": 600, "height": 600,
            "tags": {"general": ["1girl", "lowres"]},
        }) + "\n")

    raw_dir = ds / RAW_LOGO_MASKS_DIR
    raw_dir.mkdir(parents=True)
    raw1 = np.zeros((500, 1000), dtype=np.uint8)
    raw1[460:495, 700:980] = 255
    Image.fromarray(raw1, mode="L").save(raw_dir / "danbooru_1.png")

    raw2 = np.zeros((600, 600), dtype=np.uint8)
    raw2[565:595, 200:400] = 255
    raw2[10:150, 10:160] = 255
    Image.fromarray(raw2, mode="L").save(raw_dir / "danbooru_2.png")

    clean_dir = ds / CLEAN_IMAGES_DIR
    clean_dir.mkdir(parents=True)
    clean2 = np.full((600, 600, 3), (220, 40, 40), dtype=np.uint8)
    Image.fromarray(clean2, mode="RGB").save(clean_dir / "danbooru_2.webp", "WEBP", quality=95)

    LogoCleanCache({
        "danbooru_1": {
            "sig": file_signature(img1),
            "has_logo": True,
            "mask_file": "danbooru_1.png",
            "clean_file": None,
            "heads": [],
            "persons": [],
        },
        "danbooru_2": {
            "sig": file_signature(img2),
            "has_logo": True,
            "mask_file": "danbooru_2.png",
            "clean_file": "danbooru_2.webp",
            "heads": [],
            "persons": [],
            "clean_crop_box": [0, 0, 600, 561],
        },
    }).save(ds)

    CropCache({
        "danbooru_1": {
            "sig": _crop_cache_signature(img1, 300, 1, (0, 0, 1000, 456)),
            "crops": [{
                "box": [100, 0, 450, 456],
                "person_count": 1,
                "tags": {"1girl": 0.99, "smile": 0.9},
                "aesthetic_score": None,
            }],
        },
    }).save(ds)

    options = SelectOptions(
        actions=("exclude --tag-any lowres",),
        dedup=False,
        add_missing_tags=False,
        logo_clean=LOGO_CLEAN_INPAINT_AND_MASK,
        logo_clean_max_crop_loss=0.15,
        subject_crop=True,
        subject_crop_min_aspect=1.5,
        subject_crop_min_size=300,
        subject_crop_max_per_image=1,
        subject_crop_keep_original=True,
    )
    session = _session(ds, options=options)
    srv = bind_to_first_free_port(ANY_FREE_PORT, session)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        preview = session.page_data()["finalPreview"]
        by_key = {item["key"]: item for item in preview}
        assert sorted(by_key) == ["danbooru_1", "danbooru_1_c0", "danbooru_2"]
        assert by_key["danbooru_1"]["logoCropped"] is True
        assert by_key["danbooru_1"]["logoInpainted"] is False
        assert (by_key["danbooru_1"]["w"], by_key["danbooru_1"]["h"]) == (1000, 456)
        assert (by_key["danbooru_1"]["origW"], by_key["danbooru_1"]["origH"]) == (1000, 500)
        assert "logo" not in by_key["danbooru_1"]["caption"]
        assert by_key["danbooru_1"]["bucketSize"] != ""

        assert by_key["danbooru_1_c0"]["isSubjectCrop"] is True
        assert by_key["danbooru_1_c0"]["parentKey"] == "danbooru_1"
        assert (by_key["danbooru_1_c0"]["w"], by_key["danbooru_1_c0"]["h"]) == (350, 456)
        assert "smile" in by_key["danbooru_1_c0"]["caption"]

        assert by_key["danbooru_2"]["logoCropped"] is True
        assert by_key["danbooru_2"]["logoInpainted"] is True
        assert by_key["danbooru_2"]["hasLogoMask"] is True
        assert by_key["danbooru_2"]["hasLossMask"] is True
        assert (by_key["danbooru_2"]["w"], by_key["danbooru_2"]["h"]) == (600, 561)

        with Image.open(io.BytesIO(_get(srv, "/final-img/danbooru_1"))) as out1:
            assert out1.size == (1000, 456)
        assert _get(srv, "/final-thumb/danbooru_1").startswith(WEBP_MAGIC)
        with Image.open(io.BytesIO(_get(srv, "/final-img/danbooru_1_c0"))) as out_crop:
            assert out_crop.size == (350, 456)
        with Image.open(io.BytesIO(_get(srv, "/final-img/danbooru_2"))) as out2:
            assert out2.size == (600, 561)
            assert int(np.asarray(out2, dtype=np.uint8)[80, 80, 0]) > 180
        with Image.open(io.BytesIO(_get(srv, "/final-mask/danbooru_2"))) as mask2:
            assert mask2.size == (600, 561)
            assert int(np.asarray(mask2, dtype=np.uint8)[80, 80]) == 0

        with pytest.raises(HTTPError, match="404"):
            _get(srv, "/final-img/danbooru_3")

        crop_excl = _post(srv, "/api/act", {"command": "exclude --keys danbooru_1_c0"})
        assert crop_excl["ok"] is True
        crop_after = crop_excl["finalPreview"]
        assert isinstance(crop_after, list)
        crop_by_key = {item["key"]: item for item in crop_after}
        assert crop_by_key["danbooru_1"]["excluded"] is False
        assert crop_by_key["danbooru_1_c0"]["excluded"] is True
        assert crop_by_key["danbooru_2"]["excluded"] is False
        assert _used_for_training(session) == ["danbooru_1", "danbooru_2"]
        with Image.open(io.BytesIO(_get(srv, "/final-img/danbooru_1_c0"))) as excluded_crop_img:
            assert excluded_crop_img.size == (350, 456)

        crop_keep = _post(srv, "/api/act", {"command": "keep --keys danbooru_1_c0"})
        assert crop_keep["ok"] is True
        assert Curation.load(ds).actions == []
        assert _used_for_training(session) == ["danbooru_1", "danbooru_2", "danbooru_1_c0"]

        crop_tag = _post(srv, "/api/act", {"command": "add-tag custom_crop_only --keys danbooru_1_c0"})
        assert crop_tag["ok"] is True
        tagged_preview = crop_tag["finalPreview"]
        assert isinstance(tagged_preview, list)
        tagged_by_key = {item["key"]: item for item in tagged_preview}
        assert "custom crop only" in tagged_by_key["danbooru_1_c0"]["caption"]
        assert "custom crop only" not in tagged_by_key["danbooru_1"]["caption"]

        orig_only = _post(srv, "/api/act", {"command": "exclude --reason original --keys danbooru_1"})
        assert orig_only["ok"] is True
        orig_preview = orig_only["finalPreview"]
        assert isinstance(orig_preview, list)
        orig_by_key = {item["key"]: item for item in orig_preview}
        assert orig_by_key["danbooru_1"]["excluded"] is True
        assert orig_by_key["danbooru_1_c0"]["excluded"] is False
        assert orig_by_key["danbooru_2"]["excluded"] is False
        assert _used_for_training(session) == ["danbooru_2", "danbooru_1_c0"]
        with Image.open(io.BytesIO(_get(srv, "/final-img/danbooru_1"))) as excluded_orig_img:
            assert excluded_orig_img.size == (1000, 456)

        _post(srv, "/api/act", {"command": "keep --keys danbooru_1"})
        assert _used_for_training(session) == ["danbooru_1", "danbooru_2", "danbooru_1_c0"]

        reply = _post(srv, "/api/act", {"command": "exclude --keys danbooru_1"})
        assert reply["ok"] is True
        after_preview = reply["finalPreview"]
        assert isinstance(after_preview, list)
        assert [item["key"] for item in after_preview] == ["danbooru_2"]

        refreshed = _post(srv, "/api/compute-preview", {})
        assert refreshed["ok"] is True
        assert isinstance(refreshed["finalPreview"], list)
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize(("path", "body", "status"), [
    ("/api/act", {"command": "unknown-verb --keys danbooru_1"}, "400"),
    ("/api/act", {"commands": []}, "400"),
    ("/api/history", {"op": "nope"}, "400"),
    ("/api/history", {"op": "remove", "index": 99}, "400"),
    ("/api/confirm", {"group": 5}, "400"),
    ("/api/act", ["not", "an", "object"], "400"),
    ("/api/unknown", {}, "404"),
])
def test_bad_requests_are_refused(server: ReviewServer, path: str, body: object, status: str) -> None:
    with pytest.raises(HTTPError, match=status):
        _post(server, path, body)
    assert Curation.load(server.session.dataset_dir) == Curation()
