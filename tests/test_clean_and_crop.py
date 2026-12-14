import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from loralake.commands.preprocess import _format_pass_trace_for_key
from loralake.core.buckets import BucketPlan, record_aspect_ratio
from loralake.core.dataset import METADATA_FILE, Record, available_records
from loralake.preprocess.fingerprint import file_signature
from loralake.preprocess.passes import LogoCleanPass, MaterializeViewPass, SubjectCropPass
from loralake.preprocess.passes.lama_model import inpaint_masked_regions
from loralake.preprocess.passes.logo_clean import (
    CLEAN_IMAGES_DIR,
    RAW_LOGO_MASKS_DIR,
    LogoCleanCache,
    build_logo_loss_mask,
    plan_logo_crop,
)
from loralake.preprocess.passes.materialize import MASKS_DIR
from loralake.preprocess.passes.onnx_detectors import (
    DetectionBox,
    detect_edge_text_mask,
    detect_edge_watermark_mask,
    detect_yolo_boxes,
    filter_and_unclip_edge_mask,
)
from loralake.preprocess.passes.onnx_runtime import (
    CPU_PROVIDER,
    CUDA_PROVIDER,
    OnnxRuntimeError,
    OnnxTensorMeta,
    _preferred_providers,
    _TypedOnnxSession,
    onnx_session,
)
from loralake.preprocess.passes.subject_crop import CropCache, _crop_cache_signature, plan_subject_crops
from loralake.preprocess.pipeline import DatasetPass, DatasetState, PassRuntime, trace_passes
from loralake.preprocess.state import (
    LOGO_CLEAN_INPAINT_AND_MASK,
    LOGO_CLEAN_MASK,
    Curation,
    SelectOptions,
)
from loralake.preprocess.strategies.anima import (
    AnimaCaptionOptions,
    anima_compile_passes,
    anima_curation_passes,
    compile_anima_record,
)
from loralake.train.settings import DatasetSettings, TrainSettings, dataset_config


class _FakeYoloSession:
    def __init__(self, output: npt.NDArray[np.float32]) -> None:
        self._output = output
        self.inputs: tuple[OnnxTensorMeta, ...] = (OnnxTensorMeta("images", (1, 3, 640, 640)),)
        self.outputs: tuple[OnnxTensorMeta, ...] = (OnnxTensorMeta("output0", output.shape),)

    def run(self, feeds: Mapping[str, npt.NDArray[np.float32]]) -> list[npt.NDArray[np.float32]]:
        assert "images" in feeds
        return [self._output]


class _FakeOcrSession:
    def __init__(self, corner_box: tuple[int, int, int, int]) -> None:
        self._box = corner_box
        self.inputs: tuple[OnnxTensorMeta, ...] = (OnnxTensorMeta("x", (1, 3, None, None)),)
        self.outputs: tuple[OnnxTensorMeta, ...] = (OnnxTensorMeta("prob", (1, 1, None, None)),)

    def run(self, feeds: Mapping[str, npt.NDArray[np.float32]]) -> list[npt.NDArray[np.float32]]:
        tensor = feeds["x"]
        _, _, h, w = tensor.shape
        prob = np.zeros((1, 1, h, w), dtype=np.float32)
        x1, y1, x2, y2 = self._box
        if x2 <= w and y2 <= h:
            prob[0, 0, y1:y2, x1:x2] = 0.9
        return [prob]


class _FakeLamaDualSession:
    def __init__(self, fill_rgb: tuple[float, float, float]) -> None:
        self._fill = fill_rgb
        self.inputs: tuple[OnnxTensorMeta, ...] = (
            OnnxTensorMeta("image", (1, 3, 512, 512)),
            OnnxTensorMeta("mask", (1, 1, 512, 512)),
        )
        self.outputs: tuple[OnnxTensorMeta, ...] = (OnnxTensorMeta("output", (1, 3, 512, 512)),)

    def run(self, feeds: Mapping[str, npt.NDArray[np.float32]]) -> list[npt.NDArray[np.float32]]:
        image = feeds["image"]
        out = np.zeros_like(image, dtype=np.float32)
        out[0, 0, :, :] = self._fill[0]
        out[0, 1, :, :] = self._fill[1]
        out[0, 2, :, :] = self._fill[2]
        return [out]


class _FakeLamaConcatSession:
    def __init__(self, fill_rgb_255: tuple[float, float, float]) -> None:
        self._fill = fill_rgb_255
        self.inputs: tuple[OnnxTensorMeta, ...] = (OnnxTensorMeta("input", (1, 4, 512, 512)),)
        self.outputs: tuple[OnnxTensorMeta, ...] = (OnnxTensorMeta("output", (1, 3, 512, 512)),)

    def run(self, feeds: Mapping[str, npt.NDArray[np.float32]]) -> list[npt.NDArray[np.float32]]:
        inp = feeds["input"]
        assert inp.shape[1] == 4
        out = np.zeros((1, 3, inp.shape[2], inp.shape[3]), dtype=np.float32)
        out[0, 0, :, :] = self._fill[0]
        out[0, 1, :, :] = self._fill[1]
        out[0, 2, :, :] = self._fill[2]
        return [out]


def test_shuffle_characters_moves_character_tags_into_shufflable() -> None:
    record = Record(
        "danbooru", 1, "danbooru_1.png", rating="general", created_at="2025-05-01",
        width=1024, height=1024,
        tags={
            "general": ["1girl", "solo", "long_hair"],
            "character": ["carlotta_(wuthering_waves)", "shorekeeper_(wuthering_waves)"],
        },
    )
    default_sample = compile_anima_record(
        record,
        AnimaCaptionOptions(include_rating=False, include_year=False, include_artist=False, include_quality=True),
        quality_raw="very aesthetic, masterpiece, best quality",
    )
    assert "carlotta (wuthering waves)" in default_sample.fixed
    assert "carlotta (wuthering waves)" not in default_sample.shufflable

    shuffled_sample = compile_anima_record(
        record,
        AnimaCaptionOptions(
            include_rating=False,
            include_year=False,
            include_artist=False,
            include_quality=True,
            shuffle_characters=True,
        ),
        quality_raw="very aesthetic, masterpiece, best quality",
    )
    assert shuffled_sample.fixed == ("very aesthetic", "masterpiece", "best quality", "1girl")
    assert "carlotta (wuthering waves)" in shuffled_sample.shufflable
    assert "shorekeeper (wuthering waves)" in shuffled_sample.shufflable
    assert shuffled_sample.prefix_count == 4


def test_yolo_prediction_decoding_handles_both_layouts_and_nms() -> None:
    image = Image.new("RGB", (640, 640), (10, 20, 30))
    raw_cf = np.array([[
        [100.0, 105.0, 500.0],
        [100.0, 102.0, 400.0],
        [80.0, 82.0, 60.0],
        [80.0, 78.0, 60.0],
        [0.90, 0.70, 0.80],
    ]], dtype=np.float32)
    boxes_cf = detect_yolo_boxes(_FakeYoloSession(raw_cf), image, conf_threshold=0.5)
    assert len(boxes_cf) == 2
    assert boxes_cf[0].score == pytest.approx(0.90)
    assert boxes_cf[0].x1 == 60 and boxes_cf[0].y1 == 60 and boxes_cf[0].x2 == 140 and boxes_cf[0].y2 == 140

    raw_cl = np.array([[
        [70.0, 80.0, 100.0, 100.0, 0.85],
        [230.0, 230.0, 60.0, 60.0, 0.20],
        [400.0, 400.0, 40.0, 40.0, 0.10],
        [450.0, 450.0, 40.0, 40.0, 0.05],
        [500.0, 500.0, 40.0, 40.0, 0.05],
        [550.0, 550.0, 40.0, 40.0, 0.05],
    ]], dtype=np.float32)
    boxes_cl = detect_yolo_boxes(_FakeYoloSession(raw_cl), image, conf_threshold=0.5)
    assert len(boxes_cl) == 1
    assert (boxes_cl[0].x1, boxes_cl[0].y1, boxes_cl[0].x2, boxes_cl[0].y2) == (20, 30, 120, 130)


def test_edge_text_and_watermark_masks_filter_central_and_oversized_regions() -> None:
    raw = np.zeros((1000, 1000), dtype=np.uint8)
    raw[20:60, 20:160] = 255
    raw[460:520, 440:560] = 255
    raw[0:300, 300:950] = 255
    filtered = filter_and_unclip_edge_mask(raw)
    assert filtered[40, 80] == 255
    assert filtered[490, 500] == 0
    assert filtered[150, 600] == 0

    img = Image.new("RGB", (640, 640), (30, 40, 50))
    ocr_mask = detect_edge_text_mask(_FakeOcrSession((10, 10, 60, 35)), img)
    assert ocr_mask[20, 30] == 255
    assert ocr_mask[320, 320] == 0

    wm_raw = np.array([[
        [45.0, 320.0],
        [30.0, 320.0],
        [70.0, 80.0],
        [40.0, 80.0],
        [0.85, 0.95],
    ]], dtype=np.float32)
    wm_mask = detect_edge_watermark_mask(_FakeYoloSession(wm_raw), img)
    assert wm_mask[30, 45] == 255
    assert wm_mask[320, 320] == 0


def test_lama_inpaint_handles_dual_input_and_four_channel_models() -> None:
    base = np.full((600, 800, 3), (20, 40, 60), dtype=np.uint8)
    image = Image.fromarray(base, mode="RGB")
    mask = np.zeros((600, 800), dtype=np.uint8)
    mask[20:80, 30:130] = 255

    dual_out = np.asarray(inpaint_masked_regions(_FakeLamaDualSession((1.0, 0.0, 0.0)), image, mask))
    assert tuple(int(c) for c in dual_out[50, 80]) == (255, 0, 0)
    assert tuple(int(c) for c in dual_out[400, 600]) == (20, 40, 60)

    concat_out = np.asarray(inpaint_masked_regions(_FakeLamaConcatSession((0.0, 255.0, 0.0)), image, mask))
    assert tuple(int(c) for c in concat_out[50, 80]) == (0, 255, 0)
    assert tuple(int(c) for c in concat_out[400, 600]) == (20, 40, 60)


def test_logo_clean_pass_composites_masks_swaps_source_extension_and_strips_tags(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "wuwa"
    dataset_dir.mkdir()
    src_path = dataset_dir / "danbooru_1.png"
    Image.new("RGB", (256, 256), (50, 80, 120)).save(src_path)
    (dataset_dir / METADATA_FILE).write_text(json.dumps({
        "site": "danbooru", "id": 1, "file": "danbooru_1.png",
        "width": 256, "height": 256,
        "tags": {"general": ["1girl", "logo", "copyright_notice", "outdoors"]},
    }) + "\n", encoding="utf-8")

    raw_logo_mask = np.zeros((256, 256), dtype=np.uint8)
    raw_logo_mask[10:40, 10:70] = 255
    raw_mask_file = dataset_dir / RAW_LOGO_MASKS_DIR / "danbooru_1.png"
    raw_mask_file.parent.mkdir(parents=True)
    Image.fromarray(raw_logo_mask, mode="L").save(raw_mask_file)

    clean_file = dataset_dir / CLEAN_IMAGES_DIR / "danbooru_1.webp"
    clean_file.parent.mkdir(parents=True)
    Image.new("RGB", (256, 256), (90, 110, 130)).save(clean_file, "WEBP", quality=95)

    LogoCleanCache({
        "danbooru_1": {
            "sig": file_signature(src_path),
            "has_logo": True,
            "mask_file": "danbooru_1.png",
            "clean_file": "danbooru_1.webp",
        },
    }).save(dataset_dir)

    base_mask_dir = dataset_dir / ".masks" / "w25"
    base_mask_dir.mkdir(parents=True)
    base_mask = np.full((256, 256), 255, dtype=np.uint8)
    base_mask[:, 200:] = 64
    base_mask_path = base_mask_dir / "danbooru_1.png"
    Image.fromarray(base_mask, mode="L").save(base_mask_path)

    records = available_records(dataset_dir)
    initial = replace(
        DatasetState.from_records(
            dataset_dir, records, Curation(), SelectOptions(dedup=False, logo_clean=LOGO_CLEAN_INPAINT_AND_MASK),
        ),
        mask_paths={"danbooru_1": base_mask_path},
    )
    after = LogoCleanPass(mode=LOGO_CLEAN_INPAINT_AND_MASK).run(initial)
    assert after.cleaned_image_paths["danbooru_1"] == clean_file
    assert "logo" not in after.records[0].all_tags
    assert "copyright_notice" not in after.records[0].all_tags
    assert "outdoors" in after.records[0].all_tags

    composite = np.asarray(Image.open(after.mask_paths["danbooru_1"]), dtype=np.uint8)
    assert composite[25, 40] == 0
    assert composite[128, 128] == 255
    assert composite[128, 220] == 64

    solo_mask = build_logo_loss_mask(raw_mask_file, dataset_dir / RAW_LOGO_MASKS_DIR / "solo_loss.png")
    assert int(np.asarray(Image.open(solo_mask), dtype=np.uint8)[25, 40]) == 0

    view_dir = tmp_path / "view"
    view_dir.mkdir()
    (view_dir / "danbooru_1.png").write_bytes(b"stale")
    mask_only_state = DatasetState.from_records(
        dataset_dir, records, Curation(), SelectOptions(dedup=False, logo_clean=LOGO_CLEAN_INPAINT_AND_MASK),
    )
    final, traces = trace_passes(
        mask_only_state,
        (
            LogoCleanPass(mode=LOGO_CLEAN_INPAINT_AND_MASK),
            *anima_compile_passes(AnimaCaptionOptions(), view_dir=view_dir),
        ),
    )
    assert final.view_summary is not None
    assert (view_dir / "danbooru_1.webp").is_file()
    assert not (view_dir / "danbooru_1.png").exists()
    assert (view_dir / MASKS_DIR / "danbooru_1.png").is_file()

    buckets = BucketPlan(aspect_ratios=(1.0,), images=(2,), batch_size=2, dropped=0, mean_crop=0.0)
    toml_100 = dataset_config(
        view_dir, TrainSettings(dataset=DatasetSettings(white_bg_loss_weight=1.0)), buckets,
    )
    assert f'mask_path = "{(view_dir / MASKS_DIR).as_posix()}"' in toml_100

    logo_trace = _format_pass_trace_for_key(traces[0], "danbooru_1")
    assert logo_trace is not None and "logo_inpainted" in logo_trace and "logo_mask=on" in logo_trace

    after_mask_mode = LogoCleanPass(mode=LOGO_CLEAN_MASK).run(
        DatasetState.from_records(dataset_dir, records, Curation(), SelectOptions(dedup=False, logo_clean=LOGO_CLEAN_MASK)),
    )
    assert after_mask_mode.cleaned_image_paths == {}
    assert "danbooru_1" in after_mask_mode.mask_paths


def test_plan_subject_crops_extracts_non_overlapping_portraits_and_skips_tiny_heads() -> None:
    persons = [
        DetectionBox(200, 120, 760, 1080, 0.95),
        DetectionBox(1320, 140, 1860, 1080, 0.92),
    ]
    heads = [
        DetectionBox(410, 160, 560, 320, 0.96),
        DetectionBox(1510, 180, 1660, 340, 0.94),
        DetectionBox(950, 200, 990, 240, 0.80),
    ]
    crops = plan_subject_crops(2048, 1080, persons, heads, min_size=768, max_crops=2)
    assert len(crops) == 2
    for item in crops:
        x1, y1, x2, y2 = item.box
        assert 0 <= x1 < x2 <= 2048
        assert 0 <= y1 < y2 <= 1080
        assert (x2 - x1) * (y2 - y1) >= 768 * 768
        assert min(x2 - x1, y2 - y1) >= round(768 * 0.75)
        assert item.person_count == 1
    assert crops[0].box[2] <= crops[1].box[0] or crops[1].box[2] <= crops[0].box[0]


def test_subject_crop_pass_spawns_children_handles_characters_masks_and_view_materialization(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "wide"
    dataset_dir.mkdir()
    img1_path = dataset_dir / "danbooru_1.png"
    img2_path = dataset_dir / "danbooru_2.png"
    Image.new("RGB", (1920, 1080), (40, 90, 150)).save(img1_path)
    Image.new("RGB", (1920, 1080), (150, 80, 40)).save(img2_path)
    with (dataset_dir / METADATA_FILE).open("w", encoding="utf-8") as metadata:
        metadata.write(json.dumps({
            "site": "danbooru", "id": 1, "file": "danbooru_1.png",
            "width": 1920, "height": 1080,
            "tags": {
                "general": ["1girl", "outdoors", "logo"],
                "character": ["carlotta_(wuthering_waves)"],
            },
        }) + "\n")
        metadata.write(json.dumps({
            "site": "danbooru", "id": 2, "file": "danbooru_2.png",
            "width": 1920, "height": 1080,
            "tags": {
                "general": ["2girls", "scenery"],
                "character": ["carlotta_(wuthering_waves)", "camellya_(wuthering_waves)"],
            },
        }) + "\n")

    CropCache({
        "danbooru_1": {
            "sig": _crop_cache_signature(img1_path, 768, 2),
            "crops": [{
                "box": [100, 0, 900, 1080],
                "person_count": 1,
                "tags": {"1girl": 0.98, "upper_body": 0.91, "smile": 0.85, "logo": 0.95},
                "aesthetic_score": 0.86,
            }],
        },
        "danbooru_2": {
            "sig": _crop_cache_signature(img2_path, 768, 2),
            "crops": [
                {
                    "box": [0, 0, 800, 1080],
                    "person_count": 1,
                    "tags": {"1girl": 0.97, "blue_hair": 0.82},
                    "aesthetic_score": 0.80,
                },
                {
                    "box": [1120, 0, 1920, 1080],
                    "person_count": 1,
                    "tags": {"1girl": 0.96, "white_hair": 0.88},
                    "aesthetic_score": 0.78,
                },
            ],
        },
    }).save(dataset_dir)

    parent_mask = np.full((1080, 1920), 255, dtype=np.uint8)
    parent_mask[0:100, 100:260] = 0
    parent_mask_path = dataset_dir / ".logo_masks" / "danbooru_1.loss.png"
    parent_mask_path.parent.mkdir(parents=True)
    Image.fromarray(parent_mask, mode="L").save(parent_mask_path)

    records = available_records(dataset_dir)
    select_opts = SelectOptions(
        dedup=False,
        actions=("remove-tag logo",),
        subject_crop=True,
        subject_crop_min_aspect=1.5,
        subject_crop_min_size=768,
        subject_crop_max_per_image=2,
        subject_crop_keep_original=True,
    )
    caption_opts = AnimaCaptionOptions(
        include_rating=False,
        include_year=False,
        include_artist=False,
        include_quality=True,
        shuffle_characters=True,
    )
    initial = replace(
        DatasetState.from_records(dataset_dir, records, Curation(), select_opts),
        mask_paths={"danbooru_1": parent_mask_path},
    )
    view_dir = tmp_path / "view"
    passes = (
        *anima_curation_passes(select_opts, caption_opts, curation=Curation(), raw_records=records),
        *anima_compile_passes(caption_opts, view_dir=view_dir),
    )
    final, traces = trace_passes(initial, passes)

    kept_by_key = {record.key: record for record in final.kept_records}
    assert sorted(kept_by_key) == [
        "danbooru_1", "danbooru_1_c0", "danbooru_2", "danbooru_2_c0", "danbooru_2_c1",
    ]
    assert kept_by_key["danbooru_1_c0"].tags.get("character") == ["carlotta_(wuthering_waves)"]
    assert "character" not in kept_by_key["danbooru_2_c0"].tags
    assert "character" not in kept_by_key["danbooru_2_c1"].tags
    assert "logo" not in kept_by_key["danbooru_1_c0"].all_tags
    assert "upper_body" in kept_by_key["danbooru_1_c0"].all_tags
    assert record_aspect_ratio(dataset_dir, kept_by_key["danbooru_1_c0"]) == pytest.approx(800 / 1080)
    assert (view_dir / "danbooru_1_c0.png").is_file()
    with Image.open(view_dir / "danbooru_1_c0.png") as crop_img:
        assert crop_img.size == (800, 1080)
    assert (view_dir / MASKS_DIR / "danbooru_1_c0.png").is_file()
    with Image.open(view_dir / MASKS_DIR / "danbooru_1_c0.png") as crop_mask:
        assert crop_mask.size == (800, 1080)
        assert int(np.asarray(crop_mask, dtype=np.uint8)[20, 20]) == 0

    crop_step = next(step for step in traces if step.name == "subject_crop")
    crop_trace = _format_pass_trace_for_key(crop_step, "danbooru_1_c0")
    assert crop_trace is not None and "cropped(800x1080)" in crop_trace

    no_orig_state = SubjectCropPass(keep_original=False).run(
        DatasetState.from_records(dataset_dir, records, Curation(), select_opts),
    )
    assert [record.key for record in no_orig_state.kept_records] == [
        "danbooru_1_c0", "danbooru_2_c0", "danbooru_2_c1",
    ]


def test_onnx_session_prefers_cuda_and_unloads_on_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from loralake.preprocess.passes import onnx_runtime

    providers_with_cuda = _preferred_providers((CUDA_PROVIDER, CPU_PROVIDER))
    assert isinstance(providers_with_cuda[0], tuple) and providers_with_cuda[0][0] == CUDA_PROVIDER
    assert providers_with_cuda[1] == CPU_PROVIDER
    assert _preferred_providers((CPU_PROVIDER,)) == [CPU_PROVIDER]

    class _RawStub:
        def get_inputs(self) -> tuple[OnnxTensorMeta, ...]:
            return (OnnxTensorMeta("x", (1, 3, 4, 4)),)

        def get_outputs(self) -> tuple[OnnxTensorMeta, ...]:
            return (OnnxTensorMeta("y", (1, 3, 4, 4)),)

        def get_providers(self) -> tuple[str, ...]:
            return (CUDA_PROVIDER, CPU_PROVIDER)

        def run(
            self,
            output_names: object,
            input_feed: Mapping[str, npt.NDArray[np.float32]],
        ) -> list[npt.NDArray[np.float32]]:
            del output_names
            return [input_feed["x"]]

    typed = _TypedOnnxSession(_RawStub())
    monkeypatch.setattr(onnx_runtime, "open_onnx_session", lambda _path: typed)

    with onnx_session(tmp_path / "m.onnx") as active:
        out = active.run({"x": np.zeros((1, 3, 4, 4), dtype=np.float32)})
        assert len(out) == 1

    with pytest.raises(OnnxRuntimeError, match="already been closed"):
        typed.run({"x": np.zeros((1, 3, 4, 4), dtype=np.float32)})


def test_plan_logo_crop_funnel_respects_threshold_head_and_person_protection() -> None:
    mask = np.zeros((1000, 1000), dtype=np.uint8)
    mask[10:50, 10:110] = 255

    unconstrained = plan_logo_crop(mask, max_crop_loss=0.15)
    assert unconstrained.crop_box == (0, 54, 1000, 1000)
    assert not unconstrained.has_remaining_artifacts
    assert unconstrained.area_loss == pytest.approx(0.054)

    disabled = plan_logo_crop(mask, max_crop_loss=0.0)
    assert disabled.crop_box is None
    assert disabled.has_remaining_artifacts

    head_near_top = [DetectionBox(400, 20, 560, 180, 0.95)]
    guarded_by_head = plan_logo_crop(mask, heads=head_near_top, max_crop_loss=0.15)
    assert guarded_by_head.crop_box == (114, 0, 1000, 1000)
    assert not guarded_by_head.has_remaining_artifacts

    head_blocking_both = [
        DetectionBox(400, 20, 560, 180, 0.95),
        DetectionBox(80, 400, 240, 560, 0.95),
    ]
    blocked_all = plan_logo_crop(mask, heads=head_blocking_both, max_crop_loss=0.15)
    assert blocked_all.crop_box is None
    assert blocked_all.has_remaining_artifacts

    person_at_top = [DetectionBox(300, 0, 700, 400, 0.92)]
    guarded_by_person = plan_logo_crop(mask, persons=person_at_top, max_crop_loss=0.15)
    assert guarded_by_person.crop_box == (114, 0, 1000, 1000)

    hybrid_mask = np.zeros((1000, 1000), dtype=np.uint8)
    hybrid_mask[945:990, 350:650] = 255
    hybrid_mask[10:220, 10:250] = 255
    hybrid = plan_logo_crop(hybrid_mask, max_crop_loss=0.15)
    assert hybrid.crop_box == (0, 0, 1000, 941)
    assert hybrid.has_remaining_artifacts
    assert hybrid.remaining_mask.shape == (941, 1000)
    assert int(hybrid.remaining_mask[100, 100]) == 255
    assert int(hybrid.remaining_mask[930, 500]) == 0


def test_logo_clean_pass_crop_funnel_pure_crop_hybrid_inpaint_and_subject_crop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from loralake.preprocess.passes import logo_clean as logo_clean_module

    dataset_dir = tmp_path / "funnel"
    dataset_dir.mkdir()
    cache_dir = tmp_path / "models"

    pure_path = dataset_dir / "danbooru_1.png"
    hybrid_path = dataset_dir / "danbooru_2.png"
    Image.new("RGB", (1000, 500), (40, 80, 120)).save(pure_path)
    Image.new("RGB", (600, 600), (50, 70, 90)).save(hybrid_path)
    with (dataset_dir / METADATA_FILE).open("w", encoding="utf-8") as metadata:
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

    raw_pure = np.zeros((500, 1000), dtype=np.uint8)
    raw_pure[460:495, 700:980] = 255
    raw_hybrid = np.zeros((600, 600), dtype=np.uint8)
    raw_hybrid[565:595, 200:400] = 255
    raw_hybrid[10:150, 10:160] = 255

    raw_dir = dataset_dir / RAW_LOGO_MASKS_DIR
    raw_dir.mkdir(parents=True)
    Image.fromarray(raw_pure, mode="L").save(raw_dir / "danbooru_1.png")
    Image.fromarray(raw_hybrid, mode="L").save(raw_dir / "danbooru_2.png")

    LogoCleanCache({
        "danbooru_1": {
            "sig": file_signature(pure_path),
            "has_logo": True,
            "mask_file": "danbooru_1.png",
            "clean_file": None,
            "heads": [],
            "persons": [],
        },
        "danbooru_2": {
            "sig": file_signature(hybrid_path),
            "has_logo": True,
            "mask_file": "danbooru_2.png",
            "clean_file": None,
            "heads": [],
            "persons": [],
        },
    }).save(dataset_dir)

    wb_dir = dataset_dir / ".white_bg_masks"
    wb_dir.mkdir(parents=True)
    wb_mask = np.full((250, 500), 255, dtype=np.uint8)
    wb_mask[10:100, 10:100] = 64
    wb_mask_path = wb_dir / "danbooru_1.w025.png"
    Image.fromarray(wb_mask, mode="L").save(wb_mask_path)

    lama_calls: list[tuple[int, int]] = []

    class _RecordingLamaSession(_FakeLamaDualSession):
        def run(self, feeds: Mapping[str, npt.NDArray[np.float32]]) -> list[npt.NDArray[np.float32]]:
            lama_calls.append((int(feeds["image"].shape[3]), int(feeds["image"].shape[2])))
            return super().run(feeds)

    @contextmanager
    def _fake_onnx_session(path: Path) -> Iterator[_RecordingLamaSession]:
        assert path.name == "lama-manga.onnx"
        yield _RecordingLamaSession((1.0, 0.0, 0.0))

    monkeypatch.setattr(logo_clean_module, "onnx_session", _fake_onnx_session)

    records = available_records(dataset_dir)
    CropCache({
        "danbooru_1": {
            "sig": _crop_cache_signature(pure_path, 300, 1, (0, 0, 1000, 456)),
            "crops": [{
                "box": [100, 0, 450, 456],
                "person_count": 1,
                "tags": {"1girl": 0.99, "smile": 0.9},
                "aesthetic_score": None,
            }],
        },
    }).save(dataset_dir)

    select_opts = SelectOptions(
        dedup=False,
        logo_clean=LOGO_CLEAN_INPAINT_AND_MASK,
        logo_clean_max_crop_loss=0.15,
        subject_crop=True,
        subject_crop_min_aspect=1.5,
        subject_crop_min_size=300,
        subject_crop_max_per_image=1,
        subject_crop_keep_original=True,
    )
    view_dir = tmp_path / "view"
    initial = replace(
        DatasetState.from_records(dataset_dir, records, Curation(), select_opts),
        mask_paths={"danbooru_1": wb_mask_path},
    )
    passes: tuple[DatasetPass, ...] = (
        LogoCleanPass(mode=LOGO_CLEAN_INPAINT_AND_MASK, max_crop_loss=0.15),
        SubjectCropPass(min_aspect=1.5, min_size=300, max_per_image=1, keep_original=True),
        *anima_compile_passes(AnimaCaptionOptions(), view_dir=view_dir),
    )
    final, traces = trace_passes(initial, passes, PassRuntime(cache_dir=cache_dir, compute_missing=True))

    assert len(lama_calls) == 1
    assert "danbooru_1" not in final.cleaned_image_paths
    assert "danbooru_1" not in final.logo_mask_paths
    assert "danbooru_2" in final.cleaned_image_paths
    assert "danbooru_2" in final.logo_mask_paths

    by_key = {record.key: record for record in final.kept_records}
    assert by_key["danbooru_1"].crop_box == (0, 0, 1000, 456)
    assert by_key["danbooru_1"].is_crop is False
    assert record_aspect_ratio(dataset_dir, by_key["danbooru_1"]) == pytest.approx(1000 / 456)
    assert "logo" not in by_key["danbooru_1"].all_tags

    assert by_key["danbooru_1_c0"].is_crop is True
    assert by_key["danbooru_1_c0"].crop_box == (100, 0, 450, 456)

    assert by_key["danbooru_2"].crop_box == (0, 0, 600, 561)
    assert "watermark" not in by_key["danbooru_2"].all_tags

    with Image.open(view_dir / "danbooru_1.png") as pure_out:
        assert pure_out.size == (1000, 456)
    with Image.open(view_dir / MASKS_DIR / "danbooru_1.png") as pure_wb_out:
        assert pure_wb_out.size == (500, 228)
        assert int(np.asarray(pure_wb_out, dtype=np.uint8)[50, 50]) == 64

    with Image.open(view_dir / "danbooru_1_c0.png") as child_out:
        assert child_out.size == (350, 456)

    with Image.open(view_dir / "danbooru_2.webp") as hybrid_out:
        assert hybrid_out.size == (600, 561)
        hybrid_pixels = np.asarray(hybrid_out, dtype=np.uint8)
        assert int(hybrid_pixels[80, 80, 0]) > 200
        assert int(hybrid_pixels[400, 400, 0]) < 80
    with Image.open(view_dir / MASKS_DIR / "danbooru_2.png") as hybrid_mask_out:
        assert hybrid_mask_out.size == (600, 561)
        assert int(np.asarray(hybrid_mask_out, dtype=np.uint8)[80, 80]) == 0
        assert int(np.asarray(hybrid_mask_out, dtype=np.uint8)[400, 400]) == 255

    pure_trace = _format_pass_trace_for_key(traces[0], "danbooru_1")
    assert pure_trace is not None and "logo_cropped(1000x456)" in pure_trace and "logo_inpainted" not in pure_trace
    hybrid_trace = _format_pass_trace_for_key(traces[0], "danbooru_2")
    assert hybrid_trace is not None and "logo_cropped(600x561)" in hybrid_trace and "logo_inpainted" in hybrid_trace

    uncropped_state = DatasetState.from_records(
        dataset_dir,
        records,
        Curation(),
        SelectOptions(dedup=False, logo_clean=LOGO_CLEAN_MASK, logo_clean_max_crop_loss=0.0),
    )
    uncropped_final, _ = trace_passes(
        uncropped_state,
        (
            LogoCleanPass(mode=LOGO_CLEAN_MASK, max_crop_loss=0.0),
            *anima_compile_passes(AnimaCaptionOptions(), view_dir=view_dir),
        ),
    )
    assert uncropped_final.records[0].crop_box is None
    with Image.open(view_dir / "danbooru_1.png") as full_out:
        assert full_out.size == (1000, 500)
