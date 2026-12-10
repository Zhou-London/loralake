import json
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from loralake.commands.preprocess import _format_pass_trace_for_key
from loralake.core.buckets import BucketPlan
from loralake.core.dataset import METADATA_FILE, Record, available_records
from loralake.core.images import file_has_white_border
from loralake.preprocess.fingerprint import file_signature
from loralake.preprocess.passes import (
    ActionPass,
    AestheticPass,
    AnchorProtectionPass,
    MaterializeViewPass,
    TaggerPass,
    WhiteBackgroundPass,
)
from loralake.preprocess.passes.action import parse_action
from loralake.preprocess.passes.aesthetic import AestheticScores
from loralake.preprocess.passes.materialize import MASKS_DIR, PREFIXES_FILE, PROTECTED_FILE
from loralake.preprocess.passes.tagger import TagPredictions
from loralake.preprocess.passes.white_background import (
    WhiteBackgroundCache,
    mask_dir_name_for_weight,
)
from loralake.preprocess.pipeline import (
    DatasetState,
    ExclusionReason,
    PassRuntime,
    run_passes,
    trace_passes,
)
from loralake.preprocess.state import Curation, SelectOptions
from loralake.preprocess.strategies.anima import (
    AnimaCaptionOptions,
    AnimaCaptionPass,
    anima_compile_passes,
    anima_curation_passes,
    compile_anima_record,
    materialize_anima_view,
)
from loralake.train.settings import DatasetSettings, SettingsError, TrainSettings, check_settings, dataset_config


def _record(**tags: list[str]) -> Record:
    return Record("danbooru", 1, "danbooru_1.png", rating="general", created_at="2025-05-01",
                  width=1024, height=1024, tags=tags)


def test_anima_passes_compose_end_to_end_with_trace_and_mask_support(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "demo"
    dataset_dir.mkdir()
    cutout = np.zeros((64, 64, 4), dtype=np.uint8)
    cutout[16:48, 16:48] = (120, 80, 200, 255)
    image_path = dataset_dir / "danbooru_1.webp"
    Image.fromarray(cutout, mode="RGBA").save(image_path, "WEBP", quality=95)
    (dataset_dir / METADATA_FILE).write_text(json.dumps({
        "site": "danbooru",
        "id": 1,
        "file": "danbooru_1.webp",
        "rating": "general",
        "created_at": "2025-05-01",
        "width": 64,
        "height": 64,
        "tags": {
            "general": ["1girl", "upper_body", "long_hair", "(o)_(o)", "absurdres"],
            "character": ["elaina_(majo_no_tabitabi)"],
            "artist": ["azuuru"],
        },
    }) + "\n", encoding="utf-8")

    TagPredictions({"danbooru_1": {"sig": file_signature(image_path), "tags": {"smile": 0.91}}}).save(dataset_dir)
    AestheticScores({"danbooru_1": {"sig": file_signature(image_path), "score": 0.85}}).save(dataset_dir)

    mask_src = tmp_path / "custom_mask.png"
    Image.new("L", (64, 64), 255).save(mask_src)

    @dataclass(frozen=True)
    class AttachMaskPass:
        name: str = "attach_mask"

        def run(self, state: DatasetState, runtime: PassRuntime = PassRuntime()) -> DatasetState:
            del runtime
            return replace(
                state,
                compiled={key: replace(sample, mask_path=mask_src) for key, sample in state.compiled.items()},
            )

    select_options = SelectOptions(actions=("remove-tag absurdres",), dedup=False)
    caption_options = AnimaCaptionOptions(
        trigger="my_trigger_v1",
        include_quality=True,
        quality_tags=("very aesthetic, masterpiece, best quality", "aesthetic", "displeasing", "very displeasing"),
    )
    view_dir = tmp_path / "view"
    records = available_records(dataset_dir)
    initial = DatasetState.from_records(dataset_dir, records, Curation(), select_options)
    passes = (
        *anima_curation_passes(select_options, caption_options, curation=Curation(), raw_records=records),
        *anima_compile_passes(caption_options),
        AttachMaskPass(),
        MaterializeViewPass(view_dir),
    )
    final, traces = trace_passes(initial, passes)

    sample = final.compiled["danbooru_1"]
    assert sample.fixed[0] == "my_trigger_v1"
    assert "very aesthetic" in sample.fixed
    assert "elaina (majo no tabitabi)" in sample.fixed
    assert "@azuuru" in sample.fixed
    assert "smile" in sample.shufflable
    assert "simple background" in sample.shufflable
    assert "white background" in sample.shufflable
    assert "(o)_(o)" in sample.shufflable
    assert "absurdres" not in sample.shufflable
    assert set(sample.protected_tags) == {"upper body", "simple background", "white background"}

    assert (view_dir / "danbooru_1.txt").read_text(encoding="utf-8") == sample.caption_text
    assert json.loads((view_dir / PREFIXES_FILE).read_text(encoding="utf-8")) == {sample.caption_text: sample.prefix_count}
    assert set(json.loads((view_dir / PROTECTED_FILE).read_text(encoding="utf-8"))[sample.caption_text]) == {
        "upper body", "simple background", "white background",
    }
    assert (view_dir / MASKS_DIR / "danbooru_1.png").is_file()

    formatted = [line for step in traces if (line := _format_pass_trace_for_key(step, "danbooru_1")) is not None]
    assert any("[tagger]" in line and "+smile" in line for line in formatted)
    assert any("[white_background]" in line and "+white_background" in line for line in formatted)
    assert any("[aesthetic]" in line and "very aesthetic" in line for line in formatted)
    assert any("[act:remove-tag absurdres]" in line and "-absurdres" in line for line in formatted)
    assert any("[anchor_protection]" in line and "upper body" in line for line in formatted)


def test_passes_are_independently_pluggable_on_dataset_state(tmp_path: Path) -> None:
    record = _record(general=["1girl", "transparent_background", "smile", "smile"])
    sample = compile_anima_record(
        record,
        AnimaCaptionOptions(include_rating=False, include_year=False, include_artist=False),
        blocked_tags=frozenset({"white_background"}),
        has_transparent_background=True,
    )
    assert sample.fixed == ("1girl",)
    assert sample.shufflable == ("smile", "simple background")
    assert sample.protected_tags == ("simple background",)

    initial = DatasetState.from_records(
        tmp_path,
        [record],
        Curation(),
        SelectOptions(dedup=False, add_missing_tags=False),
    )
    without_anchors = run_passes(initial, (AnimaCaptionPass(AnimaCaptionOptions()),))
    assert without_anchors.compiled["danbooru_1"].protected_tags == ()
    with_anchors = run_passes(without_anchors, (AnchorProtectionPass(),))
    assert with_anchors.compiled["danbooru_1"].protected_tags == ("simple background", "white background")

    action_pass = ActionPass(parse_action("exclude --tag-any lowres"))
    assert [p.name for p in (TaggerPass(), WhiteBackgroundPass(), AestheticPass(), action_pass)] == [
        "tagger", "white_background", "aesthetic", "act:exclude --tag-any lowres",
    ]


def test_action_pass_reports_structured_excluded_and_missing_reasons(tmp_path: Path) -> None:
    record = Record("danbooru", 2, "danbooru_2.png", width=256, height=256,
                    tags={"general": ["1girl", "bad_hands"]})
    initial = DatasetState.from_records(tmp_path, [record], Curation(), SelectOptions(dedup=False))
    after = run_passes(initial, (
        ActionPass(parse_action("exclude --tag-any bad_*")),
        ActionPass(parse_action("exclude --smaller-than 512")),
        ActionPass(parse_action("exclude --missing-tag solo,1girl")),
    ))
    reasons = after.excluded_reasons["danbooru_2"]
    assert reasons == frozenset({
        ExclusionReason("exclude --tag-any bad_*", "bad_hands"),
        ExclusionReason("exclude --smaller-than 512", "<512px"),
        ExclusionReason("exclude --missing-tag solo,1girl", "missing solo"),
    })
    assert after.excluded_keys == frozenset({"danbooru_2"})


def test_white_background_pass_gates_segmentation_verifies_purity_and_emits_soft_masks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wb_model = pytest.importorskip("loralake.preprocess.passes.white_background_model")
    dataset_dir = tmp_path / "wb"
    dataset_dir.mkdir()

    rgba = np.zeros((128, 128, 4), dtype=np.uint8)
    rgba[32:96, 32:96] = (180, 90, 120, 255)
    Image.fromarray(rgba, mode="RGBA").save(dataset_dir / "danbooru_1.png")

    white_jpg = np.full((128, 128, 3), 255, dtype=np.uint8)
    white_jpg[32:96, 32:96] = (200, 140, 180)
    white_jpg[32:56, 40:88] = (252, 252, 252)
    Image.fromarray(white_jpg, mode="RGB").save(dataset_dir / "danbooru_2.jpg", quality=95)
    assert file_has_white_border(dataset_dir / "danbooru_2.jpg")

    scene = np.full((128, 128, 3), (40, 110, 180), dtype=np.uint8)
    Image.fromarray(scene, mode="RGB").save(dataset_dir / "danbooru_3.jpg", quality=95)
    assert not file_has_white_border(dataset_dir / "danbooru_3.jpg")

    framed = np.full((128, 128, 3), (30, 120, 70), dtype=np.uint8)
    framed[:4, :, :] = 255
    framed[-4:, :, :] = 255
    framed[:, :4, :] = 255
    framed[:, -4:, :] = 255
    Image.fromarray(framed, mode="RGB").save(dataset_dir / "danbooru_4.jpg", quality=95)
    assert file_has_white_border(dataset_dir / "danbooru_4.jpg")

    with (dataset_dir / METADATA_FILE).open("w", encoding="utf-8") as metadata:
        for post_id, file_name in (
            (1, "danbooru_1.png"),
            (2, "danbooru_2.jpg"),
            (3, "danbooru_3.jpg"),
            (4, "danbooru_4.jpg"),
        ):
            metadata.write(json.dumps({
                "site": "danbooru", "id": post_id, "file": file_name,
                "width": 128, "height": 128, "tags": {"general": ["1girl"]},
            }) + "\n")

    segmented_names: list[str] = []

    def fake_foreground_masks(paths: list[Path], weights: Path) -> Iterator[list[npt.NDArray[np.uint8]]]:
        del weights
        segmented_names.extend(path.name for path in paths)
        masks: list[npt.NDArray[np.uint8]] = []
        for _ in paths:
            mask = np.zeros((128, 128), dtype=np.uint8)
            mask[32:96, 32:96] = 255
            masks.append(mask)
        yield masks

    monkeypatch.setattr(wb_model, "foreground_masks", fake_foreground_masks)

    records = available_records(dataset_dir)
    initial = DatasetState.from_records(dataset_dir, records, Curation(), SelectOptions(dedup=False))
    runtime = PassRuntime(cache_dir=tmp_path / "cache", compute_missing=True)
    after = run_passes(initial, (WhiteBackgroundPass(loss_weight=0.25),), runtime)

    assert segmented_names == ["danbooru_2.jpg", "danbooru_4.jpg"]
    assert set(after.mask_paths) == {"danbooru_1", "danbooru_2"}
    assert after.detected_white_bg_keys == frozenset({"danbooru_1", "danbooru_2"})
    assert after.suggested_tags["danbooru_2"] == {"simple_background": 1.0, "white_background": 1.0}
    assert "danbooru_3" not in after.suggested_tags
    assert "danbooru_4" not in after.suggested_tags

    soft_mask = np.asarray(Image.open(after.mask_paths["danbooru_2"]), dtype=np.uint8)
    assert soft_mask[64, 64] == 255
    assert abs(int(soft_mask[2, 2]) - round(255 * 0.25)) <= 1

    segmented_names.clear()
    run_passes(initial, (WhiteBackgroundPass(loss_weight=0.25),), runtime)
    assert segmented_names == []
    assert WhiteBackgroundCache.load(dataset_dir).is_detected_white_background(
        dataset_dir, "danbooru_2", dataset_dir / "danbooru_2.jpg",
    )

    view_dir = tmp_path / "view"
    materialize_anima_view(dataset_dir, after.records, view_dir, AnimaCaptionOptions(), white_bg_loss_weight=0.25)
    masks_025 = view_dir / mask_dir_name_for_weight(0.25)
    assert sorted(p.name for p in masks_025.iterdir()) == ["danbooru_1.png", "danbooru_2.png"]

    buckets = BucketPlan(aspect_ratios=(1.0,), images=(4,), batch_size=2, dropped=0, mean_crop=0.0)
    toml_025 = dataset_config(
        view_dir, TrainSettings(dataset=DatasetSettings(white_bg_loss_weight=0.25)), buckets,
    )
    assert f'mask_path = "{masks_025.as_posix()}"' in toml_025

    materialize_anima_view(dataset_dir, after.records, view_dir, AnimaCaptionOptions(), white_bg_loss_weight=0.4)
    assert not masks_025.exists()
    assert (view_dir / mask_dir_name_for_weight(0.4)).is_dir()

    materialize_anima_view(dataset_dir, after.records, view_dir, AnimaCaptionOptions(), white_bg_loss_weight=1.0)
    assert not (view_dir / mask_dir_name_for_weight(0.4)).exists()
    toml_100 = dataset_config(
        view_dir, TrainSettings(dataset=DatasetSettings(white_bg_loss_weight=1.0)), buckets,
    )
    assert "mask_path" not in toml_100


def test_isnet_dis_architecture_matches_huggingface_weights_and_mask_crop_aligns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib
    import sys

    torch = pytest.importorskip("torch")
    wb_model = pytest.importorskip("loralake.preprocess.passes.white_background_model")

    with torch.device("meta"):
        model = wb_model.ISNetDIS()
    shapes = {name: tuple(param.shape) for name, param in model.state_dict().items()}
    assert len(shapes) == 798
    assert shapes["conv_in.weight"] == (64, 3, 3, 3)
    assert shapes["stage1d.rebnconv1d.conv_s1.weight"] == (64, 32, 3, 3)
    assert shapes["side1.weight"] == (1, 64, 3, 3)

    check_settings(TrainSettings(dataset=DatasetSettings(white_bg_loss_weight=0.25)))
    check_settings(TrainSettings(dataset=DatasetSettings(white_bg_loss_weight=1.0)))
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(SettingsError, match="white_bg_loss_weight"):
            check_settings(TrainSettings(dataset=DatasetSettings(white_bg_loss_weight=bad)))

    diffpipe_dir = Path(__file__).resolve().parents[1] / "third_party" / "diffusion-pipe"
    monkeypatch.syspath_prepend(str(diffpipe_dir))
    monkeypatch.delitem(sys.modules, "utils", raising=False)
    importlib.import_module("utils.common")
    diffpipe_base = importlib.import_module("models.base")

    tall_img = np.zeros((256, 128, 3), dtype=np.uint8)
    tall_img[:64, :, :] = 255
    img_path = tmp_path / "tall.png"
    Image.fromarray(tall_img, mode="RGB").save(img_path)

    compact_mask = np.zeros((128, 64), dtype=np.uint8)
    compact_mask[:32, :] = 255
    mask_path = tmp_path / "tall_mask.png"
    Image.fromarray(compact_mask, mode="L").save(mask_path)

    preprocess_fn = diffpipe_base.PreprocessMediaFile(config={}, support_video=False)
    [(image_tensor, _audio, mask_tensor)] = preprocess_fn((None, str(img_path)), str(mask_path), (128, 128, 1))
    image_white_rows = (image_tensor[0].mean(dim=1) > 0.5).tolist()
    mask_white_rows = (mask_tensor.mean(dim=1) > 0.5).tolist()
    assert image_white_rows == mask_white_rows
    assert sum(mask_white_rows) == 32
