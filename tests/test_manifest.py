import json
from dataclasses import replace
from pathlib import Path

import pytest

from loralake.manifest import ManifestError, read_manifest, write_manifest
from loralake.presets import Preset
from loralake.train.buckets import BucketPlan
from loralake.train.layout import RunLayout
from loralake.train.models import AnimaModels

BUCKETS = BucketPlan(aspect_ratios=(0.7, 1.4), images=(10, 6), batch_size=4, dropped=4, mean_crop=0.02)
MODELS = AnimaModels(Path("/models/anima-base.safetensors"), Path("/models/qwen.safetensors"),
                     Path("/models/vae.safetensors"))


def _written(tmp_path: Path, preset: Preset) -> RunLayout:
    layout = RunLayout(tmp_path)
    write_manifest(layout, Path("/datasets/miku"), 16, preset, BUCKETS, MODELS)
    return layout


def _rewritten(layout: RunLayout, **changes: object) -> None:
    manifest = json.loads(layout.manifest.read_text(encoding="utf-8"))
    layout.manifest.write_text(json.dumps({**manifest, **changes}), encoding="utf-8")


def test_a_run_is_read_back_with_the_settings_it_was_started_with(tmp_path: Path) -> None:
    preset = Preset(source=Path("/presets/default.yaml"))
    preset = replace(preset, select=replace(preset.select, exclude_images=frozenset({"lowres"})),
                     caption=replace(preset.caption, trigger="mychar"),
                     train=replace(preset.train, rank=8, sample_prompts=("1girl, solo",), sample_seeds=(1, 2, 3, 4)))
    recorded = read_manifest(_written(tmp_path, preset))
    assert recorded.preset == preset
    assert (recorded.dataset, recorded.images, recorded.dit_name) == (
        Path("/datasets/miku"), 16, "anima-base.safetensors")
    assert recorded.same_buckets(BUCKETS)
    assert not recorded.same_buckets(replace(BUCKETS, images=(10, 7)))


def test_a_run_without_dedup_stays_without_dedup(tmp_path: Path) -> None:
    preset = Preset()
    recorded = read_manifest(_written(tmp_path, replace(preset, select=replace(preset.select, dedup=False))))
    assert not recorded.preset.select.dedup


def test_runs_started_before_missing_tags_were_added_stay_without_them(tmp_path: Path) -> None:
    layout = _written(tmp_path, Preset())
    assert read_manifest(layout).preset.select.add_missing_tags
    manifest = json.loads(layout.manifest.read_text(encoding="utf-8"))
    del manifest["add_missing_tags"]
    layout.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    assert not read_manifest(layout).preset.select.add_missing_tags


def test_runs_started_before_training_by_steps_keep_their_length(tmp_path: Path) -> None:
    layout = _written(tmp_path, Preset())
    settings = json.loads(layout.manifest.read_text(encoding="utf-8"))["settings"]
    del settings["steps"], settings["save_every_steps"]
    _rewritten(layout, dedup=True,
               settings={**settings, "epochs": 10, "save_every_epochs": 2, "checkpoint_every_minutes": 30})
    recorded = read_manifest(layout)
    assert BUCKETS.steps_per_epoch == 3
    assert (recorded.preset.train.steps, recorded.preset.train.save_every_steps) == (30, 6)
    assert recorded.preset.select.dedup


@pytest.mark.parametrize("damage", [{"settings": {"rank": "big"}}, {"dedup": "yes"}, {"models": {}}])
def test_an_unreadable_manifest_names_the_file(tmp_path: Path, damage: dict[str, object]) -> None:
    layout = _written(tmp_path, Preset())
    _rewritten(layout, **damage)
    with pytest.raises(ManifestError, match="run.json"):
        read_manifest(layout)


def test_a_missing_manifest_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ManifestError):
        read_manifest(RunLayout(tmp_path))
