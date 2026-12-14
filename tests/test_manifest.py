import json
from dataclasses import replace
from pathlib import Path

import pytest

from loralake.core.buckets import BucketPlan
from loralake.manifest import ManifestError, read_manifest, write_manifest
from loralake.presets import Preset
from loralake.train.layout import RunLayout
from loralake.train.models import AnimaModels
from loralake.visual.settings import VisualSettings
from loralake.train.settings import AdapterSettings, DatasetSettings, ModelSettings, OptimizerSettings, TrainSettings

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
    preset = replace(preset, select=replace(preset.select, actions=(
                         "exclude --missing-tag solo",
                         "exclude --tag-any lowres",
                     )),
                     caption=replace(preset.caption, trigger="mychar"),
                     train=replace(preset.train, adapter=AdapterSettings(rank=8), sample_prompts=("1girl, solo",),
                                   sample_seeds=(1, 2, 3, 4)))
    recorded = read_manifest(_written(tmp_path, preset))
    assert recorded.preset == preset
    assert (recorded.dataset, recorded.images, recorded.dit_name) == (
        Path("/datasets/miku"), 16, "anima-base.safetensors")
    assert recorded.same_buckets(BUCKETS)
    assert not recorded.same_buckets(replace(BUCKETS, images=(10, 7)))


def test_legacy_manifest_selection_fields_translate_into_actions(tmp_path: Path) -> None:
    layout = _written(tmp_path, Preset())
    manifest = json.loads(layout.manifest.read_text(encoding="utf-8"))
    del manifest["actions"]
    manifest["include_images"] = ["solo"]
    manifest["exclude_images"] = ["lowres"]
    manifest["min_size"] = 512
    manifest["caption"]["remove_tags"] = ["absurdres"]
    layout.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    recorded = read_manifest(layout)
    assert recorded.preset.select.actions == (
        "exclude --tag-any lowres",
        "exclude --missing-tag solo",
        "exclude --smaller-than 512",
        "remove-tag absurdres",
    )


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


def test_runs_started_before_quality_tags_were_added_stay_without_them(tmp_path: Path) -> None:
    preset = Preset()
    preset = replace(preset, caption=replace(preset.caption, include_quality=True,
                                             quality_tags=("q1", "q2", "q3", "q4")))
    layout = _written(tmp_path, preset)
    assert read_manifest(layout).preset.caption.include_quality
    assert read_manifest(layout).preset.caption.quality_tags == ("q1", "q2", "q3", "q4")
    manifest = json.loads(layout.manifest.read_text(encoding="utf-8"))
    del manifest["caption"]["include_quality"], manifest["caption"]["quality_tags"]
    layout.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    assert not read_manifest(layout).preset.caption.include_quality


def test_runs_started_before_training_by_steps_keep_their_length(tmp_path: Path) -> None:
    layout = _written(tmp_path, Preset())
    settings = json.loads(layout.manifest.read_text(encoding="utf-8"))["settings"]
    del settings["max_steps"], settings["save_every_n_steps"]
    _rewritten(layout, dedup=True,
               settings={**settings, "epochs": 10, "save_every_epochs": 2, "checkpoint_every_minutes": 30})
    recorded = read_manifest(layout)
    assert BUCKETS.steps_per_epoch == 3
    assert (recorded.preset.train.max_steps, recorded.preset.train.save_every_n_steps) == (30, 6)
    assert recorded.preset.select.dedup


def test_runs_started_before_the_settings_took_the_names_diffusion_pipe_uses_keep_them(tmp_path: Path) -> None:
    layout = _written(tmp_path, Preset())
    _rewritten(layout, settings={
        "rank": 8, "learning_rate": 1e-4, "steps": 300, "batch_size": 2, "resolution": 768, "save_every_steps": 50,
        "optimizer": "StableAdamW", "weight_decay": 0.1, "warmup_steps": 10, "llm_adapter_lr": 1e-6,
        "timestep_shift": 3.0, "caption_dropout": 0.1, "gradient_checkpointing": False, "sample_count": 2})
    assert read_manifest(layout).preset.train == TrainSettings(
        max_steps=300, micro_batch_size_per_gpu=2, warmup_steps=10, save_every_n_steps=50,
        activation_checkpointing=False, uncond_fraction=0.1,
        dataset=DatasetSettings(resolutions=(768,), num_repeats=1),
        model=ModelSettings(llm_adapter_lr=1e-6, shift=3.0), adapter=AdapterSettings(rank=8),
        optimizer=OptimizerSettings(type="StableAdamW", lr=1e-4, weight_decay=0.1), sample_count=2)


def test_runs_started_before_images_could_be_repeated_keep_using_each_image_once(tmp_path: Path) -> None:
    layout = _written(tmp_path, Preset())
    assert read_manifest(layout).preset.train.dataset.num_repeats == "auto"
    manifest = json.loads(layout.manifest.read_text(encoding="utf-8"))
    del manifest["settings"]["dataset"]["num_repeats"], manifest["buckets"]["uses_of_each_image"]
    _rewritten(layout, settings=manifest["settings"], buckets=manifest["buckets"])
    recorded = read_manifest(layout)
    assert recorded.preset.train.dataset == DatasetSettings(num_repeats=1)
    assert recorded.same_buckets(BUCKETS)
    assert not recorded.same_buckets(replace(BUCKETS, uses_of_each_image=4))


@pytest.mark.parametrize("damage", [{"settings": {"max_steps": "many"}}, {"dedup": "yes"}, {"models": {}}])
def test_an_unreadable_manifest_names_the_file(tmp_path: Path, damage: dict[str, object]) -> None:
    layout = _written(tmp_path, Preset())
    _rewritten(layout, **damage)
    with pytest.raises(ManifestError, match="run.json"):
        read_manifest(layout)


def test_a_missing_manifest_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ManifestError):
        read_manifest(RunLayout(tmp_path))


def test_runs_started_before_resolutions_were_recorded_with_the_buckets_keep_theirs(tmp_path: Path) -> None:
    layout = _written(tmp_path, Preset())
    manifest = json.loads(layout.manifest.read_text(encoding="utf-8"))
    assert manifest["buckets"]["resolutions"] == [1024]
    del manifest["buckets"]["resolutions"]
    _rewritten(layout, buckets=manifest["buckets"])
    recorded = read_manifest(layout)
    assert recorded.same_buckets(BUCKETS)
    assert not recorded.same_buckets(replace(BUCKETS, resolutions=(512, 1024)))


def test_visual_settings_are_recorded_and_runs_started_before_they_existed_get_the_defaults(tmp_path: Path) -> None:
    visual = VisualSettings(charts=("loss", "grad_norm"), average_fraction=0.05, average_min_steps=50)
    layout = _written(tmp_path, replace(Preset(), visual=visual))
    assert read_manifest(layout).preset.visual == visual
    manifest = json.loads(layout.manifest.read_text(encoding="utf-8"))
    del manifest["visual"]
    layout.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    assert read_manifest(layout).preset.visual == VisualSettings()


def test_manifest_round_trips_auto_dedup_logo_clean_subject_crop_and_shuffle_characters(tmp_path: Path) -> None:
    preset = replace(
        Preset(),
        select=replace(
            Preset().select,
            dedup="auto",
            logo_clean="inpaint_and_mask",
            logo_clean_max_crop_loss=0.22,
            subject_crop=True,
            subject_crop_min_aspect=1.6,
            subject_crop_min_size=800,
            subject_crop_max_per_image=3,
            subject_crop_keep_original=False,
        ),
        caption=replace(Preset().caption, shuffle_characters=True),
    )
    layout = _written(tmp_path, preset)
    recorded = read_manifest(layout)
    assert recorded.preset == preset

    manifest = json.loads(layout.manifest.read_text(encoding="utf-8"))
    for key in (
        "logo_clean",
        "logo_clean_max_crop_loss",
        "subject_crop",
        "subject_crop_min_aspect",
        "subject_crop_min_size",
        "subject_crop_max_per_image",
        "subject_crop_keep_original",
    ):
        del manifest[key]
    del manifest["caption"]["shuffle_characters"]
    layout.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    legacy = read_manifest(layout).preset
    assert legacy.select.logo_clean == "off"
    assert legacy.select.logo_clean_max_crop_loss == 0.15
    assert legacy.select.subject_crop is False
    assert legacy.caption.shuffle_characters is False


def test_legacy_manifest_cache_shuffle_num_migrates_to_shuffle_tags(tmp_path: Path) -> None:
    from loralake.train.settings import Repeats

    def make_layout(name: str) -> RunLayout:
        directory = tmp_path / name
        directory.mkdir()
        return _written(directory, Preset())

    online_layout = make_layout("online")
    online_manifest = json.loads(online_layout.manifest.read_text(encoding="utf-8"))
    online_manifest["settings"]["dataset"]["num_repeats"] = 1
    online_manifest["settings"]["dataset"]["cache_shuffle_num"] = 4
    online_manifest["settings"]["dataset"]["shuffle_tags"] = True
    online_manifest["settings"]["model"]["cache_text_embeddings"] = False
    online_manifest["buckets"]["uses_of_each_image"] = 4
    online_layout.manifest.write_text(json.dumps(online_manifest), encoding="utf-8")
    online_recorded = read_manifest(online_layout)
    assert online_recorded.preset.train.dataset.num_repeats == 4
    assert online_recorded.preset.train.dataset.shuffle_tags is True
    assert online_recorded.preset.train.repeats == Repeats(num_repeats=4, cache_shuffle_num=0)
    assert online_recorded.same_buckets(replace(BUCKETS, uses_of_each_image=4))

    cached_layout = make_layout("cached")
    cached_manifest = json.loads(cached_layout.manifest.read_text(encoding="utf-8"))
    cached_manifest["settings"]["dataset"]["num_repeats"] = "auto"
    cached_manifest["settings"]["dataset"]["cache_shuffle_num"] = "auto"
    cached_manifest["settings"]["dataset"]["shuffle_tags"] = False
    cached_manifest["settings"]["model"]["cache_text_embeddings"] = True
    cached_manifest["buckets"]["uses_of_each_image"] = 4
    cached_layout.manifest.write_text(json.dumps(cached_manifest), encoding="utf-8")
    cached_recorded = read_manifest(cached_layout)
    assert cached_recorded.preset.train.dataset.num_repeats == "auto"
    assert cached_recorded.preset.train.dataset.shuffle_tags is True
    assert cached_recorded.preset.train.repeats == Repeats(num_repeats=1, cache_shuffle_num=4)
    assert cached_recorded.same_buckets(replace(BUCKETS, uses_of_each_image=4))

    custom_layout = make_layout("custom")
    custom_manifest = json.loads(custom_layout.manifest.read_text(encoding="utf-8"))
    custom_manifest["settings"]["dataset"]["num_repeats"] = "auto"
    custom_manifest["settings"]["dataset"]["cache_shuffle_num"] = 10
    custom_manifest["settings"]["dataset"]["shuffle_tags"] = False
    custom_manifest["settings"]["model"]["cache_text_embeddings"] = True
    custom_manifest["buckets"]["uses_of_each_image"] = 20
    custom_layout.manifest.write_text(json.dumps(custom_manifest), encoding="utf-8")
    custom_recorded = read_manifest(custom_layout)
    assert custom_recorded.preset.train.dataset.shuffle_tags is True
    assert custom_recorded.preset.train.dataset.num_repeats == 5
    assert custom_recorded.preset.train.repeats == Repeats(num_repeats=5, cache_shuffle_num=4)
    assert custom_recorded.same_buckets(replace(BUCKETS, uses_of_each_image=20))

    zero_layout = make_layout("zero")
    zero_manifest = json.loads(zero_layout.manifest.read_text(encoding="utf-8"))
    zero_manifest["settings"]["dataset"]["cache_shuffle_num"] = 0
    zero_layout.manifest.write_text(json.dumps(zero_manifest), encoding="utf-8")
    zero_recorded = read_manifest(zero_layout)
    assert zero_recorded.preset.train.dataset.shuffle_tags is False
