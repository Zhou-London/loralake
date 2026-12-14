from dataclasses import fields, replace
from pathlib import Path
from typing import get_type_hints

import pytest

from loralake.preprocess.state import SelectOptions
from loralake.preprocess.strategies.anima import AnimaCaptionOptions
from loralake.presets import COERCION_OF_FIELD_TYPE, Preset, PresetError, PresetOverrides, load_preset
from loralake.visual.settings import VisualSettings
from loralake.train.settings import (AdapterSettings, DatasetSettings, ModelSettings, OptimizerSettings,
                                     TrainSettings)

OPTION_CLASSES = (SelectOptions, AnimaCaptionOptions, TrainSettings, DatasetSettings, ModelSettings,
                  AdapterSettings, OptimizerSettings)


def _preset(tmp_path: Path, yaml_text: str) -> Preset:
    file = tmp_path / "preset.yaml"
    file.write_text(yaml_text, encoding="utf-8")
    return load_preset(str(file))


def test_values_are_coerced_to_the_field_types(tmp_path: Path) -> None:
    preset = _preset(tmp_path, """
preprocess:
  actions:
    - exclude --missing-tag solo,"*_(Azur Lane)"
    - exclude --tag-any "Bad Hands",lowres
    - remove-tag absurdres,"novel illustration"
  prefix_tags: [masterpiece, best quality]
  include_quality: true
  quality_tags: [q_best, q_good, q_bad, q_worst]
train:
  optimizer:
    lr: "2e-4"
  adapter:
    rank: 16
  dataset:
    resolutions: 768
    num_repeats: 2
    shuffle_tags: true
  attention_backend: cudnn
  sample_start_step: 600
  sample_baseline: false
  sample_prompts: 1girl, solo
  sample_seeds: 1,2
""")
    assert preset.select.actions == (
        "exclude --missing-tag solo,*_(azur_lane)",
        "exclude --tag-any bad_hands,lowres",
        "remove-tag absurdres,novel_illustration",
    )
    assert preset.caption.prefix_tags == ("masterpiece", "best quality")
    assert preset.caption.include_quality is True
    assert preset.caption.quality_tags == ("q_best", "q_good", "q_bad", "q_worst")
    assert preset.train.optimizer == OptimizerSettings(lr=2e-4)
    assert preset.train.adapter.rank == 16
    assert preset.train.dataset == DatasetSettings(resolutions=(768,), num_repeats=2, shuffle_tags=True)
    assert preset.train.attention_backend == "cudnn"
    assert preset.train.sample_start_step == 600
    assert preset.train.sample_baseline is False
    assert preset.train.sample_prompts == ("1girl, solo",)
    assert preset.train.sample_seeds == (1, 2)


def test_selective_checkpointing_and_fp8_settings_can_be_loaded_from_preset(tmp_path: Path) -> None:
    preset = _preset(tmp_path, """
train:
  activation_checkpointing: selective
  activation_checkpoint_interval: 2
  compile: true
  compile_dynamic: false
  model:
    fp8_matmul: true
""")
    assert preset.train.activation_checkpointing == "selective"
    assert preset.train.activation_checkpoint_interval == 2
    assert preset.train.compile is True
    assert preset.train.compile_dynamic is False
    assert preset.train.model.fp8_matmul is True
    assert _preset(tmp_path, "train:\n  activation_checkpointing: selective:3\n").train.activation_checkpointing == "selective:3"


def test_quality_tiers_accept_tag_lists_multiple_words_and_custom_thresholds(tmp_path: Path) -> None:
    preset = _preset(tmp_path, """
preprocess:
  include_quality: true
  quality_thresholds: [0.8, 0.4]
  quality_tags:
    - [aesthetic, best quality, masterpiece]
    - []
    - "displeasing，worst quality"
""")
    assert preset.caption.quality_thresholds == (0.8, 0.4)
    assert preset.caption.quality_tags == (
        "aesthetic, best quality, masterpiece",
        "",
        "displeasing, worst quality",
    )


def test_several_resolutions_can_be_written_in_a_preset(tmp_path: Path) -> None:
    preset = _preset(tmp_path, "train:\n  dataset:\n    resolutions: [512, 768, 1024]\n")
    assert preset.train.dataset.resolutions == (512, 768, 1024)


def test_charts_and_their_averaging_are_set_in_a_section_of_their_own(tmp_path: Path) -> None:
    preset = _preset(tmp_path, "visual:\n  charts: [loss, grad_norm]\n  average_fraction: 0.05\n"
                               "  average_min_steps: 50\n")
    assert preset.visual == VisualSettings(charts=("loss", "grad_norm"), average_fraction=0.05, average_min_steps=50)
    assert _preset(tmp_path, "train:\n  max_steps: 10\n").visual == VisualSettings()
    with pytest.raises(PresetError, match=r"visual: unknown key\(s\) loss_average_fraction"):
        _preset(tmp_path, "visual:\n  loss_average_fraction: 0.05\n")


def test_unwritten_keys_keep_their_defaults(tmp_path: Path) -> None:
    assert _preset(tmp_path, "train:\n  max_steps: 4\n").train == TrainSettings(max_steps=4)


@pytest.mark.parametrize(("yaml_text", "complaint"), [
    ("train:\n  rnak: 4\n", r"unknown key\(s\) rnak"),
    ("train:\n  adapter:\n    rank: big\n", r"train\.adapter\.rank: invalid value 'big' \(expected int\)"),
    ("train:\n  adapter:\n    rnak: 4\n", r"train\.adapter: unknown key\(s\) rnak"),
    ("train:\n  adapter: 4\n", r"train\.adapter: expected a mapping"),
    ("train:\n  dataset:\n    num_repeats: many\n", r"train\.dataset\.num_repeats: invalid value 'many' \(expected int or auto\)"),
    ("train:\n  dataset:\n    cache_shuffle_num: 4\n", r"cache_shuffle_num was unified into shuffle_tags"),
    ("train:\n  activation_checkpointing: 1\n", r"expected bool"),
    ("train:\n  activation_checkpointing: selective:0\n", r"expected bool"),
    ("train:\n  activation_checkpointing: selective:7\n", r"expected bool"),
    ("train:\n  sample_seeds: [1, x]\n", r"expected list of ints"),
    ("preprocess:\n  remove_tags: [absurdres]\n", r"removed legacy key\(s\) remove_tags; migrate to preprocess\.actions"),
    ("preprocess:\n  exclude_images: [lowres]\n", r"removed legacy key\(s\) exclude_images; migrate to preprocess\.actions"),
    ("preprocess:\n  actions: 5\n", r"expected list of action commands"),
    ("preprocess:\n  actions: [unknown-verb --keys a]\n", r"unknown action"),
    ("preprocess:\n  quality_tags: [good, bad]\n", r"quality_tags expects 4 tiers"),
    ("preprocess:\n  quality_thresholds: [0.4, 0.7]\n", r"quality_thresholds must be strictly descending"),
    ("preprocess:\n  quality_thresholds: [1.2, 0.5, 0.2]\n", r"quality_thresholds must be within 0\.\.1"),
    ("train:\n  epochs: 10\n", r"epochs -> max_steps"),
    ("train:\n  rank: 4\n  optimizer: adamw_optimi\n", r"rank -> adapter\.rank, optimizer -> optimizer\.type"),
    ("model:\n  rank: 4\n", r"unknown section\(s\) model"),
    ("- rank\n", r"top-level document must be a mapping"),
    ("train: [1\n", r"invalid YAML"),
])
def test_mistakes_are_explained(tmp_path: Path, yaml_text: str, complaint: str) -> None:
    with pytest.raises(PresetError, match=complaint):
        _preset(tmp_path, yaml_text)


def test_settings_removed_from_the_program_are_ignored(tmp_path: Path) -> None:
    assert _preset(tmp_path, "train:\n  checkpoint_every_minutes: 30\n").train == TrainSettings()
    assert _preset(tmp_path, "preprocess:\n  dedup_threshold: 16\n").select == SelectOptions()


def test_unknown_preset_name_lists_the_available_ones() -> None:
    with pytest.raises(PresetError, match="preset not found: no_such_preset"):
        load_preset("no_such_preset")


@pytest.mark.parametrize("options_class", OPTION_CLASSES)
def test_every_option_field_can_be_read_from_a_preset(options_class: type) -> None:
    assert set(get_type_hints(options_class).values()) <= set(COERCION_OF_FIELD_TYPE)


def test_every_override_belongs_to_exactly_one_option_class_with_the_same_type() -> None:
    type_of_option = [get_type_hints(options_class) for options_class in OPTION_CLASSES]
    for name, override_type in get_type_hints(PresetOverrides).items():
        owners = [types[name] for types in type_of_option if name in types]
        assert [owner | None for owner in owners] == [override_type], name


def test_overrides_replace_only_what_was_given() -> None:
    overridden = PresetOverrides(attention_backend="fa4", auto_upload=True).apply_to(Preset())
    assert overridden.train.attention_backend == "fa4"
    assert overridden.train.auto_upload is True
    assert replace(overridden.train, attention_backend="flash", auto_upload=False) == TrainSettings()
    assert overridden.visual == VisualSettings()
    assert {field.name for field in fields(Preset)} == {"source", "select", "caption", "train", "visual"}


def test_default_preset_loads_and_passes_settings_checks() -> None:
    from loralake.train.metrics import METRICS
    from loralake.train.settings import Repeats, check_settings
    from loralake.visual.settings import check_visual_settings

    default_preset = load_preset("default")
    check_settings(default_preset.train)
    check_visual_settings(default_preset.visual, METRICS)
    tiers = default_preset.caption.quality_tags
    assert len(tiers) == 4
    assert all(tiers)
    assert len(set(tiers)) == 4
    assert tiers[0] in default_preset.train.sample_positive
    assert default_preset.select.dedup is True
    assert default_preset.select.logo_clean == "off"
    assert default_preset.select.logo_clean_max_crop_loss == 0.15
    assert default_preset.select.subject_crop is False
    assert default_preset.caption.shuffle_characters is False
    assert default_preset.train.dataset.num_repeats == "auto"
    assert default_preset.train.dataset.shuffle_tags is True
    assert default_preset.train.repeats == Repeats(num_repeats=4, cache_shuffle_num=0)


def test_new_preprocess_options_coerce_and_validate(tmp_path: Path) -> None:
    preset = _preset(tmp_path, """
preprocess:
  dedup: auto
  logo_clean: inpaint_and_mask
  logo_clean_max_crop_loss: 0.2
  subject_crop: true
  subject_crop_min_aspect: 1.6
  subject_crop_min_size: 768
  subject_crop_max_per_image: 3
  subject_crop_keep_original: false
  shuffle_characters: true
""")
    assert preset.select.dedup == "auto"
    assert preset.select.logo_clean == "inpaint_and_mask"
    assert preset.select.logo_clean_max_crop_loss == 0.2
    assert preset.select.subject_crop is True
    assert preset.select.subject_crop_min_aspect == 1.6
    assert preset.select.subject_crop_min_size == 768
    assert preset.select.subject_crop_max_per_image == 3
    assert preset.select.subject_crop_keep_original is False
    assert preset.select.needs_headless_compute is True
    assert preset.caption.shuffle_characters is True
    assert _preset(tmp_path, "preprocess:\n  logo_clean: off\n").select.logo_clean == "off"
    assert _preset(tmp_path, 'preprocess:\n  logo_clean: "off"\n').select.logo_clean == "off"

    for bad_yaml, pattern in (
        ("preprocess:\n  dedup: maybe\n", r"expected bool or 'auto'"),
        ("preprocess:\n  logo_clean: erase\n", r"expected one of: off, mask, inpaint_and_mask"),
        ("preprocess:\n  logo_clean_max_crop_loss: -0.1\n", r"logo_clean_max_crop_loss must be within"),
        ("preprocess:\n  logo_clean_max_crop_loss: 0.5\n", r"logo_clean_max_crop_loss must be within"),
        ("preprocess:\n  subject_crop_min_aspect: 0\n", r"subject_crop_min_aspect must be > 0"),
        ("preprocess:\n  subject_crop_min_size: 32\n", r"subject_crop_min_size must be >= 64"),
        ("preprocess:\n  subject_crop_max_per_image: 0\n", r"subject_crop_max_per_image must be >= 1"),
    ):
        with pytest.raises(PresetError, match=pattern):
            _preset(tmp_path, bad_yaml)
