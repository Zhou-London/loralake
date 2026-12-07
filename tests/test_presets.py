from dataclasses import fields, replace
from pathlib import Path
from typing import get_type_hints

import pytest

from loralake.preprocess.anima import AnimaCaptionOptions
from loralake.preprocess.curation import SelectOptions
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
  include_images: [solo, "*_(Azur Lane)"]
  exclude_images: Bad Hands, lowres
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
    cache_shuffle_num: auto
  attention_backend: cudnn
  sample_prompts: 1girl, solo
  sample_seeds: 1,2
""")
    assert preset.select.include_images == {"solo", "*_(azur_lane)"}
    assert preset.select.exclude_images == {"bad_hands", "lowres"}
    assert preset.caption.prefix_tags == ("masterpiece", "best quality")
    assert preset.caption.include_quality is True
    assert preset.caption.quality_tags == ("q_best", "q_good", "q_bad", "q_worst")
    assert preset.train.optimizer == OptimizerSettings(lr=2e-4)
    assert preset.train.adapter.rank == 16
    assert preset.train.dataset == DatasetSettings(resolutions=(768,), num_repeats=2, cache_shuffle_num="auto")
    assert preset.train.attention_backend == "cudnn"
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


def test_several_resolutions_can_be_written_in_a_preset_or_given_on_the_command_line(tmp_path: Path) -> None:
    preset = _preset(tmp_path, "train:\n  dataset:\n    resolutions: [512, 768, 1024]\n")
    assert preset.train.dataset.resolutions == (512, 768, 1024)
    assert PresetOverrides(resolutions=(640, 1024)).apply_to(preset).train.dataset.resolutions == (640, 1024)


def test_charts_and_their_averaging_are_set_in_a_section_of_their_own(tmp_path: Path) -> None:
    preset = _preset(tmp_path, "visual:\n  charts: [loss, grad_norm]\n  average_fraction: 0.05\n"
                               "  average_min_steps: 50\n")
    assert preset.visual == VisualSettings(charts=("loss", "grad_norm"), average_fraction=0.05, average_min_steps=50)
    assert _preset(tmp_path, "train:\n  max_steps: 10\n").visual == VisualSettings()
    with pytest.raises(PresetError, match="visual 中有未知的键 loss_average_fraction"):
        _preset(tmp_path, "visual:\n  loss_average_fraction: 0.05\n")


def test_unwritten_keys_keep_their_defaults(tmp_path: Path) -> None:
    assert _preset(tmp_path, "train:\n  max_steps: 4\n").train == TrainSettings(max_steps=4)


@pytest.mark.parametrize(("yaml_text", "complaint"), [
    ("train:\n  rnak: 4\n", "未知的键 rnak"),
    ("train:\n  adapter:\n    rank: big\n", "train.adapter.rank 的值 'big' 类型错误，应为 int"),
    ("train:\n  adapter:\n    rnak: 4\n", "train.adapter 中有未知的键 rnak"),
    ("train:\n  adapter: 4\n", "train.adapter 应为键值映射"),
    ("train:\n  dataset:\n    num_repeats: many\n", "train.dataset.num_repeats 的值 'many' 无效，应为整数或 auto"),
    ("train:\n  dataset:\n    cache_shuffle_num: true\n", "应为整数或 auto"),
    ("train:\n  activation_checkpointing: 1\n", "应为 bool"),
    ("train:\n  sample_seeds: [1, x]\n", "应为整数列表"),
    ("preprocess:\n  remove_tags: 5\n", "应为字符串列表"),
    ("preprocess:\n  quality_tags: [good, bad]\n", "quality_tags 应写 4 档质量词"),
    ("preprocess:\n  quality_thresholds: [0.4, 0.7]\n", "quality_thresholds 应按从高到低严格递减"),
    ("preprocess:\n  quality_thresholds: [1.2, 0.5, 0.2]\n", "quality_thresholds 应在 0 到 1 之间"),
    ("train:\n  epochs: 10\n", "epochs 改成 max_steps"),
    ("train:\n  rank: 4\n  optimizer: adamw_optimi\n", "rank 改成 adapter.rank、optimizer 改成 optimizer.type"),
    ("model:\n  rank: 4\n", "未知的节 model"),
    ("- rank\n", "顶层应为键值映射"),
    ("train: [1\n", "不是合法的 YAML"),
])
def test_mistakes_are_explained(tmp_path: Path, yaml_text: str, complaint: str) -> None:
    with pytest.raises(PresetError, match=complaint):
        _preset(tmp_path, yaml_text)


def test_settings_removed_from_the_program_are_ignored(tmp_path: Path) -> None:
    assert _preset(tmp_path, "train:\n  checkpoint_every_minutes: 30\n").train == TrainSettings()
    assert _preset(tmp_path, "preprocess:\n  dedup_threshold: 16\n").select == SelectOptions()


def test_unknown_preset_name_lists_the_available_ones() -> None:
    with pytest.raises(PresetError, match="找不到预设 no_such_preset"):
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
    overridden = PresetOverrides(rank=8, trigger="mychar", dedup=False, attention_backend="fa4").apply_to(Preset())
    assert (overridden.train.adapter.rank, overridden.caption.trigger, overridden.select.dedup) == (
        8, "mychar", False)
    assert overridden.train.attention_backend == "fa4"
    assert replace(overridden.train, adapter=AdapterSettings(), attention_backend="flash") == TrainSettings()
    assert overridden.visual == VisualSettings()
    assert {field.name for field in fields(Preset)} == {"source", "select", "caption", "train", "visual"}
