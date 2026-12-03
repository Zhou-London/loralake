from dataclasses import fields
from pathlib import Path
from typing import get_type_hints

import pytest

from loralake.preprocess.anima import AnimaCaptionOptions
from loralake.preprocess.selection import SelectOptions
from loralake.presets import COERCION_OF_FIELD_TYPE, Preset, PresetError, PresetOverrides, load_preset
from loralake.train.settings import TrainSettings

OPTION_CLASSES = (SelectOptions, AnimaCaptionOptions, TrainSettings)


def _preset(tmp_path: Path, yaml_text: str) -> Preset:
    file = tmp_path / "preset.yaml"
    file.write_text(yaml_text, encoding="utf-8")
    return load_preset(str(file))


def test_values_are_coerced_to_the_field_types(tmp_path: Path) -> None:
    preset = _preset(tmp_path, """
preprocess:
  exclude_images: Bad Hands, lowres
  prefix_tags: [masterpiece, best quality]
  dedup_threshold: 12
train:
  learning_rate: "2e-4"
  rank: 16
  sample_prompts: 1girl, solo
  sample_seeds: 1,2
""")
    assert preset.select.exclude_images == {"bad_hands", "lowres"}
    assert preset.select.dedup_threshold == 12
    assert preset.caption.prefix_tags == ("masterpiece", "best quality")
    assert preset.train.learning_rate == 2e-4
    assert preset.train.rank == 16
    assert preset.train.sample_prompts == ("1girl, solo",)
    assert preset.train.sample_seeds == (1, 2)


def test_unwritten_keys_keep_their_defaults(tmp_path: Path) -> None:
    assert _preset(tmp_path, "train:\n  rank: 4\n").train == TrainSettings(rank=4)


@pytest.mark.parametrize(("yaml_text", "complaint"), [
    ("train:\n  rnak: 4\n", "未知的键 rnak"),
    ("train:\n  rank: big\n", "应为 int"),
    ("train:\n  gradient_checkpointing: 1\n", "应为 bool"),
    ("train:\n  sample_seeds: [1, x]\n", "应为整数列表"),
    ("preprocess:\n  remove_tags: 5\n", "应为字符串列表"),
    ("preprocess:\n  dedup_threshold: 65\n", "应在 0～64 之间"),
    ("train:\n  epochs: 10\n", "epochs 改成 steps"),
    ("model:\n  rank: 4\n", "未知的节 model"),
    ("- rank\n", "顶层应为键值映射"),
    ("train: [1\n", "不是合法的 YAML"),
])
def test_mistakes_are_explained(tmp_path: Path, yaml_text: str, complaint: str) -> None:
    with pytest.raises(PresetError, match=complaint):
        _preset(tmp_path, yaml_text)


def test_settings_removed_from_the_program_are_ignored(tmp_path: Path) -> None:
    assert _preset(tmp_path, "train:\n  checkpoint_every_minutes: 30\n").train == TrainSettings()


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
    overridden = PresetOverrides(rank=8, trigger="mychar", dedup=False).apply_to(Preset())
    assert (overridden.train.rank, overridden.caption.trigger, overridden.select.dedup) == (8, "mychar", False)
    assert overridden.train.steps == TrainSettings().steps
    assert {field.name for field in fields(Preset)} == {"source", "select", "caption", "train"}
