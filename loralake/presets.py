from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, TypeGuard, get_type_hints

import yaml

from .core.config import DATA_ROOT, REPO_ROOT
from .core.errors import LoralakeError
from .preprocess.aesthetic import QualityTiers, normalize_quality_tier
from .preprocess.anima import AnimaCaptionOptions
from .preprocess.curation import SelectOptions
from .preprocess.tags import TagSet, canonical_tags
from .train.legacy import epoch_settings_in, renamed_settings_in, without_removed_settings
from .train.settings import (AUTO, SELECTIVE_CHECKPOINTING, ActivationCheckpointing, AdapterSettings, CountOrAuto,
                             DatasetSettings, ModelSettings, OptimizerSettings, Prompts, TrainSettings)
from .visual.settings import VisualSettings

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

PRESET_DIRS_BY_PRIORITY = tuple(dict.fromkeys([DATA_ROOT / "presets", REPO_ROOT / "presets"]))
DEFAULT_PRESET = "default"
PRESET_SUFFIXES = (".yaml", ".yml")
PREPROCESS_SECTION = "preprocess"
TRAIN_SECTION = "train"
VISUAL_SECTION = "visual"
SECTIONS = (PREPROCESS_SECTION, TRAIN_SECTION, VISUAL_SECTION)
PREPROCESS_SETTINGS_NO_LONGER_USED = frozenset({"dedup_threshold"})

type Values = Mapping[str, object]
type Coercion = Callable[[object, str], object]


class PresetError(LoralakeError):
    pass


@dataclass(frozen=True)
class Preset:
    source: Path | None = None
    select: SelectOptions = field(default_factory=SelectOptions)
    caption: AnimaCaptionOptions = field(default_factory=AnimaCaptionOptions)
    train: TrainSettings = field(default_factory=TrainSettings)
    visual: VisualSettings = field(default_factory=VisualSettings)


def _field_names(options: "DataclassInstance") -> set[str]:
    return {f.name for f in fields(options)}


def _with_fields_changed[Options: "DataclassInstance"](options: Options, changes: Mapping[str, object]) -> Options:
    return replace(options, **changes)


def _tables_in(options: "DataclassInstance") -> dict[str, "DataclassInstance"]:
    values = {name: getattr(options, name) for name in _field_names(options)}
    return {name: value for name, value in values.items() if is_dataclass(value) and not isinstance(value, type)}


@dataclass(frozen=True)
class PresetOverrides:
    include_images: TagSet | None = None
    exclude_images: TagSet | None = None
    min_size: int | None = None
    dedup: bool | None = None
    trigger: str | None = None
    remove_tags: TagSet | None = None
    rank: int | None = None
    lr: float | None = None
    max_steps: int | None = None
    micro_batch_size_per_gpu: int | None = None
    gradient_accumulation_steps: int | None = None
    resolutions: tuple[int, ...] | None = None
    max_buckets: int | None = None
    min_bucket_size: int | None = None
    save_every_n_steps: int | None = None
    activation_checkpointing: ActivationCheckpointing | None = None
    attention_backend: str | None = None
    auto_upload: bool | None = None

    @property
    def given(self) -> dict[str, object]:
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        return {name: value for name, value in values.items() if value is not None}

    def _given_for(self, options: "DataclassInstance") -> dict[str, object]:
        return {name: value for name, value in self.given.items() if name in _field_names(options)}

    def apply_to[Options: "DataclassInstance"](self, options: Options) -> Options:
        tables = {name: self.apply_to(table) for name, table in _tables_in(options).items()}
        return _with_fields_changed(options, {**tables, **self._given_for(options)})


def _candidates_in(directory: Path, name_or_path: str) -> list[Path]:
    return [directory / name_or_path, *(directory / f"{name_or_path}{suffix}" for suffix in PRESET_SUFFIXES)]


def find_preset(name_or_path: str | None) -> Path | None:
    if name_or_path is None:
        defaults = (directory / f"{DEFAULT_PRESET}{PRESET_SUFFIXES[0]}" for directory in PRESET_DIRS_BY_PRIORITY)
        return next((file for file in defaults if file.is_file()), None)
    candidates = [Path(name_or_path), *(candidate for directory in PRESET_DIRS_BY_PRIORITY
                                        for candidate in _candidates_in(directory, name_or_path))]
    if found := next((candidate for candidate in candidates if candidate.is_file()), None):
        return found
    available = {file.stem for directory in PRESET_DIRS_BY_PRIORITY for file in directory.glob("*.y*ml")}
    where = "、".join(map(str, PRESET_DIRS_BY_PRIORITY))
    raise PresetError(f"找不到预设 {name_or_path}（{where} 中可用: {', '.join(sorted(available)) or '无'}）")


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_list_of_strings(value: object) -> TypeGuard[list[str]]:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _wrong_type(value: object, where: str, expected: type) -> PresetError:
    return PresetError(f"{where} 的值 {value!r} 类型错误，应为 {expected.__name__}")


def _bool(value: object, where: str) -> bool:
    if isinstance(value, bool):
        return value
    raise _wrong_type(value, where, bool)


def _int(value: object, where: str) -> int:
    if _is_int(value):
        return value
    raise _wrong_type(value, where, int)


def _count_or_auto(value: object, where: str) -> CountOrAuto:
    if value == AUTO:
        return AUTO
    if _is_int(value):
        return value
    raise PresetError(f"{where} 的值 {value!r} 无效，应为整数或 {AUTO}")


def _activation_checkpointing(value: object, where: str) -> ActivationCheckpointing:
    if isinstance(value, bool):
        return value
    if value == SELECTIVE_CHECKPOINTING:
        return SELECTIVE_CHECKPOINTING
    raise PresetError(f"{where} 的值 {value!r} 类型错误，应为 bool 或 {SELECTIVE_CHECKPOINTING!r}")


def _float(value: object, where: str) -> float:
    if _is_int(value) or isinstance(value, float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
    raise _wrong_type(value, where, float)


def _str(value: object, where: str) -> str:
    if isinstance(value, str):
        return value
    raise _wrong_type(value, where, str)


def _comma_separated(value: str) -> list[str]:
    return [part for part in value.split(",") if part.strip()]


def _integers(value: object, where: str) -> tuple[int, ...]:
    try:
        if isinstance(value, str):
            return tuple(int(part) for part in _comma_separated(value))
    except ValueError:
        pass
    else:
        items = value if isinstance(value, list) else [value]
        if all(map(_is_int, items)):
            return tuple(items)
    raise PresetError(f"{where} 应为整数列表")


def _floats(value: object, where: str) -> tuple[float, ...]:
    items = _comma_separated(value) if isinstance(value, str) else (value if isinstance(value, list) else [value])
    try:
        return tuple(_float(item, where) for item in items)
    except PresetError:
        raise PresetError(f"{where} 应为数字列表") from None


def _strings(value: object, where: str) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(_comma_separated(value))
    if _is_list_of_strings(value):
        return tuple(value)
    raise PresetError(f"{where} 应为字符串列表")


def _tags(value: object, where: str) -> TagSet:
    return canonical_tags(_strings(value, where))


def _prompts_that_may_contain_commas(value: object, where: str) -> Prompts:
    if isinstance(value, str):
        return (value,)
    if _is_list_of_strings(value):
        return tuple(value)
    raise PresetError(f"{where} 应为字符串列表")


def _quality_tier_entry(item: object, where: str) -> str:
    if item is None:
        return ""
    if isinstance(item, str):
        return normalize_quality_tier(item)
    if _is_list_of_strings(item):
        return normalize_quality_tier(", ".join(item))
    raise PresetError(f"{where} 的每一档应为字符串或字符串列表")


def _quality_tiers(value: object, where: str) -> QualityTiers:
    if not isinstance(value, list):
        raise PresetError(f"{where} 应为质量词档位列表")
    return tuple(_quality_tier_entry(item, where) for item in value)


def _mapping(value: object, where: str) -> dict[str, object]:
    mapping = value or {}
    if not isinstance(mapping, dict):
        raise PresetError(f"{where} 应为键值映射")
    return mapping


def _table[Options: "DataclassInstance"](defaults: Options) -> Coercion:
    return lambda value, where: apply_options(defaults, _mapping(value, where), where)


COERCION_OF_FIELD_TYPE: dict[object, Coercion] = {
    bool: _bool, int: _int, float: _float, str: _str, tuple[int, ...]: _integers, tuple[float, ...]: _floats,
    tuple[str, ...]: _strings, TagSet: _tags, Prompts: _prompts_that_may_contain_commas,
    QualityTiers: _quality_tiers, CountOrAuto: _count_or_auto,
    ActivationCheckpointing: _activation_checkpointing,
    DatasetSettings: _table(DatasetSettings()), ModelSettings: _table(ModelSettings()),
    AdapterSettings: _table(AdapterSettings()), OptimizerSettings: _table(OptimizerSettings()),
}


def _check_keys(values: Values, known: set[str], section: str) -> None:
    if unknown := sorted(set(values) - known):
        raise PresetError(f"{section} 中有未知的键 {', '.join(unknown)}（可用: {', '.join(sorted(known))}）")


def apply_options[Options: "DataclassInstance"](options: Options, values: Values, section: str) -> Options:
    _check_keys(values, _field_names(options), section)
    field_types = get_type_hints(type(options))
    changes = {key: COERCION_OF_FIELD_TYPE[field_types[key]](value, f"{section}.{key}")
               for key, value in values.items()}
    return _with_fields_changed(options, changes)


def _owned_by(options: "DataclassInstance", values: Values) -> dict[str, object]:
    return {key: value for key, value in values.items() if key in _field_names(options)}


def _parse_preprocess(values: Values) -> tuple[SelectOptions, AnimaCaptionOptions]:
    values = {key: value for key, value in values.items() if key not in PREPROCESS_SETTINGS_NO_LONGER_USED}
    select_defaults, caption_defaults = SelectOptions(), AnimaCaptionOptions()
    _check_keys(values, _field_names(select_defaults) | _field_names(caption_defaults), PREPROCESS_SECTION)
    select = apply_options(select_defaults, _owned_by(select_defaults, values), PREPROCESS_SECTION)
    if select.min_size < 0:
        raise PresetError(f"{PREPROCESS_SECTION}.min_size 不能小于 0（现在是 {select.min_size}）")
    caption = apply_options(caption_defaults, _owned_by(caption_defaults, values), PREPROCESS_SECTION)
    thresholds = caption.quality_thresholds
    if any(not (0.0 <= t <= 1.0) for t in thresholds):
        raise PresetError(f"{PREPROCESS_SECTION}.quality_thresholds 应在 0 到 1 之间")
    if list(thresholds) != sorted(set(thresholds), reverse=True):
        raise PresetError(f"{PREPROCESS_SECTION}.quality_thresholds 应按从高到低严格递减排列")
    expected_tiers = len(thresholds) + 1
    if len(caption.quality_tags) != expected_tiers:
        raise PresetError(f"{PREPROCESS_SECTION}.quality_tags 应写 {expected_tiers} 档质量词"
                          f"（现在有 {len(caption.quality_tags)} 项）")
    return select, caption


def _parse_train(values: Values) -> TrainSettings:
    if replaced := epoch_settings_in(values):
        renames = "、".join(f"{epoch_setting} 改成 {step_setting}" for epoch_setting, step_setting in replaced.items())
        raise PresetError(f"{TRAIN_SECTION} 现在按步数而不是 epoch 设置，请把 {renames}（值是步数）")
    if renamed := renamed_settings_in(values):
        renames = "、".join(f"{old} 改成 {new}" for old, new in renamed.items())
        raise PresetError(f"{TRAIN_SECTION} 的键现在和 diffusion-pipe 的配置文件一样，请把 {renames}")
    return apply_options(TrainSettings(), without_removed_settings(values), TRAIN_SECTION)


def _parse(document: Values, source: Path) -> Preset:
    select, caption = _parse_preprocess(_mapping(document.get(PREPROCESS_SECTION), PREPROCESS_SECTION))
    return Preset(source, select, caption, _parse_train(_mapping(document.get(TRAIN_SECTION), TRAIN_SECTION)),
                  apply_options(VisualSettings(), _mapping(document.get(VISUAL_SECTION), VISUAL_SECTION),
                                VISUAL_SECTION))


def load_preset(name_or_path: str | None) -> Preset:
    path = find_preset(name_or_path)
    if path is None:
        return Preset()
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise PresetError(f"预设 {path} 不是合法的 YAML: {e}") from e
    if not isinstance(document, dict):
        raise PresetError(f"预设 {path} 的顶层应为键值映射")
    if unknown := sorted(set(document) - set(SECTIONS)):
        raise PresetError(f"预设 {path} 中有未知的节 {', '.join(unknown)}（可用: {', '.join(SECTIONS)}）")
    try:
        return _parse(document, path)
    except PresetError as e:
        raise PresetError(f"预设 {path}: {e}") from e
