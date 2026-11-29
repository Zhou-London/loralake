"""预设：presets/ 下的 YAML 文件，分 preprocess 和 train 两节，只写要改的键，没写的用内置默认。

每一节的键就是对应选项类的字段：
- preprocess: SelectOptions（选图）和 AnimaCaptionOptions（caption）
- train: TrainSettings
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, TypeVar, get_args, get_origin, get_type_hints

import yaml

from .core.config import DATA_ROOT, ROOT
from .preprocess.anima import AnimaCaptionOptions
from .preprocess.dedup import MAX_THRESHOLD
from .preprocess.selection import SelectOptions
from .preprocess.tags import canonical_tags
from .train.settings import EPOCH_SETTINGS, REMOVED_SETTINGS, TrainSettings

# 先找数据目录下自己的预设，再找仓库里的内置预设（两者通常是同一个目录，Docker 里不同）
PRESET_DIRS = list(dict.fromkeys([DATA_ROOT / "presets", ROOT / "presets"]))
DEFAULT_PRESET = "default"
PRESET_SUFFIXES = (".yaml", ".yml")
# 值是 tag 列表的字段，读入时统一 tag 的写法
TAG_FIELDS = frozenset({"exclude_images", "remove_tags", "meta_tags"})
# 值是提示词列表的字段：提示词里本来就有逗号，只写一条时不能像 tag 列表那样按逗号拆开
PROMPT_FIELDS = frozenset({"sample_prompts"})

Options = TypeVar("Options", SelectOptions, AnimaCaptionOptions, TrainSettings)


class PresetError(Exception):
    pass


@dataclass(frozen=True)
class Preset:
    source: Path | None = None
    select: SelectOptions = field(default_factory=SelectOptions)
    caption: AnimaCaptionOptions = field(default_factory=AnimaCaptionOptions)
    train: TrainSettings = field(default_factory=TrainSettings)


def resolve_preset_path(name_or_path: str | None) -> Path | None:
    if name_or_path is None:
        return next((d / f"{DEFAULT_PRESET}.yaml" for d in PRESET_DIRS if (d / f"{DEFAULT_PRESET}.yaml").is_file()),
                    None)
    path = Path(name_or_path)
    candidates = [path, *(candidate for directory in PRESET_DIRS
                          for candidate in (directory / path, *(directory / f"{name_or_path}{suffix}"
                                                                for suffix in PRESET_SUFFIXES)))]
    if found := next((candidate for candidate in candidates if candidate.is_file()), None):
        return found
    available = ", ".join(sorted({p.stem for d in PRESET_DIRS for p in d.glob("*.y*ml")})) or "无"
    where = "、".join(str(d) for d in PRESET_DIRS)
    raise PresetError(f"找不到预设 {name_or_path}（{where} 中可用: {available}）")


def _as_tag_list(value: Any, where: str) -> list[str]:
    if isinstance(value, str):
        return [part for part in value.split(",") if part.strip()]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    raise PresetError(f"{where} 应为字符串列表")


def _as_int_list(value: Any, where: str) -> list[int]:
    """整数列表，也可以写成一个整数或逗号分隔的字符串（如 1,2,3,4）。"""
    try:
        if isinstance(value, str):
            return [int(part) for part in value.split(",") if part.strip()]
    except ValueError:
        pass
    else:
        items = value if isinstance(value, list) else [value]
        if all(isinstance(item, int) and not isinstance(item, bool) for item in items):
            return items
    raise PresetError(f"{where} 应为整数列表")


def _coerce(value: Any, annotation: Any, where: str) -> Any:
    origin = get_origin(annotation)
    if annotation is bool:
        if isinstance(value, bool):
            return value
    elif annotation is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    elif annotation is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                pass
    elif annotation is str:
        if isinstance(value, str):
            return value
    elif origin is tuple and get_args(annotation)[0] is int:
        return tuple(_as_int_list(value, where))
    elif origin in (tuple, frozenset) and get_args(annotation)[0] is str:
        items = _as_tag_list(value, where)
        return tuple(items) if origin is tuple else frozenset(items)
    else:
        raise PresetError(f"{where} 的类型 {annotation} 不支持从预设读取")
    raise PresetError(f"{where} 的值 {value!r} 类型错误，应为 {getattr(annotation, '__name__', annotation)}")


def _check_keys(values: Mapping[str, Any], known: set[str], section: str) -> None:
    if unknown := sorted(set(values) - known):
        raise PresetError(f"{section} 中有未知的键 {', '.join(unknown)}（可用: {', '.join(sorted(known))}）")


def apply_options(options: Options, values: Mapping[str, Any], section: str) -> Options:
    """把 values（预设的一节，或 run.json 里记录的设置）按字段类型检查后写进选项对象。"""
    hints = get_type_hints(type(options))
    _check_keys(values, {f.name for f in fields(options)}, section)
    values = {key: [value] if key in PROMPT_FIELDS and isinstance(value, str) else value
              for key, value in values.items()}
    changes = {key: _coerce(value, hints[key], f"{section}.{key}") for key, value in values.items()}
    changes = {key: canonical_tags(value) if key in TAG_FIELDS else value for key, value in changes.items()}
    return replace(options, **changes)


def _section(document: Mapping[str, Any], name: str) -> dict[str, Any]:
    section = document.get(name) or {}
    if not isinstance(section, dict):
        raise PresetError(f"{name} 应为键值映射")
    return section


def _split(values: Mapping[str, Any], section: str, *options: Any) -> list[dict[str, Any]]:
    """一节里的键按字段名分给各个选项对象。"""
    names = [{f.name for f in fields(target)} for target in options]
    _check_keys(values, set().union(*names), section)
    return [{key: value for key, value in values.items() if key in owned} for owned in names]


def _parse(document: Mapping[str, Any], source: Path) -> Preset:
    preprocess = _section(document, "preprocess")
    # 已经不用的键读到时忽略，旧预设还能用
    train = {key: value for key, value in _section(document, "train").items() if key not in REMOVED_SETTINGS}
    if renamed := [f"{old} 改成 {new}" for old, new in EPOCH_SETTINGS.items() if old in train]:
        raise PresetError(f"train 现在按步数而不是 epoch 设置，请把 {'、'.join(renamed)}（值是步数）")
    select_values, caption_values = _split(preprocess, "preprocess", SelectOptions(), AnimaCaptionOptions())
    select = apply_options(SelectOptions(), select_values, "preprocess")
    if not 0 <= select.dedup_threshold <= MAX_THRESHOLD:
        raise PresetError(f"preprocess.dedup_threshold 应在 0～{MAX_THRESHOLD} 之间")
    return Preset(source=source, select=select,
                  caption=apply_options(AnimaCaptionOptions(), caption_values, "preprocess"),
                  train=apply_options(TrainSettings(), train, "train"))


def load_preset(name_or_path: str | None) -> Preset:
    """name_or_path 为 None 时用 default 预设，连它也没有就用内置默认。"""
    path = resolve_preset_path(name_or_path)
    if path is None:
        return Preset()
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise PresetError(f"预设 {path} 不是合法的 YAML: {e}") from e
    if not isinstance(document, dict):
        raise PresetError(f"预设 {path} 的顶层应为键值映射")
    sections = ("preprocess", "train")
    if unknown := sorted(set(document) - set(sections)):
        raise PresetError(f"预设 {path} 中有未知的节 {', '.join(unknown)}（可用: {', '.join(sections)}）")
    try:
        return _parse(document, path)
    except PresetError as e:
        raise PresetError(f"预设 {path}: {e}") from e
