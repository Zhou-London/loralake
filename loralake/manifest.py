import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, Required, TypedDict

from .core.buckets import BucketPlan
from .core.errors import LoralakeError
from .core.jsonio import parse_json
from .preprocess.anima import AnimaCaptionOptions
from .preprocess.curation import SelectOptions
from .presets import Preset, PresetError, apply_options
from .train import diffpipe
from .train.layout import RunLayout
from .train.legacy import (with_diffusion_pipe_keys, with_epochs_converted_to_steps, with_one_repeat_unless_recorded,
                           without_removed_settings)
from .train.models import AnimaModels
from .train.settings import TrainSettings
from .visual.settings import VisualSettings

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


class ManifestError(LoralakeError):
    pass


class BucketsJson(TypedDict):
    aspect_ratios: list[float]
    images: list[int]
    batch_size: int
    dropped: int
    mean_crop: float
    uses_of_each_image: NotRequired[int]
    resolutions: NotRequired[list[int]]


class ManifestJson(TypedDict, total=False):
    created_at: str
    preset: str | None
    dataset: Required[str]
    images: int
    include_images: list[str]
    exclude_images: Required[list[str]]
    min_size: int
    dedup: int | bool | None
    add_missing_tags: bool
    caption: Required[dict[str, object]]
    settings: Required[dict[str, object]]
    visual: dict[str, object]
    buckets: Required[BucketsJson]
    models: Required[dict[str, str]]
    diffusion_pipe_commit: str


def _sets_sorted_and_paths_as_text(value: object) -> list[str] | str:
    if isinstance(value, frozenset):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"无法序列化 {type(value).__name__}")


def _as_json[Shape](options: "DataclassInstance", shape: type[Shape]) -> Shape:
    return parse_json(json.dumps(asdict(options), default=_sets_sorted_and_paths_as_text), shape)


def write_manifest(layout: RunLayout, dataset_dir: Path, images: int, preset: Preset, buckets: BucketPlan,
                   models: AnimaModels) -> None:
    manifest: ManifestJson = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "preset": str(preset.source) if preset.source else None,
        "dataset": str(dataset_dir),
        "images": images,
        "include_images": sorted(preset.select.include_images),
        "exclude_images": sorted(preset.select.exclude_images),
        "min_size": preset.select.min_size,
        "dedup": preset.select.dedup,
        "add_missing_tags": preset.select.add_missing_tags,
        "caption": _as_json(preset.caption, dict[str, object]),
        "settings": _as_json(preset.train, dict[str, object]),
        "visual": _as_json(preset.visual, dict[str, object]),
        "buckets": _as_json(buckets, BucketsJson),
        "models": _as_json(models, dict[str, str]),
        "diffusion_pipe_commit": diffpipe.installed_commit(),
    }
    layout.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass(frozen=True)
class RecordedRun:
    preset: Preset
    dataset: Path
    images: int | None
    dit_name: str
    buckets: BucketsJson

    def same_buckets(self, buckets: BucketPlan) -> bool:
        # 以前不记这两项：每张图只用一次，分辨率就是设置里的那一个
        as_recorded_now: BucketsJson = {
            **self.buckets, "uses_of_each_image": self.buckets.get("uses_of_each_image", 1),
            "resolutions": self.buckets.get("resolutions", list(self.preset.train.dataset.resolutions))}
        return _as_json(buckets, BucketsJson) == as_recorded_now


def _recorded_select(manifest: ManifestJson) -> SelectOptions:
    dedup = manifest.get("dedup")
    if dedup is not None and not isinstance(dedup, int):
        raise TypeError(f"dedup 的值 {dedup!r} 无效")
    # 以前开启去重时记的是 pHash 距离上限（可以是 0），关闭时记 null
    was_on = dedup is not None and dedup is not False
    return SelectOptions(include_images=frozenset(manifest.get("include_images", [])),
                         exclude_images=frozenset(manifest["exclude_images"]),
                         min_size=int(manifest.get("min_size", 0)),
                         dedup=was_on,
                         add_missing_tags=manifest.get("add_missing_tags", False))


def _recorded_settings(manifest: ManifestJson) -> TrainSettings:
    buckets = manifest["buckets"]
    steps_per_epoch_when_recorded = sum(count // buckets["batch_size"] for count in buckets["images"])
    settings = with_epochs_converted_to_steps(
        with_one_repeat_unless_recorded(with_diffusion_pipe_keys(without_removed_settings(manifest["settings"]))),
        steps_per_epoch_when_recorded)
    return apply_options(TrainSettings(), settings, "settings")


def read_manifest(layout: RunLayout) -> RecordedRun:
    try:
        manifest = parse_json(layout.manifest.read_text(encoding="utf-8"), ManifestJson)
        preset_file = manifest.get("preset")
        preset = Preset(
            source=Path(preset_file) if preset_file else None,
            select=_recorded_select(manifest),
            caption=apply_options(AnimaCaptionOptions(), manifest["caption"], "caption"),
            train=_recorded_settings(manifest),
            visual=apply_options(VisualSettings(), manifest.get("visual", {}), "visual"),
        )
        return RecordedRun(preset=preset, dataset=Path(manifest["dataset"]), images=manifest.get("images"),
                           dit_name=Path(manifest["models"]["dit"]).name, buckets=manifest["buckets"])
    except (OSError, ValueError, KeyError, TypeError, PresetError) as e:
        raise ManifestError(f"无法读取 {layout.manifest}: {e}") from e
