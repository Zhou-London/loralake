import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Required, TypedDict

from .core.errors import LoralakeError
from .core.jsonio import parse_json
from .preprocess.anima import AnimaCaptionOptions
from .preprocess.selection import SelectOptions
from .presets import Preset, PresetError, apply_options
from .train import diffpipe
from .train.buckets import BucketPlan
from .train.layout import RunLayout
from .train.legacy import (
    DEDUP_THRESHOLD_BEFORE_IT_WAS_CONFIGURABLE,
    with_epochs_converted_to_steps,
    without_removed_settings,
)
from .train.models import AnimaModels
from .train.settings import TrainSettings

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


class ManifestJson(TypedDict, total=False):
    created_at: str
    preset: str | None
    dataset: Required[str]
    images: int
    exclude_images: Required[list[str]]
    dedup: int | bool | None
    caption: Required[dict[str, object]]
    settings: Required[dict[str, object]]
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
        "exclude_images": sorted(preset.select.exclude_images),
        "dedup": preset.select.dedup_threshold if preset.select.dedup else None,
        "caption": _as_json(preset.caption, dict[str, object]),
        "settings": _as_json(preset.train, dict[str, object]),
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
        return _as_json(buckets, BucketsJson) == self.buckets


def _recorded_select(manifest: ManifestJson) -> SelectOptions:
    exclude_images = frozenset(manifest["exclude_images"])
    dedup = manifest.get("dedup")
    if dedup is None or dedup is False:
        return SelectOptions(exclude_images, dedup=False)
    if dedup is True:
        return SelectOptions(exclude_images, dedup_threshold=DEDUP_THRESHOLD_BEFORE_IT_WAS_CONFIGURABLE)
    if not isinstance(dedup, int):
        raise TypeError(f"dedup 的值 {dedup!r} 无效")
    return SelectOptions(exclude_images, dedup_threshold=dedup)


def _recorded_settings(manifest: ManifestJson) -> TrainSettings:
    buckets = manifest["buckets"]
    steps_per_epoch_when_recorded = sum(count // buckets["batch_size"] for count in buckets["images"])
    settings = with_epochs_converted_to_steps(without_removed_settings(manifest["settings"]),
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
        )
        return RecordedRun(preset=preset, dataset=Path(manifest["dataset"]), images=manifest.get("images"),
                           dit_name=Path(manifest["models"]["dit"]).name, buckets=manifest["buckets"])
    except (OSError, ValueError, KeyError, TypeError, PresetError) as e:
        raise ManifestError(f"无法读取 {layout.manifest}: {e}") from e
