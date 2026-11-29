"""run.json：一次训练用到的全部设置，写在训练输出目录里。--resume 靠它沿用开始训练时的设置。"""

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..preprocess.anima import AnimaCaptionOptions
from ..preprocess.selection import SelectOptions
from ..presets import Preset, PresetError, apply_options
from . import diffpipe
from .buckets import BucketPlan
from .models import AnimaModels
from .settings import EPOCH_SETTINGS, REMOVED_SETTINGS, TrainSettings

MANIFEST_FILE = "run.json"
# 引入可调阈值之前固定的去重阈值，run.json 里 "dedup": true 的旧训练按它续训
LEGACY_DEDUP_THRESHOLD = 10


class ManifestError(Exception):
    pass


def _json_default(value: object) -> Any:
    if isinstance(value, frozenset):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"无法序列化 {type(value).__name__}")


def _as_json(value: object) -> Any:
    return json.loads(json.dumps(value, default=_json_default))


def write_manifest(run_dir: Path, dataset_dir: Path, images: int, preset: Preset, buckets: BucketPlan,
                   models: AnimaModels) -> None:
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "preset": preset.source,
        "dataset": dataset_dir,
        "images": images,
        "exclude_images": preset.select.exclude_images,
        # 去重的阈值，不去重时是 null
        "dedup": preset.select.dedup_threshold if preset.select.dedup else None,
        "caption": asdict(preset.caption),
        "settings": asdict(preset.train),
        "buckets": asdict(buckets),
        "models": asdict(models),
        "diffusion_pipe_commit": diffpipe.commit(),
    }
    (run_dir / MANIFEST_FILE).write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=_json_default),
                                         encoding="utf-8")


@dataclass(frozen=True)
class RecordedRun:
    """从 run.json 读回来的设置。"""
    preset: Preset  # source 是开始训练时用的预设文件，只用来显示
    dataset: Path
    images: int | str
    dit_name: str
    buckets: Any  # run.json 里的原样

    def same_buckets(self, buckets: BucketPlan) -> bool:
        """现在算出的分桶和开始训练时一样，说明选用的图片没有变。"""
        return _as_json(asdict(buckets)) == self.buckets


def _recorded_select(manifest: dict[str, Any]) -> SelectOptions:
    exclude_images = frozenset(manifest["exclude_images"])
    dedup = manifest.get("dedup")
    if dedup is None or dedup is False:
        return SelectOptions(exclude_images, dedup=False)
    if dedup is True:  # 旧版本只记了开没开，对应当时固定的阈值
        return SelectOptions(exclude_images, dedup_threshold=LEGACY_DEDUP_THRESHOLD)
    if not isinstance(dedup, int):
        raise TypeError(f"dedup 的值 {dedup!r} 无效")
    return SelectOptions(exclude_images, dedup_threshold=dedup)


def _recorded_settings(manifest: dict[str, Any]) -> dict[str, Any]:
    settings = {key: value for key, value in manifest["settings"].items() if key not in REMOVED_SETTINGS}
    if any(key in settings for key in EPOCH_SETTINGS):
        # 改成按步数训练之前开始的训练：按当时每个 epoch 的步数换算，总步数和保存的时刻都不变
        buckets = manifest["buckets"]
        steps_per_epoch = sum(count // buckets["batch_size"] for count in buckets["images"])
        for old, new in EPOCH_SETTINGS.items():
            settings[new] = settings.pop(old) * steps_per_epoch
    return settings


def read_manifest(run_dir: Path) -> RecordedRun:
    path = run_dir / MANIFEST_FILE
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        preset = Preset(
            source=Path(manifest["preset"]) if manifest.get("preset") else None,
            select=_recorded_select(manifest),
            caption=apply_options(AnimaCaptionOptions(), manifest["caption"], "caption"),
            train=apply_options(TrainSettings(), _recorded_settings(manifest), "settings"),
        )
        return RecordedRun(preset=preset, dataset=Path(manifest["dataset"]), images=manifest.get("images", "?"),
                           dit_name=Path(manifest["models"]["dit"]).name, buckets=manifest["buckets"])
    except (OSError, ValueError, KeyError, TypeError, PresetError) as e:
        raise ManifestError(f"无法读取 {path}: {e}") from e
