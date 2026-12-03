import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ..core.errors import LoralakeError
from . import guard
from .buckets import BucketPlan
from .models import AnimaModels

type TomlScalar = str | int | float | bool
type TomlValue = TomlScalar | list[TomlScalar]
type TomlTable = Mapping[str, TomlValue | TomlTable]
type Prompts = tuple[str, ...]


@dataclass(frozen=True)
class TrainSettings:
    rank: int = 32
    learning_rate: float = 2e-5
    steps: int = 2000
    batch_size: int = 4
    resolution: int = 1024
    save_every_steps: int = 200
    optimizer: str = "adamw_optimi"
    weight_decay: float = 0.01
    warmup_steps: int = 0
    llm_adapter_lr: float = 0.0
    timestep_shift: float = 1.0
    caption_dropout: float = 0.0
    gradient_checkpointing: bool = True
    sample_count: int = 0
    sample_prompts: Prompts = ()
    sample_positive: str = "masterpiece, best quality, score_7"
    sample_negative: str = ("worst quality, low quality, score_1, score_2, score_3, artist name, blurry, "
                            "jpeg artifacts, chromatic aberration")
    sample_seeds: tuple[int, ...] = ()
    sample_steps: int = 30
    sample_cfg: float = 4.5
    sample_preload: bool = True
    sample_pause: bool = True
    auto_upload: bool = False

    @property
    def renders_previews(self) -> bool:
        return self.sample_count > 0

    @property
    def pauses_training_for_previews(self) -> bool:
        return self.renders_previews and self.sample_pause

    @property
    def preview_seeds(self) -> list[int]:
        return list(self.sample_seeds) or list(range(1, self.sample_count + 1))


MAX_SEED = 2**32
PAUSE_BASE_SECONDS = 120
PAUSE_SECONDS_PER_SAMPLE = 60
NO_TIMESTEP_SHIFT = 1.0
MINIMUM_OF_INTEGER_SETTING = {"rank": 1, "steps": 1, "batch_size": 1, "resolution": 256, "save_every_steps": 1,
                              "warmup_steps": 0, "sample_count": 0, "sample_steps": 1}
# diffusion-pipe 的 train.py 按名字（不分大小写）认优化器。这里只列带 Kahan 补偿、并且收得下 AdamW 参数
# （lr、betas、weight_decay、eps）的：LoRA 权重是 bf16，diffusion-pipe 的文档说 bf16 训练要有 Kahan 补偿才算正确
OPTIMIZERS = ("adamw_optimi", "StableAdamW", "AdamW8bitKahan")
ADAMW_BETAS: list[TomlScalar] = [0.9, 0.99]
ADAMW_EPS = 1e-8
GRADIENT_CLIPPING = 1.0
WEIGHT_DTYPE = "bfloat16"


class SettingsError(LoralakeError):
    pass


def _is_finite_and(value: float, at_least: float, exclusive: bool = False) -> bool:
    return math.isfinite(value) and (value > at_least if exclusive else value >= at_least)


def check_settings(settings: TrainSettings) -> None:
    for name, minimum in MINIMUM_OF_INTEGER_SETTING.items():
        if (value := getattr(settings, name)) < minimum:
            raise SettingsError(f"{name} 不能小于 {minimum}（现在是 {value}）")
    if not _is_finite_and(settings.learning_rate, 0, exclusive=True):
        raise SettingsError(f"learning_rate 应大于 0（现在是 {settings.learning_rate:g}）")
    if settings.warmup_steps >= settings.steps:
        raise SettingsError(f"warmup_steps（{settings.warmup_steps}）应小于 steps（{settings.steps}）")
    for name in ("weight_decay", "llm_adapter_lr"):
        if not _is_finite_and(value := getattr(settings, name), 0):
            raise SettingsError(f"{name} 不能小于 0（现在是 {value:g}）")
    if not _is_finite_and(settings.timestep_shift, 0, exclusive=True):
        raise SettingsError(f"timestep_shift 应大于 0（现在是 {settings.timestep_shift:g}）")
    if settings.sample_seeds and len(settings.sample_seeds) != settings.sample_count:
        raise SettingsError(f"sample_seeds 写了 {len(settings.sample_seeds)} 个种子，应和 sample_count"
                            f"（{settings.sample_count}）一样多；不写就是 1, 2, 3, ...")
    if out_of_range := [seed for seed in settings.sample_seeds if not 0 <= seed < MAX_SEED]:
        raise SettingsError(f"sample_seeds 里的种子应在 0～{MAX_SEED - 1} 之间（现在有 {out_of_range[0]}）")
    if not _is_finite_and(settings.sample_cfg, 1):
        raise SettingsError(f"sample_cfg 不能小于 1（现在是 {settings.sample_cfg:g}）")
    if not 0 <= settings.caption_dropout <= 1:
        raise SettingsError(f"caption_dropout 应在 0～1 之间（现在是 {settings.caption_dropout:g}）")
    if settings.optimizer.lower() not in {name.lower() for name in OPTIMIZERS}:
        raise SettingsError(f"不支持的 optimizer {settings.optimizer}（可用: {', '.join(OPTIMIZERS)}）")


def _toml_value(value: TomlValue) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    return json.dumps(value, ensure_ascii=False)


def to_toml(table: TomlTable) -> str:
    scalars = "".join(f"{key} = {_toml_value(value)}\n"
                      for key, value in table.items() if not isinstance(value, Mapping))
    sections = [f"[{key}]\n" + to_toml(value) for key, value in table.items() if isinstance(value, Mapping)]
    return "\n".join([scalars, *sections])


def dataset_config(view_dir: Path, settings: TrainSettings, buckets: BucketPlan) -> str:
    general: dict[str, TomlValue] = {
        "resolutions": [settings.resolution],
        "enable_ar_bucket": True,
        "ar_buckets": list(buckets.aspect_ratios),
    }
    directory: dict[str, TomlValue] = {"path": view_dir.as_posix(), "num_repeats": 1}
    return to_toml(general) + "\n[[directory]]\n" + to_toml(directory)


def _model_table(models: AnimaModels, settings: TrainSettings) -> dict[str, TomlValue]:
    table: dict[str, TomlValue] = {
        "type": "anima",
        "transformer_path": models.dit.as_posix(),
        "vae_path": models.vae.as_posix(),
        "llm_path": models.qwen3.as_posix(),
        "dtype": WEIGHT_DTYPE,
        "llm_adapter_lr": settings.llm_adapter_lr,
    }
    if settings.timestep_shift != NO_TIMESTEP_SHIFT:
        table["shift"] = settings.timestep_shift
    return table


def _guard_table(settings: TrainSettings) -> dict[str, TomlValue]:
    table: dict[str, TomlValue] = {guard.CHECKPOINT_EVERY_N_STEPS: settings.save_every_steps}
    if settings.pauses_training_for_previews:
        table[guard.PAUSE_AFTER_SAVE_SECONDS] = PAUSE_BASE_SECONDS + PAUSE_SECONDS_PER_SAMPLE * settings.sample_count
    return table


def training_config(models: AnimaModels, settings: TrainSettings, buckets: BucketPlan, dataset_config_file: Path,
                    checkpoint_dir: Path) -> TomlTable:
    return {
        "output_dir": checkpoint_dir.as_posix(),
        "dataset": dataset_config_file.as_posix(),
        # 训练到 max_steps 结束。diffusion-pipe 还要求填 epochs，练满也会停，所以填一个 max_steps 之前到不了的数
        "epochs": settings.steps // buckets.steps_per_epoch + 1,
        "max_steps": settings.steps,
        "micro_batch_size_per_gpu": settings.batch_size,
        "pipeline_stages": 1,
        "gradient_accumulation_steps": 1,
        "gradient_clipping": GRADIENT_CLIPPING,
        "warmup_steps": settings.warmup_steps,
        "save_every_n_steps": settings.save_every_steps,
        "activation_checkpointing": settings.gradient_checkpointing,
        "uncond_fraction": settings.caption_dropout,
        "save_dtype": WEIGHT_DTYPE,
        "caching_batch_size": settings.batch_size,
        "steps_per_print": 1,
        "model": _model_table(models, settings),
        "adapter": {"type": "lora", "rank": settings.rank, "dtype": WEIGHT_DTYPE},
        "optimizer": {
            "type": settings.optimizer,
            "lr": settings.learning_rate,
            "betas": ADAMW_BETAS,
            "weight_decay": settings.weight_decay,
            "eps": ADAMW_EPS,
        },
        # diffusion-pipe 自己只能按 epoch 或分钟保存训练状态，按步数保存和出预览图时的暂停由 guard.py 做
        guard.CONFIG_TABLE: _guard_table(settings),
    }
