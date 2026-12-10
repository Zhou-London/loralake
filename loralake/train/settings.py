import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from operator import attrgetter
from pathlib import Path
from typing import Literal

from ..core.buckets import (DEFAULT_RESOLUTIONS, MAX_BUCKETS, SIZE_MULTIPLE, BucketPlan, buckets_for_ratios,
                            plan_buckets)
from ..core.errors import LoralakeError
from . import guard
from .models import AnimaModels

type TomlScalar = str | int | float | bool
type TomlValue = TomlScalar | list[TomlScalar]
type TomlTable = Mapping[str, TomlValue | TomlTable]
type Prompts = tuple[str, ...]
type CountOrAuto = int | Literal["auto"]
type SelectiveCheckpointingLevel = Literal[
    "selective:1", "selective:2", "selective:3", "selective:4", "selective:5", "selective:6",
]
type ActivationCheckpointing = bool | Literal["selective"] | SelectiveCheckpointingLevel

AUTO: Literal["auto"] = "auto"
SELECTIVE_CHECKPOINTING: Literal["selective"] = "selective"
SELECTIVE_CHECKPOINT_MIN_LEVEL = 1
SELECTIVE_CHECKPOINT_MAX_LEVEL = 6
SELECTIVE_CHECKPOINT_LEVELS: tuple[SelectiveCheckpointingLevel, ...] = (
    "selective:1", "selective:2", "selective:3", "selective:4", "selective:5", "selective:6",
)
ACTIVATION_CHECKPOINTING_MODES: tuple[ActivationCheckpointing, ...] = (
    False, True, SELECTIVE_CHECKPOINTING, *SELECTIVE_CHECKPOINT_LEVELS,
)


class SettingsError(LoralakeError):
    pass


@dataclass(frozen=True)
class Repeats:
    num_repeats: int
    cache_shuffle_num: int

    @property
    def captions_of_each_image(self) -> int:
        return max(self.cache_shuffle_num, 1)

    @property
    def uses_of_each_image(self) -> int:
        return self.num_repeats * self.captions_of_each_image


@dataclass(frozen=True)
class DatasetSettings:
    # 写几个，每个 epoch 就把所有图过几遍，每个分辨率各一遍
    resolutions: tuple[int, ...] = DEFAULT_RESOLUTIONS
    # diffusion-pipe 把每个桶的「图片数 × num_repeats × cache_shuffle_num」截到 batch 的整数倍，
    # 两者的乘积是 batch 的倍数时不丢图。auto 就取刚好做到这一点的值
    num_repeats: CountOrAuto = AUTO
    cache_shuffle_num: CountOrAuto = 0
    # 在线编码文本（model.cache_text_embeddings = false）时每一步动态随机打乱普通 tag、随机丢弃普通 tag
    shuffle_tags: bool = False
    tag_dropout: float = 0.0
    white_bg_loss_weight: float = 1.0
    # 自动分桶的桶数上限、每桶最少图片数（小于它时自动并入最近邻桶），或直接手动指定宽高比列表
    max_buckets: int = MAX_BUCKETS
    min_bucket_size: int = 0
    ar_buckets: tuple[float, ...] = ()

    def repeats_with(self, batch_size: int) -> Repeats:
        cache_shuffle_num = batch_size if self.cache_shuffle_num == AUTO else self.cache_shuffle_num
        if cache_shuffle_num < 0:
            raise SettingsError(f"dataset.cache_shuffle_num must be >= 0 (got {cache_shuffle_num})")
        captions = max(cache_shuffle_num, 1)
        num_repeats = batch_size // math.gcd(captions, batch_size) if self.num_repeats == AUTO else self.num_repeats
        if num_repeats < 1:
            raise SettingsError(f"dataset.num_repeats must be >= 1 (got {num_repeats})")
        return Repeats(num_repeats, cache_shuffle_num)


NO_SHIFT = 1.0
# ComfyUI 中 Anima 底模的推理时间步偏移是 3.0，训练采样与它对齐可把更多步数留给决定构图和造型的高噪区间
DEFAULT_SHIFT = 3.0
DEFAULT_LR_SCHEDULER = "constant"
LR_SCHEDULERS = ("constant", "cosine", "linear")


@dataclass(frozen=True)
class ModelSettings:
    llm_adapter_lr: float = 0.0
    shift: float = DEFAULT_SHIFT
    flux_shift: bool = False
    cache_text_embeddings: bool = True
    fp8_matmul: bool = False


@dataclass(frozen=True)
class AdapterSettings:
    rank: int = 32
    # 训练时 LoRA 权重的精度，优化器的状态跟着它。保存出来的 LoRA 总是 bf16，前向计算也总是 bf16
    dtype: str = "bfloat16"
    # 按模块名子串或正则排除不挂 LoRA 的线性层，例如排除纯时间步调制的 adaln_modulation 防止底模全局色调漂移
    exclude_modules: tuple[str, ...] = ()


@dataclass(frozen=True)
class OptimizerSettings:
    type: str = "adamw_optimi"
    lr: float = 2e-5
    weight_decay: float = 0.01
    # 只有 Prodigy 用：它估计出来的步长乘上这个数。Prodigy 的作者建议学习率一直留在 1，嫌步子大了小了就调它
    d_coef: float = 1.0

    @property
    def estimates_step_size(self) -> bool:
        return _is_same_optimizer(self.type, PRODIGY)


# 除了 attention_backend、sample_* 和 auto_upload，键名和所在的表都和 diffusion-pipe 的配置文件一样
# （dataset 对应它的数据集配置）
@dataclass(frozen=True)
class TrainSettings:
    max_steps: int = 2000
    micro_batch_size_per_gpu: int = 4
    gradient_accumulation_steps: int = 1
    warmup_steps: int = 0
    lr_scheduler: str = DEFAULT_LR_SCHEDULER
    ema_decay: float = 0.0
    huber_delta: float = 0.0
    save_every_n_steps: int = 200
    activation_checkpointing: ActivationCheckpointing = True
    activation_checkpoint_interval: int = 1
    uncond_fraction: float = 0.0
    compile: bool = False
    compile_dynamic: bool = True
    dataset: DatasetSettings = field(default_factory=DatasetSettings)
    model: ModelSettings = field(default_factory=ModelSettings)
    adapter: AdapterSettings = field(default_factory=AdapterSettings)
    optimizer: OptimizerSettings = field(default_factory=OptimizerSettings)
    attention_backend: str = guard.FLASH_ATTENTION
    sample_count: int = 0
    sample_start_step: int = 0
    sample_baseline: bool = True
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
    def batch_size(self) -> int:
        return self.micro_batch_size_per_gpu * self.gradient_accumulation_steps

    @property
    def repeats(self) -> Repeats:
        raw = self.dataset.repeats_with(self.batch_size)
        if not self.model.cache_text_embeddings and raw.cache_shuffle_num > 0:
            # 在线编码文本时不预先生成多份静态 caption 缓存，直接把总重复次数折算进 num_repeats
            return Repeats(num_repeats=raw.uses_of_each_image, cache_shuffle_num=0)
        return raw

    @property
    def renders_previews(self) -> bool:
        return self.sample_count > 0 and self.sample_start_step <= self.max_steps

    @property
    def renders_baseline_previews(self) -> bool:
        return self.renders_previews and self.sample_baseline

    def renders_previews_at(self, step: int) -> bool:
        return self.sample_count > 0 and step >= self.sample_start_step

    @property
    def pauses_training_for_previews(self) -> bool:
        return self.renders_previews and self.sample_pause and self.sample_start_step < self.max_steps

    @property
    def preview_seeds(self) -> list[int]:
        return list(self.sample_seeds) or list(range(1, self.sample_count + 1))


MAX_SEED = 2**32
PAUSE_BASE_SECONDS = 120
PAUSE_SECONDS_PER_SAMPLE = 60
MINIMUM_RESOLUTION = 256
# 分辨率再多 diffusion-pipe 就拒绝启动，除非加 --i_know_what_i_am_doing
MAXIMUM_RESOLUTIONS = 3
MAXIMUM_AR_BUCKETS = 16
MINIMUM_OF_INTEGER_SETTING = {
    "adapter.rank": 1, "max_steps": 1, "micro_batch_size_per_gpu": 1, "gradient_accumulation_steps": 1,
    "save_every_n_steps": 1, "activation_checkpoint_interval": 1, "warmup_steps": 0, "sample_count": 0,
    "sample_start_step": 0, "sample_steps": 1, "dataset.min_bucket_size": 0,
}
# diffusion-pipe 的 train.py 按名字（不分大小写）认前三个优化器。它们带 Kahan 补偿、收得下 AdamW 的参数
# （lr、betas、weight_decay、eps）：LoRA 权重是 bf16，diffusion-pipe 的文档说 bf16 训练要有 Kahan 补偿才算正确。
# Prodigy 是 train.py 按名字原样从 pytorch_optimizer 包里取的，大小写要一字不差；它没有 Kahan 补偿，
# 所以只让它训练 float32 的 LoRA 权重
PRODIGY = "Prodigy"
OPTIMIZERS = ("adamw_optimi", "StableAdamW", "AdamW8bitKahan", PRODIGY)
# 这两个是 optimi 的优化器，有 foreach 参数：对全部参数成批更新，结果和逐个更新逐位相同
OPTIMIZERS_WITH_FOREACH = ("adamw_optimi", "StableAdamW")
ADAMW_BETAS: list[TomlScalar] = [0.9, 0.99]
ADAMW_EPS = 1e-8
GRADIENT_CLIPPING = 1.0
WEIGHT_DTYPE = "bfloat16"
FULL_PRECISION_DTYPE = "float32"
# adapter.dtype 的取值，写法和 diffusion-pipe 的配置文件一样
ADAPTER_DTYPES = (WEIGHT_DTYPE, FULL_PRECISION_DTYPE)
# Prodigy 自己估计步长，学习率只是这个步长的倍数；作者建议一直用 1
PRODIGY_LR = 1.0


def _is_finite_and(value: float, at_least: float, exclusive: bool = False) -> bool:
    return math.isfinite(value) and (value > at_least if exclusive else value >= at_least)


def _is_same_optimizer(name: str, other: str) -> bool:
    return name.lower() == other.lower()


def _check_resolutions(resolutions: tuple[int, ...]) -> None:
    if not 1 <= len(resolutions) <= MAXIMUM_RESOLUTIONS:
        raise SettingsError(f"dataset.resolutions expects 1..{MAXIMUM_RESOLUTIONS} values (got {list(resolutions)})")
    if min(resolutions) < MINIMUM_RESOLUTION:
        raise SettingsError(f"dataset.resolutions must be >= {MINIMUM_RESOLUTION} (got {min(resolutions)})")
    in_order = sorted(resolutions)
    for lower, higher in zip(in_order, in_order[1:]):
        if higher - lower < SIZE_MULTIPLE:
            raise SettingsError(
                f"dataset.resolutions values must differ by at least {SIZE_MULTIPLE} (got {lower} and {higher})"
            )


def _check_exclude_modules(patterns: tuple[str, ...]) -> None:
    for pattern in patterns:
        if not pattern.strip():
            raise SettingsError("adapter.exclude_modules cannot contain empty strings")
        try:
            re.compile(pattern)
        except re.error as e:
            raise SettingsError(f"invalid regex in adapter.exclude_modules ({pattern!r}): {e}") from e


def check_settings(settings: TrainSettings) -> None:
    for name, minimum in MINIMUM_OF_INTEGER_SETTING.items():
        if (value := attrgetter(name)(settings)) < minimum:
            raise SettingsError(f"{name} must be >= {minimum} (got {value})")
    settings.repeats
    _check_resolutions(settings.dataset.resolutions)
    _check_exclude_modules(settings.adapter.exclude_modules)
    if not 1 <= settings.dataset.max_buckets <= MAXIMUM_AR_BUCKETS:
        raise SettingsError(f"dataset.max_buckets must be within 1..{MAXIMUM_AR_BUCKETS} (got {settings.dataset.max_buckets})")
    if len(settings.dataset.ar_buckets) > MAXIMUM_AR_BUCKETS:
        raise SettingsError(
            f"dataset.ar_buckets supports at most {MAXIMUM_AR_BUCKETS} ratios (got {len(settings.dataset.ar_buckets)})"
        )
    if bad_ratios := [r for r in settings.dataset.ar_buckets if not _is_finite_and(r, 0, exclusive=True)]:
        raise SettingsError(f"dataset.ar_buckets ratios must be > 0 (got {bad_ratios[0]:g})")
    if not (math.isfinite(settings.dataset.tag_dropout) and 0 <= settings.dataset.tag_dropout < 1):
        raise SettingsError(f"dataset.tag_dropout must be in [0, 1) (got {settings.dataset.tag_dropout:g})")
    if not (math.isfinite(settings.dataset.white_bg_loss_weight) and 0 < settings.dataset.white_bg_loss_weight <= 1):
        raise SettingsError(
            f"dataset.white_bg_loss_weight must be in (0, 1] (got {settings.dataset.white_bg_loss_weight:g})"
        )
    if settings.model.cache_text_embeddings and (settings.dataset.shuffle_tags or settings.dataset.tag_dropout > 0):
        raise SettingsError(
            "dataset.shuffle_tags and dataset.tag_dropout require online text encoding; "
            "set model.cache_text_embeddings: false"
        )
    if not _is_finite_and(settings.optimizer.lr, 0, exclusive=True):
        raise SettingsError(f"optimizer.lr must be > 0 (got {settings.optimizer.lr:g})")
    if settings.warmup_steps >= settings.max_steps:
        raise SettingsError(f"warmup_steps ({settings.warmup_steps}) must be < max_steps ({settings.max_steps})")
    if settings.lr_scheduler not in LR_SCHEDULERS:
        raise SettingsError(f"unsupported lr_scheduler: {settings.lr_scheduler} (valid: {', '.join(LR_SCHEDULERS)})")
    if not (math.isfinite(settings.ema_decay) and 0 <= settings.ema_decay < 1):
        raise SettingsError(f"ema_decay must be in [0, 1) (got {settings.ema_decay:g})")
    for name in ("optimizer.weight_decay", "model.llm_adapter_lr", "huber_delta"):
        if not _is_finite_and(value := attrgetter(name)(settings), 0):
            raise SettingsError(f"{name} must be >= 0 (got {value:g})")
    if settings.adapter.dtype not in ADAPTER_DTYPES:
        raise SettingsError(f"unsupported adapter.dtype: {settings.adapter.dtype} (valid: {', '.join(ADAPTER_DTYPES)})")
    if settings.optimizer.estimates_step_size and settings.adapter.dtype != FULL_PRECISION_DTYPE:
        raise SettingsError(
            f"{PRODIGY} lacks Kahan summation and cannot train {settings.adapter.dtype} LoRA weights; "
            f"set adapter.dtype: {FULL_PRECISION_DTYPE} or choose another optimizer"
        )
    if not _is_finite_and(settings.optimizer.d_coef, 0, exclusive=True):
        raise SettingsError(f"optimizer.d_coef must be > 0 (got {settings.optimizer.d_coef:g})")
    if settings.optimizer.estimates_step_size and settings.model.llm_adapter_lr > 0:
        raise SettingsError(
            f"{PRODIGY} shares one step size across all parameters; "
            f"set model.llm_adapter_lr: 0 (got {settings.model.llm_adapter_lr:g}) or choose another optimizer"
        )
    if not _is_finite_and(settings.model.shift, 0, exclusive=True):
        raise SettingsError(f"model.shift must be > 0 (got {settings.model.shift:g})")
    if settings.sample_seeds and len(settings.sample_seeds) != settings.sample_count:
        raise SettingsError(
            f"sample_seeds length ({len(settings.sample_seeds)}) must match sample_count ({settings.sample_count})"
        )
    if out_of_range := [seed for seed in settings.sample_seeds if not 0 <= seed < MAX_SEED]:
        raise SettingsError(f"sample_seeds values must be in 0..{MAX_SEED - 1} (got {out_of_range[0]})")
    if not _is_finite_and(settings.sample_cfg, 1):
        raise SettingsError(f"sample_cfg must be >= 1 (got {settings.sample_cfg:g})")
    if not (math.isfinite(settings.uncond_fraction) and 0 <= settings.uncond_fraction <= 1):
        raise SettingsError(f"uncond_fraction must be in 0..1 (got {settings.uncond_fraction:g})")
    if not any(_is_same_optimizer(settings.optimizer.type, name) for name in OPTIMIZERS):
        raise SettingsError(f"unsupported optimizer.type: {settings.optimizer.type} (valid: {', '.join(OPTIMIZERS)})")
    if settings.attention_backend not in guard.ATTENTION_BACKENDS:
        raise SettingsError(
            f"unsupported attention_backend: {settings.attention_backend} "
            f"(valid: {', '.join(guard.ATTENTION_BACKENDS)})"
        )
    if settings.activation_checkpointing not in ACTIVATION_CHECKPOINTING_MODES:
        raise SettingsError(
            f"unsupported activation_checkpointing: {settings.activation_checkpointing!r} "
            f"(valid: false, true, {SELECTIVE_CHECKPOINTING}, "
            f"{SELECTIVE_CHECKPOINTING}:{SELECTIVE_CHECKPOINT_MIN_LEVEL}..{SELECTIVE_CHECKPOINT_MAX_LEVEL})"
        )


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


def plan_dataset_buckets(aspect_ratios: Iterable[float], settings: TrainSettings) -> BucketPlan:
    ds = settings.dataset
    if ds.ar_buckets:
        return buckets_for_ratios(aspect_ratios, ds.ar_buckets, settings.batch_size, settings.repeats.uses_of_each_image,
                                  ds.resolutions)
    return plan_buckets(aspect_ratios, settings.batch_size, settings.repeats.uses_of_each_image, ds.resolutions,
                        max_buckets=ds.max_buckets, min_bucket_size=ds.min_bucket_size)


def dataset_config(view_dir: Path, settings: TrainSettings, buckets: BucketPlan) -> str:
    repeats = settings.repeats
    general: dict[str, TomlValue] = {
        "resolutions": list(settings.dataset.resolutions),
        "enable_ar_bucket": True,
        "ar_buckets": list(buckets.aspect_ratios),
        "num_repeats": repeats.num_repeats,
        "cache_shuffle_num": repeats.cache_shuffle_num,
    }
    if settings.dataset.shuffle_tags:
        general["shuffle_tags"] = True
    if settings.dataset.tag_dropout > 0:
        general["tag_dropout"] = settings.dataset.tag_dropout
    directory: dict[str, TomlValue] = {"path": view_dir.as_posix()}
    if settings.dataset.white_bg_loss_weight < 1.0:
        masks_dir = view_dir / f".masks_w{int(round(settings.dataset.white_bg_loss_weight * 100)):03d}"
        if masks_dir.is_dir() and any(masks_dir.iterdir()):
            directory["mask_path"] = masks_dir.as_posix()
    return to_toml(general) + "\n[[directory]]\n" + to_toml(directory)


def _model_table(models: AnimaModels, settings: ModelSettings) -> dict[str, TomlValue]:
    table: dict[str, TomlValue] = {
        "type": "anima",
        "transformer_path": models.dit.as_posix(),
        "vae_path": models.vae.as_posix(),
        "llm_path": models.qwen3.as_posix(),
        "dtype": WEIGHT_DTYPE,
        "llm_adapter_lr": settings.llm_adapter_lr,
    }
    if settings.flux_shift:
        table["flux_shift"] = True
    elif settings.shift != NO_SHIFT:
        table["shift"] = settings.shift
    if not settings.cache_text_embeddings:
        table["cache_text_embeddings"] = False
    if settings.fp8_matmul:
        table["fp8_matmul"] = True
    return table


def _adapter_table(settings: AdapterSettings) -> dict[str, TomlValue]:
    table: dict[str, TomlValue] = {"type": "lora", "rank": settings.rank, "dtype": settings.dtype}
    if settings.exclude_modules:
        table["exclude_modules"] = list(settings.exclude_modules)
    return table


def _optimizer_table(settings: OptimizerSettings) -> dict[str, TomlValue]:
    table: dict[str, TomlValue] = {
        "type": settings.type,
        "lr": settings.lr,
        "betas": ADAMW_BETAS,
        "weight_decay": settings.weight_decay,
        "eps": ADAMW_EPS,
    }
    if settings.estimates_step_size:
        # safeguard_warmup 和 bias_correction 是 Prodigy 的作者对训练扩散模型的建议（官方 README 里叫
        # use_bias_correction）；前者还让 warmup_steps 不至于使它把步长估大
        table.update({"type": PRODIGY, "lr": PRODIGY_LR, "d_coef": settings.d_coef, "safeguard_warmup": True,
                      "bias_correction": True})
    if any(_is_same_optimizer(settings.type, name) for name in OPTIMIZERS_WITH_FOREACH):
        table["foreach"] = True
    return table


def _guard_table(settings: TrainSettings) -> dict[str, TomlValue]:
    table: dict[str, TomlValue] = {guard.CHECKPOINT_EVERY_N_STEPS: settings.save_every_n_steps,
                                   guard.ATTENTION_BACKEND: settings.attention_backend}
    if settings.pauses_training_for_previews:
        table[guard.PAUSE_AFTER_SAVE_SECONDS] = PAUSE_BASE_SECONDS + PAUSE_SECONDS_PER_SAMPLE * settings.sample_count
        if settings.sample_start_step > 0:
            table[guard.SAMPLE_START_STEP] = settings.sample_start_step
    return table


def training_config(models: AnimaModels, settings: TrainSettings, buckets: BucketPlan, dataset_config_file: Path,
                    checkpoint_dir: Path) -> TomlTable:
    table: dict[str, TomlValue | TomlTable] = {
        "output_dir": checkpoint_dir.as_posix(),
        "dataset": dataset_config_file.as_posix(),
        # 训练到 max_steps 结束。diffusion-pipe 还要求填 epochs，练满也会停，所以填一个 max_steps 之前到不了的数
        "epochs": settings.max_steps // buckets.steps_per_epoch + 1,
        "max_steps": settings.max_steps,
        "micro_batch_size_per_gpu": settings.micro_batch_size_per_gpu,
        "pipeline_stages": 1,
        "gradient_accumulation_steps": settings.gradient_accumulation_steps,
        "gradient_clipping": GRADIENT_CLIPPING,
        "warmup_steps": settings.warmup_steps,
        "save_every_n_steps": settings.save_every_n_steps,
        "activation_checkpointing": settings.activation_checkpointing,
        "uncond_fraction": settings.uncond_fraction,
        "compile": settings.compile,
        "save_dtype": WEIGHT_DTYPE,
        "caching_batch_size": settings.micro_batch_size_per_gpu,
        "steps_per_print": 1,
    }
    if settings.lr_scheduler != DEFAULT_LR_SCHEDULER:
        table["lr_scheduler"] = settings.lr_scheduler
    if settings.activation_checkpoint_interval > 1:
        table["activation_checkpoint_interval"] = settings.activation_checkpoint_interval
    if not settings.compile_dynamic:
        table["compile_dynamic"] = False
    if settings.ema_decay > 0:
        table["ema_decay"] = settings.ema_decay
    if settings.huber_delta > 0:
        table["huber_delta"] = settings.huber_delta
    table["model"] = _model_table(models, settings.model)
    # 保存出来的 LoRA 不跟着 adapter.dtype 变：diffusion-pipe 保存时按上面的 save_dtype 转
    table["adapter"] = _adapter_table(settings.adapter)
    table["optimizer"] = _optimizer_table(settings.optimizer)
    table[guard.CONFIG_TABLE] = _guard_table(settings)
    return table
