import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from . import guard
from .buckets import BucketPlan
from .models import AnimaModels

TomlScalar = str | int | float | bool
TomlValue = TomlScalar | list[TomlScalar]
TomlTable = Mapping[str, "TomlValue | TomlTable"]


@dataclass(frozen=True)
class TrainSettings:
    rank: int = 32
    learning_rate: float = 2e-5
    # 训练的总步数，一步是一个 batch 的一次权重更新
    steps: int = 2000
    batch_size: int = 4
    resolution: int = 1024
    # 每隔多少步保存一次 LoRA 和训练状态；训练结束时不管到没到间隔都会保存
    save_every_steps: int = 200
    optimizer: str = "adamw_optimi"
    weight_decay: float = 0.01
    # 开头这么多步里学习率从接近 0 线性升到 learning_rate，0 是不预热
    warmup_steps: int = 0
    # Anima 的 LLM adapter（把 Qwen3 的文本特征交给扩散模型之前处理一遍的部分）的学习率，0 是不训练它
    llm_adapter_lr: float = 0.0
    # 时间步偏移：大于 1 时多训练噪声大的时间步，1 是不偏移
    timestep_shift: float = 1.0
    caption_dropout: float = 0.0
    gradient_checkpointing: bool = True
    # 每次保存 LoRA 后用它出几张预览图（preview.py），0 是不出图
    sample_count: int = 0
    # 预览图的正向提示词，轮流使用；不写就从训练集的 caption 里固定挑几条
    sample_prompts: tuple[str, ...] = ()
    # 加在每条正向提示词前面的共用部分，放质量词；留空就是不加
    sample_positive: str = "masterpiece, best quality, score_7"
    # 预览图的负向提示词，所有图共用；默认是 Anima 模型卡推荐的那一条，留空就是不用负向提示词
    sample_negative: str = ("worst quality, low quality, score_1, score_2, score_3, artist name, blurry, "
                            "jpeg artifacts, chromatic aberration")
    # 每张预览图的种子，要写就正好写 sample_count 个；不写就是 1, 2, 3, ...
    sample_seeds: tuple[int, ...] = ()
    sample_steps: int = 30
    sample_cfg: float = 4.5
    # 训练一开始就把出图用的模型加载好并一直留在内存里，每次出图不用重新加载（多占约 6 GB 内存，显存只在
    # 出图的那一会儿占用）。关掉就是每次出图临时加载、出完释放
    sample_preload: bool = True
    # 出预览图时让训练停在两步之间等着，图出完再继续，出图和训练不抢显存；关掉就是两边同时进行
    sample_pause: bool = True
    # 每次保存 LoRA 和训练状态后，在后台把训练输出上传到 HF_REPO（同 llk --upload <名字>）
    auto_upload: bool = False


# 已经不用的设置，旧的预设和 run.json 里可能还有，读到时忽略：
# checkpoint_every_minutes —— 训练状态改为和 LoRA 一起按 save_every_steps 保存
REMOVED_SETTINGS = frozenset({"checkpoint_every_minutes"})
# 改成按步数训练之前的设置 → 现在对应的设置。预设里读到时报错提示改写；
# run.json 里读到时按当时每个 epoch 的步数换算（manifest.py）
EPOCH_SETTINGS = {"epochs": "steps", "save_every_epochs": "save_every_steps"}

MAX_SEED = 2**32
# 训练暂停等预览图的时间上限（秒）：固定的一段（出图进程可能还在加载模型）加上每张图的时间，留足余量
PAUSE_BASE_SECONDS = 120
PAUSE_SECONDS_PER_SAMPLE = 60
# 整数设置的下限
MINIMUMS = {"rank": 1, "steps": 1, "batch_size": 1, "resolution": 256, "save_every_steps": 1, "warmup_steps": 0,
            "sample_count": 0, "sample_steps": 1}
# training_config 给优化器传的是 AdamW 的参数（lr、betas、weight_decay、eps），只有这些优化器收得下。
# 前五个是 diffusion-pipe 的 train.py 里按名字（不分大小写）认的，Prodigy 来自 pytorch-optimizer，名字区分大小写
ADAMW_OPTIMIZERS = ("adamw_optimi", "AdamW", "AdamW8bit", "AdamW8bitKahan", "StableAdamW")
PRODIGY = "Prodigy"
# Prodigy 自己估计步长，learning_rate 只是乘在上面的倍率，照 AdamW 的习惯填 1e-5 量级就等于不训练
PRODIGY_MIN_LEARNING_RATE = 0.1


class SettingsError(Exception):
    pass


def check_settings(settings: TrainSettings) -> None:
    """取值会让 diffusion-pipe 出错或白训练时抛 SettingsError。命令行选项自带范围检查，预设里写的值靠这里。"""
    for name, minimum in MINIMUMS.items():
        if (value := getattr(settings, name)) < minimum:
            raise SettingsError(f"{name} 不能小于 {minimum}（现在是 {value}）")
    if not (math.isfinite(settings.learning_rate) and settings.learning_rate > 0):
        raise SettingsError(f"learning_rate 应大于 0（现在是 {settings.learning_rate:g}）")
    if settings.warmup_steps >= settings.steps:
        raise SettingsError(f"warmup_steps（{settings.warmup_steps}）应小于 steps（{settings.steps}）")
    for name in ("weight_decay", "llm_adapter_lr"):
        if not (math.isfinite(value := getattr(settings, name)) and value >= 0):
            raise SettingsError(f"{name} 不能小于 0（现在是 {value:g}）")
    if not (math.isfinite(settings.timestep_shift) and settings.timestep_shift > 0):
        raise SettingsError(f"timestep_shift 应大于 0（现在是 {settings.timestep_shift:g}）")
    if settings.sample_seeds and len(settings.sample_seeds) != settings.sample_count:
        raise SettingsError(f"sample_seeds 写了 {len(settings.sample_seeds)} 个种子，应和 sample_count"
                            f"（{settings.sample_count}）一样多；不写就是 1, 2, 3, ...")
    if bad := [seed for seed in settings.sample_seeds if not 0 <= seed < MAX_SEED]:
        raise SettingsError(f"sample_seeds 里的种子应在 0～{MAX_SEED - 1} 之间（现在有 {bad[0]}）")
    if not (math.isfinite(settings.sample_cfg) and settings.sample_cfg >= 1):
        raise SettingsError(f"sample_cfg 不能小于 1（现在是 {settings.sample_cfg:g}）")
    if not 0 <= settings.caption_dropout <= 1:
        raise SettingsError(f"caption_dropout 应在 0～1 之间（现在是 {settings.caption_dropout:g}）")
    optimizer = settings.optimizer.lower()
    if optimizer == PRODIGY.lower():
        if settings.learning_rate < PRODIGY_MIN_LEARNING_RATE:
            raise SettingsError(f"optimizer 用 {PRODIGY} 时 learning_rate 是步长的倍率，应设为 1"
                                f"（现在是 {settings.learning_rate:g}）")
    elif optimizer not in {name.lower() for name in ADAMW_OPTIMIZERS}:
        raise SettingsError(f"不支持的 optimizer {settings.optimizer}（可用: {', '.join([*ADAMW_OPTIMIZERS, PRODIGY])}）")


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


def training_config(models: AnimaModels, settings: TrainSettings, buckets: BucketPlan, dataset_config_file: Path,
                    checkpoint_dir: Path) -> TomlTable:
    model: dict[str, TomlValue] = {
        "type": "anima",
        "transformer_path": models.dit.as_posix(),
        "vae_path": models.vae.as_posix(),
        "llm_path": models.qwen3.as_posix(),
        "dtype": "bfloat16",
        "llm_adapter_lr": settings.llm_adapter_lr,
    }
    if settings.timestep_shift != 1:
        model["shift"] = settings.timestep_shift
    guard_options: dict[str, TomlValue] = {guard.CHECKPOINT_EVERY: settings.save_every_steps}
    if settings.sample_count and settings.sample_pause:
        # 每次保存后最多等这么久的预览图；正常情况下一张图十几秒以内
        guard_options[guard.PAUSE_TIMEOUT] = PAUSE_BASE_SECONDS + PAUSE_SECONDS_PER_SAMPLE * settings.sample_count
    return {
        "output_dir": checkpoint_dir.as_posix(),
        "dataset": dataset_config_file.as_posix(),
        # 训练到 max_steps 结束。diffusion-pipe 还要求填 epochs，练满也会停，所以填一个 max_steps 之前到不了的数
        "epochs": settings.steps // buckets.steps_per_epoch + 1,
        "max_steps": settings.steps,
        "micro_batch_size_per_gpu": settings.batch_size,
        "pipeline_stages": 1,
        "gradient_accumulation_steps": 1,
        "gradient_clipping": 1.0,
        "warmup_steps": settings.warmup_steps,
        "save_every_n_steps": settings.save_every_steps,
        "activation_checkpointing": settings.gradient_checkpointing,
        "uncond_fraction": settings.caption_dropout,
        "save_dtype": "bfloat16",
        "caching_batch_size": settings.batch_size,
        "steps_per_print": 1,
        "model": model,
        "adapter": {"type": "lora", "rank": settings.rank, "dtype": "bfloat16"},
        "optimizer": {
            "type": PRODIGY if settings.optimizer.lower() == PRODIGY.lower() else settings.optimizer,
            "lr": settings.learning_rate,
            "betas": [0.9, 0.99],
            "weight_decay": settings.weight_decay,
            "eps": 1e-8,
        },
        # diffusion-pipe 自己只能按 epoch 或分钟保存训练状态（优化器、数据进度），按步数保存由 guard.py 做。
        # 训练状态和 LoRA 同时保存，用于续训和出现 NaN 时回退；只保留最新一份，见 diffpipe.prune_training_state
        # 开了预览图并且出图时暂停训练的话，还有等预览图的时间上限
        guard.CONFIG_TABLE: guard_options,
    }
