import math
from collections.abc import Mapping
from typing import TypeGuard

REMOVED_SETTINGS = frozenset({"checkpoint_every_minutes"})
LEGACY_CACHE_SHUFFLE_KEY = "cache_shuffle_num"
AUTO_VALUE = "auto"
STEP_SETTING_THAT_REPLACED = {"epochs": "max_steps", "save_every_epochs": "save_every_n_steps"}
# 以前自己起名的设置 → 现在用的 diffusion-pipe 的键，点号前面是它所在的表
DIFFUSION_PIPE_KEY_THAT_REPLACED = {
    "rank": "adapter.rank",
    "learning_rate": "optimizer.lr",
    "optimizer": "optimizer.type",
    "weight_decay": "optimizer.weight_decay",
    "llm_adapter_lr": "model.llm_adapter_lr",
    "timestep_shift": "model.shift",
    "resolution": "dataset.resolutions",
    "steps": "max_steps",
    "batch_size": "micro_batch_size_per_gpu",
    "save_every_steps": "save_every_n_steps",
    "caption_dropout": "uncond_fraction",
    "gradient_checkpointing": "activation_checkpointing",
}
LIST_SETTINGS_THAT_REPLACED_ONE_VALUE = frozenset({"resolutions"})


def without_removed_settings(settings: Mapping[str, object]) -> dict[str, object]:
    return {key: value for key, value in settings.items() if key not in REMOVED_SETTINGS}


def epoch_settings_in(settings: Mapping[str, object]) -> dict[str, str]:
    return {old: new for old, new in STEP_SETTING_THAT_REPLACED.items() if old in settings}


def renamed_settings_in(settings: Mapping[str, object]) -> dict[str, str]:
    # optimizer 现在是一张表，以前是优化器的名字
    return {old: new for old, new in DIFFUSION_PIPE_KEY_THAT_REPLACED.items()
            if old in settings and not isinstance(settings[old], Mapping)}


def with_diffusion_pipe_keys(settings: Mapping[str, object]) -> dict[str, object]:
    renamed = renamed_settings_in(settings)
    top_level = {key: value for key, value in settings.items() if key not in renamed}
    tables: dict[str, dict[str, object]] = {}
    for old, new in renamed.items():
        table, _, key = new.rpartition(".")
        value = settings[old]
        (tables.setdefault(table, {}) if table else top_level)[key] = (
            [value] if key in LIST_SETTINGS_THAT_REPLACED_ONE_VALUE else value)
    return {**top_level, **tables}


def with_one_repeat_unless_recorded(settings: Mapping[str, object]) -> dict[str, object]:
    # num_repeats 成为设置之前固定是 1，那时开始的训练续训时不能跟着现在的默认值变
    dataset = settings.get("dataset", {})
    if not isinstance(dataset, Mapping):
        return dict(settings)
    return {**settings, "dataset": {"num_repeats": 1, **dataset}}


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def has_legacy_cache_shuffle_num(settings: Mapping[str, object]) -> bool:
    dataset = settings.get("dataset")
    return isinstance(dataset, Mapping) and LEGACY_CACHE_SHUFFLE_KEY in dataset


def with_unified_shuffle_tags(settings: Mapping[str, object], batch_size: int) -> dict[str, object]:
    dataset = settings.get("dataset")
    if not isinstance(dataset, Mapping) or LEGACY_CACHE_SHUFFLE_KEY not in dataset:
        return dict(settings)
    updated_dataset = dict(dataset)
    raw_cache_shuffle = updated_dataset.pop(LEGACY_CACHE_SHUFFLE_KEY)
    if raw_cache_shuffle == AUTO_VALUE:
        cache_shuffle_num = batch_size
    elif _is_int(raw_cache_shuffle):
        cache_shuffle_num = raw_cache_shuffle
    else:
        raise TypeError(f"invalid value for {LEGACY_CACHE_SHUFFLE_KEY}: {raw_cache_shuffle!r}")
    if cache_shuffle_num <= 0 or batch_size <= 0:
        return {**settings, "dataset": updated_dataset}

    model = settings.get("model")
    cache_text_embeddings = bool(model.get("cache_text_embeddings", True)) if isinstance(model, Mapping) else True
    raw_repeats = updated_dataset.get("num_repeats", AUTO_VALUE)
    if raw_repeats == AUTO_VALUE:
        repeats = batch_size // math.gcd(cache_shuffle_num, batch_size)
    elif _is_int(raw_repeats):
        repeats = raw_repeats
    else:
        raise TypeError(f"invalid value for num_repeats: {raw_repeats!r}")

    total_uses = repeats * cache_shuffle_num
    if not cache_text_embeddings:
        updated_dataset["num_repeats"] = total_uses
    else:
        updated_dataset["shuffle_tags"] = True
        if cache_shuffle_num != batch_size and total_uses % batch_size == 0:
            updated_dataset["num_repeats"] = total_uses // batch_size
    return {**settings, "dataset": updated_dataset}


def with_epochs_converted_to_steps(settings: Mapping[str, object], steps_per_epoch: int) -> dict[str, object]:
    converted = dict(settings)
    if epoch_settings_in(settings):
        for epoch_setting, step_setting in STEP_SETTING_THAT_REPLACED.items():
            epochs = converted.pop(epoch_setting)
            if not isinstance(epochs, int):
                raise TypeError(f"invalid value for {epoch_setting}: {epochs!r}")
            converted[step_setting] = epochs * steps_per_epoch
    return converted
