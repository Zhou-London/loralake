from collections.abc import Mapping

REMOVED_SETTINGS = frozenset({"checkpoint_every_minutes"})
STEP_SETTING_THAT_REPLACED = {"epochs": "steps", "save_every_epochs": "save_every_steps"}
DEDUP_THRESHOLD_BEFORE_IT_WAS_CONFIGURABLE = 10


def without_removed_settings(settings: Mapping[str, object]) -> dict[str, object]:
    return {key: value for key, value in settings.items() if key not in REMOVED_SETTINGS}


def epoch_settings_in(settings: Mapping[str, object]) -> dict[str, str]:
    return {old: new for old, new in STEP_SETTING_THAT_REPLACED.items() if old in settings}


def with_epochs_converted_to_steps(settings: Mapping[str, object], steps_per_epoch: int) -> dict[str, object]:
    converted = dict(settings)
    if epoch_settings_in(settings):
        for epoch_setting, step_setting in STEP_SETTING_THAT_REPLACED.items():
            epochs = converted.pop(epoch_setting)
            if not isinstance(epochs, int):
                raise TypeError(f"{epoch_setting} 的值 {epochs!r} 无效")
            converted[step_setting] = epochs * steps_per_epoch
    return converted
