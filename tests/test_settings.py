from dataclasses import replace
from pathlib import Path

import pytest

from loralake.train import guard
from loralake.train.buckets import BucketPlan
from loralake.train.models import AnimaModels
from loralake.train.settings import SettingsError, TrainSettings, check_settings, training_config

MODELS = AnimaModels(dit=Path("dit.safetensors"), qwen3=Path("qwen3.safetensors"), vae=Path("vae.safetensors"))
BUCKETS = BucketPlan(aspect_ratios=(1.0,), images=(8,), batch_size=4, dropped=0, mean_crop=0.0)


def _guard_options(settings: TrainSettings) -> object:
    return training_config(MODELS, settings, BUCKETS, Path("dataset.toml"), Path("checkpoints"))[guard.CONFIG_TABLE]


def test_default_settings_are_valid_and_use_the_flash_attention_backend() -> None:
    check_settings(TrainSettings())
    assert TrainSettings().attention_backend == guard.FLASH_ATTENTION


@pytest.mark.parametrize("backend", guard.ATTENTION_BACKENDS)
def test_the_attention_backend_is_passed_on_to_the_guard(backend: str) -> None:
    settings = replace(TrainSettings(), attention_backend=backend)
    check_settings(settings)
    assert _guard_options(settings) == {guard.CHECKPOINT_EVERY_N_STEPS: settings.save_every_n_steps,
                                        guard.ATTENTION_BACKEND: backend}


def test_an_unknown_attention_backend_is_rejected_before_training_starts() -> None:
    with pytest.raises(SettingsError, match="不支持的 attention_backend fa3（可用: flash, cudnn, fa4）"):
        check_settings(replace(TrainSettings(), attention_backend="fa3"))


def test_the_guard_refuses_an_attention_backend_it_does_not_know() -> None:
    with pytest.raises(SystemExit) as stopped:
        guard.use_attention_backend("fa3")
    assert stopped.value.code == guard.ATTENTION_BACKEND_EXIT_CODE
