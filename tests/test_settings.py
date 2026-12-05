from dataclasses import replace
from pathlib import Path

import pytest

from loralake.core.buckets import BucketPlan
from loralake.train import guard
from loralake.train.models import AnimaModels
from loralake.train.settings import (DatasetSettings, Repeats, SettingsError, TrainSettings, check_settings,
                                     dataset_config, training_config)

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


@pytest.mark.parametrize(("num_repeats", "cache_shuffle_num", "batch_size", "repeats"), [
    ("auto", 0, 4, Repeats(num_repeats=4, cache_shuffle_num=0)),
    ("auto", "auto", 4, Repeats(num_repeats=1, cache_shuffle_num=4)),
    ("auto", 10, 4, Repeats(num_repeats=2, cache_shuffle_num=10)),
    ("auto", 3, 4, Repeats(num_repeats=4, cache_shuffle_num=3)),
    (1, 0, 4, Repeats(num_repeats=1, cache_shuffle_num=0)),
    (2, "auto", 6, Repeats(num_repeats=2, cache_shuffle_num=6)),
])
def test_automatic_repeats_make_every_bucket_fill_its_batches(
        num_repeats: int | str, cache_shuffle_num: int | str, batch_size: int, repeats: Repeats) -> None:
    settings = TrainSettings(micro_batch_size_per_gpu=batch_size,
                             dataset=DatasetSettings(num_repeats=num_repeats,  # type: ignore[arg-type]
                                                     cache_shuffle_num=cache_shuffle_num))  # type: ignore[arg-type]
    check_settings(settings)
    assert settings.repeats == repeats
    if num_repeats == "auto":
        assert repeats.uses_of_each_image % batch_size == 0


def test_repeats_are_written_to_the_dataset_config() -> None:
    settings = TrainSettings(micro_batch_size_per_gpu=6, dataset=DatasetSettings(cache_shuffle_num=4))
    written = dataset_config(Path("/derived/miku/anima"), settings, BUCKETS)
    assert "num_repeats = 3\ncache_shuffle_num = 4\n" in written
    assert written.endswith('[[directory]]\npath = "/derived/miku/anima"\n')


@pytest.mark.parametrize(("dataset", "complaint"), [
    (DatasetSettings(num_repeats=0), "dataset.num_repeats 不能小于 1"),
    (DatasetSettings(cache_shuffle_num=-1), "dataset.cache_shuffle_num 不能小于 0"),
])
def test_repeats_that_make_no_sense_are_rejected(dataset: DatasetSettings, complaint: str) -> None:
    with pytest.raises(SettingsError, match=complaint):
        check_settings(TrainSettings(dataset=dataset))


def test_every_resolution_is_written_to_the_dataset_config() -> None:
    settings = TrainSettings(dataset=DatasetSettings(resolutions=(512, 768, 1024)))
    check_settings(settings)
    assert "resolutions = [512, 768, 1024]\n" in dataset_config(Path("/derived/miku/anima"), settings, BUCKETS)


@pytest.mark.parametrize(("resolutions", "complaint"), [
    ((), "dataset.resolutions 要写 1～3 个分辨率"),
    ((512, 640, 768, 1024), "dataset.resolutions 要写 1～3 个分辨率"),
    ((128, 1024), "dataset.resolutions 不能小于 256（现在有 128）"),
    ((1024, 1024), "dataset.resolutions 里的分辨率至少要相差 16（现在有 1024 和 1024）"),
    ((1024, 512, 1030), "dataset.resolutions 里的分辨率至少要相差 16（现在有 1024 和 1030）"),
])
def test_resolutions_diffusion_pipe_would_refuse_or_merge_are_rejected(
        resolutions: tuple[int, ...], complaint: str) -> None:
    with pytest.raises(SettingsError, match=complaint):
        check_settings(TrainSettings(dataset=DatasetSettings(resolutions=resolutions)))


def test_the_epochs_given_to_diffusion_pipe_count_every_resolution() -> None:
    settings = TrainSettings(max_steps=100)
    at_one = training_config(MODELS, settings, BUCKETS, Path("dataset.toml"), Path("checkpoints"))
    at_two = training_config(MODELS, settings, replace(BUCKETS, resolutions=(512, 1024)), Path("dataset.toml"),
                             Path("checkpoints"))
    assert (BUCKETS.steps_per_epoch, at_one["epochs"], at_two["epochs"]) == (2, 51, 26)
