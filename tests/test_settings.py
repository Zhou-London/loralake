from dataclasses import replace
from pathlib import Path

import pytest

from loralake.core.buckets import BucketPlan
from loralake.train import guard
from loralake.train.models import AnimaModels
from loralake.train.settings import (SELECTIVE_CHECKPOINT_LEVELS, AdapterSettings, DatasetSettings, ModelSettings,
                                     OptimizerSettings, Repeats, SettingsError, TrainSettings, check_settings,
                                     dataset_config, plan_dataset_buckets, training_config)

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
    with pytest.raises(SettingsError, match=r"unsupported attention_backend: fa3 \(valid: flash, cudnn, fa4\)"):
        check_settings(replace(TrainSettings(), attention_backend="fa3"))


def test_the_guard_refuses_an_attention_backend_it_does_not_know() -> None:
    with pytest.raises(SystemExit) as stopped:
        guard.use_attention_backend("fa3")
    assert stopped.value.code == guard.ATTENTION_BACKEND_EXIT_CODE


@pytest.mark.parametrize(("num_repeats", "shuffle_tags", "cache_text_embeddings", "batch_size", "repeats"), [
    ("auto", False, True, 4, Repeats(num_repeats=4, cache_shuffle_num=0)),
    ("auto", True, True, 4, Repeats(num_repeats=1, cache_shuffle_num=4)),
    ("auto", False, False, 4, Repeats(num_repeats=4, cache_shuffle_num=0)),
    ("auto", True, False, 4, Repeats(num_repeats=4, cache_shuffle_num=0)),
    (1, False, True, 4, Repeats(num_repeats=1, cache_shuffle_num=0)),
    (2, True, True, 6, Repeats(num_repeats=2, cache_shuffle_num=6)),
    (2, True, False, 6, Repeats(num_repeats=2, cache_shuffle_num=0)),
])
def test_automatic_repeats_make_every_bucket_fill_its_batches(
        num_repeats: int | str, shuffle_tags: bool, cache_text_embeddings: bool,
        batch_size: int, repeats: Repeats) -> None:
    settings = TrainSettings(
        micro_batch_size_per_gpu=batch_size,
        dataset=DatasetSettings(num_repeats=num_repeats, shuffle_tags=shuffle_tags),  # type: ignore[arg-type]
        model=ModelSettings(cache_text_embeddings=cache_text_embeddings),
    )
    check_settings(settings)
    assert settings.repeats == repeats
    if num_repeats == "auto":
        assert repeats.uses_of_each_image % batch_size == 0


def test_repeats_are_written_to_the_dataset_config() -> None:
    cached_shuffled = TrainSettings(
        micro_batch_size_per_gpu=6,
        dataset=DatasetSettings(shuffle_tags=True),
        model=ModelSettings(cache_text_embeddings=True),
    )
    written_cached = dataset_config(Path("/derived/miku/anima"), cached_shuffled, BUCKETS)
    assert "num_repeats = 1\ncache_shuffle_num = 6\n" in written_cached
    assert "shuffle_tags" not in written_cached
    assert written_cached.endswith('[[directory]]\npath = "/derived/miku/anima"\n')

    online_shuffled = TrainSettings(
        micro_batch_size_per_gpu=6,
        dataset=DatasetSettings(shuffle_tags=True),
        model=ModelSettings(cache_text_embeddings=False),
    )
    written_online = dataset_config(Path("/derived/miku/anima"), online_shuffled, BUCKETS)
    assert "num_repeats = 6\ncache_shuffle_num = 0\n" in written_online
    assert "shuffle_tags = true\n" in written_online


def test_repeats_that_make_no_sense_are_rejected() -> None:
    with pytest.raises(SettingsError, match=r"dataset\.num_repeats must be >= 1"):
        check_settings(TrainSettings(dataset=DatasetSettings(num_repeats=0)))


def test_every_resolution_is_written_to_the_dataset_config() -> None:
    settings = TrainSettings(dataset=DatasetSettings(resolutions=(512, 768, 1024)))
    check_settings(settings)
    assert "resolutions = [512, 768, 1024]\n" in dataset_config(Path("/derived/miku/anima"), settings, BUCKETS)


@pytest.mark.parametrize(("resolutions", "complaint"), [
    ((), r"dataset\.resolutions expects 1\.\.3 values"),
    ((512, 640, 768, 1024), r"dataset\.resolutions expects 1\.\.3 values"),
    ((128, 1024), r"dataset\.resolutions must be >= 256 \(got 128\)"),
    ((1024, 1024), r"dataset\.resolutions values must differ by at least 16 \(got 1024 and 1024\)"),
    ((1024, 512, 1030), r"dataset\.resolutions values must differ by at least 16 \(got 1024 and 1030\)"),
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


PRODIGY = replace(TrainSettings(), optimizer=OptimizerSettings(type="Prodigy"), adapter=AdapterSettings(dtype="float32"))


def _config_with(optimizer: OptimizerSettings, adapter: AdapterSettings = AdapterSettings()) -> dict[str, object]:
    settings = replace(TrainSettings(), optimizer=optimizer, adapter=adapter, warmup_steps=100)
    check_settings(settings)
    return dict(training_config(MODELS, settings, BUCKETS, Path("dataset.toml"), Path("checkpoints")))


def test_optimizers_with_a_set_learning_rate_train_at_that_rate() -> None:
    config = _config_with(OptimizerSettings(type="adamw_optimi", lr=1e-4, weight_decay=0.02, d_coef=3.0))
    assert config["optimizer"] == {"type": "adamw_optimi", "lr": 1e-4, "betas": [0.9, 0.99], "weight_decay": 0.02,
                                   "eps": 1e-8, "foreach": True}


@pytest.mark.parametrize("optimizer", ["adamw_optimi", "StableAdamW", "AdamW8bitKahan"])
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_lora_weights_are_trained_in_the_precision_asked_for_and_saved_as_bf16(optimizer: str, dtype: str) -> None:
    config = _config_with(OptimizerSettings(type=optimizer), AdapterSettings(rank=16, dtype=dtype))
    assert config["adapter"] == {"type": "lora", "rank": 16, "dtype": dtype}
    assert config["save_dtype"] == "bfloat16"
    assert AdapterSettings().dtype == "bfloat16"


@pytest.mark.parametrize("name", ["Prodigy", "prodigy", "PRODIGY"])
def test_prodigy_estimates_the_learning_rate_itself(name: str) -> None:
    config = _config_with(OptimizerSettings(type=name, lr=1e-4, weight_decay=0.02, d_coef=0.5),
                          AdapterSettings(dtype="float32"))
    # pytorch_optimizer 里的名字，大小写一字不差；lr 是 1，预设里写的 lr 不起作用
    assert config["optimizer"] == {"type": "Prodigy", "lr": 1.0, "betas": [0.9, 0.99], "weight_decay": 0.02,
                                   "eps": 1e-8, "d_coef": 0.5, "safeguard_warmup": True, "bias_correction": True}
    assert config["adapter"] == {"type": "lora", "rank": 32, "dtype": "float32"}
    assert (config["save_dtype"], config["warmup_steps"], config["gradient_clipping"]) == ("bfloat16", 100, 1.0)


def test_the_options_given_to_prodigy_are_ones_it_has() -> None:
    import inspect

    from pytorch_optimizer import Prodigy

    options = dict(_config_with(PRODIGY.optimizer, PRODIGY.adapter)["optimizer"])  # type: ignore[call-overload]
    assert options.pop("type") == Prodigy.__name__
    # Prodigy 收下任何多余的参数而不报错，写错名字的选项会悄悄不起作用
    assert set(options) <= set(inspect.signature(Prodigy.__init__).parameters) - {"self", "params", "kwargs"}


@pytest.mark.parametrize(("settings", "complaint"), [
    (replace(PRODIGY, model=ModelSettings(llm_adapter_lr=1e-6)),
     "Prodigy shares one step size across all parameters; set model.llm_adapter_lr: 0 (got 1e-06) or choose another optimizer"),
    (replace(PRODIGY, optimizer=OptimizerSettings(type="Prodigy", d_coef=0)), "optimizer.d_coef must be > 0 (got 0)"),
    (replace(PRODIGY, adapter=AdapterSettings()),
     "Prodigy lacks Kahan summation and cannot train bfloat16 LoRA weights; set adapter.dtype: float32 or choose another optimizer"),
    (replace(TrainSettings(), optimizer=OptimizerSettings(type="prodigy")), "cannot train bfloat16 LoRA weights"),
    (replace(TrainSettings(), adapter=AdapterSettings(dtype="float16")),
     "unsupported adapter.dtype: float16 (valid: bfloat16, float32)"),
    (replace(TrainSettings(), adapter=AdapterSettings(dtype="bf16")), "unsupported adapter.dtype: bf16"),
    (replace(TrainSettings(), optimizer=OptimizerSettings(d_coef=float("nan"))), "optimizer.d_coef must be > 0"),
    (replace(TrainSettings(), optimizer=OptimizerSettings(type="ProdigyPlus")),
     "unsupported optimizer.type: ProdigyPlus (valid: adamw_optimi, StableAdamW, AdamW8bitKahan, Prodigy)"),
])
def test_optimizer_settings_that_would_not_do_what_they_say_are_rejected(settings: TrainSettings,
                                                                        complaint: str) -> None:
    with pytest.raises(SettingsError, match=complaint.replace("(", r"\(").replace(")", r"\)")):
        check_settings(settings)


def test_the_llm_adapter_can_have_its_own_learning_rate_with_other_optimizers() -> None:
    check_settings(replace(TrainSettings(), model=ModelSettings(llm_adapter_lr=1e-6)))


def test_new_dit_training_optimizations_are_validated_and_serialized() -> None:
    assert ModelSettings().shift == 3.0
    settings = TrainSettings(
        micro_batch_size_per_gpu=2,
        gradient_accumulation_steps=4,
        lr_scheduler="cosine",
        ema_decay=0.99,
        huber_delta=0.5,
        dataset=DatasetSettings(num_repeats="auto", shuffle_tags=True, tag_dropout=0.15),
        model=ModelSettings(flux_shift=True, cache_text_embeddings=False),
        adapter=AdapterSettings(rank=32, dtype="bfloat16", exclude_modules=("adaln_modulation",)),
    )
    check_settings(settings)
    assert settings.batch_size == 8
    assert settings.repeats == Repeats(num_repeats=8, cache_shuffle_num=0)

    ds_toml = dataset_config(Path("/derived/miku/anima"), settings, BUCKETS)
    assert "shuffle_tags = true\ntag_dropout = 0.15\n" in ds_toml

    train_cfg = training_config(MODELS, settings, BUCKETS, Path("dataset.toml"), Path("checkpoints"))
    assert train_cfg["gradient_accumulation_steps"] == 4
    assert train_cfg["lr_scheduler"] == "cosine"
    assert train_cfg["ema_decay"] == 0.99
    assert train_cfg["huber_delta"] == 0.5
    assert train_cfg["adapter"] == {"type": "lora", "rank": 32, "dtype": "bfloat16",
                                    "exclude_modules": ["adaln_modulation"]}
    model_cfg = dict(train_cfg["model"])  # type: ignore[arg-type]
    assert model_cfg["flux_shift"] is True and "shift" not in model_cfg
    assert model_cfg["cache_text_embeddings"] is False

    with pytest.raises(SettingsError, match="model.cache_text_embeddings: false"):
        check_settings(TrainSettings(dataset=DatasetSettings(tag_dropout=0.1)))
    cached_shuffled = TrainSettings(micro_batch_size_per_gpu=4,
                                    dataset=DatasetSettings(num_repeats="auto", shuffle_tags=True),
                                    model=ModelSettings(cache_text_embeddings=True))
    check_settings(cached_shuffled)
    assert cached_shuffled.repeats == Repeats(num_repeats=1, cache_shuffle_num=4)

    explicit = TrainSettings(dataset=DatasetSettings(ar_buckets=(0.707, 1.414)))
    check_settings(explicit)
    assert plan_dataset_buckets([0.7] * 8 + [1.4] * 4, explicit).aspect_ratios == (0.707, 1.414)
    with pytest.raises(SettingsError, match="dataset.max_buckets"):
        check_settings(TrainSettings(dataset=DatasetSettings(max_buckets=0)))
    with pytest.raises(SettingsError, match="dataset.ar_buckets"):
        check_settings(TrainSettings(dataset=DatasetSettings(ar_buckets=(-0.5,))))
    with pytest.raises(SettingsError, match="unsupported lr_scheduler"):
        check_settings(TrainSettings(lr_scheduler="polynomial"))
    with pytest.raises(SettingsError, match="ema_decay"):
        check_settings(TrainSettings(ema_decay=1.0))


def test_performance_optimization_settings_are_validated_and_serialized() -> None:
    settings = TrainSettings(
        activation_checkpointing="selective",
        activation_checkpoint_interval=2,
        compile=True,
        compile_dynamic=False,
        model=ModelSettings(fp8_matmul=True),
    )
    check_settings(settings)
    train_cfg = training_config(MODELS, settings, BUCKETS, Path("dataset.toml"), Path("checkpoints"))
    assert train_cfg["activation_checkpointing"] == "selective"
    assert train_cfg["activation_checkpoint_interval"] == 2
    assert train_cfg["compile"] is True
    assert train_cfg["compile_dynamic"] is False
    model_cfg = dict(train_cfg["model"])  # type: ignore[arg-type]
    assert model_cfg["fp8_matmul"] is True

    with pytest.raises(SettingsError, match="activation_checkpoint_interval must be >= 1"):
        check_settings(TrainSettings(activation_checkpoint_interval=0))
    with pytest.raises(SettingsError, match="unsupported activation_checkpointing"):
        check_settings(TrainSettings(activation_checkpointing="invalid"))  # type: ignore[arg-type]

    for level_mode in SELECTIVE_CHECKPOINT_LEVELS:
        leveled = TrainSettings(activation_checkpointing=level_mode)
        check_settings(leveled)
        assert training_config(MODELS, leveled, BUCKETS, Path("dataset.toml"),
                               Path("checkpoints"))["activation_checkpointing"] == level_mode
    for bad_mode in ("selective:0", "selective:7", "selective:foo"):
        with pytest.raises(SettingsError, match="unsupported activation_checkpointing"):
            check_settings(TrainSettings(activation_checkpointing=bad_mode))  # type: ignore[arg-type]


def test_sample_start_step_gates_previews_and_guard_pause() -> None:
    immediate = TrainSettings(max_steps=1000, sample_count=2, sample_start_step=0)
    check_settings(immediate)
    assert immediate.renders_previews
    assert immediate.pauses_training_for_previews
    assert immediate.renders_previews_at(200)
    assert _guard_options(immediate) == {
        guard.CHECKPOINT_EVERY_N_STEPS: immediate.save_every_n_steps,
        guard.ATTENTION_BACKEND: immediate.attention_backend,
        guard.PAUSE_AFTER_SAVE_SECONDS: 240,
    }

    delayed = TrainSettings(max_steps=1000, sample_count=2, sample_start_step=600)
    check_settings(delayed)
    assert delayed.renders_previews
    assert delayed.pauses_training_for_previews
    assert not delayed.renders_previews_at(400)
    assert delayed.renders_previews_at(600)
    assert delayed.renders_previews_at(1000)
    assert _guard_options(delayed) == {
        guard.CHECKPOINT_EVERY_N_STEPS: delayed.save_every_n_steps,
        guard.ATTENTION_BACKEND: delayed.attention_backend,
        guard.PAUSE_AFTER_SAVE_SECONDS: 240,
        guard.SAMPLE_START_STEP: 600,
    }

    final_only = TrainSettings(max_steps=1000, sample_count=2, sample_start_step=1000)
    check_settings(final_only)
    assert final_only.renders_previews
    assert not final_only.pauses_training_for_previews
    assert not final_only.renders_previews_at(800)
    assert final_only.renders_previews_at(1000)
    assert _guard_options(final_only) == {
        guard.CHECKPOINT_EVERY_N_STEPS: final_only.save_every_n_steps,
        guard.ATTENTION_BACKEND: final_only.attention_backend,
    }

    skipped = TrainSettings(max_steps=1000, sample_count=2, sample_start_step=1200)
    check_settings(skipped)
    assert not skipped.renders_previews
    assert not skipped.pauses_training_for_previews
    assert not skipped.renders_previews_at(1000)
    assert _guard_options(skipped) == {
        guard.CHECKPOINT_EVERY_N_STEPS: skipped.save_every_n_steps,
        guard.ATTENTION_BACKEND: skipped.attention_backend,
    }

    with pytest.raises(SettingsError, match=r"sample_start_step must be >= 0 \(got -1\)"):
        check_settings(TrainSettings(sample_count=2, sample_start_step=-1))


def test_sample_baseline_requires_active_previews() -> None:
    assert not TrainSettings().renders_baseline_previews
    assert TrainSettings(max_steps=1000, sample_count=2, sample_start_step=600).renders_baseline_previews
    assert TrainSettings(max_steps=1000, sample_count=2, sample_start_step=1000).renders_baseline_previews
    assert not TrainSettings(max_steps=1000, sample_count=2, sample_start_step=1200).renders_baseline_previews
    assert not TrainSettings(max_steps=1000, sample_count=2, sample_baseline=False).renders_baseline_previews
