import pytest

from loralake.train.logparse import (
    CacheLengthReported,
    DatasetLoading,
    Encoded,
    EncodingBucket,
    EncodingStarted,
    GuardStepLogged,
    LogEvent,
    PausedForPreviews,
    SavingLora,
    SavingState,
    StatusText,
    StepFinished,
    TqdmBar,
    UpdateSkipped,
    parse_line,
)


@pytest.mark.parametrize(("line", "event"), [
    ("steps: 2401 loss: 0.1234", StepFinished(2401, "0.1234")),
    ("\x1b[32msteps: 7 loss: nan\x1b[0m", StepFinished(7, "nan")),
    ("[loralake] step 2401 epoch 41 loss 0.1 grad_norm 0.4321 lora_max 0.2 t 0.100,0.900 images a,b",
     GuardStepLogged(41, "0.4321", "0.100,0.900")),
    ("[loralake] step 3 loss 0.1 grad_norm 0.5 lora_max 0.2", GuardStepLogged(None, "0.5", "nan")),
    ("[loralake] step 9 epoch 2 loss 0.1 grad_norm 0.5 lora_max 0.2 d 1.234e-05 t 0.100,0.900 images a,b",
     GuardStepLogged(2, "0.5", "0.100,0.900", "1.234e-05")),
    ("[loralake] step 3 loss 0.1 grad_norm nan lora_max 0.2 t nan images ", GuardStepLogged(None, "nan", "nan")),
    ("[loralake] paused step 2400", PausedForPreviews()),
    ("[loralake] skipped step 1203（96/448 个 LoRA 参数的梯度不是有限值，这一步不更新权重）", UpdateSkipped(1203)),
    ("[loralake] resumed step 2400", None),
    ("Found grouped metadata cache", DatasetLoading()),
    ("caching latents: /some/dataset", EncodingStarted(Encoded.IMAGES)),
    ("caching text embeddings: (0.75, 896, 1152, 1)", EncodingBucket(0.75, "896", "1152")),
    ("caching latents: [1.5,", EncodingBucket(1.5, None, None)),
    ("[CACHE] Existing cache length: 231", CacheLengthReported(231)),
    ("Saving model to directory step2400", SavingLora("step2400")),
    ("Checkpoint global_step2400 is about to be saved", SavingState("global_step2400")),
    ("  3%|3         | 1/30 [00:01<00:30]", TqdmBar(1, 30, None, counts_batches_of_one_bucket=True)),
    ("Map: 50%|#####     | 5/10 [00:01<00:01]", TqdmBar(5, 10, "Map", counts_batches_of_one_bucket=False)),
    ("[2026-01-01 00:00:00] [INFO] loading model", StatusText("loading model")),
    ("   ", None),
])
def test_each_kind_of_line_becomes_its_event(line: str, event: LogEvent | None) -> None:
    assert parse_line(line) == event
