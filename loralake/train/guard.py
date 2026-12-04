"""由 DeepSpeed 代替 diffusion-pipe 的 train.py 启动：装上检查后再原样运行 train.py（不改子模块）。

这个文件在 diffusion-pipe 目录下运行，只能依赖标准库和训练环境里的包，不能 import loralake。
"""

from __future__ import annotations

import json
import os
import random
import re
import runpy
import sys
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, TypedDict, cast

if TYPE_CHECKING:
    import torch
    from deepspeed.runtime.engine import DeepSpeedEngine
    from torch import nn
    from torch.utils.hooks import RemovableHandle
    from utils.dataset import PipelineDataLoader
    from utils.pipeline import ManualPipelineModule
    from utils.saver import Saver

    type Tensors = tuple[torch.Tensor, ...]
    type FeaturesAndLabel = tuple[Tensors, Tensors]
    type NamedParameters = list[tuple[str, nn.Parameter]]


class PrepareInputs(Protocol):
    def __call__(self, batch: dict[str, list[str]], *args: object, **kwargs: object) -> FeaturesAndLabel: ...


class DiffusionPipeModel(Protocol):
    prepare_inputs: PrepareInputs


LOG_PREFIX = "[loralake]"
NAN_EXIT_CODE = 86
EVENTS_DIR = "nan_events"
HOLD_FILE = "preview_hold"
SEED_ENV = "LORALAKE_SEED"
CONFIG_TABLE: Final = "loralake"
CHECKPOINT_EVERY_N_STEPS: Final = "checkpoint_every_n_steps"
PAUSE_AFTER_SAVE_SECONDS: Final = "pause_after_save_seconds"
ATTENTION_BACKEND: Final = "attention_backend"
# attention_backend 的取值。flash 是 PyTorch 内置的 FlashAttention-2；fa4 是 flash-attn-4 包里的 FlashAttention-4，
# 由 PyTorch 换到 flash 后端的位置上
FLASH_ATTENTION: Final = "flash"
CUDNN_ATTENTION: Final = "cudnn"
FLASH_ATTENTION_4: Final = "fa4"
ATTENTION_BACKENDS: Final = (FLASH_ATTENTION, CUDNN_ATTENTION, FLASH_ATTENTION_4)
FLASH_ATTENTION_4_IMPLEMENTATION = "FA4"
ATTENTION_BACKEND_EXIT_CODE = 87
# 试跑用的形状：Anima 的 DiT 是 16 个头、每个头 128 维
PROBE_HEADS = 16
PROBE_HEAD_DIM = 128
PROBE_TOKENS = 256
ALREADY_RECORDING_INPUTS_MARK = "_loralake_guarded"
HOLD_POLL_SECONDS = 0.2
MAX_LISTED = 20
MAX_REMEMBERED_BATCHES = 8
MAX_LISTED_LAYER_OUTPUTS = 5
UNKNOWN_IMAGE_CAPTION_EXCERPT = 30
LAYER_INDEX = re.compile(r"^(\d+)\.")
MAIN_PROCESS_RANK = "0"
MAX_SEED = 2**31


class GuardOptions(TypedDict, total=False):
    checkpoint_every_n_steps: int
    pause_after_save_seconds: float
    attention_backend: str


class TrainToml(TypedDict, total=False):
    output_dir: str
    dataset: str
    max_steps: int
    loralake: GuardOptions


class DirectoryToml(TypedDict):
    path: str


class DatasetToml(TypedDict, total=False):
    directory: list[DirectoryToml]


class BatchInfo(TypedDict, total=False):
    captions: list[str]
    t: list[float]
    shape: list[int]


class ReplayReport(TypedDict, total=False):
    error: str
    first_nonfinite_forward: str | None
    nonfinite_backward_order: list[str]
    loss: float
    reproduced: bool
    nonfinite_grad_params: int
    largest_layer_outputs: dict[str, float]


class NanReport(TypedDict, total=False):
    step: int
    epoch: int | None
    seed: int
    loss: float
    t: list[float]
    latent_shape: list[int] | None
    images: list[str]
    nonfinite_grad_params: int
    trainable_params: int
    nonfinite_grad_layers: list[int]
    nonfinite_grad_examples: list[str]
    dump: str
    gpu: str | None
    torch: str
    dump_error: str
    replay: ReplayReport


def _argument(flag: str) -> str:
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == flag and i + 1 < len(args):
            return args[i + 1]
        if arg.startswith(f"{flag}="):
            return arg.split("=", 1)[1]
    raise SystemExit(f"{LOG_PREFIX} 缺少参数 {flag}")


def _image_names_by_caption(config: TrainToml) -> dict[str, str]:
    names: dict[str, str] = {}
    try:
        dataset = cast(DatasetToml, tomllib.loads(Path(config["dataset"]).read_text(encoding="utf-8")))
        for directory in dataset.get("directory", []):
            for caption_file in Path(directory["path"]).glob("*.txt"):
                names.setdefault(caption_file.read_text(encoding="utf-8").strip(), caption_file.stem)
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        pass
    return names


def _is_main_process() -> bool:
    return os.environ.get("RANK", MAIN_PROCESS_RANK) == MAIN_PROCESS_RANK


def _say(message: str) -> None:
    if _is_main_process():
        print(f"{LOG_PREFIX} {message}", flush=True)


def _write_json(path: Path, data: NanReport) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _to_cpu(value: object) -> object:
    import torch
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, (tuple, list)):
        return type(value)(_to_cpu(item) for item in value)
    return value


class BatchRecorder:
    def __init__(self, image_names_by_caption: dict[str, str]) -> None:
        self.image_names_by_caption = image_names_by_caption
        self.info_by_latents_pointer: dict[int, BatchInfo] = {}
        self.current: FeaturesAndLabel | None = None
        self.current_epoch: int | None = None

    def remember(self, features: Tensors, batch: dict[str, list[str]]) -> None:
        import torch
        try:
            t = features[1]
            info: BatchInfo = {
                "captions": list(batch.get("caption") or []),
                "t": t.detach().float().flatten().tolist() if torch.is_tensor(t) else [],
                "shape": list(features[0].shape),
            }
            self.info_by_latents_pointer[features[0].data_ptr()] = info
            while len(self.info_by_latents_pointer) > MAX_REMEMBERED_BATCHES:
                self.info_by_latents_pointer.pop(next(iter(self.info_by_latents_pointer)))
        except (IndexError, TypeError, AttributeError):
            pass

    def current_info(self) -> BatchInfo:
        try:
            if self.current is None:
                return {}
            return self.info_by_latents_pointer.get(self.current[0][0].data_ptr(), {})
        except (IndexError, TypeError, AttributeError):
            return {}

    def image_names(self, info: BatchInfo) -> list[str]:
        return [self.image_names_by_caption.get(caption.strip(), caption[:UNKNOWN_IMAGE_CAPTION_EXCERPT])
                for caption in info.get("captions", [])]


class PreviewPause:
    def __init__(self, hold_file: Path, timeout_seconds: float) -> None:
        self.hold_file = hold_file
        self.timeout_seconds = timeout_seconds

    def hold_until_released(self, step: int) -> None:
        import gc

        import torch
        gc.collect()
        torch.cuda.empty_cache()  # 缓存着没在用的显存还给显卡，让给出图；模型权重和优化器状态不动
        self.hold_file.touch()
        _say(f"paused step {step}")
        deadline = time.monotonic() + self.timeout_seconds
        while self.hold_file.exists():
            if time.monotonic() > deadline:  # llk 没了或者出图卡住了，训练不能一直等下去
                _say(f"等了 {self.timeout_seconds:g} 秒预览图还没出完，继续训练")
                self.hold_file.unlink(missing_ok=True)
                break
            time.sleep(HOLD_POLL_SECONDS)
        _say(f"resumed step {step}")


class NanGuard:
    def __init__(self, seed: int, events_dir: Path, recorder: BatchRecorder) -> None:
        self.seed = seed
        self.events_dir = events_dir
        self.recorder = recorder
        self.loss: torch.Tensor | None = None
        self.trainable: NamedParameters | None = None

    def check_before_weight_update(self, engine: DeepSpeedEngine) -> None:
        import torch
        if self.trainable is None:
            self.trainable = [(name, p) for name, p in engine.module.named_parameters() if p.requires_grad]
        with_grad = [(name, p, grad) for name, p in self.trainable if (grad := p.grad) is not None]
        if not with_grad:
            return
        grad_norms = torch.stack(torch._foreach_norm([grad for _, _, grad in with_grad])).float()
        weight_max = torch.stack(
            torch._foreach_norm([p.detach() for _, p, _ in with_grad], ord=float("inf"))).float().max()
        finite = torch.isfinite(grad_norms)
        loss = self.loss.float() if self.loss is not None else torch.tensor(float("nan"))
        loss_value, grad_norm, weight_max_value, all_finite = torch.stack(
            [loss.to(grad_norms.device), grad_norms.norm(), weight_max, finite.all().float()]).tolist()

        step = engine.global_steps + 1
        info = self.recorder.current_info()
        t = info.get("t") or [float("nan")]
        epoch = self.recorder.current_epoch
        epoch_text = f"epoch {epoch} " if epoch is not None else ""
        _say(f"step {step} {epoch_text}loss {loss_value:.4g} grad_norm {grad_norm:.4g} "
             f"lora_max {weight_max_value:.4g} t {min(t):.3f}-{max(t):.3f} "
             f"images {','.join(self.recorder.image_names(info))}")
        if not all_finite:
            nonfinite = [with_grad[i][0] for i in torch.nonzero(~finite).flatten().tolist()]
            self._stop_training(engine, step, loss_value, nonfinite, len(with_grad), info)

    def _stop_training(self, engine: DeepSpeedEngine, step: int, loss: float, nonfinite: list[str],
                       trainable_count: int, info: BatchInfo) -> None:
        import torch
        self.events_dir.mkdir(parents=True, exist_ok=True)
        stem = f"step{step:06d}-{int(time.time())}"
        report_file = self.events_dir / f"{stem}.json"
        dump_file = self.events_dir / f"{stem}.pt"
        report: NanReport = {
            "step": step,
            "epoch": self.recorder.current_epoch,
            "seed": self.seed,
            "loss": loss,
            "t": info.get("t", []),
            "latent_shape": info.get("shape"),
            "images": self.recorder.image_names(info),
            "nonfinite_grad_params": len(nonfinite),
            "trainable_params": trainable_count,
            "nonfinite_grad_layers": sorted({int(m[1]) for name in nonfinite if (m := LAYER_INDEX.match(name))}),
            "nonfinite_grad_examples": nonfinite[:MAX_LISTED],
            "dump": dump_file.name,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "torch": torch.__version__,
        }
        _say(f"第 {step} 步出现非有限梯度（{len(nonfinite)}/{trainable_count} 个 LoRA 参数），不更新权重，停止训练")
        _write_json(report_file, report)
        try:
            self._dump_inputs_and_weights(dump_file, step, info)
        except Exception as e:  # 诊断失败不能影响退出
            report["dump_error"] = repr(e)
        report["replay"] = self._replay(engine)
        _write_json(report_file, report)
        _say(f"诊断信息: {report_file}")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(NAN_EXIT_CODE)

    def _dump_inputs_and_weights(self, dump_file: Path, step: int, info: BatchInfo) -> None:
        import torch
        if self.recorder.current is None:
            raise ValueError("没有记录到这一步的输入")
        features, label = self.recorder.current
        torch.save({"step": step, "seed": self.seed, "captions": info.get("captions", []),
                    "features": _to_cpu(features), "label": _to_cpu(label),
                    "lora": {name: p.detach().cpu() for name, p in self.trainable or []}}, dump_file)

    def _replay(self, engine: DeepSpeedEngine) -> ReplayReport:
        import torch
        if self.recorder.current is None:
            return {"error": "没有记录到这一步的输入"}
        nonfinite_backward_order: list[str] = []
        report: ReplayReport = {"first_nonfinite_forward": None, "nonfinite_backward_order": nonfinite_backward_order}
        largest_output_of_layer: dict[str, float] = {}
        handles: list[RemovableHandle] = []

        def watch_gradient_of(name: str) -> Callable[[torch.Tensor], None]:
            def hook(grad: torch.Tensor) -> None:
                if (len(nonfinite_backward_order) < MAX_LISTED and name not in nonfinite_backward_order
                        and not torch.isfinite(grad).all()):
                    nonfinite_backward_order.append(name)
            return hook

        def watch_output_of(name: str) -> Callable[[nn.Module, object, object], None]:
            is_top_level_layer = "." not in name

            def hook(module: nn.Module, inputs: object, output: object) -> None:
                outputs = [output] if torch.is_tensor(output) else (
                    output if isinstance(output, (tuple, list)) else [])
                for tensor in outputs:
                    if not torch.is_tensor(tensor) or not tensor.is_floating_point():
                        continue
                    if report["first_nonfinite_forward"] is None and not torch.isfinite(tensor).all():
                        report["first_nonfinite_forward"] = name
                    if is_top_level_layer:
                        largest_output_of_layer[name] = max(largest_output_of_layer.get(name, 0.0),
                                                            tensor.detach().abs().max().float().item())
                    if tensor.requires_grad:
                        tensor.register_hook(watch_gradient_of(name))  # type: ignore[no-untyped-call]
            return hook

        try:
            module = engine.module
            trainable = self.trainable or []
            for _, p in trainable:
                p.grad = None
            for name, submodule in module.named_modules():
                if name:
                    handles.append(submodule.register_forward_hook(watch_output_of(name)))
            features, label = self.recorder.current
            device = engine.device
            features = tuple(x.to(device) if torch.is_tensor(x) else x for x in features)
            label = tuple(x.to(device) if torch.is_tensor(x) else x for x in label)
            with torch.enable_grad():
                loss = module.loss_fn(module(features), label)
                report["loss"] = loss.float().item()
                loss.backward()
            nonfinite = [name for name, p in trainable if p.grad is not None and not torch.isfinite(p.grad).all()]
            report["reproduced"] = bool(nonfinite) or not torch.isfinite(loss).item()
            report["nonfinite_grad_params"] = len(nonfinite)
            largest_first = sorted(largest_output_of_layer.items(), key=lambda name_and_peak: -name_and_peak[1])
            report["largest_layer_outputs"] = dict(largest_first[:MAX_LISTED_LAYER_OUTPUTS])
        except Exception as e:
            report["error"] = repr(e)
        finally:
            for handle in handles:
                handle.remove()
        return report


def _prefer_attention_backend(backend: str) -> None:
    import torch
    if backend == CUDNN_ATTENTION:
        from torch.nn.attention import SDPBackend
        # PyTorch 自己只在 compute capability 9.x/10.x 的显卡（H100、H200、B200、B300）上把 cuDNN 排在第一位
        cudnn = SDPBackend.CUDNN_ATTENTION.value
        others = [other for other in torch._C._get_sdp_priority_order() if other != cudnn]
        torch._C._set_sdp_priority_order([cudnn, *others])
        return
    # cuDNN 的反向传播有 bug：某一行 query 对所有 key 的分数都极低时，query 的梯度是 NaN，前向和 loss 都正常
    # （pytorch/pytorch#196678）。实测约每 1200 步碰上一次，都出在底模第 26 个 block 的自注意力。
    torch.backends.cuda.enable_cudnn_sdp(False)
    if backend == FLASH_ATTENTION_4:
        # PyTorch 2.14 才有这个函数。在这里才导入，flash 就不依赖它
        from torch.nn.attention import activate_flash_attention_impl
        # 把 flash 后端的前向和反向换成 flash-attn-4 的实现，scaled_dot_product_attention 的调用方不用改
        activate_flash_attention_impl(FLASH_ATTENTION_4_IMPLEMENTATION)


def _try_attention_backend(backend: str) -> None:
    # 只允许用选中的后端，按 DiT 自注意力的形状（bf16、没有 mask）跑一次前向和反向。
    # 这张显卡或这套版本跑不了的话，在加载模型之前就报错，而不是到训练第一步
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    only = SDPBackend.CUDNN_ATTENTION if backend == CUDNN_ATTENTION else SDPBackend.FLASH_ATTENTION
    # 用自己的随机数发生器，不动训练用的随机数：同一个种子换后端，噪声和时间步还是一样的
    query = torch.randn(1, PROBE_HEADS, PROBE_TOKENS, PROBE_HEAD_DIM, device="cuda", dtype=torch.bfloat16,
                        generator=torch.Generator("cuda").manual_seed(0), requires_grad=True)
    with sdpa_kernel(only):
        output = torch.nn.functional.scaled_dot_product_attention(query, query, query)
        (gradient,) = torch.autograd.grad(output.float().sum(), query)
    if not torch.isfinite(gradient).all():
        raise ValueError("试跑的梯度不是有限值")


def use_attention_backend(backend: str) -> None:
    if backend not in ATTENTION_BACKENDS:
        _say(f"不认识的 {ATTENTION_BACKEND} {backend!r}（可用: {', '.join(ATTENTION_BACKENDS)}）")
        raise SystemExit(ATTENTION_BACKEND_EXIT_CODE)
    try:
        _prefer_attention_backend(backend)
        # flash 是一直在用的后端，不试跑，启动过程和以前一样
        if backend != FLASH_ATTENTION:
            _try_attention_backend(backend)
    except Exception as e:  # 后端来自别的包和显卡驱动，会抛什么不由这里决定
        _say(f"注意力后端 {backend} 在这台机器上用不了: {e!r}")
        _say(f"把预设里的 {ATTENTION_BACKEND} 改成 {FLASH_ATTENTION}，或者命令行加 --attention-backend {FLASH_ATTENTION}")
        sys.stdout.flush()
        raise SystemExit(ATTENTION_BACKEND_EXIT_CODE) from e
    _say(f"注意力后端: {backend}")


def install(recorder: BatchRecorder, nan_guard: NanGuard, checkpoint_every_n_steps: int | None,
            pause: PreviewPause | None, max_steps: int) -> None:
    import utils.dataset as dataset_util
    import utils.pipeline as pipeline_util
    import utils.saver as saver_util
    from deepspeed.runtime.engine import DeepSpeedEngine

    loader_init = dataset_util.PipelineDataLoader.__init__
    loader_next = dataset_util.PipelineDataLoader.__next__
    module_init = pipeline_util.ManualPipelineModule.__init__
    take_model_step = DeepSpeedEngine._take_model_step
    process_step = saver_util.Saver.process_step

    def init_recording_inputs(loader: PipelineDataLoader, dataset: object, model_engine: object,
                              gradient_accumulation_steps: object, model: DiffusionPipeModel, *args: object,
                              **kwargs: object) -> None:
        if not getattr(model, ALREADY_RECORDING_INPUTS_MARK, False):
            prepare_inputs = model.prepare_inputs

            def prepare_and_remember(batch: dict[str, list[str]], *a: object, **k: object) -> FeaturesAndLabel:
                features, label = prepare_inputs(batch, *a, **k)
                recorder.remember(features, batch)
                return features, label

            model.prepare_inputs = prepare_and_remember
            setattr(model, ALREADY_RECORDING_INPUTS_MARK, True)
        loader_init(loader, dataset, model_engine, gradient_accumulation_steps, model, *args, **kwargs)

    def next_batch(loader: PipelineDataLoader) -> FeaturesAndLabel:
        epoch = loader.epoch  # 取出一个 epoch 的最后一个 batch 时 diffusion-pipe 就会加一，所以先记下
        item: FeaturesAndLabel = loader_next(loader)
        recorder.current = item
        recorder.current_epoch = epoch
        return item

    def init_recording_loss(module: ManualPipelineModule, *args: object,
                            loss_fn: Callable[[object, object], torch.Tensor] | None = None,
                            **kwargs: object) -> None:
        recording_loss_fn = loss_fn
        if loss_fn is not None:
            def recording_loss_fn(output: object, label: object) -> torch.Tensor:
                loss = loss_fn(output, label)
                nan_guard.loss = loss.detach()
                return loss
        module_init(module, *args, loss_fn=recording_loss_fn, **kwargs)

    def checked_model_step(engine: DeepSpeedEngine, *args: object, **kwargs: object) -> object:
        nan_guard.check_before_weight_update(engine)
        return take_model_step(engine, *args, **kwargs)

    def process_step_and_checkpoint(saver: Saver, step: int, examples: int) -> tuple[bool, bool]:
        # diffusion-pipe 每一步结束时调用：它先按 save_every_n_steps 保存 LoRA，这里接着保存训练状态。
        # 返回的 checkpointed 为真时，训练结束处不会重复保存
        checkpointed, saved = process_step(saver, step, examples)
        if checkpoint_every_n_steps and step % checkpoint_every_n_steps == 0 and not checkpointed:
            saver.save_checkpoint(step, examples)
            checkpointed = True
        # 最后一步不用停：训练进程马上就退出，最终的预览图在那之后出
        if saved and pause is not None and step < max_steps:
            pause.hold_until_released(step)
        return checkpointed, saved

    dataset_util.PipelineDataLoader.__init__ = init_recording_inputs
    dataset_util.PipelineDataLoader.__next__ = next_batch
    pipeline_util.ManualPipelineModule.__init__ = init_recording_loss
    DeepSpeedEngine._take_model_step = checked_model_step
    saver_util.Saver.process_step = process_step_and_checkpoint


def main() -> None:
    pipe_dir = Path.cwd()
    # 脚本所在目录（loralake/train）里有 models.py、settings.py，会挡住 diffusion-pipe 的同名包
    sys.path[0] = str(pipe_dir)
    config = cast(TrainToml, tomllib.loads(Path(_argument("--config")).read_text(encoding="utf-8")))
    seed = int(os.environ.get(SEED_ENV) or random.SystemRandom().randrange(MAX_SEED))

    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    _say(f"seed {seed}（设置环境变量 {SEED_ENV}={seed} 可以复现）")

    options = config.get(CONFIG_TABLE, {})
    use_attention_backend(options.get(ATTENTION_BACKEND, FLASH_ATTENTION))
    output_dir = Path(config["output_dir"])
    recorder = BatchRecorder(_image_names_by_caption(config))
    pause_seconds = float(options.get(PAUSE_AFTER_SAVE_SECONDS, 0))
    install(recorder, NanGuard(seed, output_dir / EVENTS_DIR, recorder),
            checkpoint_every_n_steps=int(options.get(CHECKPOINT_EVERY_N_STEPS, 0)) or None,
            pause=PreviewPause(output_dir / HOLD_FILE, pause_seconds) if pause_seconds else None,
            max_steps=int(config.get("max_steps", 0)))
    train_script = pipe_dir / "train.py"
    sys.argv[0] = str(train_script)
    runpy.run_path(str(train_script), run_name="__main__")


if __name__ == "__main__":
    main()
