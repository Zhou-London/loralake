"""由 DeepSpeed 代替 diffusion-pipe 的 train.py 启动：装上检查后再原样运行 train.py（不改子模块）。

- 每一步在 train.log 里多打一行 [loralake]：loss、梯度范数、LoRA 权重最大值、这一步的时间步 t 和图片
- 优化器更新权重之前检查梯度，出现 NaN/inf 就不让这一步生效：写下诊断信息，重放这个 batch 找出最先
  出现非有限值的模块，然后以 NAN_EXIT_CODE 退出，由 llk 回退到上一个训练状态重试（见 session.py）
- 关掉 PyTorch 的 cuDNN 注意力后端：它在 H100/H200/B200 上是默认首选，但反向传播偶尔给 query 算出 NaN 梯度
  （见 main 里的说明），关掉后用 flash attention
- 每次启动用新的随机种子并记进日志；设置环境变量 LORALAKE_SEED 可以指定种子，用来复现
- 按步数保存训练状态：diffusion-pipe 自己只能按 epoch 或分钟保存，这里读 train.toml 里 [loralake] 表的
  checkpoint_every_n_steps，到了间隔就在这一步结束时保存
- 出预览图时暂停训练：[loralake] 表里有 pause_after_save_seconds 时，每次保存完就停在两步之间，把缓存的显存
  还给显卡，等 llk 出完这次的预览图（删掉 output_dir 下的 preview_hold 文件）再继续；最多等这么多秒

这个文件在 diffusion-pipe 目录下运行，只能依赖标准库和训练环境里的包，不能 import loralake。
"""

import json
import os
import random
import re
import runpy
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

LOG_PREFIX = "[loralake]"
NAN_EXIT_CODE = 86
EVENTS_DIR = "nan_events"
SEED_ENV = "LORALAKE_SEED"
# train.toml 里给这个文件看的设置（settings.py 写入）：[loralake] 表，diffusion-pipe 不认识也不会读
CONFIG_TABLE = "loralake"
CHECKPOINT_EVERY = "checkpoint_every_n_steps"
PAUSE_TIMEOUT = "pause_after_save_seconds"
# 暂停期间 output_dir 下有这个文件，llk 删掉它训练就继续
HOLD_FILE = "preview_hold"
HOLD_POLL_SECONDS = 0.2
MAX_LISTED = 20
REMEMBERED_BATCHES = 8
LAYER_INDEX = re.compile(r"^(\d+)\.")


def _arg_value(flag: str) -> str:
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == flag and i + 1 < len(args):
            return args[i + 1]
        if arg.startswith(f"{flag}="):
            return arg.split("=", 1)[1]
    raise SystemExit(f"{LOG_PREFIX} 缺少参数 {flag}")


def _caption_index(config: dict[str, Any]) -> dict[str, str]:
    """caption 文本 → 图片文件名（不含扩展名），用来在日志里写出每一步用了哪些图。"""
    index: dict[str, str] = {}
    try:
        dataset = tomllib.loads(Path(config["dataset"]).read_text(encoding="utf-8"))
        for directory in dataset.get("directory", []):
            for caption_file in Path(directory["path"]).glob("*.txt"):
                index.setdefault(caption_file.read_text(encoding="utf-8").strip(), caption_file.stem)
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        pass
    return index


def _is_main_process() -> bool:
    return os.environ.get("RANK", "0") == "0"


def _say(message: str) -> None:
    if _is_main_process():
        print(f"{LOG_PREFIX} {message}", flush=True)


class Guard:
    def __init__(self, seed: int, events_dir: Path, captions: dict[str, str], checkpoint_every: int = 0,
                 pause_timeout: float = 0, max_steps: int = 0) -> None:
        self.seed = seed
        self.checkpoint_every = checkpoint_every  # 每隔多少步保存一次训练状态，0 是不按步数保存
        self.pause_timeout = pause_timeout  # 每次保存后最多暂停多少秒等预览图，0 是不暂停
        self.max_steps = max_steps
        self.hold_file = events_dir.parent / HOLD_FILE
        self.events_dir = events_dir
        self.captions = captions
        self.batches: dict[int, dict[str, Any]] = {}  # noisy_latents 的 data_ptr → 这个 batch 的 caption 和 t
        self.current: Any = None  # 这一步送进模型的 (features, label)
        self.loss: Any = None
        self.epoch: int | None = None  # 这一步的 batch 属于哪个 epoch
        self.params: list[tuple[str, Any]] | None = None

    # ---- 记录每一步的输入 ----

    def remember(self, features: Any, batch: dict[str, Any]) -> None:
        import torch
        try:
            t = features[1]
            info = {
                "captions": list(batch.get("caption") or []),
                "t": t.detach().float().flatten().tolist() if torch.is_tensor(t) else [],
                "shape": list(features[0].shape),
            }
            self.batches[features[0].data_ptr()] = info
            while len(self.batches) > REMEMBERED_BATCHES:
                self.batches.pop(next(iter(self.batches)))
        except (IndexError, TypeError, AttributeError):
            pass

    def current_info(self) -> dict[str, Any]:
        try:
            return self.batches.get(self.current[0][0].data_ptr(), {})
        except (IndexError, TypeError, AttributeError):
            return {}

    def image_names(self, info: dict[str, Any]) -> list[str]:
        return [self.captions.get(caption.strip(), caption[:30]) for caption in info.get("captions", [])]

    def install(self) -> None:
        import utils.dataset as dataset_util
        import utils.pipeline as pipeline_util
        import utils.saver as saver_util
        from deepspeed.runtime.engine import DeepSpeedEngine

        guard = self
        loader_init = dataset_util.PipelineDataLoader.__init__
        loader_next = dataset_util.PipelineDataLoader.__next__
        module_init = pipeline_util.ManualPipelineModule.__init__
        take_model_step = DeepSpeedEngine._take_model_step
        process_step = saver_util.Saver.process_step

        def init(loader: Any, dataset: Any, model_engine: Any, gradient_accumulation_steps: Any, model: Any,
                 *args: Any, **kwargs: Any) -> None:
            if not getattr(model, "_loralake_guarded", False):
                prepare_inputs = model.prepare_inputs

                def guarded_prepare_inputs(batch: Any, *a: Any, **k: Any) -> Any:
                    features, label = prepare_inputs(batch, *a, **k)
                    guard.remember(features, batch)
                    return features, label

                model.prepare_inputs = guarded_prepare_inputs
                model._loralake_guarded = True
            loader_init(loader, dataset, model_engine, gradient_accumulation_steps, model, *args, **kwargs)

        def next_batch(loader: Any) -> Any:
            epoch = loader.epoch  # 取出一个 epoch 的最后一个 batch 时 diffusion-pipe 就会加一，所以先记下
            item = loader_next(loader)
            guard.current = item
            guard.epoch = epoch
            return item

        def pipeline_init(module: Any, *args: Any, loss_fn: Any = None, **kwargs: Any) -> None:
            if loss_fn is not None:
                inner = loss_fn

                def loss_fn(output: Any, label: Any) -> Any:
                    loss = inner(output, label)
                    guard.loss = loss.detach()
                    return loss
            module_init(module, *args, loss_fn=loss_fn, **kwargs)

        def guarded_step(engine: Any, *args: Any, **kwargs: Any) -> Any:
            guard.check(engine)
            return take_model_step(engine, *args, **kwargs)

        def saving_step(saver: Any, step: int, examples: int) -> tuple[bool, bool]:
            # diffusion-pipe 每一步结束时调用：它先按 save_every_n_steps 保存 LoRA，这里接着保存训练状态。
            # 返回的 checkpointed 为真时，训练结束处不会重复保存
            checkpointed, saved = process_step(saver, step, examples)
            if guard.checkpoint_every and step % guard.checkpoint_every == 0 and not checkpointed:
                saver.save_checkpoint(step, examples)
                checkpointed = True
            # 最后一步不用停：训练进程马上就退出，最终的预览图在那之后出
            if saved and guard.pause_timeout and step < guard.max_steps:
                guard.pause(step)
            return checkpointed, saved

        dataset_util.PipelineDataLoader.__init__ = init
        dataset_util.PipelineDataLoader.__next__ = next_batch
        pipeline_util.ManualPipelineModule.__init__ = pipeline_init
        DeepSpeedEngine._take_model_step = guarded_step
        saver_util.Saver.process_step = saving_step

    # ---- 保存之后暂停，等预览图 ----

    def pause(self, step: int) -> None:
        import gc

        import torch
        gc.collect()
        torch.cuda.empty_cache()  # 缓存着没在用的显存还给显卡，让给出图；模型权重和优化器状态不动
        self.hold_file.touch()
        _say(f"paused step {step}")
        deadline = time.monotonic() + self.pause_timeout
        while self.hold_file.exists():
            if time.monotonic() > deadline:  # llk 没了或者出图卡住了，训练不能一直等下去
                _say(f"等了 {self.pause_timeout:g} 秒预览图还没出完，继续训练")
                self.hold_file.unlink(missing_ok=True)
                break
            time.sleep(HOLD_POLL_SECONDS)
        _say(f"resumed step {step}")

    # ---- 每一步更新权重之前 ----

    def check(self, engine: Any) -> None:
        import torch
        if self.params is None:
            self.params = [(name, p) for name, p in engine.module.named_parameters() if p.requires_grad]
        with_grad = [(name, p) for name, p in self.params if p.grad is not None]
        if not with_grad:
            return
        grad_norms = torch.stack(torch._foreach_norm([p.grad for _, p in with_grad])).float()
        weight_max = torch.stack(torch._foreach_norm([p.detach() for _, p in with_grad], ord=float("inf"))).float().max()
        finite = torch.isfinite(grad_norms)
        loss = self.loss.float() if self.loss is not None else torch.tensor(float("nan"))
        summary = torch.stack([loss.to(grad_norms.device), grad_norms.norm(), weight_max, finite.all().float()]).tolist()
        loss_value, grad_norm, weight_max_value, all_finite = summary

        step = engine.global_steps + 1
        info = self.current_info()
        t = info.get("t") or [float("nan")]
        epoch = f"epoch {self.epoch} " if self.epoch is not None else ""
        _say(f"step {step} {epoch}loss {loss_value:.4g} grad_norm {grad_norm:.4g} lora_max {weight_max_value:.4g} "
             f"t {min(t):.3f}-{max(t):.3f} images {','.join(self.image_names(info))}")
        if not all_finite:
            bad = [with_grad[i][0] for i in torch.nonzero(~finite).flatten().tolist()]
            self.on_nonfinite(engine, step, loss_value, bad, len(with_grad), info)

    def on_nonfinite(self, engine: Any, step: int, loss: float, bad: list[str], total: int,
                     info: dict[str, Any]) -> None:
        import torch
        self.events_dir.mkdir(parents=True, exist_ok=True)
        stem = f"step{step:06d}-{int(time.time())}"
        event_file = self.events_dir / f"{stem}.json"
        dump_file = self.events_dir / f"{stem}.pt"
        layers = sorted({int(m[1]) for name in bad if (m := LAYER_INDEX.match(name))})
        event: dict[str, Any] = {
            "step": step,
            "epoch": self.epoch,
            "seed": self.seed,
            "loss": loss,
            "t": info.get("t", []),
            "latent_shape": info.get("shape"),
            "images": self.image_names(info),
            "nonfinite_grad_params": len(bad),
            "trainable_params": total,
            "nonfinite_grad_layers": layers,
            "nonfinite_grad_examples": bad[:MAX_LISTED],
            "dump": dump_file.name,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "torch": torch.__version__,
        }
        _say(f"第 {step} 步出现非有限梯度（{len(bad)}/{total} 个 LoRA 参数），不更新权重，停止训练")
        self._write(event_file, event)
        try:
            features, label = self.current
            torch.save({"step": step, "seed": self.seed, "captions": info.get("captions", []),
                        "features": _to_cpu(features), "label": _to_cpu(label),
                        "lora": {name: p.detach().cpu() for name, p in self.params or []}}, dump_file)
        except Exception as e:  # 诊断失败不能影响退出
            event["dump_error"] = repr(e)
        event["replay"] = self.replay(engine)
        self._write(event_file, event)
        _say(f"诊断信息: {event_file}")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(NAN_EXIT_CODE)

    def replay(self, engine: Any) -> dict[str, Any]:
        """用同一个 batch（同样的噪声和 t）再跑一遍前向和反向，记下最先出现非有限值的模块。"""
        import torch
        if self.current is None:
            return {"error": "没有记录到这一步的输入"}
        result: dict[str, Any] = {"first_nonfinite_forward": None, "nonfinite_backward_order": []}
        peaks: dict[str, float] = {}
        handles = []

        def forward_hook(name: str) -> Any:
            def hook(module: Any, inputs: Any, output: Any) -> None:
                tensors = [output] if torch.is_tensor(output) else [
                    x for x in (output if isinstance(output, (tuple, list)) else []) if torch.is_tensor(x)]
                for tensor in tensors:
                    if not tensor.is_floating_point():
                        continue
                    if result["first_nonfinite_forward"] is None and not torch.isfinite(tensor).all():
                        result["first_nonfinite_forward"] = name
                    if "." not in name:  # 流水线的顶层层（每个 transformer block 一层）
                        peaks[name] = max(peaks.get(name, 0.0), tensor.detach().abs().max().float().item())
                    if tensor.requires_grad:
                        tensor.register_hook(backward_hook(name))
            return hook

        def backward_hook(name: str) -> Any:
            def hook(grad: Any) -> None:
                order = result["nonfinite_backward_order"]
                if len(order) < MAX_LISTED and name not in order and not torch.isfinite(grad).all():
                    order.append(name)
            return hook

        try:
            module = engine.module
            for _, p in self.params or []:
                p.grad = None
            for name, submodule in module.named_modules():
                if name:
                    handles.append(submodule.register_forward_hook(forward_hook(name)))
            features, label = self.current
            device = engine.device
            features = tuple(x.to(device) if torch.is_tensor(x) else x for x in features)
            label = tuple(x.to(device) if torch.is_tensor(x) else x for x in label)
            with torch.enable_grad():
                loss = module.loss_fn(module(features), label)
                result["loss"] = loss.float().item()
                loss.backward()
            bad = [name for name, p in self.params or [] if p.grad is not None and not torch.isfinite(p.grad).all()]
            result["reproduced"] = bool(bad) or not torch.isfinite(loss).item()
            result["nonfinite_grad_params"] = len(bad)
            result["largest_layer_outputs"] = dict(sorted(peaks.items(), key=lambda kv: -kv[1])[:5])
        except Exception as e:
            result["error"] = repr(e)
        finally:
            for handle in handles:
                handle.remove()
        return result

    @staticmethod
    def _write(path: Path, data: dict[str, Any]) -> None:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _to_cpu(value: Any) -> Any:
    import torch
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, (tuple, list)):
        return type(value)(_to_cpu(x) for x in value)
    return value


def main() -> None:
    pipe_dir = Path.cwd()
    # 脚本所在目录（loralake/train）里有 models.py、settings.py，会挡住 diffusion-pipe 的同名包
    sys.path[0] = str(pipe_dir)
    config = tomllib.loads(Path(_arg_value("--config")).read_text(encoding="utf-8"))
    seed = int(os.environ.get(SEED_ENV) or random.SystemRandom().randrange(2**31))

    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    _say(f"seed {seed}（设置环境变量 {SEED_ENV}={seed} 可以复现）")
    # PyTorch 在 sm90/sm100 的显卡（H100、H200、B200）上优先用 cuDNN 算 scaled_dot_product_attention。它的反向
    # 传播有 bug：某一行 query 对所有 key 的分数都极低时，query 的梯度是 NaN，前向和 loss 都正常
    # （pytorch/pytorch#196678）。实测约每 1200 步碰上一次，都出在底模第 26 个 block 的自注意力。
    # 关掉后 PyTorch 改用 flash attention，消费级显卡上本来用的就是它。
    torch.backends.cuda.enable_cudnn_sdp(False)
    _say("已关闭 cuDNN 注意力后端，注意力用 flash attention")

    options = config.get(CONFIG_TABLE, {})
    Guard(seed, Path(config["output_dir"]) / EVENTS_DIR, _caption_index(config), int(options.get(CHECKPOINT_EVERY, 0)),
          float(options.get(PAUSE_TIMEOUT, 0)), int(config.get("max_steps", 0))).install()
    train_script = pipe_dir / "train.py"
    sys.argv[0] = str(train_script)
    runpy.run_path(str(train_script), run_name="__main__")


if __name__ == "__main__":
    main()
