"""用 diffusion-pipe 自带的 ComfyUI 当推理库，给 LoRA 出预览图。由 preview.py 另起进程运行：

    python sample.py <ComfyUI 目录> <底模> <Qwen3 文本编码器> <VAE>

启动时先把三个模型加载好，然后从标准输入一行一行读任务文件的路径，每个任务给一个 LoRA 出几张图。
在标准输出报告：加载好了写一行 READY，一个任务出完写 DONE，出错写 FAILED。标准输入关闭时退出。

出图用的就是 ComfyUI 里的那套加载、套 LoRA、采样和解码的代码，所以和在 ComfyUI 里用同样的参数出的图一致。
模型只在启动时加载一次，换 LoRA 时由 ComfyUI 在同一份底模上换补丁。出图时模型搬进显存（显存不够时 ComfyUI
会自己只搬一部分），出完就退回内存，把显存让给训练。

这个文件在训练环境里单独运行，只依赖标准库和 ComfyUI 用到的包，不 import loralake。
"""

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import TypedDict

LATENT_CHANNELS = 16
LATENT_SCALE = 8
LORA_STRENGTH = 1.0
READY = "ready"
DONE = "done"
FAILED = "failed"
BASE_MODEL_LABEL = "base model"


class SampleImage(TypedDict):
    prompt: str
    seed: int
    file: str


class SampleJob(TypedDict):
    lora: str | None
    width: int
    height: int
    steps: int
    cfg: float
    sampler: str
    scheduler: str
    negative: str
    images: list[SampleImage]


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def main() -> None:
    comfyui, dit_path, qwen3_path, vae_path = sys.argv[1:5]
    # 标准输出只用来向 preview.py 报告结果；ComfyUI 自己打印的东西改到标准错误（日志）里
    report = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    # 脚本所在目录（loralake/train）里的 models.py 等会挡住 ComfyUI 的同名模块，换成 ComfyUI 的目录
    sys.path[0] = comfyui

    import comfy.model_management
    import comfy.sample
    import comfy.sd
    import comfy.utils
    import numpy as np
    import torch
    from PIL import Image

    def say(word: str) -> None:
        report.write(word + "\n")
        report.flush()

    def render(job: SampleJob) -> None:
        lora_path = job["lora"]
        if lora_path is None:
            patched_model, patched_clip = model, clip
        else:
            lora = comfy.utils.load_torch_file(lora_path, safe_load=True)
            patched_model, patched_clip = comfy.sd.load_lora_for_models(model, clip, lora, LORA_STRENGTH, LORA_STRENGTH)
        negative = patched_clip.encode_from_tokens_scheduled(patched_clip.tokenize(job["negative"]))
        for image in job["images"]:
            positive = patched_clip.encode_from_tokens_scheduled(patched_clip.tokenize(image["prompt"]))
            latent = torch.zeros([1, LATENT_CHANNELS, job["height"] // LATENT_SCALE, job["width"] // LATENT_SCALE],
                                 device=comfy.model_management.intermediate_device())
            latent = comfy.sample.fix_empty_latent_channels(patched_model, latent)
            noise = comfy.sample.prepare_noise(latent, image["seed"])
            samples = comfy.sample.sample(patched_model, noise, job["steps"], job["cfg"], job["sampler"],
                                          job["scheduler"], positive, negative, latent, seed=image["seed"],
                                          disable_pbar=True)
            decoded = vae.decode(samples)
            if decoded.ndim == 5:  # 视频 VAE 多一维帧数
                decoded = decoded.reshape(-1, *decoded.shape[-3:])
            pixels = (decoded[0].float().cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
            Image.fromarray(pixels).save(image["file"])

    def return_vram_to_training() -> None:
        # 实测下次出图时从内存搬回显存几乎不花时间，留在显存里省不了什么，
        # 反而可能在训练后来需要更多显存时把训练挤爆
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            log(f"models offloaded to CPU ({free / 2**30:.1f} / {total / 2**30:.1f} GB VRAM free)")

    # ComfyUI 执行节点时就是在 inference_mode 里，Anima 的模型代码也靠它区分推理和训练
    with torch.inference_mode():
        started = time.monotonic()
        model = comfy.sd.load_diffusion_model(dit_path)
        clip = comfy.sd.load_clip(ckpt_paths=[qwen3_path])
        vae_weights, vae_metadata = comfy.utils.load_torch_file(vae_path, return_metadata=True)
        vae = comfy.sd.VAE(sd=vae_weights, metadata=vae_metadata)
        log(f"models loaded in {time.monotonic() - started:.1f}s")
        say(READY)

        for line in iter(sys.stdin.readline, ""):
            if not (job_file := line.strip()):
                continue
            started = time.monotonic()
            try:
                job: SampleJob = json.loads(Path(job_file).read_text(encoding="utf-8"))
                render(job)
                subject = Path(job["lora"]).name if job["lora"] is not None else BASE_MODEL_LABEL
                log(f"{subject}: rendered {len(job['images'])} image(s) in {time.monotonic() - started:.1f}s")
                result = DONE
            except Exception:  # 一次出图失败（比如显存不够）不让进程退出，下一个 LoRA 还能接着出
                traceback.print_exc()
                result = FAILED
            try:
                return_vram_to_training()  # 先把显存让出来再报告结果
            except Exception:
                traceback.print_exc()
            say(result)


if __name__ == "__main__":
    main()
