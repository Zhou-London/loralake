# PixAI Tagger v1.0（Apache-2.0）的网络结构，照 Bedovyy/pixai-tagger-v1.0-timm 的 timm_arch.py 写成；
# 各层的属性名是权重文件里的键，不能改
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional

from ..fingerprint import open_on_white

INPUT_SIDE = 1008
PATCH_SIDE = 14
PATCHES_PER_SIDE = INPUT_SIDE // PATCH_SIDE
WIDTH = 1024
HEADS = 16
MLP_WIDTH = 4736
DEPTH = 32
WINDOW_SIDE = 24
BLOCKS_ATTENDING_TO_THE_WHOLE_IMAGE = frozenset({7, 15, 23, 31})
TAG_COUNT = 30877
LAYER_NORM_EPSILON = 1e-5
ROTARY_BASE = 10000.0
PIXEL_MEAN = PIXEL_STD = 0.5
IMAGES_PER_BATCH = 8
MAX_DECODING_THREADS = 8

type Probabilities = npt.NDArray[np.float32]

OutOfMemoryError = torch.OutOfMemoryError


def _rotations(head_width: int, side: int, step: float) -> Tensor:
    frequencies = 1.0 / ROTARY_BASE ** (torch.arange(0, head_width, 4)[:head_width // 4].float() / head_width)
    position = torch.arange(side * side, dtype=torch.float32)
    angles_across = torch.outer((position % side) * step, frequencies)
    angles_down = torch.outer(torch.div(position, side, rounding_mode="floor") * step, frequencies)
    return torch.cat([torch.polar(torch.ones_like(angles), angles) for angles in (angles_across, angles_down)], dim=-1)


def _rotated(tokens: Tensor, rotations: Tensor) -> Tensor:
    pairs = torch.view_as_complex(tokens.float().reshape(*tokens.shape[:-1], -1, 2))
    return torch.view_as_real(pairs * rotations).flatten(3).type_as(tokens)


def _split_into_windows(grid: Tensor, side: int) -> Tensor:
    per_side = PATCHES_PER_SIDE // side
    windows = grid.reshape(-1, per_side, side, per_side, side, WIDTH).permute(0, 1, 3, 2, 4, 5)
    return windows.reshape(-1, side * side, WIDTH)


def _joined_from_windows(windows: Tensor, side: int) -> Tensor:
    per_side = PATCHES_PER_SIDE // side
    grid = windows.reshape(-1, per_side, per_side, side, side, WIDTH).permute(0, 1, 3, 2, 4, 5)
    return grid.reshape(-1, PATCHES_PER_SIDE, PATCHES_PER_SIDE, WIDTH)


def _layer_norm() -> nn.LayerNorm:
    return nn.LayerNorm(WIDTH, eps=LAYER_NORM_EPSILON)


class Attention(nn.Module):
    rotations: Tensor

    def __init__(self, side: int, rotation_step: float) -> None:
        super().__init__()
        self.qkv = nn.Linear(WIDTH, WIDTH * 3)
        self.proj = nn.Linear(WIDTH, WIDTH)
        self.register_buffer("rotations", _rotations(WIDTH // HEADS, side, rotation_step), persistent=False)

    def forward(self, tokens: Tensor) -> Tensor:
        batch, length, _ = tokens.shape
        query, key, value = self.qkv(tokens).reshape(batch, length, 3, HEADS, -1).permute(2, 0, 3, 1, 4).unbind(0)
        attended = functional.scaled_dot_product_attention(
            _rotated(query, self.rotations), _rotated(key, self.rotations), value)
        projected: Tensor = self.proj(attended.transpose(1, 2).reshape(batch, length, WIDTH))
        return projected


class Mlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(WIDTH, MLP_WIDTH)
        self.fc2 = nn.Linear(MLP_WIDTH, WIDTH)

    def forward(self, tokens: Tensor) -> Tensor:
        output: Tensor = self.fc2(functional.gelu(self.fc1(tokens)))
        return output


class Block(nn.Module):
    def __init__(self, attends_to_the_whole_image: bool) -> None:
        super().__init__()
        self.window_side = PATCHES_PER_SIDE if attends_to_the_whole_image else WINDOW_SIDE
        self.norm1 = _layer_norm()
        self.attn = Attention(self.window_side, rotation_step=WINDOW_SIDE / self.window_side)
        self.norm2 = _layer_norm()
        self.mlp = Mlp()

    def forward(self, grid: Tensor) -> Tensor:
        windows = _split_into_windows(self.norm1(grid), self.window_side)
        grid = grid + _joined_from_windows(self.attn(windows), self.window_side)
        output: Tensor = grid + self.mlp(self.norm2(grid))
        return output


class PatchEmbed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, WIDTH, PATCH_SIDE, PATCH_SIDE, bias=False)

    def forward(self, images: Tensor) -> Tensor:
        grid: Tensor = self.proj(images).permute(0, 2, 3, 1)
        return grid


class AttentionPool(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.q = nn.Parameter(torch.zeros(WIDTH))
        self.kv = nn.Linear(WIDTH, WIDTH * 2)
        self.pos_embed = nn.Parameter(torch.zeros(PATCHES_PER_SIDE * PATCHES_PER_SIDE, WIDTH))
        self.proj = nn.Linear(WIDTH, WIDTH)

    def forward(self, tokens: Tensor) -> Tensor:
        batch, length, _ = tokens.shape
        key, value = (half.view(batch, length, HEADS, -1).transpose(1, 2)
                      for half in self.kv(self.norm(tokens) + self.pos_embed).chunk(2, dim=-1))
        query = self.q.expand(batch, 1, WIDTH).view(batch, 1, HEADS, -1).transpose(1, 2)
        pooled = functional.scaled_dot_product_attention(query, key, value)
        projected: Tensor = self.proj(pooled.transpose(1, 2).reshape(batch, WIDTH))
        return projected


class Tagger(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.pos_embed = nn.Parameter(torch.zeros(1, PATCHES_PER_SIDE, PATCHES_PER_SIDE, WIDTH))
        self.ln_pre = _layer_norm()
        self.blocks = nn.ModuleList(Block(index in BLOCKS_ATTENDING_TO_THE_WHOLE_IMAGE) for index in range(DEPTH))
        self.head_pool = AttentionPool()
        self.head = nn.Linear(WIDTH, TAG_COUNT)

    def forward(self, images: Tensor) -> Tensor:
        grid = self.ln_pre(self.patch_embed(images) + self.pos_embed)
        for block in self.blocks:
            grid = block(grid)
        logits: Tensor = self.head(self.head_pool(grid.flatten(1, 2)))
        return logits


def model_input(path: Path) -> Tensor:
    pixels = torch.from_numpy(np.array(open_on_white(path), dtype=np.uint8)).permute(2, 0, 1).float() / 255
    height, width = pixels.shape[-2:]
    scale = min(INPUT_SIDE / height, INPUT_SIDE / width)
    fitted_height, fitted_width = int(height * scale), int(width * scale)
    if (fitted_height, fitted_width) != (height, width):
        pixels = functional.interpolate(pixels[None], (fitted_height, fitted_width), mode="bilinear",
                                        antialias=True)[0]
    left, top = (INPUT_SIDE - fitted_width) // 2, (INPUT_SIDE - fitted_height) // 2
    black_bars = (left, INPUT_SIDE - fitted_width - left, top, INPUT_SIDE - fitted_height - top)
    return (functional.pad(pixels, black_bars) - PIXEL_MEAN) / PIXEL_STD


def _model_input_batches(paths: list[Path]) -> Iterator[Tensor]:
    with ThreadPoolExecutor(min(os.cpu_count() or 1, MAX_DECODING_THREADS)) as pool:
        for start in range(0, len(paths), IMAGES_PER_BATCH):
            yield torch.stack(list(pool.map(model_input, paths[start:start + IMAGES_PER_BATCH])))


def tag_probabilities(paths: list[Path], weights: Path) -> Iterator[Probabilities]:
    model = Tagger()
    model.load_state_dict(load_file(weights))
    model.eval()
    if torch.cuda.is_available():
        # .to(dtype) 会把旋转位置编码的复数缓冲区也转成实数，.half() 只动浮点参数
        model.cuda().half()
    try:
        with torch.inference_mode():
            for batch in _model_input_batches(paths):
                probabilities: Probabilities = model(batch.to(model.pos_embed)).float().sigmoid().cpu().numpy()
                yield probabilities
    finally:
        del model
        torch.cuda.empty_cache()
