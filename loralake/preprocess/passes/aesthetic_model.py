# aesthetic-shadow-v2（ViTForImageClassification, 1024x1024）的纯 PyTorch 推理实现；
# 各层的属性名对应 model.safetensors 中的权重键名，不能改
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional

from ..fingerprint import open_on_white

INPUT_SIDE = 1024
PATCH_SIDE = 64
PATCH_COUNT = (INPUT_SIDE // PATCH_SIDE) ** 2
WIDTH = 1536
HEADS = 16
MLP_WIDTH = 4192
DEPTH = 48
CLASSES = 2
HQ_CLASS_INDEX = 0
LAYER_NORM_EPSILON = 1e-12
IMAGE_MEAN = (0.65463551, 0.60715182, 0.61108185)
IMAGE_STD = (0.32903292, 0.32726001, 0.31909652)
IMAGES_PER_BATCH = 8
MAX_DECODING_THREADS = 8
UNUSED_POOLER_PREFIX = "vit.pooler."

type Scores = npt.NDArray[np.float32]

OutOfMemoryError = torch.OutOfMemoryError


def _layer_norm() -> nn.LayerNorm:
    return nn.LayerNorm(WIDTH, eps=LAYER_NORM_EPSILON)


class PatchEmbeddings(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Conv2d(3, WIDTH, kernel_size=PATCH_SIDE, stride=PATCH_SIDE)

    def forward(self, images: Tensor) -> Tensor:
        patches: Tensor = self.projection(images).flatten(2).transpose(1, 2)
        return patches


class Embeddings(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.position_embeddings = nn.Parameter(torch.zeros(1, PATCH_COUNT + 1, WIDTH))
        self.patch_embeddings = PatchEmbeddings()

    def forward(self, images: Tensor) -> Tensor:
        patches = self.patch_embeddings(images)
        cls_tokens = self.cls_token.expand(images.shape[0], -1, -1)
        tokens: Tensor = torch.cat((cls_tokens, patches), dim=1) + self.position_embeddings
        return tokens


class SelfAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key = nn.Linear(WIDTH, WIDTH)
        self.value = nn.Linear(WIDTH, WIDTH)

    def forward(self, tokens: Tensor) -> Tensor:
        batch, length, _ = tokens.shape
        head_dim = WIDTH // HEADS
        q = self.query(tokens).view(batch, length, HEADS, head_dim).transpose(1, 2)
        k = self.key(tokens).view(batch, length, HEADS, head_dim).transpose(1, 2)
        v = self.value(tokens).view(batch, length, HEADS, head_dim).transpose(1, 2)
        attended = functional.scaled_dot_product_attention(q, k, v)
        merged: Tensor = attended.transpose(1, 2).reshape(batch, length, WIDTH)
        return merged


class SelfOutput(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dense = nn.Linear(WIDTH, WIDTH)

    def forward(self, tokens: Tensor) -> Tensor:
        projected: Tensor = self.dense(tokens)
        return projected


class Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention = SelfAttention()
        self.output = SelfOutput()

    def forward(self, tokens: Tensor) -> Tensor:
        attended: Tensor = self.output(self.attention(tokens))
        return attended


class Intermediate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dense = nn.Linear(WIDTH, MLP_WIDTH)

    def forward(self, tokens: Tensor) -> Tensor:
        activated: Tensor = functional.gelu(self.dense(tokens))
        return activated


class Output(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dense = nn.Linear(MLP_WIDTH, WIDTH)

    def forward(self, hidden: Tensor, residual: Tensor) -> Tensor:
        added: Tensor = self.dense(hidden) + residual
        return added


class Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention = Attention()
        self.intermediate = Intermediate()
        self.output = Output()
        self.layernorm_before = _layer_norm()
        self.layernorm_after = _layer_norm()

    def forward(self, tokens: Tensor) -> Tensor:
        tokens = self.attention(self.layernorm_before(tokens)) + tokens
        updated: Tensor = self.output(self.intermediate(self.layernorm_after(tokens)), tokens)
        return updated


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.ModuleList(Layer() for _ in range(DEPTH))

    def forward(self, tokens: Tensor) -> Tensor:
        for block in self.layer:
            tokens = block(tokens)
        return tokens


class Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embeddings = Embeddings()
        self.encoder = Encoder()
        self.layernorm = _layer_norm()

    def forward(self, images: Tensor) -> Tensor:
        normalized: Tensor = self.layernorm(self.encoder(self.embeddings(images)))
        return normalized


class AestheticClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vit = Backbone()
        self.classifier = nn.Linear(WIDTH, CLASSES)

    def forward(self, images: Tensor) -> Tensor:
        sequence = self.vit(images)
        logits: Tensor = self.classifier(sequence[:, 0, :])
        return logits


def model_input(path: Path) -> Tensor:
    resized = open_on_white(path).resize((INPUT_SIDE, INPUT_SIDE), Image.Resampling.BILINEAR)
    pixels = torch.from_numpy(np.array(resized, dtype=np.uint8)).permute(2, 0, 1).float() / 255
    mean = torch.tensor(IMAGE_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGE_STD, dtype=torch.float32).view(3, 1, 1)
    return (pixels - mean) / std


def _model_input_batches(paths: list[Path]) -> Iterator[Tensor]:
    with ThreadPoolExecutor(min(os.cpu_count() or 1, MAX_DECODING_THREADS)) as pool:
        for start in range(0, len(paths), IMAGES_PER_BATCH):
            yield torch.stack(list(pool.map(model_input, paths[start:start + IMAGES_PER_BATCH])))


def hq_probabilities(paths: list[Path], weights: Path) -> Iterator[Scores]:
    model = AestheticClassifier()
    state_dict = {key: tensor for key, tensor in load_file(weights).items()
                  if not key.startswith(UNUSED_POOLER_PREFIX)}
    model.load_state_dict(state_dict)
    model.eval()
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model.to(device="cuda", dtype=dtype)
    try:
        with torch.inference_mode():
            target = model.classifier.weight
            for batch in _model_input_batches(paths):
                logits = model(batch.to(device=target.device, dtype=target.dtype)).float()
                scores: Scores = logits.softmax(dim=-1)[:, HQ_CLASS_INDEX].cpu().numpy()
                yield scores
    finally:
        del model
        torch.cuda.empty_cache()
