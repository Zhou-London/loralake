import hashlib
import os
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import numpy.typing as npt
from PIL import Image

from ..core.errors import LoralakeError
from ..core.files import replaced_atomically
from .curation import KeyPair
from .fingerprint import file_signature, open_on_white

MODEL_FILE = "sscd_disc_large.torchscript.pt"
MODEL_URL = f"https://dl.fbaipublicfiles.com/sscd-copy-detection/{MODEL_FILE}"
MODEL_SHA256 = "16a196359f91e5fc4e774d5679244c8a661c182309ad4ede0c7e83f6a9861fa0"
MODEL_INPUT_SIDE = 320
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DOWNLOAD_CHUNK_SIZE = 1 << 20
DOWNLOAD_TIMEOUT = 60.0
EMBEDDING_FILE = ".dedup_embeddings.npz"
IMAGES_PER_BATCH = 32
MAX_DECODING_THREADS = 16
SIMILARITY_ROWS_PER_CHUNK = 1024
# 同一个画师的图彼此本来就像（线稿之间、同一套立绘模板之间尤其像），所以不看相似度本身，
# 看它比两张图各自「第 10 像的图」高出多少
NEIGHBOURS_AS_ALIKE_AS_USUAL = 10
MIN_SIMILARITY_ABOVE_USUAL = 0.2

type Embedding = npt.NDArray[np.float32]
type ModelInput = npt.NDArray[np.uint8]
type Progress = Callable[[int, int], None]


class LookalikeError(LoralakeError):
    pass


def model_path(cache_dir: Path) -> Path:
    return cache_dir / "sscd" / MODEL_FILE


async def download_model(client: httpx.AsyncClient, target: Path, on_progress: Progress) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    try:
        with replaced_atomically(target) as partial, partial.open("wb") as file:
            async with client.stream("GET", MODEL_URL, timeout=DOWNLOAD_TIMEOUT) as response:
                response.raise_for_status()
                total = int(response.headers.get("Content-Length") or 0)
                async for chunk in response.aiter_bytes(DOWNLOAD_CHUNK_SIZE):
                    file.write(chunk)
                    digest.update(chunk)
                    on_progress(file.tell(), total)
            if digest.hexdigest() != MODEL_SHA256:
                raise LookalikeError(f"下载到的 {MODEL_FILE} 校验值不对，已丢弃")
    except (httpx.HTTPError, OSError) as e:
        raise LookalikeError(f"{MODEL_FILE} 下载失败: {e!r}", hint=f"也可以手动下载 {MODEL_URL} 放到 {target}") from e


def _cached(dataset_dir: Path) -> dict[str, tuple[str, Embedding]]:
    try:
        with np.load(dataset_dir / EMBEDDING_FILE) as cache:
            keys, signatures = cache["keys"].tolist(), cache["signatures"].tolist()
            return dict(zip(keys, zip(signatures, cache["vectors"].astype(np.float32))))
    except (OSError, ValueError, KeyError):
        return {}


def cached_embeddings(dataset_dir: Path, signatures: Mapping[str, str]) -> dict[str, Embedding]:
    return {key: vector for key, (signature, vector) in _cached(dataset_dir).items()
            if signatures.get(key) == signature}


def _model_input(path: Path) -> ModelInput:
    stretched_to_square = open_on_white(path).resize((MODEL_INPUT_SIDE, MODEL_INPUT_SIDE), Image.Resampling.BICUBIC)
    return np.asarray(stretched_to_square, dtype=np.uint8)


def _model_input_batches(paths: list[Path]) -> Iterator[ModelInput]:
    with ThreadPoolExecutor(min(os.cpu_count() or 1, MAX_DECODING_THREADS)) as pool:
        for start in range(0, len(paths), IMAGES_PER_BATCH):
            yield np.stack(list(pool.map(_model_input, paths[start:start + IMAGES_PER_BATCH])))


def _embedded(batches: Iterator[ModelInput], model_file: Path) -> Iterator[Embedding]:
    try:
        import torch
    except ImportError as e:
        raise LookalikeError("按画面找相似图片需要 PyTorch", hint="训练环境里已经带有，在那个环境里运行即可") from e

    def embed(batch: ModelInput, device: torch.device) -> Embedding:
        mean, std = (torch.tensor(values, device=device).view(1, 3, 1, 1) for values in (IMAGENET_MEAN, IMAGENET_STD))
        with torch.inference_mode():
            pixels = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float() / 255
            descriptors = torch.nn.functional.normalize(model((pixels - mean) / std).float(), dim=-1)
        embeddings: Embedding = descriptors.cpu().numpy()
        return embeddings

    # TorchScript 默认把相邻算子融合后现场编译成 CUDA 内核，pip 装的 PyTorch 不一定带编译要用的 libnvrtc-builtins
    torch.jit.set_fusion_strategy([])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = torch.jit.load(str(model_file), map_location=device).eval()  # type: ignore[no-untyped-call]
    except RuntimeError as e:
        raise LookalikeError(f"{model_file} 无法加载: {e}", hint="删掉这个文件后重试，会重新下载") from e
    for batch in batches:
        try:
            embeddings = embed(batch, device)
        except torch.OutOfMemoryError:
            if device.type == "cpu":
                raise
            device = torch.device("cpu")
            model = model.to(device)
            torch.cuda.empty_cache()
            embeddings = embed(batch, device)
        yield embeddings


def images_without_embedding(dataset_dir: Path, paths: Mapping[str, Path]) -> list[str]:
    embedded = cached_embeddings(dataset_dir, {key: file_signature(path) for key, path in paths.items()})
    return [key for key in paths if key not in embedded]


def embed_new_images(dataset_dir: Path, paths: Mapping[str, Path], model_file: Path, on_progress: Progress) -> None:
    signatures = {key: file_signature(path) for key, path in paths.items()}
    embeddings = cached_embeddings(dataset_dir, signatures)
    new = [key for key in paths if key not in embeddings]
    if not new:
        return
    embedded = 0
    for batch in _embedded(_model_input_batches([paths[key] for key in new]), model_file):
        embeddings |= zip(new[embedded:embedded + len(batch)], batch)
        embedded += len(batch)
        on_progress(embedded, len(new))
    keys = sorted(embeddings)
    with replaced_atomically(dataset_dir / EMBEDDING_FILE) as partial, partial.open("wb") as file:
        np.savez(file, keys=np.array(keys), signatures=np.array([signatures[key] for key in keys]),
                 vectors=np.stack([embeddings[key] for key in keys]).astype(np.float16))


def _similarity_chunks(vectors: Embedding) -> Iterator[tuple[int, Embedding]]:
    for start in range(0, len(vectors), SIMILARITY_ROWS_PER_CHUNK):
        yield start, vectors[start:start + SIMILARITY_ROWS_PER_CHUNK] @ vectors.T


def _usual_similarity(vectors: Embedding) -> Embedding:
    itself = 1
    rank = min(NEIGHBOURS_AS_ALIKE_AS_USUAL, len(vectors) - 1) + itself
    return np.concatenate([np.partition(similarities, -rank, axis=1)[:, -rank]
                           for _, similarities in _similarity_chunks(vectors)])


def lookalike_pairs(embeddings: Mapping[str, Embedding]) -> list[KeyPair]:
    keys = sorted(embeddings)
    if len(keys) < 2:
        return []
    vectors = np.stack([embeddings[key] for key in keys]).astype(np.float32)
    usual = _usual_similarity(vectors)
    pairs: list[KeyPair] = []
    for start, similarities in _similarity_chunks(vectors):
        above_usual = similarities - (usual[start:start + len(similarities), None] + usual[None, :]) / 2
        for row, column in zip(*np.nonzero(above_usual >= MIN_SIMILARITY_ABOVE_USUAL)):
            if start + row < column:
                pairs.append((keys[start + row], keys[column]))
    return pairs
