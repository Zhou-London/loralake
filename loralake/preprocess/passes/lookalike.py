import os
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image

from ...core.errors import LoralakeError
from ...core.files import replaced_atomically
from ...core.net import Progress, RemoteFile
from ..fingerprint import KeyPair, file_signature, open_on_white

MODEL_FILE = "sscd_disc_large.torchscript.pt"
MODEL = RemoteFile(f"https://dl.fbaipublicfiles.com/sscd-copy-detection/{MODEL_FILE}",
                   sha256="16a196359f91e5fc4e774d5679244c8a661c182309ad4ede0c7e83f6a9861fa0")
MODEL_INPUT_SIDE = 320
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
EMBEDDING_FILE = ".dedup_embeddings.npz"
IMAGES_PER_BATCH = 32
MAX_DECODING_THREADS = 16
SIMILARITY_ROWS_PER_CHUNK = 1024
# 同一个画师的图彼此本来就像，比较两张图相似度比各自第 10 近邻高出多少
NEIGHBOURS_AS_ALIKE_AS_USUAL = 10
MIN_SIMILARITY_ABOVE_USUAL = 0.2

type Embedding = npt.NDArray[np.float32]
type ModelInput = npt.NDArray[np.uint8]


class LookalikeError(LoralakeError):
    pass


def model_path(cache_dir: Path) -> Path:
    return cache_dir / "sscd" / MODEL_FILE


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
        raise LookalikeError("visual dedup requires PyTorch", hint="run inside the training environment") from e

    def embed(batch: ModelInput, device: torch.device) -> Embedding:
        mean, std = (torch.tensor(values, device=device).view(1, 3, 1, 1) for values in (IMAGENET_MEAN, IMAGENET_STD))
        with torch.inference_mode():
            pixels = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float() / 255
            descriptors = torch.nn.functional.normalize(model((pixels - mean) / std).float(), dim=-1)
        embeddings: Embedding = descriptors.cpu().numpy()
        return embeddings

    # TorchScript 默认把相邻算子融合后现场编译成 CUDA 内核，pip 装的 PyTorch 不一定带 libnvrtc-builtins
    torch.jit.set_fusion_strategy([])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = torch.jit.load(str(model_file), map_location=device).eval()  # type: ignore[no-untyped-call]
    except RuntimeError as e:
        raise LookalikeError(f"failed to load {model_file}: {e}", hint="delete the file and re-run to re-download") from e
    try:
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
    finally:
        del model
        torch.cuda.empty_cache()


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


def lookalike_above_usual(
    embeddings: Mapping[str, Embedding],
    min_above_usual: float = MIN_SIMILARITY_ABOVE_USUAL,
) -> dict[KeyPair, float]:
    keys = sorted(embeddings)
    if len(keys) < 2:
        return {}
    vectors = np.stack([embeddings[key] for key in keys]).astype(np.float32)
    usual = _usual_similarity(vectors)
    scores: dict[KeyPair, float] = {}
    for start, similarities in _similarity_chunks(vectors):
        above_usual = similarities - (usual[start:start + len(similarities), None] + usual[None, :]) / 2
        for row, column in zip(*np.nonzero(above_usual >= min_above_usual)):
            if start + row < column:
                scores[(keys[start + row], keys[column])] = float(above_usual[row, column])
    return scores


def lookalike_pairs(embeddings: Mapping[str, Embedding]) -> list[KeyPair]:
    return list(lookalike_above_usual(embeddings))
