import gc
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from ...core.errors import LoralakeError

MAX_ONNX_THREADS = 8
ORT_LOG_SEVERITY_ERROR = 3
CUDA_PROVIDER = "CUDAExecutionProvider"
CPU_PROVIDER = "CPUExecutionProvider"
CUDA_PROVIDER_OPTIONS: dict[str, str] = {
    "arena_extend_strategy": "kSameAsRequested",
    "cudnn_conv_algo_search": "HEURISTIC",
}

type FloatArray = npt.NDArray[np.float32]
type ProviderEntry = str | tuple[str, dict[str, str]]

_DLLS_PRELOADED = False


class OnnxRuntimeError(LoralakeError):
    pass


@dataclass(frozen=True)
class OnnxTensorMeta:
    name: str
    shape: tuple[int | str | None, ...]


class OnnxSession(Protocol):
    @property
    def inputs(self) -> tuple[OnnxTensorMeta, ...]: ...

    @property
    def outputs(self) -> tuple[OnnxTensorMeta, ...]: ...

    def run(self, feeds: Mapping[str, FloatArray]) -> list[FloatArray]: ...


class _RawNodeArg(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def shape(self) -> Sequence[int | str | None]: ...


class _RawInferenceSession(Protocol):
    def get_inputs(self) -> Sequence[_RawNodeArg]: ...

    def get_outputs(self) -> Sequence[_RawNodeArg]: ...

    def run(self, output_names: Sequence[str] | None, input_feed: Mapping[str, FloatArray]) -> Sequence[object]: ...


def _meta_of(nodes: Sequence[_RawNodeArg]) -> tuple[OnnxTensorMeta, ...]:
    return tuple(OnnxTensorMeta(node.name, tuple(node.shape)) for node in nodes)


class _TypedOnnxSession:
    def __init__(self, session: _RawInferenceSession) -> None:
        self._session: _RawInferenceSession | None = session
        self._inputs = _meta_of(session.get_inputs())
        self._outputs = _meta_of(session.get_outputs())

    @property
    def inputs(self) -> tuple[OnnxTensorMeta, ...]:
        return self._inputs

    @property
    def outputs(self) -> tuple[OnnxTensorMeta, ...]:
        return self._outputs

    def run(self, feeds: Mapping[str, FloatArray]) -> list[FloatArray]:
        if self._session is None:
            raise OnnxRuntimeError("ONNX session has already been closed")
        raw_outputs = self._session.run(None, feeds)
        return [np.asarray(item, dtype=np.float32) for item in raw_outputs]

    def close(self) -> None:
        if self._session is None:
            return
        self._session = None
        gc.collect()


def _preferred_providers(available: Sequence[str]) -> list[ProviderEntry]:
    if CUDA_PROVIDER in available:
        return [(CUDA_PROVIDER, CUDA_PROVIDER_OPTIONS), CPU_PROVIDER]
    return [CPU_PROVIDER]


def _ensure_cuda_dlls_preloaded() -> None:
    global _DLLS_PRELOADED
    if _DLLS_PRELOADED:
        return
    import onnxruntime as ort

    preload = getattr(ort, "preload_dlls", None)
    if callable(preload):
        try:
            preload()
        except Exception:
            pass
    _DLLS_PRELOADED = True


def open_onnx_session(model_file: Path) -> _TypedOnnxSession:
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise OnnxRuntimeError(
            "ONNX inference requires onnxruntime",
            hint="install with 'pip install onnxruntime-gpu' (CUDA) or 'pip install onnxruntime' (CPU)",
        ) from e

    available = tuple(ort.get_available_providers())
    if CUDA_PROVIDER in available:
        _ensure_cuda_dlls_preloaded()

    options = ort.SessionOptions()
    options.intra_op_num_threads = min(os.cpu_count() or 1, MAX_ONNX_THREADS)
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = ORT_LOG_SEVERITY_ERROR

    provider_attempts: list[list[ProviderEntry]] = [_preferred_providers(available)]
    if provider_attempts[0] != [CPU_PROVIDER]:
        provider_attempts.append([CPU_PROVIDER])
    last_error: Exception | None = None
    for providers in provider_attempts:
        try:
            raw: _RawInferenceSession = ort.InferenceSession(str(model_file), sess_options=options, providers=providers)
            return _TypedOnnxSession(raw)
        except Exception as e:
            last_error = e
    raise OnnxRuntimeError(
        f"failed to load ONNX model {model_file.name}: {last_error}",
        hint="delete the cached model file and re-run to re-download",
    ) from last_error


@contextmanager
def onnx_session(model_file: Path) -> Iterator[OnnxSession]:
    session = open_onnx_session(model_file)
    try:
        yield session
    finally:
        session.close()
