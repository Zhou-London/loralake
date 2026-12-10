import fnmatch
from dataclasses import dataclass
from pathlib import Path

from ..core.config import Config
from ..core.errors import LoralakeError

DIT_PATTERNS = ("anima-base*.safetensors",)
QWEN3_PATTERNS = ("qwen_3_06b*.safetensors", "qwen3_06b*.safetensors", "qwen3*0.6b*.safetensors")
VAE_PATTERNS = ("*qwen*image*vae*.safetensors", "qwen_image_vae*.safetensors")


class ModelNotFoundError(LoralakeError):
    pass


@dataclass(frozen=True)
class AnimaModels:
    dit: Path
    qwen3: Path
    vae: Path


def _newest_match(models_dir: Path | None, subdir: str, patterns: tuple[str, ...], label: str,
                  config_key: str) -> Path:
    directory = models_dir / subdir if models_dir else None
    if directory and directory.is_dir():
        matches = sorted(
            path for path in directory.iterdir()
            if path.is_file() and any(fnmatch.fnmatch(path.name.lower(), pattern) for pattern in patterns)
        )
        if matches:
            return matches[-1]
    raise ModelNotFoundError(
        f"{label} not found in {directory} (patterns: {', '.join(patterns)})",
        hint=f"set {config_key}=<path> in config",
    )


def _configured(path: Path | None, label: str) -> Path | None:
    if path is not None and not path.is_file():
        raise ModelNotFoundError(f"configured {label} not found: {path}")
    return path


def locate_anima_models(config: Config) -> AnimaModels:
    models_dir = config.comfyui_models_dir
    return AnimaModels(
        dit=_configured(config.anima_dit, "Anima DiT")
        or _newest_match(models_dir, "diffusion_models", DIT_PATTERNS, "Anima DiT", "ANIMA_DIT"),
        qwen3=_configured(config.anima_qwen3, "Qwen3 text encoder")
        or _newest_match(models_dir, "text_encoders", QWEN3_PATTERNS, "Qwen3 text encoder", "ANIMA_QWEN3"),
        vae=_configured(config.anima_vae, "VAE")
        or _newest_match(models_dir, "vae", VAE_PATTERNS, "Qwen-Image VAE", "ANIMA_VAE"),
    )
