import os
from dataclasses import dataclass
from pathlib import Path
from typing import Self

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT_ENV = "LORALAKE_HOME"
DATA_ROOT = Path(os.environ.get(DATA_ROOT_ENV) or REPO_ROOT).expanduser().absolute()
CONFIG_PATH = DATA_ROOT / "config"
RENAMED_KEYS = {"HF_UPLOAD_REPO": "HF_REPO"}
DEFAULT_CDN_WORKERS = 8
DEFAULT_MIRROR_WORKERS = 32


def _parse_config_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip().upper()] = value.strip().strip('"').strip("'")
    for old_key, new_key in RENAMED_KEYS.items():
        if not values.get(new_key) and old_key in values:
            values[new_key] = values[old_key]
    return values


def _under_data_root(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else DATA_ROOT / path


def _optional_path(value: str | None) -> Path | None:
    return _under_data_root(value) if value else None


@dataclass(frozen=True)
class Config:
    dataset_dir: Path
    derived_dir: Path
    output_dir: Path
    cache_dir: Path
    comfyui_models_dir: Path | None
    anima_dit: Path | None
    anima_qwen3: Path | None
    anima_vae: Path | None
    danbooru_login: str
    danbooru_api_key: str
    hf_token: str
    hf_repo: str
    proxy: str
    cdn_workers: int
    mirror_workers: int

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> Self:
        values = _parse_config_file(path)
        get = values.get
        return cls(
            dataset_dir=_under_data_root(get("DATASET_DIR") or "datasets"),
            derived_dir=_under_data_root(get("DERIVED_DIR") or "derived"),
            output_dir=_under_data_root(get("OUTPUT_DIR") or "output"),
            cache_dir=DATA_ROOT / ".cache",
            # 环境变量优先：Docker 里模型目录挂在 /models，config 里写的是宿主机路径
            comfyui_models_dir=_optional_path(os.environ.get("COMFY_MODELS_PATH") or get("COMFY_MODELS_PATH")),
            anima_dit=_optional_path(get("ANIMA_DIT")),
            anima_qwen3=_optional_path(get("ANIMA_QWEN3")),
            anima_vae=_optional_path(get("ANIMA_VAE")),
            danbooru_login=get("DANBOORU_LOGIN", ""),
            danbooru_api_key=get("DANBOORU_API_KEY", ""),
            hf_token=get("HF_API_KEY") or os.environ.get("HF_TOKEN", ""),
            hf_repo=get("HF_REPO", ""),
            proxy=get("PROXY", ""),
            cdn_workers=int(get("DOWNLOAD_WORKERS") or DEFAULT_CDN_WORKERS),
            mirror_workers=int(get("MIRROR_WORKERS") or DEFAULT_MIRROR_WORKERS),
        )

    @property
    def has_danbooru_auth(self) -> bool:
        return bool(self.danbooru_login and self.danbooru_api_key)

    @property
    def has_partial_danbooru_auth(self) -> bool:
        return bool(self.danbooru_login) != bool(self.danbooru_api_key)
