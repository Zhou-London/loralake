"""本机配置：数据目录下的 config 文件（KEY=VALUE），模板见仓库里的 config.example。"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Self

# 代码目录（仓库根目录）：diffusion-pipe 子模块、内置预设
ROOT = Path(__file__).resolve().parents[2]
# 数据目录：config、datasets/、derived/、output/、.cache/、自己的 presets/。默认就是仓库根目录；
# Docker 镜像里代码和数据分开放，用环境变量 LORALAKE_HOME 指定
DATA_ROOT = Path(os.environ.get("LORALAKE_HOME") or ROOT).expanduser().absolute()
CONFIG_PATH = DATA_ROOT / "config"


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
    return values


def _resolve(value: str) -> Path:
    """相对路径以数据目录为准。"""
    path = Path(value)
    return path if path.is_absolute() else DATA_ROOT / path


def _optional(value: str | None) -> Path | None:
    return _resolve(value) if value else None


@dataclass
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
            dataset_dir=_resolve(get("DATASET_DIR") or "datasets"),
            derived_dir=_resolve(get("DERIVED_DIR") or "derived"),
            output_dir=_resolve(get("OUTPUT_DIR") or "output"),
            cache_dir=DATA_ROOT / ".cache",
            # 环境变量优先：Docker 里模型目录挂在 /models，config 里写的是宿主机路径
            comfyui_models_dir=_optional(os.environ.get("COMFY_MODELS_PATH") or get("COMFY_MODELS_PATH")),
            anima_dit=_optional(get("ANIMA_DIT")),
            anima_qwen3=_optional(get("ANIMA_QWEN3")),
            anima_vae=_optional(get("ANIMA_VAE")),
            danbooru_login=get("DANBOORU_LOGIN", ""),
            danbooru_api_key=get("DANBOORU_API_KEY", ""),
            hf_token=get("HF_API_KEY") or os.environ.get("HF_TOKEN", ""),
            hf_repo=get("HF_REPO") or get("HF_UPLOAD_REPO", ""),  # HF_UPLOAD_REPO 是旧名字
            proxy=get("PROXY", ""),
            cdn_workers=int(get("DOWNLOAD_WORKERS") or 8),
            mirror_workers=int(get("MIRROR_WORKERS") or 32),
        )

    @property
    def has_danbooru_auth(self) -> bool:
        return bool(self.danbooru_login and self.danbooru_api_key)

    @property
    def has_partial_danbooru_auth(self) -> bool:
        return bool(self.danbooru_login) != bool(self.danbooru_api_key)
