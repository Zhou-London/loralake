# syntax=docker/dockerfile:1
# loralake 运行镜像：Ubuntu 24.04 + Python 3.12 + PyTorch 2.9.0（CUDA 13.0）+ diffusion-pipe 依赖 + llk。
# 依赖版本和 install.sh 一样按 env/constraints.txt 锁定（Python / CUDA / PyTorch 版本改的时候两边一起改）。
# 镜像里没有 NVIDIA 驱动，由宿主机的 NVIDIA Container Toolkit 提供（驱动 580 及以上）。
#
# 用法见 README 的「Docker」一节（compose.yaml）。构建（先初始化子模块）：
#   git submodule update --init --recursive
#   docker build -t loralake .
FROM ubuntu:24.04

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu130

# CUDA_HOME：deepspeed 在 import 时要找 nvcc，用 pip 装的 nvidia-cuda-nvcc，不需要几个 GB 的 CUDA devel 镜像
# TRITON_PTXAS_PATH：triton 自带的 ptxas 是 CUDA 12.8 的，不认识 B300（sm_103），compile = true 时会编译失败；
# 改用 nvidia-cuda-nvcc 里 CUDA 13.0 的 ptxas
ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    UV_LINK_MODE=copy \
    CUDA_HOME=/opt/venv/lib/python3.12/site-packages/nvidia/cu13 \
    TRITON_PTXAS_PATH=/opt/venv/lib/python3.12/site-packages/nvidia/cu13/bin/ptxas

# build-essential 和 python3.12-dev：triton 运行时要编译小段 C 代码；没有 wheel 的依赖（deepspeed）也要编译
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3.12 python3.12-venv python3.12-dev build-essential \
      ca-certificates tini \
 && rm -rf /var/lib/apt/lists/*
RUN python3.12 -m venv /opt/uv && /opt/uv/bin/pip install --no-cache-dir uv \
 && ln -s /opt/uv/bin/uv /usr/local/bin/uv \
 && uv venv --python /usr/bin/python3.12 /opt/venv

WORKDIR /opt/loralake

# 依赖层：只有下面这几个文件变化时才重新安装。只改了 loralake 代码时，重新构建直接用这一层（约 6GB）的缓存
COPY env/constraints.txt env/constraints.txt
COPY third_party/diffusion-pipe/requirements.txt third_party/diffusion-pipe/requirements.txt
COPY pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url "$TORCH_INDEX" \
 && uv pip install -r third_party/diffusion-pipe/requirements.txt -r pyproject.toml nvidia-cuda-nvcc==13.0.48 \
      -c env/constraints.txt --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match

# diffusion-pipe 很少变，单独一层
COPY third_party third_party
COPY . .
RUN uv pip install --no-deps -e . \
 && python -c "import torch, deepspeed, loralake.cli; print('torch', torch.__version__, 'deepspeed', deepspeed.__version__)" \
 && llk --help >/dev/null

# 数据目录挂载到 /data。TRITON_LIBCUDA_PATH 里的 libcuda.so 由 entrypoint.sh 在容器启动时创建
ENV LORALAKE_HOME=/data \
    TRITON_LIBCUDA_PATH=/tmp/libcuda
WORKDIR /data
COPY docker/entrypoint.sh /usr/local/bin/loralake-entrypoint
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/loralake-entrypoint"]
CMD ["bash"]
