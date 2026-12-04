#!/usr/bin/env bash
# loralake 一键安装：子模块、conda 环境（含 CUDA 13.0 版 PyTorch、diffusion-pipe 依赖，没有 neovim 时一并装上）、config。
# 可重复运行，已完成的步骤会跳过或增量更新。
#
#   ./install.sh               按 env/constraints.txt 锁定的版本安装（推荐）
#   ./install.sh --latest      不锁版本，安装 diffusion-pipe 依赖的最新版
#   ./install.sh --system      不用 conda，装进当前 Python，沿用已装好的 torch（Colab 上自动启用）
#   LORALAKE_ENV=foo ./install.sh   使用其他环境名（默认 loralake）
#
# 这里的 Python / CUDA / PyTorch 版本和 Dockerfile 里的是同一套，改的时候两边一起改。
set -euo pipefail

ENV_NAME="${LORALAKE_ENV:-loralake}"
PYTHON_VERSION="3.12"
CUDA_VERSION="13.0"
TORCH_INDEX="https://download.pytorch.org/whl/cu130"
# torchaudio 从 2.11 起不再跟着 PyTorch 出同号版本，2.11.0 要求 torch>=2.11
TORCH_PACKAGES=(torch==2.14.0 torchvision==0.29.0 torchaudio==2.11.0)
MIN_DRIVER=580
MINIFORGE_DIR="${HOME}/miniforge3"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONSTRAINTS="${ROOT}/env/constraints.txt"
USE_CONSTRAINTS=1
SYSTEM=0
PYTHON="${PYTHON:-python3}"

for arg in "$@"; do
  case "$arg" in
    --latest) USE_CONSTRAINTS=0 ;;
    --system) SYSTEM=1 ;;
    -h|--help) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "未知参数: $arg" >&2; exit 1 ;;
  esac
done

CURRENT_STEP="开始"
step() { CURRENT_STEP="$*"; printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[33m警告: %s\033[0m\n' "$*" >&2; }
die()  { printf '\033[31m错误: %s\033[0m\n' "$*" >&2; exit 1; }

# set -e 中途退出时，大量输出里不容易看到报错，结束时再明确说一次在哪一步失败
on_exit() {
  local status=$?
  if (( status != 0 )); then
    printf '\n\033[1;31m安装没有完成：「%s」这一步出错（exit %s），报错见上方。\033[0m\n' "$CURRENT_STEP" "$status" >&2
    printf '\033[31m处理好后重新运行 ./install.sh 即可，已完成的步骤会跳过。\033[0m\n' >&2
  fi
}
trap on_exit EXIT

# conda 的 shell 函数在 activate、install 之后会运行环境里的 activate.d 脚本（如 cuda-nvcc 的），
# 这些脚本引用未定义的变量（NVCC_PREPEND_FLAGS 等），在 set -u 下会让整个脚本退出
conda_run() {
  set +u
  conda "$@"
  set -u
}

# --system：装进当前 Python，沿用已装好的 torch
install_system() {
  step "安装 diffusion-pipe 依赖和 loralake 到 $("$PYTHON" -c 'import sys; print(sys.executable)')"
  # 把已装好的 torch 系列钉住，避免 pip 解析依赖时把它换掉（Colab 自带的 torch 与驱动匹配）
  local pins
  pins="$(mktemp)"
  "$PYTHON" -m pip list --format=freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > "$pins" || true
  grep -qi '^torch==' "$pins" || die "当前 Python（$(command -v "$PYTHON")）没有 torch，请先安装 CUDA 版 PyTorch: https://pytorch.org/get-started/locally/"
  echo "沿用已安装的: $(tr '\n' ' ' < "$pins")"
  # env/constraints.txt 锁的是 conda 环境里的 torch 2.9 + Python 3.12，这里不使用
  "$PYTHON" -m pip install -c "$pins" -r "${ROOT}/third_party/diffusion-pipe/requirements.txt" -e "$ROOT"
  rm -f "$pins"
  # 预装的旧版 torchao（如 Colab 的 0.10）会让 peft 创建 LoRA 时直接报错；diffusion-pipe 用不到它，卸载即可
  if ! "$PYTHON" -c "from peft.import_utils import is_torchao_available; is_torchao_available()" 2>/dev/null; then
    echo "peft 不兼容已安装的 torchao，卸载 torchao"
    "$PYTHON" -m pip uninstall -y torchao
  fi
  command -v nvim >/dev/null || echo "没有 neovim，--system 模式不自动安装（需要时: sudo apt install -y neovim）"
}

# 默认：建一个 conda 环境（没有 conda 时先装 Miniforge），装进去并激活
install_conda() {
  local conda_base installer pip_args

  step "准备 conda"
  if command -v conda >/dev/null; then
    conda_base="$(conda info --base)"
  else
    if [[ ! -x "${MINIFORGE_DIR}/bin/conda" ]]; then
      echo "没有找到 conda，安装 Miniforge 到 ${MINIFORGE_DIR}"
      installer="$(mktemp --suffix=.sh)"
      curl -fsSL -o "$installer" \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
      bash "$installer" -b -p "$MINIFORGE_DIR"
      rm -f "$installer"
      "${MINIFORGE_DIR}/bin/conda" init bash >/dev/null
    fi
    conda_base="$MINIFORGE_DIR"
  fi
  # shellcheck disable=SC1091
  source "${conda_base}/etc/profile.d/conda.sh"

  if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "环境 ${ENV_NAME} 已存在，增量更新"
  else
    conda create -y -n "$ENV_NAME" -c conda-forge "python=${PYTHON_VERSION}"
  fi
  conda_run activate "$ENV_NAME"
  conda_run install -y -c conda-forge "cuda-nvcc=${CUDA_VERSION}" "cuda-version=${CUDA_VERSION}"

  if command -v nvim >/dev/null; then
    echo "已有 neovim: $(command -v nvim)"
  else
    step "安装 neovim 到 ${ENV_NAME} 环境"
    conda_run install -y -c conda-forge nvim
  fi

  step "安装 PyTorch（CUDA ${CUDA_VERSION}）"
  python -m pip install --upgrade pip
  python -m pip install "${TORCH_PACKAGES[@]}" --index-url "$TORCH_INDEX"

  step "安装 diffusion-pipe 依赖和 loralake"
  pip_args=(-r "${ROOT}/third_party/diffusion-pipe/requirements.txt" -e "$ROOT")
  if (( USE_CONSTRAINTS )) && [[ -f "$CONSTRAINTS" ]]; then
    echo "按 env/constraints.txt 锁定版本"
    pip_args+=(-c "$CONSTRAINTS" --extra-index-url "$TORCH_INDEX")
  fi
  python -m pip install "${pip_args[@]}"
  PYTHON=python  # 后面的自检用环境里的 Python
}

if "$PYTHON" -c "import google.colab" 2>/dev/null; then
  echo "检测到 Colab，使用 --system 模式"
  SYSTEM=1
fi

step "检查系统"
[[ "$(uname -s)" == Linux ]] || die "只支持 Linux（包括 WSL2）"
command -v git >/dev/null || die "需要 git: sudo apt install -y git"
command -v curl >/dev/null || die "需要 curl: sudo apt install -y curl"
[[ "$ROOT" == /mnt/* ]] && warn "仓库在 ${ROOT}（Windows 文件系统），缓存和训练读写会很慢，建议放到 ~/ 下"

if command -v nvidia-smi >/dev/null; then
  driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
  gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  echo "GPU: ${gpu}，驱动 ${driver}"
  # WSL 下 nvidia-smi 显示的是 Windows 驱动版本号（如 581.xx / 621.xx），同样适用这个下限
  [[ "${driver%%.*}" =~ ^[0-9]+$ ]] && (( ${driver%%.*} >= MIN_DRIVER )) || warn "CUDA ${CUDA_VERSION} 需要 ${MIN_DRIVER} 及以上的驱动，当前 ${driver}"
else
  warn "找不到 nvidia-smi，训练需要 NVIDIA 驱动（Ubuntu: sudo ubuntu-drivers install；WSL: 在 Windows 上装驱动）"
fi

step "初始化 diffusion-pipe 子模块"
git -C "$ROOT" submodule update --init --recursive

if (( SYSTEM )); then
  install_system
else
  install_conda
fi

step "配置文件"
if [[ -f "${ROOT}/config" ]]; then
  echo "config 已存在，保持不变"
else
  cp "${ROOT}/config.example" "${ROOT}/config"
  echo "已从 config.example 生成 config，请填写其中的 API key 和模型路径"
fi

step "自检"
"$PYTHON" - <<'EOF'
import torch
print(f"torch {torch.__version__}, CUDA {torch.version.cuda}")
if torch.cuda.is_available():
    print(f"GPU 可用: {torch.cuda.get_device_name(0)}")
else:
    print("\033[33m警告: torch.cuda.is_available() 为 False，训练将无法运行\033[0m")
try:
    import deepspeed  # import 时需要能找到 nvcc（CUDA_HOME）
    print(f"deepspeed {deepspeed.__version__}")
except Exception as e:
    print(f"\033[33m警告: deepspeed 无法导入（{type(e).__name__}: {e}），训练将无法运行。"
          f"通常是找不到 nvcc，可设置 CUDA_HOME 或把 nvcc 加到 PATH\033[0m")
EOF
command -v llk >/dev/null || die "安装结束了但找不到 llk 命令（当前 Python: $(command -v "$PYTHON")），请把上面的输出发给维护者"
llk --help >/dev/null
echo "llk 可用: $(command -v llk)"

if (( SYSTEM )); then
  echo
  echo "安装完成，直接运行 llk 即可。"
else
  cat <<EOF

安装完成。使用前先激活环境（新开的终端都需要）：

  conda activate ${ENV_NAME}
  llk --help
EOF
fi
