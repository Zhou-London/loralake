"""构建镜像时运行：核对镜像里各组件的版本支持要跑的显卡型号，有不支持的就让构建失败。不需要显卡。

支持哪些型号由组件的版本决定，在一张显卡上跑通说明不了别的显卡：triton 3.5.0 自带的 ptxas（CUDA 12.8）
认识 RTX 5090（sm_120），不认识 B300（sm_103），compile = true 的训练到 B300 上第一步才失败。
"""

import re
import subprocess
import sys

import torch
from triton.backends.nvidia.compiler import get_ptxas, sm_arch_from_capability

# 键是 compute capability 去掉小数点：10.0、10.3、12.0
GPU_OF_TARGET_CAPABILITY = {100: "B200", 103: "B300", 120: "RTX 50 系"}
ARCHITECTURE = re.compile(r"\bsm_(\d+)a?\b")


def _ptxas_targets(ptxas_path: str) -> set[str]:
    ptxas_help = subprocess.run([ptxas_path, "--help"], capture_output=True, text=True, check=True)
    return {match[0] for match in ARCHITECTURE.finditer(ptxas_help.stdout + ptxas_help.stderr)}


def _runs_binaries_built_for(built_for: int, capability: int) -> bool:
    # NVIDIA 的规则：给某个 compute capability 编译的 cubin，能在主版本号相同、次版本号不低于它的显卡上运行
    return built_for // 10 == capability // 10 and built_for <= capability


def main() -> int:
    # torch.cuda.get_arch_list() 在没有显卡时返回空列表，这里要的是编译 PyTorch 时写进去的列表
    torch_architectures = torch._C._cuda_getArchFlags()
    built_for = [int(match[1]) for match in ARCHITECTURE.finditer(torch_architectures)]

    problems = []
    for capability, gpu in GPU_OF_TARGET_CAPABILITY.items():
        # triton 按型号选 ptxas（Blackwell 用另一个），生成的是带 a 的目标（sm_103a）。带 a 的目标只能用在
        # 这一个型号上，所以 ptxas 必须认识这个型号本身，认识同一代的其他型号不算
        ptxas, target = get_ptxas(capability), sm_arch_from_capability(capability)
        if target not in _ptxas_targets(ptxas.path):
            problems.append(f"{gpu}: triton 给它用的 ptxas（{ptxas.path}，CUDA {ptxas.version}）没有 {target} 这个目标，"
                            "compile = true 会编译失败")
        else:
            print(f"{gpu}: triton 用 CUDA {ptxas.version} 的 ptxas 编译 {target}")
        if not any(_runs_binaries_built_for(architecture, capability) for architecture in built_for):
            problems.append(f"{gpu}: PyTorch {torch.__version__} 预编译的架构（{torch_architectures}）"
                            f"里没有能在 sm_{capability} 上运行的")
    for problem in problems:
        print(f"不支持 {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
