#!/bin/sh
# 镜像入口。triton（训练时编译 kernel）用 gcc -lcuda 链接，需要不带版本号的 libcuda.so，
# 但 NVIDIA Container Toolkit 只把驱动的 libcuda.so.1 挂进容器（WSL 下在 /usr/lib/wsl/drivers/…）。
# 容器启动时在 $TRITON_LIBCUDA_PATH（镜像里设好的环境变量）建一个指向真实驱动的 libcuda.so。
real="$(/sbin/ldconfig -p 2>/dev/null | awk '/libcuda\.so\.1 .*x86-64/ { print $NF; exit }')"
if [ -n "$real" ]; then
  mkdir -p "$TRITON_LIBCUDA_PATH" && ln -sf "$real" "$TRITON_LIBCUDA_PATH/libcuda.so"
fi
exec "$@"
