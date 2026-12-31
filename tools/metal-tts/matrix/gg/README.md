# ggml Vulkan 矩阵基准

在 Apple Silicon 上准备 CMake、Xcode 命令行工具和 Vulkan SDK。设置 `VULKAN_SDK` 和单个驱动的 `VK_DRIVER_FILES`。分开安装 Vulkan 头文件时另设 `VULKAN_INCLUDE_DIR`。在本目录执行 `./run.sh`，复测用 `./run.sh --run-only`。中间文件写入 `GGML_BENCH_DIR` 指定的独立目录，默认新建临时目录并打印路径。复跑时将 `GGML_BENCH_DIR` 设为首次构建的目录。

全量构建约需 160 MiB，最多并发 4。ggml 1.3.0 固定在 `1b7fc2e968acd728a254926a97e673ce375e0942`。脚本在临时快照中替换 Shaderc 的 CMake 引入方式，链接校验过的 Homebrew arm64 Tahoe Shaderc 2026.5 静态库，并使用 ggml 固定的 SPIRV-Headers。ggml 计算代码和着色器保持原样。

X[M,K] 和 W[N,K] 均为连续行主序 F16。ggml 最内维在前，调用 `ggml_mul_mat(ctx,w,x)` 得到行主序 F32 Y[M,N]，通过 `ggml_prec_set_acc` 请求 F32 累加。只编译 Vulkan 计算后端，直接在 Vulkan0 的设备 buffer 上执行一个节点，无调度器。

每个尺寸先同步预热一次，再在预热批中转发并统计 Vulkan 调用。成功时应见 20 次 vkCmdDispatch、20 次非空提交、批末 fence 成功。恢复原始函数指针后测 7 批，每批连续提交 20 次异步图，末尾显式同步一次。取各批墙钟时间除以 20 的中位数，含主机提交和批末等待，上传、读回及 CPU 参考均在计时外。四个采样按行列输出，M=1 时两个末列点重合。误差阈值 1e-4。
