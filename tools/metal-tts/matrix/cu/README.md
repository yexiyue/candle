# CubeK 矩阵基准

在装有 Rust、Vulkan loader 和 GPU 驱动的机器上使用。先自行导出 `VULKAN_SDK` 和 `VK_DRIVER_FILES`，分别指定 SDK 根目录和 Vulkan ICD 清单的绝对路径。脚本把 SDK 的 lib 目录加入当前进程的动态库搜索路径。在本目录执行以下命令。

```bash
work="$(mktemp -d)"
./run.sh "$work"          # 下载、构建并运行
./run.sh "$work" run      # 直接复测已有二进制
```

首个参数可以换成任意专用临时工作目录。单独编译用 `./run.sh "$work" build`。Cargo 缓存、编译产物和诊断文件都保存在工作目录下。切换驱动时重新导出 `VK_DRIVER_FILES` 即可。修改源码后重新构建，`run` 和 `trace` 会直接使用已有二进制。

在 MoltenVK 上，可额外执行 `./run.sh "$work" trace`。它跟踪 Vulkan 调用并保存 CubeCL 编译日志与驱动着色器文件，检查五组提交中每组有 1 批 3 次预热及 7 批 20 次计时，共 715 次 `vkCmdDispatch`。跟踪会干扰性能，正式计时请使用 `run`。

## 版本及测量方法

使用 Rust 1.99.0、cubek-matmul 0.4.0-pre.4、cubecl 0.12.0-pre.4（vulkan）、wgpu 30.0.2（vulkan-portability）、half 2.7.1、pollster 0.4.0。依赖由本目录的 Cargo.lock 固定。为控制首次构建开销，Rust release 的 opt-level 设为 1。CubeCL 使用默认 GPU JIT 优化，禁用吞吐量探测。运行时限制编译并行度为 4。

- 显式指定 Vulkan，校验 wgpu 适配器和 CubeCL 的 `wgpu<spirv>` 编译路径。遇到 CPU、Metal 或 WGSL 回退立即失败。
- X[M,K] 和 W[N,K] 均为连续行主序 FP16，W 使用形状 [K,N] 和步长 [1,K] 的转置视图，输出 Y[M,N] 为 FP32。
- 各形状预热 3 次并等待 GPU。记录 7 批，每批调用 CubeK 20 次，然后阻塞等待一次 `client.sync()`。输出每批耗时除以 20 的毫秒数和中位数。墙钟计时包含 CPU 发起、运行时及 GPU 等待开销。输入上传、输出读回及 CPU 参考计算都在计时外。
- 结果检查包含所有输出的有限性检查，以及给定四个位置的 FP32 点积比较，允许最大绝对误差 1e-5。M=1 时后两个位置相同。
