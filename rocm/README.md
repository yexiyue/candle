# ROCm 推理后端

统一开发分支 `feat/gpu-inference`，目标为 Windows 11 x64 Radeon 独显。尚无 Radeon 独显计算验收记录。默认构建没有 HIP 依赖。ROCm 产物直接依赖 AMD HIP 运行时，缺少运行库时系统加载器可能在进入 main 前结束进程。AMD 库、架构数据库和权重均需另行安装。

## 构建和验证

使用同一套 SDK 的头文件、clang++、导入库和运行库。在新的 PowerShell 会话中将 ROCM_PATH 指向可信安装，HIP_PATH 如已设置必须指向同一目录。将该套 SDK 的 bin 放在 PATH 最前。用 hipInfo 核对 ordinal 和 gfx 后运行下列命令，替换示例中的设备与架构。

```powershell
Remove-Item Env:CANDLE_ROCM_CHECK_ONLY -ErrorAction SilentlyContinue
$env:CARGO_TARGET_DIR = Join-Path $PWD "target-rocm"
$env:CANDLE_ROCM_ARCHS = "gfx1100"
$env:TALECHIME_ROCM_DEVICE = "0"
$env:PATH = "$env:ROCM_PATH\bin;$env:PATH"
cargo build -p candle-core --features rocm --release --example candle-rocm-probe
$probe = Join-Path $env:CARGO_TARGET_DIR "release\examples\candle-rocm-probe.exe"
& $probe list
# 对照物理 PCI 地址、integrated、gfx 和目标序号后再继续。
& $probe $env:TALECHIME_ROCM_DEVICE hip
if ($LASTEXITCODE) { throw "HIP probe failed" }
& $probe $env:TALECHIME_ROCM_DEVICE rocblas
New-Item -ItemType Directory -Force (Join-Path $env:CARGO_TARGET_DIR "release\deps")
Copy-Item $probe (Join-Path $env:CARGO_TARGET_DIR "release\deps")
cargo test -p candle-core --release --features rocm --test rocm_tts -- --ignored --test-threads=1
```

探针的 hip 检查必须成功。rocblas 子进程退出异常、超时、缺库或计算错误时主程序选择 HIP。把同次构建的探针放到使用者可执行文件旁，缺少探针时只启用 HIP。每进程初次打开设备时验证 F32、F16、BF16 批量矩阵乘与读回。首次验证不能保证所有实际形状都有对应的库内核，执行错误会终止当前请求。进程退出后再切换 SDK 或设备。

无 SDK 的开发机可以设置 `CANDLE_ROCM_CHECK_ONLY=1` 执行 `cargo check -p candle-nn -p candle-transformers --features rocm`。此选项跳过链接和 HIP 编译，嵌入空镜像并拒绝所有真实架构，只用于 Rust 类型检查。正常构建必须移除此变量，明确传入逗号分隔的目标架构。

## Windows 编译记录

2027-01-01，Windows x64，Rust 1.99.0，AMD ROCm Core 10.2.0 Windows gfx110X 包，HIP 7.17.26434，AMD clang 24。使用 SDK 根目录的绝对路径。Windows 的 canonicalize 路径前缀会破坏 clang 头文件发现，只在比较两个根目录时规范化。Core 的设备库在 `lib/llvm/amdgcn/bitcode`，传统布局沿用 clang 默认搜索。构建脚本只在所选 SDK 内查找。

显式编译 gfx1100 的 12 个模块并链接 Release 探针。此目标用于无目标硬件的构建验证。实机只有 gfx1036 核显可供 HIP 枚举。列举设备不要求匹配内核，运行计算则要求匹配。不要将列举成功、加载 DLL 或架构不匹配的拒绝当作 GEMM 通过。Windows SDK 提供 rocBLAS、hipBLASLt、MIOpen DLL，后两者尚未接入。跨后端对照必须另行核实设备身份，序号不跨 API 通用。

## 模块与来源

| 本地范围 | 依据和取舍 |
| --- | --- |
| hip-sys、hip-runtime | 上游同名目录中的必要 FFI、模块、内存、设备、错误和 BLAS。按 SDK 根目录延迟解析 rocBLAS，复用 HIP 默认有序流及原生内存池，去除独立回收缓存和运行时编译 |
| kernels/src | 上游 candle-core/kernels 的同名 HIP 源与公共头，独立编译和嵌入。新增 fused.hip 与 CUDA 共享 tts.cuh，注意力和归约不依赖固定波宽 |
| candle-core/src/rocm_backend | 上游 device、storage、utils 和 mod，接入本 fork 设备与存储，增加隔离探测、融合入口和计数器。未支持的常规算子返回错误 |
| candle-core/src/quantized/rocm.rs、sort.rs | 上游同名模块的行点积、分块解量化加 GEMM、排序。量化加载与量化转换有区别，设备权重重新量化仍需主机参与 |
| candle-nn/src/ops.rs、rotary_emb.rs | 对应上游的 sigmoid、softmax、归一化与 RoPE 入口。融合推理走本 fork 接口 |

移植基线为 [Qntology 70bb874](https://github.com/Qntology/candle-rocm-vulkan/tree/70bb8747e3404e008b69a6dad8bfa931f2778d11)，许可与归属见 [NOTICE](NOTICE)。没有直接调用 hipBLASLt 或 MIOpen，需同卡实测再决定是否引入。显式同步计数不含同步复制，传输按字节统计。随机张量生成、显式重新量化及模型控制逻辑仍可能访问主机。尚未覆盖逐算子计时、显存峰值、所有失败恢复及多卡并发压力测试。

设置 `CANDLE_ROCM_TRACE=1` 可在独立诊断运行中检查适配器、内核查找和 GEMM 的路径、类型与批次形状。查找记录可能包含被拒绝的候选，实际提交数以 counters() 为准。性能测量时关闭跟踪。
