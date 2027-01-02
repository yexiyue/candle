# ROCm 推理后端

统一开发分支 `feat/gpu-inference`，目标为 Windows 11 x64 Radeon 独显。已在 RX 9060 XT 确认设备枚举、HIP 和 rocBLAS 计算及下列算子，模型验收另计。默认构建没有 HIP 依赖。ROCm 产物直接依赖 AMD HIP 运行时，缺少运行库时系统加载器可能在进入 main 前结束进程。AMD 库、架构数据库和权重均需另行安装。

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

## 分离评估 HIP 与 rocBLAS

`CANDLE_ROCM_GEMM` 只在首次成功创建设备时生效。每次切换使用独立进程。

- `auto` 或未设置沿用外部探针判定。候选失败会打印原因并选择同卡 HIP。
- `hip` 跳过外部 rocBLAS 试算，仍在进程内校验 HIP。适合建立纯 HIP 基线。
- `rocblas` 要求隔离试算成功。超时、缺少探针或非零退出都会拒绝创建设备，不能把 HIP 样本误列为库性能。独立探针自身始终以传入的显式参数为准。

`counters()` 分开统计显式同步、成功的非空主机复制调用数和传输字节。复制调用数不能视为测得的 CPU 阻塞次数。进程内 `live_buffer_bytes` 和 `peak_buffer_bytes` 是所有设备的 DeviceBuffer 请求字节，异步释放按成功入队计，释放失败保留字节并增加 `free_failures`。峰值为进程高水位，不能做逐轮差值，不覆盖驱动、内存池保留量和外部库工作区。

## 同流临时缓冲复用

2027-01-02。Windows 使用 HIP 有序分配、未指定每次同步修剪且驱动池保留阈值至少 32 MiB 时，默认复用同一个设备实例的临时存储。仅匹配精确字节数，单块不超过 4 MiB，总量最多 32 MiB 和 256 块。只对当前有序 NULL 流成立。新增独立流或改变 rocBLAS 绑定时需重新验证。禁止跨流直接复用。

- 设置 `CANDLE_ROCM_REUSE=0` 关闭，其他平台可显式设为 1 试验。同步分配、`CANDLE_ROCM_POOL_RELEASE_ZERO=1`、`CANDLE_ROCM_TRIM_ON_SYNC=1` 和较小的保留阈值始终优先。
- `cached_buffer_bytes()` 为保留的请求字节，已计入存活量。设备显式同步先释放缓存，HIP 驱动池另计。异步分配报告显存不足且有缓存可释放时，清空缓存并重试一次，其他错误直接返回。
- 在同一 RX 9060 XT 强制 rocBLAS，使用同一候选程序分别关闭和开启缓存。每侧独立进程，冷启动 1 次、预热 2 次、热运行 6 次。Qwen3-TTS、VoxCPM2 和 OmniVoice 短句热合成中位数依次从 2768.5、2749、1208 ms 降至 2016、2509.5、558 ms。每个模型 9 对 WAV 逐字节一致。该结果仅覆盖上述工作负载，不能外推到其他设备或并发流。

最终实现分别强制 HIP、强制 rocBLAS、关闭复用和设为零保留阈值，四组各通过全部 6 项设备测试。新增用例覆盖精确尺寸、不同尺寸隔离、复写结果及同步后存活字节恢复。

## Windows 应用目录与设备身份

2027-01-01 在 Windows 11 26H1、驱动 32.0.31044.16 上，系统自带 `amdhip64_7.dll` 报告 HIP 7.2.60201。仅把 Core SDK 的 bin 放在 PATH 首位仍加载系统运行库。将测试程序与匹配的运行库、依赖和隔离探针放在同一专用目录后，`list` 确认为 HIP 7.17.26434。不要修改 System32，也不要绕过版本检查。保留同一 SDK 的库相对路径和许可声明。Windows 上用 `cargo test --no-run` 编译后，可从该目录直接运行生成的测试程序并传入 `--ignored --test-threads=1`。

实测 RX 9060 XT 为 `gfx1200`、wave32、HIP 1、PCI 0000:03:00.0、integrated=false、17095983104 字节全局内存。HIP 0 为 gfx1036 核显。Vulkan 默认子组为 64，不能用来推定 HIP 波宽。[AMD 10.2 矩阵](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)列出 Windows 11 25H2 与 Adrenalin 26.11.2，本次系统与驱动组合单独记录。

### gfx1200 算子验收范围

Windows x64 交叉目标构建，Core 10.2.0 的 clang 重新编译 gfx1200，运行端仅使用同版运行库及 gfx120X 架构数据。两个独立进程分别强制 HIP 和 rocBLAS，均通过 5 项 rocm_tts 设备测试。以下只记录功能验证，设备有其他负载，不报告速度。

| 路径 | 通过的实测条件 |
| --- | --- |
| 独立矩阵探针 | F32、F16、BF16 双批置换，库模式实际调用 3 次 rocBLAS |
| 语音 | 码本、重复惩罚、采样、带偏移掩码的分组注意力、声学舍入与逐通道卷积 |
| Q8_0 | 1、9、17 行与 CPU 解量化参考比较 |
| 布局与释放 | 非连续切片转置、广播、重复索引、归约、转置卷积对照 CPU，16 轮同步后请求字节回到起点且释放错误未增加 |

未覆盖 wave64 设备、完整的 KV 更新矩阵、工作区不足与长时间压力。强制库模式仅约束适用的矩阵乘，其余算子仍用 HIP。

## Windows 编译记录

2027-01-01，Windows x64，Rust 1.99.0，AMD ROCm Core 10.2.0 Windows gfx110X 包，HIP 7.17.26434，AMD clang 24。使用 SDK 根目录的绝对路径。Windows 的 canonicalize 路径前缀会破坏 clang 头文件发现，只在比较两个根目录时规范化。Core 的设备库在 `lib/llvm/amdgcn/bitcode`，传统布局沿用 clang 默认搜索。构建脚本只在所选 SDK 内查找。

显式编译 gfx1100 的 12 个模块并链接 Release 探针。此目标用于无目标硬件的构建验证。实机只有 gfx1036 核显可供 HIP 枚举。列举设备不要求匹配内核，运行计算则要求匹配。不要将列举成功、加载 DLL 或架构不匹配的拒绝当作 GEMM 通过。Windows SDK 提供 rocBLAS、hipBLASLt、MIOpen DLL，后两者尚未接入。跨后端对照必须另行核实设备身份，序号不跨 API 通用。

## 模块与来源

| 本地范围 | 依据和取舍 |
| --- | --- |
| hip-sys、hip-runtime | 上游同名目录中的必要 FFI、模块、内存、设备、错误和 BLAS。按 SDK 根目录延迟解析 rocBLAS，复用 HIP 默认有序流及原生内存池，移除上游独立回收缓存和运行时编译，同流存储复用由 Candle 设备层管理 |
| kernels/src | 上游 candle-core/kernels 的同名 HIP 源与公共头，独立编译和嵌入。新增 fused.hip 与 CUDA 共享 tts.cuh，注意力和归约不依赖固定波宽 |
| candle-core/src/rocm_backend | 上游 device、storage、utils 和 mod，接入本 fork 设备与存储，增加隔离探测、融合入口和计数器。未支持的常规算子返回错误 |
| candle-core/src/quantized/rocm.rs、sort.rs | 上游同名模块的行点积、分块解量化加 GEMM、排序。量化加载与量化转换有区别，设备权重重新量化仍需主机参与 |
| candle-nn/src/ops.rs、rotary_emb.rs | 对应上游的 sigmoid、softmax、归一化与 RoPE 入口。融合推理走本 fork 接口 |

移植基线为 [Qntology 70bb874](https://github.com/Qntology/candle-rocm-vulkan/tree/70bb8747e3404e008b69a6dad8bfa931f2778d11)，许可与归属见 [NOTICE](NOTICE)。没有直接调用 hipBLASLt 或 MIOpen，需同卡实测再决定是否引入。显式同步计数不含同步复制，传输按字节统计。随机张量生成、显式重新量化及模型控制逻辑仍可能访问主机。尚未覆盖逐算子计时、显存峰值、所有失败恢复及多卡并发压力测试。

设置 `CANDLE_ROCM_TRACE=1` 可在独立诊断运行中检查适配器、内核查找和 GEMM 的路径、类型与批次形状。查找记录可能包含被拒绝的候选，实际提交数以 counters() 为准。性能测量时关闭跟踪。

## 固定形状回放与量化

`RocmReplay<N>` 对单线程、单设备推理提供固定输入和 N 个独立输出。调用方负责先预热，并保证模型权重及全部外部地址存活到图销毁。录制使用非阻塞流和独立 rocBLAS 句柄，流内捕获内核、设备复制和清零。默认流负责分配、不可变参数上传和后续顺序回放。捕获期间的临时存储按精确尺寸在图内复用，工作区与普通算子隔离。禁止嵌套捕获、动态主机输入、用户回调及主机读回。销毁时等待已排队的回放结束。录制失败可保留预热输出，提交失败必须终止该次请求。

`counters().graph_launch` 统计成功提交的图次数。HIP 和 rocBLAS 计数包括录制期间的调用，不会把一次回放展开为内部节点数。释放时的流等待不在显式同步计数内。

小批量 Q8_0 行点积在 K 至少为 256 时使用 32 个逻辑线程，每线程保留八路累加并按原规约树合并。连续 F16 输入在同一内核转换。可在新进程设置 `CANDLE_ROCM_Q8_WAVE=0` 回到原实现。独立投影使用 `candle_nn::ops::silu_mul`，保留激活后舍入。真机验收用上文的 `rocm_tts`，包含偏移视图、录制失败恢复、多个输出、非整块尾部及精度对照。

分组注意力在通道连续时直接读取不同 batch、head、token 步长的 Q/K/V，包括带偏移的预分配 KV 前缀。其余布局先物化连续通道。沿用原始 256 线程的点积与归约顺序。设备测试覆盖带偏移的多批次分组注意力，并与相同数据的连续副本逐元素比较。

### 残差加法和 RMSNorm

2027-01-02 在 RX 9060 XT 上验证。将独立加法和 RMSNorm 合并时，使用 `rocm_backend::fused::residual_rms_norm`，返回顺序为残差、归一化结果。先按输入精度舍入加法，复用独立 RMSNorm 的线程块宽度和规约树，再除以均方根。原有 `residual_norm` 保留 256 线程和乘倒数的计算顺序。两者的舍入可能不同，不能直接互换。仅用于受支持的连续推理输入，未命中时返回 `None`。

设置独显序号后运行 `cargo test -p candle-nn --release --features rocm --test rocm_residual -- --ignored --test-threads=1`。三种数据类型 F32、F16、BF16 分别覆盖宽度 17、128、257、1024、1536、4096 的非零起始偏移视图，两个输出均与独立路径比较。此设备这 18 组最大绝对误差均为零。
