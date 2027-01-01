# Candle Vulkan 运行时

## 可移植运行时

在 fork 的 `89cc2e5d` 上重构。仍需显式编译 `vulkan`。以下 API 位于 `candle_core::vulkan_backend`。具体的 TTS 模型、音色和自动选卡规则由消费方负责。

- 通过 `VulkanDevice::new(0)` 打开当前首卡，读取 `physical_id()` 和 `capabilities()`。可用 `new_by_physical_id` 重新绑定，或在启动前设置 `CANDLE_VULKAN_DEVICE=uuid:<32位十六进制>`。名称子串必须唯一。无唯一身份时可运行默认计划，不能持久化调优。设备丢失后本进程隔离该物理设备。
- `memory.rs` 按实际堆与用途选择常驻、镜像和暂存，映射显存仍计入所在堆预算。所有批次走 `executor.rs`，每次重新编码绑定与常量。去掉跨帧和 Q8 命令重放及高矩阵实验入口。只读 `diagnostics()` 返回上下文级累计值，区分逻辑字节、实际复制、回退、等待与分配峰值。采样不会冲刷队列。
- `tuning::Plan::observe()` 只记录投影形状和次数。同步工作线程在创建设备前持有 `plan.enter()` 的守卫，异步使用 `tuning::scope`。设备句柄保留构造时的计划。普通推理不运行测速。
- 仅在独立作业显式调用观察计划的 `tune_with_cancel(&device, root, cancel)`。按估算运算量与次数选至多五组连续半精度投影，用合成输入、独立输出、数值与边界检查、预热和成对计时筛选。预算为 30 秒、200 次测量额度及 128 MiB 工作空间估算上限，在批次间检查。当前未对所有卷积、量化和注意力内核穷举测速。
- 返回的标识指向 `vulkan-tuning-v1` 下的不可变候选。用 `Plan::load(root, profile, id)` 载入，签入前由消费方独立验收。设备、驱动、能力及内存策略参与身份。实验覆盖开关会禁用持久化。更改候选语义需升级快照版本。着色器编译缓存单独管理。

macOS 验证使用 Apple M4 Pro 和 MoltenVK。硬件用例应在独立进程串行执行，包含注入设备丢失、等待失败、缓冲复用和投影调优。Windows 独显及 AMD 核显需要在对应设备验证。

## 历史实验

以下记录沿用各自的提交、开关和硬件范围。

基线为 Candle 0.11.1 的 TaleChime 分支 `02188fcc`。实验只在启用 `vulkan` 时增加设备和推理路径。默认构建保持原有设备集合。桌面应用、发布依赖和自动选卡策略均未切换。尚无 Radeon 实机验收。

## Windows NVIDIA 独显上的语音推理

2026-12-31 在 RTX 5070、驱动 621.47 上用 TaleChime 7088889 的 release 探针对照 caf19441 与 9d8617ea。采用默认主机可见、非设备本地的常规张量内存，仅调整 NVIDIA 独显的自动路径。

- [F16 矩阵乘法](candle-core/src/vulkan_backend/qgpu.rs)根据行数、步长、对齐与设备上限选择打包的向量、短矩阵及分块内核。保持输入输出的半精度存储，复用原有权重镜像。无法分配镜像时绑定原缓冲区。固定执行模式、BF16、量化内核和原有统一内存分派不变。
- [一维卷积](candle-core/src/vulkan_backend/conv1d.rs)在批量为 1、无分组、F32 且未指定原生算子开关时复用 CPU 路径，覆盖普通和转置卷积。显式启用原生算子仍可使用 GPU 卷积。此条件不限于某种模型。
- 用同一段中文长句交替跑原版两轮和候选三轮，按各自 RTF 中位数计算。Qwen3-TTS 0.6B 从 3.878 降到 1.518，VoxCPM2 Q8 从 5.550 降到 1.589，OmniVoice 从 5.039 降到 1.233。均未达到实时。VoxCPM2 使用已缓存的固定参考特征，生成音频从 11.36 秒变为 11.84 秒，转写一致但韵律有差异。对音频逐样本复现有要求时需复核。
- 这是单机特定形状的结果。未覆盖其他独显、显存耗尽、跨语言音质和长章节。回归测试见 [vulkan_tts.rs](candle-core/tests/vulkan_tts.rs)，按单线程运行以隔离进程级开关。

### 第二轮矩阵计算与同步

2026-12-31 同机用 6d8c78dc 对照 caf19441。NVIDIA 独显自动模式在普通张量驻留主机时支持 1 至 4 行的打包 BF16 投影，直接在队列内复制对齐的权重镜像。短矩阵分段求和优先复用 GPU 临时区。量化与稠密乘法对至少 128 KiB 的输出块尝试在同一临时区内先计算再连续回写，受临时区预算和存储绑定上限约束。分配失败时仍可直接绑定主机输出。避免将 CPU 频繁读取的激活全部放入映射显存。同步回归见 [vulkan_sync.rs](candle-core/tests/vulkan_sync.rs)。

使用 TaleChime 4a442d7 对应代码和本地路径覆盖，两版各三轮 release 对照。长句 RTF 中位数为 VoxCPM2 1.568 → 1.170、OmniVoice 1.231 → 1.243、Qwen 1.508 → 1.445。前两者录音逐样本一致。Qwen 同时将音频解码器放在 CPU，韵律有变化，不能把全部收益归因于 Candle。均未达到实时。未验证其他显卡或显存压力下的性能。

### 第三轮协作矩阵与显存常驻

2026-12-31，RTX 5070，驱动 621.47。实现见 [coop.rs](candle-core/src/vulkan_backend/coop.rs)、[coop.comp](candle-core/src/vulkan_backend/coop.comp) 和 [qgpu.rs](candle-core/src/vulkan_backend/qgpu.rs)。仅在 NVIDIA 独显上检查 Vulkan 1.2、VK_KHR_cooperative_matrix、计算阶段、子组大小 32、16 位存储、FP16 和 Vulkan 内存模型。驱动还必须报告非饱和的子组 16 × 16 × 16 FP16 输入、FP32 累加与结果组合。没有可用配置时保留原路径。

普通张量在主机内存的自动模式下，对符合布局、工作组、对齐、临时区和原有分块计算上限的 FP16 投影，每个子组计算 16 行 32 列。末块复制有效输入行补齐，按实际行数写回。M < 16 或 M ≤ 32 且 N ≤ 1024 沿用旧内核。适合的稠密投影用单独的可映射显存池，失败时回退。显存常驻仅适用于这些输出。CPU 上传不会拿到同一池中的缓冲。

设备启用协作矩阵后，native_kernels_enabled() 允许上层使用融合 SDPA 和成对旋转位置编码，shaders::native_enabled() 单独控制通用内核。设备上有存活量化权重时默认对投影使用普通输出，并允许通用算子继续在 GPU 上计算。此启发式对同一设备上的其他模型也生效。显式原生算子开关和固定模式仍优先。首次候选统一常驻使 VoxCPM2 长句从约 13.7 秒变为约 25.2 秒，故未采用。

- CANDLE_VULKAN_COOP=0 禁用本轮协作矩阵和关联的自动分派。CANDLE_VULKAN_RESIDENT=0 只关闭投影输出显存优先，1 在混合量化路径也尝试使用显存。CANDLE_VULKAN_COOP_TRACE=1 记录进程首个命中的形状和分配池。每次切换配置请重启测试进程。
- 复跑基准用 `cargo run --release -p candle-core --no-default-features --features vulkan --example vulkan_projection`。每形状预热一次，连续 16 次后同步，取九组均摊时间中位数，计时外抽样对照 FP32 点积。
- 普通构建直接嵌入 SPIR-V。修改着色器后在 candle-core/src/vulkan_backend 目录运行 `glslang -V --target-env vulkan1.2 -g0 coop.comp -o coop.spv`。本次使用 glslang 16.7.0，重新编译后 SHA-256 一致。源码和二进制应一起更新。

三轮对照中，六组命中的矩阵形状提速 2.17 至 4.07 倍。9dc5da61 配合 TaleChime 4a442d7 的正式构建长句 RTF 中位数为 Qwen3-TTS 1.184、VoxCPM2 0.951、OmniVoice 0.874。Qwen 使用 BF16，不直接走该 FP16 内核。VoxCPM2 与基线音频时长不同，录音不能视作逐样本等价。未覆盖其他显卡、显存压力和多模型并发。


## 通用推理算子和最新三模型对照

最新的[Qwen3-TTS 同步优化与三模型复测](tools/metal-tts/QWEN-SYNC.md)给出通用掩码缩放、半精度多输入求和、主机等待跟踪和 OmniVoice 声码重放结果。

此前的[OmniVoice 同步优化与三模型长短句复测](tools/metal-tts/OMNI-SYNC.md)使用固定的 VoxCPM2 参考音色。在 M4 Pro 的 MoltenVK 上，三款模型在本次短句测试中均连续六轮快于实时。OmniVoice 短句的主机等待从 65 次降至 33 次，长句生成 8 秒音频的中位耗时从 12.01 秒降至 6.99 秒。此结果只适用于本轮样本及环境。此前的[跨后端实测](tools/metal-tts/GPU.md)和[第二轮优化](tools/metal-tts/GPU.md#vulkan-第二轮优化2026-12-29)保留作历史对照。

通用层支持半精度矩阵乘法、SwiGLU、RoPE、Snake 与 SnakeBeta。短序列注意力支持 F16、BF16、F32 和带步长的加性掩码。下文 VoxCPM2 专用探针的旧 Metal 对照保留用于复现历史数据，不能用来判断与优化后 Metal 的差距。

详见[社区算子库、执行限制和 VoxCPM2 吐字复核](tools/metal-tts/VULKAN-REVIEW.md)及[矩阵、音频解码和 KosmicKrisp 对照](tools/metal-tts/matrix/README.md)。

## 移植依据

| 来源 | 采用方式 |
| --- | --- |
| [rexlunae/candle-core](https://github.com/rexlunae/candle-core) 和 [candle-nn](https://github.com/rexlunae/candle-nn) | Vulkan 实现的上游源头，见 [Candle #3985](https://github.com/huggingface/candle/issues/3985) |
| [Qntology/candle-rocm-vulkan @ 70bb874](https://github.com/Qntology/candle-rocm-vulkan/tree/70bb8747e3404e008b69a6dad8bfa931f2778d11) | 选择性移植 ash 后端、GLSL 内核、GGUF 量化、神经网络算子与测试。保留本仓的 Metal 补丁，未引入社区分支的 OpenCL、ROCm、FlashAttention 或 TurboQuant |
| [sungu-che](https://github.com/sungu-che/candle-rocm-vulkan) 和 [SE6446](https://github.com/SE6446/candle-core) | 分别沿用 Qntology 和 rexlunae 的实现，同源分支不重复计作独立验证 |
| [FerrisMind](https://github.com/FerrisMind/candle/blob/cdf9c3aee29ea60bf84eef275dd8a5720a1eedb5/candle-core/src/vulkan_backend.rs) 和 [h3ckman](https://github.com/h3ckman/candle/tree/2729742dba3e6243f3d9f18c278c361115cdbbc0) | 比较了 WGPU/Vulkan 路线及半精度卷积转 F32 的处理。这里直接读取压缩的半精度数据，用 FP32 累加，不需要整层展开两份 F32 张量 |
| [odellus](https://github.com/odellus/candle-vulkan-kernels) 和 [ggml Vulkan](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-vulkan/vulkan-shaders) | 对照单算子示例及转置卷积，未移植其代码 |

[NOTICE](NOTICE) 记录实际移植来源。原 Candle 仍有 MIT 或 Apache-2.0 授权选择。包含社区 Vulkan 源码的两个组合包在此分支标为 Apache-2.0。

## 执行路径

- `candle-core` 使用 ash 运行时加载 Vulkan，naga 将 GLSL 编译成 SPIR-V。需要可用的 Vulkan loader 和硬件驱动。macOS 的实验使用 MoltenVK。没有合适的设备时显式初始化返回错误。
- 常规张量使用主机可见缓冲区。能命中内核的操作可批量提交，读回时同步。与社区实现相比，CPU 路径使用独立快照，避免让 Rust 容器接管驱动映射的内存。默认关闭磁盘 shader 缓存，未在运行时改写进程的驱动环境变量。
- 矩阵路径覆盖常用 F32、F16、BF16、F32 激活乘半精度权重和 GGUF Q8_0 等量化权重。算子选择受形状、内存类型、设备限制和调度阈值影响。独显上通用小算子可能留在 CPU，权重矩阵与一维卷积仍能走 GPU。
- [一维卷积](candle-core/src/vulkan_backend/conv1d.rs) 支持 F32、F16 和 BF16 的普通与转置卷积，处理批次、步长、扩张、填充、输出填充、偏移和非连续视图。无梯度分组和逐通道卷积一次调度覆盖整层。保留有梯度时的分组计算图。
- [半精度计算](candle-core/src/vulkan_backend/shaders/half.rs) 为对齐的连续 F16 张量增加成对读写的 RMSNorm、SiLU、乘法和加法。不满足对齐、形状或阈值条件时保留原路径。`candle-nn` 同时接入 sigmoid、softmax、LayerNorm 和 RoPE 等算子。
- [通用索引算子](candle-core/src/vulkan_backend/shaders/indexing.rs)可在设备端执行末轴 ArgMax 和有上界保证的查表。连续 F32 推理输入支持融合末轴 log-softmax。统一内存设备的中等行数投影新增[打包 F16 分块乘法](candle-core/src/vulkan_backend/tiled_gemm.comp)，累加使用 F32。
- 二维卷积、池化、部分索引和一些自定义算子仍需要 CPU。部分原地操作没有 Vulkan 实现。设备标记不能证明整张图都在 GPU 上，调度次数也不代表 GPU 耗时或利用率。

## 开启和验证

在使用本地 fork 的独立程序里启用 `candle-core/vulkan` 和 `candle-nn/vulkan`。`candle-transformers/vulkan` 也可转发特性。使用 `Device::new_vulkan(0)?` 创建设备，沿用 Candle 的张量与模型接口。多卡机器请先核实 `device.as_vulkan_device()?.name()`。示例中的路径从 Candle 仓库根目录计算。

```sh
cargo test -p candle-core -p candle-nn --features vulkan --lib --tests
cargo test -p candle-core -p candle-nn --features vulkan \
  --test vulkan_tts --test vulkan_community --test vulkan_sync --test vulkan_attention -- --ignored --test-threads=1
cargo test -p candle-core --features vulkan,accelerate --test vulkan_tts -- --ignored --test-threads=1  # macOS
cargo check -p candle-transformers --features vulkan,metal  # macOS
```

第二条命令需要实际设备。测试串行运行以隔离进程级计数器。卷积测试逐项比较独立参考结果，同时断言 24 组参数每组仅一次 GPU 调度。半精度测试检查实际语音模型的短序列尺寸以及奇数长度回退。

### TaleChime 离线对照

在相邻目录放置 TaleChime，本次使用 `ad4e44d`。两个工具各自声明独立的 Cargo workspace 和本地 patch，不改用户的正式模型缓存。设置 `KOKORO` 指向含 `misaki-zh-v1` 和 `runtime-v3` 的目录，`VOICE` 指向 `zf_001.safetensors`。设置 `VOX` 指向 [TaleChime 资源清单](https://github.com/yexiyue/talechime/blob/ad4e44d/crates/talechime-backends/src/voxcpm/resources.json) 对应的两个 GGUF 文件所在目录。

```sh
cargo run --release --manifest-path tools/vulkan-kokoro/Cargo.toml -- "$KOKORO" "$VOICE"
cargo run --release --manifest-path tools/vulkan-voxcpm/Cargo.toml -- "$VOX" cpu 200 4
cargo run --release --manifest-path tools/vulkan-voxcpm/Cargo.toml -- "$VOX" vulkan 200 4 0
cargo run --release --manifest-path tools/vulkan-voxcpm/Cargo.toml --features metal -- "$VOX" metal 200 4
cargo run --release --manifest-path tools/vulkan-voxcpm/Cargo.toml --example projections -- "$VOX"
```

VoxCPM2 参数依次为目录、设备、最大帧数、总轮数和可选设备编号。将上限设为 3 可以比较固定前缀，截断输出不能计作整句成功。默认种子 42、10 步、无参考音频。整句以 `Eos` 确认完成。计时含波形读回，模型加载另列。RTF 是合成耗时除以生成音频时长，低于 1 表示快于实时。首轮单列，后续轮次取中位数。

按需设置 `VOX_PROFILE=1` 同步计量各模块，单独运行以免影响吞吐对照。设置 `VOX_PCM` 为一个新文件路径可导出末轮单声道 48 kHz 小端 F32 样本，默认不写文件。单层探针使用真实权重和确定性模拟激活，测量五组、每组十次投影，组末同步，取每次平均耗时的中位数。单层数据不能替代整句测试。

### VoxCPM2 融合算子实验

TaleChime 的原始 VoxCPM2 通过多个张量操作实现注意力。仅替换 Candle 依赖不会自动调用融合内核。[准备脚本](tools/vulkan-voxcpm/prepare.py) 将 VoxCPM2 crate 复制到一个新目录，应用[注意力补丁](tools/vulkan-voxcpm/sdpa.patch)和[前馈与解码补丁](tools/vulkan-voxcpm/locdit.patch)，让独立探针引用该副本及当前 Candle fork。正式工作区保持不变。以下命令在 macOS 执行，Linux 和 Windows 构建时去掉 `--features metal` 和 Metal 对照。

```sh
work=$(mktemp -d)
python3 tools/vulkan-voxcpm/prepare.py "$work/experiment"
export CARGO_TARGET_DIR="$work/target"
cargo build --release --features metal --manifest-path "$work/experiment/probe/Cargo.toml"
probe="$CARGO_TARGET_DIR/release/vulkan-voxcpm"
VOX_UNFUSED=1 VOX_PCM="$work/unfused.raw" "$probe" "$VOX" vulkan 200 4
VOX_PCM="$work/fused.raw" "$probe" "$VOX" vulkan 200 4
VOX_PCM="$work/metal.raw" "$probe" "$VOX" metal 200 4
VOX_TEXT="傍晚，山里的雨终于停了。她推开木窗，听见溪水从桥下流过，远处的村庄也亮起了灯。" \
  VOX_PCM="$work/long.raw" "$probe" "$VOX" vulkan 200 4
```

- [SDPA](candle-core/src/vulkan_backend/shaders/attention.rs) 每个工作组处理一行查询，直接按步幅访问分组 KV，不展开重复头。一次调度完成点积、可选右对齐因果遮罩、稳定 Softmax 和加权求和。F16 与 F32 输入均按 F32 累加。计数器 `sdpa_f16` 和 `sdpa_f32` 记录每轮实际调度。
- 通用接口要求连续的末轴、相同的偶数头宽且不超过 128、最多 256 个键，半精度行首须成对对齐。暂不支持外部掩码和 softcap。探针只为符合条件的 128 维头启用融合，序列超限时继续走原有分解路径。
- [队列](candle-core/src/vulkan_backend/shaders.rs) 跟踪当前批次实际引用的输入和输出缓冲区。CPU 访问无关缓冲区时无需提交。访问有关缓冲区、显式同步或批次达到上限时仍等待完成。连续和带行间距的对齐拼接可直接在 GPU 上完成。
- [短矩阵投影与 SwiGLU](candle-core/src/vulkan_backend/shaders/projection.rs) 在统一内存的 5、6 行和 19 至 24 行 F16 输入上检查尺寸、对齐与布局。四个线程分摊 K 维，在同一工作组内合并 F32 部分和。前馈的 gate 与 up 共用输入，一次调度完成二者的投影、SiLU 和乘法，保留半精度舍入边界。down 仍单独投影。其余形状保留分块或通用路径。
- [Q 与 K 的旋转位置编码](candle-core/src/vulkan_backend/shaders/rotary_qk.rs) 直接读取转置视图。F16 输入配合 F32 的双倍宽度余弦及带符号正弦表。设置 `VOX_NO_QK=1` 可在探针中恢复原路径。
- [解码卷积](candle-core/src/vulkan_backend/conv1d.rs) 沿用模型的历史窗口。7 抽头逐通道内核一次处理相邻两个样本，支持膨胀率 1、3、9。1×1 卷积复用四个通道和四个时间位置。对齐的首层上采样采用[连续列读取](candle-core/src/vulkan_backend/upsample.comp)。[Snake](candle-core/src/vulkan_backend/shaders/snake.comp) 在 F32 中计算正弦和校正项，再写回 F16。
- 音频解码用到的 F16 跨步广播加法和乘法、F32 正弦、非连续 F16 与 F32 视图互转以及连续末尾多维归约也能留在 GPU 上。带步幅的转换先拷贝到临时缓冲区，避免在中途读回。

## 实测记录

Apple M4 Pro，24 GB 统一内存，MoltenVK 1.4.2，Release 模式。默认短句为“你好，欢迎使用织声。”，旁白另列。以下只适用于该机器。

### Kokoro 中文版

使用 `talechime-kokoro` 的 Misaki 音素入口及 `Model::forward`，不含桌面排队、完整前端或写盘。预热一轮后取五轮中位数。最终工具复测 CPU 288.132 ms，Vulkan 967.102 ms。另一轮独立测量分别为 229.315 ms 和 782.482 ms。两轮 Vulkan 都耗时约为 CPU 的 3.4 倍。两者都生成 65,400 个采样点，24 kHz 下时长 2.725 秒。波形相对 L2 误差约 0.0134%。分组卷积合并使单轮调度从 2,246 降至 1,157，未观察到相应的整句加速。

### VoxCPM2 2B 实时生成测试（2026-12-29）

沿用上轮的设备、模型、默认种子和 10 步扩散。正式计时关闭模块追踪，每次加载后先生成一次，后续三次取中位数。短句为“你好，欢迎使用织声。”，14 段，共 107,520 个采样点。首段是开始生成到第一段 PCM 回调的时间。整句包含 PCM 读回，模型加载另计。

| 版本 | 首段中位数 | 三次生成耗时（秒） | 整句中位数 | RTF | Vulkan 调度 |
| --- | ---: | --- | ---: | ---: | ---: |
| 上轮 Vulkan 二进制复测 | 544 ms | 4.763 / 4.913 / 4.666 | 4.763 s | 2.126 | 79,463 |
| 本轮 Vulkan | 239 ms | 2.133 / 1.785 / 1.786 | 1.786 s | 0.797 | 41,099 |
| 同一程序的 Metal 对照 | 145 ms | 1.846 / 1.888 / 1.924 | 1.888 s | 0.843 | 未统计 |

相对上轮复测，短句吞吐约为 2.67 倍。两版热运行都提交 125 次队列，本轮减少了 48.3% 的调度。一次完整生成记录到 8,340 次短矩阵投影和 1,668 次融合前馈投影。Vulkan 首次生成耗时 2.329 秒，RTF 为 1.040。两次独立测试的热运行中位数分别为 1.910 和 1.786 秒，末轮 PCM 逐字节相同。Metal 两次分别为 1.896 和 1.888 秒。系统有后台负载和交换内存使用，不据此判定两个后端的稳定排名。

以同轮 Metal 原始 PCM 为参考，Vulkan 的波形余弦为 0.996729，相对 L2 误差为 8.83%，20 毫秒 RMS 包络余弦为 0.999692。两条路径累计和舍入顺序不同，波形有差异。测试未涉及其他音色、克隆和章节级生产。

**逐项关闭优化**。同一版程序在短句上开启所有优化的中位数为 1.910 秒。仅设置下列任一环境变量，其他选项保持不变。时间差受运行时负载影响，各项收益不相加。

| 关闭内容 | 开关 | 中位数 | RTF |
| --- | --- | ---: | ---: |
| 前馈投影融合 | `VOX_NO_FFN=1` | 2.205 s | 0.984 |
| 逐通道卷积改写 | `VOX_NO_DEPTHWISE=1` | 2.247 s | 1.003 |
| Snake 融合 | `VOX_NO_SNAKE=1` | 2.376 s | 1.061 |

关闭前馈融合的末轮样本与全部开启时逐字节一致。关闭逐通道卷积或 Snake 融合后产生轻微数值差异。逐通道内核以 F32 累加，原实现每个抽头的乘法和加法分别舍入到 F16。

**流式生成**。每段 7,680 个样本，对应 160 毫秒。探针在 PCM 回调中记录时间。假设首段到达就开始播放，计算每次回调距首段的时间减去此前已生成的音频总时长。差值最大值若为正，就需要额外预缓冲。该指标仅模拟 PCM 供给，不涵盖系统播放器和桌面调度。

| 输入 | 音频时长 | 首段中位数 | 三轮 RTF | 三轮最大回调间隔（毫秒） | 三轮额外预缓冲（毫秒） |
| --- | ---: | ---: | --- | --- | --- |
| 短句 | 2.24 s | 239 ms | 0.952 / 0.797 / 0.797 | 181.9 / 129.7 / 127.2 | 8.8 / 0 / 0 |
| 旁白 | 10.88 s | 358 ms | 0.818 / 0.779 / 0.783 | 156.8 / 131.0 / 136.0 | 0 / 0 / 0 |

旁白生成 68 段，首轮 9.123 秒，后续三次 8.902、8.476 和 8.522 秒。短句和旁白每轮均正常到达 `Eos`。本机热运行吞吐达到实时，首段延迟仍高于 Metal。未验证 Radeon 独显、Windows 驱动或持续数小时生成的稳定性。

本轮通过 38 项 Vulkan 硬件测试、33 项库测试和 8 项启用 Accelerate 的 TTS 测试。各组有重叠。覆盖独立前馈数值对照、Q/K 布局和表偏移、膨胀卷积历史窗口、1×1 卷积、Snake 激活及上采样投影。格式、核心库与探针 Clippy、严格 rustdoc 和 Vulkan 与 Metal 联合编译通过。

### 上轮 VoxCPM2 2B 同步与融合 Attention 对照（2026-12-29）

仍用 M4 Pro、MoltenVK 1.4.2 和同一句文本。两份 GGUF 的 SHA-256 与 TaleChime 清单一致。串行运行上一版 Vulkan 二进制、Metal、新版 Vulkan 关闭融合和开启融合。后三组使用同一个 Release 二进制。每组一轮预热、三轮计时，首段和整句各取中位数。16 次均为 `Eos`、14 段、2.24 秒。未开启模块计时。

| 路径 | 首段 | 三次整句耗时（秒） | 中位数 | RTF | 每句 GPU 调度 | 每句队列提交 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 旧版 Vulkan | 911 ms | 11.986 / 9.674 / 9.663 | 9.674 s | 4.319 | 67,400 | 9,927 |
| Metal | 148 ms | 1.907 / 1.875 / 1.885 | 1.885 s | 0.842 | 未统计 | 未统计 |
| 新版 Vulkan 关闭融合 | 661 ms | 5.438 / 6.556 / 6.173 | 6.173 s | 2.756 | 92,315 | 4,018 |
| 新版 Vulkan 开启融合 | 548 ms | 4.606 / 4.438 / 4.623 | 4.606 s | 2.056 | 79,463 | 125 |

新版每句记录 1,780 次 F16 和 392 次 F32 融合注意力调度。相同二进制下，开启融合使整句耗时下降 25.4%。相对上一版，合成速度约为 2.10 倍，提交数减少 98.7%，整句仍耗费 Metal 的 2.44 倍时间。提交后会等待 fence，提交数包含批次上限和主动同步，不能直接换算为 CPU 等待时长。其他改动包含矩阵分块、广播和转换路径，不能把全部提升归因于同步。

以同轮 Metal 末次输出为参考，融合版末次原始 PCM 的余弦相似度为 0.997774，相对 L2 误差为 7.63%，20 ms RMS 包络余弦为 0.999853。首尾未作对齐或归一化。旧版 Vulkan 与 Metal 各自复现了初版测试的原始样本。机器同时存在其他构建负载，系统交换空间占用一度超过 13 GB。仅作同机短句观察，不外推至原生 Vulkan 或长文本。

单独开启 `VOX_PROFILE=1`，各模块首轮后取三次中位数。模块边界主动等待 GPU 会改变批次和小算子路径。本次 Vulkan 热运行提交数从 125 增至 205，RMS 从 0.03662 变为 0.03660。此表仅用于定位耗时，不与上表合并。

| 模块 | Vulkan（毫秒） | Metal（毫秒） |
| --- | ---: | ---: |
| 扩散生成 CFM | 3070.6 | 1261.3 |
| 音频解码 | 963.7 | 401.4 |
| 主干 | 344.2 | 165.8 |
| 局部编码 | 250.3 | 112.5 |
| 预填充 | 184.5 | 38.5 |
| 残差网络 | 117.0 | 77.8 |

上述数据来自短矩阵投影、前馈和解码优化之前。新路径见本页实时生成测试。

上轮回归通过 Vulkan 硬件测试 34 项、库测试 32 项及启用 Accelerate 的 TTS 测试 4 项。各组有重叠。核心库及独立探针的 Clippy、严格 rustdoc、格式和 `candle-transformers` 联合编译通过。独立探针通过准备脚本生成，已核对正式 TaleChime 调用点保持原样。

### VoxCPM2 2B 初版测试

使用 TaleChime 0.4.0 的 `Model::generate` 入口。两份 [GGUF](https://huggingface.co/DennisHuang648/VoxCPM2-GGUF/tree/169f64d8b98bbaab1761e4ca3a83e6af653456cc) 按项目清单校验文件长度和 SHA-256。主干为 Q8_0，声学权重为 F16。保留引擎原有策略，CPU 声学计算用 F32 和 Accelerate，两个 GPU 后端使用 F16。GPU 端仍有 CPU 参与。测试不包含界面、参考音频、长章节或磁盘写入。

每次启动后先运行一次，再对三次生成分别取首段和整句时间的中位数。每轮均为同一段文本。首段指第一次 PCM 回调。所有轮次都以 `Eos` 正常结束，均为 14 段、107,520 个采样点，48 kHz 下时长 2.24 秒。

| 设备 | 首段 | 整句 | RTF |
| --- | ---: | ---: | ---: |
| CPU | 773 ms | 8.956 s | 3.998 |
| Vulkan 优化前 | 817 ms | 10.182 s | 4.545 |
| Vulkan 优化后 | 727 ms | 8.761 s | 3.911 |
| Metal | 163 ms | 2.073 s | 0.926 |

第一轮对照的 CPU、Metal 从重新挂载的外接盘加载，约 88 秒。Vulkan 从已复核的同一份权重的内置盘副本加载，约 2 秒。表内只比较生成时间，不能据此比较加载性能。

第二轮使用同一台机器、同一个最终版可执行文件和同一份内置盘权重，按 Vulkan、Metal、CPU 顺序串行复测。与第一轮相比，各后端各自末轮的原始 PCM 均逐字节一致。

| 设备 | 加载 | 首段中位数 | 整句三轮 | 整句中位数 | RTF |
| --- | ---: | ---: | --- | ---: | ---: |
| Vulkan | 2.37 s | 736 ms | 8.41 / 8.28 / 8.27 s | 8.285 s | 3.698 |
| Metal | 2.64 s | 167 ms | 2.13 / 2.16 / 2.15 s | 2.151 s | 0.960 |
| CPU | 2.37 s | 904 ms | 10.33 / 18.30 / 28.89 s | 18.299 s | 8.169 |

第二轮 CPU 耗时持续上升，末轮期间系统交换空间已使用约 20 GB，不能从这组数据推断稳定加速比。第一轮 CPU 三次分别为 9.13、8.89、8.96 秒，Vulkan 与其差距很小。当前证据支持保留实验入口，在 Radeon 上继续测量。Mac 上 Metal 仍明显更快。

[短序列矩阵乘法](candle-core/src/vulkan_backend/short_gemm.comp) 在初版测试时适用于统一内存上满足对齐、连续性和大小约束的 9 至 32 行 F16 投影。用 32 × 64 的计算块直接读写半精度数据，用 F32 累加。初版调优前后 Vulkan 单句的调度从 88,650 次降至 67,400 次，队列提交均为 9,927 次，末轮 PCM 逐字节相同。Vulkan 与 Metal 波形的余弦相似度为 0.9975，Vulkan 与 CPU 为 0.9113。波形指标不能替代听感和多音色验收。

下面是相同机器的单层结果，使用各层第一组真实权重和模拟激活。小矩阵的绝对耗时容易受调度影响。128 行数据代表较大批量的计算能力，并不表示短句每帧有 128 行。

| 投影 | M × K × N | CPU | Vulkan | Metal | Vulkan 相对 CPU 的 L2 误差 |
| --- | --- | ---: | ---: | ---: | ---: |
| BaseLM Q8 门控 | 1 × 2048 × 6144 | 167 µs | 146 µs | 62 µs | 0.395% |
| BaseLM Q8 门控 | 16 × 2048 × 6144 | 617 µs | 749 µs | 191 µs | 0.380% |
| BaseLM Q8 门控 | 128 × 2048 × 6144 | 3623 µs | 1887 µs | 848 µs | 0.377% |
| LocEnc 门控 | 5 × 1024 × 4096 | 448 µs | 181 µs | 81 µs | 0.021% |
| LocDiT 注意力 K | 22 × 1024 × 256 | 30 µs | 170 µs | 31 µs | 0.021% |
| LocDiT 门控 | 22 × 1024 × 4096 | 404 µs | 214 µs | 111 µs | 0.021% |

本次真模型测试定位到两个问题。短矩阵回落到 macOS Accelerate 时，F16 GEMM 需要经 F32 计算并恢复精度。社区 64 行向量化 GEMM 分支在边界检查中重复声明了权重变量，造成输出全零，现已改为赋值。测试包含 22 行和 33 行、F16、BF16、F32，单层探针也会拒绝非有限输出和超过 2% 的相对 L2 误差。

### 初版回归测试

VoxCPM2 调优前，启用 Vulkan 的 `candle-core` 和 `candle-nn` 常规测试 274 项通过、29 项忽略，默认特性库测试 27 项通过。初版调优后重新运行库测试 31 项、Vulkan 硬件测试 30 项、启用 Accelerate 的 TTS 专项测试 3 项，均通过。各组有重叠。Clippy、严格 rustdoc、格式及 `candle-transformers` 的 Metal 与 Vulkan 联合编译均通过。用失效驱动清单启动时，显式设备请求返回 `ERROR_INCOMPATIBLE_DRIVER`。

### 消费端兼容性

在隔离程序中用本地路径替换 Candle，Kokoro、VoxCPM、CosyVoice3、IndexTTS、MOSS-TTS 和 OmniVoice 六个库通过 Release 编译检查。Qwen3-TTS 的 `src/device.rs` 中 `device_info` 穷举了三个设备，启用第四个设备会触发 E0004。只在临时副本给设备名增加通用分支后，七个库联合编译通过。该检查不覆盖桌面宿主、自动选卡或所有模型的真实推理。

接入前仍需用 Windows 或 Linux 的 Radeon 实机复跑，记录具体型号、驱动、显存与主机内存峰值、首段延迟、整句 RTF、长文本稳定性和声音质量。单独验证独显与核显、选卡错误、缺少驱动和内存不足时的行为。在已有 CUDA 与 Metal 设备上继续保留现行路径。

## NVIDIA BF16 自回归投影与流式音频解码

2026-12-31 在 Windows 11、RTX 5070、驱动 621.47 上验证。沿用协作矩阵设备检查并要求子组支持 SHUFFLE。BF16 的 1 至 4 行、K 至少为 512 的对齐投影可以用 32 线程子组的异或交换进行八路归约，保留 FP32 累加、配对写入和最近偶数舍入。此内核使用子组指令，不使用协作矩阵乘法。管线创建失败回到原 packed GEMV。

- 从 candle-core/src/vulkan_backend 运行 `glslang.exe -V --target-env vulkan1.2 -g0 bf16_gemv.comp -o bf16_gemv.spv`。提交的模块 SHA256 为 `d84d60ed8feebeb294c9d0e04905ce50a73a31cddf3c60dd0303be3e686b257e`。
- `cargo run --release -p candle-core --features vulkan --example vulkan_projection -- bf16` 测量七组矩阵。每组预热后取九次批量十六次投影的单次中位耗时，含批末同步。每个进程重新选设备。设置 `CANDLE_VULKAN_BF16_SHUFFLE=0` 恢复旧投影及输出池。设置 `CANDLE_VULKAN_RESIDENT=0` 也会关闭新投影和缓存的显存优先。
- 小于等于 8388608 元素的 BF16 零初始化四维缓冲区，首维 1、末维 64 或 128，按形状推测可用于 KV 缓存。其他同形张量也会受到影响。沿用量化权重检查和普通内存回退。主机清零不可重用尚未完成的批次缓冲区。仅为显存优先策略，不保证物理驻留。
- Vulkan 构建下 CPU 上无需反传的 F32 Snake 在不少于 32768 个元素时并行处理各通道。跨批次、非连续视图和普通表达式通过数值对照。

三进程中位数，单位为微秒。与同一构建关闭新内核相比，多数变化在几个百分点内。微基准不能说明合成端到端提速来自 BF16。

|M,N,K|上版 μs|关闭新内核 μs|新内核普通输出 μs|默认 μs|默认相对 L2|
|---|---:|---:|---:|---:|---:|
|1,1024,1024|10.99|10.76|10.74|10.79|0.001683|
|1,3072,1024|12.04|11.51|11.47|11.49|0.001602|
|1,2048,1024|11.46|11.22|11.09|11.17|0.001771|
|1,1024,3072|23.24|23.59|23.12|23.16|0.001689|
|2,1024,1024|11.20|11.06|10.83|11.06|0.001480|
|1,1024,512|7.76|7.80|7.54|7.88|0.001767|
|1,512,1024|10.70|10.65|10.53|10.63|0.001508|

## 2027-01-01 · RTX 5070 上的 F32 音频卷积与 Q8 分派

Windows 11 28000、驱动 621.47。只在协作矩阵检测通过的 NVIDIA 路径自动选择新卷积和支持子组交换的 Q8_0 GEMV。保留兼容内核，应用端仍需显式构建 Vulkan。

- audio.comp 使用 8 × 8 工作组累加 32 通道 × 32 时间点，按步长相位分解转置卷积，使用 FP32。只处理单批、非分组、输入通道为 8 的倍数、输出通道为 32 的倍数、无额外 padding 的合格形状。原型中共享数组的双下标在本地 Naga 编译路径产生数值错误。改用一维数组和显式步长后，与 CPU 对照通过。回归测试同时覆盖通道尾部以外的时间尾块、膨胀卷积及转置卷积。
- GPU 中间结果优先重用可映射显存池，较大且按四字节对齐的显存读回先通过传输命令复制到主机缓冲。该策略替代上一轮混合量化设备一律避免本地投影输出的方法。关闭 CANDLE_VULKAN_RESIDENT 同时关闭这个卷积路径，使用值 0。映射的 FP32 safetensors 大权重若目标为 FP16，符合条件时在上传前批量转换。
- q8_shuffle.comp 保留 Q8_0 权重格式和五级归约顺序，使用子组异或交换。CANDLE_VULKAN_Q8_SHUFFLE=0 恢复旧内核并绕过重放。编译命令为 `glslang.exe -V --target-env vulkan1.2 -g0 q8_shuffle.comp -o q8_shuffle.spv`。模块 SHA256 为 `b0ed7459462211f781c6c59292788c173f3013c6d281a4d732cff69e13ff13d7`。
- CANDLE_VULKAN_REPLAY=1 单独开启 Q8_0 矩阵向量分派的二级命令缓冲重放。仅缓存固定管线、四个原始缓冲绑定、相同推送常量和工作组数量的分派。输入输出传输和屏障留在主命令缓冲。每设备至多 768 项，独立描述符池，原始分配销毁后按代次失效，等前一批栅栏完成再回收。CANDLE_VULKAN_REPLAY_TRACE=1 以二的幂次报告命中。该路径需要额外输出传输，默认关闭。没有捕获整个推理图。
- 使用 `cargo test -p candle-core --features vulkan --test vulkan_tts -- --ignored --test-threads=1`，分进程测试默认、重放和禁用协作矩阵的模式。q8_repeated_dispatch_reads_current_input_and_weights 覆盖跨批次更换输入和重建权重。使用相同可执行文件时，改变环境变量后必须重启进程。

主命令缓冲复用已完成批次的描述符集。仅按绑定数复用，因为 Kernel::new 统一创建连续的计算阶段存储缓冲绑定。每批同一集合只写一次，栅栏完成并重置主命令缓冲后才复用。描述符池为两批预留空间，若不能再容纳完整一批则在批次开始前重置。连续更新约束见 [Vulkan VkWriteDescriptorSet](https://docs.vulkan.org/refpages/latest/refpages/source/VkWriteDescriptorSet.html#descriptorsets-updates-consecutive)。未启用重放时，已在本地显存且满足向量对齐的 Q8_0 GEMV 输入可直接绑定。

### 完整提交批次重放实验（2027-01-01）

默认关闭。进程启动前设 `CANDLE_VULKAN_GRAPH=1`，再设 `CANDLE_VULKAN_REPLAY_TRACE=1` 可在上下文析构时查看命中数与批次数。单独测试该开关，避免与 Q8 单算子重放混用。范围为上一次从录制开始到栅栏提交的完整批次，不跨 CPU 回读、取消检查或自回归循环。

保持原来的提交预算、挂起缓冲跟踪和栅栏等待。逐条比较管线、缓冲句柄、偏移与范围、推送常量、工作组、拷贝和屏障。仅完全相同且底层分配未销毁时复用主命令缓冲及原描述符。未命中则重置并重新录制。池内复用可读取新数据，真正释放时递增代次，防止复用无效的同值句柄。每次仍需执行 Rust 前向逻辑，临时分配或 KV 位置变化容易使整批失配。

运行 `cargo test -p candle-core --features vulkan --lib repeat_with_new_data -- --ignored` 检查新输入、常量变化和代次失效。RTX 5070 上启用实验后，vulkan_indexing、vulkan_sync 和 vulkan_tts 的 24 项设备测试通过。

### 固定地址帧实验（2027-01-01）

`shaders::capture_frame` 仅用于调用方持有固定输入、输出、外部权重与预分配 KV 的单次前向。一次提交内的临时分配随帧保存，录制时允许最多 2048 次分派。发生提前提交、其他线程插入计算、启用批次比较或 Q8 单算子重放时放弃捕获。重放前先完成输入写入，并检查分配代次。调用方必须遵守 unsafe 的生命周期和独占要求。普通分派保持 1024 次上限。

帧内存测试覆盖更新输入、释放临时张量和代次失效。Qwen3-TTS 0.6B 的真实帧能重放，但发现与逐算子前向的声学码差异。保持实验关闭，不作为等价路径。应用必须复制出帧结果，避免下一次重放改写旧数据。

`try_sample50` 仅覆盖单行 3072 个 FP32 logits。使用宿主提供的一次随机抽样，在设备上排序、截断并按词表顺序累加。边界并列或接近概率阈值时返回哨兵 3072，调用方须恢复随机数状态并走参考实现，不能把哨兵交给嵌入表。`try_residual_norm` 同时返回残差和归一化结果，先将中间和舍入至 FP16 再按原顺序归约。

## 2027-01-01 Windows 双 GPU 复核

本节替代前文按 NVIDIA 或协作矩阵能力决定常驻与原生调度的说明。独显 BAR 即使同时可由 CPU 映射且位于本地堆，也按独显处理。共享内存设备保留原生路径。普通缓冲区仍优先可缓存的主机内存，独显在存在可映射、可用的本地内存类型且对应堆至少 512 MiB 时允许激活和部分半精度 KV 优先本地分配。堆大小不能保证可用预算，仍可能回退。显式 `CANDLE_VULKAN_MEMORY=device` 仅用于对照。设置 `CANDLE_VULKAN_PLACEMENT_TRACE=1` 可查看枚举顺序中的序号、名称、首选类型及能力判定，实际分配还受每个 buffer 的类型掩码限制。

BF16 与 Q8 子组路径独立检查 Vulkan 版本、计算阶段、子组宽度 32 和 shuffle。协作矩阵仍检查设备扩展、特性与支持的矩阵规格。条件不足时使用兼容路径。Intel 和 Apple 尚未在本轮实测，Metal 后端未改。

新增非末轴成对求和、逐行广播选择和无梯度 FP32 偶数舍入。AMD 核显上的 FP16 逐项累加在使用 packHalf2x16 时曾与 CPU 不一致，现显式执行最近偶数舍入。设置 `CANDLE_VULKAN_NATIVE=1` 和目标设备名后运行 `cargo test -p candle-core --features vulkan --test vulkan_tts portable_speech -- --ignored --nocapture`。Windows RTX 5070 与 AMD Radeon(TM) Graphics 均已通过。

## 2027-01-01 解码器投影、采样回退和局部复制

常规 Vulkan 推理现允许在批次边界重用中型 FP32 投影权重的显存镜像。限制为独显的自动调度路径，仍遵守原生开关和权重镜像预算。FP16 的 32×32 分块乘法另支持连续的 K×N 权重，要求对齐、连续输入、足够的共享内存和工作组上限，并限制单次工作量。该布局不需要协作矩阵。此项仅在显式设置 `CANDLE_VULKAN_TALL_GEMM=1` 时启用，默认和转置权重仍走已有分派。RTX 5070 长句测试中，即便撤掉奇数宽度 GPU 复制，启用该布局的 VoxCPM2 常驻 RTF 中位仍达 0.900，基线为 0.462。

Top-50 随机采样会保留第 50 名的并列项，最多 128 项。并列项跨越核采样截点、过多或概率接近边界时仍由主机按原规则采样。每帧 EOS 标量同步仍在。二维复制不满足 GPU 的整字对齐限制时，对非本地优先的源缓冲区先同步，再直接复制改动的行，避免读回整个目标。测试覆盖部分块、首尾非对齐复制与采样并列值。

Windows RTX 5070 实验中，逐字读改写的奇数宽度 GPU 复制虽然减少提交和主机等待，却使 VoxCPM2 常驻长句大幅变慢。已移除这条实验路径。AMD 核显和 RTX 的新增用例通过。AMD 上旧版和新版的 vulkan_sync 仍有 FP16 转换与 CPU 精确相等断言失败，不能据此宣称跨设备位一致。
