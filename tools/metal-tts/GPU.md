# 通用语音推理算子跨后端实测

最新的[Qwen3-TTS 逐帧等待和三模型对照](QWEN-SYNC.md)包含 Metal、Vulkan 的长短句实测和 OmniVoice 音色复核。

后续[OmniVoice 同步优化与三模型长短句复测](OMNI-SYNC.md)记录新路径和实时性结果。

后续[矩阵库、音频解码与双驱动对照](matrix/README.md)使用固定的 VoxCPM2 参考音色。

2026-12-29，Apple M4 Pro，24 GB 统一内存，macOS 26.6.2。对照组为[已优化的 Metal](README.md)，Vulkan 使用 MoltenVK 1.4.2，同一台机器串行执行。实验使用 Candle 分支 `codex/vulkan-tts` 的工作树和 TaleChime `ad4e44d2` 的隔离副本。桌面端和 SDK 的依赖、默认选卡策略均未变化。

## 第一轮 Metal 和 Vulkan 对照

使用与 [Metal 对照](README.md) 相同的已校验权重、默认参数、种子 42 和文本“你好，欢迎使用织声。”，不提供参考音频。VoxCPM2 2B 使用 Q8_0 主干和 F16 声学模型、10 步扩散。Qwen3-TTS 0.6B CustomVoice 使用中文 Vivian 和 BF16 主干。OmniVoice 0.6B 使用 F16 主干和 F32 音频解码。

各模型独立按 Metal、Vulkan、Vulkan、Metal 顺序运行。每次加载后预热一次，计时三次。下表取各自六轮的中位数。整句计时到取得主机 PCM 为止，排除加载和写盘。RTF 等于合成耗时除以实际生成的音频时长，低于 1 表示平均吞吐超过播放速度，不能推断首段延迟。相对吞吐按 Metal RTF 除以 Vulkan RTF 计算。

表中成对的数值依次为 Metal 和 Vulkan。

| 模型 | 音频秒数 | 合成秒数 | RTF | Vulkan 相对吞吐 |
| --- | ---: | ---: | ---: | ---: |
| VoxCPM2 | 2.24 / 2.24 | 1.2199 / 1.7010 | 0.545 / 0.759 | 71.7% |
| Qwen3-TTS | 2.80 / 2.56 | 1.0934 / 2.8467 | 0.391 / 1.112 | 35.1% |
| OmniVoice | 1.76 / 1.76 | 1.2011 / 3.0351 | 0.682 / 1.725 | 39.6% |

第一轮只有 VoxCPM2 在 Vulkan 上达到平均实时。接入联合旋转、让 SDPA 直接读转置视图后，VoxCPM2 每句的调度从 51,169 次降至 37,669 次，提交均为 125 次。两次独立对照的 Vulkan 中位数从 2.1071 秒变为 1.7010 秒。后一版另一次与测试部分重叠的测量为 1.6894 秒，主表使用独立重测。Qwen 和 OmniVoice 的结果来自联合旋转改动前的同一程序，两者的调用路径未变。每个模型的两个后端使用同一份 Release 可执行文件。

| 每句 Vulkan 热运行 | 调度 | 队列提交 | 融合 SDPA |
| --- | ---: | ---: | ---: |
| VoxCPM2 | 37,669 | 125 | 2,172 |
| Qwen3-TTS | 60,586 | 947 | 3,136 |
| OmniVoice | 16,278 | 291 | 896 |

这些计数表明命中了 GPU 内核，部分操作仍会在主机执行。Qwen 声码预测中观察到 argmax 归约读回。OmniVoice 仍有较重的多行矩阵计算。计数本身无法区分 GPU 执行、CPU 等待和调度各自的开销。

## 第一轮输出检查

六轮热运行在各自后端均逐样本可复现，输出有限且非静音，VoxCPM2 每次均到达 Eos。后续[清晰度复核](VULKAN-REVIEW.md#voxcpm2-吐字复核)确认 VoxCPM2 无参考短句有吐字含混的问题。两端的数值结果有差异，尚不能据此判断多说话人和长文本质量。

- VoxCPM2 两端均生成 107,520 个采样点。波形余弦 0.8855，20 ms 包络余弦 0.9950。
- Qwen3-TTS 分别为 67,200 和 61,440 个采样点，相差 0.24 秒，跳过逐样本比较。Vulkan 使用 BF16，探索阶段 F16 耗时异常，未纳入对照。
- OmniVoice 两端均为 42,240 个采样点。波形余弦 0.1484，20 ms 包络余弦 0.9681。独立启用 `OMNIVOICE_CODES_DUMP` 时，384 个生成码中 310 个不同。没有把该诊断轮计入性能数据。

## 实现

- [共享层](../../candle-nn/src/fused.rs) 合并固定的 gate/up 权重。CUDA 和 Metal 复用各自的矩阵乘法，再融合 SiLU 与乘法。Vulkan 在满足布局与尺寸条件时把两个投影和激活合到一次调度，其余情况复用打包投影。Snake 与 SnakeBeta 共用频率和逆幅度表。RoPE 区分按输入精度舍入的旋转和全精度旋转后转回输入类型。
- [Vulkan](../../candle-core/src/vulkan_backend/shaders/fused.rs) 增加 F16、BF16、F32 激活和旋转内核。统一内存上的 1 至 4 行半精度投影可直接读写打包数据。短矩阵内核按 32 行切块覆盖至 256 行。序列优先的半精度 RoPE 复用原布局，减少 OmniVoice 每层的主机回读。逐通道卷积沿用已有分组内核。
- [短序列注意力](../../candle-nn/src/ops.rs) 支持 GQA、右对齐的因果掩码和显式加性掩码。CUDA 和 Vulkan 的这条路径最多支持 256 个键、128 维头，使用 F32 累加。Vulkan 可直接读取对齐的视图，CUDA 要求连续输入。模型副本为超出范围的形状保留原有路径。
- [CUDA](../../candle-kernels/src/fused.cu) 提供三种精度的 SwiGLU、Snake、分半 RoPE、逐通道卷积和 SDPA。CUDA 12.8 在 Linux 容器内对 sm_75、sm_80、sm_90 完成 NVCC 和 ptxas 离线编译。CUDA 库与测试目标通过编译检查。三模型探针在 Rust 1.95 容器中使用 `--ignore-rust-version` 做类型检查，实际项目要求 1.99。没有 NVIDIA 实机，不提供 CUDA 性能或执行正确性结论。MoltenVK 数据不能外推到 Windows 或 Radeon。

## Vulkan 第二轮优化（2026-12-29）

在同一台 Apple M4 Pro 上用 MoltenVK 复测，硬件、文本、种子、精度和步数沿用上表。只比较上一轮 Vulkan 和本轮 Vulkan。每个模型按旧、新、新、旧顺序串行启动，每次预热一次再计时三次，表中采用六次热运行中位数。每次都计到取得完整 PCM，排除加载、预热和写盘。RTF 使用每轮实际输出时长，低于 1 的次数反映这句短文本的波动。吞吐变化按旧 RTF 除以新 RTF 再减 1 计算。

| 模型 | 音频秒数 | 耗时秒数 | RTF | 吞吐变化 | 新版 RTF 范围 | 新版快于实时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VoxCPM2 | 2.24 → 2.24 | 1.7730 → 1.7787 | 0.792 → 0.794 | -0.3% | 0.784–0.855 | 6/6 |
| Qwen3-TTS | 2.56 → 2.80 | 2.8140 → 2.7971 | 1.099 → 0.999 | +10.0% | 0.979–1.004 | 3/6 |
| OmniVoice | 1.76 → 1.76 | 3.0147 → 1.8344 | 1.713 → 1.042 | +64.3% | 1.021–1.083 | 0/6 |

VoxCPM2 六轮均快于实时。Qwen3-TTS 的中位数只比播放时长短约 3 毫秒，六轮中三轮慢于实时。它的输出多了 0.24 秒，整句耗时只缩短了 0.6%，不能把 10.0% 的吞吐提升理解为同一段音频的延迟收益。OmniVoice 的中位数距实时还有 74 毫秒，最快一轮也比播放时长多 38 毫秒。

| 模型 | 每句调度 | 每句队列提交 | 融合 SDPA |
| --- | ---: | ---: | ---: |
| VoxCPM2 | 37,669 → 37,669 | 125 → 125 | 2,172 → 2,172 |
| Qwen3-TTS | 60,586 → 66,777 | 947 → 189 | 3,136 → 3,605 |
| OmniVoice | 16,278 → 15,990 | 291 → 259 | 896 → 896 |

队列提交计数包含主动同步和批次上限触发的提交。Qwen3-TTS 总提交数减少 80.0%，按生成帧数折算由每帧约 29.6 次变为 5.4 次。该指标包含解码器等整句工作，不等于单个 token 的等待次数。

各版本内部六轮 PCM 都可复现，音频有限且非静音。VoxCPM2 每次均到达 Eos，新旧 PCM 一致。Qwen3-TTS 长度不同，跳过逐样本对比。OmniVoice 使用有序矩阵乘法和短序列注意力时仍与旧版一致，修复归约并启用融合 log-softmax 后，波形余弦为 0.9660，20 毫秒包络余弦为 0.9994。VoxCPM2 的短句可辨认，但无参考时音色和字音未通过后续听感复核。这些检查无法证明长文本、不同种子和说话人的音质一致。

### 算子和适用范围

- [ArgMax 和索引查表](../../candle-core/src/vulkan_backend/shaders/indexing.rs)支持连续张量的末轴归约，返回首个最大值的 U32 下标。只在已知下标上界不超过表行数时免回读。写入会使上界失效，普通下标保留越界报错和填充语义。查表支持 F32、F16 和 BF16。
- [Qwen 隔离适配](vulkan.patch)复用前一步的嵌入，原地写入各声码下标。无投影的预测器加载时缓存第一层归一化后的表，保留原先 F32 归一化的舍入。0.6B 版本额外占用约 56 MiB，加载成本不在热运行内。单独应用这一步，512 个声码与 61,440 个 PCM 采样点都与上一版相同，队列提交从 947 降至 499。最后把每帧重置缓存后的短序列预填充交给已有因果 SDPA，替代显式分步注意力。两条路径中间结果的舍入不同，可能改变后续自回归输出。
- [矩阵内核](../../candle-core/src/vulkan_backend/tiled_gemm.comp)面向统一内存上的 F16 投影，按 32×32 分块，工作组共享打包权重和输入，每个线程按原 K 顺序累加 4×4 个 F32 结果。适用 33 至 256 行、K 为 32 的倍数、输出宽度为 4 的倍数、连续输入和转置权重，保留原有大小和设备限制。尾块只写有效位置。小矩阵和独显沿用原路径。
- [短序列 SDPA](../../candle-core/src/vulkan_backend/shaders/attention.comp)为非因果、多个查询、128 维且键长 17 至 64 的输入共享指数计算。半精度 RMSNorm 在宽度不超过 128 时使用 64 个线程。连续 F32 推理张量的末轴 log-softmax 合并为一次调度，训练和其他布局保留原实现。

[实验程序](prepare.py)只修改生成的不可发布模型副本。复测时保留两次构建的 Release 可执行文件，使用下方相同的 compare.py 命令，将二进制依次指定为旧版和新版，并传入 `--devices vulkan vulkan`。未测试原生 AMD、Windows、长章节、多人或首段流式延迟。

### 正确性和回退检查

本次在 Metal 和 Vulkan 联合构建中串行执行 47 项集成测试及 6 项着色器单元测试。覆盖非整块尾部、非零偏移、转置权重、索引上界失效、并列最大值、全遮罩行与分组查询。直接检查调度次数，避免将主机回退误判成 GPU 算子通过。Naga 拒绝常量除零构造的无穷大，原先会让最大值、最小值和 Softmax 在编译失败后回退，现统一使用 IEEE 754 位模式。负载和硬件不同仍可能触发其他回退。

## 复现

在 fork 根目录运行，权重目录约定见 [Metal 实验](README.md)。macOS 需要可加载的 Vulkan loader 和硬件 ICD。输出目录须尚不存在。

```sh
set -eu
work="$(mktemp -d)"
export CARGO_TARGET_DIR="$work/target"
python3 tools/metal-tts/prepare.py "$work/gpu" --vulkan
cargo build --release --manifest-path "$work/gpu/probe/Cargo.toml" --features vulkan
bin="$CARGO_TARGET_DIR/release/metal-tts"
python3 tools/metal-tts/compare.py "$work/results" --binaries "$bin" "$bin" \
  --devices metal vulkan --weights "$OMNI_DIR" "$QWEN_DIR" "$VOX_DIR" --runs 3
cargo test -p candle-nn --features metal,vulkan --test fused_inference -- --include-ignored --test-threads=1
```

仅需 Vulkan 时，在上面的构建命令中加入 `--no-default-features`，运行时设置 `TTS_DEVICE=vulkan`。具备 NVIDIA GPU、驱动和 CUDA 工具链时可独立复测 CUDA。

```sh
set -eu
work="$(mktemp -d)"
export CARGO_TARGET_DIR="$work/target"
python3 tools/metal-tts/prepare.py "$work/gpu"
cargo build --release --manifest-path "$work/gpu/probe/Cargo.toml" --no-default-features --features cuda
cargo test -p candle-nn --features cuda --test fused_inference -- --ignored --test-threads=1
export TTS_DEVICE=cuda
bin="$CARGO_TARGET_DIR/release/metal-tts"
"$bin" vox "$VOX_DIR" "$work/vox" 3
"$bin" qwen "$QWEN_DIR" "$work/qwen" 3
"$bin" omni "$OMNI_DIR" "$work/omni" 3
```
