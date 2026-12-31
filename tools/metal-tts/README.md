# Metal 语音合成实验

后续 Vulkan、CUDA 的接线、设备验证和最新对照见[跨后端实测](GPU.md)。本页记录 Metal 优化前后对照。

2026-12-29，在 Apple M4 Pro、24 GB 统一内存、macOS 26.6.2 上使用真实模型串行合成。Candle 基线为 TaleChime 锁定的 `02188fcc002560363e4cd549eb734ac95790dff4`，对照组保留原模型调用。候选组使用本目录所属 fork 工作树和 [模型调用补丁](models.patch)。两组使用同一份 TaleChime `ad4e44d2ccccf1eedae02179d8ddc0d0f8d70c8d` 和同一个 [测量程序](src/main.rs)，模型源码复制到隔离目录。未切换 SDK 或桌面应用的依赖。

## 实测结果

| 模型 | 音频 | 原版耗时 | 优化耗时 | RTF 原版 → 优化 | 耗时变化 | 吞吐变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VoxCPM2 | 2.24 s | 1.9026 s | 1.3311 s | 0.849 → 0.594 | −30.04% | +42.94% |
| Qwen3-TTS | 2.80 s | 1.3681 s | 1.1195 s | 0.489 → 0.400 | −18.17% | +22.21% |
| OmniVoice | 1.76 s | 1.1758 s | 1.1772 s | 0.668 → 0.669 | +0.12% | −0.12% |

三个模型在两版中分别生成等长、有限、非静音的 PCM。每版六次热运行的 PCM 均可逐字节复现。OmniVoice 的中位耗时只差 1.4 ms，未观察到稳定加速。首轮仍可能慢于实时，尤其是 OmniVoice。系统存在交换内存占用，单次冷启动时间不能用来预测实际部署。

| 模型 | 两版波形余弦 | 相对 L2 误差 | 20 ms 包络余弦 |
| --- | ---: | ---: | ---: |
| VoxCPM2 | 0.887514 | 47.49% | 0.995394 |
| Qwen3-TTS | >0.999999 | 0.000060% | >0.999999 |
| OmniVoice | >0.999999 | 0.001113% | >0.999999 |

额外以 `OMNIVOICE_CODES_DUMP` 检查原版和候选，预热及后续一轮各 384 个离散码，两个文件逐字节一致。VoxCPM2 的注意力与卷积计算顺序有变化。短句试听未发现明显破音，但原始波形差异较大，仍需多音色、多种子和长文本验收。普通话短句结果不代表章节稳定性、首段延迟、克隆音质或其他硬件的表现。

## 计时和输入

- 文本为“你好，欢迎使用织声。”，种子 42，不使用参考音频。Qwen3-TTS 使用 0.6B CustomVoice、Vivian、中文。OmniVoice 使用 0.6B Safetensors、中文、单段生成。VoxCPM2 使用 2B Q8_0 主干和 F16 声学 GGUF，10 步扩散，最多 200 帧。
- Qwen 和 OmniVoice 分别按 TaleChime 的 `crates/talechime-backends/src/{qwen,omnivoice}/resources.json` 校验每个文件的 SHA-256。Qwen 的版本为 `85e237c12c027371202489a0ec509ded67b5e4b5`，OmniVoice 的版本为 `c5fdb5ccb189668d56333f77ba2629f4cd7535f4`。VoxCPM2 复用 [Vulkan 复测](../../VULKAN.md) 已校验的同一对权重。
- 使用 Release 构建。每个模型按原版、候选、候选、原版独立启动四次，每次加载后预热一次，再计时三次。每个版本取六次热运行的中位数。整句时间包括从生成请求到取得主机 PCM 的过程，排除模型加载和音频落盘。VoxCPM2 收集所有回调并检查 Eos，另两者使用完整单句返回。RTF 等于生成秒数除以音频秒数。这里没有测播放器首响和持续供帧。
- 一次独立的前测与构建任务重叠。VoxCPM2 的耗时下降 28.73%，Qwen3-TTS 下降 13.13%，OmniVoice 增加 1.88%。主表采用构建完成后的完整复测。每个版本只测了一台机器和一条输入。跨模型比较时，各自生成的语速和停顿不同。

## 改动与边界

- [共享层](../../candle-nn/src/fused.rs) 支持合并无偏置 gate/up 投影、分半旋转位置编码、Snake 和 SnakeBeta。加载时合并固定权重或预计算参数。前馈仍单独执行 down 投影。Metal 使用一次矩阵乘法和一次融合激活，其他设备可以使用普通 Candle 张量计算。新层面向固定参数推理。
- [Metal 路径](../../candle-core/src/metal_backend/fused.rs) 覆盖 F16、BF16 和 F32。符合条件的无填充逐通道卷积直接在一个调度内覆盖全部组，保留步长、膨胀和历史窗口。需要梯度或布局不满足要求时保留普通算子路径。
- VoxCPM2 将连续的 Q、K、V 交给 Metal SDPA。因果查询的最后一个分块可能不足整块，旧内核按填满的分块计算结束位置，导致额外读取 K/V。已将上界截到实际键长度，并按首个查询的绝对位置判断是否需要掩码。[回归测试](../../candle-nn/tests/fused_inference.rs) 在有效窗口后放置 NaN 哨兵，旧内核对 9 个查询和 9 个键的首行返回 NaN，修复后覆盖对齐、尾块及有偏移的缓存。
- Qwen3-TTS 在文本位置三轴相同的条件下复用位置表，并在加载时合并 Q/K/V 投影。通用融合旋转直接替换原公式曾令输出增加 80 ms。保留旋转乘积和 SiLU 的中间舍入后，三种精度在专项测试中与分步计算逐项一致。
- OmniVoice 原来就使用 Metal SDPA 和按序列排列的 RoPE。本轮复用合并前馈及 Snake。未保留在 126 行投影上尝试的其他 GEMM 分块选择。诊断计时中，约 0.96 秒花在主干生成，约 0.07 秒花在解码。重写激活前曾观察到 384 个离散码中有 370 个变化，单独保留原激活即可消除该差异。最终检查见上表。

## 复现

在 Candle 根目录运行。需要同级 TaleChime 检出上述版本，并将三个权重目录变量指向本地已校验文件。测量程序不下载权重。将构建缓存和结果目录放在仓库之外。准备脚本会将复制的模型包标记为不可发布。

```sh
set -eu
work="$(mktemp -d)"
export CARGO_TARGET_DIR="$work/target"
mkdir "$work/pin"
git archive 02188fcc Cargo.toml candle-core candle-nn candle-metal-kernels \
  candle-transformers candle-kernels candle-flash-attn | tar -x -C "$work/pin"
python3 tools/metal-tts/prepare.py "$work/base" --baseline --candle "$work/pin"
python3 tools/metal-tts/prepare.py "$work/fast"
for variant in base fast; do
  cargo build --release --manifest-path "$work/$variant/probe/Cargo.toml"
  cp "$CARGO_TARGET_DIR/release/metal-tts" "$work/$variant/bin"
done
python3 tools/metal-tts/compare.py "$work/results" \
  --binaries "$work/base/bin" "$work/fast/bin" \
  --weights "$OMNI_DIR" "$QWEN_DIR" "$VOX_DIR"
python3 tools/metal-tts/compare.py "$work/results"
cargo test -p candle-nn --features metal --test fused_inference -- --test-threads=1
```

可设置 `TTS_TEXT` 替换整组输入。单次运行使用 `metal-tts vox|qwen|omni MODEL_DIR OUTPUT_DIR WARM_RUNS`。选择新的输出目录，首轮编号为 0。原始输出为单声道小端 F32，采样率写入每轮日志。逐样本比较只在热运行可重复、长度和采样率相同的条件下执行，不做对齐、归一化或裁剪。
