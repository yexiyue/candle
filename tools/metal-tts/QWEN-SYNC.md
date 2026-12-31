# Qwen3-TTS 逐帧等待与 OmniVoice 音色对照

2026-12-30，Apple M4 Pro / 24 GB / macOS 26.6.2。Candle `02188fcc` 加本地改动，模型来自 TaleChime `c43a48e` 隔离副本。Vulkan 通过 MoltenVK 1.4.2 运行。Metal 使用同一工作树已有优化。结果不外推到原生 Radeon 或 Windows 驱动。SDK、桌面程序、默认语音和选卡策略均未改动。

## 测量结果

每个模型、句长按 Metal、Vulkan、Vulkan、Metal 顺序运行，分别预热一次。短句每进程计时三轮，长句两轮。耗时从合成开始算到主机可用 PCM，排除加载、预热、写盘和诊断跟踪。RTF 是耗时除以实际生成时长。表中箭头从 Metal 指向 Vulkan。相对吞吐为两者 RTF 中位数之比。三款都用同一对输入，允许各自自然结束。

| 输入 | 模型 | 音频秒 | 耗时秒 | RTF | Vulkan 相对吞吐 | Vulkan 快于实时 | Vulkan RTF 范围 |
|---|---|---:|---:|---:|---:|---:|---:|
| 短句 | OmniVoice | 1.76 → 1.76 | 1.163 → 1.556 | 0.661 → 0.884 | 74.8% | 6/6 | 0.879–0.904 |
| 短句 | Qwen3-TTS | 2.80 → 2.96 | 1.019 → 2.091 | 0.364 → 0.706 | 51.5% | 6/6 | 0.702–0.764 |
| 短句 | VoxCPM2 | 2.72 → 2.72 | 1.661 → 2.202 | 0.611 → 0.809 | 75.5% | 6/6 | 0.800–0.841 |
| 长句 | OmniVoice | 8.00 → 8.00 | 4.621 → 7.025 | 0.578 → 0.878 | 65.8% | 4/4 | 0.846–0.888 |
| 长句 | Qwen3-TTS | 11.12 → 12.32 | 4.114 → 8.905 | 0.370 → 0.723 | 51.2% | 4/4 | 0.720–0.732 |
| 长句 | VoxCPM2 | 9.60 → 9.60 | 5.504 → 6.914 | 0.573 → 0.720 | 79.6% | 4/4 | 0.706–0.733 |

本组 Vulkan 热运行 30/30 快于播放，吞吐为 Metal 的 51%–80%。Qwen3-TTS 仍只有约一半，不能称接近。整句 RTF 无法代表流式首包延迟。每组各端内部的热运行 PCM 一致，跨端未逐样本相同。

分模型串行复测。OmniVoice 和 VoxCPM2 的数据在加入最后一个 Qwen 多输入内核及放宽绑定上限前采集。它们不调用该内核，Vulkan 长短句 PCM 与上一轮逐字节相同。Qwen 采用最后的融合版重测。每款模型各自用同一 Release 二进制切换后端。两次构建的依赖锁文件相同。

- Qwen3-TTS 0.6B CustomVoice，Vivian，BF16，种子 42。语义采样使用原有 CPU 温度、top-k、top-p 和随机数策略。
- OmniVoice 0.6B，主干 F16，解码 F32，32 步，种子 42。主表保留上一轮纯文本自动音色。音色条件的对照单独列在后文。
- VoxCPM2 2B Q8_0，声学部分 F16，10 步。两端使用同一份 7.04 秒旁白、转写和种子，核对每轮 continuation 和 Eos。

## Qwen3-TTS 的等待去向

[通用算子](../../candle-core/src/vulkan_backend/shaders/sampling.rs)与[隔离模型接线](vulkan.patch)分开维护。

- `try_masked_sign_scale` 对正掩码位置的正数、非正数分别缩放。F32 掩码可与输入同形或跨行共享。重复惩罚传入原实现的 F32 倒数和惩罚系数，避免比较、条件选择和构造整行系数。采样后保留 CPU 上已有的 ID 做 EOS 判断和更新，上传一次供嵌入使用。独占的历史掩码只覆写一个位置。整句和流式共用，测速仅覆盖整句。
- `try_sum_tensors` 将 2 至 16 个对齐的半精度张量在一次调度中按输入顺序用 F32 相加，最后一次舍入。每个输入一个只读绑定，另需一个输出绑定。由设备上限决定是否启用。若不可用，保留堆叠、提升到 F32、求和、转回原精度的路径。对连续 F32 的单个非末轴、归约长度不超过 256 的求和，Candle 直接走 GPU。其余布局沿用现有逻辑。
- `CANDLE_VULKAN_TRACE_WAITS=1` 可单独抓取因主机访问等待 GPU 的调用栈。计数器为进程级，`host_waits` 是 `submits` 的子集。提交还受计算量、描述符预算等限制。跟踪、着色器调试和计时分开运行。

| 运行 | 生成帧数 | 惩罚比较 | 码本求和 | CPU 采样及最少生成长度判断 | 预填充与解码等 | 总主机等待 | 总提交 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧短句 | 35 | 36 | 35 | 0 | 67 | 138 | 189 |
| 新短句 | 37 | 0 | 0 | 38 | 67 | 105 | 158 |
| 旧长句 | 129 | 130 | 129 | 0 | 59 | 318 | 476 |
| 新长句 | 154 | 0 | 0 | 155 | 59 | 214 | 397 |

计数按实际触发等待的调用栈归类。旧版采样在惩罚比较时已经排空队列，因此采样本身记 0 次。新版每帧保留一次语义采样等待，末尾 EOS 再一次。短句中前两次等待在 EOS 屏蔽的条件选择处，其余 36 次在采样取回 logits。另有 56 次固定在预填充的矩阵乘法。不能把两处旧栈消失理解为每帧节省两次同步。

直接读取 16 个张量与 GPU 堆叠再求和的版本对照，每帧另省两次调度，短句从 70,723 降至 70,649，长句从 289,208 降至 288,900。两种 GPU 求和方式在这组长短句上生成完全相同的 PCM。

### 数值复核

诊断版逐帧将新掩码和 F32 归约后转回 BF16 的结果与 CPU 比较，短句完全一致。移除中途等待会让后续小张量运算继续上 GPU。[ARM NEON 的 BF16 加法](../../candle-core/src/cpu/neon.rs)对整组向量右移 16 位直接截取，[Vulkan 的打包函数](../../candle-core/src/vulkan_backend/shaders.rs)按最近偶数舍入。对第一帧的码本和与文本嵌入相加，1024 项里有 331 项与 CPU 相加不同。首层归一化等后续小算子的路径也可能变化。单独停用掩码内核仍得到新版短句，单独强制码本求和回 CPU 则恢复旧版短句。保留 GPU 的舍入方式，没有为匹配旧波形引入截断。

### 旧版与新版 Vulkan 单独对照

独立于上方跨后端计时，再按旧、新、新、旧顺序交替执行。每进程预热一次，短句每进程两轮热运行、长句一轮。旧版使用上一轮 Release 二进制，与本轮依赖锁文件一致。此表只回答这批改动本身的收益。

| 输入 | 音频秒 | 耗时秒 | RTF | 等待次数变化 | 吞吐变化 |
|---|---:|---:|---:|---:|---:|
| 短句 | 2.80 → 2.96 | 1.988 → 2.126 | 0.710 → 0.718 | −23.9% | −1.2% |
| 长句 | 10.32 → 12.32 | 7.556 → 9.056 | 0.732 → 0.735 | −32.7% | −0.4% |

两组吞吐的变化都很小，未测到提速。相同文本、相同种子下，整句实际等待反而更长。输出帧数不同，不能据此断言单个内核变慢。保留实验边界，不能据此切换默认后端。下一轮应把预填充矩阵回退和每帧剩余的语义采样分开跟踪，另补固定帧数的对照用于判断算子收益。

## OmniVoice 朦胧感复核

原始 24 kHz 浮点音频直接计算全段 FFT 功率。频带值为 10 log10（带内能量 / 总能量），只用于辨别频谱差异，不能代替听感或可懂度评测。

| Vulkan 生成条件 | 短句音频秒 | 短句 6–12 kHz | 长句音频秒 | 长句 6–12 kHz |
|---|---:|---:|---:|---:|
| 自动，种子 42 | 1.76 | −49.45 dB | 8.00 | −18.08 dB |
| 自动，仅改种子 73 | 2.12 | −22.28 dB | 未测 | 未测 |
| 女，青年，中音调，种子 42 | 1.94 | −23.37 dB | 未测 | 未测 |
| 固定参考，种子 42 | 2.40 | −25.88 dB | 9.96 | −21.06 dB |

1. 纯文本短句确实缺高频。长句没有相同程度的衰减。相同种子下，长句两个后端的 8 × 195 个声码只有 34.49% 相同。把 Vulkan 声码直接交给 Metal 解码，与原 Vulkan 输出的波形信噪比达 97.87 dB。独立用 Transformers 的 Higgs Audio V2 tokenizer 在 CPU F32 解码同一长句声码并对齐后处理，Vulkan 样本为 98.02 dB，Metal 样本为 99.54 dB。此处只验证解码，没有证明主干与 Python 全流程等价。
2. 改种子或指定音色能让这条短句的高频明显恢复，但也会改变说话人。全精度 Metal 主干重跑长句听感仍接近原自动音色。[官方短音频提示](https://github.com/k2-fsa/OmniVoice/blob/master/docs/tips.md)也提到 1–2 秒的无参考生成可能不稳定。不能由两句推断所有输入，更不能靠改种子保证生产质量。
3. 固定参考用同一条合成旁白的原始 48 kHz 版本及转写。短句和长句各一轮预热后一轮诊断，含参考编码，RTF 分别约 3.39 和 3.60。长句融合注意力计数从 896 变为 0，主机等待从 33 增至 947。应优先检查带参考的上下文长度和 [SDPA 的 256 键限制](../../candle-core/src/vulkan_backend/shaders/attention.rs)。没有默认切换音色、重采样输出或使用均衡增强。

## 复现

按[上一轮说明](OMNI-SYNC.md)配置权重、MoltenVK、外置构建目录和固定参考。在 Candle 根目录以新的隔离副本构建一次，可同时选择两种设备。下面的 `work` 是空的实验工作目录，`TTS_VOX_REF_F32` 为上一轮的 16 kHz 单声道 f32le。正式测速前清除额外调试和 OmniVoice 条件。

```bash
python3 tools/metal-tts/prepare.py "$work/new" --vulkan
cargo build --offline --release --manifest-path "$work/new/probe/Cargo.toml" --features vulkan
bin="${CARGO_TARGET_DIR:-$work/new/probe/target}/release/metal-tts"
unset CANDLE_VULKAN_TRACE_WAITS CANDLE_VULKAN_DEBUG TTS_OMNI_SEED TTS_OMNI_INSTRUCT TTS_OMNI_REF_WAV TTS_OMNI_REF_TEXT
export TTS_VOX_REF_TEXT="清晨，阳光穿过窗帘。街道渐渐热闹起来，新的一天开始了。"
export TTS_VOX_SEED=7330414270409262323 OMNIVOICE_STAGE_TIME=1
echo "98c5bf32d47e040969fd142b34728856d5dff0761d5eb646a1d48b0cdc083bb2  $TTS_VOX_REF_F32" | shasum -a 256 -c - || exit 1
args=(--binaries "$bin" "$bin" --devices metal vulkan --weights "$OMNI_DIR" "$QWEN_DIR" "$VOX_DIR")
TTS_TEXT="你好，欢迎使用织声。" \
  python3 tools/metal-tts/compare.py "$work/short" "${args[@]}" --runs 3
TTS_TEXT="雨停了，孩子们跑出教室，去操场上看彩虹。远处的山坡上，几只白鸟正迎着晚霞慢慢飞过。" \
  python3 tools/metal-tts/compare.py "$work/long" "${args[@]}" --runs 2
export TTS_DEVICE=vulkan TTS_TEXT="你好，欢迎使用织声。"
TTS_OMNI_INSTRUCT="女，青年，中音调" "$bin" omni "$OMNI_DIR" "$work/design" 1
TTS_OMNI_SEED=73 "$bin" omni "$OMNI_DIR" "$work/seed" 1
TTS_OMNI_REF_WAV="$ANCHOR48" TTS_OMNI_REF_TEXT="$TTS_VOX_REF_TEXT" "$bin" omni "$OMNI_DIR" "$work/ref" 1
CANDLE_VULKAN_TRACE_WAITS=1 "$bin" qwen "$QWEN_DIR" "$work/trace" 1
```

## 验证边界

MoltenVK 的 54 项集成测试、7 项着色器单元测试和 KosmicKrisp 的 19 项硬件回归通过。新增[实机用例](../../candle-core/tests/vulkan_indexing.rs)检查掩码广播、非零起点、特殊值、非末轴归约、F16/BF16 多输入求和、舍入和主机等待计数。Naga 离线编译用例覆盖 2 路及 16 路输入。检查了两套驱动上的测试，性能表只使用 MoltenVK。Clippy 和 rustdoc 以警告为错误通过，改动的 Rust 文件格式检查、补丁重放及生成源码逐文件比对通过。未测试 AMD 独立显卡、CUDA、流式首包或桌面发布构建。
