# Candle 的 Vulkan 路线与 VoxCPM2 清晰度复核

后续[矩阵库、音频解码与双驱动对照](matrix/README.md)使用固定的 VoxCPM2 参考音色。

2026-12-29。Candle 0.11.1 分支 `codex/vulkan-tts`，基线 `02188fcc` 加本地改动。复用[第二轮对照](GPU.md)的 TaleChime 隔离模型副本。另用 TaleChime `c43a48e` 重做准备，VoxCPM 源码与该副本一致。测试机为 Apple M4 Pro 24 GB、macOS 26.6.2、MoltenVK 1.4.2。

## 后端选择

保留 Candle 的张量和模型接口。优先改善设备能力选择、驻留和提交方式，引入外部计算库前先证明它能复用设备资源。macOS 产品优先原生 Metal，Vulkan 用于比较和跨平台验证。Windows 的目标是原生 Radeon，尚无这类机器的性能或音质结论。

### 本地实现查到的限制

1. [设备创建](../../candle-core/src/vulkan_backend/mod.rs)目前启用内存预算和可移植性相关扩展，并未协商原生 shaderFloat16 或协作矩阵功能。当前 MoltenVK 枚举中有 VK_KHR_shader_float16_int8，没有 VK_KHR_cooperative_matrix。扩展名、可用特性和已启用特性要分别核验。[矩阵内核](../../candle-core/src/vulkan_backend/tiled_gemm.comp)将半精度打包存储，解包后按 K 顺序用单精度计算。它能减少访存，但仍有进一步利用设备矩阵指令的空间。
2. [队列和栅栏](../../candle-core/src/vulkan_backend/shaders.rs)会合并多个调度，flush_locked 在提交后持锁等同一个栅栏。预算触发的提交也会让 CPU 等待。应先记录提交原因、等待时长和读回字节数。优先把不需要读回的批次改成有限数量的在途提交，每批独立管理描述符、命令缓冲和延迟回收。真正依赖主机结果时再等。不能直接删除同步或内存屏障。
3. [常规缓冲区](../../candle-core/src/vulkan_backend/mod.rs)偏好 CPU 可见且一致的内存。[权重路径](../../candle-core/src/vulkan_backend/qgpu.rs)已有设备本地镜像，但部分打包 GEMV 和分块 GEMM 仅在 unified 分支命中。该判断还会受首选内存类型和环境变量影响。独显的 CPU 可见显存不保证与 Apple 统一内存有同等访问成本。应按实际内存类型记录算子命中，比较常驻显存和暂存上传，尤其要测 ReBAR 开关两种情况。
4. [回退逻辑](../../candle-core/src/vulkan_backend/shaders.rs)会把某些着色器编译失败转为主机计算。之前的常量除零构造无穷大已触发过这个问题，现已修复。硬件回归需验证数值和真实调度，记录回退原因，避免仅凭最终能出声判定 GPU 覆盖。

[Khronos 的 Apple 平台说明](https://www.khronos.org/blog/from-portability-to-conformance-a-new-chapter-for-layered-vulkan-on-apple)已将 Apple Silicon、macOS 26 及以上的推荐 Vulkan 实现转向 KosmicKrisp。[MoltenVK 项目](https://github.com/KhronosGroup/MoltenVK)转为社区维护。现有数据仍描述原先的 MoltenVK 环境。KosmicKrisp 需要独立对照，不能假定切换驱动就能提速。

### 社区实现及复用成本

| 项目与源码 | 能复用什么 | 接入判断 |
| --- | --- | --- |
| [ggml Vulkan](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/ggml-vulkan.cpp) 与[着色器生成器](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp) | 量化矩阵向量乘、矩阵乘、Flash Attention，按设备和形状选择普通或协作矩阵实现 | 首选研究对象。适合 VoxCPM2 的 Q8_0 和 OmniVoice 的 F16 投影。必须核对量化块布局、偏移、累加精度和绑定协议，不能只替换一个 shader 文件 |
| [ncnn 一维卷积](https://github.com/Tencent/ncnn/blob/master/src/layer/vulkan/convolution1d_vulkan.cpp) 和[一维逐通道卷积](https://github.com/Tencent/ncnn/blob/master/src/layer/vulkan/convolutiondepthwise1d_vulkan.cpp) | 一维逐通道和分组卷积的 pack4、预打包权重和管线选择 | 最适合参考音频解码。优先在载入时重排静态权重，测量短流式块的布局转换成本，保留历史样本、膨胀和尾部语义 |
| [CubeK](https://github.com/tracel-ai/cubek) 与 [CubeCL](https://github.com/tracel-ai/cubecl) | Rust 写成的矩阵、卷积、注意力和归约算子。Vulkan 使用 wgpu 运行时与 SPIR-V | 最值得试的现成 Rust 算子库。先做一个独立连续子图，证明能共享设备、缓冲区和同步。若要逐层经主机搬运，保留当前 ash 路径 |
| [ExecuTorch 算子表](https://docs.pytorch.org/executorch/stable/backends/vulkan/vulkan-op-support.html) 和[后端说明](https://docs.pytorch.org/executorch/stable/backends-vulkan.html) | GLSL 算子库、线性层、量化线性层和子图委派 | 可参考算子分区和权重预处理。整套接入需要导出图和新的运行时，现有 Candle 调用无法直接套用 |
| [IREE Vulkan](https://iree.dev/guides/deployment-configurations/gpu-vulkan/) | 面向目标设备编译模型子图 | 适合比较形状稳定的局部网络，需要额外编译及运行时集成 |
| [Kompute](https://github.com/KomputeProject/kompute) 与 [VkFFT](https://github.com/DTolm/VkFFT) | 前者调度自备着色器，后者提供傅里叶变换 | 与目前的矩阵、注意力和神经声码器优先需求不匹配 |

现有 [Candle 社区移植来源](../../VULKAN.md#移植依据)仍保留。上表是接口和源码调研，没有链接这些第三方后端或复用其新增代码，也没有可比的第三方跑分。

### 建议先做的实机验证

- 在支持和不支持协作矩阵的 Radeon 设备上，记录驱动、子组宽度、特性、内存类型、回退次数、等待时间与峰值显存。保留普通计算着色器作为对照。
- 使用实际维度。OmniVoice 以 126 行、K=1024、N=6144 和 8200，以及 K=3072、N=1024 开始。Qwen3-TTS 覆盖 1 行解码和 2 行预填充。VoxCPM2 覆盖 Q8_0 向量乘、小矩阵和带历史的一维卷积。
- 先验证数值和布局，再计入权重打包、跨运行时传输、同步、完整 PCM 和流式首段延迟。音质单独用以下对照，性能仍用旧基准，避免改变句长后混算提速。

## VoxCPM2 吐字复核

复现文本为“你好，欢迎使用织声。”。2B Q8_0 主干、F16 声学 GGUF，CPU 声学计算 F32，GPU F16，10 步、CFG 2.0、温度 1.0、最多 200 帧。所有对照自然到达 Eos，保留原始电平。表内均为生成音频秒数。

| 输入 | CPU | Metal | Vulkan | 试听 |
| --- | ---: | ---: | ---: | --- |
| 无参考，模型种子 42 | 2.24 | 2.24 | 2.24 | 三者均偏尖、有童声感，短句咬字不够清晰 |
| 无参考，模型种子 7330414270409262323 | 2.56 | 2.56 | 2.56 | 声线转为较成熟的女声，吐字改善 |
| 固定音频，有对应原文，模型种子 42 | 2.56 | 2.56 | 2.40 | 三者均转为较清楚的男声 |
| 固定音频，有对应原文，派生种子 | 2.40 | 2.72 | 2.72 | 男声旁白，发音清楚，节奏仍有差异 |
| 固定音频，无原文，模型种子 42 | 未测 | 2.40 | 2.40 | 男声，起音和有原文时略有不同 |
| 固定音频，有对应原文，模型种子 42，长句 | 5.76 | 5.76 | 5.76 | 三者均能听清两句内容 |

长句为“你好，欢迎使用织声。今天我们一起来听一段有趣的故事。”。旧设置的 Metal、Vulkan 分别逐字节复现上轮原始 PCM，CPU 也能听到同类问题。只换种子或只加参考都能改变声线。这支持无参考短句的采样结果是本例的主要影响因素，无法排除其他语句或设备的数值误差。响度、时长和波形相似度均不能代替字音验收。未做盲听、转写错误率或长章节测试。

桌面端默认旁白使用固定文案生成参考，TaleChime 的 SeedPolicy::Pinned(42).resolve(0, 0) 在本次构建得到 7330414270409262323。这里直接记录实际传给模型的种子。固定位数值不代表其他调用序号、重试或版本。参考由 Metal 生成一次，经 FFmpeg 从 48 kHz 重采样为单声道 16 kHz，所有设备读取同一份 PCM。复用了文案和种子，未跑桌面端安装、缓存或完整的音频处理。未使用私人录音。参考音频搭配对应文本是续写，只提供音频则为独立参考模式，见 [VoxCPM 官方接口](https://github.com/OpenBMB/VoxCPM/blob/main/src/voxcpm/core.py)。

新增的[测试入口](src/vox_quality.rs)默认保持旧条件。参考编码在计时前完成。新入口复测有原文、派生种子的 2.72 秒短句，Metal 两次热跑 RTF 为 0.611、0.605，Vulkan 为 0.972、0.943。这只是不同条件下的功能复核，不纳入原性能表。

### 复现命令

先按 [GPU 实测](GPU.md#复现)准备带 Metal 和 Vulkan 的探针并设置 bin 和 VOX_DIR。需要 FFmpeg 生成参考。旧条件、只换种子、只加参考和两者都用分别输出到新目录。

```sh
set -eu
out="$(mktemp -d)"
unset TTS_VOX_SEED TTS_VOX_REF_F32 TTS_VOX_REF_TEXT
seed=7330414270409262323
line='清晨，阳光穿过窗帘。街道渐渐热闹起来，新的一天开始了。'
export TTS_TEXT='你好，欢迎使用织声。'
TTS_DEVICE=metal TTS_TEXT="$line" TTS_VOX_SEED="$seed" "$bin" vox "$VOX_DIR" "$out/anchor" 0
ffmpeg -loglevel error -f f32le -ar 48000 -ac 1 -i "$out/anchor/0.f32" -ar 16000 -ac 1 -f f32le "$out/anchor16.f32"
for dev in cpu metal vulkan; do
    export TTS_DEVICE="$dev"
    "$bin" vox "$VOX_DIR" "$out/$dev-old" 0
    TTS_VOX_SEED="$seed" "$bin" vox "$VOX_DIR" "$out/$dev-seed" 0
    TTS_VOX_REF_F32="$out/anchor16.f32" TTS_VOX_REF_TEXT="$line" "$bin" vox "$VOX_DIR" "$out/$dev-ref" 0
    TTS_VOX_REF_F32="$out/anchor16.f32" TTS_VOX_REF_TEXT="$line" TTS_VOX_SEED="$seed" "$bin" vox "$VOX_DIR" "$out/$dev-both" 2
done
```
