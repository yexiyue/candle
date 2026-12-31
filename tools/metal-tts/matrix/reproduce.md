## 复测步骤

在 Candle 根目录执行。使用 Rust 和 macOS Vulkan SDK，先按[模型准备说明](../README.md)准备权重，设置 `VOX_DIR`、`OMNI_DIR`、`QWEN_DIR` 和 `VULKAN_SDK`。Vulkan loader 本次使用 1.4.363.0。将 `MVK_ICD` 和 `KK_ICD` 分别设为两个驱动清单的绝对路径。每个进程只指定一个清单。

本次使用 MoltenVK 1.4.2 和 [Mesa KosmicKrisp](https://www.lunarg.com/kosmickrisp-achieves-vulkan-1-4-conformance-on-apple-silicon/)。后者取自 Homebrew Mesa 26.3.3_1 的 arm64_tahoe bottle，SHA-256 为 `1f76f50e8d3b36bb8bedec5ce37403bc992283561fc4a2e939e7c32924acd65b`。本机在临时目录中解析其动态库依赖，重定位、临时签名后用独立清单加载。已安装 Mesa 时，直接选择其 `share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json` 即可。避免同时选择两个驱动。

```bash
export VK_DRIVER_FILES="$MVK_ICD" RUST_MIN_STACK=16777216
work="$(mktemp -d)"
tool="$PWD/tools/metal-tts"
python3 "$tool/prepare.py" "$work/candidate" --vulkan
probe="$work/candidate/probe"
mkdir -p "$probe/src/bin"
cp "$tool/matrix/candle.rs" "$probe/src/bin/candle.rs"
cargo build --manifest-path "$probe/Cargo.toml" --release --features vulkan --bins --target-dir "$work/build"
bin="$work/build/release/metal-tts"
"$work/build/release/candle"
"$tool/matrix/cu/run.sh" "$work/cube"
GGML_BENCH_DIR="$work/ggml" "$tool/matrix/gg/run.sh"
```

独立基准的复跑和跟踪见 [CubeK](cu/README.md)、[ggml](gg/README.md)。Candle 可加 `--codec-only` 跳过矩阵测试。重复测试请保留各进程输出。比较卷积改动时，先用修改前的相同探针构建可执行文件并另存到 `BASELINE_BIN`，保持模型、权重和编译选项一致。

### 固定旁白

沿用[清晰度复核](../VULKAN-REVIEW.md)的同一份合成旁白。将 `TTS_VOX_REF_F32` 设为该 7.04 秒、16 kHz、单声道小端 F32 文件的路径。所有模型读同一句话，仅 VoxCPM2 消费参考相关变量。请保留原始浮点文件，试听版 WAV 经过 16 位量化。

```bash
export TTS_TEXT="你好，欢迎使用织声。"
export TTS_VOX_REF_TEXT="清晨，阳光穿过窗帘。街道渐渐热闹起来，新的一天开始了。"
export TTS_VOX_SEED=7330414270409262323
echo "98c5bf32d47e040969fd142b34728856d5dff0761d5eb646a1d48b0cdc083bb2  $TTS_VOX_REF_F32" | shasum -a 256 -c - || exit 1
python3 "$tool/compare.py" "$work/ab" --binaries "$BASELINE_BIN" "$bin" \
  --devices vulkan vulkan --weights "$OMNI_DIR" "$QWEN_DIR" "$VOX_DIR" --runs 3
VK_DRIVER_FILES="$KK_ICD" python3 "$tool/compare.py" "$work/drivers" --binaries "$bin" "$bin" \
  --devices vulkan metal --weights "$OMNI_DIR" "$QWEN_DIR" "$VOX_DIR" --runs 3
```

检查每次 Vox 日志中的 `conditioning=continuation`、种子和 `Eos`。单模型复跑可用 `TTS_DEVICE=vulkan "$bin" vox "$VOX_DIR" "$work/vox" 3`，输出目录须不存在。切换驱动后重新加载进程，保持预热和正式计时分开。
