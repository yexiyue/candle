#!/usr/bin/env bash
set -euo pipefail

: "${VULKAN_SDK:?Export VULKAN_SDK pointing to the Vulkan SDK or loader prefix}"
: "${VK_DRIVER_FILES:?Export VK_DRIVER_FILES pointing to the Vulkan ICD manifest}"
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 WORKDIR [bench|build|run|trace]" >&2
    exit 2
fi
case "${2:-bench}" in
    bench|build|run|trace) mode=${2:-bench} ;;
    *) echo "Expected bench, build, run or trace" >&2; exit 2 ;;
esac
root="$(cd "$(dirname "$0")" && pwd -P)"
mkdir -p "$1"
work="$(cd "$1" && pwd -P)"
mkdir -p "$work/home" "$work/tmp"
export CARGO_HOME="$work/cargo" CARGO_TARGET_DIR="$work/target" TMPDIR="$work/tmp"
export CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=4 RUST_MIN_STACK="${RUST_MIN_STACK:-16777216}"
export WGPU_BACKEND=vulkan CUBECL_THROUGHPUT_PROBE=0
case "$(uname -s)" in
    Darwin) export DYLD_LIBRARY_PATH="$VULKAN_SDK/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" ;;
    Linux) export LD_LIBRARY_PATH="$VULKAN_SDK/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
esac
echo "ICD=$VK_DRIVER_FILES"
cd "$work"
if [[ "$mode" == bench || "$mode" == build ]]; then
    rustc --version
    cargo --version
    cargo build --release --locked -j 4 --manifest-path "$root/Cargo.toml"
fi
bin="$CARGO_TARGET_DIR/release/cu-vulkan-matrix"
if [[ ! -x "$bin" ]]; then
    echo "Missing $bin. Run the build mode first." >&2
    exit 1
fi
if [[ "$mode" == build ]]; then
    echo "$bin"
    exit 0
fi

export HOME="$work/home" XDG_CACHE_HOME="$work/home/.cache"
export MVK_CONFIG_SHOULD_MAXIMIZE_CONCURRENT_COMPILATION=0
cd "$root" # CubeCL reads cubecl.toml here.
if [[ "$mode" != trace ]]; then
    unset MVK_CONFIG_SHADER_DUMP_DIR CUBECL_DEBUG_OPTION
    export CUBECL_DEBUG_LOG=0 MVK_CONFIG_TRACE_VULKAN_CALLS=0
    exec "$bin"
fi

# Diagnostic run only. Count dispatches between submissions on MoltenVK.
trace="$(mktemp -d "$work/trace.XXXXXXXX")"
echo "Diagnostic only. Trace directory $trace"
export MVK_CONFIG_TRACE_VULKAN_CALLS=1 MVK_CONFIG_LOG_LEVEL=3
export MVK_CONFIG_SHADER_DUMP_DIR="$trace" CUBECL_DEBUG_LOG="$trace/cube.log"
"$bin" >"$trace/out" 2>"$trace/vk.log" || {
    tail -n 25 "$trace/out" "$trace/vk.log" >&2
    exit 1
}
grep '^adapter=' "$trace/out"
awk '
    /vkCmdDispatch\(/ {count++}
    /vkQueueSubmit\(/ && count {
        batches++
        if (count != ((batches % 8 == 1) ? 3 : 20)) bad++
        total += count
        count = 0
    }
    END {
        printf "vkCmdDispatch=%d, submissions with dispatches=%d (expected 715, 40)\n", total, batches
        exit (bad || count || total != 715 || batches != 40)
    }
' "$trace/vk.log"
