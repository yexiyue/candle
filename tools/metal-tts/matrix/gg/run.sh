#!/bin/bash
set -euo pipefail
: "${VULKAN_SDK:?Set VULKAN_SDK to a macOS Vulkan SDK}"
: "${VK_DRIVER_FILES:?Set VK_DRIVER_FILES to one Vulkan ICD manifest}"
case "${1:-}" in
    ""|--run-only) ;;
    *) echo "usage: $0 [--run-only]" >&2; exit 2 ;;
esac
S=$(cd "$(dirname "$0")" && pwd -P)
if [[ ${1:-} == --run-only ]]; then
    : "${GGML_BENCH_DIR:?Use the same GGML_BENCH_DIR as the build}"
fi
G=${GGML_BENCH_DIR:-$(mktemp -d)}
echo "GGML_BENCH_DIR=$G"
mkdir -p "$G/tmp"
cd "$G"
G=$PWD
export TMPDIR="$G/tmp" DYLD_LIBRARY_PATH="$VULKAN_SDK/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export CLANG_MODULE_CACHE_PATH="$G/tmp/modules" XDG_CACHE_HOME="$G/tmp/cache"
rev=1b7fc2e968acd728a254926a97e673ce375e0942
sha=4779bec027f8999f8809b0b5e9ffef6f9828e732edf3f3dc9e175db6a55a237a
inc="${VULKAN_INCLUDE_DIR:-$VULKAN_SDK/include}"
if [[ ${1:-} != --run-only ]]; then
    if [[ ! -d upstream/.git ]]; then git init -q upstream; fi
    if ! git -C upstream cat-file -e "$rev^{commit}" 2>/dev/null; then
        git -C upstream fetch --depth=1 https://github.com/ggml-org/ggml.git "$rev"
    fi
    if [[ ! -f shaderc.tar.gz ]]; then
        curl -fLsS --retry 3 -H 'Authorization: Bearer QQ==' "https://ghcr.io/v2/homebrew/core/shaderc/blobs/sha256:$sha" -o shaderc.tar.gz.part
        mv shaderc.tar.gz.part shaderc.tar.gz
    fi
    echo "$sha  shaderc.tar.gz" | shasum -a 256 -c -
    tar xzf shaderc.tar.gz
    if [[ ! -f spirv.tar.gz ]]; then
        curl -fLsS --retry 3 https://codeload.github.com/KhronosGroup/SPIRV-Headers/tar.gz/04fd3caa1e8267e4d95c806cad901181728e1006 -o spirv.tar.gz.part
        mv spirv.tar.gz.part spirv.tar.gz
    fi
    echo '392f4801409aad9c4f1b77745f179952fd6264e4c8bd0fc1bc45dfa6807bf6d0  spirv.tar.gz' | shasum -a 256 -c -
    mkdir -p spirv
    tar xzf spirv.tar.gz --strip-components=1 -C spirv
    # Build a private snapshot with a CMake-only overlay for the prebuilt shader compiler.
    if [[ ! -f src/.rev ]] || [[ $(cat src/.rev) != "$rev" ]]; then
        mkdir -p src
        git -C upstream archive "$rev" | tar -xf - -C src
        echo "$rev" > src/.rev
    fi
    cat > src/src/ggml-vulkan/cmake/shaderc.cmake <<'CMAKE'
include(ExternalProject)
function(ggml_vk_add_shaderc)
    add_library(ggml-vulkan::shaderc STATIC IMPORTED)
    set_target_properties(ggml-vulkan::shaderc PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${SC_ROOT}/include;${CMAKE_SOURCE_DIR}/../spirv/include"
        IMPORTED_LOCATION "${SC_ROOT}/lib/libshaderc_combined.a")
endfunction()
CMAKE
    cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
        -DGGML_VULKAN=ON -DGGML_CPU=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF \
        -DGGML_ACCELERATE=OFF -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF \
        -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DGGML_VULKAN_CHECK_RESULTS=OFF \
        -DVulkan_INCLUDE_DIR="$inc" -DVulkan_LIBRARY="$VULKAN_SDK/lib/libvulkan.dylib" \
        -DSC_ROOT="$G/shaderc/2026.5"
    cmake --build build --target ggml --parallel 4
    clang++ -std=c++17 -O3 -DNDEBUG -ffp-contract=off -I src/include -I src/src \
        -I src/src/ggml-vulkan -I build/src/ggml-vulkan -I "$inc" -I spirv/include \
        "$S/bench.cpp" build/src/libggml.a build/src/ggml-vulkan/libggml-vulkan.a \
        build/src/libggml-base.a shaderc/2026.5/lib/libshaderc_combined.a \
        -L"$VULKAN_SDK/lib" -lvulkan -o "$G/bench"
fi
unset GGML_VK_DISABLE_ASYNC GGML_VK_SERIALIZE_SUBMISSIONS GGML_VK_KEEPALIVE GGML_VK_PERF_LOGGER
echo "ggml 1.3.0 $rev shaderc 2026.5 loader=$VULKAN_SDK ICD=$VK_DRIVER_FILES"
exec "$G/bench"
