#include "cuda_fp16.h"
#include "cuda_bf16.h"
#include <math_constants.h>

// Match unary.cu: F16 uses half arithmetic, BF16 rounds the F32 SiLU once.
template <typename T>
__device__ __forceinline__ T silu(T x) {
    const float f = float(x);
    return T(f / (1.f + expf(-f)));
}

#if __CUDA_ARCH__ >= 530
template <>
__device__ __forceinline__ __half silu(__half x) {
    return x / (__half(1) + hexp(-x));
}
#endif

template <typename T>
__device__ void swiglu(size_t i, const T *x, T *out, size_t width) {
    const size_t j = (i / width) * (2 * width) + i % width;
    const T act = silu(x[j]);
    out[i] = T(float(act) * float(x[j + width]));
}

template <typename T>
__device__ void snake(size_t i, const T *x, const float *params, T *out,
                      size_t time, size_t channels) {
    const size_t c = (i / time) % channels;
    const float f = float(x[i]);
    const float s = sinf(f * params[c]);
    out[i] = T(f + __fmul_rn(s * s, params[c + channels]));
}

// One thread rotates a pair. Round the table and both products before the
// final add/subtract, including F32 where contraction would change the result.
template <typename T>
__device__ void rotate_split(size_t i, const T *x, const float *table, T *out,
                             size_t width, size_t tokens) {
    const size_t j = (i / width) * (2 * width) + i % width;
    const size_t pos = j % (tokens * 2 * width);
    const float c = float(T(table[pos]));
    const float s = float(T(table[pos + width]));
    const float a = float(x[j]), b = float(x[j + width]);
    out[j] = T(float(T(__fmul_rn(a, c))) - float(T(__fmul_rn(b, s))));
    out[j + width] = T(float(T(__fmul_rn(b, c))) + float(T(__fmul_rn(a, s))));
}

template <typename T>
__device__ void depthwise(size_t i, const T *x, const T *w, T *out, size_t width,
                          size_t time, size_t channels, size_t taps,
                          size_t stride, size_t dilation) {
    const size_t row = i / width;
    const size_t base = row * time + (i % width) * stride;
    const size_t filter = (row % channels) * taps;
    float sum = 0.f;
    for (size_t k = 0; k < taps; ++k)
        sum += float(x[base + k * dilation]) * float(w[filter + k]);
    out[i] = T(sum);
}

__device__ __forceinline__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1)
        x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

// One 128-thread block per query. Four warps compute independent key scores,
// then the first warp normalizes the row in shared memory.
template <typename T>
__device__ void sdpa(const T *q, const T *k, const T *v, const float *mask, T *out,
                     size_t queries, size_t groups, unsigned keys, unsigned dim,
                     unsigned vdim, unsigned causal, float scale) {
    __shared__ float scores[256];
    __shared__ float denom;
    const size_t row = blockIdx.x;
    const size_t kv = row / queries / groups * keys;
    const unsigned count = causal ? keys - queries + row % queries + 1 : keys;
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    for (unsigned j = warp; j < count; j += 4) {
        float dot = 0.f;
        for (unsigned d = lane; d < dim; d += 32)
            dot += float(q[row * dim + d]) * float(k[(kv + j) * dim + d]);
        dot = warp_sum(dot);
        if (lane == 0) {
            const float bias = mask ? mask[row * keys + j] : 0.f;
            scores[j] = bias == -CUDART_INF_F ? bias : dot * scale + bias;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float peak = -CUDART_INF_F;
        for (unsigned j = lane; j < count; j += 32)
            peak = fmaxf(peak, scores[j]);
        for (int d = 16; d; d >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
        float sum = 0.f;
        for (unsigned j = lane; j < count; j += 32) {
            // An entirely masked row returns zero.
            const float p = peak == -CUDART_INF_F ? 0.f : expf(scores[j] - peak);
            scores[j] = p;
            sum += p;
        }
        sum = warp_sum(sum);
        if (lane == 0) denom = sum == 0.f ? 1.f : sum;
    }
    __syncthreads();
    if (tid < vdim) {
        float acc = 0.f;
        for (unsigned j = 0; j < count; ++j) {
            const float p = scores[j];
            if (p != 0.f) acc += p * float(v[(kv + j) * vdim + tid]);
        }
        out[row * vdim + tid] = T(acc / denom);
    }
}

#define FUSED(T, SUFFIX) \
extern "C" __global__ void swiglu_##SUFFIX(size_t n, const T *x, T *out, size_t width) { \
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x; \
    if (i < n) swiglu(i, x, out, width); \
} \
extern "C" __global__ void snake_##SUFFIX(size_t n, const T *x, T *out, \
        const float *params, size_t time, size_t channels) { \
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x; \
    if (i < n) snake(i, x, params, out, time, channels); \
} \
extern "C" __global__ void rotate_split_##SUFFIX(size_t n, const T *x, T *out, \
        const float *table, size_t width, size_t tokens) { \
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x; \
    if (i < n) rotate_split(i, x, table, out, width, tokens); \
} \
extern "C" __global__ void depthwise_##SUFFIX(size_t n, const T *x, T *out, \
        const T *w, size_t width, size_t time, size_t channels, size_t taps, \
        size_t stride, size_t dilation) { \
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x; \
    if (i < n) depthwise(i, x, w, out, width, time, channels, taps, stride, dilation); \
} \
extern "C" __global__ void sdpa_##SUFFIX(const T *q, const T *k, const T *v, \
        const float *mask, T *out, size_t queries, size_t groups, unsigned keys, \
        unsigned dim, unsigned vdim, unsigned causal, float scale) { \
    sdpa(q, k, v, mask, out, queries, groups, keys, dim, vdim, causal, scale); \
}

FUSED(float, f32)
#if __CUDA_ARCH__ >= 530
FUSED(__half, f16)
#endif
FUSED(__nv_bfloat16, bf16)
