#pragma once

// Match unary.cu: F16 uses half arithmetic, BF16 rounds the F32 SiLU once.
template <typename T>
__device__ __forceinline__ T silu(T x) {
    const float f = float(x);
    return T(f / (1.f + expf(-f)));
}

#if defined(__HIPCC__) || __CUDA_ARCH__ >= 530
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
