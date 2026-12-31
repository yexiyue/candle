#include <metal_stdlib>
using namespace metal;

// [B,C,T], parameters stored as C frequencies followed by C inverse magnitudes.
// Compute in float even when activations are half precision.
template<typename T>
kernel void snake(constant size_t &n, constant size_t *p,
                  device const T *x, device const float *params,
                  device T *out, uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const size_t c = (i / p[0]) % p[1];
    const float value = float(x[i]);
    const float s = sin(value * params[c]);
    out[i] = T(value + s * s * params[c + p[1]]);
}

// Two adjacent projections along the last dimension. Keep the SiLU rounding.
template<typename T>
kernel void gated(constant size_t &n, constant size_t *p,
                  device const T *gate, device const T *up,
                  device T *out, uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const size_t j = (i / p[0]) * p[1] + (i % p[0]);
    const T v = gate[j];
    volatile T act = T(v / (1 + exp(-v)));
    out[i] = act * up[j + p[0]];
}

// Valid depthwise cross-correlation. Each channel has its own K coefficients.
template<typename T>
kernel void depthwise(constant size_t &n, constant size_t *p,
                      device const T *x, device const T *weight,
                      device T *out, uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const size_t row = i / p[0];
    const size_t base = row * p[1] + (i % p[0]) * p[4];
    const size_t w = (row % p[2]) * p[3];
    float sum = 0;
    for (size_t k = 0; k < p[3]; ++k)
        sum += float(x[base + k * p[5]]) * float(weight[w + k]);
    out[i] = T(sum);
}

// Split-half rotation. Keep each product at the activation precision, as
// in the unfused multiply/subtract graph used for autoregressive decoding.
template<typename T>
kernel void rotate_split(constant size_t &n, constant size_t *p,
                         device const T *x, device const float *table,
                         device T *out, uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const size_t half_dim = p[0] / 2;
    const bool upper = i % p[0] >= half_dim;
    const size_t base = (i / p[0] % p[1]) * p[0] + i % half_dim;
    volatile T c = T(table[base]);
    volatile T s = T(table[base + half_dim]);
    const size_t other = upper ? i - half_dim : i + half_dim;
    volatile T a = T(x[i] * c);
    volatile T b = T(x[other] * s);
    out[i] = T(upper ? a + b : a - b);
}

#define INSTANTIATE(op, suffix, type) \
    template [[host_name(#op "_" #suffix)]] [[kernel]] decltype(op<type>) op<type>;
#define FUSED(suffix, type) \
    INSTANTIATE(rotate_split, suffix, type) \
    INSTANTIATE(snake, suffix, type) \
    INSTANTIATE(gated, suffix, type) \
    INSTANTIATE(depthwise, suffix, type)
FUSED(f32, float)
FUSED(f16, half)
#if defined(__HAVE_BFLOAT__)
FUSED(bf16, bfloat)
#endif
