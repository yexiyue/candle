#![cfg(feature = "vulkan")]
use candle_core::{vulkan_backend::shaders, DType, Device, Result, Tensor};

// Use dyadic values so the reference and the shader see identical inputs for all three dtypes.
fn values(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 7 % 19) as f32 - 9.) / 16.).collect()
}

#[test]
#[ignore = "requires a Vulkan device"]
fn tts_convolutions_dispatch_and_match_reference() -> Result<()> {
    let dev = Device::new_vulkan(0)?;
    shaders::set_native_override(Some(true));
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        for transpose in [false, true] {
            // Batch, groups, input/output channels per group, length, kernel, stride,
            // padding, dilation, output padding. Includes depthwise and odd packed tails.
            for (batch, g, ci, co, len, k, s, p, d, op) in [
                (1, 1, 3, 5, 17, 3, 1, 1, 1, 0),
                (1, 1, 8, 32, 37, 3, 1, 0, 2, 0),
                (1, 1, 16, 64, 17, 6, 3, 0, 1, 0),
                (2, 2, 3, 2, 13, 4, 2, 2, 2, 1),
                (1, 5, 1, 1, 23, 5, 1, 4, 2, 0),
                (1, 1, 32, 16, 129, 8, 4, 2, 1, 0),
            ] {
                let ni = g * ci;
                let no = g * co;
                let (a, b) = if transpose { (ni, co) } else { (no, ci) };
                // Nonzero offsets and nontrivial strides for both operands.
                let x =
                    Tensor::from_vec(values(batch * (len + 1) * ni), (batch, len + 1, ni), &dev)?
                        .to_dtype(dtype)?
                        .narrow(1, 1, len)?
                        .transpose(1, 2)?;
                let w = Tensor::from_vec(values(a * (k + 1) * b), (a, k + 1, b), &dev)?
                    .to_dtype(dtype)?
                    .narrow(1, 1, k)?
                    .transpose(1, 2)?;
                let xv = x
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .to_vec3::<f32>()?;
                let wv = w
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .to_vec3::<f32>()?;
                let width = if transpose {
                    (len - 1) * s + d * (k - 1) + op + 1 - 2 * p
                } else {
                    (len + 2 * p - d * (k - 1) - 1) / s + 1
                };
                let mut expected = vec![0f32; batch * no * width];
                // Independent scatter formulation for transpose, vs the shader's gather.
                for (n, input) in xv.iter().enumerate() {
                    for oc in 0..no {
                        for ic in 0..ci {
                            let ch = oc / co * ci + ic;
                            for t in 0..if transpose { len } else { width } {
                                let filter = if transpose {
                                    &wv[ch][oc % co]
                                } else {
                                    &wv[oc][ic]
                                };
                                for (tap, &weight) in filter.iter().enumerate() {
                                    let Some(j) = (t * s + tap * d).checked_sub(p) else {
                                        continue;
                                    };
                                    let (src, dst) = if transpose { (t, j) } else { (j, t) };
                                    if src < len && dst < width {
                                        expected[(n * no + oc) * width + dst] +=
                                            input[ch][src] * weight;
                                    }
                                }
                            }
                        }
                    }
                }
                let before = shaders::native_exec_count();
                let y = if transpose {
                    x.conv_transpose1d(&w, p, op, s, d, g)?
                } else {
                    x.conv1d(&w, p, s, d, g)?
                };
                dev.synchronize()?;
                assert_eq!(shaders::native_exec_count() - before, 1);
                assert_eq!(y.dims(), &[batch, no, width]);
                assert_eq!(y.dtype(), dtype);
                let actual = y
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let expected = Tensor::from_vec(expected, batch * no * width, &Device::Cpu)?
                    .to_dtype(dtype)?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?;
                assert_eq!(
                    actual, expected,
                    "dtype={dtype:?} transpose={transpose} groups={g}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn short_half_matmul_survives_cpu_fallback() -> Result<()> {
    // Short projections can miss every device threshold. With Accelerate enabled
    // the CPU refuses half GEMM, so the fallback must restore F16 after FP32.
    let dev = Device::new_vulkan(0)?;
    let x = Tensor::from_vec(values(2 * 3 * 8), (2, 3, 8), &dev)?.to_dtype(DType::F16)?;
    let w = Tensor::from_vec(values(2 * 5 * 8), (2, 5, 8), &dev)?
        .to_dtype(DType::F16)?
        .transpose(1, 2)?;
    let host = |t: &Tensor| t.to_device(&Device::Cpu)?.to_dtype(DType::F32);
    let expected = host(&x)?.matmul(&host(&w)?)?;
    dev.synchronize()?;
    let y = x.matmul(&w)?;
    assert_eq!(y.dtype(), DType::F16);
    assert_eq!(host(&y)?.to_vec3::<f32>()?, expected.to_vec3::<f32>()?);
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn short_speech_projection_uses_nonzero_weight_tile() -> Result<()> {
    // VoxCPM2 LocDiT. M=22 exercises short FP16 or the generic 64-row tile.
    // A local GLSL declaration used to shadow the weight vector in this tile.
    let dev = Device::new_vulkan(0)?;
    let (k, n) = (1024, 2048);
    for (m, dt) in [
        (22, DType::F16),
        (33, DType::F16),
        (22, DType::BF16),
        (22, DType::F32),
    ] {
        let x = Tensor::ones((m, k), DType::F32, &dev)?
            .contiguous()?
            .to_dtype(dt)?;
        let w = Tensor::ones((n, k), DType::F32, &dev)?
            .contiguous()?
            .to_dtype(dt)?
            .t()?;
        dev.synchronize()?;
        let before = shaders::native_exec_count();
        let y = x.matmul(&w)?;
        dev.synchronize()?;
        assert!(
            shaders::native_exec_count() > before,
            "no GPU dispatch for {dt:?}"
        );
        if m == 22 && dt == DType::F16 && dev.as_vulkan_device()?.host_shared_memory() {
            // The four K stripes share one workgroup.
            assert_eq!(shaders::native_exec_count() - before, 1);
        }
        assert_eq!(y.dtype(), dt);
        let values = y
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(values.len(), m * n);
        assert!(
            values.iter().all(|&v| v == k as f32),
            "{dt:?} tile failed, first result {}",
            values[0]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn short_half_projections_keep_partial_sums_on_device() -> Result<()> {
    let dev = Device::new_vulkan(0)?;
    if !dev.as_vulkan_device()?.host_shared_memory() {
        return Ok(());
    }
    // Exercise uneven K partitions, nonzero offsets and dyadic values with cancellation.
    for (m, k, n) in [
        (1, 2048, 256),
        (4, 1024, 256),
        // Non-zero offsets with ragged rows, ragged columns and a partial
        // final output vector group on the 32x32 packed tile.
        (33, 512, 260),
        (126, 1024, 8200),
        (65, 512, 256),
        (256, 512, 256),
        (257, 512, 260),
        (498, 1024, 1024),
        (512, 512, 256),
        (5, 1024, 256),
        (22, 1040, 256),
        (22, 1024, 1024),
        (17, 512, 4096),
        (17, 1024, 1024),
    ] {
        let make = |rows| {
            Tensor::from_vec(values((rows + 1) * k), (rows + 1, k), &dev)?
                .to_dtype(DType::F16)?
                .narrow(0, 1, rows)
        };
        let x = make(m)?;
        let w = make(n)?;
        dev.synchronize()?;
        let before = (shaders::submit_count(), shaders::native_exec_count());
        let y = x.matmul(&w.t()?)?;
        assert_eq!(shaders::submit_count(), before.0);
        assert_eq!(
            shaders::native_exec_count() - before.1,
            if m == 17 && n < 4096 { 2 } else { 1 }
        );
        let out = y
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        let data = values((m.max(n) + 1) * k);
        for (row, col) in [(0, 0), (1.min(m - 1), 3), (m / 2, n / 2), (m - 1, n - 1)] {
            let dot: f32 = (0..k)
                .map(|i| data[(row + 1) * k + i] * data[(col + 1) * k + i])
                .sum();
            assert_eq!(out[row][col], half::f16::from_f32(dot).to_f32());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn fused_gate_matches_two_independent_projections() -> Result<()> {
    use half::f16;
    let dev = Device::new_vulkan(0)?;
    if !dev.as_vulkan_device()?.host_shared_memory() {
        return Ok(());
    }
    let round = |x| f16::from_f32(x).to_f32();
    let (n, k) = (256, 512);
    for (b, t) in [(1, 5), (2, 11), (2, 12)] {
        let make = |rows, seed| {
            let values: Vec<f32> = (0..(rows + 1) * k)
                .map(|i: usize| ((i * seed + i / 23) % 31) as f32 / 64. - 0.25)
                .collect();
            let v = Tensor::from_vec(values.clone(), (rows + 1, k), &dev)?
                .to_dtype(DType::F16)?
                .narrow(0, 1, rows)?;
            Ok::<_, candle_core::Error>((v, values))
        };
        let (x, xx) = make(b * t, 7)?;
        let (g, gg) = make(n, 11)?;
        let (u, uu) = make(n, 17)?;
        let x = x.reshape((b, t, k))?;
        dev.synchronize()?;
        let before = (shaders::native_exec_count(), shaders::submit_count());
        let y = shaders::try_swiglu_projection(&x, &g, &u)?.expect("fused");
        assert_eq!(y.dims(), [b, t, n]);
        assert_eq!(shaders::native_exec_count() - before.0, 1);
        assert_eq!(shaders::submit_count(), before.1);
        let out = y
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for r in 0..b * t {
            for c in [0, 1, 13, n - 1] {
                let dot = |w: &[f32]| {
                    round(
                        (0..k)
                            .map(|j| xx[(r + 1) * k + j] * w[(c + 1) * k + j])
                            .sum(),
                    )
                };
                let gate = dot(&gg);
                let expected = round(round(gate / (1. + (-gate).exp())) * dot(&uu));
                assert!((expected - out[r * n + c]).abs() < 0.002, "({r},{c})");
            }
        }
        assert!(shaders::try_swiglu_projection(&x, &g, &u.t()?)?.is_none());
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn codec_history_and_pointwise_match_scalar() -> Result<()> {
    let dev = Device::new_vulkan(0)?;
    let (b, c, len, oc) = (2, 8, 32, 12);
    for dilation in [1, 3, 9] {
        let history = 6 * dilation;
        let width = history + len;
        let input = values(b * c * width + 1);
        let filter = values(c * 7 + 1);
        let point = values(oc * c);
        let make = |v: &[f32]| Tensor::from_slice(v, v.len(), &dev)?.to_dtype(DType::F16);
        let x = make(&input)?
            .narrow(0, 1, b * c * width)?
            .reshape((b, c, width))?;
        let w = make(&filter)?.narrow(0, 1, c * 7)?.reshape((c, 1, 7))?;
        let p = make(&point)?.reshape((oc, c, 1))?;
        dev.synchronize()?;
        let before = (shaders::native_exec_count(), shaders::submit_count());
        let y = x.conv1d(&w, 0, 1, dilation, c)?.conv1d(&p, 0, 1, 1, 1)?;
        assert_eq!(shaders::native_exec_count() - before.0, 2);
        assert_eq!(shaders::submit_count(), before.1);
        let out = y
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .to_vec3::<f32>()?;
        for (batch, row) in out.iter().enumerate() {
            for (o, samples) in row.iter().enumerate() {
                for (t, &v) in samples.iter().enumerate() {
                    let mut sum = 0.;
                    for ic in 0..c {
                        let s = (0..7)
                            .map(|j| {
                                input[1 + (batch * c + ic) * width + t + j * dilation]
                                    * filter[1 + ic * 7 + j]
                            })
                            .sum();
                        sum += half::f16::from_f32(s).to_f32() * point[o * c + ic];
                    }
                    assert_eq!(v, half::f16::from_f32(sum).to_f32());
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn codec_snake_and_wide_projection() -> Result<()> {
    let dev = Device::new_vulkan(0)?;
    if !dev.as_vulkan_device()?.host_shared_memory() {
        return Ok(());
    }
    shaders::set_native_override(Some(true));
    shaders::set_native_thresholds(Some(0), Some(0));
    let x = Tensor::from_vec(values(2 * 4 * 32), (2, 4, 32), &dev)?.to_dtype(DType::F16)?;
    let alpha = Tensor::from_vec(vec![12f32, 0., -0.5, 2., 0.25], (1, 5, 1), &dev)?
        .to_dtype(DType::F16)?
        .narrow(1, 1, 4)?;
    let y = shaders::try_snake(&x, &alpha)?.expect("supported NCT shape");
    let out = y
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    for (i, v) in values(out.len()).into_iter().enumerate() {
        let a = [0., -0.5, 2., 0.25][(i / 32) % 4];
        let expected = v + (a * v).sin().powi(2) / (a + 1e-9);
        assert!((out[i] - expected).abs() < 0.001);
    }
    assert!(shaders::try_snake(&x.narrow(2, 0, 31)?, &alpha)?.is_none());
    let (k, n) = (512, 4096);
    let input = values(4 * k);
    let w = values(k * n);
    let x = Tensor::from_slice(&input, (4, k), &dev)?.to_dtype(DType::F16)?;
    let weight = Tensor::from_slice(&w, (k, n), &dev)?.to_dtype(DType::F16)?;
    dev.synchronize()?;
    let before = shaders::native_exec_count();
    let z = x.matmul(&weight)?;
    assert_eq!(shaders::native_exec_count() - before, 1);
    let out = z
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .to_vec2::<f32>()?;
    for (r, row) in out.iter().enumerate() {
        for col in [0, 2, 13, 257, n - 1] {
            let sum = (0..k).map(|j| input[r * k + j] * w[j * n + col]).sum();
            assert_eq!(row[col], half::f16::from_f32(sum).to_f32());
        }
    }
    shaders::set_native_thresholds(None, None);
    shaders::set_native_override(None);
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn packed_rotary_matches_separate_halves() -> Result<()> {
    let dev = Device::new_vulkan(0)?;
    if !dev.as_vulkan_device()?.host_shared_memory() {
        return Ok(());
    }
    let (b, t) = (2, 11);
    let make = |h| {
        Tensor::from_vec(values(b * t * h * 128), (b, t, h, 128), &dev)?
            .to_dtype(DType::F16)?
            .transpose(1, 2)
    };
    let q = make(16)?;
    let k = make(2)?;
    let table = Tensor::from_vec(values((t + 1) * 128), (t + 1, 128), &dev)?;
    let cos = table.narrow(0, 0, t)?;
    let sin = table.narrow(0, 1, t)?;
    dev.synchronize()?;
    let before = shaders::native_exec_count();
    let (oq, ok) = shaders::try_rotary_qk(&q, &k, &cos, &sin)?.expect("supported projections");
    assert_eq!(shaders::native_exec_count() - before, 1);
    let cpu = |x: &Tensor| x.to_device(&Device::Cpu)?.to_dtype(DType::F32);
    for (x, y) in [(&q, oq), (&k, ok)] {
        let f = cpu(x)?;
        let swapped = Tensor::cat(&[f.narrow(3, 64, 64)?, f.narrow(3, 0, 64)?], 3)?;
        let expected = (f.broadcast_mul(&cpu(&cos)?)? + swapped.broadcast_mul(&cpu(&sin)?)?)?;
        assert_eq!(
            cpu(&y)?.flatten_all()?.to_vec1::<f32>()?,
            expected.flatten_all()?.to_vec1::<f32>()?
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn packed_depthwise_handles_offsets_dilation_and_partial_workgroups() -> Result<()> {
    let dev = Device::new_vulkan(0)?;
    let (batch, channels) = (2, 5);
    for (len, offset) in [(4, 0), (68, 2), (68, 1), (66, 0), (65, 0)] {
        for dilation in [1, 2, 3, 9] {
            let width = len + 6 * dilation;
            let input = values(offset + batch * channels * width);
            let filter = values(1 + channels * 7);
            let make = |v: &[f32]| Tensor::from_slice(v, v.len(), &dev)?.to_dtype(DType::F16);
            let x = make(&input)?
                .narrow(0, offset, input.len() - offset)?
                .reshape((batch, channels, width))?;
            let w = make(&filter)?
                .narrow(0, 1, channels * 7)?
                .reshape((channels, 1, 7))?;
            dev.synchronize()?;
            let before = (shaders::native_exec_count(), shaders::submit_count());
            let y = x.conv1d(&w, 0, 1, dilation, channels)?;
            assert_eq!(shaders::native_exec_count() - before.0, 1);
            assert_eq!(shaders::submit_count(), before.1);
            let actual = y
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(actual.len(), batch * channels * len);
            for (i, value) in actual.into_iter().enumerate() {
                let ch = i / len;
                let expected = (0..7)
                    .map(|j| {
                        input[offset + ch * width + i % len + j * dilation]
                            * filter[1 + ch % channels * 7 + j]
                    })
                    .sum();
                assert_eq!(value, half::f16::from_f32(expected).to_f32());
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn dense_codec_tiles_preserve_padding_and_channel_order() -> Result<()> {
    let dev = Device::new_vulkan(0)?;
    let (batch, cin, cout) = (2, 5, 12);
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        for (len, taps, pad, d) in [
            (12, 1, 0, 1),
            (68, 7, 3, 1),
            (20, 7, 9, 3),
            (8, 7, 27, 9),
            (16, 7, 0, 9),
            (16, 4, 1, 2),
        ] {
            let width = len + (taps - 1) * d - 2 * pad;
            let input = values(1 + batch * cin * width);
            let weights = values(1 + cout * cin * taps);
            let make = |v: &[f32]| {
                Tensor::from_slice(v, v.len(), &dev)?
                    .to_dtype(dtype)?
                    .narrow(0, 1, v.len() - 1)
            };
            let x = make(&input)?.reshape((batch, cin, width))?;
            let w = make(&weights)?.reshape((cout, cin, taps))?;
            dev.synchronize()?;
            let before = (shaders::native_exec_count(), shaders::submit_count());
            let y = x.conv1d(&w, pad, 1, d, 1)?;
            assert_eq!(shaders::native_exec_count() - before.0, 1);
            assert_eq!(shaders::submit_count(), before.1);
            let actual = y
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .to_vec3::<f32>()?;
            for (n, row) in actual.iter().enumerate() {
                for (o, channel) in row.iter().enumerate() {
                    assert_eq!(channel.len(), len);
                    for (t, &v) in channel.iter().enumerate() {
                        let mut sum = 0.;
                        for j in 0..taps {
                            if let Some(pos) = (t + j * d).checked_sub(pad).filter(|&p| p < width) {
                                for i in 0..cin {
                                    sum += input[1 + (n * cin + i) * width + pos]
                                        * weights[1 + (o * cin + i) * taps + j];
                                }
                            }
                        }
                        let expected = match dtype {
                            DType::F16 => half::f16::from_f32(sum).to_f32(),
                            DType::BF16 => half::bf16::from_f32(sum).to_f32(),
                            _ => sum,
                        };
                        assert_eq!(v, expected, "{dtype:?} {n} {o} {t}");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn packed_history_matches_half_pairs_on_fractional_inputs() -> Result<()> {
    // Unlike the dyadic fixtures, these inputs expose changes to accumulation
    // rounding before the final F16 store. The odd offset forces the pair path.
    let device = Device::new_vulkan(0)?;
    let (channels, len) = (512, 192);
    let make = |n: usize, scale: f32| {
        let mut data = Vec::with_capacity(n + 1);
        data.push(0.);
        data.extend((0..n).map(|i| ((i * 7 + i / 127) as f32 * scale).sin() * 0.037));
        Tensor::from_slice(&data, n + 1, &device)?
            .to_dtype(DType::F16)?
            .narrow(0, 1, n)
    };
    let w = make(channels * 7, 0.31)?.reshape((channels, 1, 7))?;
    for d in [1, 3, 9] {
        let width = len + 6 * d;
        let x = make(channels * width, 0.021)?.reshape((1, channels, width))?;
        let aligned = Tensor::cat(
            &[
                x.narrow(1, 0, channels / 2)?,
                x.narrow(1, channels / 2, channels / 2)?,
            ],
            1,
        )?;
        assert_eq!(x.layout().start_offset(), 1);
        assert_eq!(aligned.layout().start_offset(), 0);
        let run = |input: &Tensor| {
            input
                .conv1d(&w, 0, 1, d, channels)?
                .flatten_all()?
                .to_device(&Device::Cpu)?
                .to_vec1::<half::f16>()
        };
        let pairs = run(&x)?;
        let packed = run(&aligned)?;
        assert_eq!(pairs.len(), packed.len());
        for (index, (a, b)) in pairs.iter().zip(packed).enumerate() {
            assert_eq!(*a, b, "dilation={d} index={index}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn packed_speech_products_reuse_offset_weights() -> Result<()> {
    let dev = Device::new_vulkan(0)?;
    shaders::set_native_override(None);
    // Exercise vector, split-K, tiled and partial tiles. Nonzero offsets
    // must still address the original allocation after mirroring.
    for (dtype, m, k, n) in [
        (DType::F16, 1, 512, 256),
        (DType::F16, 4, 512, 256),
        (DType::F16, 22, 512, 256),
        (DType::F16, 65, 512, 260),
        // Cooperative projection, including an incomplete last subgroup tile.
        (DType::F16, 22, 512, 2048),
        (DType::F16, 33, 512, 256),
        (DType::F16, 64, 512, 256),
        (DType::BF16, 1, 512, 256),
        (DType::BF16, 4, 512, 256),
    ] {
        let make = |rows| {
            Tensor::from_vec(values((rows + 1) * k), (rows + 1, k), &dev)?
                .to_dtype(dtype)?
                .narrow(0, 1, rows)
        };
        let x = make(m)?;
        let w = make(n)?.t()?;
        let host = |t: &Tensor| t.to_device(&Device::Cpu)?.to_dtype(DType::F32);
        let expected = host(&x)?.matmul(&host(&w)?)?.to_dtype(dtype)?;
        let expected = expected.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        for _ in 0..2 {
            let actual = x.matmul(&w)?;
            assert_eq!(actual.dtype(), dtype);
            assert_eq!(host(&actual)?.to_vec2::<f32>()?, expected, "rows={m}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn batch_one_audio_conv_matches_forced_shader() -> Result<()> {
    let dev = Device::new_vulkan(0)?;
    let x = Tensor::from_vec(values(32 * 37), (1, 32, 37), &dev)?;
    let w = Tensor::from_vec(values(32 * 32 * 7), (32, 32, 7), &dev)?;
    let run = || -> Result<_> {
        Ok((
            x.conv1d(&w, 3, 1, 1, 1)?.to_vec3::<f32>()?,
            x.conv_transpose1d(&w, 3, 1, 2, 1, 1)?.to_vec3::<f32>()?,
        ))
    };
    shaders::set_native_override(Some(true));
    let reference = run();
    shaders::set_native_override(None);
    assert_eq!(run()?, reference?);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA Vulkan device"]
fn large_projection_outputs_survive_scratch_reuse() -> Result<()> {
    use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
    use candle_core::Module;

    let dev = Device::new_vulkan(0)?;
    let vk = dev.as_vulkan_device()?;
    if vk.host_shared_memory() || !vk.name().starts_with("NVIDIA") {
        return Ok(());
    }
    shaders::set_native_override(None);
    let (k, n) = (1024, 512);
    let cpu = &Device::Cpu;
    let w = Tensor::from_vec(values(n * k), (n, k), cpu)?;
    let dense = w.to_device(&dev)?.t()?;
    let weights = QTensor::quantize_onto(&w, GgmlDType::Q8_0, &dev)?;
    let deq = weights.dequantize(&dev)?.to_device(cpu)?.t()?;
    let quant = QMatMul::from_qtensor(weights)?;
    let mut held = vec![];
    for m in [65, 129, 64] {
        let x = Tensor::from_vec(values((m + 1) * k), (m + 1, k), cpu)?.narrow(0, 1, m)?;
        let gpu = x.to_device(&dev)?;
        held.push((quant.forward(&gpu)?, x.matmul(&deq)?));
        held.push((gpu.matmul(&dense)?, x.matmul(&w.t()?)?));
    }
    for (actual, expected) in held {
        let err = (actual.to_device(cpu)? - expected)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(err < 0.001, "max error {err}");
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA Vulkan device, run also with CANDLE_VULKAN_REPLAY=1"]
fn q8_repeated_dispatch_reads_current_input_and_weights() -> Result<()> {
    use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
    use candle_core::Module;

    let dev = Device::new_vulkan(0)?;
    let vk = dev.as_vulkan_device()?;
    if vk.host_shared_memory() || !vk.name().starts_with("NVIDIA") {
        return Ok(());
    }
    shaders::set_native_override(None);
    let (n, k) = (512, 1024);
    let cpu = &Device::Cpu;
    // Retire and recreate weights. A reused handle must never select
    // commands recorded against a previous allocation.
    for offset in 0..3 {
        let w = Tensor::from_vec(values(n * k + offset)[offset..].to_vec(), (n, k), cpu)?;
        let weights = QTensor::quantize_onto(&w, GgmlDType::Q8_0, &dev)?;
        let deq = weights.dequantize(&dev)?.to_device(cpu)?.t()?;
        let op = QMatMul::from_qtensor(weights)?;
        let mut held = vec![];
        for i in 0..8 {
            let x = Tensor::from_vec(values(k + i)[i..].to_vec(), (1, k), cpu)?;
            held.push((op.forward(&x.to_device(&dev)?)?, x.matmul(&deq)?));
            if i == 3 {
                dev.synchronize()?;
            }
        }
        for (got, want) in held {
            let err = (got.to_device(cpu)? - want)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(err < 0.001, "max error {err}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device and CANDLE_VULKAN_NATIVE=1"]
fn portable_speech_reductions_and_broadcast_mask() -> candle_core::Result<()> {
    use candle_core::{vulkan_backend::shaders, DType, Device, Tensor};
    let gpu = Device::new_vulkan(0)?;
    let data = (0..2 * 8 * 32 * 1024)
        .map(|i| ((i * 17 % 53) as f32 - 26.) / 37.)
        .collect::<Vec<f32>>();
    for dt in [DType::BF16, DType::F16] {
        let run = |dev: &Device| -> candle_core::Result<Vec<f32>> {
            let x = Tensor::from_slice(&data, (2, 8, 32, 1024), &Device::Cpu)?
                .to_dtype(dt)?
                .to_device(dev)?;
            let sum = x.sum(1)?;
            let mask = Tensor::from_vec((0..65).map(|i| (i % 3) as u8).collect(), 65, dev)?
                .narrow(0, 1, 64)?
                .reshape((2, 32, 1))?
                .broadcast_as((2, 32, 1024))?;
            let other = Tensor::ones((2, 32, 1024), dt, dev)?;
            mask.where_cond(&sum, &other)?
                .flatten_all()?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()
        };
        let expected = run(&Device::Cpu)?;
        let before = shaders::native_exec_count();
        for (i, (actual, reference)) in run(&gpu)?.iter().zip(&expected).enumerate() {
            assert_eq!(actual, reference, "{dt:?} at {i}");
        }
        assert!(shaders::native_exec_count() >= before + 2);
    }
    let input = (0..65536)
        .map(|i| (i % 33) as f32 * 0.5 - 8.)
        .collect::<Vec<_>>();
    let x = Tensor::from_slice(&input, input.len(), &gpu)?;
    let y = shaders::try_round_even(&x)?.expect("round-even dispatch");
    assert_eq!(
        y.to_vec1::<f32>()?,
        input
            .iter()
            .map(|x| x.round_ties_even())
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn portable_audio_tiles_tails_and_ties() -> Result<()> {
    let dev = Device::new_vulkan(0)?;
    let (m, n, k) = (513, 128, 64);
    let input = Tensor::from_vec(values(m * k), (m, k), &Device::Cpu)?;
    let rhs = Tensor::from_vec(values(k * n), (k, n), &Device::Cpu)?;
    let expected = input.matmul(&rhs)?.flatten_all()?.to_vec1::<f32>()?;
    let input = input.to_dtype(DType::F16)?.to_device(&dev)?;
    let rhs = rhs.to_dtype(DType::F16)?.to_device(&dev)?;
    let out = input.matmul(&rhs)?;
    for (i, (a, b)) in out
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .zip(expected)
        .enumerate()
    {
        assert_eq!(a, b, "projection {i}");
    }
    for (left, right) in [(5, 955), (3, 7)] {
        let cat = |device: &Device| -> Result<Tensor> {
            let make = |width| {
                Tensor::from_vec(values(256 * width), (256, width), &Device::Cpu)?
                    .to_dtype(DType::F16)?
                    .to_device(device)
            };
            Tensor::cat(&[make(left)?, make(right)?], 1)
        };
        let expected = cat(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let actual = cat(&dev)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (i, (a, b)) in actual.into_iter().zip(expected).enumerate() {
            assert_eq!(a, b, "copy {i}");
        }
    }
    // Updating a single odd-width region must not zero either neighbour.
    let dst = Tensor::ones((3, 10), DType::F16, &dev)?;
    let patch = Tensor::zeros((3, 5), DType::F16, &dev)?;
    dst.slice_set(&patch, 1, 3)?;
    assert_eq!(
        dst.to_dtype(DType::F32)?.to_vec2::<f32>()?,
        vec![vec![1., 1., 1., 0., 0., 0., 0., 0., 1., 1.]; 3]
    );
    // A tie at rank 50 is safe when the nucleus ends earlier. Splitting
    // the tied group itself must still request the CPU reference policy.
    for (peak, expected) in [(12.0, 0u32), (0.0, 3072u32)] {
        let mut data = vec![-50f32; 3072];
        data[..60].fill(0.);
        data[0] = peak;
        let logits = Tensor::from_vec(data, (1, 3072), &dev)?;
        let _pending = input.matmul(&rhs)?;
        if let Some(id) = shaders::try_sample50(&logits, 1., 0.83, 0.2)? {
            assert_eq!(id.to_vec1::<u32>()?, vec![expected]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn f16_pack_matches_rne_across_normal_and_subnormal_boundaries() -> Result<()> {
    // Bracket both midpoint parities and the carry into the next exponent.
    let mut data = Vec::new();
    for bits in [
        0u16, 1, 0x03ff, 0x0400, 0x3801, 0x3bff, 0x3c00, 0x3c01, 0x7bfe,
    ] {
        let lo = half::f16::from_bits(bits).to_f32();
        let hi = half::f16::from_bits(bits + 1).to_f32();
        let mid = ((lo + hi) * 0.5).to_bits();
        for word in [mid - 1, mid, mid + 1] {
            let v = f32::from_bits(word);
            data.extend([v, -v]);
        }
    }
    data.extend([0., -0., 65519., 65520., f32::INFINITY, f32::NEG_INFINITY]);
    // A standalone cast below 4096 elements uses the host policy.
    let data = data.repeat(4096usize.div_ceil(data.len()));
    let gpu = Device::new_vulkan(0)?;
    let x = Tensor::from_slice(&data, data.len(), &gpu)?;
    let before = shaders::native_exec_count();
    let y = x.to_dtype(DType::F16)?.to_vec1::<half::f16>()?;
    assert!(shaders::native_exec_count() > before);
    for (v, h) in data.into_iter().zip(y) {
        assert_eq!(h.to_bits(), half::f16::from_f32(v).to_bits(), "{v:e}");
    }
    Ok(())
}
