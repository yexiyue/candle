use candle::{DType, Device, Module, Result, Tensor};
use candle_nn::fused::{Snake, SwiGluProjection};

fn close(y: &Tensor, want: &Tensor, tol: f32) -> Result<()> {
    assert_eq!(y.dims(), want.dims());
    let flat = |v: &Tensor| v.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>();
    for (i, (a, b)) in flat(y)?.into_iter().zip(flat(want)?).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1. + b.abs()),
            "element {i}: {a} vs {b}"
        );
    }
    Ok(())
}

fn compare(device: &Device, dtype: DType, tol: f32) -> Result<()> {
    let data = |len: usize| {
        Tensor::from_vec(
            (0..len)
                .map(|i| ((i * 19 % 37) as f32 - 18.) / 19.)
                .collect::<Vec<_>>(),
            len,
            &Device::Cpu,
        )?
        .to_dtype(dtype)?
        .to_dtype(DType::F32)
    };
    let gpu = |x: &Tensor| x.to_device(device)?.to_dtype(dtype);
    let input = data(2 * 3 * 31 + 4)?
        .narrow(0, 4, 2 * 3 * 31)?
        .reshape((2, 3, 31))?;
    let x = gpu(&input)?;
    let a = Tensor::new(&[0.5f32, 1., 2.], &Device::Cpu)?;
    let b = Tensor::new(&[2f32, 0.5, 1.], &Device::Cpu)?;
    for beta in [false, true] {
        let alpha = if beta { a.exp()? } else { a.clone() };
        let mag = if beta { b.exp()? } else { a.clone() };
        let wave = input
            .broadcast_mul(&alpha.reshape((1, 3, 1))?)?
            .sin()?
            .sqr()?;
        let expected = (&input + wave.broadcast_div(&mag.reshape((1, 3, 1))?)?)?;
        let act = if beta {
            Snake::from_logs(&gpu(&a)?, &gpu(&b)?)?
        } else {
            Snake::new(&gpu(&a)?)?
        };
        close(&act.forward(&x)?, &expected, tol)?;
        close(
            &act.forward(&x.transpose(0, 2)?)?,
            &expected.transpose(0, 2)?,
            tol,
        )?;
    }
    let gate = data(7 * 31)?.reshape((7, 31))?;
    let up = data(7 * 31 + 1)?.narrow(0, 1, 7 * 31)?.reshape((7, 31))?;
    let ff = SwiGluProjection::new(&gpu(&gate)?, &gpu(&up)?)?;
    let rows = input.reshape((6, 31))?;
    let expected = (rows.matmul(&gate.t()?)?.silu()? * rows.matmul(&up.t()?)?)?;
    close(&ff.forward(&x)?, &expected.reshape((2, 3, 7))?, tol * 4.)?;
    let z = data(4 * 14)?.reshape((4, 14))?;
    let packed = gpu(&z)?.narrow(0, 1, 3)?;
    close(
        &candle_nn::ops::swiglu(&packed)?,
        &candle_nn::ops::swiglu(&z.narrow(0, 1, 3)?)?,
        tol,
    )?;
    Ok(())
}

#[test]
fn reference_and_validation() -> Result<()> {
    let x = Tensor::ones((2, 3, 4), DType::F32, &Device::Cpu)?;
    assert!(Snake::new(&x)?.forward(&x).is_err());
    assert!(SwiGluProjection::new(&x, &x).is_err());
    compare(&Device::Cpu, DType::F32, 1e-5)
}

#[cfg(feature = "metal")]
#[test]
fn metal_matches_f32() -> Result<()> {
    check_gpu(Device::new_metal(0)?)
}

#[cfg(any(feature = "metal", feature = "cuda", feature = "vulkan"))]
fn check_gpu(dev: Device) -> Result<()> {
    for (dtype, tol) in [
        (DType::F32, 1e-5),
        (DType::F16, 0.002),
        (DType::BF16, 0.015),
    ] {
        compare(&dev, dtype, tol)?;
        for (k, stride, dilation) in [(7, 1, 3), (3, 2, 1), (1, 3, 1)] {
            let src = (Tensor::arange(0u32, 192, &Device::Cpu)?.to_dtype(DType::F32)? / 128.)?;
            let taps =
                (Tensor::arange(0u32, 3 * k + 2, &Device::Cpu)?.to_dtype(DType::F32)? / 32.)?;
            let run = |device: &Device, dt| {
                let x = src
                    .to_device(device)?
                    .to_dtype(dt)?
                    .narrow(0, 4, 186)?
                    .reshape((2, 3, 31))?;
                let w = taps
                    .to_device(device)?
                    .to_dtype(dt)?
                    .narrow(0, 2, 3 * k as usize)?
                    .reshape((3, 1, k as usize))?;
                x.conv1d(&w, 0, stride, dilation, 3)
            };
            close(&run(&dev, dtype)?, &run(&Device::Cpu, DType::F32)?, tol)?;
        }
    }
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn causal_attention_bounds_last_tile() -> Result<()> {
    let device = Device::new_metal(0)?;
    // A masked extra block can still poison the product through 0 * NaN.
    // Keep the sentinel inside the allocation so even a regression is deterministic.
    for dtype in [DType::F16, DType::F32] {
        for (queries, keys) in [(9, 9), (16, 16), (17, 32), (33, 33), (35, 48), (38, 51)] {
            let q = Tensor::zeros((1, 4, queries, 128), dtype, &device)?;
            let k = Tensor::zeros((1, 2, keys, 128), dtype, &device)?;
            let values: Vec<_> = (0..2)
                .flat_map(|h| {
                    (0..keys + 32).flat_map(move |i| {
                        let v = if i < keys {
                            (i + h * 10) as f32
                        } else {
                            f32::NAN
                        };
                        std::iter::repeat_n(v, 128)
                    })
                })
                .collect();
            let v = Tensor::from_vec(values, (1, 2, keys + 32, 128), &device)?
                .to_dtype(dtype)?
                .narrow(2, 0, keys)?;
            let y = candle_nn::ops::sdpa(&q, &k, &v, None, true, 0.125, 1.)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for (idx, v) in y.into_iter().enumerate() {
                let row = idx / 128;
                let last = keys - queries + row % queries;
                let mean = (row / queries / 2 * 10) as f32 + last as f32 * 0.5;
                assert!(
                    (v - mean).abs() < 0.04,
                    "{dtype:?} {queries}/{keys}, row {row}: {v} vs {mean}"
                );
            }
        }
    }
    Ok(())
}

fn rotary(device: &Device, dtype: DType) -> Result<()> {
    let angles =
        (Tensor::arange(0u32, 48, device)?.to_dtype(DType::F32)? / 13.)?.reshape((6, 8))?;
    let (c, s) = (angles.cos()?, angles.sin()?);
    let table = candle_nn::fused::RotaryTable::new(&c, &s)?;
    let x = (Tensor::arange(0u32, 384, device)?.to_dtype(DType::F32)? / 167.)?
        .reshape((2, 3, 4, 16))?
        .to_dtype(dtype)?;
    // Compute a host oracle with an explicit rounding point after every
    // product. Host half arithmetic may truncate or contract operations.
    let round = |t: Tensor| t.to_dtype(dtype)?.to_dtype(DType::F32);
    let c = round(c.narrow(0, 2, 4)?.to_device(&Device::Cpu)?)?;
    let s = round(s.narrow(0, 2, 4)?.to_device(&Device::Cpu)?)?;
    let input = x.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
    let left = input.narrow(3, 0, 8)?;
    let right = input.narrow(3, 8, 8)?;
    let expected = round(Tensor::cat(
        &[
            (round(left.broadcast_mul(&c)?)? - round(right.broadcast_mul(&s)?)?)?,
            (round(right.broadcast_mul(&c)?)? + round(left.broadcast_mul(&s)?)?)?,
        ],
        3,
    )?)?;
    close(
        &table.apply(&x, 2)?,
        &expected,
        if dtype == DType::F32 { 3e-7 } else { 0. },
    )?;
    assert!(table.apply(&x, 3).is_err());
    assert!(table.apply(&x, usize::MAX).is_err());
    Ok(())
}

#[test]
fn rotary_product_rounding() -> Result<()> {
    rotary(&Device::Cpu, DType::F32)?;
    #[cfg(feature = "metal")]
    {
        let dev = Device::new_metal(0)?;
        for dt in [DType::F32, DType::BF16, DType::F16] {
            rotary(&dev, dt)?;
        }
    }
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn swiglu_preserves_activation_rounding() -> Result<()> {
    let dev = Device::new_metal(0)?;
    let values = (0..65536)
        .map(|i| ((i * 451 % 65537) as f32 - 32768.) / 4000.)
        .collect::<Vec<_>>();
    let x = Tensor::from_vec(values, (8, 8192), &dev)?;
    for dt in [DType::F16, DType::BF16, DType::F32] {
        let x = x.to_dtype(dt)?;
        let gate = x.narrow(1, 0, 4096)?.contiguous()?;
        let up = x.narrow(1, 4096, 4096)?.contiguous()?;
        close(&candle_nn::ops::swiglu(&x)?, &(gate.silu()? * up)?, 0.)?;
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "vulkan"))]
fn check_short_attention(dev: Device) -> Result<()> {
    for dt in [DType::F32, DType::F16, DType::BF16] {
        rotary(&dev, dt)?;
        let q = Tensor::zeros((1, 4, 2, 32), dt, &dev)?;
        let k = Tensor::zeros((1, 2, 3, 32), dt, &dev)?;
        let v = Tensor::from_slice(&[1f32, 2., 4., 8., 16., 32.], (1, 2, 3, 1), &dev)?
            .to_dtype(dt)?
            .expand((1, 2, 3, 32))?
            .contiguous()?;
        // A sliced, broadcast mask. The last key is hidden by causality on
        // the first row, and the second row is completely masked.
        let neg = f32::NEG_INFINITY;
        let m = Tensor::from_slice(&[99f32, neg, 0., 0., neg, neg, neg], 7, &dev)?
            .to_dtype(dt)?
            .narrow(0, 1, 6)?
            .reshape((1, 1, 2, 3))?
            .expand((1, 4, 2, 3))?;
        let y = candle_nn::ops::sdpa(&q, &k, &v, Some(&m), true, 0.25, 1.)?;
        let want = Tensor::from_slice(
            &[2f32, 0., 2., 0., 16., 0., 16., 0.],
            (1, 4, 2, 1),
            &Device::Cpu,
        )?
        .expand((1, 4, 2, 32))?;
        close(&y, &want, 0.)?;
        assert!(candle_nn::ops::sdpa(&q, &k, &v, Some(&q), false, 1., 1.).is_err());
    }
    check_gpu(dev)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA GPU with BF16 support"]
fn cuda_fused_inference() -> Result<()> {
    check_short_attention(Device::new_cuda(0)?)
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn vulkan_fused_inference() -> Result<()> {
    use candle::vulkan_backend::shaders;
    let dev = Device::new_vulkan(0)?;
    check_short_attention(dev.clone())?;
    for dt in [DType::F32, DType::F16, DType::BF16] {
        let x = Tensor::ones((1, 1, 3, 14), dt, &dev)?;
        let freq = Tensor::ones(3, dt, &dev)?;
        let op = Snake::new(&freq)?;
        let table = Tensor::ones((3, 7), dt, &dev)?;
        let rope = candle_nn::fused::RotaryTable::new(&table, &table)?;
        dev.synchronize()?;
        let before = (shaders::native_exec_count(), shaders::submit_count());
        let _ = candle_nn::ops::swiglu(&x)?;
        let _ = op.forward(&x.squeeze(0)?)?;
        let _ = rope.apply(&x, 0)?;
        assert_eq!(shaders::native_exec_count() - before.0, 3);
        assert_eq!(shaders::submit_count(), before.1);
    }
    Ok(())
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn packed_projection_and_sequence_first_rope() -> Result<()> {
    use candle::vulkan_backend::shaders;
    let dev = Device::new_vulkan(0)?;
    for dtype in [DType::F16, DType::BF16] {
        let make = |n: usize| {
            Tensor::from_vec(
                (0..n)
                    .map(|i| ((i * 17 % 31) as f32 - 15.) / 32.)
                    .collect::<Vec<_>>(),
                n,
                &Device::Cpu,
            )
        };
        let x = make(4 * 512)?.reshape((4, 512))?;
        let w = make(256 * 512)?.reshape((256, 512))?;
        let expected = x.matmul(&w.t()?)?.to_dtype(dtype)?;
        let gpu = |x: &Tensor| x.to_device(&dev)?.to_dtype(dtype);
        let (x, w) = (gpu(&x)?, gpu(&w)?);
        dev.synchronize()?;
        let before = shaders::native_exec_count();
        let out = x.matmul(&w.t()?)?;
        if dev.as_vulkan_device()?.host_shared_memory() {
            assert_eq!(shaders::native_exec_count() - before, 1);
        }
        close(&out, &expected, 0.)?;
        let x = make(2 * 5 * 4 * 32)?.reshape((2, 5, 4, 32))?;
        let c = make(6 * 16)?.reshape((6, 16))?.narrow(0, 1, 5)?;
        let s = make(5 * 16)?.reshape((5, 16))?;
        let expected = candle_nn::rotary_emb::rope_thd(&x, &c, &s)?.to_dtype(dtype)?;
        let (x, c, s) = (gpu(&x)?, gpu(&c)?, gpu(&s)?);
        dev.synchronize()?;
        let before = shaders::native_exec_count();
        let out = candle_nn::rotary_emb::rope_thd(&x, &c, &s)?;
        assert_eq!(shaders::native_exec_count() - before, 1);
        close(&out, &expected, 0.)?;
    }
    Ok(())
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn packed_qk_matches_promoted_rotation() -> Result<()> {
    use candle::vulkan_backend::shaders;
    let dev = Device::new_vulkan(0)?;
    let make = |n| {
        let values = (0..n)
            .map(|i| ((i * 17 % 31) as f32 - 15.) / 32.)
            .collect::<Vec<_>>();
        Tensor::from_vec(values, n, &Device::Cpu)
    };
    let c = make(7 * 64)?.reshape((7, 64))?;
    let s = make(7 * 64 + 1)?.narrow(0, 1, 7 * 64)?.reshape((7, 64))?;
    let host = candle_nn::fused::RotaryTable::new(&c, &s)?;
    let table = candle_nn::fused::RotaryTable::new(&c.to_device(&dev)?, &s.to_device(&dev)?)?;
    let view = |heads| {
        make(2 * 5 * heads * 128)?
            .reshape((2, 5, heads, 128))?
            .transpose(1, 2)
    };
    let (q, k) = (view(8)?, view(2)?);
    let gpu = |x: &Tensor| {
        x.transpose(1, 2)?
            .to_device(&dev)?
            .to_dtype(DType::F16)?
            .transpose(1, 2)
    };
    let (gq, gk) = (gpu(&q)?, gpu(&k)?);
    dev.synchronize()?;
    let before = shaders::native_exec_count();
    let (y, z) = table.apply_qk_f32(&gq, &gk, 2)?;
    if dev.as_vulkan_device()?.native_kernels_enabled() {
        assert_eq!(shaders::native_exec_count() - before, 1);
    }
    close(&y, &host.apply(&q, 2)?, 0.)?;
    close(&z, &host.apply(&k, 2)?, 0.)?;
    assert!(table.apply_qk_f32(&gq, &gk, 3).is_err());
    Ok(())
}

#[test]
fn large_cpu_snake_preserves_batch_channels_and_strided_views() -> Result<()> {
    let cpu = &Device::Cpu;
    let x = (Tensor::arange(0f32, 36000., cpu)? * 0.0001)?
        .reshape((2, 6000, 3))?
        .transpose(1, 2)?;
    let a = Tensor::new(&[0.5f32, 1., 2.], cpu)?;
    let b = Tensor::new(&[1.0f32, 0.3, 0.1], cpu)?;
    let op = Snake::from_logs(&a, &b)?;
    let expected = Tensor::cat(
        &[
            op.forward(&x.narrow(0, 0, 1)?)?,
            op.forward(&x.narrow(0, 1, 1)?)?,
        ],
        0,
    )?;
    close(&op.forward(&x)?, &expected, 1e-6)
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device with five storage bindings"]
fn residual_rms_preserves_half_rounding_without_matrix_extensions() -> Result<()> {
    use candle::vulkan_backend::shaders;
    let dev = Device::new_vulkan(0)?;
    for (rows, cols) in [(6, 2048), (512, 128)] {
        let tensor = |seed: usize| {
            Tensor::from_vec(
                (0..rows * cols)
                    .map(|i| ((i * seed % 67) as f32 - 32.) / 37.)
                    .collect::<Vec<_>>(),
                (1, rows, cols),
                &dev,
            )?
            .to_dtype(DType::F16)
        };
        let (x, y) = (tensor(13)?, tensor(7)?);
        let w = Tensor::ones(cols, DType::F16, &dev)?;
        let (sum, h) = shaders::try_residual_norm(&x, &y, &w, 1e-5)?.expect("fused residual");
        let expected = (&x + &y)?;
        let rms = candle_nn::ops::rms_norm(&expected, &w, 1e-5)?;
        let values = |x: Tensor| x.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>();
        assert_eq!(values(sum)?, values(expected)?);
        assert_eq!(values(h)?, values(rms)?);
    }
    Ok(())
}
