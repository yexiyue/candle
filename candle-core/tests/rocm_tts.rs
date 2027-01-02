//! Device-only acceptance checks, no weights or network required.
#![cfg(feature = "rocm")]
use candle_core::{
    rocm_backend::{counters, fused},
    DType, Device, Result, Tensor,
};
fn device() -> Result<Device> {
    let ordinal = std::env::var("TALECHIME_ROCM_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .map_err(candle_core::Error::wrap)?;
    Device::new_rocm(ordinal)
}

#[test]
#[ignore = "requires ROCm hardware"]
fn codebook_penalty_and_sampling() -> Result<()> {
    let d = device()?;
    let mut codes = Vec::new();
    for v in [256f32, 1., -256.].into_iter().chain([0.; 13]) {
        codes.push(Tensor::from_vec(vec![v; 257], (1, 257), &d)?.to_dtype(DType::BF16)?);
    }
    let x = Tensor::new(&[[2f32, -2., 3., 0.]], &d)?;
    let mask = Tensor::new(&[[1f32, 1., 0., 1.]], &d)?;
    let logits = Tensor::from_vec(
        (0..3072).map(|i| -(i as f32)).collect::<Vec<_>>(),
        (1, 3072),
        &d,
    )?;
    let before = counters();
    let sum = fused::sum_tensors(&codes)?.expect("sum");
    let scaled = fused::masked_sign_scale(&x, &mask, 0.5, 2.)?.expect("scale");
    let token = fused::sample50(&logits, 1., 0.95, 0.85)?.expect("sample");
    assert_eq!(counters().download, before.download);
    assert_eq!(token.to_vec1::<u32>()?, [1]);
    assert_eq!(counters().download - before.download, 4);
    assert_eq!(
        sum.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
        vec![1.; 257]
    );
    assert_eq!(scaled.to_vec2::<f32>()?, [[1., -4., 3., 0.]]);
    Ok(())
}

#[test]
#[ignore = "requires ROCm hardware"]
fn grouped_attention_with_offset_mask() -> Result<()> {
    let d = device()?;
    for ty in [DType::F16, DType::BF16, DType::F32] {
        let q = Tensor::from_vec(vec![1f32, 0., 0., 1.], (1, 2, 1, 2), &d)?.to_dtype(ty)?;
        let k = q.reshape((1, 1, 2, 2))?;
        let v = Tensor::from_vec(vec![1f32, 2., 3., 4.], (1, 1, 2, 2), &d)?.to_dtype(ty)?;
        let mask = Tensor::from_vec(
            vec![99f32, 0., 0., f32::NEG_INFINITY, f32::NEG_INFINITY],
            5,
            &d,
        )?
        .narrow(0, 1, 4)?
        .reshape((1, 2, 1, 2))?;
        let result = fused::sdpa(&q, &k, &v, Some(&mask), false, 1.)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let delta = 2. / (1. + 1f32.exp());
        let tol = match ty {
            DType::F16 => 0.002,
            DType::BF16 => 0.016,
            _ => 0.00001,
        };
        for (&y, expected) in result.iter().zip([1. + delta, 2. + delta, 0., 0.]) {
            assert!((y - expected).abs() < tol, "{ty:?} {y} vs {expected}")
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm hardware"]
fn acoustic_rounding_and_depthwise() -> Result<()> {
    let d = device()?;
    let x = Tensor::new(&[-2.5f32, -1.5, -0.5, 0.5, 1.5, 2.5], &d)?;
    assert_eq!(
        fused::round_even(&x)?.unwrap().to_vec1::<f32>()?,
        [-2., -2., 0., 0., 2., 2.]
    );
    let x = Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6.], (1, 2, 3), &d)?;
    let w = Tensor::from_vec(vec![1f32, 2., 3., 1.], (2, 1, 2), &d)?;
    assert_eq!(
        x.conv1d(&w, 0, 1, 1, 2)?.flatten_all()?.to_vec1::<f32>()?,
        [5., 8., 17., 21.]
    );
    Ok(())
}

#[test]
#[ignore = "requires ROCm hardware"]
fn quantized_single_row_and_prefill() -> Result<()> {
    use candle_core::{
        quantized::{GgmlDType, QMatMul, QTensor},
        Module,
    };
    let d = device()?;
    let w = Tensor::ones((7, 32), DType::F32, &Device::Cpu)?;
    let q = QTensor::quantize_onto(&w, GgmlDType::Q8_0, &d)?;
    let reference = q.dequantize(&Device::Cpu)?.t()?.contiguous()?;
    let layer = QMatMul::from_qtensor(q)?;
    for n in [1, 9, 17] {
        let x = Tensor::ones((n, 32), DType::F32, &d)?;
        let y = layer.forward(&x)?.to_device(&Device::Cpu)?;
        let expected = x.to_device(&Device::Cpu)?.matmul(&reference)?;
        assert!((y - expected)?.abs()?.max_all()?.to_scalar::<f32>()? < 0.001);
    }
    Ok(())
}

fn layout_and_audio(d: &Device) -> Result<Vec<Vec<f32>>> {
    let x =
        Tensor::from_vec((0..24).map(|i| i as f32).collect::<Vec<_>>(), 24, d)?.reshape((4, 6))?;
    let view = x.narrow(1, 1, 4)?.t()?;
    let bias = Tensor::new(&[1f32, -1., 2., -2.], d)?;
    let ids = Tensor::new(&[3u32, 1, 1, 0], d)?;
    let y = view.broadcast_add(&bias)?.index_select(&ids, 0)?;
    let audio = y.reshape((1, 4, 4))?;
    let w = Tensor::from_vec(
        (0..24).map(|i| (i % 5) as f32 - 2.).collect::<Vec<_>>(),
        (4, 2, 3),
        d,
    )?;
    let decoded = audio.conv_transpose1d(&w, 1, 1, 2, 1, 1)?;
    [view.contiguous()?, y.sum(1)?, decoded]
        .iter()
        .map(|t| t.flatten_all()?.to_vec1::<f32>())
        .collect()
}

#[test]
#[ignore = "requires ROCm hardware"]
fn strided_broadcast_indices_reduction_and_audio_reuse() -> Result<()> {
    let d = device()?;
    let expected = layout_and_audio(&Device::Cpu)?;
    // Match the quiescent state at the end of the test even if a previous
    // test retained buffers on the same device.
    d.synchronize()?;
    let before = counters();
    for _ in 0..16 {
        assert_eq!(layout_and_audio(&d)?, expected);
    }
    d.synchronize()?;
    let after = counters();
    assert!(after.hip_dispatch > before.hip_dispatch);
    assert!(after.upload_calls > before.upload_calls);
    assert!(after.download_calls > before.download_calls);
    assert!(after.peak_buffer_bytes > before.live_buffer_bytes);
    assert_eq!(after.free_failures, before.free_failures);
    assert_eq!(after.live_buffer_bytes, before.live_buffer_bytes);
    Ok(())
}

#[test]
#[ignore = "requires ROCm hardware"]
fn exact_size_reuse_drains_on_sync() -> Result<()> {
    let d = device()?;
    let gpu = d.as_rocm_device()?;
    d.synchronize()?;
    let before = counters();
    let enabled = gpu.cached_buffer_bytes().is_some();
    let make = |n: usize| Tensor::from_vec(vec![7u32; n], n, &d);
    drop(make(257)?);
    if enabled {
        assert_eq!(gpu.cached_buffer_bytes(), Some(257 * 4));
    }
    let other = make(256)?;
    if enabled {
        assert_eq!(gpu.cached_buffer_bytes(), Some(257 * 4));
    }
    let same = Tensor::from_vec(vec![9u32; 257], 257, &d)?;
    if enabled {
        assert_eq!(gpu.cached_buffer_bytes(), Some(0));
    }
    assert_eq!(same.to_vec1::<u32>()?, vec![9; 257]);
    assert_eq!(other.to_vec1::<u32>()?, vec![7; 256]);
    drop((same, other));
    gpu.synchronize_all()?;
    assert_eq!(gpu.cached_buffer_bytes().unwrap_or(0), 0);
    assert_eq!(counters().live_buffer_bytes, before.live_buffer_bytes);
    assert_eq!(counters().free_failures, before.free_failures);
    Ok(())
}

#[test]
#[ignore = "requires ROCm hardware"]
fn graph_input_offsets_outputs_cleanup_and_failure() -> Result<()> {
    use candle_core::rocm_backend::RocmReplay;
    let d = device()?;
    let input = Tensor::new(&[0f32, 2., -3., 4.], &d)?.narrow(0, 1, 2)?;
    let op = |x: &[Tensor]| Ok([x[0].sqr()?, x[0].neg()?]);
    op(std::slice::from_ref(&input))?;
    // SAFETY: pure elementwise operations on graph inputs, no external state.
    let failed = unsafe {
        RocmReplay::<1>::record(&[&input], |x| {
            let _ = x[0].sqr()?;
            candle_core::bail!("interrupted capture")
        })
    };
    assert!(failed.is_err());
    let cpu = input.to_device(&Device::Cpu)?;
    // SAFETY: invalid mixed-device inputs must be rejected before capture.
    let mixed =
        unsafe { RocmReplay::<1>::record(&[&input, &cpu], |_| unreachable!("mixed devices")) };
    assert!(mixed.is_err());
    let mut graph = unsafe { RocmReplay::record(&[&input], op)? };
    assert!(graph.launch(&[]).is_err());
    assert!(graph.launch(&[&input.narrow(0, 0, 1)?]).is_err());
    assert!(graph.launch(&[&input.to_dtype(DType::F16)?]).is_err());
    let [a, b] = graph.launch(&[&input])?;
    let other = Tensor::new(&[6f32, -7.], &d)?;
    let [c, e] = graph.launch(&[&other])?;
    drop(graph);
    assert_eq!(a.to_vec1::<f32>()?, [4., 9.]);
    assert_eq!(b.to_vec1::<f32>()?, [-2., 3.]);
    assert_eq!(c.to_vec1::<f32>()?, [36., 49.]);
    assert_eq!(e.to_vec1::<f32>()?, [-6., 7.]);
    Ok(())
}

#[test]
#[ignore = "requires ROCm hardware"]
fn q8_wave_and_separate_swiglu() -> Result<()> {
    use candle_core::{
        quantized::{GgmlDType, QMatMul, QTensor},
        Module,
    };
    let d = device()?;
    for k in [256, 288, 1024] {
        let data = |n| {
            (0..n)
                .map(|i| ((i * 17 % 101) as f32 - 50.) / 128.)
                .collect::<Vec<_>>()
        };
        let w = Tensor::from_vec(data(7 * k), (7, k), &Device::Cpu)?;
        let q = QTensor::quantize_onto(&w, GgmlDType::Q8_0, &d)?;
        let reference = q.dequantize(&Device::Cpu)?.t()?.contiguous()?;
        let layer = QMatMul::from_qtensor(q)?;
        for rows in [1, 2, 8] {
            let input =
                Tensor::from_vec(data((rows + 1) * k), (rows + 1, k), &d)?.narrow(0, 1, rows)?;
            let expected = input.to_device(&Device::Cpu)?.matmul(&reference)?;
            let y = layer.forward(&input)?;
            assert!(
                (y.to_device(&Device::Cpu)? - &expected)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?
                    < 0.001
            );
            let half = layer.forward(&input.to_dtype(DType::F16)?)?;
            assert_eq!(
                half.to_dtype(DType::F32)?.to_vec2::<f32>()?,
                y.to_dtype(DType::F16)?
                    .to_dtype(DType::F32)?
                    .to_vec2::<f32>()?
            );
            for gate in [y, half] {
                let up = gate.neg()?;
                let actual = fused::silu_mul(&gate, &up)?.unwrap();
                let eager = (gate.silu()? * up)?;
                assert_eq!(
                    actual.to_dtype(DType::F32)?.to_vec2::<f32>()?,
                    eager.to_dtype(DType::F32)?.to_vec2::<f32>()?
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm hardware"]
fn strided_grouped_attention_matches_dense_prefix() -> Result<()> {
    let d = device()?;
    for keys in [1, 17, 32, 33, 127] {
        let input = |h, n, width| {
            let size = 2 * h * (n + 2) * width;
            let values = (0..size)
                .map(|i| ((i * 7 % 97) as f32 - 48.) / 64.)
                .collect::<Vec<_>>();
            Tensor::from_vec(values, (2, n + 2, h, width), &d)?
                .transpose(1, 2)?
                .narrow(2, 1, n)
        };
        let q = input(4, 1, 64)?;
        let k = input(2, keys, 64)?;
        let v = input(2, keys, 96)?;
        let expected = fused::sdpa(
            &q.force_contiguous()?,
            &k.force_contiguous()?,
            &v.force_contiguous()?,
            None,
            true,
            0.125,
        )?;
        let actual = fused::sdpa(&q, &k, &v, None, true, 0.125)?;
        assert_eq!(
            expected.flatten_all()?.to_vec1::<f32>()?,
            actual.flatten_all()?.to_vec1::<f32>()?
        );
    }
    Ok(())
}
