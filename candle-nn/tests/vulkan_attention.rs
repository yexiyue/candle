#![cfg(feature = "vulkan")]
use candle::{vulkan_backend::shaders, DType, Device, Result, Tensor};
use candle_nn::ops::sdpa;

#[test]
#[ignore = "requires a Vulkan device"]
fn grouped_attention_matches_scalar_reference_without_host_sync() -> Result<()> {
    let dev = Device::new_vulkan(0)?;
    // Both sides of the short-row boundary, left padding from cached keys,
    // transposed views and nonzero offsets. The oracle indexes the KV head
    // directly and computes the softmax in f64.
    for dtype in [DType::F16, DType::F32] {
        for (batch, heads, kv, tokens, len, width, causal) in [
            (2, 16, 2, 11, 11, 128, false),
            (1, 16, 2, 5, 5, 128, true),
            (1, 16, 2, 1, 31, 128, true),
            (1, 4, 1, 3, 17, 64, true),
            (1, 4, 2, 5, 17, 128, false),
            (2, 4, 2, 7, 63, 128, false),
            (1, 4, 2, 5, 64, 128, false),
            (1, 4, 2, 5, 65, 128, false),
            (1, 4, 4, 2, 256, 32, false),
            (2, 4, 2, 5, 9, 14, false),
        ] {
            let make = |h, t, seed: usize| -> Result<Tensor> {
                let size = batch * (t + 1) * h * width;
                let data = (0..size)
                    .map(|i| (((i * seed + i / 7) % 113) as f32 - 56.) / 32.)
                    .collect::<Vec<_>>();
                Tensor::from_vec(data, (batch, t + 1, h, width), &dev)?
                    .to_dtype(dtype)?
                    .narrow(1, 1, t)?
                    .transpose(1, 2)
            };
            let (q, k, v) = (
                make(heads, tokens, 19)?,
                make(kv, len, 29)?,
                make(kv, len, 37)?,
            );
            let host = |x: &Tensor| {
                x.to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()
            };
            let (qx, kx, vx) = (host(&q)?, host(&k)?, host(&v)?);
            let scale = 1. / (width as f32).sqrt();
            dev.synchronize()?;
            let before = (shaders::native_exec_count(), shaders::submit_count());
            let (half, single) = shaders::sdpa_count();
            let y = sdpa(&q, &k, &v, None, causal, scale, 1.)?;
            assert_eq!(
                shaders::sdpa_count(),
                if dtype == DType::F16 {
                    (half + 1, single)
                } else {
                    (half, single + 1)
                }
            );
            assert_eq!(y.dims(), q.dims());
            assert_eq!(y.dtype(), dtype);
            assert_eq!(shaders::native_exec_count() - before.0, 1);
            assert_eq!(shaders::submit_count(), before.1);
            let out = host(&y)?;
            for (i, query) in qx.chunks_exact(width).enumerate() {
                let base = (i / tokens / (heads / kv)) * len * width;
                let n = if causal {
                    len - tokens + i % tokens + 1
                } else {
                    len
                };
                let mut scores = (0..n)
                    .map(|j| {
                        let key = &kx[base + j * width..];
                        query
                            .iter()
                            .zip(key)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect::<Vec<_>>();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                scores.iter_mut().for_each(|x| *x = (*x - max).exp());
                let denom = scores.iter().sum::<f64>();
                for c in 0..width {
                    let expected = scores
                        .iter()
                        .enumerate()
                        .map(|(j, p)| p * f64::from(vx[base + j * width + c]))
                        .sum::<f64>()
                        / denom;
                    let error = (f64::from(out[i * width + c]) - expected).abs();
                    let tol = if dtype == DType::F16 { 0.001 } else { 0.00002 };
                    assert!(
                        error < tol,
                        "{dtype:?} len={len} row={i} col={c} error={error}"
                    );
                }
            }
        }
    }
    // Broadcast the mask over heads, including a completely masked query.
    for dt in [DType::F16, DType::BF16, DType::F32] {
        let q = Tensor::zeros((1, 2, 2, 128), dt, &dev)?;
        let k = Tensor::zeros((1, 1, 63, 128), dt, &dev)?;
        let v = Tensor::arange(0u32, 63u32, &Device::Cpu)?
            .to_dtype(dt)?
            .to_device(&dev)?
            .reshape((1, 1, 63, 1))?
            .broadcast_as((1, 1, 63, 128))?
            .contiguous()?;
        let mut bias = vec![f32::NEG_INFINITY; 126];
        bias[62] = 0.;
        let mask = Tensor::from_vec(bias, (1, 1, 2, 63), &dev)?.broadcast_as((1, 2, 2, 63))?;
        let y = sdpa(&q, &k, &v, Some(&mask), false, 1., 1.)?;
        let flat = y.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        for head in flat.as_chunks::<256>().0 {
            assert_eq!(head[..128], [62.; 128]);
            assert_eq!(head[128..], [0.; 128]);
        }
    }
    let x = Tensor::zeros((1, 2, 3, 128), DType::F16, &dev)?;
    let short = x.narrow(2, 0, 1)?;
    assert!(sdpa(&x, &short, &short, None, true, 1., 1.).is_err());
    assert!(sdpa(&x, &x, &x, Some(&x), false, 1., 1.).is_err());
    assert!(sdpa(&x, &x, &x, None, false, 1., 2.).is_err());
    Ok(())
}
