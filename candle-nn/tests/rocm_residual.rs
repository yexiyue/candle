//! Guard inference fusion against changes in rounding or reduction order.
#![cfg(feature = "rocm")]
use candle::{rocm_backend::fused, DType, Device, Result, Tensor};

#[test]
#[ignore = "requires ROCm hardware"]
fn residual_matches_separate_rms_norm() -> Result<()> {
    let ordinal = std::env::var("TALECHIME_ROCM_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .map_err(candle::Error::wrap)?;
    let device = Device::new_rocm(ordinal)?;
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        for width in [17, 128, 257, 1024, 1536, 4096] {
            let values = |n: usize, rate: f32| {
                let v = (0..n).map(|i| (i as f32 * rate).sin()).collect::<Vec<_>>();
                Tensor::from_vec(v, n, &device)?.to_dtype(dtype)
            };
            let x = values(4 * width, 0.13)?
                .reshape((4, width))?
                .narrow(0, 1, 3)?;
            let y = values(3 * width, 0.27)?.reshape((3, width))?;
            let w = values(width, 0.53)?;
            let (sum, norm) = fused::residual_rms_norm(&x, &y, &w, 1e-6)?.unwrap();
            let reference = (&x + &y)?;
            let expected = candle_nn::ops::rms_norm(&reference, &w, 1e-6)?;
            for (actual, expected) in [(sum, reference), (norm, expected)] {
                let diff = (actual - expected)?
                    .abs()?
                    .max_all()?
                    .to_dtype(DType::F32)?;
                assert_eq!(diff.to_scalar::<f32>()?, 0., "{dtype:?} width {width}");
            }
        }
    }
    Ok(())
}
