#![cfg(feature = "vulkan")]
use candle::{vulkan_backend::shaders, DType, Device, Result, Tensor};

#[test]
#[ignore = "requires a Vulkan device"]
fn half_transformer_block_stays_on_gpu() -> Result<()> {
    let dev = Device::new_vulkan(0)?;
    shaders::set_native_override(Some(true));
    shaders::set_native_thresholds(Some(0), None);
    for (rows, cols, offset) in [(22, 1024, 2), (5, 1024, 0), (2, 35, 1)] {
        let make = |len: usize| -> Result<Tensor> {
            let values = (0..len + offset)
                .map(|i| (i % 37) as f32 / 16. - 1.)
                .collect::<Vec<_>>();
            Tensor::from_vec(values, len + offset, &dev)?
                .to_dtype(DType::F16)?
                .narrow(0, offset, len)
        };
        let x = make(rows * cols)?.reshape((rows, cols))?;
        let w = make(cols)?;
        let block = |x: &Tensor, w: &Tensor| -> Result<Tensor> {
            let v = candle_nn::ops::rms_norm(x, w, 1e-5)?;
            x.add(&v.silu()?.mul(&v)?)
        };
        let host = |x: &Tensor| x.to_device(&Device::Cpu)?.to_dtype(DType::F32);
        let expected = block(&host(&x)?, &host(&w)?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        dev.synchronize()?;
        let before = shaders::native_exec_count();
        let out = block(&x, &w)?;
        dev.synchronize()?;
        if cols % 2 == 0 {
            assert_eq!(shaders::native_exec_count() - before, 4);
        }
        assert_eq!(out.dtype(), DType::F16);
        let result = host(&out)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(result.len(), expected.len());
        for (actual, want) in result.into_iter().zip(expected) {
            assert!(
                (actual - want).abs() < 0.005 * (1. + want.abs()),
                "{actual} vs {want}"
            );
        }
    }
    Ok(())
}
