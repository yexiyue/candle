#![cfg(feature = "vulkan")]

use candle_core::{
    backend::BackendStorage, vulkan_backend::shaders, CpuStorage, DType, Device, Layout, Result,
    Storage, Tensor,
};

#[test]
fn fusion_declines_non_vulkan_inputs() -> Result<()> {
    let x = Tensor::zeros((5, 512), DType::F16, &Device::Cpu)?;
    let w = Tensor::zeros((16, 512), DType::F16, &Device::Cpu)?;
    assert!(shaders::try_swiglu_projection(&x, &w, &w)?.is_none());
    assert!(shaders::fused::swiglu(&x)?.is_none());
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn speech_kernel_contracts() -> Result<()> {
    let dev = Device::new_vulkan(0)?;
    shaders::set_native_override(Some(true));
    let result = attention_validates_views_before_dispatch(&dev)
        .and_then(|_| fusion_and_convolution_preserve_shared_inputs(&dev));
    shaders::set_native_override(None);
    result
}

fn attention_validates_views_before_dispatch(dev: &Device) -> Result<()> {
    let x = Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6., 7., 8.], (1, 1, 2, 4), dev)?
        .to_dtype(DType::F16)?;
    let ints = Tensor::zeros((1, 1, 2, 2), DType::U32, dev)?;
    let (xs, l) = x.storage_and_layout();
    let (ms, ml) = ints.storage_and_layout();
    let (Storage::Vulkan(q), Storage::Vulkan(m)) = (&*xs, &*ms) else {
        unreachable!()
    };
    let kv = (q, l);
    for bad in [
        Layout::new((1, 1, usize::MAX, 4).into(), vec![0, 0, 0, 1], 0),
        Layout::new(l.shape().clone(), vec![8, 8, 4], 0),
        Layout::new(l.shape().clone(), vec![8, 8, usize::MAX, 1], 0),
        Layout::contiguous_with_offset(l.shape().clone(), usize::MAX),
        Layout::new(l.shape().clone(), vec![8, 8, 3, 1], 0),
    ] {
        assert!(q.sdpa(&bad, kv, kv, None, false, 1.).is_err());
    }
    let mask = Layout::new(ml.shape().clone(), vec![0, 0, 2, 1], 1);
    let truncated = Layout::new(ml.shape().clone(), vec![0, 0, 2], 1);
    for bad in [(m, ml), (q, l), (q, &truncated)] {
        assert!(q.sdpa(l, kv, kv, Some(bad), true, 1.).is_err());
    }
    assert!(q.sdpa(l, kv, kv, None, false, f32::NAN).is_err());
    assert!(q.sdpa(l, (m, l), kv, None, false, 1.).is_err());
    // Read-only aliases, a broadcast stride and an odd scalar mask offset are legal.
    let out = q.sdpa(l, kv, kv, Some((q, &mask)), true, 1.)?;
    let CpuStorage::F16(values) = out.to_cpu_storage()? else {
        unreachable!()
    };
    // The first query sees one key. For the second the score gap exceeds 100.
    assert_eq!(
        values.iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
        [1., 2., 3., 4., 5., 6., 7., 8.]
    );
    Ok(())
}

fn fusion_and_convolution_preserve_shared_inputs(dev: &Device) -> Result<()> {
    let data =
        Tensor::from_vec(vec![9f32, 1., 2., 3., 4., 5., 6., 8.], 8, dev)?.to_dtype(DType::F16)?;
    let x = data.narrow(0, 1, 6)?.reshape((1, 2, 3))?;
    let w = data.narrow(0, 1, 2)?.reshape((2, 1, 1))?;
    let y = x.conv1d(&w, 0, 1, 1, 2)?;
    assert_eq!(
        y.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?,
        [1., 2., 3., 8., 10., 12.]
    );
    assert!(x.conv1d(&w, usize::MAX, 1, 1, 2).is_err());
    assert!(x.conv1d(&w, 0, 0, 1, 2).is_err());
    assert!(x.conv_transpose1d(&w, 0, 0, usize::MAX, 1, 2).is_err());
    assert!(x.conv1d(&w.to_dtype(DType::F32)?, 0, 1, 1, 2).is_err());
    let packed = x.reshape((1, 6))?;
    let gated = shaders::fused::swiglu(&packed)?.expect("odd packed tail");
    let values = gated
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;
    assert_eq!(values.len(), 3);
    for (a, actual) in [1f32, 2., 3.].into_iter().zip(values) {
        assert!((actual - a * (a + 3.) / (1. + (-a).exp())).abs() < 0.02);
    }
    let weights = Tensor::zeros((16, 512), DType::F16, dev)?;
    let offset = Tensor::zeros(2561, DType::F16, dev)?
        .narrow(0, 1, 2560)?
        .reshape((5, 512))?;
    assert!(shaders::try_swiglu_projection(&offset, &weights, &weights)?.is_none());
    {
        let _guard = shaders::scoped_exec_mode(shaders::ExecMode::Host);
        assert!(shaders::fused::swiglu(&packed)?.is_none());
    }
    assert_eq!(
        data.to_dtype(DType::F32)?.to_vec1::<f32>()?,
        [9., 1., 2., 3., 4., 5., 6., 8.]
    );
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device, run alone to exercise first discovery"]
fn concurrent_discovery_binds_the_same_physical_device() -> Result<()> {
    let start = std::sync::Barrier::new(8);
    let devices = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    Device::new_vulkan(0)
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect::<Result<Vec<_>>>()
    })?;
    for dev in &devices {
        assert!(dev.same_device(&devices[0]));
    }
    Ok(())
}
