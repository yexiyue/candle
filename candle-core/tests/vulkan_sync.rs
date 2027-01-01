#![cfg(feature = "vulkan")]
use candle_core::backend::{BackendDevice, BackendStorage};
use candle_core::{vulkan_backend::shaders, CpuStorage, Device, Result};

static MODE: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
#[ignore = "requires asynchronous Vulkan device"]
fn host_access_waits_for_the_affected_buffers() -> Result<()> {
    let _guard = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::new_vulkan(0)?;
    let vk = dev.as_vulkan_device()?;
    shaders::set_native_override(Some(true));
    shaders::set_native_thresholds(Some(0), Some(0));
    let data = (0..16).map(|i| i as f32).collect::<Vec<_>>();
    let mut src = vk.storage_from_slice(&data)?;
    let mut mid = vk.storage_from_slice(&[-1f32; 16])?;
    let mut dst = vk.storage_from_slice(&[-2f32; 16])?;
    let unrelated = vk.storage_from_slice(&[42f32])?;
    dev.synchronize()?;
    let before = shaders::submit_count();
    src.copy2d(&mut mid, 1, 12, 12, 12, 2, 0)?;
    mid.copy2d(&mut dst, 3, 2, 4, 5, 1, 2)?;
    assert_eq!(unrelated.to_cpu_storage()?.as_slice::<f32>()?, &[42.]);
    assert_eq!(shaders::submit_count(), before);
    // The pending DMA must consume the original values before a CPU overwrite.
    src.overwrite_from_cpu(&CpuStorage::F32(vec![0.; 16]))?;
    assert_eq!(shaders::submit_count(), before + 1);
    assert_eq!(
        dst.to_cpu_storage()?.as_slice::<f32>()?,
        &[-2., -2., 3., 4., -2., -2., -2., 7., 8., -2., -2., -2., 11., 12., -2., -2.]
    );
    src.copy2d(&mut dst, 1, 16, 16, 16, 0, 0)?;
    assert_eq!(shaders::submit_count(), before + 1);
    assert_eq!(dst.to_cpu_storage()?.as_slice::<f32>()?, &[0.; 16]);
    assert_eq!(shaders::submit_count(), before + 2);
    assert!(src.copy2d(&mut dst, 3, 4, 8, 4, 0, 0).is_err());
    assert!(src.copy2d(&mut dst, 3, 4, 4, 8, 0, 0).is_err());
    Ok(())
}

#[test]
#[ignore = "requires asynchronous Vulkan device"]
fn channel_broadcast_and_sine_stay_in_one_batch() -> Result<()> {
    use candle_core::{DType, Tensor};
    let _guard = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::new_vulkan(0)?;
    shaders::set_native_override(Some(true));
    shaders::set_native_thresholds(Some(0), Some(0));
    let full = Tensor::from_vec((0..16).map(|x| x as f32 / 8.).collect(), (1, 2, 8), &dev)?
        .to_dtype(DType::F16)?;
    let x = full.narrow(2, 1, 6)?;
    let scale = Tensor::new(&[[[0.5f32], [1.5]]], &dev)?.to_dtype(DType::F16)?;
    dev.synchronize()?;
    let before = (shaders::submit_count(), shaders::native_exec_count());
    let y = x
        .broadcast_mul(&scale)?
        .broadcast_add(&scale)?
        .to_dtype(DType::F32)?
        .sin()?;
    assert_eq!(shaders::native_exec_count() - before.1, 4);
    assert_eq!(shaders::submit_count(), before.0);
    let roundtrip = y
        .transpose(1, 2)?
        .to_dtype(DType::F16)?
        .transpose(1, 2)?
        .to_dtype(DType::F32)?;
    assert_eq!(shaders::submit_count(), before.0);
    let energy = roundtrip.sqr()?.sum_keepdim((1, 2))?;
    assert_eq!(shaders::submit_count(), before.0);
    let packed = roundtrip.flatten_all()?.to_vec1::<f32>()?;
    let expected_energy: f32 = packed.iter().map(|x| x * x).sum();
    assert!((energy.flatten_all()?.to_vec1::<f32>()?[0] - expected_energy).abs() < 1e-5);
    for (i, v) in y.flatten_all()?.to_vec1::<f32>()?.into_iter().enumerate() {
        let value = (i / 6 * 8 + i % 6 + 1) as f32 / 8.;
        let expected = ((value + 1.) * (0.5 + (i / 6) as f32)).sin();
        assert_eq!(packed[i], half::f16::from_f32(v).to_f32());
        assert!((v - expected).abs() < 1e-5, "{v} vs {expected}");
    }
    Ok(())
}

#[test]
#[ignore = "requires asynchronous Vulkan device"]
fn dead_half_temporaries_can_be_reused_without_overwriting_live_reads() -> Result<()> {
    use candle_core::{DType, Tensor};
    let _guard = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::new_vulkan(0)?;
    shaders::set_native_override(Some(true));
    shaders::set_native_thresholds(Some(1), None);
    let n = 4096;
    let half = |a: f32| {
        Tensor::full(a, n, &Device::Cpu)?
            .to_dtype(DType::F16)?
            .to_device(&dev)
    };
    let step = half(0.25)?;
    let mut value = half(0.0)?;
    dev.synchronize()?;
    let before = (
        shaders::submit_count(),
        shaders::host_wait_count(),
        shaders::native_exec_count(),
    );
    let mut held = Vec::new();
    for i in 1..=48 {
        value = (&value + &step)?;
        if i % 7 == 0 {
            held.push((i, value.clone()));
        }
        // Host initialization of a matching bucket must not reuse a pending
        // address after the last reference to the old tensor was dropped.
        drop(half(-9.)?);
    }
    assert_eq!(shaders::native_exec_count() - before.2, 48);
    assert_eq!(shaders::submit_count(), before.0);
    dev.synchronize()?;
    assert_eq!(shaders::host_wait_count(), before.1);
    held.push((48, value));
    for (i, x) in held {
        let expected = half::f16::from_f32(i as f32 * 0.25);
        assert!(x.to_vec1::<half::f16>()?.iter().all(|&v| v == expected));
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn invalid_copies_fail_before_recording() -> Result<()> {
    use candle_core::Layout;
    let _guard = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::new_vulkan(0)?;
    let vk = dev.as_vulkan_device()?;
    let src = vk.storage_from_slice(&[1f32; 4])?;
    let mut dst = vk.storage_from_slice(&[2f32; 4])?;
    for native in [true, false] {
        shaders::set_native_override(Some(native));
        shaders::set_native_thresholds(Some(0), Some(0));
        let start = shaders::submit_count();
        for layout in [
            Layout::contiguous_with_offset(4, 1),
            Layout::new(2.into(), vec![usize::MAX], 1),
        ] {
            assert!(src.copy_strided_src(&mut dst, 0, &layout).is_err());
        }
        assert!(src
            .copy_strided_src(&mut dst, usize::MAX, &Layout::contiguous(4))
            .is_err());
        assert!(src.copy2d(&mut dst, 2, 2, usize::MAX, 2, 0, 0).is_err());
        assert_eq!(dst.to_cpu_storage()?.as_slice::<f32>()?, &[2.; 4]);
        assert_eq!(shaders::submit_count(), start);
    }
    shaders::set_native_override(None);
    shaders::set_native_thresholds(None, None);
    Ok(())
}

#[test]
#[ignore = "requires an asynchronous discrete Vulkan device"]
fn gpu_produced_projection_weights_do_not_force_a_host_wait() -> Result<()> {
    use candle_core::{DType, Tensor};
    let _guard = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::new_vulkan(0)?;
    let vk = dev.as_vulkan_device()?;
    if vk.host_shared_memory() || vk.capabilities().max_invocations < 256 {
        return Ok(());
    }
    shaders::set_native_override(Some(true));
    shaders::set_native_thresholds(Some(1), None);
    for dtype in [DType::BF16, DType::F16] {
        let half = |rows| {
            Tensor::full(0.25f32, (rows, 512), &Device::Cpu)?
                .to_dtype(dtype)?
                .to_device(&dev)
        };
        let x = half(1)?;
        let w = half(256)?;
        dev.synchronize()?;
        let before = shaders::submit_count();
        let weight = (&w + &w)?.t()?;
        let first = x.matmul(&weight)?;
        let second = x.matmul(&weight)?;
        assert_eq!(shaders::submit_count(), before);
        for y in [first, second] {
            assert_eq!(
                y.to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .to_vec2::<f32>()?,
                vec![vec![64.; 256]]
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires asynchronous Vulkan device"]
fn diagnostics_do_not_flush_pending_copies_or_count_host_work_as_gpu_work() -> Result<()> {
    use candle_core::Layout;
    let _guard = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::new_vulkan(0)?;
    let vk = dev.as_vulkan_device()?;
    shaders::set_native_override(Some(true));
    shaders::set_native_thresholds(Some(0), Some(0));
    let src = vk.storage_from_slice(&[2f32, 3., 4., 5.])?;
    let mut dst = vk.storage_from_slice(&[0f32; 4])?;
    dev.synchronize()?;
    let before = vk.diagnostics();
    src.copy2d(&mut dst, 1, 2, 4, 4, 1, 0)?;
    let pending = vk.diagnostics();
    assert_eq!(pending, vk.diagnostics());
    assert_eq!(pending.logical_copy_bytes - before.logical_copy_bytes, 8);
    assert_eq!(pending.device_copy_bytes, before.device_copy_bytes);
    assert_eq!(pending.submissions, before.submissions);
    assert_eq!(pending.fence_waits, before.fence_waits);
    assert_eq!(pending.host_waits, before.host_waits);
    assert_eq!(dst.to_cpu_storage()?.as_slice::<f32>()?, &[3., 4., 0., 0.]);
    let done = vk.diagnostics();
    assert_eq!(done.device_copy_bytes - before.device_copy_bytes, 8);
    assert_eq!(done.submissions - before.submissions, 1);
    assert_eq!(done.fence_waits - before.fence_waits, 1);
    assert_eq!(done.host_waits - before.host_waits, 1);
    let squared = src.powf(&Layout::contiguous(4), 2.)?;
    let host = vk.diagnostics();
    assert_eq!(host.host_fallbacks - done.host_fallbacks, 1);
    let reason = candle_core::vulkan_backend::FallbackReason::Unsupported;
    assert_eq!(host.fallback_count(reason) - done.fallback_count(reason), 1);
    assert_eq!(host.native_dispatches, done.native_dispatches);
    assert_eq!(host.submissions, done.submissions);
    assert_eq!(host.readback_bytes - done.readback_bytes, 16);
    assert_eq!(host.upload_bytes - done.upload_bytes, 16);
    assert_eq!(
        squared.to_cpu_storage()?.as_slice::<f32>()?,
        &[4., 9., 16., 25.]
    );
    shaders::set_native_override(None);
    shaders::set_native_thresholds(None, None);
    Ok(())
}
