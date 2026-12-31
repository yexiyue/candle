#![cfg(feature = "vulkan")]

static MODE: std::sync::Mutex<()> = std::sync::Mutex::new(());

use candle_core::{vulkan_backend::shaders, DType, Device, Result, Tensor};

#[test]
#[ignore = "requires a Vulkan device"]
fn greedy_embedding_stays_on_device_and_checks_unknown_indices() -> Result<()> {
    let _guard = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::new_vulkan(0)?;
    shaders::set_native_override(Some(true));
    shaders::set_native_thresholds(Some(1), None);
    let cols = 513;
    let mut logits = vec![f32::NEG_INFINITY; 1 + 5 * cols];
    let rows = &mut logits[1..];
    rows[255] = 7.;
    rows[256] = 7.;
    rows[cols] = f32::NAN;
    rows[cols + 1] = f32::INFINITY;
    rows[2 * cols + 1] = f32::NAN;
    rows[3 * cols - 1] = -1.;
    rows[3 * cols + 5] = -0.;
    rows[3 * cols + 6] = 0.;
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let x = Tensor::new(logits.as_slice(), &Device::Cpu)?
            .to_dtype(dtype)?
            .to_device(&dev)?
            .narrow(0, 1, 5 * cols)?
            .reshape((5, cols))?;
        let table = Tensor::arange(0u32, (cols as u32 + 1) * 4, &Device::Cpu)?
            .to_dtype(dtype)?
            .to_device(&dev)?
            .reshape((cols + 1, 4))?
            .narrow(0, 1, cols)?;
        dev.synchronize()?;
        let start = (shaders::native_exec_count(), shaders::submit_count());
        let ids = x.argmax(1)?;
        let selected = table.embedding(&ids.narrow(0, 1, 3)?)?;
        assert_eq!(shaders::native_exec_count() - start.0, 2);
        assert_eq!(shaders::submit_count(), start.1);
        assert_eq!(ids.to_vec1::<u32>()?, [255, 0, 512, 5, 0]);
        let cpu = table.to_device(&Device::Cpu)?;
        let expected = cpu.embedding(&Tensor::new(&[0u32, 512, 5], &Device::Cpu)?)?;
        assert_eq!(
            selected.to_dtype(DType::F32)?.to_vec2::<f32>()?,
            expected.to_dtype(DType::F32)?.to_vec2::<f32>()?
        );
        assert!(table.narrow(0, 0, 512)?.embedding(&ids).is_err());
        // A write through an alias must revoke the argmax bound.
        let view = ids.narrow(0, 0, 1)?;
        ids.slice_set(&Tensor::new(&[513u32], &dev)?, 0, 0)?;
        assert!(table.embedding(&view).is_err());
        assert!(table.embedding(&Tensor::new(&[513u32], &dev)?).is_err());
        assert!(table.embedding(&Tensor::new(&[-1i64], &dev)?).is_err());
        let pad = table.embedding(&Tensor::new(&[u32::MAX], &dev)?)?;
        assert_eq!(pad.to_dtype(DType::F32)?.to_vec2::<f32>()?, [[0.; 4]]);
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn top1_returns_indices_and_original_scores_in_one_dispatch() -> Result<()> {
    let _guard = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::new_vulkan(0)?;
    shaders::set_native_override(Some(true));
    shaders::set_native_thresholds(Some(1), None);
    let cols = 1025;
    let mut data = vec![f32::NEG_INFINITY; 1 + 5 * cols];
    let rows = &mut data[1..];
    rows[512] = 7.;
    rows[1024] = 7.;
    rows[cols] = f32::from_bits(0x7fc0001a);
    rows[cols + 2] = f32::INFINITY;
    rows[2 * cols + 1] = f32::NAN;
    rows[3 * cols - 1] = -2.;
    rows[3 * cols + 4] = -0.;
    rows[3 * cols + 5] = 0.;
    let x = Tensor::new(data.as_slice(), &dev)?
        .narrow(0, 1, 5 * cols)?
        .reshape((1, 5, cols))?;
    dev.synchronize()?;
    let before = (
        shaders::native_exec_count(),
        shaders::submit_count(),
        shaders::host_wait_count(),
    );
    let (ids, values) = shaders::try_top1(&x)?.expect("native top1");
    assert_eq!(ids.dims(), &[1, 5]);
    assert_eq!(values.dims(), ids.dims());
    assert_eq!(shaders::native_exec_count() - before.0, 1);
    assert_eq!(shaders::submit_count(), before.1);
    assert_eq!(shaders::host_wait_count(), before.2);
    let actual = ids.flatten_all()?.to_vec1::<u32>()?;
    assert_eq!(actual, [512, 0, 1024, 4, 0]);
    assert_eq!(shaders::host_wait_count() - before.2, 1);
    let scores = values.flatten_all()?.to_vec1::<f32>()?;
    for (r, c) in actual.into_iter().enumerate() {
        assert_eq!(
            scores[r].to_bits(),
            data[1 + r * cols + c as usize].to_bits()
        );
    }
    assert_eq!(shaders::host_wait_count() - before.2, 1);
    assert!(shaders::try_top1(&x.transpose(1, 2)?)?.is_none());
    assert!(shaders::try_top1(&ids)?.is_none());
    assert!(shaders::try_top1(&x.to_device(&Device::Cpu)?)?.is_none());
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn masked_scale_and_axis_sum_do_not_read_back_intermediate_results() -> Result<()> {
    let _guard = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::new_vulkan(0)?;
    shaders::set_native_override(Some(true));
    shaders::set_native_thresholds(Some(1), None);
    let logits = Tensor::new(
        &[
            99f32,
            4.,
            -4.,
            0.,
            -3.,
            7.,
            -1.,
            2.,
            -0.,
            f32::NEG_INFINITY,
            5.,
        ],
        &dev,
    )?
    .narrow(0, 1, 10)?
    .reshape((2, 5))?;
    let mask = Tensor::new(&[99f32, 1., 1., 1., 0., -1.], &dev)?.narrow(0, 1, 5)?;
    let input = Tensor::from_vec(
        (0..1543).map(|i| (i % 13) as f32 - 5.).collect(),
        1543,
        &dev,
    )?
    .narrow(0, 1, 1542)?
    .reshape((2, 3, 257))?;
    dev.synchronize()?;
    let before = (shaders::native_exec_count(), shaders::host_wait_count());
    let scaled = shaders::try_masked_sign_scale(&logits, &mask, 0.5, 2.)?.unwrap();
    let sums = input.sum(1)?;
    assert_eq!(shaders::native_exec_count() - before.0, 2);
    assert_eq!(shaders::host_wait_count(), before.1);
    let actual = scaled.to_vec2::<f32>()?;
    assert_eq!(
        actual,
        [
            [2., -8., 0., -3., 7.],
            [-2., 1., -0., f32::NEG_INFINITY, 5.]
        ]
    );
    assert!(actual[1][2].is_sign_negative());
    assert_eq!(
        sums.to_vec2::<f32>()?,
        input.to_device(&Device::Cpu)?.sum(1)?.to_vec2::<f32>()?
    );
    assert!(shaders::try_masked_sign_scale(&logits, &mask.narrow(0, 0, 4)?, 0.5, 2.)?.is_none());
    assert!(shaders::try_masked_sign_scale(&logits, &mask, f32::INFINITY, 2.)?.is_none());
    assert!(shaders::try_masked_sign_scale(&logits.t()?, &logits.t()?, 1., 2.)?.is_none());
    let rows =
        Tensor::new(&[[256f32; 257], [1.; 257], [-256.; 257]], &dev)?.to_dtype(DType::BF16)?;
    let sum = rows.to_dtype(DType::F32)?.sum(0)?.to_dtype(DType::BF16)?;
    assert_eq!(sum.to_dtype(DType::F32)?.to_vec1::<f32>()?, vec![1.; 257]);
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn packed_sum_rounds_once_and_honors_slice_offsets() -> Result<()> {
    let _guard = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::new_vulkan(0)?;
    shaders::set_native_override(Some(true));
    shaders::set_native_thresholds(Some(1), None);
    for dtype in [DType::F16, DType::BF16] {
        let values = [
            4096f32, 1., -4096., 3., -4., 0.5, 2., -1., 0.25, -0.5, 2., 1., 0.25, 0.5, -2., -1.,
        ];
        let inputs = values
            .iter()
            .map(|&v| {
                Tensor::new(&[33f32, 33., v, -v], &Device::Cpu)?
                    .to_dtype(dtype)?
                    .to_device(&dev)?
                    .narrow(0, 2, 2)
            })
            .collect::<Result<Vec<_>>>()?;
        for n in [3, 16] {
            let start = (shaders::native_exec_count(), shaders::host_wait_count());
            let result = shaders::try_sum_tensors(&inputs[..n])?;
            if dev.as_vulkan_device()?.max_storage_bindings() <= n as u32 {
                assert!(result.is_none());
                continue;
            }
            let result = result.expect("supported packed sum unexpectedly fell back");
            assert_eq!(shaders::native_exec_count(), start.0 + 1);
            assert_eq!(shaders::host_wait_count(), start.1);
            assert_eq!(result.dtype(), dtype);
            let expected = values[..n].iter().sum::<f32>();
            assert_eq!(
                result
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?,
                [expected, -expected]
            );
        }
        assert!(shaders::try_sum_tensors(&inputs[..1])?.is_none());
        let odd = inputs[0].narrow(0, 0, 1)?;
        assert!(shaders::try_sum_tensors(&[odd.clone(), odd])?.is_none());
    }
    Ok(())
}
