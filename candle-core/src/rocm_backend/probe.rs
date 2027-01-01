//! Never run an unqualified rocBLAS GEMM in the model process.
use super::{GemmBackend, RocmDevice};
use crate::{DType, Device, Result, Tensor};
use std::{
    process::{Command, Stdio},
    time::{Duration, Instant},
};

/// Only called by the standalone qualification executable.
pub fn verify(ordinal: usize, backend: GemmBackend) -> Result<()> {
    let gpu = RocmDevice::create(ordinal, Some(backend))?;
    check(&gpu)?;
    println!(
        "{} {} {:?}",
        gpu.name()?,
        gpu.runtime_info(),
        super::counters()
    );
    Ok(())
}
pub(super) fn check(gpu: &RocmDevice) -> Result<()> {
    check_matmul(&Device::Rocm(gpu.clone()))
}

fn check_matmul(device: &Device) -> Result<()> {
    // Distinct batches and a non-symmetric permutation expose swapped
    // operands, transposition and zero batch strides. All sums are exact.
    let shape = (2, 32, 32);
    let mut rhs = vec![0f32; 2048];
    let mut expected = vec![0f32; 2048];
    let mut lhs = vec![0f32; 2048];
    for b in 0..2 {
        for k in 0..32 {
            let col = (k + b + 1) % 32;
            rhs[b * 1024 + k * 32 + col] = 1.;
            for row in 0..32 {
                let start = b * 1024 + row * 32;
                let value = (3 * row + k + b) as f32 - 64.;
                lhs[start + k] = value;
                expected[start + col] = value;
            }
        }
    }
    let x = Tensor::from_vec(lhs, shape, device)?;
    let w = Tensor::from_vec(rhs, shape, device)?;
    for ty in [DType::F32, DType::F16, DType::BF16] {
        let x = x.to_dtype(ty)?;
        let w = w.to_dtype(ty)?;
        let y = x
            .matmul(&w)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        if y != expected {
            crate::bail!("ROCm probe failed for {ty:?}")
        }
    }
    device.synchronize()
}

fn qualify(ordinal: usize) -> std::io::Result<bool> {
    let path = std::env::current_exe()?
        .with_file_name(format!("candle-rocm-probe{}", std::env::consts::EXE_SUFFIX));
    let mut child = Command::new(path)
        .arg(ordinal.to_string())
        .arg("rocblas")
        .stdout(Stdio::null())
        .stdin(Stdio::null())
        .spawn()?;
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(status.success());
        }
        if start.elapsed() >= Duration::from_secs(45) {
            let _ = child.kill();
            child.wait()?;
            return Err(std::io::ErrorKind::TimedOut.into());
        }
        std::thread::sleep(Duration::from_millis(20))
    }
}

// Read once on first successful device creation. An explicit benchmark
// backend must never be silently replaced when its qualification fails.
pub(super) fn select(ordinal: usize) -> Result<GemmBackend> {
    let mode = std::env::var_os("CANDLE_ROCM_GEMM").unwrap_or_else(|| "auto".into());
    select_with(ordinal, &mode.to_string_lossy(), || qualify(ordinal))
}

fn select_with(
    ordinal: usize,
    mode: &str,
    qualify: impl FnOnce() -> std::io::Result<bool>,
) -> Result<GemmBackend> {
    match mode {
        "hip" => return Ok(GemmBackend::Hip),
        "rocblas" | "auto" => (),
        _ => crate::bail!("invalid CANDLE_ROCM_GEMM {mode:?}, expected auto, hip or rocblas"),
    }
    match qualify() {
        Ok(true) => Ok(GemmBackend::RocBlas),
        status if mode == "rocblas" => {
            crate::bail!("ROCm adapter {ordinal}: required rocBLAS probe failed: {status:?}")
        }
        status => {
            eprintln!("ROCm adapter {ordinal}: rocBLAS probe {status:?}, selecting HIP");
            Ok(GemmBackend::Hip)
        }
    }
}

#[test]
fn explicit_gemm_never_substitutes_another_backend() -> Result<()> {
    assert_eq!(select_with(0, "hip", || unreachable!())?, GemmBackend::Hip);
    assert!(select_with(0, "unknown", || unreachable!()).is_err());
    assert!(select_with(0, "rocblas", || Ok(false)).is_err());
    assert!(select_with(0, "rocblas", || Err(std::io::ErrorKind::TimedOut.into())).is_err());
    assert_eq!(select_with(0, "auto", || Ok(false))?, GemmBackend::Hip);
    for mode in ["auto", "rocblas"] {
        assert_eq!(select_with(0, mode, || Ok(true))?, GemmBackend::RocBlas);
    }
    Ok(())
}

#[test]
fn probe_reference_matches_cpu() -> Result<()> {
    check_matmul(&Device::Cpu)
}
