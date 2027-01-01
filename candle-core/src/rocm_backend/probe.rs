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

pub(super) fn select(ordinal: usize) -> GemmBackend {
    match qualify(ordinal) {
        Ok(true) => GemmBackend::RocBlas,
        status => {
            eprintln!("ROCm adapter {ordinal}: rocBLAS probe {status:?}, selecting HIP");
            GemmBackend::Hip
        }
    }
}

#[test]
fn probe_reference_matches_cpu() -> Result<()> {
    check_matmul(&Device::Cpu)
}
