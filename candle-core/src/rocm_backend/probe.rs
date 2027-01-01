//! Never run an unqualified rocBLAS GEMM in the model process.
use super::{GemmBackend, RocmDevice};
use crate::{DType, Device, Result, Tensor};
use std::{
    process::{Command, Stdio},
    time::{Duration, Instant},
};

/// Only called by the standalone qualification executable.
pub fn verify(ordinal: usize, backend: GemmBackend) -> Result<()> {
    let gpu = RocmDevice::create(ordinal, backend)?;
    check(&gpu)
}
pub(super) fn check(gpu: &RocmDevice) -> Result<()> {
    let device = Device::Rocm(gpu.clone());
    for ty in [DType::F32, DType::F16, DType::BF16] {
        let x = Tensor::from_vec(vec![1f32; 2 * 32 * 32], (2, 32, 32), &device)?.to_dtype(ty)?;
        let y = x
            .matmul(&x)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        if y.len() != 2048 || y.iter().any(|&v| v != 32.) {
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
