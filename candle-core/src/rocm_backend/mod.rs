// Adapted for the Candle TTS fork from Qntology 70bb874. See rocm/NOTICE.
//! ROCm / HIP backend for AMD GPUs.
//!
//! HIP kernels are embedded by the optional kernel package. Matrix multiplication
//! runs through qualified rocBLAS or the HIP implementation on the same device.
mod device;
pub mod fused;
mod replay;
pub use replay::RocmReplay;
pub(crate) mod kernels;
pub(crate) mod storage;
pub(crate) mod utils;

pub use device::{GemmBackend, RocmDevice, RocmRuntimeInfo};
pub(crate) use device::{GemmCall, GemmOutcome};

pub use storage::{RocmStorage, RopeKind};

#[derive(Debug, Clone)]
pub enum RocmError {
    Hip(hip_runtime::error::HipError),
    Message(String),
    UnsupportedDtype {
        dtype: crate::DType,
        op: &'static str,
    },
}

impl std::fmt::Display for RocmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Hip(e) => write!(f, "{e}"),
            Self::Message(m) => write!(f, "{m}"),
            Self::UnsupportedDtype { dtype, op } => {
                write!(f, "{op} is not supported for {dtype:?} on the ROCm backend")
            }
        }
    }
}

impl std::error::Error for RocmError {}

impl From<hip_runtime::error::HipError> for RocmError {
    fn from(e: hip_runtime::error::HipError) -> Self {
        Self::Hip(e)
    }
}

impl From<RocmError> for crate::Error {
    fn from(e: RocmError) -> Self {
        crate::Error::Rocm(Box::new(e)).bt()
    }
}

pub(crate) trait WrapErr<O> {
    fn w(self) -> crate::Result<O>;
}

impl<O, E: Into<RocmError>> WrapErr<O> for std::result::Result<O, E> {
    fn w(self) -> crate::Result<O> {
        self.map_err(|e| crate::Error::Rocm(Box::new(e.into())).bt())
    }
}

/// Number of ROCm devices visible to the HIP runtime (0 when no AMD GPU or driver is present).
pub fn device_count() -> usize {
    hip_runtime::device::HipDevice::device_count().unwrap_or(0)
}

/// `(free, total)` memory in bytes of the device `ordinal`, without creating a candle device.
pub fn mem_info(ordinal: usize) -> crate::Result<(usize, usize)> {
    let dev = hip_runtime::device::HipDevice::new(ordinal).w()?;
    dev.mem_info().w()
}

/// Marketing name of the device `ordinal`.
pub fn device_name(ordinal: usize) -> crate::Result<String> {
    let dev = hip_runtime::device::HipDevice::new(ordinal).w()?;
    dev.name().w()
}

/// GPU target (e.g. `gfx1100`) of the device `ordinal`, without creating a candle device.
pub fn device_arch(ordinal: usize) -> crate::Result<String> {
    let dev = hip_runtime::device::HipDevice::new(ordinal).w()?;
    Ok(dev.arch().w()?.name)
}

/// Version of the loaded HIP runtime (`7.2.x` for ROCm 7.2, `7.16.0` for ROCm 10.1).
pub fn hip_version() -> crate::Result<hip_runtime::track::HipVersion> {
    hip_runtime::device::runtime_hip_version().w()
}

/// HIP runtime, GPU target, kernel targets and GEMM implementation of the device `ordinal`.
pub fn runtime_info(ordinal: usize) -> crate::Result<RocmRuntimeInfo> {
    use crate::backend::BackendDevice;
    Ok(RocmDevice::new(ordinal)?.runtime_info())
}

mod probe;
pub use probe::verify;

use std::sync::atomic::{AtomicUsize, Ordering};
static REPLAYS: AtomicUsize = AtomicUsize::new(0);
static DISPATCH: AtomicUsize = AtomicUsize::new(0);
static BLAS: AtomicUsize = AtomicUsize::new(0);
static SYNCS: AtomicUsize = AtomicUsize::new(0);

/// Process-wide counters. Explicit synchronizations do not include blocking copies.
#[derive(Clone, Copy, Debug)]
pub struct Counters {
    pub graph_launch: usize,
    pub hip_dispatch: usize,
    pub rocblas: usize,
    pub sync: usize,
    pub upload: usize,
    pub download: usize,
    pub upload_calls: usize,
    pub download_calls: usize,
    /// Live buffer requests, excluding pool reservations and library workspaces.
    pub live_buffer_bytes: usize,
    /// Process high-water mark, not physical VRAM or a per-step delta.
    pub peak_buffer_bytes: usize,
    pub free_failures: usize,
}
pub fn counters() -> Counters {
    let (upload, download) = hip_runtime::memory::transfer_bytes();
    let (upload_calls, download_calls) = hip_runtime::memory::transfer_calls();
    let (live_buffer_bytes, peak_buffer_bytes) = hip_runtime::memory::buffer_bytes();
    Counters {
        upload_calls,
        download_calls,
        live_buffer_bytes,
        peak_buffer_bytes,
        free_failures: hip_runtime::memory::free_failures(),
        graph_launch: REPLAYS.load(Ordering::Relaxed),
        hip_dispatch: DISPATCH.load(Ordering::Relaxed),
        rocblas: BLAS.load(Ordering::Relaxed),
        sync: SYNCS.load(Ordering::Relaxed),
        upload,
        download,
    }
}
