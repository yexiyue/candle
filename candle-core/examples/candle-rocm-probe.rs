use candle_core::rocm_backend::{verify, GemmBackend};
use hip_runtime::device::HipDevice;

// Inventory must also work for adapters without embedded kernels.
fn list() -> Result<(), hip_runtime::error::HipError> {
    let count = HipDevice::device_count()?;
    println!(
        "HIP {} devices={count}",
        hip_runtime::device::runtime_hip_version()?
    );
    for ordinal in 0..count {
        let d = HipDevice::new(ordinal)?;
        println!(
            "{ordinal} pci={} name={:?} arch={} integrated={} wave={} cu={} bytes={}",
            d.pci_id()?,
            d.name()?,
            d.arch()?,
            d.is_integrated()?,
            d.warp_size()?,
            d.compute_units()?,
            d.total_memory()?
        );
    }
    Ok(())
}

fn main() -> candle_core::Result<()> {
    let mut args = std::env::args().skip(1);
    let first = args.next().unwrap_or_default();
    if first == "list" {
        return list().map_err(candle_core::Error::wrap);
    }
    let ordinal = first.parse().map_err(candle_core::Error::wrap)?;
    let backend = match args.next().as_deref() {
        Some("rocblas") => GemmBackend::RocBlas,
        Some("hip") => GemmBackend::Hip,
        _ => candle_core::bail!("expected device ordinal and hip or rocblas"),
    };
    verify(ordinal, backend)
}
