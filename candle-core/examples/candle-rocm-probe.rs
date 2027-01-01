use candle_core::rocm_backend::{verify, GemmBackend};
fn main() -> candle_core::Result<()> {
    let mut args = std::env::args().skip(1);
    let ordinal = args
        .next()
        .unwrap_or_default()
        .parse()
        .map_err(candle_core::Error::wrap)?;
    let backend = match args.next().as_deref() {
        Some("rocblas") => GemmBackend::RocBlas,
        Some("hip") => GemmBackend::Hip,
        _ => candle_core::bail!("expected device ordinal and hip or rocblas"),
    };
    verify(ordinal, backend)
}
