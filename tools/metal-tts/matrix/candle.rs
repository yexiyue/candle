//! Copy into the generated probe's src/bin directory. Run with --features vulkan.
use candle_core::{DType, Device, Result, Tensor, vulkan_backend::shaders};
use std::time::Instant;

fn measure(dev: &Device, op: impl Fn() -> Result<Tensor>) -> Result<f64> {
    for _ in 0..3 {
        op()?;
    }
    dev.synchronize()?;
    let mut times = [0.; 7];
    for t in &mut times {
        let start = shaders::native_exec_count();
        let now = Instant::now();
        for _ in 0..20 {
            op()?;
        }
        dev.synchronize()?;
        *t = now.elapsed().as_secs_f64() * 50.;
        assert_eq!(shaders::native_exec_count() - start, 20);
    }
    times.sort_by(f64::total_cmp);
    Ok(times[3])
}
fn main() -> Result<()> {
    let dev = Device::new_vulkan(0)?;
    let xval = |i: usize| (((i * 7 + i / 127) % 97) as f32 - 48.) / 128.;
    let wval = |i: usize| (((i * 13 + i / 101) % 101) as f32 - 50.) / 128.;
    let arr = |count, f: fn(usize) -> f32| {
        Tensor::from_vec((0..count).map(f).collect(), count, &dev)?.to_dtype(DType::F16)
    };
    if !std::env::args().any(|arg| arg == "--codec-only") {
        for (m, n, k) in [
            (1, 1024, 1024),
            (22, 2048, 1024),
            (126, 6144, 1024),
            (126, 1024, 3072),
            (126, 8200, 1024),
        ] {
            let x = arr(m * k, xval)?.reshape((m, k))?;
            let w = arr(n * k, wval)?.reshape((n, k))?.t()?;
            let op = || x.matmul(&w);
            let y = op()?
                .flatten_all()?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            assert!(y.iter().all(|v| v.is_finite()));
            let mut err = 0f32;
            for (a, b) in [(0, 0), (m / 2, n / 2), (m - 1, n - 1), (0, n - 1)] {
                let expected: f32 = (0..k).map(|j| xval(a * k + j) * wval(b * k + j)).sum();
                err = err.max((y[a * n + b] - expected).abs());
            }
            assert!(err < 0.01);
            println!("gemm,{m},{n},{k},{:.6},{err:.8}", measure(&dev, op)?);
        }
    }
    for (c, len) in [
        (1024, 32),
        (512, 192),
        (256, 960),
        (128, 1920),
        (64, 3840),
        (32, 7680),
    ] {
        for d in [1, 3, 9] {
            let width = len + 6 * d;
            let x = arr(c * width, xval)?.reshape((1, c, width))?;
            let w = arr(c * 7, wval)?.reshape((c, 1, 7))?;
            let op = || x.conv1d(&w, 0, 1, d, c);
            let y = op()?
                .flatten_all()?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            let mut err = 0f32;
            for (i, v) in y.iter().enumerate() {
                let ch = i / len;
                let expected: f32 = (0..7)
                    .map(|j| xval(ch * width + i % len + j * d) * wval(ch * 7 + j))
                    .sum();
                assert!(v.is_finite());
                err = err.max((v - expected).abs());
            }
            assert!(err < 0.001);
            println!("codec,{c},{len},{d},{:.6},{err:.8}", measure(&dev, op)?);
        }
    }
    Ok(())
}
