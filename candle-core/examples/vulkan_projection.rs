use candle_core::{DType, Device, Result, Tensor};
use std::time::Instant;

fn main() -> Result<()> {
    let dev = Device::new_vulkan(0)?;
    let bf16 = std::env::args().nth(1).as_deref() == Some("bf16");
    let dtype = if bf16 { DType::BF16 } else { DType::F16 };
    let make = |r, k, seed: u32| {
        let mut state = seed;
        let data = (0..(r + 1) * k)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 22) as f32 - 512.) / 4096.
            })
            .collect::<Vec<_>>();
        Tensor::from_vec(data, (r + 1, k), &Device::Cpu)?
            .to_dtype(dtype)?
            .narrow(0, 1, r)
    };
    println!("m,n,k,median_us,max_abs,relative_l2");
    let shapes: &[(usize, usize, usize)] = if bf16 {
        &[
            (1, 1024, 1024),
            (1, 3072, 1024),
            (1, 2048, 1024),
            (1, 1024, 3072),
            (2, 1024, 1024),
            (1, 1024, 512),
            (1, 512, 1024),
        ]
    } else {
        &[
            (1, 1024, 1024),
            (16, 1024, 1024),
            (22, 1024, 1024),
            (22, 4096, 1024),
            (33, 1024, 1024),
            (65, 1024, 1024),
            (128, 3072, 1024),
            (256, 1024, 3072),
            (498, 1024, 1024),
        ]
    };
    for &(m, n, k) in shapes {
        let a = make(m, k, 17)?;
        let b = make(n, k, 43)?;
        let x = a.to_device(&dev)?;
        let w = b.to_device(&dev)?.t()?;
        let warm = x.matmul(&w)?;
        dev.synchronize()?;
        let mut times = Vec::new();
        for _ in 0..9 {
            let start = Instant::now();
            for _ in 0..16 {
                drop(std::hint::black_box(x.matmul(&w)?));
            }
            dev.synchronize()?;
            times.push(start.elapsed().as_secs_f64() * 1e6 / 16.);
        }
        times.sort_by(f64::total_cmp);
        let got = warm
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        let mut max = 0f32;
        let (mut err, mut norm) = (0f64, 0f64);
        let av = a.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        let bv = b.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        for r in [0, m / 2, m - 1] {
            for col in (0..n).step_by(13) {
                let v = av[r].iter().zip(&bv[col]).map(|(u, v)| u * v).sum::<f32>();
                let d = (got[r][col] - v).abs();
                assert!(d.is_finite());
                max = max.max(d);
                err += f64::from(d).powi(2);
                norm += f64::from(v).powi(2);
            }
        }
        let relative = (err / norm).sqrt();
        assert!(relative < if bf16 { 0.009 } else { 0.003 });
        println!("{m},{n},{k},{:.2},{max:.6},{relative:.6}", times[4]);
    }
    Ok(())
}
