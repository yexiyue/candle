//! Isolate weight products from the complete generation benchmark.
//! Inputs are deterministic synthetic activations. Weights are read from the two real GGUF files.
use candle_core::{
    DType, Device, Module, Result, Tensor,
    quantized::{GgmlDType, QMatMul, gguf_file::Content},
    vulkan_backend::shaders,
};
use std::{fs::File, path::PathBuf, time::Instant};

fn main() -> Result<()> {
    let Some(root) = std::env::args_os().nth(1).map(PathBuf::from) else {
        candle_core::bail!("usage: projections <model dir>")
    };
    let vk = Device::new_vulkan(0)?;
    println!("Vulkan {}", vk.as_vulkan_device()?.name());
    if vk.as_vulkan_device()?.is_cpu_device() {
        candle_core::bail!("expected a hardware Vulkan adapter")
    }
    let devices = [
        Device::Cpu,
        vk,
        #[cfg(feature = "metal")]
        Device::new_metal(0)?,
    ];
    for (filename, keys) in [
        (
            "VoxCPM2-BaseLM-Q8_0.gguf",
            &[
                ("blk.0.ffn_gate.weight", 1),
                ("blk.0.ffn_gate.weight", 16),
                ("blk.0.ffn_gate.weight", 128),
            ][..],
        ),
        (
            "VoxCPM2-Acoustic-F16.gguf",
            &[
                ("locenc.blk.0.ffn_gate.weight", 5),
                ("locdit.blk.0.attn_k.weight", 22),
                ("locdit.blk.0.ffn_gate.weight", 22),
            ][..],
        ),
    ] {
        let mut file = File::open(root.join(filename))?;
        let content = Content::read(&mut file)?;
        for &(key, m) in keys {
            let mut reference = Vec::<f32>::new();
            for dev in &devices {
                let q = content.tensor(&mut file, key, dev)?;
                let (n, k) = q.shape().dims2()?;
                let (layer, dt) = match q.dtype() {
                    GgmlDType::Q8_0 => (QMatMul::QTensor(q.into()), DType::F32),
                    GgmlDType::F16 => {
                        let dt = if dev.is_cpu() { DType::F32 } else { DType::F16 };
                        (QMatMul::Tensor(q.dequantize(dev)?.to_dtype(dt)?), dt)
                    }
                    dt => candle_core::bail!("unexpected weight type {dt:?}"),
                };
                let input: Vec<_> = (0..m * k)
                    .map(|i| ((i * 569 % 1021) as f32 - 510.) / 512.)
                    .collect();
                let x = Tensor::from_vec(input, (m, k), dev)?.to_dtype(dt)?;
                // Warm the shader and any weight mirror before collecting five samples.
                for _ in 0..3 {
                    layer.forward(&x)?;
                    dev.synchronize()?;
                }
                let mut times = Vec::new();
                let mut out = None;
                let before = shaders::native_exec_count();
                for _ in 0..5 {
                    let start = Instant::now();
                    for _ in 0..10 {
                        out = Some(layer.forward(&x)?);
                    }
                    dev.synchronize()?;
                    times.push(start.elapsed() / 10);
                }
                let dispatch = shaders::native_exec_count() - before;
                times.sort_unstable();
                let y = out
                    .unwrap()
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                if y.len() != m * n || !y.iter().all(|v| v.is_finite()) {
                    candle_core::bail!("invalid projection")
                }
                if dev.is_cpu() {
                    reference.clone_from(&y);
                }
                let energy = reference.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
                let err = reference
                    .iter()
                    .zip(y)
                    .map(|(&a, b)| f64::from(a - b).powi(2))
                    .sum::<f64>();
                let relative_l2 = (err / energy).sqrt();
                if !relative_l2.is_finite() || relative_l2 > 0.02 {
                    candle_core::bail!(
                        "{key} {m}x{k}x{n} projection relative L2 {relative_l2} exceeds 2%"
                    )
                }
                println!(
                    "{key} {m}x{k}x{n} {:?} {dt:?} median={:?} dispatch/50={dispatch} relative_l2={:.6}",
                    dev.location(),
                    times[2],
                    (err / energy).sqrt()
                );
            }
        }
    }
    Ok(())
}
