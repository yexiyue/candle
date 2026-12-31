//! Offline correctness and warm latency probe for a sibling TaleChime checkout.
use candle_core::{Device, IndexOp, Result, vulkan_backend::shaders};
use std::{path::PathBuf, time::Instant};
use talechime_kokoro::{Model, Trace, frontend::Frontend};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let (Some(root), Some(voice)) = (args.next(), args.next()) else {
        candle_core::bail!(
            "usage: vulkan-kokoro <kokoro directory> <voice.safetensors> [gpu index]"
        )
    };
    let ordinal = match args.next() {
        None => 0,
        Some(arg) => arg
            .to_string_lossy()
            .parse()
            .map_err(candle_core::Error::wrap)?,
    };
    let root = PathBuf::from(root);
    let ph = Frontend::load(&root.join("misaki-zh-v1"))?.phonemes("你好，欢迎使用织声。")?;
    let root = root.join("runtime-v3");
    let vk = Device::new_vulkan(ordinal)?;
    let gpu = vk.as_vulkan_device()?;
    println!(
        "{} ({}) general native kernels={}",
        gpu.name(),
        gpu.device_type(),
        gpu.native_kernels_enabled()
    );
    if gpu.is_cpu_device() {
        candle_core::bail!("a hardware Vulkan adapter is required")
    }
    let mut reference = Vec::new();
    for device in [Device::Cpu, vk] {
        let model = Model::load(
            &root.join("model.safetensors"),
            &root.join("config.json"),
            &device,
        )?;
        let index = ph
            .chars()
            .count()
            .checked_sub(1)
            .ok_or_else(|| candle_core::Error::Msg("empty phonemes".into()))?;
        let voices = candle_core::safetensors::load(&voice, &device)?;
        let style = voices
            .get("voice")
            .ok_or_else(|| candle_core::Error::Msg("missing voice tensor".into()))?
            .i(index)?
            .reshape((1, 256))?;
        let ids = model.token_ids(&ph)?;
        let mut warm = Vec::new();
        for run in 0..=5 {
            let before = shaders::native_exec_count();
            let timer = Instant::now();
            let out = model.forward(
                &ids,
                &style,
                &Default::default(),
                None,
                &mut Trace::default(),
            )?;
            let samples = out.audio.flatten_all()?.to_vec1::<f32>()?;
            let elapsed = timer.elapsed();
            let count = shaders::native_exec_count() - before;
            println!(
                "{:?} run={run} samples={} dispatch={count} elapsed={elapsed:?}",
                device.location(),
                samples.len()
            );
            if run > 0 {
                warm.push(elapsed);
            }
            if !samples.iter().all(|x| x.is_finite()) || !samples.iter().any(|x| x.abs() > 0.01) {
                candle_core::bail!("non-finite or silent output")
            }
            if device.is_cpu() {
                reference = samples;
            } else {
                if count == 0 || samples.len() != reference.len() {
                    candle_core::bail!("missing GPU dispatch or sample count mismatch")
                }
                let energy = reference.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
                let err = reference
                    .iter()
                    .zip(&samples)
                    .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
                    .sum::<f64>();
                println!("waveform relative L2={:.8}", (err / energy).sqrt());
            }
        }
        warm.sort_unstable();
        println!("{:?} warm median={:?}", device.location(), warm[2]);
    }
    Ok(())
}
