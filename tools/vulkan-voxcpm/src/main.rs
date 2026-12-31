//! Read-only VoxCPM2 probe. No model downloads, reference audio or desktop state.
use candle_core::{Device, Error, Result, vulkan_backend::shaders};
use std::{env, path::PathBuf, time::Instant};
use talechime_voxcpm::{Model, Options, SAMPLE_RATE};

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let (Some(root), Some(target)) = (args.next(), args.next()) else {
        candle_core::bail!(
            "usage: vulkan-voxcpm <model dir> cpu|metal|vulkan [max_frames] [runs] [ordinal]"
        )
    };
    let mut number = |default| -> Result<usize> {
        args.next()
            .map(|s| s.parse().map_err(Error::wrap))
            .unwrap_or(Ok(default))
    };
    let frames = number(200)?;
    let runs = number(4)?;
    let ordinal = number(0)?;
    if runs == 0 {
        candle_core::bail!("expected at least one run")
    }
    let device = match target.as_str() {
        "cpu" => Device::Cpu,
        "metal" => Device::new_metal(ordinal)?,
        "vulkan" => {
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
            vk
        }
        _ => candle_core::bail!("unknown device {target}"),
    };
    let options = Options {
        max_frames: frames,
        measure_modules: env::var_os("VOX_PROFILE").is_some(),
        ..Options::default()
    };
    let text = env::var("VOX_TEXT").unwrap_or_else(|_| "你好，欢迎使用织声。".into());
    let now = Instant::now();
    let mut model = Model::load(&PathBuf::from(root), &device)?;
    device.synchronize()?;
    println!("{target} load={:?} {options:?}", now.elapsed());
    let mut warm = Vec::new();
    for run in 0..runs {
        let mut pcm = Vec::new();
        let mut first = None;
        let mut chunks = 0;
        let mut previous = 0.;
        let mut max_gap = 0f64;
        let mut extra_buffer = 0f64;
        let mut arrivals = Vec::new();
        let (products, fused) = shaders::projection_count();
        let before = shaders::native_exec_count();
        let submitted = shaders::submit_count();
        let (half, single) = shaders::sdpa_count();
        let start = Instant::now();
        let outcome = model.generate(&text, None, &options, &|| false, |samples| {
            let arrival = start.elapsed();
            let since_first = (arrival - *first.get_or_insert(arrival)).as_secs_f64();
            if chunks > 0 {
                max_gap = max_gap.max(since_first - previous);
                // Seconds of additional prebuffer needed for uninterrupted playback.
                extra_buffer =
                    extra_buffer.max(since_first - pcm.len() as f64 / SAMPLE_RATE as f64);
            }
            arrivals.push(arrival.as_millis());
            previous = since_first;
            chunks += 1;
            pcm.extend_from_slice(samples);
            Ok(())
        })?;
        device.synchronize()?;
        let elapsed = start.elapsed();
        let dispatch = shaders::native_exec_count() - before;
        let submits = shaders::submit_count() - submitted;
        let (h, s) = shaders::sdpa_count();
        let (sdpa_f16, sdpa_f32) = (h - half, s - single);
        if device.is_vulkan() && dispatch == 0 {
            candle_core::bail!("no Vulkan dispatch")
        }
        if pcm.is_empty() || !pcm.iter().all(|x| x.is_finite()) {
            candle_core::bail!("invalid PCM")
        }
        let rms =
            (pcm.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / pcm.len() as f64).sqrt();
        let peak = pcm.iter().fold(0f32, |a, x| a.max(x.abs()));
        if peak == 0. {
            candle_core::bail!("silent output")
        }
        let audio = pcm.len() as f64 / SAMPLE_RATE as f64;
        let rtf = elapsed.as_secs_f64() / audio;
        println!(
            "{target} run={run} {outcome:?} chunks={chunks} first={first:?} elapsed={elapsed:?} audio={audio:.3}s rtf={rtf:.4} rms={rms:.5} peak={peak:.5} dispatch={dispatch} submits={submits} sdpa_f16={sdpa_f16} sdpa_f32={sdpa_f32}"
        );
        let (p, f) = shaders::projection_count();
        println!(
            "dot={} swiglu={} max_gap_ms={:.1} extra_buffer_ms={:.1} arrivals_ms={arrivals:?}",
            p - products,
            f - fused,
            max_gap * 1000.,
            extra_buffer * 1000.
        );
        if options.measure_modules {
            println!("{:?}", model.timings());
        }
        if run > 0 {
            warm.push(rtf);
        }
        if run + 1 == runs
            && let Some(path) = env::var_os("VOX_PCM")
        {
            use std::io::Write;
            let mut out = std::io::BufWriter::new(std::fs::File::create_new(path)?);
            for value in pcm {
                out.write_all(&value.to_le_bytes())?;
            }
            out.flush()?;
        }
    }
    if !warm.is_empty() {
        warm.sort_by(f64::total_cmp);
        println!(
            "{target} warm median RTF={:.4}",
            (warm[(warm.len() - 1) / 2] + warm[warm.len() / 2]) / 2.
        );
    }
    Ok(())
}
