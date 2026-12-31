//! Offline, serial, whole-utterance benchmark. Supply a new output directory.
use anyhow::{Result, ensure};
use std::{env, fs, path::Path, time::Instant};
use talechime_omnivoice::{
    DeviceSpec, RuntimeOptions, contracts::GenerationRequest, pipeline::Pipeline,
};
use talechime_qwen3_tts::{Language, Qwen3TTS, Speaker, SynthesisOptions};
use talechime_voxcpm::{Model, Options, SAMPLE_RATE};

fn bench(
    out: &Path,
    runs: usize,
    mut synth: impl FnMut() -> Result<(Vec<f32>, u32)>,
) -> Result<()> {
    for run in 0..=runs {
        #[cfg(feature = "vulkan")]
        use candle_core::vulkan_backend::shaders;
        #[cfg(feature = "vulkan")]
        let (before, submits, waits, ff, sdpa) = (
            shaders::native_exec_count(),
            shaders::submit_count(),
            shaders::host_wait_count(),
            shaders::projection_count().1,
            shaders::sdpa_count(),
        );
        let start = Instant::now();
        let (samples, rate) = synth()?;
        let seconds = start.elapsed().as_secs_f64();
        #[cfg(feature = "vulkan")]
        if env::var("TTS_DEVICE").as_deref() == Ok("vulkan") {
            let dispatch = shaders::native_exec_count() - before;
            ensure!(dispatch > 0);
            let (h, s) = shaders::sdpa_count();
            eprintln!(
                "dispatch={dispatch} submits={} host_waits={} projection={} sdpa={}",
                shaders::submit_count() - submits,
                shaders::host_wait_count() - waits,
                shaders::projection_count().1 - ff,
                h + s - sdpa.0 - sdpa.1
            );
        }
        let audio = samples.len() as f64 / f64::from(rate);
        ensure!(
            rate > 0 && samples.iter().all(|x| x.is_finite()) && samples.iter().any(|x| *x != 0.)
        );
        println!(
            "run={run} rate={rate} samples={} elapsed={seconds:.6} audio={audio:.6} rtf={:.6}",
            samples.len(),
            seconds / audio
        );
        fs::write(
            out.join(format!("{run}.f32")),
            samples
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
    }
    Ok(())
}

mod vox_quality;

fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    ensure!(
        args.len() == 5,
        "usage: metal-tts vox|qwen|omni MODEL_DIR OUTPUT_DIR WARM_RUNS"
    );
    let runs = args[4].parse()?;
    let root = Path::new(&args[2]);
    let out = Path::new(&args[3]);
    let text = env::var("TTS_TEXT").unwrap_or_else(|_| "你好，欢迎使用织声。".into());
    fs::create_dir(out)?;
    let spec = match env::var("TTS_DEVICE").as_deref().unwrap_or("metal") {
        "cpu" if args[1] == "vox" => DeviceSpec::Cpu,
        "metal" => DeviceSpec::Metal,
        #[cfg(feature = "vulkan")]
        "vulkan" => DeviceSpec::Vulkan,
        #[cfg(feature = "cuda")]
        "cuda" => DeviceSpec::Cuda(0),
        _ => anyhow::bail!("unknown or disabled device"),
    };
    eprintln!("device={spec:?}");
    match args[1].as_str() {
        "vox" => {
            let device = spec.resolve()?;
            let mut model = Model::load(root, &device)?;
            let (seed, reference) = vox_quality::settings(&mut model)?;
            let options = Options {
                seed,
                max_frames: 200,
                ..Default::default()
            };
            device.synchronize()?;
            bench(out, runs, || {
                let mut pcm = vec![];
                let outcome =
                    model.generate(&text, reference.as_ref(), &options, &|| false, |chunk| {
                        pcm.extend_from_slice(chunk);
                        Ok(())
                    })?;
                device.synchronize()?;
                eprintln!("{outcome:?}");
                Ok((pcm, SAMPLE_RATE))
            })
        }
        "qwen" => {
            let model = Qwen3TTS::from_pretrained(&args[2], spec.resolve()?)?;
            model.device().synchronize()?;
            bench(out, runs, || {
                let audio = model.synthesize_with_voice(
                    &text,
                    Speaker::Vivian,
                    Language::Chinese,
                    Some(SynthesisOptions {
                        seed: Some(42),
                        ..Default::default()
                    }),
                )?;
                model.device().synchronize()?;
                Ok((audio.samples, audio.sample_rate))
            })
        }
        "omni" => {
            let seed = env::var_os("TTS_OMNI_SEED")
                .map(|s| s.to_string_lossy().parse::<u64>())
                .transpose()?
                .unwrap_or(42);
            let options = RuntimeOptions::for_resolved_files()
                .with_device(spec)
                .with_seed(seed);
            eprintln!("OmniVoice {:?}", options.resolve_dtype());
            let root = root.canonicalize()?;
            let files = [
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "audio_tokenizer/config.json",
                "audio_tokenizer/model.safetensors",
                "audio_tokenizer/preprocessor_config.json",
                "audio_tokenizer/LICENSE",
            ]
            .into_iter()
            .map(|p| (p.into(), root.join(p)))
            .collect();
            let artifacts = talechime_omnivoice::artifacts::RuntimeArtifacts::from_files(&files)?;
            let model = Pipeline::from_runtime_artifacts(options, artifacts)?;
            let mut request = GenerationRequest::new_text_only(&text).with_language("zh");
            let mode = match (
                env::var_os("TTS_OMNI_INSTRUCT"),
                env::var_os("TTS_OMNI_REF_WAV"),
                env::var_os("TTS_OMNI_REF_TEXT"),
            ) {
                (None, None, None) => "auto",
                (Some(_), None, None) => {
                    let style = env::var("TTS_OMNI_INSTRUCT")?;
                    ensure!(!style.trim().is_empty(), "empty OmniVoice instruction");
                    request = request.with_instruct(style);
                    "design"
                }
                (None, Some(path), Some(_)) => {
                    use talechime_omnivoice::contracts::ReferenceAudioInput;
                    let transcript = env::var("TTS_OMNI_REF_TEXT")?;
                    ensure!(!transcript.trim().is_empty(), "empty OmniVoice transcript");
                    request = request
                        .with_ref_audio(ReferenceAudioInput::from_path(path))
                        .with_ref_text(transcript);
                    "reference"
                }
                _ => anyhow::bail!(
                    "use either OmniVoice instruction or reference WAV with transcript"
                ),
            };
            eprintln!("omnivoice seed={seed} conditioning={mode}");
            bench(out, runs, || {
                model.set_seed(seed)?;
                let mut result = model.generate_unit(&request)?;
                ensure!(result.len() == 1);
                let audio = result.remove(0);
                Ok((audio.samples, audio.sample_rate))
            })
        }
        _ => anyhow::bail!("unknown model"),
    }
}
