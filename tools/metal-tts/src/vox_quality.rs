//! Optional controls for CPU/GPU listening comparisons. Keep the historical
//! unconditioned seed as the default for the performance benchmark.
use anyhow::{Context, Result, ensure};
use std::{env, fs};
use talechime_voxcpm::{Model, Options, Reference};

fn read_pcm(data: &[u8]) -> Result<Vec<f32>> {
    ensure!(
        !data.is_empty() && data.len().is_multiple_of(4) && !data.starts_with(b"RIFF"),
        "expected nonempty headerless 16 kHz mono f32le reference PCM"
    );
    let samples: Vec<_> = data
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    ensure!(
        samples.iter().all(|v| v.is_finite()) && samples.iter().any(|&v| v != 0.),
        "reference PCM must be finite and non-silent"
    );
    Ok(samples)
}

fn optional(name: &str) -> Result<Option<String>> {
    env::var_os(name)
        .map(|v| {
            v.into_string()
                .ok()
                .with_context(|| format!("invalid UTF-8 in {name}"))
        })
        .transpose()
}

pub(super) fn settings(model: &mut Model) -> Result<(u64, Option<Reference>)> {
    let seed = optional("TTS_VOX_SEED")?
        .map(|s| s.parse::<u64>().context("invalid TTS_VOX_SEED"))
        .transpose()?
        .unwrap_or_else(|| Options::default().seed);
    let transcript = optional("TTS_VOX_REF_TEXT")?;
    let path = env::var_os("TTS_VOX_REF_F32");
    ensure!(
        path.is_some() || transcript.is_none(),
        "TTS_VOX_REF_TEXT requires TTS_VOX_REF_F32"
    );
    let mode = match (&path, &transcript) {
        (None, _) => "none",
        (Some(_), None) => "reference",
        (Some(_), Some(_)) => "continuation",
    };
    eprintln!("voxcpm seed={seed} conditioning={mode}");
    let reference = if let Some(path) = path {
        let pcm = read_pcm(&fs::read(path).context("reading TTS_VOX_REF_F32")?)?;
        Some(model.reference(&pcm, transcript, &|| false)?)
    } else {
        None
    };
    Ok((seed, reference))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_format_and_signal() {
        assert_eq!(read_pcm(&0.25f32.to_le_bytes()).unwrap(), vec![0.25]);
        for invalid in [
            &[][..],
            &[1, 2, 3],
            b"RIFF",
            &[0; 4],
            &f32::NAN.to_le_bytes(),
        ] {
            assert!(read_pcm(invalid).is_err());
        }
    }
}
