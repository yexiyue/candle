//! Host-side checks for an explicit calibration job. No queue or model state.
use crate::{DType, Result};
use std::time::{Duration, Instant};

pub(super) struct Budget {
    started: Instant,
    time: Duration,
    pub(super) remaining: usize,
    max_workspace: usize,
}

impl Budget {
    pub(super) fn new(time: Duration, max_runs: usize, max_workspace: usize) -> Self {
        Self {
            started: Instant::now(),
            time,
            remaining: max_runs,
            max_workspace,
        }
    }

    /// Call again after waiting and before publishing. The last allowed run may finish.
    pub(super) fn check(&self, cancelled: bool) -> Result<()> {
        if cancelled {
            crate::bail!("vulkan: calibration cancelled")
        }
        if self.started.elapsed() >= self.time {
            crate::bail!("vulkan: calibration timed out")
        }
        Ok(())
    }

    /// Charge one submission, including warmups. Workspace is peak live scratch in bytes.
    pub(super) fn take(&mut self, workspace: usize, cancelled: bool) -> Result<()> {
        self.check(cancelled)?;
        if workspace > self.max_workspace {
            crate::bail!("vulkan: calibration workspace limit exceeded")
        }
        if self.remaining == 0 {
            crate::bail!("vulkan: calibration run limit reached")
        }
        self.remaining -= 1;
        Ok(())
    }
}

fn valid_output(dtype: DType, bytes: &[u8]) -> bool {
    (dtype.is_int() || matches!(dtype, DType::F16 | DType::BF16 | DType::F32 | DType::F64))
        && !bytes.is_empty()
        && bytes.len().is_multiple_of(dtype.size_in_bytes())
}

/// Reset the entire destination before each run. All ones is NaN for every
/// supported float. Complement each integer byte to detect partial writes.
pub(super) fn sentinel(dtype: DType, expected: &[u8]) -> Result<Vec<u8>> {
    if !valid_output(dtype, expected) {
        crate::bail!("vulkan: invalid calibration reference")
    }
    Ok(if dtype.is_int() {
        expected.iter().map(|byte| !byte).collect()
    } else {
        vec![0xff; expected.len()]
    })
}

/// Check each red zone or preserved region separately, including padding.
pub(super) fn guards_ok(before: &[u8], after: &[u8]) -> bool {
    !before.is_empty() && before == after
}

/// Compare only the logical output, in native byte order. The caller supplies
/// the operator's predeclared tolerances. Indices and masks always match exactly.
pub(super) fn verify(dtype: DType, expected: &[u8], actual: &[u8], atol: f64, rtol: f64) -> bool {
    if expected.len() != actual.len() || !valid_output(dtype, expected) {
        return false;
    }
    if dtype.is_int() {
        return guards_ok(expected, actual);
    }
    if !atol.is_finite() || !rtol.is_finite() || atol < 0.0 || rtol < 0.0 {
        return false;
    }
    let close = |want: f64, got: f64| {
        let limit = atol + rtol * want.abs();
        want.is_finite() && got.is_finite() && limit.is_finite() && (got - want).abs() <= limit
    };
    fn compare<const N: usize>(
        a: &[u8],
        b: &[u8],
        decode: impl Fn([u8; N]) -> f64,
        close: impl Fn(f64, f64) -> bool,
    ) -> bool {
        a.as_chunks::<N>()
            .0
            .iter()
            .zip(b.as_chunks::<N>().0)
            .all(|(&x, &y)| close(decode(x), decode(y)))
    }
    match dtype {
        DType::F16 => compare(
            expected,
            actual,
            |b| half::f16::from_bits(u16::from_ne_bytes(b)).to_f64(),
            close,
        ),
        DType::BF16 => compare(
            expected,
            actual,
            |b| half::bf16::from_bits(u16::from_ne_bytes(b)).to_f64(),
            close,
        ),
        DType::F32 => compare(expected, actual, |b| f32::from_ne_bytes(b) as f64, close),
        DType::F64 => compare(expected, actual, f64::from_ne_bytes, close),
        _ => false,
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let mid = values.len() / 2;
    (values[(values.len() - 1) / 2] + values[mid]) * 0.5
}

fn stats(mut times: Vec<f64>) -> (f64, f64) {
    let center = median(&mut times);
    for t in &mut times {
        *t = (*t - center).abs();
    }
    (center, median(&mut times) / center)
}

/// Score verified, post-warmup (baseline, candidate) pairs from one clock
/// and batch size. Keep the default on insufficient evidence. Higher wins.
pub(super) fn score(pairs: &[(Duration, Duration)]) -> Option<f64> {
    if pairs.len() < 3 || pairs.iter().any(|(a, b)| a.is_zero() || b.is_zero()) {
        return None;
    }
    let (base, base_noise) = stats(pairs.iter().map(|p| p.0.as_nanos() as f64).collect());
    let (trial, trial_noise) = stats(pairs.iter().map(|p| p.1.as_nanos() as f64).collect());
    // Separate medians can suggest a win even when most adjacent trials lost.
    let mut paired: Vec<_> = pairs
        .iter()
        .map(|(a, b)| {
            let a = a.as_nanos() as f64;
            (a - b.as_nanos() as f64) / a
        })
        .collect();
    let gain = ((base - trial) / base).min(median(&mut paired));
    (gain > 0.05 && gain > base_noise.max(trial_noise)).then_some(gain)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_checks_before_submitting_and_after_waiting() {
        let mut budget = Budget::new(Duration::from_secs(60), 2, 64);
        assert!(budget.take(65, false).is_err());
        budget.take(64, false).unwrap();
        budget.take(64, false).unwrap();
        budget.check(false).unwrap();
        assert!(budget.take(0, false).is_err());
        assert!(budget.check(true).is_err());
        let mut cancelled = Budget::new(Duration::MAX, 1, 0);
        assert!(cancelled.take(0, true).is_err());
        let mut expired = Budget::new(Duration::ZERO, 1, 0);
        assert!(expired.check(false).is_err());
        assert!(expired.take(0, false).is_err());
    }

    #[test]
    fn exact_indices_and_regions_detect_even_one_omitted_byte() {
        for dtype in [DType::U8, DType::U32, DType::I16, DType::I32, DType::I64] {
            let expected = [0, 0xff, 0x55, 0xaa, 3, 4, 5, 6];
            let mut actual = sentinel(dtype, &expected).unwrap();
            actual[..7].copy_from_slice(&expected[..7]);
            assert!(!verify(dtype, &expected, &actual, 100.0, 100.0));
            assert!(!guards_ok(&expected, &actual));
            actual[7] = expected[7];
            assert!(guards_ok(&expected, &actual));
            assert!(verify(dtype, &expected, &actual, 0.0, 0.0));
        }
        assert!(!guards_ok(&[], &[]));
        assert!(!guards_ok(&[1, 2], &[1]));
    }

    #[test]
    fn fresh_float_sentinel_catches_missing_last_row() {
        for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
            let width = dtype.size_in_bytes();
            let reference = vec![0; 2 * width];
            let mut output = sentinel(dtype, &reference).unwrap();
            output[..width].fill(0);
            assert!(!verify(dtype, &reference, &output, 1.0, 1.0));
            assert!(!verify(dtype, &output, &output, 0.0, 0.0));
            output[width..].fill(0);
            assert!(verify(dtype, &reference, &output, 0.0, 0.0));
        }
    }

    #[test]
    fn tolerances_are_relative_to_the_reference_and_require_finite_values() {
        let check = |a: f32, b: f32, atol, rtol| {
            verify(DType::F32, &a.to_ne_bytes(), &b.to_ne_bytes(), atol, rtol)
        };
        assert!(check(-2., -2.375, 0.125, 0.125));
        assert!(!check(-2., -2.4, 0.125, 0.125));
        assert!(!check(0., 0.001, 0., 1.));
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(!check(bad, bad, 1., 1.));
            assert!(!check(1., bad, 1., 1.));
        }
        for bad in [-1., f64::INFINITY, f64::NAN] {
            assert!(!check(1., 1., bad, 0.));
            assert!(!check(1., 1., 0., bad));
        }
    }

    #[test]
    fn half_precision_tolerance_uses_the_declared_format() {
        let a = 0x3f80_u16.to_ne_bytes();
        let b = 0x3f81_u16.to_ne_bytes();
        // One increment is 2^-10 for F16 and 2^-7 for BF16 at these bit patterns.
        assert!(verify(DType::F16, &a, &b, 0.001, 0.));
        assert!(!verify(DType::BF16, &a, &b, 0.001, 0.));
    }

    #[test]
    fn malformed_or_unsupported_outputs_fail_closed() {
        for (dtype, n) in [(DType::F32, 0), (DType::U32, 3), (DType::F4, 1)] {
            let bytes = vec![0; n];
            assert!(sentinel(dtype, &bytes).is_err());
            assert!(!verify(dtype, &bytes, &bytes, 0., 0.));
        }
        assert!(!verify(DType::F32, &[0; 4], &[0; 8], 0., 0.));
    }

    fn pair(a: u64, b: u64) -> (Duration, Duration) {
        (Duration::from_nanos(a), Duration::from_nanos(b))
    }

    #[test]
    fn strict_gain_and_reliable_timing_required() {
        assert_eq!(score(&[pair(100, 50); 2]), None);
        assert_eq!(score(&[pair(0, 1), pair(100, 50), pair(100, 50)]), None);
        assert_eq!(score(&[pair(100, 0); 3]), None);
        assert_eq!(score(&[pair(100, 105); 3]), None);
        assert_eq!(score(&[pair(100, 95); 3]), None);
        assert_eq!(score(&[pair(100, 94); 3]), Some(0.06));
    }

    #[test]
    fn reject_noise_on_either_side_and_misleading_unpaired_medians() {
        assert_eq!(score(&[pair(90, 90), pair(100, 90), pair(110, 90)]), None);
        assert_eq!(score(&[pair(100, 70), pair(100, 90), pair(100, 110)]), None);
        assert_eq!(score(&[pair(100, 101), pair(112, 85), pair(80, 81)]), None);
    }

    #[test]
    fn median_resists_an_outlier_and_averages_the_middle_pair() {
        let stable = score(&[pair(100, 80), pair(100, 2000), pair(100, 80)]);
        assert_eq!(stable, Some(0.2));
        let faster = score(&[pair(100, 64), pair(100, 65), pair(100, 75), pair(100, 76)]);
        assert!((faster.unwrap() - 0.3).abs() < f64::EPSILON);
    }
}
