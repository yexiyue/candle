//! Explicit Vulkan calibration. A device captures its immutable policy when
//! constructed. The observation pass keeps shapes and counts, never tensors.
mod measure;
mod store;

use super::dispatch::{Projection, Variant};
use super::{qgpu, shaders, VulkanDevice, VulkanStorage};
use crate::{DType, Device, Layout, Result};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::future::{poll_fn, Future};
use std::path::Path;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex, OnceLock,
};
use std::time::{Duration, Instant};

/// A session policy. An observer only collects statistics on explicit request.
pub struct Plan {
    id: String,
    profile: Option<String>,
    entries: BTreeMap<String, String>,
    observations: Option<Mutex<HashMap<Projection, Observation>>>,
    trial: Option<(Variant, bool)>,
}

#[derive(Default, Clone)]
struct Observation {
    uses: u64,
    variants: Vec<Variant>,
}

thread_local! {
    static ACTIVE: RefCell<Arc<Plan>> = RefCell::new(Plan::baseline());
}

pub(super) fn current_plan() -> Arc<Plan> {
    ACTIVE.with(|current| current.borrow().clone())
}

/// Restores the previous policy on this thread, including during unwinding.
#[must_use]
pub struct PlanGuard(Arc<Plan>, std::marker::PhantomData<std::rc::Rc<()>>);
impl Drop for PlanGuard {
    fn drop(&mut self) {
        ACTIVE.with(|current| current.swap(&RefCell::new(self.0.clone())));
    }
}

/// Bind a plan only while polling the given local future. Other tasks on a
/// LocalSet cannot accidentally inherit it across a yield point.
pub async fn scope<F: Future>(plan: Arc<Plan>, future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    poll_fn(|cx| {
        let _guard = plan.enter();
        future.as_mut().poll(cx)
    })
    .await
}

impl VulkanDevice {
    /// Stable digest of the selected operator snapshot.
    pub fn plan_id(&self) -> &str {
        self.plan.id()
    }
}

impl Default for Plan {
    fn default() -> Self {
        Self {
            id: "baseline".into(),
            profile: None,
            entries: BTreeMap::new(),
            observations: None,
            trial: None,
        }
    }
}

impl Plan {
    /// No measurement, storage lookup or search on normal requests.
    pub fn baseline() -> Arc<Self> {
        static DEFAULT: OnceLock<Arc<Plan>> = OnceLock::new();
        DEFAULT.get_or_init(|| Arc::new(Self::default())).clone()
    }
    /// Collect bounded, anonymous projection statistics during calibration.
    pub fn observe() -> Arc<Self> {
        Arc::new(Self {
            observations: Some(Mutex::default()),
            ..Self::default()
        })
    }
    /// Bind for synchronous device creation. Use [scope] across await points.
    pub fn enter(self: &Arc<Self>) -> PlanGuard {
        PlanGuard(
            ACTIVE.with(|p| p.replace(self.clone())),
            std::marker::PhantomData,
        )
    }
    /// Load an immutable, hardware-bound snapshot by its digest.
    pub fn load(root: &Path, profile: &str, id: &str) -> Result<Arc<Self>> {
        let entries = store::load(root, profile, id)?;
        Ok(Arc::new(Self {
            entries,
            id: id.into(),
            profile: Some(profile.into()),
            ..Self::default()
        }))
    }
    /// Whether any candidate beat the default with sufficient evidence.
    pub fn has_overrides(&self) -> bool {
        !self.entries.is_empty()
    }
    /// Snapshot identity for model acceptance and derived-data caches.
    pub fn id(&self) -> &str {
        &self.id
    }
    pub(super) fn validate_device(&self, device: &VulkanDevice) -> Result<()> {
        if self.profile.is_some() && device.profile_key() != self.profile {
            crate::bail!("vulkan: execution plan belongs to a different device or driver")
        }
        Ok(())
    }
    pub(super) fn is_default(&self) -> bool {
        self.observations.is_none() && self.entries.is_empty() && self.trial.is_none()
    }
    pub(super) fn choose(
        &self,
        shape: Projection,
        mut allowed: impl Iterator<Item = Variant>,
    ) -> Variant {
        if let Some((variant, _)) = self.trial {
            return allowed.find(|v| *v == variant).unwrap_or(Variant::Default);
        }
        if let Some(stats) = &self.observations {
            if let Ok(mut map) = stats.lock() {
                if map.len() < 256 || map.contains_key(&shape) {
                    let entry = map.entry(shape).or_default();
                    entry.uses = entry.uses.saturating_add(1);
                    if entry.variants.is_empty() {
                        entry.variants.extend(allowed);
                    }
                }
            }
            return Variant::Default;
        }
        if let Some(tag) = self.entries.get(&shape.key()) {
            return allowed.find(|v| v.tag() == tag).unwrap_or(Variant::Default);
        }
        Variant::Default
    }

    /// Create a candidate snapshot without promoting it for use by any model.
    pub fn tune(&self, dev: &Device, root: &Path) -> Result<String> {
        self.tune_with_cancel(dev, root, &AtomicBool::new(false))
    }
    /// Like [Self::tune], checking cancellation before every new batch.
    pub fn tune_with_cancel(
        &self,
        dev: &Device,
        root: &Path,
        cancel: &AtomicBool,
    ) -> Result<String> {
        let vk = dev.as_vulkan_device()?;
        let profile = vk
            .profile_key()
            .ok_or_else(|| crate::Error::Msg("Vulkan device lacks a stable identity".into()))?;
        let _lease = Lease::acquire(vk)?;
        let observations = self
            .observations
            .as_ref()
            .ok_or_else(|| crate::Error::Msg("expected a Vulkan observation plan".into()))?;
        let mut jobs: Vec<_> = observations
            .lock()
            .map_err(|_| crate::Error::Msg("observation lock poisoned".into()))?
            .iter()
            .filter(|(_, v)| !v.variants.is_empty())
            .map(|(p, v)| (*p, v.clone()))
            .collect();
        jobs.sort_by_key(|(p, v)| (std::cmp::Reverse(p.work() * v.uses as u128), p.key(), p.m));
        let mut seen = std::collections::BTreeSet::new();
        let mut entries = BTreeMap::new();
        let mut budget = measure::Budget::new(Duration::from_secs(30), 200, MAX_BYTES);
        for (shape, counts) in jobs {
            if seen.len() == 5 {
                break;
            }
            if shape.workspace() > MAX_BYTES || !seen.insert(shape.key()) {
                continue;
            }
            let mut best = 0.;
            for candidate in counts.variants {
                let mut run = Trial {
                    dev: vk,
                    shape,
                    cancel,
                    budget: &mut budget,
                };
                if let Some(gain) = run.compare(candidate)? {
                    if gain > best {
                        best = gain;
                        entries.insert(shape.key(), candidate.tag().into());
                    }
                }
            }
        }
        budget.check(cancel.load(Ordering::Acquire))?;
        store::save(root, &profile, &entries)
    }
}

// One job per logical device, never hold this mutex during a driver call.
struct Lease(usize);
static BUSY: Mutex<Vec<usize>> = Mutex::new(Vec::new());
impl Lease {
    fn acquire(dev: &VulkanDevice) -> Result<Self> {
        let id = dev.ctx() as *const _ as usize;
        let mut busy = BUSY.lock().unwrap_or_else(|e| e.into_inner());
        if busy.contains(&id) {
            crate::bail!("Vulkan calibration already active")
        }
        busy.push(id);
        Ok(Self(id))
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        BUSY.lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&v| v != self.0);
    }
}

const MAX_BYTES: usize = 128 << 20;
impl Projection {
    fn work(self) -> u128 {
        self.m as u128 * self.n as u128 * self.k as u128
    }
    fn workspace(self) -> usize {
        // Inputs plus mirror, partial reductions, outputs and guard/reference bytes.
        let Self { m, n, k, .. } = self;
        (m + n)
            .saturating_mul(k)
            .saturating_mul(8)
            .saturating_add(m.saturating_mul(n).saturating_mul(16))
            .saturating_add(4 << 20)
    }
}

struct Trial<'a> {
    dev: &'a VulkanDevice,
    shape: Projection,
    budget: &'a mut measure::Budget,
    cancel: &'a AtomicBool,
}

impl Trial<'_> {
    fn compare(&mut self, candidate: Variant) -> Result<Option<f64>> {
        let Projection { m, n, k, dtype } = self.shape;
        let encode = |f: f32| match dtype {
            DType::BF16 => half::bf16::from_f32(f).to_ne_bytes(),
            _ => half::f16::from_f32(f).to_ne_bytes(),
        };
        // A signed selector in each row gives an exact independent host
        // oracle for every output, including partial tiles and padded rows.
        let weight =
            |i: usize| ((i.wrapping_mul(13).wrapping_add(i / 127) % 127) as f32 - 63.) / 64.;
        let mut x = vec![0u8; 2 * m * k];
        let mut expected = Vec::with_capacity(2 * m * n);
        for row in 0..m {
            let j = (row * 61 + k - 1) % k;
            let sign = if row % 2 == 0 { 1. } else { -1. };
            let start = 2 * (row * k + j);
            x[start..start + 2].copy_from_slice(&encode(sign));
            for col in 0..n {
                expected.extend(encode(sign * weight(col * k + j)));
            }
        }
        let weights: Vec<u8> = (0..n * k).flat_map(|i| encode(weight(i))).collect();
        let mut lhs = self.dev.upload_bytes(&x, m * k, dtype)?;
        let rhs = self.dev.upload_bytes(&weights, n * k, dtype)?;
        let xl = Layout::contiguous((m, k));
        let wl = Layout::contiguous((n, k)).transpose(0, 1)?;
        let mut run = |variant: Variant, checking: bool| -> Result<Option<Duration>> {
            self.budget
                .take(self.shape.workspace(), self.cancel.load(Ordering::Acquire))?;
            lhs.device.plan = Arc::new(Plan {
                trial: Some((variant, checking)),
                ..Plan::default()
            });
            shaders::flush(self.dev)?;
            let start = Instant::now();
            let Some(y) = qgpu::dense_matmul(&lhs, &rhs, (1, m, n, k), &xl, &wl)? else {
                return Ok(None);
            };
            shaders::flush(self.dev)?;
            let elapsed = start.elapsed();
            if checking {
                let raw = y.as_bytes()?;
                let Some(checked) = raw.get(..expected.len() + GUARD.len()) else {
                    return Ok(None);
                };
                let (actual, tail) = checked.split_at(expected.len());
                if !measure::guards_ok(&GUARD, tail)
                    || !measure::verify(dtype, &expected, actual, 0., 0.)
                {
                    return Ok(None);
                }
            }
            Ok(Some(elapsed))
        };
        if run(Variant::Default, true)?.is_none() || run(candidate, true)?.is_none() {
            return Ok(None);
        }
        let mut pairs = Vec::new();
        for reverse in [false, true, false, true] {
            let (a, b) = if reverse {
                (candidate, Variant::Default)
            } else {
                (Variant::Default, candidate)
            };
            let (Some(x), Some(y)) = (run(a, false)?, run(b, false)?) else {
                return Ok(None);
            };
            pairs.push(if reverse { (y, x) } else { (x, y) });
        }
        Ok(measure::score(&pairs))
    }
}

const GUARD: [u8; 32] = [0xa5; 32];

// Validation alone uses a trailing canary in a distinct allocation. Ordinary
// inference and the timed rounds use the production placement and pool.
pub(super) fn prepare_output(out: &mut VulkanStorage) -> Result<()> {
    if let Some((_, true)) = out.device.plan.trial {
        let dtype = out.dtype;
        let n = out.numel;
        let mut guarded = out
            .device
            .alloc_buffer(n + GUARD.len() / dtype.size_in_bytes(), dtype)?;
        let (data, tail) = guarded
            .as_bytes_mut()?
            .split_at_mut(n * dtype.size_in_bytes());
        data.copy_from_slice(&measure::sentinel(dtype, data)?);
        tail[..GUARD.len()].copy_from_slice(&GUARD);
        guarded.numel = n;
        *out = guarded;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_device_bindings_are_scoped() {
        let ordinary = current_plan();
        {
            let observed = Plan::observe();
            let _outer = observed.enter();
            {
                let _inner = ordinary.enter();
                assert!(Arc::ptr_eq(&current_plan(), &ordinary));
            }
            assert!(Arc::ptr_eq(&current_plan(), &observed));
        }
        assert!(Arc::ptr_eq(&current_plan(), &ordinary));
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn projection_search_preserves_the_live_session() -> Result<()> {
        let observer = Plan::observe();
        let dev = {
            let _guard = observer.enter();
            Device::new_vulkan(0)?
        };
        let vk = dev.as_vulkan_device()?;
        let profile = vk
            .profile_key()
            .expect("stable device identity required for calibration");
        let x = crate::Tensor::zeros((1, 512), DType::F16, &dev)?;
        let w = crate::Tensor::ones((1024, 512), DType::F16, &dev)?.t()?;
        let y = x.matmul(&w)?;
        dev.synchronize()?;
        assert!(!observer
            .observations
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty());
        let root = std::env::temp_dir().join(format!(
            "candle-vk-test-{}-{}",
            std::process::id(),
            rand::random::<u64>()
        ));
        let cancelled = AtomicBool::new(true);
        assert!(observer.tune_with_cancel(&dev, &root, &cancelled).is_err());
        assert!(!root.exists());
        let id = observer.tune(&dev, &root)?;
        let accepted = Plan::load(&root, &profile, &id)?;
        assert!(Plan::load(&root, "another device", &id).is_err());
        let tuned = {
            let _guard = accepted.enter();
            Device::new_vulkan(0)?
        };
        assert_eq!(tuned.as_vulkan_device()?.plan_id(), id);
        assert_eq!(vk.plan_id(), "baseline");
        assert!(y.to_vec2::<half::f16>()?[0]
            .iter()
            .all(|v| v.to_f32() == 0.));
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn measured_variants_write_complete_outputs() -> Result<()> {
        let dev = Device::new_vulkan(0)?;
        let vk = dev.as_vulkan_device()?;
        let mut budget = measure::Budget::new(Duration::from_secs(30), 120, MAX_BYTES);
        let cancel = AtomicBool::new(false);
        for (m, variant) in [
            (1, Variant::WideVector),
            (22, Variant::SerialK),
            (126, Variant::Short),
            (126, Variant::Tile32),
        ] {
            let shape = Projection {
                m,
                n: 1024,
                k: 512,
                dtype: DType::F16,
            };
            let before = budget.remaining;
            let mut trial = Trial {
                dev: vk,
                shape,
                budget: &mut budget,
                cancel: &cancel,
            };
            trial.compare(variant)?;
            assert_eq!(
                before - budget.remaining,
                10,
                "{variant:?} did not pass output validation"
            );
        }
        Ok(())
    }
}
