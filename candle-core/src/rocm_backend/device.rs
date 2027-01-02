// Adapted for the Candle TTS fork from Qntology 70bb874. See rocm/NOTICE.
use super::kernels::Module;
use super::utils::{elem_bytes, LaunchArgs};
use super::{RocmError, RocmStorage, WrapErr};
use crate::backend::BackendDevice;
use crate::cpu_backend::CpuDevice;
use crate::{CpuStorage, DType, DeviceLocation, Result, Shape};
use hip_runtime::blas::{GemmType, RocBlas};
use hip_runtime::device::{GpuArch, HipDevice};
use hip_runtime::error::HipError;
use hip_runtime::memory::DeviceBuffer;
use hip_runtime::module::HipModule;
use hip_sys::hip_runtime::hipFunction_t;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

/// RAII lease over a named per-device workspace buffer. Keeps the workspace mutex locked until
/// all kernel launches referencing the pointer have been queued on the NULL compute stream,
/// preventing concurrent threads from aliasing, reallocating, or releasing the buffer mid-use.
pub(crate) struct WorkspaceLease<'a> {
    _guard: MutexGuard<'a, HashMap<&'static str, DeviceBuffer<u8>>>,
    ptr: *mut u8,
}

impl WorkspaceLease<'_> {
    #[inline]
    pub(crate) fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }
}

struct RngState {
    seed: Option<u64>,
    rng: Option<rand::rngs::StdRng>,
}

/// Which implementation runs the GEMMs (matmul, quantized matmul) of a device.
///
/// rocBLAS is enabled only after an isolated test on this adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmBackend {
    RocBlas,
    Hip,
}

impl GemmBackend {
    pub fn name(self) -> &'static str {
        match self {
            Self::RocBlas => "rocblas",
            Self::Hip => "hip",
        }
    }
}

/// One GEMM in BLAS (column-major) terms: `C = op(A) * op(B)` (alpha = 1, beta = 0), with
/// `C` of size `m x n` and `k` the inner dimension.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GemmCall {
    pub ty: GemmType,
    pub transa: bool,
    pub transb: bool,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub a: *const c_void,
    pub lda: usize,
    pub stride_a: i64,
    pub b: *const c_void,
    pub ldb: usize,
    pub stride_b: i64,
    pub c: *mut c_void,
    pub ldc: usize,
    pub stride_c: i64,
    pub batch: usize,
    /// `false` uses the non batched rocBLAS entry point (`rocblas_sgemm`, F32 only).
    pub batched: bool,
}

/// Result of [`RocmDevice::gemm`].
#[derive(Debug)]
pub(crate) enum GemmOutcome {
    Done,
    /// The HIP GEMM kernel cannot be loaded on this GPU (kernels built for other targets).
    NoKernel(String),
}

/// Runtime and build information of a ROCm device, see [`RocmDevice::runtime_info`].
#[derive(Debug, Clone)]
pub struct RocmRuntimeInfo {
    /// Version of the loaded HIP runtime, e.g. `7.2.x` (ROCm 7.2) or `7.16.0` (ROCm 10.1).
    pub hip_version: Option<hip_runtime::track::HipVersion>,
    /// ROCm track of the loaded runtime (`legacy` or `core`).
    pub runtime_track: Option<hip_runtime::track::RocmTrack>,
    /// GPU target of the device, e.g. `gfx1100`.
    pub arch: Option<String>,
    /// GPU targets the embedded kernels were compiled for.
    pub compiled_archs: &'static str,
    /// ROCm track and HIP version of the toolchain the kernels were compiled with.
    pub build_track: &'static str,
    pub build_hip_version: &'static str,
    /// Whether the embedded kernels contain code for this GPU (`None` when the GPU is unknown).
    pub kernels_match: Option<bool>,
    /// Whether the ROCm Core SDK 10.1 supports this GPU.
    pub core_track_supported: Option<bool>,
    /// `Some(false)` when the loaded rocBLAS has no kernels for this GPU.
    pub rocblas_has_kernels: Option<bool>,
    pub gemm_backend: GemmBackend,
}

impl std::fmt::Display for RocmRuntimeInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let opt = |v: Option<String>| v.unwrap_or_else(|| "unknown".to_string());
        write!(
            f,
            "HIP {} ({} track), GPU {}, kernels [{}] built with HIP {} ({} track), GEMM: {}",
            opt(self.hip_version.map(|v| v.to_string())),
            opt(self.runtime_track.map(|t| t.name().to_string())),
            opt(self.arch.clone()),
            self.compiled_archs,
            self.build_hip_version,
            self.build_track,
            self.gemm_backend.name()
        )
    }
}

// Exact sizes keep the public storage length and view bounds unchanged.
// All users (including rocBLAS) submit to the same ordered NULL stream.
// Storage releases the allocation only after the final use has been enqueued.
// Never share these buffers across DeviceInner instances or independent streams.
#[derive(Default)]
struct Reuse {
    by_size: HashMap<usize, Vec<DeviceBuffer<u8>>>,
    bytes: usize,
    count: usize,
}

impl Reuse {
    const MAX_SIZE: usize = 4 << 20;
    const MAX_BYTES: usize = 32 << 20;
    const MAX_COUNT: usize = 256;

    fn put(&mut self, buf: &mut DeviceBuffer<u8>) {
        let size = buf.byte_size();
        if self.count < Self::MAX_COUNT && self.bytes + size <= Self::MAX_BYTES {
            self.by_size.entry(size).or_default().push(buf.take());
            self.bytes += size;
            self.count += 1;
        }
    }

    fn get(&mut self, size: usize) -> Option<DeviceBuffer<u8>> {
        let list = self.by_size.get_mut(&size)?;
        let buf = list.pop()?;
        if list.is_empty() {
            self.by_size.remove(&size);
        }
        self.bytes -= size;
        self.count -= 1;
        Some(buf)
    }
}

// Only scratch allocated inside this capture can be reused. Immutable host
// uploads must keep their original contents across every replay.
#[derive(Default)]
struct CapturePool {
    scratch: Reuse,
    eligible: std::collections::HashSet<usize>,
    workspaces: HashMap<&'static str, DeviceBuffer<u8>>,
}
thread_local! {
    static CAPTURE_POOL: std::cell::RefCell<CapturePool> = Default::default();
}
pub(super) struct CaptureScope;
impl Drop for CaptureScope {
    fn drop(&mut self) {
        // Drop while recording so Graph retains all device addresses, including
        // private workspaces, on success, error and unwind.
        drop(CAPTURE_POOL.with(std::cell::RefCell::take));
    }
}

struct DeviceInner {
    ordinal: usize,
    hip: HipDevice,
    /// Created on first use, so that a GPU that the loaded rocBLAS cannot drive never touches it.
    blas: Mutex<Option<RocBlas>>,
    modules: Vec<OnceLock<std::result::Result<HipModule, String>>>,
    reuse: Option<Mutex<Reuse>>,
    stream_ordered: bool,
    trim_on_sync: bool,
    rng: Mutex<RngState>,
    arch: Option<GpuArch>,
    gemm_backend: GemmBackend,
    failed: AtomicBool,
    trace: bool,
    /// Persistent scratch buffers for tiled dequantization and GEMM
    /// to eliminate per-step Windows HIP `hipMallocAsync`/`hipFreeAsync` overhead.
    workspaces: Mutex<HashMap<&'static str, DeviceBuffer<u8>>>,
}

/// A ROCm (HIP) GPU device. Clones share the same underlying context, rocBLAS handle and
/// loaded kernels; `RocmDevice::new` returns the cached instance for an ordinal.
#[derive(Clone)]
pub struct RocmDevice {
    inner: Arc<DeviceInner>,
}

impl std::fmt::Debug for RocmDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RocmDevice({})", self.inner.ordinal)
    }
}

static DEVICES: OnceLock<Mutex<HashMap<usize, RocmDevice>>> = OnceLock::new();

fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => !(v.is_empty() || v == "0" || v.eq_ignore_ascii_case("false")),
        Err(_) => default,
    }
}

/// Release threshold of the stream-ordered pool: `CANDLE_ROCM_POOL_KEEP_MB` (or the shared
/// `CANDLE_GPU_POOL_KEEP_MB`), default 256 MiB, `max` never releases on synchronization.
fn pool_keep_bytes() -> u64 {
    const DEFAULT_MB: u64 = 256;
    let v = std::env::var("CANDLE_ROCM_POOL_KEEP_MB")
        .or_else(|_| std::env::var("CANDLE_GPU_POOL_KEEP_MB"));
    match v {
        Ok(v) if v.trim().eq_ignore_ascii_case("max") => u64::MAX,
        Ok(v) => v
            .trim()
            .parse::<u64>()
            .unwrap_or(DEFAULT_MB)
            .saturating_mul(1 << 20),
        Err(_) => DEFAULT_MB << 20,
    }
}

impl RocmDevice {
    pub(super) fn create(ordinal: usize, requested: Option<GemmBackend>) -> Result<Self> {
        let hip = HipDevice::new(ordinal).w()?;
        hip.set_current().w()?;
        let arch = hip.arch().w()?;
        if !super::kernels::compiled_for(&arch.name) {
            crate::bail!(
                "ROCm target {} unavailable in [{}]",
                arch.name,
                super::kernels::COMPILED_ARCHS
            )
        }
        let version = hip_runtime::device::runtime_hip_version().w()?;
        if format!("{}.{}", version.major, version.minor) != super::kernels::BUILD_HIP_VERSION {
            crate::bail!(
                "HIP runtime {version} does not match build {}",
                super::kernels::BUILD_HIP_VERSION
            )
        }
        // Never spawn a library probe for an incompatible adapter or SDK.
        // The isolated probe supplies its own backend to avoid recursion.
        let gemm_backend = match requested {
            Some(backend) => backend,
            None => super::probe::select(ordinal)?,
        };
        let arch = Some(arch);
        let blas = match gemm_backend {
            GemmBackend::RocBlas => Some(RocBlas::new().w()?),
            GemmBackend::Hip => None,
        };
        let stream_ordered = env_flag("CANDLE_ROCM_ASYNC_ALLOC", true)
            && hip_runtime::memory::stream_ordered_alloc_supported();
        // Reuse is independent of the HIP pool release threshold. Respect
        // low-memory configurations and explicit trimming even on Windows.
        let trim_on_sync = env_flag("CANDLE_ROCM_TRIM_ON_SYNC", false);
        let keep = if env_flag("CANDLE_ROCM_POOL_RELEASE_ZERO", false) {
            0
        } else {
            pool_keep_bytes()
        };
        if stream_ordered {
            let _ = hip_runtime::memory::set_pool_release_threshold(ordinal as i32, keep);
        }
        let reuse = stream_ordered
            && !trim_on_sync
            && keep >= Reuse::MAX_BYTES as u64
            && env_flag("CANDLE_ROCM_REUSE", cfg!(target_os = "windows"));
        let modules = Module::ALL.iter().map(|_| OnceLock::new()).collect();
        Ok(Self {
            inner: Arc::new(DeviceInner {
                ordinal,
                hip,
                blas: Mutex::new(blas),
                modules,
                reuse: reuse.then(Mutex::default),
                stream_ordered,
                trim_on_sync,
                rng: Mutex::new(RngState {
                    seed: None,
                    rng: None,
                }),
                arch,
                gemm_backend,
                failed: AtomicBool::new(false),
                trace: env_flag("CANDLE_ROCM_TRACE", false),
                workspaces: Mutex::new(HashMap::new()),
            }),
        })
    }

    pub fn ordinal(&self) -> usize {
        self.inner.ordinal
    }

    pub fn hip_device(&self) -> &HipDevice {
        &self.inner.hip
    }

    pub fn set_current(&self) -> Result<()> {
        if self.inner.failed.load(Ordering::Acquire) {
            crate::bail!("ROCm device failed synchronization")
        }
        self.inner.hip.set_current().w()
    }

    /// Backend identity for derived resources, including PCI location and runtime.
    pub fn cache_identity(&self) -> Result<String> {
        Ok(format!(
            "rocm-v1:{}:{}:{}",
            self.inner.hip.pci_id().w()?,
            self.name()?,
            self.runtime_info()
        ))
    }

    pub fn name(&self) -> Result<String> {
        self.inner.hip.name().w()
    }

    /// `(free, total)` device memory in bytes.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        self.inner.hip.mem_info().w()
    }

    pub fn total_memory(&self) -> Result<usize> {
        self.inner.hip.total_memory().w()
    }

    /// GPU architectures the embedded kernels were compiled for.
    pub fn compiled_archs() -> &'static str {
        super::kernels::COMPILED_ARCHS
    }

    /// GPU target of this device (e.g. `gfx1100`), when the runtime reports it.
    pub fn arch(&self) -> Option<&GpuArch> {
        self.inner.arch.as_ref()
    }

    /// Implementation currently used for GEMMs, see [`GemmBackend`].
    pub fn gemm_backend(&self) -> GemmBackend {
        self.inner.gemm_backend
    }

    /// HIP runtime version and track, GPU target, kernel targets and GEMM implementation.
    pub fn runtime_info(&self) -> RocmRuntimeInfo {
        let hip_version = hip_runtime::device::runtime_hip_version().ok();
        let arch = self.inner.arch.as_ref().map(|a| a.name.clone());
        let compiled_archs = super::kernels::COMPILED_ARCHS;
        RocmRuntimeInfo {
            hip_version,
            runtime_track: hip_version.map(|v| v.track()),
            kernels_match: arch
                .as_deref()
                .filter(|_| compiled_archs != "none")
                .map(super::kernels::compiled_for),
            core_track_supported: arch.as_deref().map(hip_runtime::track::core_track_supports),
            rocblas_has_kernels: arch.as_deref().and_then(hip_runtime::blas::has_kernels_for),
            arch,
            compiled_archs,
            build_track: super::kernels::BUILD_TRACK,
            build_hip_version: super::kernels::BUILD_HIP_VERSION,
            gemm_backend: self.gemm_backend(),
        }
    }

    pub fn uses_stream_ordered_alloc(&self) -> bool {
        self.inner.stream_ordered
    }

    /// Waits for all the work queued on the device (`hipDeviceSynchronize`), whatever the thread.
    pub fn synchronize_all(&self) -> Result<()> {
        self.set_current()?;
        self.clear_reuse();
        super::SYNCS.fetch_add(1, Ordering::Relaxed);
        self.inner
            .hip
            .synchronize()
            .inspect_err(|_| self.inner.failed.store(true, Ordering::Release))
            .w()
    }

    /// Makes this device current on the calling thread (`hipSetDevice`).
    pub fn bind_to_thread(&self) -> Result<()> {
        self.set_current()
    }

    /// Ensures a named persistent scratch buffer holds at least `bytes` and returns an RAII
    /// [`WorkspaceLease`] keeping the workspace locked until all kernels using it are queued on
    /// the NULL compute stream.
    pub(crate) fn workspace_ensure(
        &self,
        name: &'static str,
        bytes: usize,
    ) -> Result<WorkspaceLease<'_>> {
        let bytes = bytes.max(256);
        let mut map = self
            .inner
            .workspaces
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if hip_runtime::graph::capturing() {
            let ptr = CAPTURE_POOL.with(|pool| -> Result<_> {
                let mut pool = pool.borrow_mut();
                if pool
                    .workspaces
                    .get(name)
                    .is_none_or(|b| b.byte_size() < bytes)
                {
                    pool.workspaces.insert(name, self.alloc_fresh(bytes)?);
                }
                Ok(pool.workspaces[name].as_mut_ptr())
            })?;
            return Ok(WorkspaceLease { _guard: map, ptr });
        }
        let old_size = map.get(name).map(|b| b.byte_size()).unwrap_or(0);
        let ptr = if old_size < bytes {
            // Avoid step-by-step churn when split-KV / lm_head scratch grows modestly.
            let alloc_bytes = if old_size > 0 && bytes < (16 << 20) {
                bytes.max(old_size.saturating_mul(2))
            } else {
                bytes
            };
            let buf = self.alloc(alloc_bytes)?;
            let ptr = buf.as_mut_ptr();
            map.insert(name, buf);
            ptr
        } else {
            map.get(name).unwrap().as_mut_ptr()
        };
        Ok(WorkspaceLease { _guard: map, ptr })
    }

    /// Total bytes currently held by per-device reusable workspaces.
    pub fn workspace_bytes(&self) -> usize {
        self.inner
            .workspaces
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .map(|b| b.byte_size())
            .sum()
    }

    fn module(&self, module: Module) -> Result<&HipModule> {
        let cell = &self.inner.modules[module.index()];
        let loaded = cell.get_or_init(|| {
            if module.image().is_empty() {
                return Err(format!(
                    "the ROCm kernels were not compiled into this build (module {})",
                    module.name()
                ));
            }
            if let Err(e) = self.set_current() {
                return Err(e.to_string());
            }
            HipModule::load_data(module.image()).map_err(|e| {
                let (gpu, hint) = match &self.inner.arch {
                    Some(a) => (a.full.clone(), a.name.clone()),
                    None => ("of an unknown target".to_string(), "<gfx target>".to_string()),
                };
                format!(
                    "cannot load ROCm kernel module {} ({e}); this GPU is {gpu}, the kernels were compiled for [{}] with the {} ROCm toolchain (HIP {}); rebuild with CANDLE_ROCM_ARCHS={hint}",
                    module.name(),
                    Self::compiled_archs(),
                    super::kernels::BUILD_TRACK,
                    super::kernels::BUILD_HIP_VERSION,
                )
            })
        });
        match loaded {
            Ok(m) => Ok(m),
            Err(msg) => Err(RocmError::Message(msg.clone()).into()),
        }
    }

    pub(crate) fn get_func(&self, module: Module, name: &str) -> Result<hipFunction_t> {
        if self.inner.trace {
            eprintln!(
                "rocm adapter={} lookup={}/{}",
                self.ordinal(),
                module.name(),
                name
            );
        }
        let m = self.module(module)?;
        m.get_function(name).w()
    }

    pub(crate) fn launch(
        &self,
        func: hipFunction_t,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem: u32,
        args: &mut LaunchArgs,
    ) -> Result<()> {
        self.set_current()?;
        args.with_pointers(|ptrs| unsafe {
            HipModule::launch(func, grid, block, shared_mem, ptrs)
        })
        .w()?;
        super::DISPATCH.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    pub(crate) fn launch_1d(
        &self,
        module: Module,
        name: &str,
        n: usize,
        args: &mut LaunchArgs,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let func = self.get_func(module, name)?;
        let block = 256u32;
        let grid = super::utils::grid_1d(n, block);
        self.launch(func, (grid, 1, 1), (block, 1, 1), 0, args)
    }

    pub(super) fn recycle(&self, buf: &mut DeviceBuffer<u8>) {
        if hip_runtime::graph::capturing() {
            CAPTURE_POOL.with(|pool| {
                let mut pool = pool.borrow_mut();
                if pool.eligible.remove(&(buf.as_ptr() as usize)) {
                    pool.scratch.put(buf);
                }
            });
            return;
        }
        if let Some(pool) = &self.inner.reuse {
            if (1..=Reuse::MAX_SIZE).contains(&buf.byte_size()) {
                pool.lock().unwrap_or_else(|e| e.into_inner()).put(buf);
            }
        }
    }

    /// Bytes kept by the optional exact-size reuse cache on this device.
    /// Included in live buffer bytes, unlike unused memory in the HIP driver pool.
    /// Returns None when the cache is disabled.
    pub fn cached_buffer_bytes(&self) -> Option<usize> {
        self.inner
            .reuse
            .as_ref()
            .map(|pool| pool.lock().unwrap_or_else(|e| e.into_inner()).bytes)
    }

    fn clear_reuse(&self) -> bool {
        let Some(pool) = &self.inner.reuse else {
            return false;
        };
        // Release the lock before enqueuing frees in the HIP runtime.
        let old = std::mem::take(&mut *pool.lock().unwrap_or_else(|e| e.into_inner()));
        old.count != 0
    }

    pub(crate) fn alloc(&self, bytes: usize) -> Result<DeviceBuffer<u8>> {
        if hip_runtime::graph::capturing() && (1..=Reuse::MAX_SIZE).contains(&bytes) {
            let cached = CAPTURE_POOL.with(|p| p.borrow_mut().scratch.get(bytes));
            let buf = match cached {
                Some(b) => b,
                None => self.alloc_fresh(bytes)?,
            };
            CAPTURE_POOL.with(|p| p.borrow_mut().eligible.insert(buf.as_ptr() as usize));
            return Ok(buf);
        }
        self.alloc_fresh(bytes)
    }

    fn alloc_fresh(&self, bytes: usize) -> Result<DeviceBuffer<u8>> {
        self.set_current()?;
        if self.inner.stream_ordered {
            if let Some(pool) = &self.inner.reuse {
                if let Some(buf) = pool.lock().unwrap_or_else(|e| e.into_inner()).get(bytes) {
                    return Ok(buf);
                }
            }
            match DeviceBuffer::<u8>::alloc_async(bytes) {
                Err(HipError::HipRuntimeError {
                    code: hip_sys::hip_runtime::HIP_ERROR_OUT_OF_MEMORY,
                    ..
                }) if self.clear_reuse() => DeviceBuffer::<u8>::alloc_async(bytes).w(),
                result => result.w(),
            }
        } else {
            DeviceBuffer::<u8>::alloc(bytes).w()
        }
    }

    pub(crate) fn alloc_zeros(&self, bytes: usize) -> Result<DeviceBuffer<u8>> {
        let buf = self.alloc(bytes)?;
        unsafe { hip_runtime::memory::memset(buf.as_void_ptr(), 0, bytes) }.w()?;
        Ok(buf)
    }

    pub(crate) fn upload(&self, bytes: &[u8]) -> Result<DeviceBuffer<u8>> {
        let mut buf = self.alloc_fresh(bytes.len())?;
        buf.copy_from_host(bytes).w()?;
        Ok(buf)
    }

    pub(crate) fn with_blas<R>(&self, f: impl FnOnce(&RocBlas) -> Result<R>) -> Result<R> {
        self.set_current()?;
        if let Some(blas) = hip_runtime::graph::blas() {
            return f(&blas);
        }
        let mut blas = self.inner.blas.lock().unwrap();
        if blas.is_none() {
            *blas = Some(RocBlas::new().w()?);
        }
        f(blas.as_ref().expect("rocBLAS handle"))
    }

    pub(crate) fn gemm(&self, call: &GemmCall) -> Result<GemmOutcome> {
        if self.inner.trace {
            eprintln!(
                "rocm adapter={} gemm={} dtype={:?} batch={} m={} n={} k={}",
                self.ordinal(),
                self.gemm_backend().name(),
                call.ty,
                call.batch,
                call.m,
                call.n,
                call.k
            );
        }
        if self.gemm_backend() == GemmBackend::Hip {
            return self.hip_gemm(call);
        }
        if [
            call.m, call.n, call.k, call.lda, call.ldb, call.ldc, call.batch,
        ]
        .into_iter()
        .any(|n| n > i32::MAX as usize)
        {
            crate::bail!("rocBLAS dimensions exceed i32")
        }
        self.with_blas(|blas| unsafe { rocblas_gemm(blas, call) }.w())?;
        super::BLAS.fetch_add(1, Ordering::Relaxed);
        Ok(GemmOutcome::Done)
    }

    /// GEMM with the HIP kernels of `kernels/gemm.hip` (same contract as rocBLAS).
    /// Dispatches Skinny-M/N decode shapes (`min(m, n) <= 8 && k >= 256`) to `gemm_skinny_*`
    /// to avoid wasting 98% of a 64x64 tile.
    pub(crate) fn hip_gemm(&self, c: &GemmCall) -> Result<GemmOutcome> {
        if c.m == 0 || c.n == 0 || c.batch == 0 {
            return Ok(GemmOutcome::Done);
        }
        let sfx = match c.ty {
            GemmType::F32 => "f32",
            GemmType::F64 => "f64",
            GemmType::F16 => "f16",
            GemmType::BF16 => "bf16",
        };
        let skinny = c.m.min(c.n) <= 8 && c.k >= 256;
        let name = if skinny {
            format!("gemm_skinny_{sfx}")
        } else {
            format!("gemm_{sfx}")
        };
        let (func, used_skinny) = match self.get_func(Module::Gemm, &name) {
            Ok(f) => (f, skinny),
            Err(_) if skinny => match self.get_func(Module::Gemm, &format!("gemm_{sfx}")) {
                Ok(f) => (f, false),
                Err(e) => return Ok(GemmOutcome::NoKernel(e.to_string())),
            },
            Err(e) => return Ok(GemmOutcome::NoKernel(e.to_string())),
        };
        const TILE: usize = 64;
        const MAX_GRID: usize = 65535;
        let grid = if used_skinny {
            let (gx, gy) = if c.n <= 8 {
                (c.m.div_ceil(8), c.n)
            } else {
                (c.m, c.n.div_ceil(8))
            };
            (
                gx.min(MAX_GRID) as u32,
                gy.min(MAX_GRID) as u32,
                c.batch.min(MAX_GRID) as u32,
            )
        } else {
            (
                c.m.div_ceil(TILE).min(MAX_GRID) as u32,
                c.n.div_ceil(TILE).min(MAX_GRID) as u32,
                c.batch.min(MAX_GRID) as u32,
            )
        };
        let mut args = LaunchArgs::new();
        args.ptr(c.a)
            .ptr(c.b)
            .ptr(c.c as *const c_void)
            .u32(c.transa as u32)
            .u32(c.transb as u32)
            .usize(c.m)
            .usize(c.n)
            .usize(c.k)
            .usize(c.lda)
            .usize(c.ldb)
            .usize(c.ldc)
            .bits(c.stride_a as u64)
            .bits(c.stride_b as u64)
            .bits(c.stride_c as u64)
            .usize(c.batch);
        self.launch(func, grid, (256, 1, 1), 0, &mut args)?;
        Ok(GemmOutcome::Done)
    }

    fn seeded_rand(
        &self,
        shape: &Shape,
        dtype: DType,
        a: f64,
        b: f64,
        normal: bool,
    ) -> Result<Option<CpuStorage>> {
        use rand::Rng;
        let mut state = self.inner.rng.lock().unwrap();
        let rng = match state.rng.as_mut() {
            None => return Ok(None),
            Some(rng) => rng,
        };
        let n = shape.elem_count();
        let mut values = Vec::with_capacity(n);
        if normal {
            let dist = rand_distr::Normal::new(a, b).map_err(crate::Error::wrap)?;
            for _ in 0..n {
                values.push(rng.sample(dist));
            }
        } else {
            let dist = rand::distr::Uniform::new(a, b).map_err(crate::Error::wrap)?;
            for _ in 0..n {
                values.push(rng.sample(dist));
            }
        }
        let storage = match dtype {
            DType::F64 => CpuStorage::F64(values),
            DType::F32 => CpuStorage::F32(values.into_iter().map(|v| v as f32).collect()),
            DType::F16 => CpuStorage::F16(values.into_iter().map(half::f16::from_f64).collect()),
            DType::BF16 => CpuStorage::BF16(values.into_iter().map(half::bf16::from_f64).collect()),
            DType::F8E4M3 => {
                CpuStorage::F8E4M3(values.into_iter().map(float8::F8E4M3::from_f64).collect())
            }
            _ => {
                return Err(crate::Error::UnsupportedDTypeForOp(
                    dtype,
                    if normal {
                        "rand_normal"
                    } else {
                        "rand_uniform"
                    },
                )
                .bt())
            }
        };
        Ok(Some(storage))
    }
}

impl BackendDevice for RocmDevice {
    type Storage = RocmStorage;

    fn new(ordinal: usize) -> Result<Self> {
        let cache = DEVICES.get_or_init(|| Mutex::new(HashMap::new()));
        let mut cache = cache.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(dev) = cache.get(&ordinal) {
            dev.set_current()?;
            return Ok(dev.clone());
        }
        let dev = Self::create(ordinal, None)?;
        super::probe::check(&dev)?;
        if dev.inner.trace {
            eprintln!("rocm ready {}", dev.cache_identity()?);
        }
        cache.insert(ordinal, dev.clone());
        Ok(dev)
    }

    fn location(&self) -> DeviceLocation {
        DeviceLocation::Rocm {
            gpu_id: self.inner.ordinal,
        }
    }

    fn same_device(&self, rhs: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &rhs.inner)
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        if matches!(
            dtype,
            DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0
        ) {
            return Err(crate::Error::UnsupportedDTypeForOp(dtype, "zeros").bt());
        }
        let bytes = shape.elem_count() * elem_bytes(dtype);
        let buf = self.alloc_zeros(bytes)?;
        Ok(RocmStorage::new(buf, dtype, self.clone()))
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let bytes = shape.elem_count() * elem_bytes(dtype);
        let buf = self.alloc(bytes)?;
        Ok(RocmStorage::new(buf, dtype, self.clone()))
    }

    fn storage_from_slice<T: crate::WithDType>(&self, data: &[T]) -> Result<Self::Storage> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        let buf = self.upload(bytes)?;
        Ok(RocmStorage::new(buf, T::DTYPE, self.clone()))
    }

    fn storage_from_cpu_storage(&self, storage: &CpuStorage) -> Result<Self::Storage> {
        RocmStorage::from_cpu(self, storage)
    }

    fn storage_from_cpu_storage_owned(&self, storage: CpuStorage) -> Result<Self::Storage> {
        RocmStorage::from_cpu(self, &storage)
    }

    fn rand_uniform(&self, shape: &Shape, dtype: DType, lo: f64, up: f64) -> Result<Self::Storage> {
        let cpu = match self.seeded_rand(shape, dtype, lo, up, false)? {
            Some(cpu) => cpu,
            None => CpuDevice.rand_uniform(shape, dtype, lo, up)?,
        };
        RocmStorage::from_cpu(self, &cpu)
    }

    fn rand_normal(
        &self,
        shape: &Shape,
        dtype: DType,
        mean: f64,
        std: f64,
    ) -> Result<Self::Storage> {
        let cpu = match self.seeded_rand(shape, dtype, mean, std, true)? {
            Some(cpu) => cpu,
            None => CpuDevice.rand_normal(shape, dtype, mean, std)?,
        };
        RocmStorage::from_cpu(self, &cpu)
    }

    fn set_seed(&self, seed: u64) -> Result<()> {
        use rand::SeedableRng;
        let mut state = self.inner.rng.lock().unwrap();
        state.seed = Some(seed);
        state.rng = Some(rand::rngs::StdRng::seed_from_u64(seed));
        Ok(())
    }

    fn get_current_seed(&self) -> Result<u64> {
        match self.inner.rng.lock().unwrap().seed {
            Some(seed) => Ok(seed),
            None => crate::bail!("the ROCm rng has not been seeded, call set_seed first"),
        }
    }

    fn synchronize(&self) -> Result<()> {
        self.synchronize_all()?;
        if self.inner.trim_on_sync {
            hip_runtime::memory::trim_default_pool(self.ordinal() as i32).w()?;
        }
        Ok(())
    }
}

/// The rocBLAS calls of the GEMM paths, unchanged from the single-backend version.
unsafe fn rocblas_gemm(blas: &RocBlas, c: &GemmCall) -> std::result::Result<(), HipError> {
    match c.ty {
        GemmType::F32 if !c.batched => blas.sgemm_raw(
            c.transa, c.transb, c.m, c.n, c.k, 1.0, c.a, c.lda, c.b, c.ldb, 0.0, c.c, c.ldc,
        ),
        GemmType::F32 => blas.sgemm_strided_batched_raw(
            c.transa, c.transb, c.m, c.n, c.k, 1.0, c.a, c.lda, c.stride_a, c.b, c.ldb, c.stride_b,
            0.0, c.c, c.ldc, c.stride_c, c.batch,
        ),
        GemmType::F64 => blas.dgemm_strided_batched_raw(
            c.transa, c.transb, c.m, c.n, c.k, 1.0, c.a, c.lda, c.stride_a, c.b, c.ldb, c.stride_b,
            0.0, c.c, c.ldc, c.stride_c, c.batch,
        ),
        GemmType::F16 | GemmType::BF16 => blas.gemm_strided_batched_ex_raw(
            c.ty, c.transa, c.transb, c.m, c.n, c.k, c.a, c.lda, c.stride_a, c.b, c.ldb,
            c.stride_b, c.c, c.ldc, c.stride_c, c.batch,
        ),
    }
}
