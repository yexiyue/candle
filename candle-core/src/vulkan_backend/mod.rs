// Adapted for TaleChime Candle 0.11.1 from Qntology/candle-rocm-vulkan (Apache-2.0). See NOTICE.
//! Vulkan backend for candle-core.
//!
//! Enabled with the `vulkan` feature. Uses `ash` with its `loaded` feature, so
//! the Vulkan loader (`libvulkan.so.1` / `vulkan-1.dll`) is opened at runtime
//! rather than linked: a machine without a Vulkan driver gets a clear runtime
//! error instead of a link failure, and no Vulkan SDK is needed to build.
//!
//! Memory model: every tensor lives in one `HOST_VISIBLE | HOST_COHERENT`
//! buffer that stays mapped for its whole lifetime (`HOST_CACHED` memory is
//! preferred so CPU reads are fast). Compute kernels compiled from GLSL with
//! `naga` (see [`shaders`]) run on the GPU for the shapes/dtypes they cover;
//! every other operation runs the regular CPU implementation on a
//! synchronized host snapshot and writes its result into
//! a new device buffer.
//!
//! Devices share a logical context per physical handle. Each newly opened
//! handle freezes its own tuning plan, inherited by clones and storage.
#![allow(clippy::missing_safety_doc)]

pub(crate) mod conv1d;
mod coop;
mod device;
mod diagnostics;
pub(crate) mod dispatch;
mod memory;
mod ops;
pub(crate) mod qgpu;
pub mod shaders;
pub mod tuning;
pub use device::{device_count, VulkanCapabilities};
pub use diagnostics::{FallbackReason, VulkanDiagnostics};
use memory::{Pool, PooledBuffer, SlabChunk};
pub use shaders::VulkanRopeKind;

use crate::backend::{BackendDevice, BackendStorage};
use crate::op::{BinaryOpT, CmpOp, ReduceOp, UnaryOpT};
use crate::{CpuStorage, DType, Error, Layout, Result, Shape};
use ash::vk;
use float8::F8E4M3;
use half::{bf16, f16};
use std::collections::HashMap;

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// Process-local identity of a logical device, independent of enumeration order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceId(usize);

const DEFAULT_SEED: u64 = 299792458;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    pub max_storage_buffer_range: u64,
    pub max_workgroup_count: [u32; 3],
    pub max_push_constants_size: u32,
    pub max_shared_memory: u32,
    pub max_invocations: u32,
    pub max_storage_bindings: u32,
    pub subgroup_size: u32,
}

struct VulkanInstance {
    // A weak context can expire while the loader still reports a lost device.
    // Keep failures isolated for the lifetime of this Vulkan instance.
    lost: Mutex<std::collections::HashSet<vk::PhysicalDevice>>,
    entry: ash::Entry,
    instance: ash::Instance,
}

unsafe impl Send for VulkanInstance {}
unsafe impl Sync for VulkanInstance {}

impl Drop for VulkanInstance {
    fn drop(&mut self) {
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// One Vulkan logical device with its queue, kernel cache and allocator state.
pub(crate) struct VulkanContext {
    id: DeviceId,
    diagnostics: diagnostics::Counters,
    cooperative: bool,
    bf16_shuffle: bool,
    q8_shuffle: bool,
    caps: VulkanCapabilities,
    physical_id: Option<String>,
    driver_uuid: u128,
    mapped_bytes: [AtomicUsize; vk::MAX_MEMORY_HEAPS],
    allocation_lock: Mutex<()>,
    readback_types: Vec<u32>,
    vram_reserve: u64,
    fast_local: bool,
    shared: Arc<VulkanInstance>,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    queue_family: u32,
    /// Command pool / buffer / descriptor pool / fence used for every
    /// dispatch. Host access to a `VkQueue` is externally synchronized, so the
    /// mutex also serializes every batch record + submit + wait.
    exec: Mutex<shaders::ExecState>,
    /// True while `exec.cmd` holds unsubmitted GPU dispatches (fast-path guard
    /// for host reads and deferred buffer recycling).
    pub(crate) has_pending_gpu_work: AtomicBool,
    /// Monotonic batch epoch incremented whenever a new command batch begins recording.
    pub(crate) batch_epoch: AtomicU64,
    /// Highest batch epoch whose fence wait has completed.
    pub(crate) completed_epoch: AtomicU64,
    /// Sticky error captured if a deferred batch submit/wait fails; prevents host reads from
    /// silently observing uncomputed output buffers.
    pub(crate) batch_error: OnceLock<String>,
    native_pack: OnceLock<bool>,
    /// Buffers dropped while a deferred command batch was still open/in-flight, tagged with the
    /// active `batch_epoch` at drop time; only entries with `epoch <= completed_epoch` are
    /// recycled into `pool` (or released).
    deferred_returns: Mutex<Vec<(u64, PooledBuffer)>>,
    kernels: Mutex<HashMap<String, Arc<shaders::Kernel>>>,
    pipeline_cache: vk::PipelineCache,
    pipeline_cache_path: Option<std::path::PathBuf>,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    /// HOST_VISIBLE | HOST_COHERENT memory types, best first.
    memory_types: Vec<u32>,
    /// Coherent mapped VRAM on a large heap, excluding small PCIe apertures.
    mapped_local_types: u32,
    memory_budget_ext: bool,
    allocated_bytes: AtomicUsize,
    live_allocations: AtomicUsize,
    /// Released buffers kept for reuse, keyed by their size bucket.
    pool: Mutex<Pool>,
    pool_limit: usize,
    /// Shared allocations carved into equal slots, keyed by size bucket. Used
    /// once the number of live allocations approaches the driver limit.
    slabs: Mutex<HashMap<usize, Vec<SlabChunk>>>,
    /// `maxMemoryAllocationCount` reported by the driver.
    max_allocations: usize,
    /// 0: automatic, 1: always use slabs, 2: never (`CANDLE_VULKAN_SLAB`).
    slab_mode: u8,
    limits: Limits,
    name: String,
    // Discrete memory topology is independent of the preferred upload heap.
    separate_memory: bool,
    device_type: vk::PhysicalDeviceType,
    rng: Mutex<(u64, rand::rngs::StdRng)>,
    /// Cleared on execution failure. The sticky batch error blocks further work.
    native_ok: AtomicBool,
    /// Default for generic maps on devices with shared memory.
    default_native: bool,
    pub(crate) gpu: qgpu::GpuState,
}

impl VulkanContext {
    #[inline]
    pub(crate) fn instance(&self) -> &ash::Instance {
        &self.shared.instance
    }
}

unsafe impl Send for VulkanContext {}
unsafe impl Sync for VulkanContext {}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        // On device loss the implementation permits cleanup. For other
        // wait failures do not destroy resources which may still be in flight.
        match unsafe { self.device.device_wait_idle() } {
            Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST) => (),
            Err(_) => return,
        }
        self.has_pending_gpu_work.store(false, Ordering::Release);
        let ep = self.batch_epoch.load(Ordering::Acquire);
        self.completed_epoch.store(ep, Ordering::Release);
        self.trim_pool();
        self.gpu.release_scratch(&self.device);
        let chunks: Vec<SlabChunk> = match self.slabs.lock() {
            Ok(mut slabs) => slabs.drain().flat_map(|(_, v)| v).collect(),
            Err(_) => Vec::new(),
        };
        for chunk in chunks {
            unsafe { self.free_chunk(chunk) };
        }
        unsafe {
            if self.pipeline_cache != vk::PipelineCache::null() {
                if let Some(path) = &self.pipeline_cache_path {
                    shaders::save_pipeline_cache(&self.device, self.pipeline_cache, path);
                }
            }
            if let Ok(mut kernels) = self.kernels.lock() {
                for (_, k) in kernels.drain() {
                    k.destroy(&self.device);
                }
            }
            if self.pipeline_cache != vk::PipelineCache::null() {
                self.device
                    .destroy_pipeline_cache(self.pipeline_cache, None);
            }
            if let Ok(mut exec) = self.exec.lock() {
                exec.destroy(&self.device);
            }
            self.device.destroy_device(None);
        }
    }
}

/// A Vulkan device: an immutable `gpu_id` + the shared device/queue handles.
pub struct VulkanDevice {
    plan: Arc<tuning::Plan>,
    gpu_id: usize,
    inner: Arc<VulkanContext>,
}

impl Clone for VulkanDevice {
    fn clone(&self) -> Self {
        VulkanDevice {
            gpu_id: self.gpu_id,
            inner: self.inner.clone(),
            plan: self.plan.clone(),
        }
    }
}

impl std::fmt::Debug for VulkanDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanDevice")
            .field("gpu_id", &self.gpu_id)
            .field("name", &self.inner.name)
            .finish()
    }
}

/// Bytes used to store one element: dummy sub-byte dtypes are stored the way
/// `CpuStorage` keeps them, one raw byte per stored value.
pub(crate) fn elem_size(dtype: DType) -> usize {
    match dtype.size_in_bytes() {
        0 => 1,
        s => s,
    }
}

fn cpu_bytes(cpu: &CpuStorage) -> (&[u8], usize) {
    fn b<T>(v: &[T]) -> (&[u8], usize) {
        let bytes = unsafe {
            std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))
        };
        (bytes, v.len())
    }
    match cpu {
        CpuStorage::U8(v) => b(v),
        CpuStorage::U32(v) => b(v),
        CpuStorage::I16(v) => b(v),
        CpuStorage::I32(v) => b(v),
        CpuStorage::I64(v) => b(v),
        CpuStorage::BF16(v) => b(v),
        CpuStorage::F16(v) => b(v),
        CpuStorage::F32(v) => b(v),
        CpuStorage::F64(v) => b(v),
        CpuStorage::F8E4M3(v) => b(v),
        CpuStorage::F6E2M3(v) => b(v),
        CpuStorage::F6E3M2(v) => b(v),
        CpuStorage::F4(v) => b(v),
        CpuStorage::F8E8M0(v) => b(v),
    }
}

/// A Vulkan storage: a `VkBuffer` backed by host visible memory that stays
/// mapped at `mapped` for the lifetime of the storage.
pub struct VulkanStorage {
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) mapped: *mut u8,
    /// Logical size in bytes (`numel` elements of `dtype`).
    pub(crate) capacity_bytes: usize,
    memory_type: u32,
    generation: u64,
    alloc_size: usize,
    bucket: usize,
    /// True only for an actual mapped allocation on a discrete local heap.
    prefer_local: bool,
    slot: Option<u32>,
    pub(crate) dtype: DType,
    pub(crate) numel: usize,
    pub(crate) device: VulkanDevice,
    pub(crate) mirror: Mutex<Option<Arc<qgpu::GpuBuf>>>,
    pub(crate) rhs_uses: AtomicU32,
    // Exclusive bound proven by the producer for every U32 element, including
    // all views. Never carried by pooled buffers. Clear before any mutation.
    index_bound: Option<std::num::NonZeroU32>,
}

impl std::fmt::Debug for VulkanStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanStorage")
            .field("capacity_bytes", &self.capacity_bytes)
            .field("heap", &self.heap_index())
            .field("generation", &self.generation)
            .field("dtype", &self.dtype)
            .field("numel", &self.numel)
            .field("device", &self.device)
            .finish()
    }
}

unsafe impl Send for VulkanStorage {}
unsafe impl Sync for VulkanStorage {}

impl VulkanStorage {
    pub fn transfer_to_device(&self, dst: &VulkanDevice) -> Result<Self> {
        self.ensure_host_visible_res()?;
        self.device.ctx().diagnostics.readback(self.capacity_bytes);
        dst.upload_bytes(self.as_bytes_raw(), self.numel, self.dtype)
    }

    pub fn from_vec<T: crate::WithDType>(data: Vec<T>, device: &VulkanDevice) -> Result<Self> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(&data[..]))
        };
        device.upload_bytes(bytes, data.len(), T::DTYPE)
    }

    /// Flushes pending GPU work involving this buffer before CPU access and propagates any
    /// sticky or flush-time submission error so callers never read uncomputed buffers.
    #[inline]
    pub(crate) fn ensure_host_visible_res(&self) -> Result<()> {
        shaders::flush_for(&self.device, Some(self.buffer))
    }

    #[inline]
    fn as_bytes_raw(&self) -> &[u8] {
        if self.capacity_bytes == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.mapped, self.capacity_bytes) }
    }

    /// The raw bytes of the buffer.
    pub fn as_bytes(&self) -> Result<&[u8]> {
        self.ensure_host_visible_res()?;
        Ok(self.as_bytes_raw())
    }

    pub(crate) fn invalidate_mirror(&mut self) {
        self.index_bound = None;
        if let Ok(m) = self.mirror.get_mut() {
            *m = None;
        }
        *self.rhs_uses.get_mut() = 0;
    }

    pub(crate) fn as_bytes_mut(&mut self) -> Result<&mut [u8]> {
        self.ensure_host_visible_res()?;
        self.invalidate_mirror();
        if self.capacity_bytes == 0 {
            return Ok(&mut []);
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(self.mapped, self.capacity_bytes) })
    }

    /// The elements of the buffer as a slice of `T`.
    pub(crate) fn as_slice<T: crate::WithDType>(&self) -> Result<&[T]> {
        self.ensure_host_visible_res()?;
        if T::DTYPE != self.dtype {
            crate::bail!(
                "vulkan as_slice: expected {:?}, got {:?}",
                T::DTYPE,
                self.dtype
            )
        }
        if self.numel == 0 {
            return Ok(&[]);
        }
        Ok(unsafe { std::slice::from_raw_parts(self.mapped as *const T, self.numel) })
    }

    pub(crate) fn as_mut_slice<T: crate::WithDType>(&mut self) -> Result<&mut [T]> {
        self.ensure_host_visible_res()?;
        self.invalidate_mirror();
        if T::DTYPE != self.dtype {
            crate::bail!(
                "vulkan as_mut_slice: expected {:?}, got {:?}",
                T::DTYPE,
                self.dtype
            )
        }
        if self.numel == 0 {
            return Ok(&mut []);
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(self.mapped as *mut T, self.numel) })
    }

    // Vulkan owns mapped allocations. Never give a Rust Vec ownership of those pointers.
    // Take an owned snapshot for CPU-only kernels, after completing all prior submissions.
    pub(crate) fn host_snapshot(&self) -> Result<CpuStorage> {
        // Mapped VRAM may be uncached on the host. Stage only sizeable
        // aligned readbacks, and wait once on the destination of the copy.
        if self.prefer_local && self.capacity_bytes >= 4096 && self.capacity_bytes.is_multiple_of(4)
        {
            // Staging is optional. If there is no cached heap with room,
            // synchronize and read the original mapped bytes directly.
            let staging = match self.device.alloc_readback(self.numel, self.dtype) {
                Ok(buffer) if !buffer.prefer_local => buffer,
                Ok(_) => return self.mapped_snapshot(),
                Err(_) => {
                    self.device.ctx().check_batch_error()?;
                    return self.mapped_snapshot();
                }
            };
            shaders::run_ops(
                &self.device,
                &[shaders::Op::Copy {
                    src: self.buffer,
                    src_off: 0,
                    dst: staging.buffer,
                    dst_off: 0,
                    size: self.capacity_bytes as u64,
                }],
            )?;
            return staging.mapped_snapshot();
        }
        self.mapped_snapshot()
    }

    fn mapped_snapshot(&self) -> Result<CpuStorage> {
        self.ensure_host_visible_res()?;
        self.device.ctx().diagnostics.readback(self.capacity_bytes);
        // SAFETY: buffers are mapped, aligned for every scalar type, and their private
        // metadata is set by alloc_buffer. No mutable slice survives this call.
        unsafe fn copy<T: Copy>(p: *const u8, n: usize) -> Vec<T> {
            if n == 0 {
                return Vec::new();
            }
            unsafe { std::slice::from_raw_parts(p.cast::<T>(), n) }.to_vec()
        }
        let (p, n) = (self.mapped, self.numel);
        let s = unsafe {
            match self.dtype {
                DType::U8 => CpuStorage::U8(copy::<u8>(p, n)),
                DType::U32 => CpuStorage::U32(copy::<u32>(p, n)),
                DType::I16 => CpuStorage::I16(copy::<i16>(p, n)),
                DType::I32 => CpuStorage::I32(copy::<i32>(p, n)),
                DType::I64 => CpuStorage::I64(copy::<i64>(p, n)),
                DType::BF16 => CpuStorage::BF16(copy::<bf16>(p, n)),
                DType::F16 => CpuStorage::F16(copy::<f16>(p, n)),
                DType::F32 => CpuStorage::F32(copy::<f32>(p, n)),
                DType::F64 => CpuStorage::F64(copy::<f64>(p, n)),
                DType::F8E4M3 => CpuStorage::F8E4M3(copy::<F8E4M3>(p, n)),
                DType::F6E2M3 => CpuStorage::F6E2M3(copy::<u8>(p, n)),
                DType::F6E3M2 => CpuStorage::F6E3M2(copy::<u8>(p, n)),
                DType::F4 => CpuStorage::F4(copy::<u8>(p, n)),
                DType::F8E8M0 => CpuStorage::F8E8M0(copy::<u8>(p, n)),
            }
        };
        Ok(s)
    }

    /// Overwrites the buffer with `cpu`, reallocating when the element count or
    /// the dtype changed.
    pub fn overwrite_from_cpu(&mut self, cpu: &CpuStorage) -> Result<()> {
        self.ensure_host_visible_res()?;
        let (bytes, numel) = cpu_bytes(cpu);
        if cpu.dtype() == self.dtype && numel == self.numel {
            self.as_bytes_mut()?.copy_from_slice(bytes);
            self.device.ctx().diagnostics.upload(bytes.len());
            Ok(())
        } else {
            *self = self.device.upload_bytes(bytes, numel, cpu.dtype())?;
            Ok(())
        }
    }

    fn record_host_fallback(&self) {
        let reason = if self.device.native_kernels_enabled() {
            FallbackReason::Unsupported
        } else {
            FallbackReason::Policy
        };
        self.device.ctx().diagnostics.host_fallback(reason);
    }

    // All out-of-place CPU implementations return through this boundary.
    fn upload(&self, cpu: CpuStorage) -> Result<Self> {
        self.record_host_fallback();
        self.device.storage_from_cpu_storage(&cpu)
    }

    /// Runs `f` on a synchronized host snapshot.
    pub fn with_cpu_view<R>(&self, f: impl FnOnce(&CpuStorage) -> Result<R>) -> Result<R> {
        let view = self.host_snapshot()?;
        f(&view)
    }

    /// A contiguous copy of `layout` when it is not contiguous already.
    pub fn contiguous(&self, layout: &Layout) -> Result<Option<(Self, Layout)>> {
        self.validate_view(layout)?;
        if layout.is_contiguous() {
            return Ok(None);
        }
        let mut dst = self
            .device
            .alloc_buffer(layout.shape().elem_count(), self.dtype)?;
        self.copy_strided_src(&mut dst, 0, layout)?;
        Ok(Some((dst, Layout::contiguous(layout.shape()))))
    }

    /// `1 / (1 + exp(-x))` with the GPU kernel, `None` when the kernel does
    /// not apply.
    pub fn sigmoid(&self, layout: &Layout) -> Result<Option<Self>> {
        shaders::unary(self, "sigmoid", layout)
    }

    /// Softmax over the last dimension with the GPU kernel, `None` when the
    /// kernel does not apply (dtype, layout, size, kernels disabled).
    pub fn softmax_last_dim(&self, layout: &Layout) -> Result<Option<Self>> {
        shaders::softmax_last_dim(self, layout)
    }

    /// RMS norm over the last dimension with the GPU kernel, `None` when the
    /// kernel does not apply.
    pub fn rms_norm(
        &self,
        layout: &Layout,
        alpha: &Self,
        alpha_l: &Layout,
        eps: f32,
    ) -> Result<Option<Self>> {
        shaders::rms_norm(self, layout, alpha, alpha_l, eps)
    }

    /// Layer norm over the last dimension with the GPU kernel, `None` when the
    /// kernel does not apply.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm(
        &self,
        layout: &Layout,
        alpha: &Self,
        alpha_l: &Layout,
        beta: &Self,
        beta_l: &Layout,
        eps: f32,
    ) -> Result<Option<Self>> {
        shaders::layer_norm(self, layout, alpha, alpha_l, beta, beta_l, eps)
    }

    /// Rotary position embedding (`RoPE`) with the GPU kernel, `None` when the
    /// kernel does not apply.
    pub fn rope(
        &self,
        l_src: &Layout,
        cos: &Self,
        l_cos: &Layout,
        sin: &Self,
        l_sin: &Layout,
        kind: VulkanRopeKind,
    ) -> Result<Option<Self>> {
        shaders::rope(self, l_src, cos, l_cos, sin, l_sin, kind)
    }

    fn needs_f32_fallback(&self, rhs: &Self) -> bool {
        self.dtype == rhs.dtype
            && (self.dtype == DType::BF16
                || (cfg!(feature = "accelerate") && self.dtype == DType::F16))
    }

    /// Some CPU backends have no half-precision GEMM (including Accelerate).
    /// Convert both inputs and restore the original dtype after the host operation.
    fn half_via_f32(
        &self,
        l: &Layout,
        other: &Self,
        other_l: &Layout,
        f: impl FnOnce(&CpuStorage, &Layout, &CpuStorage, &Layout) -> Result<CpuStorage>,
    ) -> Result<Self> {
        let a = self.host_snapshot()?.to_dtype(l, DType::F32)?;
        let b = other.host_snapshot()?.to_dtype(other_l, DType::F32)?;
        let out = f(
            &a,
            &Layout::contiguous(l.shape()),
            &b,
            &Layout::contiguous(other_l.shape()),
        )?;
        let n = out.as_slice::<f32>()?.len();
        self.upload(out.to_dtype(&Layout::contiguous(n), self.dtype)?)
    }
}

impl BackendStorage for VulkanStorage {
    type Device = VulkanDevice;

    fn try_clone(&self, _layout: &Layout) -> Result<Self> {
        self.ensure_host_visible_res()?;
        self.device.ctx().diagnostics.readback(self.capacity_bytes);
        self.device
            .upload_bytes(self.as_bytes_raw(), self.numel, self.dtype)
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn device(&self) -> &Self::Device {
        &self.device
    }

    fn const_set(&mut self, s: crate::scalar::Scalar, layout: &Layout) -> Result<()> {
        self.validate_view(layout)?;
        self.invalidate_mirror();
        if shaders::const_set(self, s, layout)? {
            return Ok(());
        }
        self.ensure_host_visible_res()?;
        let mut view = self.host_snapshot()?;
        view.const_set(s, layout)?;
        self.record_host_fallback();
        self.overwrite_from_cpu(&view)
    }

    fn to_cpu_storage(&self) -> Result<CpuStorage> {
        self.host_snapshot()
    }

    fn affine(&self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        if let Some(out) = shaders::affine(self, layout, mul, add)? {
            return Ok(out);
        }
        let view = self.host_snapshot()?;
        self.upload(view.affine(layout, mul, add)?)
    }

    fn powf(&self, layout: &Layout, e: f64) -> Result<Self> {
        if let Some(out) = shaders::powf(self, layout, e)? {
            return Ok(out);
        }
        let view = self.host_snapshot()?;
        self.upload(view.powf(layout, e)?)
    }

    fn elu(&self, layout: &Layout, alpha: f64) -> Result<Self> {
        if let Some(out) = shaders::elu(self, layout, alpha)? {
            return Ok(out);
        }
        let view = self.host_snapshot()?;
        self.upload(view.elu(layout, alpha)?)
    }

    fn reduce_op(&self, op: ReduceOp, layout: &Layout, dims: &[usize]) -> Result<Self> {
        if let Some(out) = shaders::reduce(self, op, layout, dims)? {
            return Ok(out);
        }
        let view = self.host_snapshot()?;
        self.upload(view.reduce_op(op, layout, dims)?)
    }

    fn cmp(&self, op: CmpOp, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        if let Some(out) = shaders::cmp(self, op, rhs, lhs_l, rhs_l)? {
            return Ok(out);
        }
        let lhs = self.host_snapshot()?;
        let rhs = rhs.host_snapshot()?;
        self.upload(lhs.cmp(op, &rhs, lhs_l, rhs_l)?)
    }

    fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self> {
        if let Some(out) = shaders::to_dtype(self, layout, dtype)? {
            return Ok(out);
        }
        let view = self.host_snapshot()?;
        self.upload(view.to_dtype(layout, dtype)?)
    }

    fn unary_impl<B: UnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        if let Some(out) = shaders::unary(self, B::NAME, layout)? {
            return Ok(out);
        }
        let view = self.host_snapshot()?;
        self.upload(view.unary_impl::<B>(layout)?)
    }

    fn binary_impl<B: BinaryOpT>(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        if let Some(out) = shaders::binary(self, B::NAME, rhs, lhs_l, rhs_l)? {
            return Ok(out);
        }
        let lhs = self.host_snapshot()?;
        let rhs = rhs.host_snapshot()?;
        self.upload(lhs.binary_impl::<B>(&rhs, lhs_l, rhs_l)?)
    }

    fn where_cond(
        &self,
        layout: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Self> {
        if let Some(out) = shaders::where_cond(self, layout, t, t_l, f, f_l)? {
            return Ok(out);
        }
        let cond = self.host_snapshot()?;
        let t = t.host_snapshot()?;
        let f = f.host_snapshot()?;
        self.upload(cond.where_cond(layout, &t, t_l, &f, f_l)?)
    }

    fn conv1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        if let Some(y) = conv1d::dispatch(self, l, kernel, kernel_l, conv1d::Conv::Forward(params))?
        {
            return Ok(y);
        }
        if self.needs_f32_fallback(kernel) {
            return self.half_via_f32(l, kernel, kernel_l, |a, al, b, bl| {
                a.conv1d(al, b, bl, params)
            });
        }
        let inp = self.host_snapshot()?;
        let kernel = kernel.host_snapshot()?;
        self.upload(inp.conv1d(l, &kernel, kernel_l, params)?)
    }

    fn conv_transpose1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        if let Some(y) =
            conv1d::dispatch(self, l, kernel, kernel_l, conv1d::Conv::Transposed(params))?
        {
            return Ok(y);
        }
        if self.needs_f32_fallback(kernel) {
            return self.half_via_f32(l, kernel, kernel_l, |a, al, b, bl| {
                a.conv_transpose1d(al, b, bl, params)
            });
        }
        let inp = self.host_snapshot()?;
        let kernel = kernel.host_snapshot()?;
        self.upload(inp.conv_transpose1d(l, &kernel, kernel_l, params)?)
    }

    fn conv2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        if self.needs_f32_fallback(kernel) {
            return self.half_via_f32(l, kernel, kernel_l, |a, al, b, bl| {
                a.conv2d(al, b, bl, params)
            });
        }
        let inp = self.host_snapshot()?;
        let kernel = kernel.host_snapshot()?;
        self.upload(inp.conv2d(l, &kernel, kernel_l, params)?)
    }

    fn conv_transpose2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Self> {
        if self.needs_f32_fallback(kernel) {
            return self.half_via_f32(l, kernel, kernel_l, |a, al, b, bl| {
                a.conv_transpose2d(al, b, bl, params)
            });
        }
        let inp = self.host_snapshot()?;
        let kernel = kernel.host_snapshot()?;
        self.upload(inp.conv_transpose2d(l, &kernel, kernel_l, params)?)
    }

    fn index_select(&self, ids: &Self, l: &Layout, ids_l: &Layout, dim: usize) -> Result<Self> {
        if let Some(out) = shaders::index_select(self, ids, l, ids_l, dim)? {
            return Ok(out);
        }
        let src = self.host_snapshot()?;
        let ids = ids.host_snapshot()?;
        self.upload(src.index_select(&ids, l, ids_l, dim)?)
    }

    fn gather(&self, l: &Layout, ids: &Self, ids_l: &Layout, dim: usize) -> Result<Self> {
        let src = self.host_snapshot()?;
        let ids = ids.host_snapshot()?;
        self.upload(src.gather(l, &ids, ids_l, dim)?)
    }

    fn scatter_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        let ids = ids.host_snapshot()?;
        let src = src.host_snapshot()?;
        let mut dst = self.host_snapshot()?;
        dst.scatter_set(l, &ids, ids_l, &src, src_l, dim)?;
        self.record_host_fallback();
        self.overwrite_from_cpu(&dst)
    }

    fn scatter_add_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        let ids = ids.host_snapshot()?;
        let src = src.host_snapshot()?;
        let mut dst = self.host_snapshot()?;
        dst.scatter_add_set(l, &ids, ids_l, &src, src_l, dim)?;
        self.record_host_fallback();
        self.overwrite_from_cpu(&dst)
    }

    fn index_add(
        &self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        let tgt = self.host_snapshot()?;
        let ids = ids.host_snapshot()?;
        let src = src.host_snapshot()?;
        self.upload(tgt.index_add(l, &ids, ids_l, &src, src_l, dim)?)
    }

    fn matmul(
        &self,
        rhs: &Self,
        bmnk: (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        self.validate_view(lhs_l)?;
        rhs.validate_view(rhs_l)?;
        if !self.device.same_device(&rhs.device) {
            crate::bail!("vulkan matmul: inputs belong to different devices")
        }
        if let Some(out) = shaders::matmul(self, rhs, bmnk, lhs_l, rhs_l)? {
            return Ok(out);
        }
        if let Some(out) = qgpu::dense_matmul(self, rhs, bmnk, lhs_l, rhs_l)? {
            return Ok(out);
        }
        if let Some(out) = qgpu::act_matmul(self, rhs, bmnk, lhs_l, rhs_l)? {
            return Ok(out);
        }
        if self.dtype == DType::F32 && matches!(rhs.dtype, DType::BF16 | DType::F16) {
            let r32 = rhs.to_dtype(rhs_l, DType::F32)?;
            return self.matmul(&r32, bmnk, lhs_l, &Layout::contiguous(rhs_l.shape()));
        }
        if self.needs_f32_fallback(rhs) {
            let (b, m, n, _) = bmnk;
            let l32 = self.to_dtype(lhs_l, DType::F32)?;
            let r32 = rhs.to_dtype(rhs_l, DType::F32)?;
            let out = l32.matmul(
                &r32,
                bmnk,
                &Layout::contiguous(lhs_l.shape()),
                &Layout::contiguous(rhs_l.shape()),
            )?;
            return out.to_dtype(&Layout::contiguous(b * m * n), self.dtype);
        }
        let lhs = self.host_snapshot()?;
        let rhs = rhs.host_snapshot()?;
        if shaders::exec_mode() != shaders::ExecMode::Auto {
            return self.upload(host_matmul_row_invariant(&lhs, &rhs, bmnk, lhs_l, rhs_l)?);
        }
        self.upload(lhs.matmul(&rhs, bmnk, lhs_l, rhs_l)?)
    }

    fn copy_strided_src(&self, dst: &mut Self, dst_offset: usize, src_l: &Layout) -> Result<()> {
        self.validate_view(src_l)?;
        dst.invalidate_mirror();
        if shaders::copy_strided(self, dst, dst_offset, src_l)? {
            return Ok(());
        }
        self.record_host_fallback();
        let src = self.host_snapshot()?;
        let mut cpu = dst.host_snapshot()?;
        src.copy_strided_src(&mut cpu, dst_offset, src_l)?;
        dst.overwrite_from_cpu(&cpu)
    }

    fn copy2d(
        &self,
        dst: &mut Self,
        d1: usize,
        d2: usize,
        src_s: usize,
        dst_s: usize,
        src_o: usize,
        dst_o: usize,
    ) -> Result<()> {
        dst.invalidate_mirror();
        if shaders::copy2d(self, dst, d1, d2, src_s, dst_s, src_o, dst_o)? {
            return Ok(());
        }
        // An idle stream may append a scalar, an embedding or odd-width
        // audio rows. shaders::copy2d already validated both spans. Preserve
        // untouched columns without downloading the entire destination.
        if self.dtype == dst.dtype
            && self.buffer != dst.buffer
            && !self.prefer_local
            && (d1 == 1 || dst_s >= d2)
        {
            self.record_host_fallback();
            let bytes = self.dtype.size_in_bytes();
            let source = self.as_bytes()?;
            let target = dst.as_bytes_mut()?;
            for row in 0..d1 {
                let i = (src_o + row * src_s) * bytes;
                let j = (dst_o + row * dst_s) * bytes;
                target[j..j + d2 * bytes].copy_from_slice(&source[i..i + d2 * bytes]);
            }
            let copied = d1 * d2 * bytes;
            self.device.ctx().diagnostics.readback(copied);
            dst.device.ctx().diagnostics.upload(copied);
            return Ok(());
        }
        self.record_host_fallback();
        let src = self.host_snapshot()?;
        let mut cpu = dst.host_snapshot()?;
        src.copy2d(&mut cpu, d1, d2, src_s, dst_s, src_o, dst_o)?;
        dst.overwrite_from_cpu(&cpu)
    }

    fn avg_pool2d(&self, layout: &Layout, k: (usize, usize), s: (usize, usize)) -> Result<Self> {
        let view = self.host_snapshot()?;
        self.upload(view.avg_pool2d(layout, k, s)?)
    }

    fn max_pool2d(&self, layout: &Layout, k: (usize, usize), s: (usize, usize)) -> Result<Self> {
        let view = self.host_snapshot()?;
        self.upload(view.max_pool2d(layout, k, s)?)
    }

    fn upsample_nearest1d(&self, layout: &Layout, sz: usize) -> Result<Self> {
        let view = self.host_snapshot()?;
        self.upload(view.upsample_nearest1d(layout, sz)?)
    }

    fn upsample_nearest2d(&self, layout: &Layout, h: usize, w: usize) -> Result<Self> {
        let view = self.host_snapshot()?;
        self.upload(view.upsample_nearest2d(layout, h, w)?)
    }

    fn upsample_bilinear2d(
        &self,
        layout: &Layout,
        h: usize,
        w: usize,
        align_corners: bool,
        scale_h: Option<f64>,
        scale_w: Option<f64>,
    ) -> Result<Self> {
        let view = self.host_snapshot()?;
        self.upload(view.upsample_bilinear2d(layout, h, w, align_corners, scale_h, scale_w)?)
    }
}

impl BackendDevice for VulkanDevice {
    type Storage = VulkanStorage;

    fn new(gpu_id: usize) -> Result<Self> {
        Self::new(gpu_id)
    }

    fn set_seed(&self, seed: u64) -> Result<()> {
        use rand::SeedableRng;
        let mut rng = self
            .inner
            .rng
            .lock()
            .map_err(|_| Error::Msg("vulkan: rng lock poisoned".into()))?;
        *rng = (seed, rand::rngs::StdRng::seed_from_u64(seed));
        Ok(())
    }

    fn get_current_seed(&self) -> Result<u64> {
        let rng = self
            .inner
            .rng
            .lock()
            .map_err(|_| Error::Msg("vulkan: rng lock poisoned".into()))?;
        Ok(rng.0)
    }

    fn location(&self) -> crate::DeviceLocation {
        crate::DeviceLocation::Vulkan {
            gpu_id: self.gpu_id,
        }
    }

    fn same_device(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        if dtype.size_in_bytes() == 0 || dtype == DType::F8E8M0 {
            return Err(Error::UnsupportedDTypeForOp(dtype, "zeros").bt());
        }
        // Small, zero-initialized BHSD buffers (e.g. preallocated KV caches)
        // are repeatedly updated by copy2d and read by strided attention.
        // Initialization is a mapped host write, so never reuse pending scratch.
        let resident = matches!(dtype, DType::BF16 | DType::F16)
            && self.ctx().fast_local
            && matches!(shape.dims(), [1, _, _, 64 | 128])
            && shape.elem_count() <= 8 << 20;
        let storage = self.allocate(shape.elem_count(), dtype, false, resident)?;
        if storage.capacity_bytes > 0 {
            unsafe { std::ptr::write_bytes(storage.mapped, 0, storage.capacity_bytes) };
        }
        Ok(storage)
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        // Strided CPU fallback copies can read the rest of the allocation before all
        // slices have been filled. Initialize it before taking any host snapshots.
        self.zeros_impl(shape, dtype)
    }

    fn storage_from_slice<T: crate::WithDType>(&self, s: &[T]) -> Result<Self::Storage> {
        let bytes = unsafe {
            std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
        };
        self.upload_bytes(bytes, s.len(), T::DTYPE)
    }

    fn storage_from_cpu_storage(&self, cpu: &CpuStorage) -> Result<Self::Storage> {
        let (bytes, numel) = cpu_bytes(cpu);
        self.upload_bytes(bytes, numel, cpu.dtype())
    }

    fn storage_from_cpu_storage_owned(&self, cpu: CpuStorage) -> Result<Self::Storage> {
        self.storage_from_cpu_storage(&cpu)
    }

    fn rand_uniform(
        &self,
        shape: &Shape,
        dtype: DType,
        min: f64,
        max: f64,
    ) -> Result<Self::Storage> {
        use rand::Rng;
        let elem_count = shape.elem_count();
        let mut guard = self
            .inner
            .rng
            .lock()
            .map_err(|_| Error::Msg("vulkan: rng lock poisoned".into()))?;
        let rng = &mut guard.1;
        let cpu = match dtype {
            DType::BF16 => {
                let u = rand::distr::Uniform::new(bf16::from_f64(min), bf16::from_f64(max))
                    .map_err(Error::wrap)?;
                CpuStorage::BF16((0..elem_count).map(|_| rng.sample::<bf16, _>(u)).collect())
            }
            DType::F16 => {
                let u = rand::distr::Uniform::new(f16::from_f64(min), f16::from_f64(max))
                    .map_err(Error::wrap)?;
                CpuStorage::F16((0..elem_count).map(|_| rng.sample::<f16, _>(u)).collect())
            }
            DType::F8E4M3 => {
                let u = rand::distr::Uniform::new(F8E4M3::from_f64(min), F8E4M3::from_f64(max))
                    .map_err(Error::wrap)?;
                CpuStorage::F8E4M3(
                    (0..elem_count)
                        .map(|_| rng.sample::<F8E4M3, _>(u))
                        .collect(),
                )
            }
            DType::F32 => {
                let u = rand::distr::Uniform::new(min as f32, max as f32).map_err(Error::wrap)?;
                CpuStorage::F32((0..elem_count).map(|_| rng.sample::<f32, _>(u)).collect())
            }
            DType::F64 => {
                let u = rand::distr::Uniform::new(min, max).map_err(Error::wrap)?;
                CpuStorage::F64((0..elem_count).map(|_| rng.sample::<f64, _>(u)).collect())
            }
            _ => return Err(Error::UnsupportedDTypeForOp(dtype, "rand_uniform").bt()),
        };
        drop(guard);
        self.storage_from_cpu_storage(&cpu)
    }

    fn rand_normal(
        &self,
        shape: &Shape,
        dtype: DType,
        mean: f64,
        std: f64,
    ) -> Result<Self::Storage> {
        use rand::distr::Distribution;
        let elem_count = shape.elem_count();
        let mut guard = self
            .inner
            .rng
            .lock()
            .map_err(|_| Error::Msg("vulkan: rng lock poisoned".into()))?;
        let rng = &mut guard.1;
        let cpu = match dtype {
            DType::BF16 => {
                let n = rand_distr::Normal::new(bf16::from_f64(mean), bf16::from_f64(std))
                    .map_err(Error::wrap)?;
                CpuStorage::BF16((0..elem_count).map(|_| n.sample(rng)).collect())
            }
            DType::F16 => {
                let n = rand_distr::Normal::new(f16::from_f64(mean), f16::from_f64(std))
                    .map_err(Error::wrap)?;
                CpuStorage::F16((0..elem_count).map(|_| n.sample(rng)).collect())
            }
            DType::F8E4M3 => {
                let n = rand_distr::Normal::new(F8E4M3::from_f64(mean), F8E4M3::from_f64(std))
                    .map_err(Error::wrap)?;
                CpuStorage::F8E4M3((0..elem_count).map(|_| n.sample(rng)).collect())
            }
            DType::F32 => {
                let n = rand_distr::Normal::new(mean as f32, std as f32).map_err(Error::wrap)?;
                CpuStorage::F32((0..elem_count).map(|_| n.sample(rng)).collect())
            }
            DType::F64 => {
                let n = rand_distr::Normal::new(mean, std).map_err(Error::wrap)?;
                CpuStorage::F64((0..elem_count).map(|_| n.sample(rng)).collect())
            }
            _ => return Err(Error::UnsupportedDTypeForOp(dtype, "rand_normal").bt()),
        };
        drop(guard);
        self.storage_from_cpu_storage(&cpu)
    }

    fn synchronize(&self) -> Result<()> {
        shaders::wait_idle(self)
    }
}

/// CPU matmul of the fixed exec modes ([`shaders::scoped_exec_mode`]). The CPU GEMM computes a
/// single-row product (`m == 1`) along another code path than `m >= 2`, which changes that
/// row's bits (rows 2..299 of a 300-row call match every other row count). A 1-row matmul is
/// therefore run on two copies of the row and the first is kept, so that a row's result never
/// depends on the row count of the call.
fn host_matmul_row_invariant(
    lhs: &CpuStorage,
    rhs: &CpuStorage,
    (b, m, n, k): (usize, usize, usize, usize),
    lhs_l: &Layout,
    rhs_l: &Layout,
) -> Result<CpuStorage> {
    if m != 1 {
        return lhs.matmul(rhs, (b, m, n, k), lhs_l, rhs_l);
    }
    let dims = lhs_l.dims();
    let r = dims.len();
    let twice = CpuStorage::U32(vec![0, 0]);
    let lhs2 = lhs.index_select(&twice, lhs_l, &Layout::contiguous(2), r - 2)?;
    let mut dims2 = dims.to_vec();
    dims2[r - 2] = 2;
    let out2 = lhs2.matmul(
        rhs,
        (b, 2, n, k),
        &Layout::contiguous(dims2.as_slice()),
        rhs_l,
    )?;
    let first = CpuStorage::U32(vec![0]);
    out2.index_select(
        &first,
        &Layout::contiguous((b, 2, n)),
        &Layout::contiguous(1),
        1,
    )
}
