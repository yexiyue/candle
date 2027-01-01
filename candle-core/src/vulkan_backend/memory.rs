// Adapted for TaleChime Candle 0.11.1 from Qntology/candle-rocm-vulkan (Apache-2.0). See NOTICE.
//! Memory topology is a device fact. Preferences only order compatible types.
use super::*;
use std::cmp::Reverse;
use vk::{MemoryHeapFlags as Heap, MemoryPropertyFlags as Flags, PhysicalDeviceType as Kind};

const LARGE_BAR: u64 = 512 << 20;

pub(super) fn unified(ctx: &VulkanContext) -> bool {
    ctx.default_native
}

pub(super) fn discrete_buffers(ctx: &VulkanContext) -> bool {
    ctx.separate_memory
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Use {
    Weights,
    Scratch,
}

#[derive(Clone, Copy)]
enum Access {
    Mapped { prefer_device: bool },
    Gpu(Use),
}

fn ranked_types(
    mp: &vk::PhysicalDeviceMemoryProperties,
    discrete: bool,
    access: Access,
    mask: u32,
) -> Vec<u32> {
    let mut types = Vec::new();
    for i in 0..mp.memory_type_count {
        let ty = mp.memory_types[i as usize];
        let f = ty.property_flags;
        if mask & (1 << i) == 0
            || f.intersects(Flags::LAZILY_ALLOCATED | Flags::PROTECTED)
            || (f.contains(Flags::HOST_VISIBLE) && !f.contains(Flags::HOST_COHERENT))
        {
            continue;
        }
        let heap = mp.memory_heaps[ty.heap_index as usize];
        let local = f.contains(Flags::DEVICE_LOCAL) && heap.flags.contains(Heap::DEVICE_LOCAL);
        let mapped = f.contains(Flags::HOST_VISIBLE | Flags::HOST_COHERENT);
        let cached = f.contains(Flags::HOST_CACHED);
        let rank = match access {
            Access::Mapped { prefer_device } if mapped => {
                let bar = discrete && local;
                if prefer_device && local && heap.size >= LARGE_BAR {
                    0
                } else if cached && !bar {
                    1
                } else if !bar {
                    2
                } else if cached {
                    3
                } else {
                    4
                }
            }
            Access::Mapped { .. } => continue,
            Access::Gpu(Use::Scratch) if local => u8::from(mapped),
            Access::Gpu(Use::Weights) if discrete && local && (!mapped || heap.size >= 1 << 30) => {
                u8::from(mapped)
            }
            Access::Gpu(Use::Weights) if !discrete && mapped => u8::from(!local),
            Access::Gpu(Use::Weights) if !discrete && local => 2,
            _ => continue,
        };
        types.push((rank, Reverse(heap.size), i));
    }
    types.sort_unstable();
    types.into_iter().map(|(_, _, i)| i).collect()
}

pub(super) fn candidates(ctx: &VulkanContext, use_: Use, type_bits: u32) -> Vec<u32> {
    ranked_types(
        &ctx.memory_properties,
        discrete_buffers(ctx),
        Access::Gpu(use_),
        type_bits,
    )
}

pub(super) struct Topology {
    pub(super) separate: bool,
    pub(super) shared: bool,
    pub(super) mapped_local: u32,
    pub(super) upload: Vec<u32>,
    pub(super) readback: Vec<u32>,
}

impl Topology {
    pub(super) fn new(
        mp: &vk::PhysicalDeviceMemoryProperties,
        kind: Kind,
        prefer_device: bool,
    ) -> Result<Self> {
        let separate = kind == Kind::DISCRETE_GPU;
        let shared = kind == Kind::INTEGRATED_GPU;
        let mapped =
            |prefer_device| ranked_types(mp, separate, Access::Mapped { prefer_device }, u32::MAX);
        let readback = mapped(false);
        if readback.is_empty() {
            crate::bail!("vulkan: device exposes no HOST_VISIBLE|HOST_COHERENT memory type")
        }
        let upload = if prefer_device {
            mapped(true)
        } else {
            readback.clone()
        };
        let mapped_local = readback.iter().fold(0, |mask, &i| {
            let ty = mp.memory_types[i as usize];
            let heap = mp.memory_heaps[ty.heap_index as usize];
            if separate
                && ty.property_flags.contains(Flags::DEVICE_LOCAL)
                && heap.flags.contains(Heap::DEVICE_LOCAL)
                && heap.size >= LARGE_BAR
            {
                mask | (1 << i)
            } else {
                mask
            }
        });
        Ok(Self {
            separate,
            shared,
            mapped_local,
            upload,
            readback,
        })
    }
}

type Budgets = ([u64; vk::MAX_MEMORY_HEAPS], [u64; vk::MAX_MEMORY_HEAPS]);

pub(super) fn heap_budgets(ctx: &VulkanContext) -> Option<Budgets> {
    if !ctx.memory_budget_ext {
        return None;
    }
    let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
    unsafe {
        ctx.instance()
            .get_physical_device_memory_properties2(ctx.physical, &mut props)
    };
    Some((b.heap_budget, b.heap_usage))
}

fn available(total: u64, own: u64, reported: Option<(u64, u64)>) -> u64 {
    match reported {
        Some((budget, usage)) => budget.min(total).saturating_sub(usage.max(own)),
        None => total.saturating_sub(own),
    }
}

fn heap_free(ctx: &VulkanContext, heap: usize, budgets: &Option<Budgets>) -> u64 {
    let h = ctx.memory_properties.memory_heaps[heap];
    // Raw buffers currently report totals per memory class. A driver budget
    // already includes them and identifies the exact heap (including small BARs).
    let gpu = if h.flags.contains(Heap::DEVICE_LOCAL) {
        &ctx.gpu.local_bytes
    } else {
        &ctx.gpu.shared_bytes
    };
    let own = ctx.mapped_bytes[heap]
        .load(Ordering::Relaxed)
        .saturating_add(if budgets.is_none() {
            gpu.load(Ordering::Relaxed)
        } else {
            0
        });
    available(
        h.size,
        own as u64,
        budgets.as_ref().map(|(b, u)| (b[heap], u[heap])),
    )
}

pub(super) fn heap_fits(
    ctx: &VulkanContext,
    heap: usize,
    size: u64,
    budgets: &Option<Budgets>,
) -> bool {
    if ctx.allocation_count() >= ctx.max_allocations {
        return false;
    }
    let h = ctx.memory_properties.memory_heaps[heap];
    let reserve = if h.flags.contains(Heap::DEVICE_LOCAL) {
        ctx.vram_reserve
    } else {
        1 << 30
    };
    fits_with_reserve(size, heap_free(ctx, heap, budgets), h.size, reserve)
}

fn fits_with_reserve(size: u64, free: u64, total: u64, reserve: u64) -> bool {
    size <= free.saturating_sub(reserve.min(total / 4))
}

pub(super) fn working_heaps(ctx: &VulkanContext) -> Vec<usize> {
    let mut heaps = Vec::new();
    for t in candidates(ctx, Use::Weights, u32::MAX) {
        let h = ctx.memory_properties.memory_types[t as usize].heap_index as usize;
        if !heaps.contains(&h) {
            heaps.push(h);
        }
    }
    heaps
}

impl VulkanDevice {
    /// Free and total bytes across distinct working heaps.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let ctx = self.ctx();
        let mut heaps = if qgpu::enabled(self) {
            working_heaps(ctx)
        } else {
            Vec::new()
        };
        if heaps.is_empty() {
            heaps.push(
                ctx.memory_properties.memory_types[ctx.memory_types[0] as usize].heap_index
                    as usize,
            );
        }
        let budgets = heap_budgets(ctx);
        let (mut free, mut total) = (0usize, 0usize);
        for h in heaps {
            free = free.saturating_add(heap_free(ctx, h, &budgets) as usize);
            total = total.saturating_add(ctx.memory_properties.memory_heaps[h].size as usize);
        }
        Ok((free, total))
    }
    /// Bytes of device memory held by this device, including released
    /// buffers kept in the reuse pool.
    pub fn allocated_bytes(&self) -> usize {
        self.inner.allocated_bytes.load(Ordering::Relaxed)
    }

    /// Bytes held by released buffers waiting for reuse.
    pub fn pooled_bytes(&self) -> usize {
        self.inner.pool.lock().map(|p| p.bytes).unwrap_or(0)
    }

    /// Flushes pending GPU work, waits for idle, and returns cached/scratch buffers to the driver.
    pub fn trim_memory_pool(&self) -> Result<()> {
        // Maintain lock order: scratch -> exec (via release_scratch_synced), then wait_idle + trim.
        qgpu::release_scratch_synced(self)?;
        shaders::wait_idle(self)?;
        self.inner.trim_pool();
        Ok(())
    }

    /// Frees the scratch buffer of the GPU quantized matmuls once the queue is idle (it is
    /// re-created on demand). The reuse pool is left alone, see [`Self::trim_memory_pool`].
    pub fn release_workspaces(&self) -> Result<()> {
        qgpu::release_scratch_synced(self)?;
        shaders::wait_idle(self)?;
        Ok(())
    }

    /// Allocates a mapped host visible buffer of `numel` elements of `dtype`.
    pub(crate) fn alloc_buffer(&self, numel: usize, dtype: DType) -> Result<VulkanStorage> {
        self.allocate(numel, dtype, false, false)
    }

    /// Fully overwritten by a compute dispatch. Never use this for mapped host
    /// writes: the previous user may still be in the current command buffer.
    pub(crate) fn alloc_kernel_output(&self, numel: usize, dtype: DType) -> Result<VulkanStorage> {
        let local = self.ctx().fast_local
            && matches!(dtype, DType::BF16 | DType::F16 | DType::F32)
            && (1024..=8 << 20).contains(&numel);
        self.allocate(numel, dtype, true, local)
    }

    pub(super) fn prefer_resident(&self, count: usize) -> bool {
        self.ctx().fast_local
            && count <= 8 << 20
            && self.ctx().gpu.quant_weights.load(Ordering::Relaxed) == 0
    }

    pub(super) fn alloc_projection(&self, count: usize) -> Result<VulkanStorage> {
        self.allocate(
            count,
            DType::F16,
            true,
            self.ctx().fast_local && count <= 8 << 20,
        )
    }

    pub(super) fn allocate(
        &self,
        numel: usize,
        dtype: DType,
        gpu_only: bool,
        resident: bool,
    ) -> Result<VulkanStorage> {
        self.allocate_for(
            numel,
            dtype,
            gpu_only,
            if resident {
                Placement::Resident
            } else {
                Placement::Upload
            },
        )
    }

    pub(super) fn alloc_readback(&self, numel: usize, dtype: DType) -> Result<VulkanStorage> {
        self.allocate_for(numel, dtype, true, Placement::Readback)
    }

    fn allocate_for(
        &self,
        numel: usize,
        dtype: DType,
        gpu_only: bool,
        placement: Placement,
    ) -> Result<VulkanStorage> {
        let bytes = numel
            .checked_mul(elem_size(dtype))
            .ok_or_else(|| Error::Msg("vulkan: overflow in storage size".into()))?;
        let ctx = self.ctx();
        ctx.check_batch_error()?;
        let backing = bucket_size(bytes)?;
        let types = match placement {
            Placement::Readback => &ctx.readback_types,
            _ => &ctx.memory_types,
        };
        let resident =
            matches!(placement, Placement::Resident) && ctx.fast_local && !ctx.use_slabs();
        let preferred = if resident {
            ctx.mapped_local_types
        } else {
            1 << types[0]
        };
        // Rebind only to a later full GPU write ordered by the command stream.
        // Mapped host writes must wait for a buffer returned by fence completion.
        let scratch = if gpu_only
            && backing <= POOL_MAX_BUFFER
            && ctx.has_pending_gpu_work.load(Ordering::Acquire)
        {
            ctx.deferred_returns.lock().ok().and_then(|mut pending| {
                let pos = pending.iter().rposition(|(_, b)| {
                    b.bucket == backing && preferred & (1 << b.memory_type) != 0
                })?;
                Some(pending.swap_remove(pos).1)
            })
        } else {
            None
        };
        let reused = scratch.or_else(|| {
            if backing > POOL_MAX_BUFFER {
                return None;
            }
            let mut pool = ctx.pool.lock().ok()?;
            let b = types
                .iter()
                .filter(|&&mt| preferred & (1 << mt) != 0)
                .find_map(|&mt| pool.free.get_mut(&(backing, mt))?.pop())?;
            pool.bytes -= b.alloc_size;
            Some(b)
        });
        let slab_ok = backing <= SLAB_MAX_BUCKET;
        let dedicated = || self.alloc_dedicated(backing, types, resident);
        let alloc = || {
            if slab_ok && ctx.use_slabs() {
                if let Ok(s) = self.alloc_slab(backing, types) {
                    return Ok(s);
                }
                ctx.check_batch_error()?;
            }
            dedicated()
        };
        let b = match reused {
            Some(b) => b,
            None => match alloc() {
                Ok(b) => b,
                Err(first) => {
                    ctx.check_batch_error()?;
                    shaders::flush(self)?;
                    ctx.trim_pool();
                    dedicated().or_else(|_| {
                        ctx.check_batch_error()?;
                        if slab_ok {
                            self.alloc_slab(backing, types).map_err(|_| first)
                        } else {
                            Err(first)
                        }
                    })?
                }
            },
        };
        Ok(VulkanStorage {
            buffer: b.buffer,
            memory: b.memory,
            mapped: b.mapped,
            capacity_bytes: bytes,
            memory_type: b.memory_type,
            generation: next_generation(),
            alloc_size: b.alloc_size,
            bucket: backing,
            prefer_local: ctx.is_bar(b.memory_type),
            slot: b.slot,
            dtype,
            numel,
            device: self.clone(),
            mirror: Default::default(),
            rhs_uses: AtomicU32::new(0),
            index_bound: None,
        })
    }

    fn create_raw_buffer(&self, size: usize) -> Result<vk::Buffer> {
        unsafe {
            self.inner.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size as vk::DeviceSize)
                    .usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::TRANSFER_DST,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .map_err(|e| {
            if e == vk::Result::ERROR_DEVICE_LOST {
                self.ctx().isolate_device_loss(&Error::Msg(
                    "vulkan create_buffer: ERROR_DEVICE_LOST".into(),
                ));
            }
            Error::Msg(format!("vulkan create_buffer ({size} bytes) failed: {e:?}"))
        })
    }

    fn allocate_host_memory(
        &self,
        size: u64,
        type_bits: u32,
        types: &[u32],
        resident: bool,
    ) -> Result<(vk::DeviceMemory, u32, *mut u8)> {
        let ctx = self.ctx();
        let _guard = ctx
            .allocation_lock
            .lock()
            .map_err(|_| Error::Msg("vulkan: allocator poisoned".into()))?;
        ctx.check_batch_error()?;
        let live = ctx.live_allocations.load(Ordering::Relaxed);
        if ctx.allocation_count() >= ctx.max_allocations {
            crate::bail!("vulkan: device allocation count exhausted")
        }
        let budgets = heap_budgets(ctx);
        let local = if resident { ctx.mapped_local_types } else { 0 };
        let mut last_err = None;
        for mask in [type_bits & local, type_bits & !local] {
            for &mt in types {
                if mask & (1 << mt) == 0 {
                    continue;
                }
                let heap = ctx.heap(mt);
                let fits = if ctx.is_bar(mt) {
                    heap_fits(ctx, heap, size, &budgets)
                } else {
                    size <= heap_free(ctx, heap, &budgets)
                };
                if !fits {
                    continue;
                }
                let info = vk::MemoryAllocateInfo::default()
                    .allocation_size(size)
                    .memory_type_index(mt);
                let memory = match unsafe { ctx.device.allocate_memory(&info, None) } {
                    Ok(m) => m,
                    Err(e) => {
                        ctx.check_allocation_error(e)?;
                        last_err = Some(e);
                        continue;
                    }
                };
                let mapped = match unsafe {
                    ctx.device
                        .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                } {
                    Ok(ptr) => ptr.cast::<u8>(),
                    Err(e) => {
                        unsafe {
                            ctx.device.free_memory(memory, None);
                        }
                        ctx.check_allocation_error(e)?;
                        last_err = Some(e);
                        continue;
                    }
                };
                ctx.mapped_bytes[heap].fetch_add(size as usize, Ordering::Relaxed);
                ctx.allocated_bytes
                    .fetch_add(size as usize, Ordering::Relaxed);
                ctx.live_allocations.fetch_add(1, Ordering::Relaxed);
                ctx.diagnostics.allocated(size as usize);
                return Ok((memory, mt, mapped));
            }
        }
        crate::bail!("vulkan: no compatible mapped heap with room for {size} bytes ({live} allocations, last error {last_err:?})")
    }

    fn alloc_dedicated(
        &self,
        backing: usize,
        types: &[u32],
        resident: bool,
    ) -> Result<PooledBuffer> {
        let ctx = self.ctx();
        let buffer = self.create_raw_buffer(backing)?;
        let req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let (memory, memory_type, mapped) = self
            .allocate_host_memory(req.size, req.memory_type_bits, types, resident)
            .inspect_err(|_| unsafe { ctx.device.destroy_buffer(buffer, None) })?;
        let b = PooledBuffer {
            buffer,
            memory,
            memory_type,
            mapped,
            alloc_size: req.size as usize,
            bucket: backing,
            slot: None,
        };
        if let Err(e) = unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe { ctx.release(b) };
            ctx.check_allocation_error(e)?;
            crate::bail!("vulkan bind_buffer_memory failed: {e:?}")
        }
        Ok(b)
    }

    /// One buffer bound to a slot of a shared slab allocation. Slabs keep the
    /// number of device memory allocations far below `maxMemoryAllocationCount`
    /// (4096 on most Windows drivers) when many tensors are alive.
    fn alloc_slab(&self, backing: usize, types: &[u32]) -> Result<PooledBuffer> {
        let ctx = &self.inner;
        let buffer = self.create_raw_buffer(backing)?;
        let req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let align = (req.alignment as usize).max(1);
        let need = req.size as usize;
        let Some(stride) = need
            .checked_next_multiple_of(align)
            .filter(|&s| s != 0 && s <= isize::MAX as usize)
        else {
            unsafe { ctx.device.destroy_buffer(buffer, None) };
            crate::bail!("vulkan: slab stride overflow")
        };
        let fits = |c: &SlabChunk| {
            !c.free.is_empty()
                && c.stride >= need
                && c.stride.is_multiple_of(align)
                && req.memory_type_bits & (1 << c.memory_type) != 0
        };
        let mut slabs = match ctx.slabs.lock() {
            Ok(s) => s,
            Err(_) => {
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                return Err(Error::Msg("vulkan: slab state poisoned".into()));
            }
        };
        let list = slabs.entry(backing).or_default();
        let idx = match types
            .iter()
            .find_map(|&mt| list.iter().position(|c| c.memory_type == mt && fits(c)))
        {
            Some(i) => i,
            None => {
                let slots = (SLAB_CHUNK_BYTES / stride).clamp(1, SLAB_MAX_SLOTS);
                let size = stride * slots;
                let (memory, memory_type, mapped) = self
                    .allocate_host_memory(size as u64, req.memory_type_bits, types, false)
                    .inspect_err(|_| unsafe { ctx.device.destroy_buffer(buffer, None) })?;
                list.push(SlabChunk {
                    memory,
                    memory_type,
                    mapped,
                    alloc_size: size,
                    stride,
                    free: (0..slots as u32).rev().collect(),
                    in_use: 0,
                });
                list.len() - 1
            }
        };
        let chunk = &mut list[idx];
        let slot = match chunk.free.pop() {
            Some(s) => s,
            None => {
                drop(slabs);
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                return Err(Error::Msg("vulkan: slab has no free slot".into()));
            }
        };
        let offset = slot as usize * chunk.stride;
        if let Err(e) = unsafe {
            ctx.device
                .bind_buffer_memory(buffer, chunk.memory, offset as vk::DeviceSize)
        } {
            chunk.free.push(slot);
            let empty = chunk.in_use == 0;
            if empty {
                unsafe { ctx.free_chunk(list.swap_remove(idx)) };
            }
            drop(slabs);
            unsafe { ctx.device.destroy_buffer(buffer, None) };
            ctx.check_allocation_error(e)?;
            return Err(Error::Msg(format!(
                "vulkan bind_buffer_memory failed: {e:?}"
            )));
        }
        chunk.in_use += 1;
        Ok(PooledBuffer {
            buffer,
            memory: chunk.memory,
            memory_type: chunk.memory_type,
            mapped: unsafe { chunk.mapped.add(offset) },
            alloc_size: chunk.stride,
            bucket: backing,
            slot: Some(slot),
        })
    }

    /// Number of live device memory allocations (buffers and slabs).
    pub fn live_allocations(&self) -> usize {
        self.inner.live_allocations.load(Ordering::Relaxed)
    }

    /// Uploads `data` (raw bytes of `numel` elements of `dtype`) to a new buffer.
    pub(crate) fn upload_bytes(
        &self,
        data: &[u8],
        numel: usize,
        dtype: DType,
    ) -> Result<VulkanStorage> {
        let storage = self.alloc_buffer(numel, dtype)?;
        if data.len() != storage.capacity_bytes {
            crate::bail!(
                "vulkan upload: {} bytes for {numel} elements of {dtype:?}",
                data.len()
            )
        }
        if !data.is_empty() {
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), storage.mapped, data.len()) };
        }
        self.ctx().diagnostics.upload(data.len());
        Ok(storage)
    }

    /// Uploads a slice of `u32` parameters to a fresh buffer without flushing pending GPU work.
    pub(crate) fn upload_u32_slice(&self, vals: &[u32]) -> Result<VulkanStorage> {
        let bytes = unsafe {
            std::slice::from_raw_parts(vals.as_ptr() as *const u8, std::mem::size_of_val(vals))
        };
        self.upload_bytes(bytes, vals.len(), DType::U32)
    }
}

pub(crate) struct PooledBuffer {
    pub(super) buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    alloc_size: usize,
    bucket: usize,
    memory_type: u32,
    /// Slot index when the buffer lives in a slab allocation.
    slot: Option<u32>,
}

#[derive(Default)]
pub(crate) struct Pool {
    free: HashMap<(usize, u32), Vec<PooledBuffer>>,
    bytes: usize,
}

/// One device memory allocation shared by `slots` buffers of the same bucket.
pub(super) struct SlabChunk {
    memory: vk::DeviceMemory,
    memory_type: u32,
    mapped: *mut u8,
    alloc_size: usize,
    stride: usize,
    free: Vec<u32>,
    in_use: usize,
}

impl VulkanContext {
    unsafe fn release(&self, b: PooledBuffer) {
        if let Some(slot) = b.slot {
            unsafe { self.device.destroy_buffer(b.buffer, None) };
            self.release_slot(b.bucket, b.memory, slot);
            return;
        }
        unsafe {
            self.device.unmap_memory(b.memory);
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
        self.account_free(b.memory_type, b.alloc_size);
    }

    /// Returns a slab slot; the allocation is freed with its last slot.
    fn release_slot(&self, bucket: usize, memory: vk::DeviceMemory, slot: u32) {
        let emptied = {
            let mut slabs = match self.slabs.lock() {
                Ok(s) => s,
                Err(_) => return,
            };
            let Some(list) = slabs.get_mut(&bucket) else {
                return;
            };
            let Some(i) = list.iter().position(|c| c.memory == memory) else {
                return;
            };
            let chunk = &mut list[i];
            chunk.free.push(slot);
            chunk.in_use = chunk.in_use.saturating_sub(1);
            if chunk.in_use == 0 {
                Some(list.swap_remove(i))
            } else {
                None
            }
        };
        if let Some(chunk) = emptied {
            unsafe { self.free_chunk(chunk) };
        }
    }

    pub(super) unsafe fn free_chunk(&self, chunk: SlabChunk) {
        unsafe {
            self.device.unmap_memory(chunk.memory);
            self.device.free_memory(chunk.memory, None);
        }
        self.account_free(chunk.memory_type, chunk.alloc_size);
    }

    fn use_slabs(&self) -> bool {
        match self.slab_mode {
            1 => true,
            2 => false,
            _ => self.allocation_count() >= self.max_allocations / 2,
        }
    }

    /// Extracts deferred buffers whose batch epoch has completed (`epoch <= upto_epoch`).
    /// Must be called while holding `exec` right after fence completion so buffers dropped by a
    /// newly opened batch on another thread are never reclaimed early.
    pub(crate) fn take_deferred_completed(&self, upto_epoch: u64) -> Vec<PooledBuffer> {
        let mut def = match self.deferred_returns.lock() {
            Ok(v) => v,
            Err(_) => return Vec::new(),
        };
        let mut ready = Vec::new();
        let mut i = 0;
        while i < def.len() {
            if def[i].0 <= upto_epoch {
                ready.push(def.swap_remove(i).1);
            } else {
                i += 1;
            }
        }
        ready
    }

    /// Returns completed buffers to `pool` (or releases them if over `pool_limit`).
    fn recycle(&self, b: PooledBuffer) {
        if b.bucket <= POOL_MAX_BUFFER {
            if let Ok(mut pool) = self.pool.lock() {
                if b.alloc_size <= self.pool_limit.saturating_sub(pool.bytes) {
                    pool.bytes += b.alloc_size;
                    pool.free
                        .entry((b.bucket, b.memory_type))
                        .or_default()
                        .push(b);
                    return;
                }
            }
        }
        unsafe { self.release(b) };
    }

    pub(crate) fn recycle_buffers(&self, buffers: Vec<PooledBuffer>) {
        for buffer in buffers {
            self.recycle(buffer);
        }
    }

    pub(crate) fn drain_deferred_returns(&self) {
        let done = self.completed_epoch.load(Ordering::Acquire);
        let ready = self.take_deferred_completed(done);
        self.recycle_buffers(ready);
    }

    pub(crate) fn check_batch_error(&self) -> Result<()> {
        if let Some(msg) = self.batch_error.get() {
            crate::bail!("vulkan: prior batched GPU submission failed: {msg}")
        }
        Ok(())
    }

    pub(crate) fn record_batch_error(&self, msg: String) {
        self.native_ok.store(false, Ordering::Release);
        let _ = self.batch_error.set(msg);
    }

    pub(super) fn trim_pool(&self) {
        // Only drain deferred buffers whose batch has already completed; never free buffers still
        // referenced by an open/unsubmitted command buffer.
        self.drain_deferred_returns();
        let drained: Vec<PooledBuffer> = match self.pool.lock() {
            Ok(mut pool) => {
                pool.bytes = 0;
                pool.free.drain().flat_map(|(_, v)| v).collect()
            }
            Err(_) => return,
        };
        for b in drained {
            unsafe { self.release(b) };
        }
    }
}

/// Allocation size class: powers of two up to 1 MiB, then 1 MiB steps.
fn bucket_size(bytes: usize) -> Result<usize> {
    if bytes > isize::MAX as usize {
        crate::bail!("vulkan: storage exceeds host address space")
    }
    let b = bytes.max(256);
    if b <= (1 << 20) {
        Ok(b.next_power_of_two())
    } else {
        Ok(b.div_ceil(1 << 20) << 20)
    }
}

const POOL_MAX_BUFFER: usize = 256 << 20;

/// Buckets up to this size can be carved out of shared slab allocations.
const SLAB_MAX_BUCKET: usize = 16 << 20;
/// Target size of one slab allocation.
const SLAB_CHUNK_BYTES: usize = 64 << 20;
/// Upper bound on the number of slots in one slab.
const SLAB_MAX_SLOTS: usize = 1024;

impl Drop for VulkanStorage {
    fn drop(&mut self) {
        let ctx = &self.device.inner;
        let b = PooledBuffer {
            buffer: self.buffer,
            memory: self.memory,
            mapped: self.mapped,
            alloc_size: self.alloc_size,
            bucket: self.bucket,
            memory_type: self.memory_type,
            slot: self.slot,
        };
        if ctx.has_pending_gpu_work.load(Ordering::Acquire) {
            let mut def = ctx
                .deferred_returns
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            // The fence may have completed while this thread waited for the lock.
            if ctx.has_pending_gpu_work.load(Ordering::Acquire) {
                let epoch = ctx.batch_epoch.load(Ordering::Acquire);
                def.push((epoch, b));
                return;
            }
        }
        ctx.recycle(b);
    }
}

enum Placement {
    Upload,
    Resident,
    Readback,
}

fn next_generation() -> u64 {
    static GENERATION: AtomicU64 = AtomicU64::new(1);
    GENERATION.fetch_add(1, Ordering::Relaxed)
}

impl VulkanContext {
    fn allocation_count(&self) -> usize {
        self.live_allocations
            .load(Ordering::Relaxed)
            .saturating_add(self.gpu.buffers.load(Ordering::Relaxed))
    }

    fn heap(&self, mt: u32) -> usize {
        self.memory_properties.memory_types[mt as usize].heap_index as usize
    }

    fn is_bar(&self, mt: u32) -> bool {
        self.separate_memory
            && self.memory_properties.memory_heaps[self.heap(mt)]
                .flags
                .contains(Heap::DEVICE_LOCAL)
    }

    fn account_free(&self, mt: u32, size: usize) {
        self.mapped_bytes[self.heap(mt)].fetch_sub(size, Ordering::Relaxed);
        self.allocated_bytes.fetch_sub(size, Ordering::Relaxed);
        self.live_allocations.fetch_sub(1, Ordering::Relaxed);
        self.diagnostics.freed(size);
    }

    pub(super) fn isolate_device_loss(&self, error: &Error) {
        self.shared
            .lost
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(self.physical);
        self.diagnostics.device_lost();
        self.record_batch_error(error.to_string());
    }

    fn check_allocation_error(&self, error: vk::Result) -> Result<()> {
        if error == vk::Result::ERROR_DEVICE_LOST {
            self.isolate_device_loss(&Error::Msg("vulkan memory: ERROR_DEVICE_LOST".into()));
            return self.check_batch_error();
        }
        Ok(())
    }
}

fn view_fits(layout: &Layout, len: usize) -> bool {
    let dims = layout.dims();
    if dims.len() != layout.stride().len() || layout.start_offset() > len {
        return false;
    }
    if dims.contains(&0) {
        return true;
    }
    let mut last = layout.start_offset();
    let mut count = 1usize;
    for (&dim, &stride) in dims.iter().zip(layout.stride()) {
        let Some(end) = (dim - 1)
            .checked_mul(stride)
            .and_then(|span| last.checked_add(span))
        else {
            return false;
        };
        let Some(n) = count.checked_mul(dim) else {
            return false;
        };
        count = n;
        last = end;
    }
    last < len
}

impl VulkanStorage {
    /// Changes on every checkout, including reuse of the same VkBuffer.
    pub fn allocation_generation(&self) -> u64 {
        self.generation
    }

    /// Actual backing heap, independent of the requested preference.
    pub fn heap_index(&self) -> u32 {
        self.device.ctx().heap(self.memory_type) as u32
    }

    pub(super) fn validate_view(&self, layout: &Layout) -> Result<()> {
        if !view_fits(layout, self.numel) {
            crate::bail!("vulkan: tensor view exceeds logical storage")
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heaps() -> vk::PhysicalDeviceMemoryProperties {
        let mut mp = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 2,
            memory_type_count: 3,
            ..Default::default()
        };
        mp.memory_heaps[0].size = 8 << 30;
        mp.memory_heaps[0].flags = Heap::DEVICE_LOCAL;
        mp.memory_heaps[1].size = 4 << 30;
        let mapped = Flags::HOST_VISIBLE | Flags::HOST_COHERENT;
        mp.memory_types[0].property_flags = Flags::DEVICE_LOCAL;
        mp.memory_types[1].property_flags = Flags::DEVICE_LOCAL | mapped;
        mp.memory_types[2].property_flags = Flags::HOST_CACHED | mapped;
        mp.memory_types[2].heap_index = 1;
        mp
    }

    #[test]
    fn mapped_discrete_memory_never_turns_into_uma() -> Result<()> {
        let mp = heaps();
        for prefer in [true, false] {
            let policy = Topology::new(&mp, Kind::DISCRETE_GPU, prefer)?;
            assert!(policy.separate && !policy.shared);
            assert_eq!(policy.upload[0], if prefer { 1 } else { 2 });
            assert_eq!(policy.readback[0], 2);
            assert_eq!(policy.mapped_local, 2);
            assert_eq!(
                ranked_types(&mp, true, Access::Gpu(Use::Weights), 7),
                [0, 1]
            );
            assert_eq!(ranked_types(&mp, true, Access::Gpu(Use::Scratch), 2), [1]);
            assert!(ranked_types(&mp, true, Access::Gpu(Use::Scratch), 4).is_empty());
        }
        let uma = Topology::new(&mp, Kind::INTEGRATED_GPU, false)?;
        assert!(uma.shared && !uma.separate);
        assert_eq!(uma.mapped_local, 0);
        assert_eq!(ranked_types(&mp, false, Access::Gpu(Use::Weights), 7)[0], 1);
        Ok(())
    }

    #[test]
    fn small_bar_or_device_only_vram_uses_host_staging() -> Result<()> {
        let mut mp = heaps();
        mp.memory_heaps[0].size = 256 << 20;
        assert_eq!(
            Topology::new(&mp, Kind::DISCRETE_GPU, true)?.mapped_local,
            0
        );
        mp.memory_types[1].property_flags = Flags::DEVICE_LOCAL;
        let policy = Topology::new(&mp, Kind::DISCRETE_GPU, true)?;
        assert_eq!(policy.upload, [2]);
        assert_eq!(policy.mapped_local, 0);
        mp.memory_types[2].property_flags |= Flags::PROTECTED;
        assert!(Topology::new(&mp, Kind::DISCRETE_GPU, false).is_err());
        Ok(())
    }

    #[test]
    fn exhausted_budget_cannot_wrap_or_ignore_live_allocations() {
        assert_eq!(available(1024, 768, None), 256);
        assert_eq!(available(1024, 768, Some((900, 10))), 132);
        assert_eq!(available(1024, 10, Some((900, 950))), 0);
        assert_eq!(available(1024, 0, Some((0, 0))), 0);
        assert_eq!(available(1024, u64::MAX, None), 0);
        assert!(fits_with_reserve(12, 268, 1024, 512));
        assert!(!fits_with_reserve(13, 268, 1024, 512));
        assert!(!fits_with_reserve(u64::MAX, 100, 1024, 512));
        assert!(bucket_size(usize::MAX).is_err());
        assert_ne!(next_generation(), next_generation());
    }

    #[test]
    fn views_are_bounded_by_logical_elements_not_bucket_padding() {
        let view = |stride, offset| Layout::new(Shape::from((2, 3)), vec![stride, 1], offset);
        assert!(view_fits(&view(5, 2), 10));
        assert!(!view_fits(&view(5, 3), 10));
        assert!(!view_fits(&view(usize::MAX, 1), 10));
        assert!(!view_fits(&view(0, usize::MAX), 10));
        assert!(view_fits(&view(0, 0), 3));
        assert!(!view_fits(&Layout::new(Shape::from((2, 3)), vec![1], 0), 6));
    }
}
