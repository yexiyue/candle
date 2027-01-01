// Adapted for TaleChime Candle 0.11.1 from Qntology/candle-rocm-vulkan (Apache-2.0). See NOTICE.
//! One command stream per Vulkan context. Every batch is encoded afresh,
//! including descriptor writes, constants and barriers. Only the *storage*
//! for the primary and descriptor sets survives a completed submission.
//! A recycled handle can therefore never select an old command stream.
use super::super::{PooledBuffer, VulkanContext};
use super::{
    adaptive_batch_flops, env_flag, sync_submit_enabled, vk_err, Op, VulkanDevice, HOST_WAITS,
    MAX_BINDINGS, MAX_SETS, NATIVE_EXEC, SUBMIT_COUNT,
};
use crate::{Error, Result};
use ash::vk;
use std::sync::{atomic::Ordering, OnceLock};

/// Reusable command buffer, descriptor pool and fence. Guarded by the
/// context's `exec` mutex, which also serializes access to the queue.
///
/// Dispatches are recorded lazily into `cmd` with compute/transfer pipeline
/// barriers between consecutive ops, and flushed in a single `vkQueueSubmit`
/// on host readback (`VulkanStorage::ensure_host_visible_res`), `synchronize()`,
/// `run_ops_sync`, or when the batch reaches `MAX_SETS` dispatches.
pub(crate) struct ExecState {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    desc_pool: vk::DescriptorPool,
    // Kernel::new constructs identical compute/storage layouts for each
    // binding count. Never update a set twice within a pending submission.
    sets: [Vec<vk::DescriptorSet>; MAX_BINDINGS as usize + 1],
    cursors: [usize; MAX_BINDINGS as usize + 1],
    allocated: u32,
    fence: vk::Fence,
    copy_bytes: u64,
    recorded_dispatches: u32,
    recorded_flops: u64,
    active_epoch: u64,
    // Keep both readers and writers until the fence signals. A CPU
    // overwrite also has to wait for commands that only read the old value.
    pending_buffers: std::collections::HashSet<vk::Buffer>,
}

impl ExecState {
    pub(crate) fn new(device: &ash::Device, queue_family: u32, max_bindings: u32) -> Result<Self> {
        let err = |what: &str, e: vk::Result| Error::Msg(format!("vulkan {what} failed: {e:?}"));
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(|e| err("create_command_pool", e))?;
        let cmd = match unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        } {
            Ok(c) => c[0],
            Err(e) => {
                unsafe { device.destroy_command_pool(pool, None) };
                return Err(err("allocate_command_buffers", e));
            }
        };
        let bindings_per_set = max_bindings.clamp(8, MAX_BINDINGS);
        let sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: bindings_per_set * MAX_SETS * 2,
        }];
        let desc_pool = match unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(MAX_SETS * 2)
                    .pool_sizes(&sizes),
                None,
            )
        } {
            Ok(p) => p,
            Err(e) => {
                unsafe { device.destroy_command_pool(pool, None) };
                return Err(err("create_descriptor_pool", e));
            }
        };
        let fence = match unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) } {
            Ok(f) => f,
            Err(e) => {
                unsafe {
                    device.destroy_descriptor_pool(desc_pool, None);
                    device.destroy_command_pool(pool, None);
                }
                return Err(err("create_fence", e));
            }
        };
        Ok(Self {
            pool,
            cmd,
            desc_pool,
            sets: Default::default(),
            cursors: Default::default(),
            allocated: 0,
            fence,
            copy_bytes: 0,
            recorded_dispatches: 0,
            recorded_flops: 0,
            active_epoch: 0,
            pending_buffers: Default::default(),
        })
    }

    pub(crate) unsafe fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            device.destroy_fence(self.fence, None);
            device.destroy_descriptor_pool(self.desc_pool, None);
            device.destroy_command_pool(self.pool, None);
        }
    }
}

fn emit_gpu_barrier(d: &ash::Device, cmd: vk::CommandBuffer) {
    let all_writes = vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE;
    let all_stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
    let b = [vk::MemoryBarrier::default()
        .src_access_mask(all_writes)
        .dst_access_mask(
            vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::TRANSFER_READ
                | vk::AccessFlags::TRANSFER_WRITE,
        )];
    unsafe {
        d.cmd_pipeline_barrier(
            cmd,
            all_stages,
            all_stages,
            vk::DependencyFlags::empty(),
            &b,
            &[],
            &[],
        );
    }
}

fn prepare(dev: &VulkanDevice, exec: &mut ExecState) -> Result<()> {
    let d = dev.device();
    unsafe {
        d.reset_command_buffer(exec.cmd, vk::CommandBufferResetFlags::empty())
            .map_err(|e| vk_err(dev, "reset_command_buffer", e))?;
        // The preceding fence has signalled and the primary was reset.
        // Reserve one complete batch even if its layout mix changes.
        if exec.allocated > MAX_SETS {
            d.reset_descriptor_pool(exec.desc_pool, vk::DescriptorPoolResetFlags::empty())
                .map_err(|e| vk_err(dev, "reset_descriptor_pool", e))?;
            for sets in &mut exec.sets {
                sets.clear();
            }
            exec.allocated = 0;
        }
        exec.cursors.fill(0);
        d.begin_command_buffer(
            exec.cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .map_err(|e| vk_err(dev, "begin_command_buffer", e))?;
    }
    Ok(())
}

// No fallible operation may publish a completed epoch. In particular a failed
// wait is not retried as device_wait_idle: teardown owns unconfirmed resources.
fn begin_batch_locked(dev: &VulkanDevice, exec: &mut ExecState) -> Result<()> {
    let ctx = dev.ctx();
    ctx.check_batch_error()?;
    prepare(dev, exec).inspect_err(|err| ctx.record_batch_error(err.to_string()))?;
    exec.active_epoch = ctx.batch_epoch.fetch_add(1, Ordering::AcqRel) + 1;
    ctx.has_pending_gpu_work.store(true, Ordering::Release);
    Ok(())
}

fn spin_us() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CANDLE_VULKAN_SPIN_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1000)
    })
}

// A failed poll is terminal, just like a failed blocking wait. In particular,
// never hide device loss behind a second driver call that happens to succeed.
fn wait_for_completion(
    spin: u64,
    mut poll: impl FnMut() -> Result<bool>,
    wait: impl FnOnce() -> Result<()>,
) -> Result<()> {
    if spin > 0 {
        let start = std::time::Instant::now();
        while start.elapsed().as_micros() < spin as u128 {
            if poll()? {
                return Ok(());
            }
            std::hint::spin_loop();
        }
    }
    wait()
}

fn submit_and_wait(dev: &VulkanDevice, exec: &ExecState, host_access: bool) -> Result<()> {
    let ctx = dev.ctx();
    let d = dev.device();
    let cmd = exec.cmd;
    let all_writes = vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE;
    let all_stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
    unsafe {
        let host = [vk::MemoryBarrier::default()
            .src_access_mask(all_writes)
            .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::HOST_WRITE)];
        d.cmd_pipeline_barrier(
            cmd,
            all_stages,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &host,
            &[],
            &[],
        );
        d.end_command_buffer(cmd)
            .map_err(|e| vk_err(dev, "end_command_buffer", e))?;
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        d.queue_submit(ctx.queue, &submit, exec.fence)
            .map_err(|e| vk_err(dev, "queue_submit", e))?;
    }
    SUBMIT_COUNT.fetch_add(1, Ordering::Relaxed);
    ctx.diagnostics.submitted();
    if host_access {
        HOST_WAITS.fetch_add(1, Ordering::Relaxed);
    }
    ctx.diagnostics.waiting(host_access);
    wait_for_completion(
        spin_us(),
        || {
            unsafe { d.get_fence_status(exec.fence) }
                .map_err(|e| vk_err(dev, "get_fence_status", e))
        },
        || {
            unsafe { d.wait_for_fences(&[exec.fence], true, u64::MAX) }
                .map_err(|e| vk_err(dev, "wait_for_fences", e))
        },
    )?;
    unsafe { d.reset_fences(&[exec.fence]) }.map_err(|e| vk_err(dev, "reset_fences", e))?;
    ctx.check_batch_error()
}

/// The queue lock covers recording through completion. Recycle the returned
/// buffers outside that lock, even if a subsequent batch fails to record.
fn flush_locked(
    dev: &VulkanDevice,
    exec: &mut ExecState,
    host_access: bool,
) -> Result<Vec<PooledBuffer>> {
    let ctx = dev.ctx();
    ctx.check_batch_error()?;
    if exec.active_epoch == 0 {
        return Ok(Vec::new());
    }
    let result = submit_and_wait(dev, exec, host_access);
    finish_batch(ctx, exec, result)
}

fn finish_batch(
    ctx: &VulkanContext,
    exec: &mut ExecState,
    result: Result<()>,
) -> Result<Vec<PooledBuffer>> {
    result.inspect_err(|err| ctx.record_batch_error(err.to_string()))?;
    let epoch = std::mem::take(&mut exec.active_epoch);
    exec.pending_buffers.clear();
    exec.recorded_dispatches = 0;
    exec.recorded_flops = 0;
    ctx.diagnostics
        .completed_copy(std::mem::take(&mut exec.copy_bytes));
    ctx.completed_epoch.store(epoch, Ordering::Release);
    ctx.has_pending_gpu_work.store(false, Ordering::Release);
    Ok(ctx.take_deferred_completed(epoch))
}

/// Submits any lazily recorded dispatches and waits for the fence to complete,
/// then recycles any storages dropped while the batch was pending.
pub(crate) fn flush(dev: &VulkanDevice) -> Result<()> {
    flush_for(dev, None)
}

/// A CPU fallback reading an unrelated tensor need not drain the device queue.
/// Explicit synchronization and scratch releases still wait for every command.
pub(crate) fn flush_for(dev: &VulkanDevice, buffer: Option<vk::Buffer>) -> Result<()> {
    let ctx = dev.ctx();
    if !ctx.has_pending_gpu_work.load(Ordering::Acquire) {
        return ctx.check_batch_error();
    }
    let (to_recycle, host_wait) = {
        let mut exec = ctx
            .exec
            .lock()
            .map_err(|_| Error::Msg("vulkan: exec state poisoned".into()))?;
        if buffer.is_some_and(|b| !exec.pending_buffers.contains(&b)) {
            return ctx.check_batch_error();
        }
        let host_wait = buffer.is_some() && exec.active_epoch != 0;
        (flush_locked(dev, &mut exec, host_wait)?, host_wait)
    };
    if !to_recycle.is_empty() {
        ctx.recycle_buffers(to_recycle);
    }
    // Symbolization is expensive. Only diagnose real host waits, outside
    // the command buffer lock and independently of fallback logging.
    if host_wait {
        static TRACE: OnceLock<bool> = OnceLock::new();
        if *TRACE.get_or_init(|| env_flag("CANDLE_VULKAN_TRACE_WAITS").unwrap_or(false)) {
            eprintln!(
                "vulkan host wait: {:?}",
                std::backtrace::Backtrace::force_capture()
            );
        }
    }
    Ok(())
}

fn emit(dev: &VulkanDevice, exec: &mut ExecState, ops: &[Op<'_>]) -> Result<()> {
    let d = dev.device();
    let cmd = exec.cmd;
    unsafe {
        for op in ops {
            match op {
                Op::Copy {
                    src,
                    src_off,
                    dst,
                    dst_off,
                    size,
                } => {
                    if *size > 0 {
                        exec.copy_bytes = exec.copy_bytes.saturating_add(*size);
                        exec.pending_buffers.extend([*src, *dst]);
                        d.cmd_copy_buffer(
                            cmd,
                            *src,
                            *dst,
                            &[vk::BufferCopy {
                                src_offset: *src_off,
                                dst_offset: *dst_off,
                                size: *size,
                            }],
                        );
                    }
                }
                Op::Barrier => emit_gpu_barrier(d, cmd),
                Op::Dispatch {
                    kernel,
                    binds,
                    push,
                    groups,
                } => {
                    exec.pending_buffers.extend(binds.iter().map(|b| b.buffer));
                    let count = binds.len();
                    let cursor = exec.cursors[count];
                    let set = if let Some(set) = exec.sets[count].get(cursor) {
                        *set
                    } else {
                        let set = d
                            .allocate_descriptor_sets(
                                &vk::DescriptorSetAllocateInfo::default()
                                    .descriptor_pool(exec.desc_pool)
                                    .set_layouts(&[kernel.set_layout]),
                            )
                            .map_err(|e| vk_err(dev, "allocate_descriptor_sets", e))?[0];
                        exec.sets[count].push(set);
                        exec.allocated += 1;
                        set
                    };
                    exec.cursors[count] += 1;
                    // Consecutive binding updates are valid because all
                    // bindings have identical type, stages and flags.
                    if !binds.is_empty() {
                        let write = vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(binds);
                        d.update_descriptor_sets(&[write], &[]);
                    }
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kernel.pipeline);
                    d.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        kernel.layout,
                        0,
                        &[set],
                        &[],
                    );
                    if !push.is_empty() {
                        d.cmd_push_constants(
                            cmd,
                            kernel.layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            push,
                        );
                    }
                    d.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
                }
            }
        }
    }
    Ok(())
}

fn validate_copy(
    src: vk::Buffer,
    src_off: u64,
    dst: vk::Buffer,
    dst_off: u64,
    size: u64,
) -> Result<()> {
    if src_off.checked_add(size).is_none() || dst_off.checked_add(size).is_none() {
        crate::bail!("vulkan copy: buffer range overflow")
    }
    if src == dst && src_off.abs_diff(dst_off) < size {
        crate::bail!("vulkan copy: overlapping source and destination")
    }
    Ok(())
}

fn record_ops(dev: &VulkanDevice, ops: &[Op<'_>], force_flush: bool, est_flops: u64) -> Result<()> {
    let ctx = dev.ctx();
    ctx.check_batch_error()?;
    let limits = dev.limits();
    let mut fused = 0u32;
    let mut dispatches = 0u32;
    for op in ops {
        if let Op::Copy {
            src,
            src_off,
            dst,
            dst_off,
            size,
        } = *op
        {
            validate_copy(src, src_off, dst, dst_off, size)?;
        }
        if let Op::Dispatch {
            kernel,
            binds,
            push,
            groups,
        } = op
        {
            if kernel.owner != dev.device().handle() {
                crate::bail!("vulkan dispatch: kernel belongs to a different device")
            }
            dispatches += 1;
            fused += u32::from(kernel.fused);
            if binds.len() != kernel.bindings as usize || push.len() != kernel.push_size as usize {
                crate::bail!("vulkan dispatch: binding/push constant mismatch")
            }
            for (i, g) in groups.iter().enumerate() {
                if *g == 0 || *g > limits.max_workgroup_count[i] {
                    crate::bail!("vulkan dispatch: {g} workgroups on axis {i} out of range")
                }
            }
            for b in binds {
                if b.range == 0
                    || b.range > limits.max_storage_buffer_range
                    || b.offset.checked_add(b.range).is_none()
                {
                    crate::bail!(
                        "vulkan dispatch: binding of {} bytes outside maxStorageBufferRange",
                        b.range
                    )
                }
            }
        }
    }
    if dispatches > MAX_SETS {
        crate::bail!("vulkan run_ops: {dispatches} dispatches exceed {MAX_SETS} per submission")
    }
    if ops.is_empty() {
        return if force_flush { flush(dev) } else { Ok(()) };
    }
    let d = dev.device();
    // Also return buffers from a completed batch if recording the next
    // batch fails. Drop after releasing the queue mutex.
    struct Recycle<'a>(&'a VulkanContext, Vec<PooledBuffer>);
    impl Drop for Recycle<'_> {
        fn drop(&mut self) {
            self.0.recycle_buffers(std::mem::take(&mut self.1));
        }
    }
    let mut completed = Recycle(ctx, Vec::new());
    {
        let mut exec = ctx
            .exec
            .lock()
            .map_err(|_| Error::Msg("vulkan: exec state poisoned".into()))?;
        // The context may have failed while this thread waited for the queue.
        ctx.check_batch_error()?;
        let flops_overflow = exec.recorded_flops > 0
            && exec.recorded_flops.saturating_add(est_flops) > adaptive_batch_flops(dev);
        if exec.recorded_dispatches + dispatches > MAX_SETS || flops_overflow {
            completed.1.extend(flush_locked(dev, &mut exec, false)?);
        }
        if exec.active_epoch == 0 {
            begin_batch_locked(dev, &mut exec)?;
        } else {
            emit_gpu_barrier(d, exec.cmd);
        }
        // A partial encoding must never be submitted or treated as a miss.
        emit(dev, &mut exec, ops).inspect_err(|err| ctx.record_batch_error(err.to_string()))?;
        exec.recorded_dispatches += dispatches;
        exec.recorded_flops = exec.recorded_flops.saturating_add(est_flops);
        ctx.diagnostics.recorded(dispatches, fused);
        NATIVE_EXEC.fetch_add(dispatches as usize, Ordering::Relaxed);
        if force_flush || sync_submit_enabled() {
            completed.1.extend(flush_locked(dev, &mut exec, false)?);
        }
    }
    Ok(())
}

/// Records `ops` into the active command batch (deferred submit).
pub(crate) fn run_ops(dev: &VulkanDevice, ops: &[Op<'_>]) -> Result<()> {
    record_ops(dev, ops, false, 0)
}

/// Records `ops` into the active command batch with a FLOPs hint for iGPU watchdog budgeting.
pub(crate) fn run_ops_with_flops(dev: &VulkanDevice, ops: &[Op<'_>], est_flops: u64) -> Result<()> {
    record_ops(dev, ops, false, est_flops)
}

/// Records `ops` and flushes immediately (required when host staging buffers are read or
/// overwritten right after this call).
pub(crate) fn run_ops_sync(dev: &VulkanDevice, ops: &[Op<'_>]) -> Result<()> {
    record_ops(dev, ops, true, 0)
}

/// Every queue submit waits under the same lock. Draining the last batch
/// therefore also establishes queue idleness without another driver wait.
pub(crate) fn wait_idle(dev: &VulkanDevice) -> Result<()> {
    flush(dev)
}

#[cfg(test)]
mod tests {
    use super::super::{kernel, Bind};
    use super::*;
    use crate::DType;

    #[test]
    fn a_failed_poll_or_wait_is_never_retried() {
        let failed = wait_for_completion(
            u64::MAX,
            || Err(Error::Msg("device lost".into())),
            || panic!("poll failure must not fall through"),
        );
        assert_eq!(failed.unwrap_err().to_string(), "device lost");
        let failed = wait_for_completion(
            0,
            || panic!("polling disabled"),
            || Err(Error::Msg("wait failed".into())),
        );
        assert_eq!(failed.unwrap_err().to_string(), "wait failed");
        assert!(wait_for_completion(u64::MAX, || Ok(true), || panic!("already signaled")).is_ok());
    }

    #[test]
    fn copy_ranges_reject_overflow_and_alias_before_recording() {
        use ash::vk::Handle;
        let a = vk::Buffer::from_raw(1);
        let b = vk::Buffer::from_raw(2);
        assert!(validate_copy(a, u64::MAX, b, 0, 1).is_err());
        assert!(validate_copy(a, 0, b, u64::MAX, 1).is_err());
        assert!(validate_copy(a, 0, a, 3, 4).is_err());
        assert!(validate_copy(a, 3, a, 0, 4).is_err());
        assert!(validate_copy(a, 0, a, 4, 4).is_ok());
        assert!(validate_copy(a, 0, b, 0, 4).is_ok());
    }

    #[test]
    #[ignore = "requires exclusive access to a Vulkan context"]
    fn same_handles_encode_current_ranges_constants_and_dependencies() -> Result<()> {
        let dev = VulkanDevice::new(0)?;
        let mut input = dev.alloc_buffer(2, DType::U32)?;
        let output = dev.alloc_buffer(2, DType::U32)?;
        let k = kernel(&dev, "test_increment", 1, 4, || {
            r#"#version 450
layout(local_size_x=1) in;
layout(set=0,binding=0) buffer B { uint values[]; };
layout(push_constant) uniform Params { uint increment; } pc;
void main() { values[0] += pc.increment; }"#
                .to_owned()
        })?;
        let before = dev.diagnostics();
        for (i, inc) in [3u32, 3, 7, 7].into_iter().enumerate() {
            let value = 100 + i as u32;
            let offset = (i % 2) * 4;
            input.as_bytes_mut()?[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
            run_ops_sync(
                &dev,
                &[
                    Op::Copy {
                        src: input.buffer,
                        src_off: offset as u64,
                        dst: output.buffer,
                        dst_off: 0,
                        size: 4,
                    },
                    Op::Barrier,
                    Op::Dispatch {
                        kernel: &k,
                        binds: vec![Bind {
                            buffer: output.buffer,
                            offset: 0,
                            range: (4 + offset) as u64,
                        }],
                        push: inc.to_ne_bytes().to_vec().into(),
                        groups: [1, 1, 1],
                    },
                ],
            )?;
            assert_eq!(&output.as_bytes()?[..4], &(value + inc).to_ne_bytes());
        }
        let after = dev.diagnostics();
        assert_eq!(after.device_copy_bytes - before.device_copy_bytes, 16);
        assert_eq!(after.submissions - before.submissions, 4);
        assert_eq!(after.fence_waits - before.fence_waits, 4);
        Ok(())
    }

    #[test]
    #[ignore = "requires an exclusive asynchronous Vulkan context with buffer pooling"]
    fn host_reuse_is_delayed_until_the_last_reader_finishes() -> Result<()> {
        let dev = VulkanDevice::new(0)?;
        let mut src = dev.alloc_buffer(1, DType::U32)?;
        let dst = dev.alloc_buffer(1, DType::U32)?;
        src.as_bytes_mut()?.copy_from_slice(&42u32.to_ne_bytes());
        let handle = src.buffer;
        let generation = src.allocation_generation();
        run_ops(
            &dev,
            &[Op::Copy {
                src: handle,
                src_off: 0,
                dst: dst.buffer,
                dst_off: 0,
                size: 4,
            }],
        )?;
        let ctx = dev.ctx();
        let epoch = ctx.batch_epoch.load(Ordering::Acquire);
        drop(src);
        let mut other = dev.alloc_buffer(1, DType::U32)?;
        assert!(other.buffer != handle);
        other.as_bytes_mut()?.copy_from_slice(&99u32.to_ne_bytes());
        assert!(ctx.completed_epoch.load(Ordering::Acquire) < epoch);
        assert_eq!(dst.as_bytes()?, 42u32.to_ne_bytes());
        assert_eq!(ctx.completed_epoch.load(Ordering::Acquire), epoch);
        let mut reused = dev.alloc_buffer(1, DType::U32)?;
        assert!(reused.buffer == handle);
        assert_ne!(reused.allocation_generation(), generation);
        reused.as_bytes_mut()?.copy_from_slice(&7u32.to_ne_bytes());
        run_ops_sync(
            &dev,
            &[Op::Copy {
                src: reused.buffer,
                src_off: 0,
                dst: dst.buffer,
                dst_off: 0,
                size: 4,
            }],
        )?;
        assert_eq!(dst.as_bytes()?, 7u32.to_ne_bytes());
        Ok(())
    }

    #[test]
    #[ignore = "requires an exclusive asynchronous Vulkan context, injects a wait failure"]
    fn failed_wait_quarantines_the_epoch_and_its_buffers() -> Result<()> {
        let dev = VulkanDevice::new(0)?;
        let ctx = dev.ctx();
        let src = dev.alloc_buffer(1, DType::U32)?;
        let dst = dev.alloc_buffer(1, DType::U32)?;
        let before = ctx.completed_epoch.load(Ordering::Acquire);
        let handle = src.buffer;
        run_ops(
            &dev,
            &[Op::Copy {
                src: handle,
                src_off: 0,
                dst: dst.buffer,
                dst_off: 0,
                size: 4,
            }],
        )?;
        drop(src);
        let epoch = ctx.batch_epoch.load(Ordering::Acquire);
        let copies = dev.diagnostics().device_copy_bytes;
        {
            let mut exec = ctx.exec.lock().unwrap();
            assert_eq!(exec.active_epoch, epoch);
            let failure = Err(Error::Msg("injected wait failure".into()));
            assert!(finish_batch(ctx, &mut exec, failure).is_err());
            assert!(exec.pending_buffers.contains(&handle));
            assert_eq!(exec.active_epoch, epoch);
        }
        assert!(ctx.has_pending_gpu_work.load(Ordering::Acquire));
        assert_eq!(ctx.completed_epoch.load(Ordering::Acquire), before);
        ctx.drain_deferred_returns();
        assert!(ctx
            .deferred_returns
            .lock()
            .unwrap()
            .iter()
            .any(|(e, _)| *e == epoch));
        assert!(dst.as_bytes().is_err());
        assert!(flush(&dev).is_err());
        assert!(run_ops(&dev, &[Op::Barrier]).is_err());
        assert!(dev.alloc_buffer(1, DType::U32).is_err());
        let stats = dev.diagnostics();
        assert!(stats.failed && !stats.device_lost);
        assert_eq!(stats.device_copy_bytes, copies);
        Ok(())
    }

    #[test]
    #[ignore = "requires exclusive access to a Vulkan context, injects device loss"]
    fn device_loss_invalidates_all_handles_of_this_context() -> Result<()> {
        let dev = VulkanDevice::new(0)?;
        let clone = dev.clone();
        let input = dev.alloc_buffer(1, DType::U32)?;
        let _ = vk_err(&dev, "injected", vk::Result::ERROR_DEVICE_LOST);
        assert!(clone.diagnostics().failed && clone.diagnostics().device_lost);
        assert!(input.as_bytes().is_err());
        assert!(run_ops(&clone, &[Op::Barrier]).is_err());
        assert!(kernel(&clone, "after_loss", 1, 0, || panic!("must not compile")).is_err());
        let instance = dev.ctx().shared.clone();
        let physical = dev.ctx().physical;
        drop((input, clone, dev));
        let reopened = VulkanDevice::new(0);
        // Undo the injected fault before other hardware tests use this instance.
        instance.lost.lock().unwrap().remove(&physical);
        assert!(reopened.is_err());
        Ok(())
    }
}
