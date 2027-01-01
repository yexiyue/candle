//! Fixed-address capture for an inference session with preallocated KV storage.
use super::*;

pub struct Frame {
    dev: VulkanDevice,
    state: ExecState,
    buffers: Vec<super::super::PooledBuffer>,
    epoch: usize,
}

impl Drop for Frame {
    fn drop(&mut self) {
        unsafe {
            self.state.destroy(self.dev.device());
        }
        self.dev
            .ctx()
            .recycle_buffers(std::mem::take(&mut self.buffers));
    }
}

/// Execute a single fixed-shape forward pass. A host readback or intervening
/// submission cancels capture. The normal result is available in either case.
///
/// # Safety
/// The caller must keep external bindings (weights, inputs, outputs and caches)
/// alive and exclusively reserved until the frame is dropped. All dynamic data
/// must enter through the bound buffers, never through host-side control flow.
pub unsafe fn capture_frame<T, E: From<Error>>(
    dev: &VulkanDevice,
    forward: impl FnOnce() -> std::result::Result<T, E>,
) -> std::result::Result<(T, Option<Frame>), E> {
    flush(dev)?;
    let ctx = dev.ctx();
    let lock = || {
        ctx.exec
            .lock()
            .map_err(|_| Error::Msg("vulkan: exec poisoned".into()))
    };
    let id = std::thread::current().id();
    {
        let mut exec = lock()?;
        if exec.recording || exec.graph.is_some() || ctx.replay_q8 || !ctx.cooperative {
            drop(exec);
            return Ok((forward()?, None));
        }
        exec.capture = Some(id);
        if let Err(err) = begin_batch_locked(dev, &mut exec) {
            exec.capture = None;
            return Err(err.into());
        }
    }
    let result = forward();
    let mut exec = lock()?;
    if exec.capture != Some(id) || result.is_err() || exec.recorded_dispatches == 0 {
        exec.capture = None;
        return Ok((result?, None));
    }
    let buffers = flush_locked(dev, &mut exec)?;
    let replacement =
        match ExecState::new(dev.device(), ctx.queue_family, dev.max_storage_bindings()) {
            Ok(v) => v,
            Err(e) => {
                drop(exec);
                ctx.recycle_buffers(buffers);
                return Err(e.into());
            }
        };
    let mut state = std::mem::replace(&mut *exec, replacement);
    state.replay_frame = true;
    // run_ops starts the next batch lazily. Leave the replacement idle.
    Ok((
        result?,
        Some(Frame {
            dev: dev.clone(),
            state,
            buffers,
            epoch: ctx.gpu.raw_epoch.load(Ordering::Acquire),
        }),
    ))
}

impl Frame {
    /// Returns false when backing allocations changed.
    ///
    /// # Safety
    /// The lifetime and exclusive binding requirements of capture_frame apply.
    pub unsafe fn replay(&mut self) -> Result<bool> {
        let dev = &self.dev;
        let ctx = dev.ctx();
        flush(dev)?;
        let queue = ctx
            .exec
            .lock()
            .map_err(|_| Error::Msg("vulkan: exec poisoned".into()))?;
        if queue.recording || self.epoch != ctx.gpu.raw_epoch.load(Ordering::Acquire) {
            return Ok(false);
        }
        self.state.recording = true;
        self.state.active_epoch = ctx.batch_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        ctx.has_pending_gpu_work.store(true, Ordering::Release);
        let completed = flush_locked(dev, &mut self.state)?;
        drop(queue);
        ctx.recycle_buffers(completed);
        Ok(true)
    }
}

#[test]
#[ignore = "requires a dedicated cooperative Vulkan device"]
fn frame_keeps_temporaries_and_rejects_invalid_epoch() -> Result<()> {
    let dev = VulkanDevice::new(0)?;
    let mut input = dev.alloc_buffer(1, DType::U32)?;
    let output = dev.alloc_buffer(1, DType::U32)?;
    let copy = |src, dst| Op::Copy {
        src,
        dst,
        src_off: 0,
        dst_off: 0,
        size: 4,
    };
    input.as_bytes_mut()?.copy_from_slice(&42u32.to_ne_bytes());
    // The input and output outlive the frame. Only the intermediate is released.
    let (_, frame) = unsafe {
        capture_frame(&dev, || -> Result<()> {
            let tmp = dev.alloc_buffer(1, DType::U32)?;
            let increment = kernel(&dev, "frame_test", 1, 0, || {
                "#version 450\nlayout(local_size_x=1) in; layout(set=0,binding=0) buffer Y{uint y[];}; void main(){y[0]+=1u;}".into()
            })?;
            run_ops(
                &dev,
                &[
                    copy(input.buffer, tmp.buffer),
                    Op::Barrier,
                    copy(tmp.buffer, output.buffer),
                    Op::Barrier,
                    Op::Dispatch {
                        kernel: increment.as_ref(),
                        binds: vec![Bind {
                            buffer: output.buffer,
                            offset: 0,
                            range: 4,
                        }],
                        push: vec![].into(),
                        groups: [1, 1, 1],
                    },
                ],
            )
        })?
    };
    let mut frame = frame.expect("capture");
    assert!(!frame.buffers.is_empty());
    assert!(!dev.ctx().has_pending_gpu_work.load(Ordering::Acquire));
    assert_eq!(output.as_bytes()?, 43u32.to_ne_bytes());
    input.as_bytes_mut()?.copy_from_slice(&9u32.to_ne_bytes());
    assert!(unsafe { frame.replay()? });
    assert!(!dev.ctx().has_pending_gpu_work.load(Ordering::Acquire));
    assert_eq!(output.as_bytes()?, 10u32.to_ne_bytes());
    dev.ctx().gpu.raw_epoch.fetch_add(1, Ordering::AcqRel);
    assert!(!unsafe { frame.replay()? });
    Ok(())
}
