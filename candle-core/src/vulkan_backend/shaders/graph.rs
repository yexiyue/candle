//! Exact replay of the last complete submission, including transfer and barrier
//! order. No storage ownership crosses the fence. The device owns the pipelines,
//! and releasing a backing buffer invalidates the recorded primary.
use super::*;

#[derive(PartialEq, Eq)]
pub(super) enum Step {
    Barrier,
    Copy(vk::Buffer, u64, vk::Buffer, u64, u64),
    Dispatch(Kernel, Vec<(vk::Buffer, u64, u64)>, Vec<u8>, [u32; 3]),
}

impl Step {
    pub(super) fn op(&self) -> Op<'_> {
        match self {
            Self::Barrier => Op::Barrier,
            &Self::Copy(src, src_off, dst, dst_off, size) => Op::Copy {
                src,
                src_off,
                dst,
                dst_off,
                size,
            },
            Self::Dispatch(kernel, binds, push, groups) => Op::Dispatch {
                kernel,
                binds: binds
                    .iter()
                    .map(|&(buffer, offset, range)| Bind {
                        buffer,
                        offset,
                        range,
                    })
                    .collect(),
                push: push.as_slice().into(),
                groups: *groups,
            },
        }
    }
}

#[derive(Default)]
pub(super) struct Trace {
    pub(super) last: Vec<Step>,
    next: Vec<Step>,
    epoch: usize,
    hits: usize,
    batches: usize,
}

impl Trace {
    pub(super) fn enabled() -> Option<Self> {
        std::env::var_os("CANDLE_VULKAN_GRAPH")
            .is_some_and(|v| v == "1")
            .then(Self::default)
    }

    pub(super) fn append(&mut self, ops: &[Op<'_>]) {
        if !self.next.is_empty() {
            self.next.push(Step::Barrier);
        }
        self.next.extend(ops.iter().map(|op| {
            match op {
                Op::Barrier => Step::Barrier,
                &Op::Copy {
                    src,
                    src_off,
                    dst,
                    dst_off,
                    size,
                } => Step::Copy(src, src_off, dst, dst_off, size),
                Op::Dispatch {
                    kernel,
                    binds,
                    push,
                    groups,
                } => Step::Dispatch(
                    (**kernel).clone(),
                    binds
                        .iter()
                        .map(|b| (b.buffer, b.offset, b.range))
                        .collect(),
                    push.to_vec(),
                    *groups,
                ),
            }
        }));
    }

    pub(super) fn finish(&mut self, epoch: usize) -> bool {
        let hit = self.epoch == epoch && self.last == self.next;
        self.batches += 1;
        self.hits += usize::from(hit);
        self.epoch = epoch;
        std::mem::swap(&mut self.last, &mut self.next);
        self.next.clear();
        hit
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        if std::env::var_os("CANDLE_VULKAN_REPLAY_TRACE").is_some() {
            eprintln!("Vulkan graph hits={} batches={}", self.hits, self.batches);
        }
    }
}

#[test]
#[ignore = "requires exclusive access to a Vulkan device"]
fn repeat_with_new_data_then_change_push_and_epoch() -> Result<()> {
    let dev = VulkanDevice::new(0)?;
    let mut input = dev.alloc_buffer(1, DType::U32)?;
    let output = dev.alloc_buffer(1, DType::U32)?;
    let k = kernel(&dev, "graph_increment", 1, 4, || {
        r#"#version 450
layout(local_size_x=1) in;
layout(set=0,binding=0) buffer B { uint value; };
layout(push_constant) uniform Params { uint increment; } pc;
void main() { value += pc.increment; }"#
            .to_owned()
    })?;
    dev.ctx().exec.lock().unwrap().graph = Some(Trace::default());
    for (i, inc) in [3u32, 3, 7, 7].into_iter().enumerate() {
        if i == 3 {
            dev.ctx().gpu.raw_epoch.fetch_add(1, Ordering::AcqRel);
        }
        input
            .as_bytes_mut()?
            .copy_from_slice(&(i as u32).to_ne_bytes());
        run_ops_sync(
            &dev,
            &[
                Op::Copy {
                    src: input.buffer,
                    dst: output.buffer,
                    src_off: 0,
                    dst_off: 0,
                    size: 4,
                },
                Op::Barrier,
                Op::Dispatch {
                    kernel: &k,
                    binds: vec![Bind {
                        buffer: output.buffer,
                        offset: 0,
                        range: 4,
                    }],
                    push: inc.to_ne_bytes().to_vec().into(),
                    groups: [1, 1, 1],
                },
            ],
        )?;
        assert_eq!(output.as_bytes()?, (inc + i as u32).to_ne_bytes());
        assert_eq!(
            dev.ctx().exec.lock().unwrap().graph.as_ref().unwrap().hits,
            usize::from(i != 0)
        );
    }
    dev.ctx().exec.lock().unwrap().graph = None;
    Ok(())
}
