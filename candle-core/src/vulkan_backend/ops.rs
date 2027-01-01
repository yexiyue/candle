//! Eligibility shared by speech kernels. Inputs may alias each other: all are
//! read-only and each invocation allocates a separate, fully written output.
use super::{shaders, Limits, VulkanDevice, VulkanStorage};
use crate::{DType, Layout};
use std::sync::atomic::Ordering;

pub(super) fn native(dev: &VulkanDevice) -> bool {
    shaders::conv_enabled(dev) && dev.ctx().native_ok.load(Ordering::Relaxed)
}

pub(super) fn float(dtype: DType) -> bool {
    matches!(dtype, DType::F16 | DType::BF16 | DType::F32)
}

pub(super) fn count(dims: &[usize]) -> Option<usize> {
    dims.iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .filter(|&n| n != 0)
}

// storage_bindings rounds up to a complete word, including odd half tails.
fn bindable(limits: Limits, bytes: usize) -> bool {
    bytes != 0
        && bytes
            .checked_next_multiple_of(4)
            .is_some_and(|n| n as u64 <= limits.max_storage_buffer_range)
}

pub(super) fn output(limits: Limits, dtype: DType, dims: &[usize]) -> Option<usize> {
    let n = count(dims)?;
    let bytes = n.checked_mul(dtype.size_in_bytes())?;
    (n <= u32::MAX as usize && bindable(limits, bytes)).then_some(n)
}

pub(super) fn input(dev: &VulkanDevice, buf: &VulkanStorage, dtype: DType, end: usize) -> bool {
    std::ptr::eq(dev.ctx(), buf.device.ctx())
        && buf.dtype == dtype
        && end != 0
        && end <= u32::MAX as usize
        && end <= buf.numel
        && end
            .checked_mul(dtype.size_in_bytes())
            .is_some_and(|bytes| bytes <= buf.capacity_bytes)
        && bindable(dev.limits(), buf.capacity_bytes)
}

pub(super) fn view(dev: &VulkanDevice, buf: &VulkanStorage, dtype: DType, layout: &Layout) -> bool {
    layout.stride().len() == layout.dims().len()
        && layout.stride().iter().all(|&s| s <= u32::MAX as usize)
        && input(dev, buf, dtype, shaders::span(layout))
}

pub(super) fn supports(
    limits: Limits,
    grid: [u32; 3],
    threads: u32,
    shared: u32,
    bindings: u32,
    push: u32,
) -> bool {
    threads <= limits.max_invocations
        && shared <= limits.max_shared_memory
        && bindings <= limits.max_storage_bindings
        && push <= limits.max_push_constants_size
        && grid
            .into_iter()
            .zip(limits.max_workgroup_count)
            .all(|(n, max)| n != 0 && n <= max)
}

// Only for shaders with a grid-stride loop. Cap the step as well as the grid.
pub(super) fn linear_grid(limits: Limits, n: usize, tile: usize) -> [u32; 3] {
    let max = limits.max_workgroup_count[0].min(65535);
    [n.div_ceil(tile).min(max as usize) as u32, 1, 1]
}
