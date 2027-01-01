//! Per-context accounting. Sampling never takes the execution or allocator
//! locks, touches mapped tensor data, or asks the driver to finish work.
use super::VulkanDevice;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Why an operation ran on the host. Selecting a different GPU kernel is
/// not a host fallback.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FallbackReason {
    /// Execution policy or size threshold selected the host.
    Policy,
    /// No legal device implementation for this operation or layout.
    Unsupported,
    /// The operation would exceed the available workspace.
    Budget,
    /// A recoverable kernel preparation error occurred before submission.
    Kernel,
}

/// Cumulative counters for a single logical device, shared by its clones.
/// Each field is sampled independently, so concurrent work may appear in
/// only part of a snapshot. No device handles or tensor contents are exposed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct VulkanDiagnostics {
    /// Validated tensor copy payload, excluding padding, strides and staging.
    pub logical_copy_bytes: u64,
    /// Bytes in vkCmdCopyBuffer calls confirmed complete by a fence.
    /// Excludes shader loads/stores and CPU copies to or from mapped memory.
    pub device_copy_bytes: u64,
    /// CPU bytes copied into mapped storage, including staging writes.
    pub upload_bytes: u64,
    /// CPU bytes copied out of mapped storage, including staged snapshots.
    pub readback_bytes: u64,
    /// Live backing allocations, including buffers held for reuse.
    pub allocated_bytes: u64,
    /// High water mark of live backing allocations over the context lifetime.
    pub peak_allocated_bytes: u64,
    /// Recorded compute dispatches, including fused kernels.
    pub native_dispatches: u64,
    /// Subset of native dispatches that use fused kernels.
    pub fused_dispatches: u64,
    /// Layout limit or pipeline preparation misses. A caller may still
    /// select another GPU implementation instead of a host fallback.
    pub kernel_preparation_failures: u64,
    /// Successful queue submissions, even if a later wait fails.
    pub submissions: u64,
    /// Fence waits, including those satisfied by polling.
    pub fence_waits: u64,
    /// Subset triggered by host access to a pending input or output.
    pub host_waits: u64,
    /// Operations sent to the CPU, grouped by reason via [Self::fallback_count].
    pub host_fallbacks: u64,
    /// True once this context has been isolated after an execution failure.
    pub failed: bool,
    /// The driver explicitly reported device loss.
    pub device_lost: bool,
    fallbacks: [u64; 4],
}

impl VulkanDiagnostics {
    /// Number of CPU fallbacks explicitly attributed to this reason.
    pub fn fallback_count(&self, reason: FallbackReason) -> u64 {
        self.fallbacks[reason as usize]
    }
}

#[derive(Default)]
pub(super) struct Counters {
    logical_copy_bytes: AtomicU64,
    device_copy_bytes: AtomicU64,
    upload_bytes: AtomicU64,
    readback_bytes: AtomicU64,
    allocated_bytes: AtomicU64,
    peak_allocated_bytes: AtomicU64,
    native_dispatches: AtomicU64,
    fused_dispatches: AtomicU64,
    kernel_preparation_failures: AtomicU64,
    submissions: AtomicU64,
    fence_waits: AtomicU64,
    host_waits: AtomicU64,
    fallbacks: [AtomicU64; 4],
    device_lost: std::sync::atomic::AtomicBool,
}

impl Counters {
    pub(super) fn host_fallback(&self, reason: FallbackReason) {
        self.fallbacks[reason as usize].fetch_add(1, Relaxed);
    }

    pub(super) fn logical_copy(&self, bytes: usize) {
        self.logical_copy_bytes.fetch_add(bytes as u64, Relaxed);
    }

    pub(super) fn upload(&self, bytes: usize) {
        self.upload_bytes.fetch_add(bytes as u64, Relaxed);
    }

    pub(super) fn readback(&self, bytes: usize) {
        self.readback_bytes.fetch_add(bytes as u64, Relaxed);
    }

    pub(super) fn allocated(&self, bytes: usize) {
        let bytes = bytes as u64;
        let previous = self.allocated_bytes.fetch_add(bytes, Relaxed);
        self.peak_allocated_bytes
            .fetch_max(previous + bytes, Relaxed);
    }

    pub(super) fn freed(&self, bytes: usize) {
        self.allocated_bytes.fetch_sub(bytes as u64, Relaxed);
    }

    pub(super) fn recorded(&self, dispatches: u32, fused: u32) {
        if dispatches != 0 {
            self.native_dispatches.fetch_add(dispatches as u64, Relaxed);
        }
        if fused != 0 {
            self.fused_dispatches.fetch_add(fused as u64, Relaxed);
        }
    }

    pub(super) fn kernel_unavailable(&self) {
        self.kernel_preparation_failures.fetch_add(1, Relaxed);
    }

    pub(super) fn submitted(&self) {
        self.submissions.fetch_add(1, Relaxed);
    }

    pub(super) fn waiting(&self, host_access: bool) {
        self.fence_waits.fetch_add(1, Relaxed);
        if host_access {
            self.host_waits.fetch_add(1, Relaxed);
        }
    }

    pub(super) fn completed_copy(&self, bytes: u64) {
        if bytes != 0 {
            self.device_copy_bytes.fetch_add(bytes, Relaxed);
        }
    }

    pub(super) fn device_lost(&self) {
        self.device_lost.store(true, Relaxed);
    }

    fn snapshot(&self, failed: bool) -> VulkanDiagnostics {
        let fallbacks = self.fallbacks.each_ref().map(|count| count.load(Relaxed));
        VulkanDiagnostics {
            logical_copy_bytes: self.logical_copy_bytes.load(Relaxed),
            device_copy_bytes: self.device_copy_bytes.load(Relaxed),
            upload_bytes: self.upload_bytes.load(Relaxed),
            readback_bytes: self.readback_bytes.load(Relaxed),
            allocated_bytes: self.allocated_bytes.load(Relaxed),
            peak_allocated_bytes: self.peak_allocated_bytes.load(Relaxed),
            native_dispatches: self.native_dispatches.load(Relaxed),
            fused_dispatches: self.fused_dispatches.load(Relaxed),
            kernel_preparation_failures: self.kernel_preparation_failures.load(Relaxed),
            submissions: self.submissions.load(Relaxed),
            fence_waits: self.fence_waits.load(Relaxed),
            host_waits: self.host_waits.load(Relaxed),
            host_fallbacks: fallbacks.iter().sum(),
            fallbacks,
            failed,
            device_lost: self.device_lost.load(Relaxed),
        }
    }
}

impl VulkanDevice {
    /// Sample the context without submitting, waiting or resetting counters.
    pub fn diagnostics(&self) -> VulkanDiagnostics {
        let ctx = self.ctx();
        ctx.diagnostics.snapshot(ctx.batch_error.get().is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_is_read_only_and_keeps_logical_and_physical_traffic_separate() {
        let counts = Counters::default();
        counts.allocated(4096);
        counts.allocated(256);
        counts.freed(4096);
        counts.logical_copy(6);
        counts.upload(16);
        counts.readback(8);
        counts.host_fallback(FallbackReason::Unsupported);
        counts.recorded(3, 1);
        let before = counts.snapshot(false);
        assert_eq!(before, counts.snapshot(false));
        assert_eq!(
            (before.allocated_bytes, before.peak_allocated_bytes),
            (256, 4352)
        );
        assert_eq!((before.native_dispatches, before.fused_dispatches), (3, 1));
        assert_eq!(
            (before.logical_copy_bytes, before.device_copy_bytes),
            (6, 0)
        );
        assert_eq!((before.upload_bytes, before.readback_bytes), (16, 8));
        assert_eq!(before.host_fallbacks, 1);
        assert_eq!(before.fallback_count(FallbackReason::Unsupported), 1);
        assert_eq!(before.fallback_count(FallbackReason::Policy), 0);
        assert_eq!(
            (before.submissions, before.fence_waits, before.host_waits),
            (0, 0, 0)
        );
        counts.submitted();
        counts.waiting(true);
        counts.completed_copy(32);
        let after = counts.snapshot(false);
        assert_eq!(
            (after.submissions, after.fence_waits, after.host_waits),
            (1, 1, 1)
        );
        assert_eq!((after.logical_copy_bytes, after.device_copy_bytes), (6, 32));
    }
}
