//! Thread-local fixed-shape replay. Sampling and host I/O stay outside capture.
use super::{GemmBackend, WrapErr};
use crate::{Result, Tensor};
use hip_runtime::graph::Graph;
/// One fixed graph with dedicated input buffers and N independently copied outputs.
/// Capture and replay stay on the recording thread. Destroy before releasing any
/// external parameters. Launch errors must abort the affected inference.
pub struct RocmReplay<const N: usize = 1> {
    graph: Graph,
    inputs: Vec<Tensor>,
    output: [Tensor; N],
}
impl<const N: usize> RocmReplay<N> {
    /// # Safety
    /// The closure may only use the supplied tensors, immutable constants and
    /// persistent parameters or caches owned for at least the replay lifetime.
    /// It must not perform host reads, branch on tensor data or change devices.
    pub unsafe fn record(
        inputs: &[&Tensor],
        op: impl FnOnce(&[Tensor]) -> Result<[Tensor; N]>,
    ) -> Result<Self> {
        let first = inputs
            .first()
            .ok_or_else(|| crate::Error::Msg("missing graph inputs".into()))?;
        let gpu = first.device().as_rocm_device()?;
        if inputs
            .iter()
            .any(|x| x.rank() == 0 || !x.device().same_device(first.device()))
        {
            crate::bail!("invalid HIP graph input device or rank")
        }
        gpu.set_current()?;
        let inputs = inputs
            .iter()
            .map(|x| x.force_contiguous())
            .collect::<Result<Vec<_>>>()?;
        let (graph, output) = unsafe {
            Graph::record::<_, hip_runtime::error::HipError>(
                gpu.gemm_backend() == GemmBackend::RocBlas,
                || {
                    let _scope = super::device::CaptureScope;
                    op(&inputs).map_err(|e| hip_runtime::error::HipError::HipRuntimeError {
                        code: 1,
                        msg: e.to_string(),
                    })
                },
            )
        }
        .w()?;
        Ok(Self {
            graph,
            inputs,
            output,
        })
    }
    pub fn launch(&mut self, inputs: &[&Tensor]) -> Result<[Tensor; N]> {
        if self.inputs.len() != inputs.len() {
            crate::bail!("HIP graph arity changed")
        }
        // Reject the whole request before modifying any persistent input.
        if self.inputs.iter().zip(inputs).any(|(buf, x)| {
            buf.dims() != x.dims()
                || buf.dtype() != x.dtype()
                || !buf.device().same_device(x.device())
        }) {
            crate::bail!("HIP graph input changed")
        }
        self.inputs[0].device().as_rocm_device()?.set_current()?;
        for (buf, x) in self.inputs.iter().zip(inputs) {
            buf.slice_set(&x.contiguous()?, 0, 0)?;
        }
        unsafe { self.graph.launch() }.w()?;
        super::REPLAYS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.output
            .iter()
            .map(Tensor::force_contiguous)
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| crate::Error::Msg("HIP graph output count changed".into()))
    }
}
