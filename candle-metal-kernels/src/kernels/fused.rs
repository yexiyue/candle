//! Inference kernels with one thread per output element.
use crate::utils::{BufferOffset, EncoderProvider};
use crate::{
    linear_split, set_params, Buffer, ComputeCommandEncoder, Device, Kernels, MetalKernelError,
    Output, Source,
};

/// The parameter order matches the corresponding function in fused.metal.
#[derive(Clone, Copy)]
pub enum FusedOp {
    Snake {
        time: usize,
        channels: usize,
    },
    Gated {
        width: usize,
    },
    RotateSplit {
        width: usize,
        time: usize,
    },
    Depthwise {
        width: usize,
        time: usize,
        channels: usize,
        kernel: usize,
        stride: usize,
        dilation: usize,
    },
}

impl FusedOp {
    pub fn name(self) -> &'static str {
        match self {
            Self::Snake { .. } => "snake",
            Self::Gated { .. } => "gated",
            Self::RotateSplit { .. } => "rotate_split",
            Self::Depthwise { .. } => "depthwise",
        }
    }

    // Return the scalar arguments and the required byte lengths of both inputs.
    fn layout(self, count: usize, size: usize) -> Option<([usize; 6], [usize; 2])> {
        if count == 0 || count > u32::MAX as usize {
            return None;
        }
        let bytes = count.checked_mul(size)?;
        match self {
            Self::Snake { time, channels }
                if count.checked_rem(time.checked_mul(channels)?)? == 0 =>
            {
                Some((
                    [time, channels, 0, 0, 0, 0],
                    [bytes, channels.checked_mul(8)?],
                ))
            }
            Self::Gated { width } if count.checked_rem(width)? == 0 => Some((
                [width, width.checked_mul(2)?, 0, 0, 0, 0],
                [bytes.checked_mul(2)?; 2],
            )),
            Self::RotateSplit { width, time } if width.is_multiple_of(2) => {
                let table = width.checked_mul(time)?;
                (count.checked_rem(table)? == 0)
                    .then_some(([width, time, 0, 0, 0, 0], [bytes, table.checked_mul(4)?]))
            }
            Self::Depthwise {
                width,
                time,
                channels,
                kernel,
                stride,
                dilation,
            } if stride != 0 && dilation != 0 => {
                let taps = kernel.checked_sub(1)?.checked_mul(dilation)?;
                let last = width
                    .checked_sub(1)?
                    .checked_mul(stride)?
                    .checked_add(taps)?;
                if last >= time || count.checked_rem(width.checked_mul(channels)?)? != 0 {
                    return None;
                }
                let input = (count / width).checked_mul(time)?.checked_mul(size)?;
                let weight = channels.checked_mul(kernel)?.checked_mul(size)?;
                Some((
                    [width, time, channels, kernel, stride, dilation],
                    [input, weight],
                ))
            }
            _ => None,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn call_fused(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    op: FusedOp,
    dtype: &str,
    inputs: [BufferOffset<'_>; 2],
    count: usize,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let size = match dtype {
        "f16" | "bf16" => 2,
        "f32" => 4,
        _ => {
            return Err(MetalKernelError::InvalidInput(
                "expected floating-point activation".into(),
            ))
        }
    };
    let (params, required) = op
        .layout(count, size)
        .ok_or_else(|| MetalKernelError::InvalidInput("invalid fused kernel shape".into()))?;
    let param_size = match op {
        FusedOp::Snake { .. } | FusedOp::RotateSplit { .. } => 4,
        _ => size,
    };
    if !inputs[0].offset_in_bytes.is_multiple_of(size)
        || !inputs[1].offset_in_bytes.is_multiple_of(param_size)
        || output.length() < count * size
        || inputs.iter().zip(required).any(|(input, n)| {
            input.buffer.raw_ptr() == output.raw_ptr()
                || input
                    .offset_in_bytes
                    .checked_add(n)
                    .is_none_or(|end| end > input.buffer.length())
        })
    {
        return Err(MetalKernelError::InvalidInput(
            "invalid fused kernel buffer range or alias".into(),
        ));
    }
    let name = format!("{}_{dtype}", op.name());
    let pipeline = kernels.load_pipeline(device, Source::Fused, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    set_params!(
        encoder,
        (
            count,
            params.as_slice(),
            &inputs[0],
            &inputs[1],
            Output::new(output)
        )
    );
    let (groups, threads) = linear_split(&pipeline, count);
    encoder.dispatch_thread_groups(groups, threads);
    Ok(())
}

#[test]
fn fused_layout_rejects_invalid_shapes_and_overflow() {
    assert!(FusedOp::Gated { width: 0 }.layout(4, 2).is_none());
    assert!(FusedOp::RotateSplit { width: 3, time: 4 }
        .layout(12, 2)
        .is_none());
    assert!(FusedOp::Snake {
        time: usize::MAX,
        channels: 2
    }
    .layout(4, 4)
    .is_none());
    let depthwise = |stride, dilation| FusedOp::Depthwise {
        width: 2,
        time: 3,
        channels: 2,
        kernel: 3,
        stride,
        dilation,
    };
    assert!(depthwise(1, 1).layout(4, 4).is_none());
    assert!(depthwise(0, 1).layout(4, 4).is_none());
    assert!(depthwise(1, 0).layout(4, 4).is_none());
    assert_eq!(
        FusedOp::Gated { width: 4 }.layout(8, 2).unwrap().1,
        [32, 32]
    );
}
