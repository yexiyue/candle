//! Inference kernels. Return None before dispatch when the normal graph is needed.
use super::{buffer_o, MetalStorage};
use crate::{conv::ParamsConv1D, op::BackpropOp, DType, Result, Shape, Storage, Tensor};
use candle_metal_kernels::kernels::fused::FusedOp;

fn dispatch(x: &Tensor, w: &Tensor, op: FusedOp, shape: Shape) -> Result<Option<Tensor>> {
    let n = shape.elem_count();
    if !x.device().is_metal()
        || x.track_op()
        || w.track_op()
        || !matches!(x.dtype(), DType::F16 | DType::BF16 | DType::F32)
        || !x.is_contiguous()
        || !w.is_contiguous()
        || n == 0
        || n > u32::MAX as usize
    {
        return Ok(None);
    }
    let xs = x.storage();
    let ws = (!x.same_storage(w)).then(|| w.storage());
    let ws = ws.as_deref().unwrap_or(&xs);
    xs.same_device(ws, op.name())?;
    let (Storage::Metal(a), Storage::Metal(b)) = (&*xs, ws) else {
        return Ok(None);
    };
    let device = &a.device;
    let out = device
        .new_buffer_builder()
        .with_size_for(n, x.dtype())
        .with_label(op.name())
        .build()?;
    let encoder = device.command_encoder()?;
    encoder.set_label(op.name());
    candle_metal_kernels::kernels::fused::call_fused(
        device.device(),
        &encoder,
        device.kernels(),
        op,
        x.dtype().as_str(),
        [
            buffer_o(a.buffer(), x.layout(), x.dtype()),
            buffer_o(b.buffer(), w.layout(), w.dtype()),
        ],
        n,
        &out,
    )
    .map_err(super::MetalError::from)?;
    Ok(Some(Tensor::from_storage(
        Storage::Metal(MetalStorage::new(out, device.clone(), n, x.dtype())),
        shape,
        BackpropOp::none(),
        false,
    )))
}

/// Apply channel-wise Snake with precomputed F32 frequencies and inverse magnitudes.
pub fn snake(x: &Tensor, params: &Tensor) -> Result<Option<Tensor>> {
    let (_, channels, time) = x.dims3()?;
    if params.dtype() != DType::F32 || params.dims() != [2, channels] {
        return Ok(None);
    }
    dispatch(
        x,
        params,
        FusedOp::Snake { time, channels },
        x.shape().clone(),
    )
}

/// Apply SiLU to the first half of each row and multiply by the second half.
pub fn swiglu(x: &Tensor) -> Result<Option<Tensor>> {
    let width = x.dim(crate::D::Minus1)?;
    if x.elem_count() == 0 || width == 0 || !width.is_multiple_of(2) || !x.is_contiguous() {
        return Ok(None);
    }
    let mut shape = x.dims().to_vec();
    *shape.last_mut().unwrap() = width / 2;

    dispatch(x, x, FusedOp::Gated { width: width / 2 }, shape.into())
}

pub(crate) fn depthwise(x: &Tensor, w: &Tensor, p: &ParamsConv1D) -> Result<Option<Tensor>> {
    let (b, c, t) = x.dims3()?;
    if !x.device().is_metal()
        || p.padding != 0
        || p.stride == 0
        || p.dilation == 0
        || p.k_size == 0
        || p.c_in != 1
        || w.dims() != [c, 1, p.k_size]
        || x.dtype() != w.dtype()
        || (p.k_size - 1)
            .checked_mul(p.dilation)
            .is_none_or(|span| span >= t)
    {
        return Ok(None);
    }
    let width = p.l_out();
    dispatch(
        x,
        w,
        FusedOp::Depthwise {
            width,
            time: t,
            channels: c,
            kernel: p.k_size,
            stride: p.stride,
            dilation: p.dilation,
        },
        (b, c, width).into(),
    )
}

/// Split-half RoPE with the cosine and sine tables concatenated by column.
pub fn rotate_split(x: &Tensor, table: &Tensor) -> Result<Option<Tensor>> {
    let (_, _, t, d) = x.dims4()?;
    if !d.is_multiple_of(2) || table.dtype() != DType::F32 || table.dims() != [t, d] {
        return Ok(None);
    }
    dispatch(
        x,
        table,
        FusedOp::RotateSplit { width: d, time: t },
        x.shape().clone(),
    )
}
