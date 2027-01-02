//! Inference kernels sharing the scalar device functions with CUDA.
use super::{
    kernels::Module,
    storage::check_layout,
    utils::{dtype_suffix, LaunchArgs},
    RocmStorage,
};
use crate::{conv::ParamsConv1D, op::BackpropOp, DType, Result, Shape, Storage, Tensor};

fn dispatch(
    x: &Tensor,
    aux: Option<&Tensor>,
    op: &str,
    shape: Shape,
    params: &[usize],
    floats: &[f32],
) -> Result<Option<Tensor>> {
    let n = shape.elem_count();
    if !x.device().is_rocm()
        || x.track_op()
        || !x.is_contiguous()
        || n == 0
        || !matches!(x.dtype(), DType::F16 | DType::BF16 | DType::F32)
        || aux.is_some_and(|a| {
            a.track_op()
                || !a.is_contiguous()
                || !a.device().same_device(x.device())
                || x.same_storage(a)
        })
    {
        return Ok(None);
    }
    let gpu = x.device().as_rocm_device()?;
    let guards = [Some(x.storage()), aux.map(|w| w.storage())];
    let mut args = LaunchArgs::new();
    let count = if op == "rotate_split" { n / 2 } else { n };
    if op != "sample50" {
        args.usize(count);
    }
    for (guard, tensor) in guards.iter().flatten().zip(std::iter::once(x).chain(aux)) {
        let Storage::Rocm(s) = &**guard else {
            crate::bail!("expected ROCm input")
        };
        check_layout(tensor.layout(), s.elem_count())?;
        args.ptr(s.ptr_at(tensor.layout().start_offset()));
    }
    let ty = if op == "sample50" {
        DType::U32
    } else {
        x.dtype()
    };
    let out = gpu.alloc(
        n.checked_mul(ty.size_in_bytes())
            .ok_or_else(|| crate::Error::Msg("ROCm output overflow".into()))?,
    )?;
    args.ptr(out.as_ptr());
    for &p in params {
        args.usize(p);
    }
    for &p in floats {
        args.f32(p);
    }
    let name = match op {
        "masked_scale" | "sample50" => op.to_owned(),
        _ => format!("{op}_{}", dtype_suffix(ty).unwrap()),
    };
    gpu.launch_1d(Module::Fused, &name, count, &mut args)?;
    let storage = RocmStorage::new(out, ty, gpu.clone());
    Ok(Some(crate::tensor::from_storage(
        Storage::Rocm(storage),
        shape,
        BackpropOp::none(),
        false,
    )))
}

/// Separate gate and up projections. Retain the intermediate SiLU rounding.
pub fn silu_mul(gate: &Tensor, up: &Tensor) -> Result<Option<Tensor>> {
    if gate.shape() != up.shape() || gate.dtype() != up.dtype() {
        return Ok(None);
    }
    dispatch(gate, Some(up), "silu_mul", gate.shape().clone(), &[], &[])
}

pub fn masked_sign_scale(x: &Tensor, mask: &Tensor, pos: f32, neg: f32) -> Result<Option<Tensor>> {
    if x.dtype() != DType::F32
        || mask.dtype() != DType::F32
        || mask.elem_count() == 0
        || !(x.shape() == mask.shape()
            || mask.elem_count() == x.dim(crate::D::Minus1)?
                && mask.dims().last() == x.dims().last())
    {
        return Ok(None);
    }
    dispatch(
        x,
        Some(mask),
        "masked_scale",
        x.shape().clone(),
        &[mask.elem_count()],
        &[pos, neg],
    )
}

pub fn sample50(x: &Tensor, temp: f32, p: f32, draw: f32) -> Result<Option<Tensor>> {
    if x.dims() != [1, 3072]
        || x.dtype() != DType::F32
        || !temp.is_finite()
        || temp < 0.01
        || !(0.0..1.0).contains(&p)
        || !(0.0..1.0).contains(&draw)
    {
        return Ok(None);
    }
    dispatch(x, None, "sample50", 1.into(), &[], &[temp.recip(), p, draw])
}

pub fn sum_tensors(xs: &[Tensor]) -> Result<Option<Tensor>> {
    let Some(x) = xs.first() else {
        crate::bail!("empty ROCm sum")
    };
    if !x.device().is_rocm()
        || xs.iter().any(|t| {
            t.track_op()
                || t.dtype() != x.dtype()
                || t.shape() != x.shape()
                || !t.device().same_device(x.device())
        })
    {
        return Ok(None);
    }
    if x.elem_count() == 0 || !matches!(x.dtype(), DType::F16 | DType::BF16 | DType::F32) {
        return Ok(None);
    }
    if xs.len() > 32 || xs.iter().any(|t| !t.is_contiguous()) {
        return dispatch(
            &Tensor::stack(xs, 0)?,
            None,
            "sum_rows",
            x.shape().clone(),
            &[xs.len()],
            &[],
        );
    }
    let dev = x.device().as_rocm_device()?;
    let reads = xs.iter().map(|t| t.storage()).collect::<Vec<_>>();
    let mut pointers = vec![0u64; 32];
    for ((slot, guard), t) in pointers.iter_mut().zip(&reads).zip(xs) {
        let Storage::Rocm(src) = &**guard else {
            crate::bail!("expected ROCm storage")
        };
        check_layout(t.layout(), src.elem_count())?;
        *slot = src.ptr_at(t.layout().start_offset()) as u64;
    }
    let n = x.elem_count();
    let out = dev.alloc(n * x.dtype().size_in_bytes())?;
    let mut args = LaunchArgs::new();
    args.usize(n)
        .words(pointers)
        .ptr(out.as_ptr())
        .usize(xs.len());
    dev.launch_1d(
        Module::Fused,
        &format!("input_sum_{}", dtype_suffix(x.dtype()).unwrap()),
        n,
        &mut args,
    )?;
    Ok(Some(crate::tensor::from_storage(
        Storage::Rocm(RocmStorage::new(out, x.dtype(), dev.clone())),
        x.shape(),
        BackpropOp::none(),
        false,
    )))
}

pub fn round_even(x: &Tensor) -> Result<Option<Tensor>> {
    dispatch(x, None, "round_even", x.shape().clone(), &[], &[])
}

pub fn swiglu(x: &Tensor) -> Result<Option<Tensor>> {
    let width = x.dim(crate::D::Minus1)?;
    if !width.is_multiple_of(2) {
        return Ok(None);
    }
    let mut shape = x.dims().to_vec();
    *shape.last_mut().unwrap() = width / 2;
    dispatch(x, None, "swiglu", shape.into(), &[width / 2], &[])
}
pub fn snake(x: &Tensor, p: &Tensor) -> Result<Option<Tensor>> {
    let (_, c, t) = x.dims3()?;
    if p.dtype() != DType::F32 || p.dims() != [2, c] {
        return Ok(None);
    }
    dispatch(x, Some(p), "snake", x.shape().clone(), &[t, c], &[])
}
pub fn rotate_split(x: &Tensor, p: &Tensor) -> Result<Option<Tensor>> {
    let (_, _, t, d) = x.dims4()?;
    if !d.is_multiple_of(2) || p.dtype() != DType::F32 || p.dims() != [t, d] {
        return Ok(None);
    }
    dispatch(
        x,
        Some(p),
        "rotate_split",
        x.shape().clone(),
        &[d / 2, t],
        &[],
    )
}
pub(crate) fn depthwise(x: &Tensor, w: &Tensor, p: &ParamsConv1D) -> Result<Option<Tensor>> {
    let (b, c, t) = x.dims3()?;
    if !x.device().is_rocm()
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
        Some(w),
        "depthwise",
        (b, c, width).into(),
        &[width, t, c, p.k_size, p.stride, p.dilation],
        &[],
    )
}

/// Short grouped attention with right-aligned causal rows and optional additive bias.
pub fn sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    causal: bool,
    scale: f32,
) -> Result<Tensor> {
    let (b, h, n, d) = q.dims4()?;
    let (bk, g, m, dk) = k.dims4()?;
    let dv = v.dim(3)?;
    if b != bk
        || b == 0
        || h == 0
        || g == 0
        || !h.is_multiple_of(g)
        || n == 0
        || d != dk
        || v.dims() != [b, g, m, dv]
        || !(1..=128).contains(&d)
        || !(1..=128).contains(&dv)
        || !(1..=256).contains(&m)
        || (causal && n > m)
        || !scale.is_finite()
        || !matches!(q.dtype(), DType::F32 | DType::F16 | DType::BF16)
        || [q, k, v]
            .iter()
            .any(|x| x.dtype() != q.dtype() || !q.device().same_device(x.device()))
        || mask.is_some_and(|x| {
            !q.device().same_device(x.device())
                || !matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
        })
    {
        crate::bail!("unsupported ROCm attention layout")
    }
    let gpu = q.device().as_rocm_device()?;
    let mask = mask
        .map(|x| {
            x.to_dtype(DType::F32)?
                .broadcast_as((b, h, n, m))?
                .contiguous()
        })
        .transpose()?;
    // Batch, head and token strides travel with the kernel arguments.
    // Only a non-unit channel stride requires materialization.
    let channels = |x: &Tensor| {
        if x.stride()[3] == 1 {
            Ok(x.clone())
        } else {
            x.contiguous()
        }
    };
    let views = [channels(q)?, channels(k)?, channels(v)?];
    let inputs = views.iter().chain(mask.iter()).collect::<Vec<_>>();
    let guards = inputs.iter().map(|x| x.storage()).collect::<Vec<_>>();
    let mut args = LaunchArgs::new();
    for (guard, x) in guards.iter().zip(&inputs) {
        let Storage::Rocm(s) = &**guard else {
            crate::bail!("expected ROCm storage")
        };
        check_layout(x.layout(), s.elem_count())?;
        args.ptr(s.ptr_at(x.layout().start_offset()));
    }
    if mask.is_none() {
        args.ptr(std::ptr::null::<u8>());
    }
    let rows = q.elem_count() / d;
    let blocks = u32::try_from(rows).map_err(crate::Error::wrap)?;
    let bytes = rows
        .checked_mul(dv * q.dtype().size_in_bytes())
        .ok_or_else(|| crate::Error::Msg("SDPA output overflow".into()))?;
    let out = gpu.alloc(bytes)?;
    args.ptr(out.as_ptr())
        .usize(h)
        .usize(g)
        .usize(n)
        .usize(m)
        .usize(d)
        .usize(dv)
        .usize(causal as usize)
        .f32(scale);
    for x in &views {
        args.words(x.stride()[..3].iter().map(|&s| s as u64).collect());
    }
    let func = gpu.get_func(
        Module::Fused,
        &format!("sdpa_{}", dtype_suffix(q.dtype()).unwrap()),
    )?;
    gpu.launch(func, (blocks, 1, 1), (256, 1, 1), 0, &mut args)?;
    Ok(crate::tensor::from_storage(
        Storage::Rocm(RocmStorage::new(out, q.dtype(), gpu.clone())),
        (b, h, n, dv),
        BackpropOp::none(),
        false,
    ))
}

/// Return the rounded residual and RMS-normalized output together.
pub fn residual_norm(
    x: &Tensor,
    y: &Tensor,
    w: &Tensor,
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    residual_norm_impl(x, y, w, eps, false)
}

/// Fuse addition with the reduction tree and division used by standalone RMSNorm.
/// Use this for inference paths previously evaluating RMSNorm on a rounded sum.
pub fn residual_rms_norm(
    x: &Tensor,
    y: &Tensor,
    w: &Tensor,
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    residual_norm_impl(x, y, w, eps, true)
}

fn residual_norm_impl(
    x: &Tensor,
    y: &Tensor,
    w: &Tensor,
    eps: f32,
    match_rms: bool,
) -> Result<Option<(Tensor, Tensor)>> {
    let width = x.dim(crate::D::Minus1)?;
    if !x.device().is_rocm()
        || x.elem_count() == 0
        || x.shape() != y.shape()
        || w.dims() != [width]
        || !matches!(x.dtype(), DType::F16 | DType::BF16 | DType::F32)
        || [x, y, w].iter().any(|t| {
            t.track_op()
                || !t.is_contiguous()
                || t.dtype() != x.dtype()
                || !t.device().same_device(x.device())
        })
    {
        return Ok(None);
    }
    let dev = x.device().as_rocm_device()?;
    let reads = [x.storage(), y.storage(), w.storage()];
    let mut args = LaunchArgs::new();
    for (guard, t) in reads.iter().zip([x, y, w]) {
        let Storage::Rocm(src) = &**guard else {
            crate::bail!("expected ROCm storage")
        };
        check_layout(t.layout(), src.elem_count())?;
        args.ptr(src.ptr_at(t.layout().start_offset()));
    }
    let bytes = x.elem_count() * x.dtype().size_in_bytes();
    let sum = dev.alloc(bytes)?;
    let norm = dev.alloc(bytes)?;
    args.ptr(sum.as_ptr())
        .ptr(norm.as_ptr())
        .usize(width)
        .f32(eps);
    let (op, block) = if match_rms {
        ("residual_rms_norm", RocmStorage::row_kernel_cfg(width))
    } else {
        ("residual_norm", 256)
    };
    let fun = dev.get_func(
        Module::Fused,
        &format!("{op}_{}", dtype_suffix(x.dtype()).unwrap()),
    )?;
    dev.launch(
        fun,
        (
            u32::try_from(x.elem_count() / width).map_err(crate::Error::wrap)?,
            1,
            1,
        ),
        (block, 1, 1),
        block * 4,
        &mut args,
    )?;
    let wrap = |buf| {
        crate::tensor::from_storage(
            Storage::Rocm(RocmStorage::new(buf, x.dtype(), dev.clone())),
            x.shape(),
            BackpropOp::none(),
            false,
        )
    };
    Ok(Some((wrap(sum), wrap(norm))))
}
