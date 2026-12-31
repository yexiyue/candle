//! Inference-only CUDA kernels. Optional fast paths defer to the normal graph
//! for tracked tensors, unsupported layouts and unsupported dtypes.
use super::{kernel_name, kernels, CudaDType, CudaStorage, WrapErr};
use crate::{conv::ParamsConv1D, op::BackpropOp, DType, Result, Shape, Storage, Tensor, WithDType};
use cudarc::driver::{CudaView, DeviceRepr, LaunchConfig, PushKernelArg};
use half::{bf16, f16};

fn view<'a, T: CudaDType + DeviceRepr>(
    storage: &'a Storage,
    x: &Tensor,
) -> Result<CudaView<'a, T>> {
    let Storage::Cuda(s) = storage else {
        crate::bail!("expected CUDA storage")
    };
    let Some((start, end)) = x.layout().contiguous_offsets() else {
        crate::bail!("expected a contiguous CUDA tensor")
    };
    Ok(s.as_cuda_slice::<T>()?.slice(start..end))
}

// Keep the auxiliary input and scalar argument count tied to the kernel ABI.
enum Kernel<'a> {
    SwiGlu([usize; 1]),
    Snake(&'a Tensor, [usize; 2]),
    RotateSplit(&'a Tensor, [usize; 2]),
    Depthwise(&'a Tensor, [usize; 6]),
}

fn dispatch(x: &Tensor, kernel: Kernel<'_>, shape: Shape) -> Result<Option<Tensor>> {
    let n = shape.elem_count();
    let w = match &kernel {
        Kernel::SwiGlu(_) => None,
        Kernel::Snake(w, _) | Kernel::RotateSplit(w, _) | Kernel::Depthwise(w, _) => Some(*w),
    };
    if !x.device().is_cuda()
        || x.track_op()
        || !x.is_contiguous()
        || w.is_some_and(|w| {
            w.track_op() || !w.is_contiguous() || !x.device().same_device(w.device())
        })
        || n == 0
        || n > u32::MAX as usize
    {
        return Ok(None);
    }

    fn launch<T: CudaDType + WithDType + DeviceRepr>(
        x: &Tensor,
        kernel: &Kernel<'_>,
        n: usize,
    ) -> Result<CudaStorage> {
        // Each split-half thread writes both outputs of one rotation.
        let (op, params, threads): (_, &[usize], _) = match kernel {
            Kernel::SwiGlu(p) => ("swiglu", p, n),
            Kernel::Snake(_, p) => ("snake", p, n),
            Kernel::RotateSplit(_, p) => ("rotate_split", p, n / 2),
            Kernel::Depthwise(_, p) => ("depthwise", p, n),
        };
        let dev = x.device().as_cuda_device()?;
        let xs = x.storage();
        let src = view::<T>(&xs, x)?;
        let func = dev.get_or_load_func(&kernel_name::<T>(op), &kernels::FUSED)?;
        let cfg = LaunchConfig::for_num_elems(threads as u32);
        // SAFETY: every output element is written by the launch below.
        let mut out = unsafe { dev.alloc::<T>(n)? };
        let (ws, weight, table);
        let mut args = func.builder();
        args.arg(&threads).arg(&src).arg(&mut out);
        match kernel {
            Kernel::SwiGlu(_) => (),
            Kernel::Depthwise(w, _) => {
                ws = w.storage();
                weight = view::<T>(&ws, w)?;
                args.arg(&weight);
            }
            Kernel::Snake(w, _) | Kernel::RotateSplit(w, _) => {
                ws = w.storage();
                table = view::<f32>(&ws, w)?;
                args.arg(&table);
            }
        }
        for p in params {
            args.arg(p);
        }
        // SAFETY: callers validate the shapes and supply the scalar arguments
        // in fused.cu order. All views remain locked through the launch.
        unsafe { args.launch(cfg) }.w()?;
        Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()))
    }

    let out = match x.dtype() {
        DType::F32 => launch::<f32>(x, &kernel, n)?,
        DType::F16 => launch::<f16>(x, &kernel, n)?,
        DType::BF16 => launch::<bf16>(x, &kernel, n)?,
        _ => return Ok(None),
    };
    Ok(Some(Tensor::from_storage(
        Storage::Cuda(out),
        shape,
        BackpropOp::none(),
        false,
    )))
}

/// Apply SiLU to the first half of each row and multiply by the second half.
pub fn swiglu(x: &Tensor) -> Result<Option<Tensor>> {
    let width = x.dim(crate::D::Minus1)?;
    if width == 0 || !width.is_multiple_of(2) {
        return Ok(None);
    }
    let mut shape = x.dims().to_vec();
    *shape.last_mut().unwrap() = width / 2;
    dispatch(x, Kernel::SwiGlu([width / 2]), shape.into())
}

/// Apply Snake using packed F32 frequencies and inverse magnitudes.
pub fn snake(x: &Tensor, params: &Tensor) -> Result<Option<Tensor>> {
    let (_, channels, time) = x.dims3()?;
    if params.dtype() != DType::F32 || params.dims() != [2, channels] {
        return Ok(None);
    }
    dispatch(
        x,
        Kernel::Snake(params, [time, channels]),
        x.shape().clone(),
    )
}

/// Split-half RoPE with F32 cosine and sine tables concatenated by column.
pub fn rotate_split(x: &Tensor, table: &Tensor) -> Result<Option<Tensor>> {
    let (_, _, t, d) = x.dims4()?;
    if !d.is_multiple_of(2) || table.dtype() != DType::F32 || table.dims() != [t, d] {
        return Ok(None);
    }
    dispatch(x, Kernel::RotateSplit(table, [d / 2, t]), x.shape().clone())
}

pub(crate) fn depthwise(x: &Tensor, w: &Tensor, p: &ParamsConv1D) -> Result<Option<Tensor>> {
    let (b, c, t) = x.dims3()?;
    if !x.device().is_cuda()
        || p.cudnn_fwd_algo.is_some()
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
        Kernel::Depthwise(w, [width, t, c, p.k_size, p.stride, p.dilation]),
        (b, c, width).into(),
    )
}

/// Short-sequence attention on contiguous BHSD inputs with grouped KV heads.
/// Causal rows align to the right. An additive [B, Hq, Q, K] mask may also
/// be supplied. Fully masked rows (all negative infinity) produce zeros.
pub fn sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    causal: bool,
    scale: f32,
) -> Result<Tensor> {
    let (b, heads, queries, dim) = q.dims4()?;
    let (kb, kv_heads, keys, kdim) = k.dims4()?;
    let vdim = v.dim(3)?;
    if b == 0
        || heads == 0
        || queries == 0
        || kv_heads == 0
        || kb != b
        || !heads.is_multiple_of(kv_heads)
        || dim != kdim
        || v.dims() != [b, kv_heads, keys, vdim]
    {
        crate::bail!("CUDA SDPA requires matching BHSD inputs and an integral GQA ratio")
    }
    if !(1..=128).contains(&dim)
        || !(1..=128).contains(&vdim)
        || !(1..=256).contains(&keys)
        || (causal && queries > keys)
    {
        crate::bail!(
            "CUDA SDPA requires widths 1..=128, 1..=256 keys and Q <= K for causal attention"
        )
    }
    if !q.device().is_cuda()
        || [q, k, v]
            .iter()
            .any(|x| !x.is_contiguous() || x.dtype() != q.dtype())
    {
        crate::bail!("CUDA SDPA requires contiguous CUDA inputs of the same dtype")
    }
    // A physical CUDA ordinal can host multiple independent streams.
    if [k, v]
        .into_iter()
        .chain(mask)
        .any(|t| !q.device().same_device(t.device()))
    {
        crate::bail!("CUDA SDPA requires all inputs on the same logical device")
    }
    if [q, k, v].into_iter().chain(mask).any(Tensor::track_op) {
        crate::bail!("CUDA SDPA is inference-only")
    }
    let rows = q.elem_count() / dim;
    if rows > i32::MAX as usize {
        crate::bail!("too many CUDA SDPA query rows")
    }
    let mask = match mask {
        Some(m) => {
            if m.dims() != [b, heads, queries, keys]
                || !matches!(m.dtype(), DType::F32 | DType::F16 | DType::BF16)
            {
                crate::bail!(
                    "CUDA SDPA expects a floating-point additive mask of shape [B, Hq, Q, K]"
                )
            }
            Some(m.contiguous()?.to_dtype(DType::F32)?)
        }
        None => None,
    };

    fn launch<T: CudaDType + WithDType + DeviceRepr>(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        causal: bool,
        scale: f32,
    ) -> Result<Tensor> {
        let (b, heads, queries, dim) = q.dims4()?;
        let (_, kv_heads, keys, vdim) = v.dims4()?;
        let rows = q.elem_count() / dim;
        let dev = q.device().as_cuda_device()?;
        let (qs, ks, vs) = (q.storage(), k.storage(), v.storage());
        let qv = view::<T>(&qs, q)?;
        let kv = view::<T>(&ks, k)?;
        let vv = view::<T>(&vs, v)?;
        let ms = mask.map(Tensor::storage);
        let func = dev.get_or_load_func(&kernel_name::<T>("sdpa"), &kernels::FUSED)?;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: one block writes each full row of vdim <= 128 elements.
        let mut out = unsafe { dev.alloc::<T>(rows * vdim)? };
        let groups = heads / kv_heads;
        let (keys, width, value_width, causal) =
            (keys as u32, dim as u32, vdim as u32, u32::from(causal));
        let mv;
        let mut args = func.builder();
        args.arg(&qv).arg(&kv).arg(&vv);
        if let (Some(mask), Some(ms)) = (mask, ms.as_deref()) {
            mv = view::<f32>(ms, mask)?;
            args.arg(&mv);
        } else {
            args.arg(&0u64);
        }
        args.arg(&mut out)
            .arg(&queries)
            .arg(&groups)
            .arg(&keys)
            .arg(&width)
            .arg(&value_width)
            .arg(&causal)
            .arg(&scale);
        // SAFETY: validated row counts, dimensions and contiguous views above.
        unsafe { args.launch(cfg) }.w()?;
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
            (b, heads, queries, vdim),
            BackpropOp::none(),
            false,
        ))
    }

    match q.dtype() {
        DType::F32 => launch::<f32>(q, k, v, mask.as_ref(), causal, scale),
        DType::F16 => launch::<f16>(q, k, v, mask.as_ref(), causal, scale),
        DType::BF16 => launch::<bf16>(q, k, v, mask.as_ref(), causal, scale),
        _ => crate::bail!("CUDA SDPA supports F32, F16 and BF16"),
    }
}
