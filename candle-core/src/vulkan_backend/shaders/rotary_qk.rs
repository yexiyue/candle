use super::*;
use crate::{Storage, Tensor};

/// Rotate F16 Q and K projections together, using F32 tables of shape
/// `[tokens,128]` containing `[cos,cos]` and `[-sin,sin]`. The projections are
/// `[batch,heads,tokens,128]` views of contiguous `[batch,tokens,heads,128]`.
/// Returns None for layouts or devices outside this inference kernel.
pub fn try_rotary_qk(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<Option<(Tensor, Tensor)>> {
    rotate(q, k, cos, Some(sin))
}

/// Rotate transposed F16 projections using one F32 [cos, sin] table.
/// Multiply and accumulate in F32 before rounding the rotated pair to F16.
pub fn try_rotary_qk_packed(
    q: &Tensor,
    k: &Tensor,
    table: &Tensor,
) -> Result<Option<(Tensor, Tensor)>> {
    rotate(q, k, table, None)
}

fn rotate(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: Option<&Tensor>,
) -> Result<Option<(Tensor, Tensor)>> {
    let packed = sin.is_none();
    let sin = sin.unwrap_or(cos);
    let (b, h, t, d) = q.dims4()?;
    let (bk, hk, tk, dk) = k.dims4()?;
    if !q.device().is_vulkan()
        || b == 0
        || t == 0
        || h == 0
        || hk == 0
        || (b, t, d) != (bk, tk, dk)
        || d != 128
        || q.dtype() != DType::F16
        || k.dtype() != DType::F16
        || !q.transpose(1, 2)?.is_contiguous()
        || !k.transpose(1, 2)?.is_contiguous()
        || [cos, sin]
            .iter()
            .any(|x| x.dtype() != DType::F32 || x.dims() != [t, d] || !x.is_contiguous())
        || [q, k, cos, sin]
            .iter()
            .any(|x| x.track_op() || !x.layout().start_offset().is_multiple_of(2))
    {
        return Ok(None);
    }
    let a = q.storage();
    let c = k.storage();
    let f = cos.storage();
    let g = (!packed).then(|| sin.storage());
    let (Storage::Vulkan(qs), Storage::Vulkan(ks), Storage::Vulkan(cs), Storage::Vulkan(ss)) =
        (&*a, &*c, &*f, g.as_deref().unwrap_or(&f))
    else {
        return Ok(None);
    };
    let dev = &qs.device;
    let limit = dev.limits().max_storage_buffer_range as usize;
    let Some(n) = q.elem_count().checked_add(k.elem_count()) else {
        return Ok(None);
    };
    if exec_mode() != ExecMode::Auto
        || !dev.native_kernels_enabled()
        || dev.limits().max_storage_bindings < 5
        || dev.limits().max_invocations < 128
        || n > limit / 2
        || !fits_u32(n)
        || [(q, qs), (k, ks), (cos, cs), (sin, ss)]
            .iter()
            .any(|(x, s)| {
                !std::ptr::eq(dev.ctx(), s.device.ctx())
                    || s.capacity_bytes > limit
                    || span(x.layout()) > s.numel
                    || !fits_u32(span(x.layout()))
            })
    {
        return Ok(None);
    }
    let key = if packed {
        "rotary_qk_packed_f16"
    } else {
        "rotary_qk_f16"
    };
    let kernel = kernel(dev, key, 5, 32, || {
        let src = include_str!("rotary_qk.comp");
        if packed {
            src.replace("#version 450", "#version 450\n#define PACKED_TABLE")
        } else {
            src.to_owned()
        }
    })?;
    let mut push = Push::new().u(n / 4).u(t).u(h).u(hk);
    for x in [q, k, cos, sin] {
        push = push.u(x.layout().start_offset() / 2);
    }
    let y = dev.alloc_buffer(n, DType::F16)?;
    let groups = (n / 4)
        .div_ceil(128)
        .min(dev.limits().max_workgroup_count[0] as usize);
    run(
        dev,
        &kernel,
        &[qs, ks, cs, ss, &y],
        &push.0,
        [groups as u32, 1, 1],
    )?;
    let out = crate::tensor::from_storage(
        Storage::Vulkan(y),
        (b, h + hk, t, d),
        crate::op::BackpropOp::none(),
        false,
    );
    Ok(Some((out.narrow(1, 0, h)?, out.narrow(1, h, hk)?)))
}
