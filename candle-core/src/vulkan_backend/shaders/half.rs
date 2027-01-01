//! Paired FP16 and BF16 operations used between the linear projections of a speech transformer.
//! Even, aligned spans let one invocation read and write complete packed words.
use super::*;

pub(super) fn pairs(x: &VulkanStorage, l: &Layout) -> Option<usize> {
    let (start, end) = l.contiguous_offsets()?;
    (matches!(x.dtype, DType::F16 | DType::BF16)
        && start.is_multiple_of(2)
        && end.is_multiple_of(2)
        && end <= x.numel
        && fits_u32(end)
        && start < end)
        .then_some(start / 2)
}

pub(crate) fn packed_source(src: String, dtype: DType) -> String {
    if dtype != DType::BF16 {
        return src;
    }
    let helpers = format!(
        r#"{GLSL_PACK16_HELPERS}
vec2 unpack_pair(uint x) {{ return vec2(ld_bf16(x,0u),ld_bf16(x,1u)); }}
uint pack_pair(vec2 v) {{ return pack_bf16x2(v.x,v.y); }}"#
    );
    src.replace("unpackHalf2x16", "unpack_pair")
        .replace("packHalf2x16", "pack_pair")
        .replacen("#version 450", &format!("#version 450\n{helpers}"), 1)
}

fn map_source(expr: &str, binary: bool) -> String {
    let (second, load, output) = if binary {
        (
            "layout(set=0,binding=1) readonly buffer R { uint rhs[]; };",
            "vec2 b = unpackHalf2x16(rhs[pc.right + i]);",
            2,
        )
    } else {
        ("", "", 1)
    };
    format!(
        r#"#version 450
layout(local_size_x = 256) in;
layout(set=0,binding=0) readonly buffer L {{ uint lhs[]; }};
{second}
layout(set=0,binding={output}) buffer O {{ uint y[]; }};
layout(push_constant, std430) uniform PC {{ uint n; uint left; uint right; }} pc;
void main() {{
    for (uint i = gl_GlobalInvocationID.x; i < pc.n; i += gl_NumWorkGroups.x * 256u) {{
        vec2 a = unpackHalf2x16(lhs[pc.left + i]);
        {load}
        y[i] = packHalf2x16({expr});
    }}
}}"#
    )
}

pub(super) fn map(
    x: &VulkanStorage,
    l: &Layout,
    name: &str,
    other: Option<(&VulkanStorage, &Layout)>,
) -> Result<Option<VulkanStorage>> {
    let Some(left) = pairs(x, l) else {
        return Ok(None);
    };
    let n = l.shape().elem_count();
    if !ready_size(x, n) {
        return Ok(None);
    }
    let expr = match (name, other.is_some()) {
        ("silu", false) => "a / (vec2(1.0) + exp(-a))",
        ("mul", true) => "a * b",
        ("add", true) => "a + b",
        _ => return Ok(None),
    };
    let right = match other {
        Some((r, rl)) if rl.dims() == l.dims() => match pairs(r, rl) {
            Some(offset) => offset,
            None => return Ok(None),
        },
        Some(_) => return Ok(None),
        None => 0,
    };
    let dev = &x.device;
    let key = format!("packed_{:?}_{name}", x.dtype);
    attempt(&key, || {
        let k = kernel(dev, &key, if other.is_some() { 3 } else { 2 }, 12, || {
            packed_source(map_source(expr, other.is_some()), x.dtype)
        })?;
        let out = dev.alloc_kernel_output(n, x.dtype)?;
        let push = Push::new().u(n / 2).u(left).u(right);
        let groups = groups_1d(dev, n / 2);
        match other {
            Some((r, _)) => run(dev, &k, &[x, r, &out], &push.0, groups)?,
            None => run(dev, &k, &[x, &out], &push.0, groups)?,
        }
        Ok(out)
    })
}

fn norm_source(lanes: usize) -> String {
    norm_variant(lanes, false)
}
fn norm_variant(lanes: usize, residual: bool) -> String {
    let (extra, load, save) = if residual {
        ("layout(set=0,binding=3) readonly buffer R {uint r[];}; layout(set=0,binding=4) buffer S {uint s[];};",
         "unpackHalf2x16(packHalf2x16(unpackHalf2x16(x[pc.off+base+c])+unpackHalf2x16(r[base+c])))",
         "s[base+c]=packHalf2x16(v);")
    } else {
        ("", "unpackHalf2x16(x[pc.off + base + c])", "")
    };
    // Narrow heads need fewer lanes. Drop only zero-padded reduction stages.
    let reduce = row_reduce(lanes);
    format!(
        r#"#version 450
layout(local_size_x = {lanes}) in;
layout(set=0,binding=0) readonly buffer X {{ uint x[]; }};
layout(set=0,binding=1) readonly buffer W {{ uint w[]; }};
layout(set=0,binding=2) buffer Y {{ uint y[]; }};
layout(push_constant, std430) uniform PC {{ uint rows; uint pairs; uint off; uint off_w; float eps; }} pc;
{extra}
{reduce}
void main() {{
    uint t = gl_LocalInvocationID.x;
    uint id = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint step = gl_NumWorkGroups.x * gl_NumWorkGroups.y;
    for (uint row=id; row<pc.rows; row+=step) {{
        uint base = row * pc.pairs;
        float sum = 0.0;
        for (uint c=t; c<pc.pairs; c+={lanes}u) {{
            vec2 v = {load};
            sum += dot(v,v);
        }}
        float rms = sqrt(row_sum(sum) / float(2u*pc.pairs) + pc.eps);
        for (uint c=t; c<pc.pairs; c+={lanes}u) {{
            vec2 v = {load};
            {save}
            vec2 weight = unpackHalf2x16(w[pc.off_w + c]);
            y[base + c] = packHalf2x16(v / rms * weight);
        }}
    }}
}}"#
    )
}

pub(super) fn rms_norm(
    x: &VulkanStorage,
    l: &Layout,
    w: &VulkanStorage,
    wl: &Layout,
    eps: f32,
) -> Result<Option<VulkanStorage>> {
    let (Some(off), Some(off_w), Some(&cols)) = (pairs(x, l), pairs(w, wl), l.dims().last()) else {
        return Ok(None);
    };
    let n = l.shape().elem_count();
    if w.dtype != x.dtype
        || !cols.is_multiple_of(2)
        || cols != wl.shape().elem_count()
        || !ready_size(x, n)
    {
        return Ok(None);
    }
    let rows = n / cols;
    let dev = &x.device;
    attempt("half_rms_norm", || {
        let lanes = if cols <= 128 { 64 } else { 256 };
        let k = kernel(
            dev,
            &format!("rms_norm_{:?}_{lanes}", x.dtype),
            3,
            20,
            || packed_source(norm_source(lanes), x.dtype),
        )?;
        let out = dev.alloc_kernel_output(n, x.dtype)?;
        let push = Push::new().u(rows).u(cols / 2).u(off).u(off_w).f(eps);
        run(dev, &k, &[x, w, &out], &push.0, row_groups(dev, rows))?;
        Ok(out)
    })
}

// Codec bias and filter taps use broadcast strides, including odd starts
// within packed words. Assign both halves of each output to the same lane.
pub(super) fn broadcast(
    lhs: &VulkanStorage,
    l: &Layout,
    name: &str,
    rhs: &VulkanStorage,
    r: &Layout,
) -> Result<Option<VulkanStorage>> {
    let expr = match name {
        "mul" => "a * b",
        "add" => "a + b",
        _ => return Ok(None),
    };
    let n = l.shape().elem_count();
    if rhs.dtype != lhs.dtype
        || l.dims() != r.dims()
        || n == 0
        || !n.is_multiple_of(2)
        || !ready_size(lhs, n)
        || span(l) > lhs.numel
        || span(r) > rhs.numel
        || !fits_u32(span(l))
        || !fits_u32(span(r))
    {
        return Ok(None);
    }
    let Some((dims, strides)) = collapse(l.dims(), &[l.stride(), r.stride()]) else {
        return Ok(None);
    };
    let dev = &lhs.device;
    let key = format!("packed_strided_{:?}_{name}", lhs.dtype);
    attempt(&key, || {
        let k = kernel(dev, &key, 3, 88, || {
            packed_source(
                include_str!("half_binary.comp").replace("EXPR", expr),
                lhs.dtype,
            )
        })?;
        let out = dev.alloc_kernel_output(n, lhs.dtype)?;
        let push = Push::new()
            .u(n / 2)
            .u(dims.len())
            .u(l.start_offset())
            .u(r.start_offset())
            .arr(&dims, MAX_RANK)
            .arr(&strides[0], MAX_RANK)
            .arr(&strides[1], MAX_RANK);
        run(dev, &k, &[lhs, rhs, &out], &push.0, groups_1d(dev, n / 2))?;
        Ok(out)
    })
}

/// Inference-only NCT Snake activation with per-channel alpha. Compute the
/// sine and correction in F32, round the output to F16. Unsupported tensors
/// return None so callers can use the original composition.
pub fn try_snake(x: &crate::Tensor, alpha: &crate::Tensor) -> Result<Option<crate::Tensor>> {
    let (b, c, t) = x.dims3()?;
    if !x.device().is_vulkan()
        || x.track_op()
        || alpha.track_op()
        || b == 0
        || c == 0
        || t == 0
        || !t.is_multiple_of(2)
        || !alpha.is_contiguous()
        || (alpha.dims() != [1, c, 1] && alpha.dims() != [c, 1])
        || x.dtype() != DType::F16
        || alpha.dtype() != DType::F16
    {
        return Ok(None);
    }
    let a = x.storage();
    let w = alpha.storage();
    let (crate::Storage::Vulkan(xs), crate::Storage::Vulkan(ws)) = (&*a, &*w) else {
        return Ok(None);
    };
    let dev = &xs.device;
    let Some(off) = pairs(xs, x.layout()) else {
        return Ok(None);
    };
    let n = x.elem_count();
    let limit = dev.limits().max_storage_buffer_range as usize;
    if !std::ptr::eq(dev.ctx(), ws.device.ctx())
        || !ready_size(xs, n)
        || xs.capacity_bytes > limit
        || ws.capacity_bytes > limit
        || span(alpha.layout()) > ws.numel
        || !fits_u32(span(alpha.layout()))
    {
        return Ok(None);
    }
    let k = kernel(dev, "snake_f16", 3, 20, || {
        include_str!("snake.comp").to_owned()
    })?;
    let y = dev.alloc_kernel_output(n, DType::F16)?;
    let push = Push::new()
        .u(n / 2)
        .u(c)
        .u(t / 2)
        .u(off)
        .u(alpha.layout().start_offset());
    let groups = (n / 2)
        .div_ceil(128)
        .min(dev.limits().max_workgroup_count[0] as usize);
    run(dev, &k, &[xs, ws, &y], &push.0, [groups as u32, 1, 1])?;
    Ok(Some(crate::tensor::from_storage(
        crate::Storage::Vulkan(y),
        x.shape().clone(),
        crate::op::BackpropOp::none(),
        false,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn speech_kernels_compile_to_spirv() {
        assert!(!glsl_to_spirv(&norm_variant(256, true)).unwrap().is_empty());
        for src in [
            norm_source(64),
            norm_source(256),
            include_str!("../tiled_gemm.comp").to_owned(),
            include_str!("snake.comp").to_owned(),
            include_str!("half_binary.comp").replace("EXPR", "a * b"),
            include_str!("half_binary.comp").replace("EXPR", "a + b"),
            map_source("a / (vec2(1.0) + exp(-a))", false),
            map_source("a * b", true),
            map_source("a + b", true),
        ] {
            assert!(!glsl_to_spirv(&src).unwrap().is_empty());
        }
    }
}

/// Fuse a half-precision residual addition and the following RMS normalization.
/// Return both outputs, preserving the intermediate half rounding boundary.
pub fn try_residual_norm(
    x: &crate::Tensor,
    r: &crate::Tensor,
    w: &crate::Tensor,
    eps: f32,
) -> Result<Option<(crate::Tensor, crate::Tensor)>> {
    use crate::Storage;
    let cols = x.dims().last().copied().unwrap_or(0);
    if cols == 0
        || !cols.is_multiple_of(2)
        || x.shape() != r.shape()
        || w.dims() != [cols]
        || [x, r, w].iter().any(|v| {
            v.track_op()
                || v.dtype() != DType::F16
                || !v.is_contiguous()
                || v.layout().start_offset() != 0
                || !v.device().same_device(x.device())
        })
    {
        return Ok(None);
    }
    let (a, b, d) = (x.storage(), r.storage(), w.storage());
    let (Storage::Vulkan(xs), Storage::Vulkan(rs), Storage::Vulkan(ws)) = (&*a, &*b, &*d) else {
        return Ok(None);
    };
    let dev = &xs.device;
    use super::super::ops;
    let Some(n) = ops::output(dev.limits(), DType::F16, x.dims()) else {
        return Ok(None);
    };
    // This is a shared-memory reduction, independent of matrix extensions.
    // Match the reduction order of the separate half RMS operation.
    let lanes = if cols <= 128 { 64 } else { 256 };
    let groups = row_groups(dev, n / cols);
    if !ops::native(dev)
        || !ops::supports(dev.limits(), groups, lanes, lanes * 4, 5, 20)
        || !ops::input(dev, xs, DType::F16, n)
        || !ops::input(dev, rs, DType::F16, n)
        || !ops::input(dev, ws, DType::F16, cols)
    {
        return Ok(None);
    }
    attempt("residual_norm", || {
        let k = kernel(dev, &format!("residual_norm_fp16_{lanes}"), 5, 20, || {
            norm_variant(lanes as usize, true)
        })?;
        let sum = dev.alloc_kernel_output(n, DType::F16)?;
        let y = dev.alloc_kernel_output(n, DType::F16)?;
        let rows = n / cols;
        let push = Push::new().u(rows).u(cols / 2).u(0).u(0).f(eps);
        run(
            dev,
            &k,
            &[xs, ws, &y, rs, &sum],
            &push.0,
            row_groups(dev, rows),
        )?;
        let tensor = |s| {
            crate::tensor::from_storage(
                Storage::Vulkan(s),
                x.shape().clone(),
                crate::op::BackpropOp::none(),
                false,
            )
        };
        Ok((tensor(sum), tensor(y)))
    })
}
