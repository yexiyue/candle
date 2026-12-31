//! Inference-only activation and split-half rotary kernels. Each invocation
//! owns the whole output word, including the final odd half element.
use super::*;
use crate::{Shape, Storage, Tensor};

#[derive(Debug, Clone, Copy)]
enum OpKind {
    Gate,
    Snake,
    Rotary,
}

fn source(op: OpKind, dt: DType) -> String {
    let (word, read, round, write) = match dt {
        DType::F32 => ("float", "x[j]", "a", "y[i] = compute(i);"),
        DType::F16 => (
            "uint",
            "ld_f16(x[j/2u],j)",
            "round_half(a)",
            "y[i/2u] = packHalf2x16(vec2(a,b));",
        ),
        DType::BF16 => (
            "uint",
            "ld_bf16(x[j/2u],j)",
            "uintBitsToFloat(f32_to_bf16_u16(a)<<16u)",
            "y[i/2u] = pack_bf16x2(a,b);",
        ),
        _ => unreachable!(),
    };
    let compute = match op {
        OpKind::Gate => {
            r#"
            uint j=i+(i/pc.width)*pc.width;
            float g=load_x(j);
            return rounded(g/(1.0+exp(-g)))*load_x(j+pc.width);"#
        }
        OpKind::Snake => {
            r#"
            uint c=(i/pc.width)%pc.rows;
            float a=load_x(i);
            float v=sin(a*w[pc.w0+c]);
            return a+(v*v)*w[pc.w0+pc.rows+c];"#
        }
        OpKind::Rotary => {
            r#"
            uint h=pc.width/2u;
            uint col=i%pc.width;
            uint j=pc.w0+((i/pc.width)%pc.rows)*pc.width+col%h;
            float c=rounded(w[j]);
            float s=rounded(w[j+h]);
            float a=rounded(load_x(i)*c);
            float b=rounded(load_x(col<h ? i+h : i-h)*s);
            return col<h ? a-b : a+b;"#
        }
    };
    let (step, pair) = if dt == DType::F32 {
        (1, "")
    } else {
        (
            2,
            "float a=compute(i); float b=0.0; if(i+1u<pc.n) b=compute(i+1u);",
        )
    };
    format!(
        r#"#version 450
layout(local_size_x=128) in;
layout(set=0,binding=0) readonly buffer X {{ {word} x[]; }};
layout(set=0,binding=1) readonly buffer W {{ float w[]; }};
layout(set=0,binding=2) buffer Y {{ {word} y[]; }};
layout(push_constant,std430) uniform PC {{
    uint n; uint x0; uint w0; uint width; uint rows;
}} pc;
{GLSL_PACK16_HELPERS}
float load_x(uint i) {{ uint j=pc.x0+i; return {read}; }}
// Some drivers eliminate an immediate pack/unpack. Reconstruct normal
// values from the rounded bits so the intermediate precision survives.
float round_half(float a) {{
    uint v=packHalf2x16(vec2(a,0.0)) & 65535u;
    uint expbits=v & 31744u;
    if (expbits==0u || expbits==31744u) return unpackHalf2x16(v).x;
    return uintBitsToFloat(((v & 32768u)<<16u) | (((v & 32767u)<<13u)+0x38000000u));
}}
float rounded(float a) {{ return {round}; }}
float compute(uint i) {{ {compute} }}
void main() {{
    for(uint i=gl_GlobalInvocationID.x*{step}u;i<pc.n;i+=gl_NumWorkGroups.x*128u*{step}u) {{
        {pair}
        {write}
    }}
}}"#
    )
}

fn dispatch(
    x: &Tensor,
    w: &Tensor,
    op: OpKind,
    width: usize,
    rows: usize,
    shape: Shape,
) -> Result<Option<Tensor>> {
    let n = shape.elem_count();
    if !x.device().is_vulkan()
        || n == 0
        || x.track_op()
        || w.track_op()
        || !matches!(x.dtype(), DType::F16 | DType::BF16 | DType::F32)
        || !x.is_contiguous()
        || !w.is_contiguous()
    {
        return Ok(None);
    }
    let xs = x.storage();
    let ws = (!std::ptr::eq(x, w)).then(|| w.storage());
    let (Storage::Vulkan(a), Storage::Vulkan(b)) = (&*xs, ws.as_deref().unwrap_or(&xs)) else {
        return Ok(None);
    };
    let dev = &a.device;
    let limit = dev.limits().max_storage_buffer_range as usize;
    if !std::ptr::eq(dev.ctx(), b.device.ctx())
        || !conv_enabled(dev)
        || exec_mode() != ExecMode::Auto
        || !dev.ctx().native_ok.load(Ordering::Relaxed)
        || [(a, x), (b, w)].iter().any(|(buf, v)| {
            buf.capacity_bytes > limit
                || span(v.layout()) > buf.numel
                || !fits_u32(span(v.layout()))
        })
    {
        return Ok(None);
    }
    let key = format!("fused_{op:?}_{:?}", x.dtype());
    let k = kernel(dev, &key, 3, 20, || source(op, x.dtype()))?;
    let y = dev.alloc_kernel_output(n, x.dtype())?;
    let pc = Push::new()
        .u(n)
        .u(x.layout().start_offset())
        .u(w.layout().start_offset())
        .u(width)
        .u(rows);
    let words = if x.dtype() == DType::F32 {
        n
    } else {
        n.div_ceil(2)
    };
    let groups = words
        .div_ceil(128)
        .min(65535)
        .min(dev.limits().max_workgroup_count[0] as usize);
    run(dev, &k, &[a, b, &y], &pc.0, [groups as u32, 1, 1])?;
    Ok(Some(crate::tensor::from_storage(
        Storage::Vulkan(y),
        shape,
        crate::op::BackpropOp::none(),
        false,
    )))
}

/// SiLU(gate) * up on packed rows.
pub fn swiglu(x: &Tensor) -> Result<Option<Tensor>> {
    let d = x.dim(crate::D::Minus1)?;
    if d == 0 || !d.is_multiple_of(2) {
        return Ok(None);
    }
    let mut shape = x.dims().to_vec();
    *shape.last_mut().unwrap() = d / 2;
    dispatch(x, x, OpKind::Gate, d / 2, 1, shape.into())
}

/// NCT Snake or SnakeBeta using F32 frequency and inverse magnitude.
pub fn snake(x: &Tensor, params: &Tensor) -> Result<Option<Tensor>> {
    let (_, c, t) = x.dims3()?;
    if params.dtype() != DType::F32 || params.dims() != [2, c] {
        return Ok(None);
    }
    dispatch(x, params, OpKind::Snake, t, c, x.shape().clone())
}

/// Split-half rotary embedding with a narrowed [tokens, width] F32 table.
pub fn rotate_split(x: &Tensor, table: &Tensor) -> Result<Option<Tensor>> {
    let (_, _, t, d) = x.dims4()?;
    if !d.is_multiple_of(2) || table.dtype() != DType::F32 || table.dims() != [t, d] {
        return Ok(None);
    }
    dispatch(x, table, OpKind::Rotary, d, t, x.shape().clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fused_spirv() {
        for op in [OpKind::Gate, OpKind::Snake, OpKind::Rotary] {
            for dt in [DType::F32, DType::F16, DType::BF16] {
                assert!(!glsl_to_spirv(&source(op, dt)).unwrap().is_empty());
            }
        }
    }
}
