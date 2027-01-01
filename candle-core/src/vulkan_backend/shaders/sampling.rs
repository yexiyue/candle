//! Contiguous reductions and masked scaling for inference.
use super::*;
use crate::{op::BackpropOp, Storage, Tensor};

fn inference_output(input: &Tensor, storage: VulkanStorage) -> Tensor {
    crate::tensor::from_storage(
        Storage::Vulkan(storage),
        input.shape().clone(),
        BackpropOp::none(),
        false,
    )
}

const SUM_AXIS: &str = r#"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) readonly buffer X { float x[]; };
layout(set=0, binding=1) buffer Y { float y[]; };
layout(push_constant, std430) uniform Params {
    uint count; uint off; uint length; uint inner;
} p;
void main() {
    for (uint i = gl_GlobalInvocationID.x; i < p.count; i += gl_NumWorkGroups.x * 256u) {
        uint base = p.off + (i / p.inner) * p.length * p.inner + i % p.inner;
        float total = 0.0;
        for (uint j = 0u; j < p.length; ++j) {
            total += x[base + j * p.inner];
        }
        y[i] = total;
    }
}
"#;

// Parallelize across independent columns. Avoid serializing long reductions
// with few columns, and leave trailing-axis reductions to the workgroup path.
pub(super) fn sum_axis(
    src: &VulkanStorage,
    layout: &Layout,
    axis: usize,
) -> Result<Option<VulkanStorage>> {
    let dims = layout.dims();
    let length = dims[axis];
    let inner = dims[axis + 1..].iter().product::<usize>();
    let end = span(layout);
    if length > 256 || !fits_u32(end) || end > src.numel {
        return Ok(None);
    }
    let count = layout.shape().elem_count() / length;
    attempt("sum_axis_f32", || {
        let dev = &src.device;
        let k = kernel(dev, "sum_axis_f32", 2, 16, || SUM_AXIS.into())?;
        let out = dev.alloc_kernel_output(count, DType::F32)?;
        let push = Push::new()
            .u(count)
            .u(layout.start_offset())
            .u(length)
            .u(inner);
        run(dev, &k, &[src, &out], &push.0, groups_1d(dev, count))?;
        Ok(out)
    })
}

const MASKED_SCALE: &str = r#"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) readonly buffer X { float x[]; };
layout(set=0, binding=1) readonly buffer Mask { float mask[]; };
layout(set=0, binding=2) buffer Y { float y[]; };
layout(push_constant, std430) uniform Params {
    uint count; uint off; uint mask_off; uint width;
    float positive; float nonpositive;
} p;
void main() {
    for (uint i = gl_GlobalInvocationID.x; i < p.count; i += gl_NumWorkGroups.x * 256u) {
        float v = x[p.off + i];
        float scale = v > 0.0 ? p.positive : p.nonpositive;
        y[i] = mask[p.mask_off + i % p.width] > 0.0 ? v * scale : v;
    }
}
"#;

/// Scale positive and nonpositive F32 elements independently where mask > 0.
/// Accepts a contiguous equal-shape mask or one row shared across all rows.
/// Returns None for training, unsupported layouts, or unavailable kernels.
pub fn try_masked_sign_scale(
    x: &Tensor,
    mask: &Tensor,
    positive: f32,
    nonpositive: f32,
) -> Result<Option<Tensor>> {
    if x.track_op()
        || mask.track_op()
        || !x.device().same_device(mask.device())
        || mask.dtype() != DType::F32
        || !positive.is_finite()
        || !nonpositive.is_finite()
    {
        return Ok(None);
    }
    let n = x.elem_count();
    let width = mask.elem_count();
    let shared_row = mask.rank() <= x.rank()
        && x.dims().last() == Some(&width)
        && mask.dims().last() == Some(&width);
    if n == 0 || width == 0 || (x.shape() != mask.shape() && !shared_row) {
        return Ok(None);
    }
    let (Some((off, end)), Some((mo, me))) = (
        x.layout().contiguous_offsets(),
        mask.layout().contiguous_offsets(),
    ) else {
        return Ok(None);
    };
    let (xs, ms) = (x.storage(), mask.storage());
    let (Storage::Vulkan(src), Storage::Vulkan(m)) = (&*xs, &*ms) else {
        return Ok(None);
    };
    if !ready(src, n) || !fits_u32(end) || !fits_u32(me) || end > src.numel || me > m.numel {
        return Ok(None);
    }
    attempt("masked_sign_scale", || {
        let dev = &src.device;
        let k = kernel(dev, "masked_sign_scale", 3, 24, || MASKED_SCALE.into())?;
        let out = dev.alloc_kernel_output(n, DType::F32)?;
        let push = Push::new()
            .u(n)
            .u(off)
            .u(mo)
            .u(width)
            .f(positive)
            .f(nonpositive);
        run(dev, &k, &[src, m, &out], &push.0, groups_1d(dev, n))?;
        Ok(inference_output(x, out))
    })
}

// Separate bindings avoid requiring descriptor indexing. Each lane owns a
// complete packed word and rounds only once, after all FP32 additions.
fn sum_source(dtype: DType, count: usize) -> String {
    use std::fmt::Write;
    let mut source = String::from("#version 450\nlayout(local_size_x=256) in;\n");
    let mut body = String::new();
    for i in 0..count {
        writeln!(
            source,
            "layout(set=0,binding={i}) readonly buffer Input{i} {{ uint x{i}[]; }};"
        )
        .unwrap();
        writeln!(body, "total += unpackHalf2x16(x{i}[pc.offsets[{i}] + k]);").unwrap();
    }
    write!(
        source,
        r#"
layout(set=0,binding={count}) buffer OutputData {{ uint y[]; }};
layout(push_constant, std430) uniform PC {{ uint pairs; uint offsets[{count}]; }} pc;
void main() {{
    for (uint k=gl_GlobalInvocationID.x; k<pc.pairs; k+=gl_NumWorkGroups.x*256u) {{
        vec2 total = vec2(0.0);
        {body}
        y[k] = packHalf2x16(total);
    }}
}}
"#
    )
    .unwrap();
    packed_source(source, dtype)
}

/// Inference-only elementwise sum of 2–16 contiguous, pair-aligned F16 or
/// BF16 tensors. Accumulates in input order in F32, rounding once to the input
/// dtype. Returns None when stacking and reducing is required instead.
pub fn try_sum_tensors(xs: &[Tensor]) -> Result<Option<Tensor>> {
    if !(2..MAX_BINDINGS as usize).contains(&xs.len()) {
        return Ok(None);
    }
    let x = &xs[0];
    let n = x.elem_count();
    let dtype = x.dtype();
    if n == 0
        || !n.is_multiple_of(2)
        || !matches!(dtype, DType::F16 | DType::BF16)
        || !x.device().is_vulkan()
        || xs.iter().any(|t| {
            t.track_op()
                || t.dtype() != dtype
                || t.shape() != x.shape()
                || !x.device().same_device(t.device())
        })
    {
        return Ok(None);
    }
    let dev = x.device().as_vulkan_device()?;
    let bindings = (xs.len() + 1) as u32;
    if bindings > dev.max_storage_bindings() {
        return Ok(None);
    }
    let guards: Vec<_> = xs.iter().map(Tensor::storage).collect();
    let mut inputs = Vec::with_capacity(xs.len() + 1);
    let mut push = Push::new().u(n / 2);
    for (t, storage) in xs.iter().zip(&guards) {
        let Storage::Vulkan(s) = &**storage else {
            return Ok(None);
        };
        let Some(offset) = half::pairs(s, t.layout()) else {
            return Ok(None);
        };
        push = push.u(offset);
        inputs.push(s);
    }
    if !ready_size(inputs[0], n) {
        return Ok(None);
    }
    let key = format!("sum_tensors_{dtype:?}_{}", xs.len());
    attempt(&key, || {
        let k = kernel(dev, &key, bindings, push.0.len() as u32, || {
            sum_source(dtype, xs.len())
        })?;
        let out = dev.alloc_kernel_output(n, dtype)?;
        let mut buffers = inputs;
        buffers.push(&out);
        run(dev, &k, &buffers, &push.0, groups_1d(dev, n / 2))?;
        Ok(inference_output(x, out))
    })
}

#[test]
fn sampling_shaders_compile_to_spirv() {
    for dtype in [DType::BF16, DType::F16] {
        for n in [2, 16] {
            assert!(!glsl_to_spirv(&sum_source(dtype, n)).unwrap().is_empty());
        }
    }
    for source in [
        &axis_source(DType::F16),
        &axis_source(DType::BF16),
        MASKED_SCALE,
        SUM_AXIS,
        include_str!("sample50.comp"),
    ] {
        assert!(!glsl_to_spirv(source).unwrap().is_empty());
    }
}

/// One seeded draw from a single 3072-logit row. A sentinel requests the
/// reference policy at ambiguous rank boundaries.
pub fn try_sample50(x: &Tensor, temp: f32, p: f32, draw: f32) -> Result<Option<Tensor>> {
    if x.dims() != [1, 3072]
        || x.dtype() != DType::F32
        || x.track_op()
        || !x.is_contiguous()
        || x.layout().start_offset() != 0
        || !temp.is_finite()
        || temp < 0.01
        || !(0.0..1.0).contains(&p)
        || !(0.0..1.0).contains(&draw)
    {
        return Ok(None);
    }
    let xs = x.storage();
    let Storage::Vulkan(src) = &*xs else {
        return Ok(None);
    };
    let dev = &src.device;
    if !dev.ctx().cooperative || dev.limits().max_shared_memory < 32768 || !ready(src, 3072) {
        return Ok(None);
    }
    attempt("sample50", || {
        let k = kernel(dev, "sample50", 2, 12, || {
            include_str!("sample50.comp").into()
        })?;
        let out = dev.alloc_buffer(1, DType::U32)?;
        let push = Push::new().f(temp.recip()).f(p).f(draw);
        run(dev, &k, &[src, &out], &push.0, [1, 1, 1])?;
        Ok(crate::tensor::from_storage(
            Storage::Vulkan(out),
            crate::Shape::from(1),
            BackpropOp::none(),
            false,
        ))
    })
}

// Non-trailing reductions follow the CPU left fold, including rounding each
// intermediate sum back to the source precision. Two columns per invocation.
const HALF_AXIS: &str = r#"#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer X {uint x[];};
layout(set=0,binding=1) buffer Y {uint y[];};
layout(push_constant,std430) uniform PC {uint count;uint off;uint length;uint inner;} pc;
void main(){
    for(uint i=gl_GlobalInvocationID.x;i<pc.count;i+=gl_NumWorkGroups.x*256u){
        uint base=pc.off+(i/pc.inner)*pc.length*pc.inner+i%pc.inner;
        uint acc=0u;
        for(uint j=0u;j<pc.length;j++){
            acc=packHalf2x16(unpackHalf2x16(acc)+unpackHalf2x16(x[base+j*pc.inner]));
        }
        y[i]=acc;
    }
}"#;

// Some drivers truncate packHalf2x16. Each finite sum of two half values
// is a multiple of 2^-24, so subnormal results already fit exactly.
fn axis_source(dtype: DType) -> String {
    if dtype == DType::BF16 {
        return packed_source(HALF_AXIS.to_owned(), dtype);
    }
    let helper = r#"#version 450
uint half_rne(float v) {
    uint b=floatBitsToUint(v);
    uint sign=(b>>16u)&0x8000u;
    uint a=b&0x7fffffffu;
    if(a>=0x477ff000u) return sign|(a>0x7f800000u?0x7e00u:0x7c00u);
    if(a<0x38800000u) return sign|uint(abs(v)*16777216.0);
    return sign|((a+0xfffu+((a>>13u)&1u)-0x38000000u)>>13u);
}
uint pack_rne(vec2 v) { return half_rne(v.x)|(half_rne(v.y)<<16u); }"#;
    HALF_AXIS
        .replace("acc=packHalf2x16", "acc=pack_rne")
        .replace("#version 450", helper)
}

pub(super) fn sum_half_axis(
    src: &VulkanStorage,
    l: &Layout,
    axis: usize,
) -> Result<Option<VulkanStorage>> {
    let Some(off) = half::pairs(src, l) else {
        return Ok(None);
    };
    let len = l.dims()[axis];
    let inner = l.dims()[axis + 1..].iter().product::<usize>();
    if !(2..=64).contains(&len) || !inner.is_multiple_of(2) {
        return Ok(None);
    }
    let n = l.shape().elem_count() / len;
    let dev = &src.device;
    attempt("sum_half_axis", || {
        let k = kernel(dev, &format!("sum_axis_{:?}", src.dtype), 2, 16, || {
            axis_source(src.dtype)
        })?;
        let out = dev.alloc_kernel_output(n, src.dtype)?;
        let args = Push::new().u(n / 2).u(off).u(len).u(inner / 2);
        run(dev, &k, &[src, &out], &args.0, groups_1d(dev, n / 2))?;
        Ok(out)
    })
}
