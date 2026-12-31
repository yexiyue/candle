//! Direct 1-D cross-correlation and its transpose. A dispatch spans all groups.
//! One invocation owns a whole output word, including the tail of odd F16/BF16 tensors.
use super::{shaders, VulkanStorage};
use crate::conv::{ParamsConv1D, ParamsConvTranspose1D};
use crate::{DType, Layout, Result};
use std::sync::atomic::Ordering;

pub(crate) enum Conv<'a> {
    Forward(&'a ParamsConv1D),
    Transposed(&'a ParamsConvTranspose1D),
}

fn access(dtype: DType) -> (&'static str, &'static str) {
    match dtype {
        DType::F32 => ("uintBitsToFloat(buf[index])", "floatBitsToUint(a)"),
        DType::F16 => (
            "ld_f16(buf[index >> 1u], index)",
            "packHalf2x16(vec2(a, b))",
        ),
        DType::BF16 => ("ld_bf16(buf[index >> 1u], index)", "pack_bf16x2(a, b)"),
        _ => unreachable!(),
    }
}

pub(super) fn dense_source(dtype: DType) -> String {
    let read = access(dtype).0;
    let x = read.replace("buf", "x");
    let w = read.replace("buf", "w");
    let write = match dtype {
        DType::F32 => "for (uint i=0u; i<4u; ++i) y[o+i]=floatBitsToUint(v[i]);",
        DType::F16 => "y[o/2u]=packHalf2x16(v.xy); y[o/2u+1u]=packHalf2x16(v.zw);",
        DType::BF16 => "y[o/2u]=pack_bf16x2(v.x,v.y); y[o/2u+1u]=pack_bf16x2(v.z,v.w);",
        _ => unreachable!(),
    };
    let helpers = format!(
        "{}\nfloat load_x(uint index) {{return {x};}}\nfloat load_w(uint index) {{return {w};}}\nvoid store4(uint o, vec4 v) {{{write}}}",
        shaders::GLSL_PACK16_HELPERS
    );
    include_str!("dense4.comp").replace("// HELPERS", &helpers)
}

pub(super) fn source(dtype: DType, transpose: bool) -> String {
    let (read, store) = access(dtype);
    let position = if transpose {
        // Gather only taps landing on this output. No scatter atomics or zero insertion.
        "uint shifted = t + pc.pad;
         if (shifted < tap || (shifted - tap) % pc.step != 0u) continue;
         uint pos = (shifted - tap) / pc.step;"
    } else {
        "uint shifted = t * pc.step + tap;
         if (shifted < pc.pad) continue;
         uint pos = shifted - pc.pad;"
    };
    let helpers = shaders::GLSL_PACK16_HELPERS;
    let input = read.replace("buf", "x");
    let weight = read.replace("buf", "w");
    let lanes = if dtype == DType::F32 { 1 } else { 2 };
    format!(
        r#"#version 450
layout(local_size_x = 128) in;
layout(set=0, binding=0) readonly buffer X {{ uint x[]; }};
layout(set=0, binding=1) readonly buffer W {{ uint w[]; }};
layout(set=0, binding=2) buffer Y {{ uint y[]; }};
layout(push_constant, std430) uniform PC {{
    uint n; uint width; uint out_width; uint cin; uint cout; uint taps;
    uint step; uint pad; uint dilation; uint groups; uint wg;
    uint x0; uint xb; uint xc; uint xt;
    uint w0; uint wo; uint wi; uint wt;
}} pc;
{helpers}
float load_x(uint index) {{ return {input}; }}
float load_w(uint index) {{ return {weight}; }}
float sample_at(uint i) {{
    uint t = i % pc.out_width;
    uint channel = i / pc.out_width;
    uint batch_group = channel / pc.cout;
    uint group_id = batch_group % pc.groups;
    uint xi = pc.x0 + (batch_group / pc.groups) * pc.xb + group_id * pc.cin * pc.xc;
    uint wi = pc.w0 + group_id * pc.wg + (channel % pc.cout) * pc.wo;
    float acc = 0.0;
    for (uint k = 0u; k < pc.taps; ++k) {{
        uint tap = k * pc.dilation;
        {position}
        if (pos >= pc.width) continue;
        uint ix = xi + pos * pc.xt;
        uint iw = wi + k * pc.wt;
        for (uint c = 0u; c < pc.cin; ++c) {{
            acc += load_x(ix + c * pc.xc) * load_w(iw + c * pc.wi);
        }}
    }}
    return acc;
}}
void main() {{
    uint words = (pc.n + {lanes}u - 1u) / {lanes}u;
    for (uint j = gl_GlobalInvocationID.x; j < words; j += gl_NumWorkGroups.x * 128u) {{
        uint i = j * {lanes}u;
        float a = sample_at(i);
        float b = 0.0;
        if ({lanes}u == 2u && i + 1u < pc.n) b = sample_at(i + 1u);
        y[j] = {store};
    }}
}}"#
    )
}

/// Avoid splitting a depthwise convolution into hundreds of dispatches and a cat.
/// Keep the usual per-group graph whenever either input tracks gradients.
pub(crate) fn grouped(
    x: &crate::Tensor,
    w: &crate::Tensor,
    conv: Conv<'_>,
) -> Result<Option<crate::Tensor>> {
    if !x.device().is_vulkan() || x.track_op() || w.track_op() {
        return Ok(None);
    }
    let xs = x.storage();
    let ws = w.storage();
    xs.same_device(&ws, "grouped conv1d")?;
    xs.same_dtype(&ws, "grouped conv1d")?;
    let (crate::Storage::Vulkan(input), crate::Storage::Vulkan(kernel)) = (&*xs, &*ws) else {
        return Ok(None);
    };
    let (width, out_per_group, in_per_group) = match conv {
        Conv::Forward(p) => (p.l_out(), p.c_out, p.c_in),
        Conv::Transposed(p) => (p.l_out(), p.c_out, p.c_in),
    };
    let (batch, channels, _) = x.dims3()?;
    let Some(groups) = channels.checked_div(in_per_group) else {
        return Ok(None);
    };
    Ok(
        dispatch(input, x.layout(), kernel, w.layout(), conv)?.map(|out| {
            crate::tensor::from_storage(
                crate::Storage::Vulkan(out),
                (batch, groups * out_per_group, width),
                crate::op::BackpropOp::none(),
                false,
            )
        }),
    )
}

pub(super) fn dispatch(
    x: &VulkanStorage,
    xl: &Layout,
    w: &VulkanStorage,
    wl: &Layout,
    conv: Conv<'_>,
) -> Result<Option<VulkanStorage>> {
    let dev = &x.device;
    // Convolutions are compute-heavy even on discrete devices where small maps run on host.
    if shaders::exec_mode() != shaders::ExecMode::Auto
        || !dev.ctx().native_ok.load(Ordering::Relaxed)
        || !shaders::conv_enabled(dev)
        || !matches!(x.dtype, DType::F32 | DType::F16 | DType::BF16)
        || dev.limits().max_invocations < 128
    {
        return Ok(None);
    }
    let transpose = matches!(conv, Conv::Transposed(_));
    let (out_width, step, pad, dilation, cout) = match conv {
        Conv::Forward(p) => (p.l_out(), p.stride, p.padding, p.dilation, p.c_out),
        Conv::Transposed(p) => (p.l_out(), p.stride, p.padding, p.dilation, p.c_out),
    };
    let (batch, channels, width) = xl.shape().dims3()?;
    let cin = match conv {
        Conv::Forward(p) => p.c_in,
        Conv::Transposed(p) => p.c_in,
    };
    let Some(group_count) = channels.checked_div(cin) else {
        return Ok(None);
    };
    // Batch-one audio decoders repeatedly read F32 filters across PCIe.
    // Let the existing host convolution handle those maps. Keep grouped
    // kernels on GPU to avoid splitting them into per-channel host calls.
    if batch == 1
        && group_count == 1
        && x.dtype == DType::F32
        && shaders::prefer_host_conv(dev)
        && !dev.ctx().fast_local
    {
        return Ok(None);
    }
    let (a, b, taps) = wl.shape().dims3()?;
    if !channels.is_multiple_of(cin)
        || (a, b)
            != if transpose {
                (channels, cout)
            } else {
                (cout * group_count, cin)
            }
    {
        crate::bail!("Vulkan conv1d channel mismatch")
    }
    let n = batch
        .checked_mul(group_count)
        .and_then(|v| v.checked_mul(cout))
        .and_then(|v| v.checked_mul(out_width))
        .ok_or_else(|| crate::Error::Msg("Vulkan conv1d output overflow".into()))?;
    let xs = xl.stride();
    let ws = wl.stride();
    let (wo, wi) = if transpose {
        (ws[1], ws[0])
    } else {
        (ws[0], ws[1])
    };
    let args = [
        n,
        width,
        out_width,
        cin,
        cout,
        taps,
        step,
        pad,
        dilation,
        group_count,
        if group_count == 1 {
            0
        } else if transpose {
            cin * wi
        } else {
            cout * wo
        },
        xl.start_offset(),
        xs[0],
        xs[1],
        xs[2],
        wl.start_offset(),
        wo,
        wi,
        ws[2],
    ];
    let limit = dev.limits().max_storage_buffer_range as usize;
    if n == 0
        || width == 0
        || taps == 0
        || cin == 0
        || step == 0
        || args.iter().any(|&v| v > i32::MAX as usize)
        || n > limit / x.dtype.size_in_bytes()
        || x.capacity_bytes > limit
        || w.capacity_bytes > limit
        || shaders::span(xl) > x.numel
        || shaders::span(wl) > w.numel
        || (taps - 1) * dilation > u32::MAX as usize
        || (out_width - 1) * step + (taps - 1) * dilation > u32::MAX as usize
    {
        return Ok(None);
    }
    let push: Vec<_> = args
        .into_iter()
        .flat_map(|v| (v as u32).to_le_bytes())
        .collect();
    if dev.ctx().fast_local
        && x.dtype == DType::F32
        && group_count == 1
        && batch == 1
        && cin.is_multiple_of(8)
        && cout.is_multiple_of(32)
        && pad == 0
        && ((!transpose && step == 1) || (transpose && dilation == 1 && step <= 16))
        && out_width.div_ceil(step).div_ceil(32) <= dev.limits().max_workgroup_count[0] as usize
        && cout / 32 <= dev.limits().max_workgroup_count[1] as usize
    {
        let kernel = shaders::kernel(
            dev,
            if transpose {
                "audio_up_f32"
            } else {
                "audio_f32"
            },
            3,
            push.len() as u32,
            || {
                include_str!("audio.comp")
                    .replace("TRANSPOSE", if transpose { "true" } else { "false" })
            },
        )?;
        let y = dev.alloc_kernel_output(n, DType::F32)?;
        let mut binds = vec![
            super::qgpu::storage_bind(x),
            super::qgpu::storage_bind(w),
            super::qgpu::storage_bind(&y),
        ];
        if let Some(local) = super::qgpu::mirror_of(w, true) {
            binds[1].buffer = local.buffer;
        }
        let op = shaders::Op::Dispatch {
            kernel: &kernel,
            binds,
            push: push.into(),
            groups: [
                out_width.div_ceil(step).div_ceil(32) as u32,
                (cout / 32) as u32,
                step as u32,
            ],
        };
        shaders::run_ops_with_flops(
            dev,
            &[op],
            (2 * n as u64)
                .saturating_mul(cin as u64)
                .saturating_mul(taps as u64)
                / step as u64,
        )?;
        return Ok(Some(y));
    }
    // Contiguous NCT codec layers. Edge layouts and other configurations
    // retain the general strided convolution.
    if !transpose
        && x.dtype == DType::F16
        && step == 1
        && pad == 0
        && xl.is_contiguous()
        && wl.is_contiguous()
    {
        let fast = if cin == 1 && cout == 1 && taps == 7 && out_width.is_multiple_of(2) {
            if out_width.is_multiple_of(4) && xl.start_offset().is_multiple_of(2) {
                Some(("depthwise7x4_f16", include_str!("depthwise4.comp"), 512))
            } else {
                Some(("depthwise7_f16", include_str!("depthwise.comp"), 256))
            }
        } else if taps == 1
            && group_count == 1
            && cin.is_multiple_of(4)
            && cout.is_multiple_of(4)
            && width.is_multiple_of(4)
            && xl.start_offset().is_multiple_of(4)
            && wl.start_offset().is_multiple_of(4)
        {
            Some(("pointwise4_f16", include_str!("pointwise.comp"), 1024))
        } else {
            None
        };
        if let Some((name, src, tile)) = fast {
            let kernel = shaders::kernel(dev, name, 3, push.len() as u32, || src.to_owned())?;
            let y = dev.alloc_kernel_output(n, x.dtype)?;
            let groups = n
                .div_ceil(tile)
                .min(dev.limits().max_workgroup_count[0] as usize);
            shaders::run_with_flops(
                dev,
                &kernel,
                &[x, w, &y],
                &push,
                [groups as u32, 1, 1],
                2 * n as u64 * cin as u64 * taps as u64,
            )?;
            return Ok(Some(y));
        }
    }
    let dense = !transpose
        && group_count == 1
        && step == 1
        && xl.is_contiguous()
        && wl.is_contiguous()
        && cin >= 4
        && width >= 4
        && cout.is_multiple_of(4)
        && out_width.is_multiple_of(4);
    let key = format!("conv1d_{transpose}_{dense}_{:?}", x.dtype);
    let k = shaders::kernel(dev, &key, 3, push.len() as u32, || {
        if dense {
            dense_source(x.dtype)
        } else {
            source(x.dtype, transpose)
        }
    })?;
    let y = dev.alloc_kernel_output(n, x.dtype)?;
    let lanes = 4 / x.dtype.size_in_bytes();
    let tile = if dense { 64 * 16 } else { 128 * lanes };
    let groups = n
        .div_ceil(tile)
        .min(dev.limits().max_workgroup_count[0] as usize);
    let flops = (2 * n as u64)
        .saturating_mul(cin as u64)
        .saturating_mul(taps as u64);
    shaders::run_with_flops(dev, &k, &[x, w, &y], &push, [groups as u32, 1, 1], flops)?;
    Ok(Some(y))
}
