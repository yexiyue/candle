//! Direct 1-D cross-correlation and its transpose. A dispatch spans all groups.
//! One invocation owns a whole output word, including the tail of odd F16/BF16 tensors.
use super::{ops, shaders, VulkanStorage};
use crate::conv::{ParamsConv1D, ParamsConvTranspose1D};
use crate::{DType, Layout, Result};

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
    let (batch, channels, _) = x.dims3()?;
    let (cin, cout) = match conv {
        Conv::Forward(p) => (p.c_in, p.c_out),
        Conv::Transposed(p) => (p.c_in, p.c_out),
    };
    let Some(out) = dispatch(input, x.layout(), kernel, w.layout(), conv)? else {
        return Ok(None);
    };
    // The dispatch checked the full product and all dimensions are nonzero.
    let channels = channels / cin * cout;
    let width = out.numel / (batch * channels);
    Ok(Some(crate::tensor::from_storage(
        crate::Storage::Vulkan(out),
        (batch, channels, width),
        crate::op::BackpropOp::none(),
        false,
    )))
}

pub(super) fn dispatch(
    x: &VulkanStorage,
    xl: &Layout,
    w: &VulkanStorage,
    wl: &Layout,
    conv: Conv<'_>,
) -> Result<Option<VulkanStorage>> {
    let dev = &x.device;
    let limits = dev.limits();
    let transpose = matches!(conv, Conv::Transposed(_));
    let (batch, channels, width) = xl.shape().dims3()?;
    let (a, b, taps) = wl.shape().dims3()?;
    let (expected, cin, cout, step, pad, dilation, extra) = match conv {
        Conv::Forward(p) => (
            (p.b_size, p.l_in, p.k_size),
            p.c_in,
            p.c_out,
            p.stride,
            p.padding,
            p.dilation,
            0,
        ),
        Conv::Transposed(p) => (
            (p.b_size, p.l_in, p.k_size),
            p.c_in,
            p.c_out,
            p.stride,
            p.padding,
            p.dilation,
            p.output_padding,
        ),
    };
    if expected != (batch, width, taps)
        || [width, taps, cin, cout, step, channels].contains(&0)
        || !channels.is_multiple_of(cin)
        || !std::ptr::eq(dev.ctx(), w.device.ctx())
        || x.dtype != w.dtype
    {
        crate::bail!("invalid Vulkan conv1d parameters or operands")
    }
    let group_count = channels / cin;
    let out_channels = group_count
        .checked_mul(cout)
        .ok_or_else(|| crate::Error::Msg("Vulkan conv1d channel overflow".into()))?;
    if (a, b)
        != if transpose {
            (channels, cout)
        } else {
            (out_channels, cin)
        }
    {
        crate::bail!("Vulkan conv1d channel mismatch")
    }
    // Check geometry before calling any unchecked l_out or narrowing shader constants.
    let geometry = || {
        let padding = pad.checked_mul(2)?;
        let last_tap = (taps - 1).checked_mul(dilation)?;
        let last = if transpose {
            (width - 1)
                .checked_mul(step)?
                .checked_sub(padding)?
                .checked_add(last_tap)?
                .checked_add(extra)?
        } else {
            width
                .checked_add(padding)?
                .checked_sub(last_tap)?
                .checked_sub(1)?
                / step
        };
        Some((last.checked_add(1)?, last_tap))
    };
    let (out_width, last_tap) =
        geometry().ok_or_else(|| crate::Error::Msg("invalid Vulkan conv1d output size".into()))?;
    let dims = [batch, out_channels, out_width];
    if batch != 0
        && ops::count(&dims)
            .and_then(|n| n.checked_mul(x.dtype.size_in_bytes()))
            .is_none()
    {
        crate::bail!("Vulkan conv1d output overflow")
    }
    if shaders::exec_mode() != shaders::ExecMode::Auto
        || !ops::native(dev)
        || !ops::float(x.dtype)
        || !ops::view(dev, x, x.dtype, xl)
        || !ops::view(dev, w, x.dtype, wl)
    {
        return Ok(None);
    }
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
    let Some(n) = ops::output(limits, x.dtype, &dims) else {
        return Ok(None);
    };
    let shifted = if transpose {
        (out_width - 1).checked_add(pad)
    } else {
        (out_width - 1)
            .checked_mul(step)
            .and_then(|v| v.checked_add(last_tap))
    };
    if last_tap > u32::MAX as usize || shifted.is_none_or(|v| v > u32::MAX as usize) {
        return Ok(None);
    }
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
            cin.saturating_mul(wi)
        } else {
            cout.saturating_mul(wo)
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
    if args.iter().any(|&v| v > i32::MAX as usize) {
        return Ok(None);
    }
    let push: Vec<_> = args
        .into_iter()
        .flat_map(|v| (v as u32).to_le_bytes())
        .collect();
    let flops = (2 * n as u64)
        .saturating_mul(cin as u64)
        .saturating_mul(taps as u64);
    let audio_grid = [
        out_width.div_ceil(step).div_ceil(32) as u32,
        (cout / 32) as u32,
        step as u32,
    ];
    if dev.ctx().fast_local
        && x.dtype == DType::F32
        && group_count == 1
        && batch == 1
        && cin.is_multiple_of(8)
        && cout.is_multiple_of(32)
        && pad == 0
        && ((!transpose && step == 1) || (transpose && dilation == 1 && step <= 16))
        && ops::supports(limits, audio_grid, 64, 2 * 256 * 4, 3, push.len() as u32)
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
        let mut binds = shaders::storage_bindings(dev, &[x, w, &y])?;
        if let Some(local) = super::qgpu::mirror_of(w, true)? {
            binds[1].buffer = local.buffer;
        }
        let op = shaders::Op::Dispatch {
            kernel: &kernel,
            binds,
            push: push.into(),
            groups: audio_grid,
        };
        shaders::run_ops_with_flops(dev, &[op], flops / step as u64)?;
        return Ok(Some(y));
    }
    // Contiguous NCT codec layers. Edge layouts and other configurations
    // retain the general strided convolution.
    let fast = if !transpose
        && x.dtype == DType::F16
        && step == 1
        && pad == 0
        && xl.is_contiguous()
        && wl.is_contiguous()
    {
        if cin == 1 && cout == 1 && taps == 7 && out_width.is_multiple_of(2) {
            if out_width.is_multiple_of(4) && xl.start_offset().is_multiple_of(2) {
                Some(("depthwise7x4_f16", include_str!("depthwise4.comp"), 128, 4))
            } else {
                Some(("depthwise7_f16", include_str!("depthwise.comp"), 128, 2))
            }
        } else if taps == 1
            && group_count == 1
            && cin.is_multiple_of(4)
            && cout.is_multiple_of(4)
            && width.is_multiple_of(4)
            && xl.start_offset().is_multiple_of(4)
            && wl.start_offset().is_multiple_of(4)
        {
            Some(("pointwise4_f16", include_str!("pointwise.comp"), 64, 16))
        } else {
            None
        }
    } else {
        None
    };
    let dense = !transpose
        && group_count == 1
        && step == 1
        && xl.is_contiguous()
        && wl.is_contiguous()
        && cin >= 4
        && width >= 4
        && cout.is_multiple_of(4)
        && out_width.is_multiple_of(4);
    let (threads, lanes) = match fast {
        Some((_, _, threads, lanes)) => (threads, lanes),
        None if dense => (64, 16),
        None => (128, 4 / x.dtype.size_in_bytes()),
    };
    let grid = ops::linear_grid(limits, n, threads as usize * lanes);
    if !ops::supports(limits, grid, threads, 0, 3, push.len() as u32) {
        return Ok(None);
    }
    let k = if let Some((name, src, ..)) = fast {
        shaders::kernel(dev, name, 3, push.len() as u32, || src.to_owned())?
    } else {
        let key = format!("conv1d_{transpose}_{dense}_{:?}", x.dtype);
        shaders::kernel(dev, &key, 3, push.len() as u32, || {
            if dense {
                dense_source(x.dtype)
            } else {
                source(x.dtype, transpose)
            }
        })?
    };
    let y = dev.alloc_kernel_output(n, x.dtype)?;
    shaders::run_with_flops(dev, &k, &[x, w, &y], &push, grid, flops)?;
    Ok(Some(y))
}
