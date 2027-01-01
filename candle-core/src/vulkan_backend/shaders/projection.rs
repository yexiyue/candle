//! Register-tiled F16 matrix products for short transformer sequences.
use super::super::{ops, qgpu};
use super::*;
use crate::{Storage, Tensor};

static PRODUCTS: AtomicUsize = AtomicUsize::new(0);
static FUSED: AtomicUsize = AtomicUsize::new(0);

/// Process-wide dispatch counts for the short dot product and fused SwiGLU projection.
pub fn projection_count() -> (usize, usize) {
    (
        PRODUCTS.load(Ordering::Relaxed),
        FUSED.load(Ordering::Relaxed),
    )
}

fn source(fused: bool, small: bool) -> String {
    // Generate constant register indices. Dynamically indexed private arrays
    // can spill to memory in the inner loop.
    let mut declare = String::new();
    let mut load = String::new();
    let mut save = String::new();
    let mut store = String::new();
    let (ty, buffer, extra, terms, epilogue) = if fused {
        ("vec4","layout(set=0,binding=3) readonly buffer U { uvec2 up[]; };",
        "vec4 c=unpack4(up[(pc.u0+wi)/4u]); vec4 d=unpack4(up[(pc.u0+wi+pc.k)/4u]);",
        ",dot(t,c),dot(t,d)",
        // Match the unfused half-precision projection, SiLU and multiply boundaries.
        "vec2 gate=rounded(v.xy); vec2 result=rounded(gate/(vec2(1.)+exp(-gate)))*rounded(v.zw);")
    } else {
        ("vec2", "", "", "", "vec2 result=v;")
    };
    for r in 0..6 {
        declare += &format!("{ty} s{r}={ty}(0.);\n");
        load+=&format!("{{ vec4 t=unpack4(x[(pc.x0+min(row+{r}u,pc.m-1u)*pc.k+j)/4u]); s{r}+={ty}(dot(t,a),dot(t,b){terms}); }}\n");
        save += &format!("partial[off+{}u]=s{r};\n", r * 32);
        store += &format!("store_pair(row+{r}u,col,off+{}u);\n", r * 32);
    }
    include_str!("projection.comp")
        .replace("EXTRA_BUFFER", buffer)
        .replace("EXTRA_WEIGHTS", extra)
        .replace("SUM", ty)
        .replace("EPILOGUE", epilogue)
        .replace("ROW", if small { "0u" } else { "(team%4u)*6u" })
        .replace("COL", if small { "team*2u" } else { "team/4u*2u" })
        .replace("DECLARE", &declare)
        .replace("ACCUMULATE", &load)
        .replace("SAVE", &save)
        .replace("STORE", &store)
}

/// W and U are contiguous `[n,k]` weights, X is flattened to `[m,k]`.
pub(crate) fn project(
    x: (&VulkanStorage, usize),
    w: (&VulkanStorage, usize),
    up: Option<(&VulkanStorage, usize)>,
    (m, n, k): (usize, usize, usize),
) -> Result<Option<VulkanStorage>> {
    let dev = &x.0.device;
    let small = matches!(m, 5 | 6);
    let fused = up.is_some();
    let groups = n / if small { 16 } else { 4 };
    let limits = dev.limits();
    let Some(count) = ops::output(limits, DType::F16, &[m, n]) else {
        return Ok(None);
    };
    let bindings = if fused { 4 } else { 3 };
    let grid = [groups as u32, 1, 1];
    let shared = 6 * 32 * if fused { 16 } else { 8 };
    let valid = |(buf, off): (&VulkanStorage, usize), rows: usize| {
        off.is_multiple_of(4)
            && rows
                .checked_mul(k)
                .and_then(|v| off.checked_add(v))
                .is_some_and(|end| ops::input(dev, buf, DType::F16, end))
    };
    if !(small || (19..=24).contains(&m))
        || k < 512
        || !k.is_multiple_of(16)
        || !n.is_multiple_of(16)
        || !ops::supports(limits, grid, 32, shared, bindings, 24)
        || exec_mode() != ExecMode::Auto
        || !qgpu::enabled(dev)
        || !qgpu::unified(dev.ctx())
        || !valid(x, m)
        || !valid(w, n)
        || up.is_some_and(|u| !valid(u, n))
    {
        return Ok(None);
    }
    let key = match (fused, small) {
        (true, true) => "swiglu6",
        (true, false) => "swiglu24",
        (false, true) => "dot6",
        (false, false) => "dot24",
    };
    let kernel = kernel(dev, key, bindings, 24, || source(fused, small))?;
    let push = Push::new()
        .u(m)
        .u(n)
        .u(k)
        .u(x.1)
        .u(w.1)
        .u(up.map_or(0, |u| u.1));
    let mut out = dev.alloc_buffer(count, DType::F16)?;
    super::super::tuning::prepare_output(&mut out)?;
    let flops = 2 * count as u64 * k as u64;
    if let Some((u, _)) = up {
        run_with_flops(dev, &kernel, &[x.0, w.0, &out, u], &push.0, grid, 2 * flops)?;
        FUSED.fetch_add(1, Ordering::Relaxed);
    } else {
        run_with_flops(dev, &kernel, &[x.0, w.0, &out], &push.0, grid, flops)?;
        PRODUCTS.fetch_add(1, Ordering::Relaxed);
    }
    Ok(Some(out))
}

/// Inference-only SiLU(X gateᵀ) * (X upᵀ). Both weights are `[out, in]`.
/// Returns None for unsupported shapes, layouts, devices or gradient tracking.
pub fn try_swiglu_projection(x: &Tensor, gate: &Tensor, up: &Tensor) -> Result<Option<Tensor>> {
    if !x.device().is_vulkan()
        || [x, gate, up].iter().any(|v| {
            v.track_op()
                || ops::count(v.dims()).is_none()
                || !v.is_contiguous()
                || v.dtype() != DType::F16
        })
        || gate.dims() != up.dims()
        || gate.rank() != 2
    {
        return Ok(None);
    }
    let (n, k) = gate.dims2()?;
    if k == 0 || x.dims().last() != Some(&k) {
        return Ok(None);
    }
    let a = x.storage();
    let b = gate.storage();
    let c = up.storage();
    let (Storage::Vulkan(xs), Storage::Vulkan(ws), Storage::Vulkan(us)) = (&*a, &*b, &*c) else {
        return Ok(None);
    };
    let out = project(
        (xs, x.layout().start_offset()),
        (ws, gate.layout().start_offset()),
        Some((us, up.layout().start_offset())),
        (x.elem_count() / k, n, k),
    )?;
    Ok(out.map(|o| {
        let mut shape = x.dims().to_vec();
        shape[x.rank() - 1] = n;
        crate::tensor::from_storage(
            Storage::Vulkan(o),
            shape,
            crate::op::BackpropOp::none(),
            false,
        )
    }))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_projections_compile() {
        for fused in [true, false] {
            for small in [true, false] {
                assert!(!glsl_to_spirv(&source(fused, small)).unwrap().is_empty());
            }
        }
    }
}
