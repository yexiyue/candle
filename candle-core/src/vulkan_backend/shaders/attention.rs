//! Single-dispatch grouped-query attention for short speech sequences.
//! A workgroup owns one query row. Keys and values stay in their original
//! strided layouts, including cache views with fewer heads than the query.
use super::*;

static PACKED_DISPATCHES: AtomicUsize = AtomicUsize::new(0);
static F32_DISPATCHES: AtomicUsize = AtomicUsize::new(0);

/// Process-wide counts of successfully recorded fused (F16 or BF16, F32) attention dispatches.
pub fn sdpa_count() -> (usize, usize) {
    (
        PACKED_DISPATCHES.load(Ordering::Relaxed),
        F32_DISPATCHES.load(Ordering::Relaxed),
    )
}

fn source(dtype: DType, mask: Option<DType>, one_key: bool) -> String {
    let (word, load, store) = match dtype {
        DType::F16 => (
            "uint",
            "unpackHalf2x16(buf[i / 2u])",
            "out_data[i / 2u] = packHalf2x16(result);",
        ),
        DType::BF16 => (
            "uint",
            "vec2(ld_bf16(buf[i/2u],i),ld_bf16(buf[i/2u],i+1u))",
            "out_data[i / 2u] = pack_bf16x2(result.x,result.y);",
        ),
        DType::F32 => (
            "float",
            "vec2(buf[i], buf[i + 1u])",
            "out_data[i] = result.x; out_data[i + 1u] = result.y;",
        ),
        _ => unreachable!(),
    };
    let (buffer, strides, add) = if let Some(dt) = mask {
        let (ty, read) = match dt {
            DType::F32 => ("float", "bias[i]"),
            DType::F16 => ("uint", "unpackHalf2x16(bias[i/2u])[i%2u]"),
            DType::BF16 => (
                "uint",
                "uintBitsToFloat((bias[i/2u] >> (16u*(i%2u))) << 16u)",
            ),
            _ => unreachable!(),
        };
        (
            format!("layout(set=0,binding=4) readonly buffer M {{ {ty} bias[]; }};"),
            "uint m0; uint mb; uint mh; uint mt; uint mk;",
            format!(
                r#"for(uint j=lane;j<n;j+=64u){{
            uint i=pc.m0+batch*pc.mb+h*pc.mh+t*pc.mt+j*pc.mk;
            scores[j]+={read};
         }}"#
            ),
        )
    } else {
        (String::new(), "", String::new())
    };
    let define = if one_key {
        "#define ONE_KEY_PER_LANE"
    } else {
        ""
    };
    include_str!("attention.comp")
        .replacen("#version 450", &format!("#version 450\n{define}"), 1)
        .replace("MASK_BUFFER", &format!("{buffer}\n{GLSL_PACK16_HELPERS}"))
        .replace("MASK_STRIDES", strides)
        .replace("MASK_ADD", &add)
        .replace("WORD", word)
        .replace("READ_Q", &load.replace("buf", "queries"))
        .replace("READ_K", &load.replace("buf", "keys"))
        .replace("READ_V", &load.replace("buf", "values"))
        .replace("STORE_PAIR", store)
}

impl VulkanStorage {
    /// Fused SDPA with a right-aligned optional causal mask. Requires F16, BF16 or
    /// F32 inputs with an even, contiguous head width up to 128, at most 256
    /// keys, and aligned row starts. Accumulation and softmax use F32.
    pub fn sdpa(
        &self,
        ql: &Layout,
        key: (&Self, &Layout),
        value: (&Self, &Layout),
        mask: Option<(&Self, &Layout)>,
        causal: bool,
        scale: f32,
    ) -> Result<Self> {
        let (k, kl) = key;
        let (v, vl) = value;
        let (b, heads, tokens, width) = ql.shape().dims4()?;
        let (kb, kv_heads, len, kd) = kl.shape().dims4()?;
        let dev = &self.device;
        if b == 0
            || heads == 0
            || kv_heads == 0
            || tokens == 0
            || len == 0
            || kb != b
            || width != kd
            || kl.dims() != vl.dims()
            || !heads.is_multiple_of(kv_heads)
            || (causal && tokens > len)
            || !scale.is_finite()
        {
            crate::bail!("invalid Vulkan SDPA dimensions or scale")
        }
        if !matches!(self.dtype, DType::F16 | DType::BF16 | DType::F32)
            || width == 0
            || width > 128
            || !width.is_multiple_of(2)
            || len > 256
            || exec_mode() == ExecMode::Host
            || !conv_enabled(dev)
            || !dev.ctx().native_ok.load(Ordering::Relaxed)
        {
            crate::bail!("unsupported Vulkan SDPA input or execution mode")
        }
        let limit = dev.limits().max_storage_buffer_range as usize;
        let mut push = Push::new()
            .u(heads)
            .u(tokens)
            .u(width)
            .u(len)
            .u(heads / kv_heads)
            .u(causal as usize)
            .f(scale);
        for (buf, l) in [(self, ql), key, value] {
            let strides = l.stride();
            if !std::ptr::eq(buf.device.ctx(), dev.ctx())
                || buf.dtype != self.dtype
                || strides[3] != 1
                || buf.capacity_bytes > limit
                || span(l) > buf.numel
                || !fits_u32(span(l))
                || !fits_u32(l.start_offset())
                || strides.iter().any(|&s| !fits_u32(s))
                || (self.dtype != DType::F32
                    && (!l.start_offset().is_multiple_of(2)
                        || strides[..3]
                            .iter()
                            .zip(l.dims())
                            .any(|(&s, &n)| n > 1 && !s.is_multiple_of(2))))
            {
                crate::bail!("unsupported Vulkan SDPA storage or layout")
            }
            push = push.u(l.start_offset()).arr(&strides[..3], 3);
        }
        let count = ql
            .dims()
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .filter(|&n| n <= limit / self.dtype.size_in_bytes() && fits_u32(n))
            .ok_or_else(|| Error::Msg("Vulkan SDPA output too large".into()))?;
        let rows = count / width;
        let groups = grid_2d(dev, rows);
        if (groups[0] as usize * groups[1] as usize) < rows {
            crate::bail!("Vulkan SDPA dispatch too large")
        }
        push = push.u(rows);
        let mask_dtype = mask.map(|(m, _)| m.dtype);
        if let Some((m, l)) = mask {
            if !matches!(m.dtype, DType::F16 | DType::BF16 | DType::F32)
                || !std::ptr::eq(dev.ctx(), m.device.ctx())
                || dev.limits().max_storage_bindings < 5
                || l.dims() != [b, heads, tokens, len]
                || m.capacity_bytes > limit
                || span(l) > m.numel
                || !fits_u32(span(l))
                || l.stride().iter().any(|&s| !fits_u32(s))
            {
                crate::bail!("invalid Vulkan SDPA additive mask")
            }
            push = push.u(l.start_offset()).arr(l.stride(), 4);
        }
        let one_key = width == 128 && (17..=64).contains(&len) && !causal && tokens > 1;
        let key = format!("sdpa_{:?}_{mask_dtype:?}_{one_key}", self.dtype);
        let kernel = kernel(
            dev,
            &key,
            if mask.is_some() { 5 } else { 4 },
            push.0.len() as u32,
            || source(self.dtype, mask_dtype, one_key),
        )?;
        let out = dev.alloc_kernel_output(count, self.dtype)?;
        let buffers = [self, k, v, &out, mask.map_or(self, |m| m.0)];
        run_with_flops(
            dev,
            &kernel,
            &buffers[..if mask.is_some() { 5 } else { 4 }],
            &push.0,
            groups,
            4 * count as u64 * len as u64,
        )?;
        let counter = if self.dtype != DType::F32 {
            &PACKED_DISPATCHES
        } else {
            &F32_DISPATCHES
        };
        counter.fetch_add(1, Ordering::Relaxed);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sdpa_compiles() {
        for dt in [DType::F16, DType::BF16, DType::F32] {
            for mask in [None, Some(DType::F32), Some(DType::F16), Some(DType::BF16)] {
                for one_key in [false, true] {
                    assert!(!glsl_to_spirv(&source(dt, mask, one_key))
                        .unwrap()
                        .is_empty());
                }
            }
        }
    }
}
