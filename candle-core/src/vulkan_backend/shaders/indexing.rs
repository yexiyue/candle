//! Device-side greedy decoding and checked row selection.
use super::*;

/// Inference-only last-axis top-1 for contiguous F32 rows. Returns U32
/// indices and the original F32 values at those indices, without a host read.
/// Ties and NaNs follow the same rules as the native argmax kernel.
pub fn try_top1(x: &crate::Tensor) -> Result<Option<(crate::Tensor, crate::Tensor)>> {
    if x.track_op() || x.dtype() != DType::F32 {
        return Ok(None);
    }
    let storage = x.storage();
    let crate::Storage::Vulkan(src) = &*storage else {
        return Ok(None);
    };
    let Some((rows, cols, off)) = rows_of(src, x.layout()) else {
        return Ok(None);
    };
    let dev = &src.device;
    if span(x.layout()) > src.numel
        || src.capacity_bytes as u64 > dev.limits().max_storage_buffer_range
    {
        return Ok(None);
    }
    attempt("top1_f32", || {
        let kernel = kernel(dev, "top1_f32", 3, 12, top1_source)?;
        let mut ids = dev.alloc_buffer(rows, DType::U32)?;
        let values = dev.alloc_buffer(rows, DType::F32)?;
        let push = Push::new().u(rows).u(cols).u(off);
        run(
            dev,
            &kernel,
            &[src, &ids, &values],
            &push.0,
            [
                rows.min(dev.limits().max_workgroup_count[0] as usize) as u32,
                1,
                1,
            ],
        )?;
        ids.index_bound = std::num::NonZeroU32::new(cols as u32);
        let shape = crate::Shape::from(&x.dims()[..x.rank() - 1]);
        let wrap = |s| {
            crate::tensor::from_storage(
                crate::Storage::Vulkan(s),
                shape.clone(),
                crate::op::BackpropOp::none(),
                false,
            )
        };
        Ok((wrap(ids), wrap(values)))
    })
}

pub(super) fn top1_source() -> String {
    include_str!("argmax.comp").replace(
        "#version 450",
        "#version 450\n#define WITH_VALUES\n#define INFINITY_BITS 0x7f800000u",
    )
}

pub(super) fn argmax(
    src: &VulkanStorage,
    l: &Layout,
    dims: &[usize],
) -> Result<Option<VulkanStorage>> {
    let Some((&cols, outer)) = l.dims().split_last() else {
        return Ok(None);
    };
    let Some((off, end)) = l.contiguous_offsets() else {
        return Ok(None);
    };
    let dev = &src.device;
    let n = end - off;
    if dims != [outer.len()]
        || n == 0
        || end > src.numel
        || !fits_u32(end)
        || !ready_size(src, n)
        || src.capacity_bytes as u64 > dev.limits().max_storage_buffer_range
    {
        return Ok(None);
    }
    let (key, defines) = match src.dtype {
        DType::F32 => ("argmax_f32", "#define INFINITY_BITS 0x7f800000u"),
        DType::F16 => (
            "argmax_f16",
            "#define PACKED\n#define INFINITY_BITS 0x7c000000u",
        ),
        DType::BF16 => (
            "argmax_bf16",
            "#define PACKED\n#define INFINITY_BITS 0x7f800000u",
        ),
        _ => return Ok(None),
    };
    let rows = n / cols;
    attempt(key, || {
        let k = kernel(dev, key, 2, 12, || {
            include_str!("argmax.comp").replace("#version 450", &format!("#version 450\n{defines}"))
        })?;
        let mut out = dev.alloc_buffer(rows, DType::U32)?;
        let push = Push::new().u(rows).u(cols).u(off);
        let groups = rows.min(dev.limits().max_workgroup_count[0] as usize);
        run(dev, &k, &[src, &out], &push.0, [groups as u32, 1, 1])?;
        out.index_bound = std::num::NonZeroU32::new(cols as u32);
        Ok(out)
    })
}

pub(crate) fn index_select(
    src: &VulkanStorage,
    ids: &VulkanStorage,
    l: &Layout,
    il: &Layout,
    dim: usize,
) -> Result<Option<VulkanStorage>> {
    let ([rows, tail @ ..], &[count]) = (l.dims(), il.dims()) else {
        return Ok(None);
    };
    let dev = &src.device;
    if dim != 0
        || !l.is_contiguous()
        || !std::ptr::eq(dev.ctx(), ids.device.ctx())
        || !matches!(src.dtype, DType::F16 | DType::BF16 | DType::F32)
        || span(l) > src.numel
        || span(il) > ids.numel
    {
        return Ok(None);
    }
    let width = tail.iter().product::<usize>();
    let Some(n) = width.checked_mul(count) else {
        return Ok(None);
    };
    if n == 0 || *rows == 0 {
        return Ok(None);
    }
    // Only skip validation if every possible index fits this particular table.
    // Ordinary user indices, including the padding sentinel, stay checked.
    let proven =
        ids.dtype == DType::U32 && ids.index_bound.is_some_and(|b| b.get() as usize <= *rows);
    let lanes = 4 / src.dtype.size_in_bytes();
    let limit = dev.limits().max_storage_buffer_range as usize;
    if !proven {
        // A snapshot of a large vocabulary can cost far more than the
        // inference step. Read only the selected rows after synchronization.
        return match ids.dtype {
            DType::U32 => checked_rows(src, l, ids.as_slice::<u32>()?, il, n),
            DType::I64 => checked_rows(src, l, ids.as_slice::<i64>()?, il, n),
            DType::U8 => checked_rows(src, l, ids.as_slice::<u8>()?, il, n),
            _ => return Ok(None),
        }
        .map(Some);
    }
    if !ready_size(src, n)
        || !width.is_multiple_of(lanes)
        || !l.start_offset().is_multiple_of(lanes)
        || !fits_u32(span(l))
        || !fits_u32(span(il))
        || src.capacity_bytes > limit
        || ids.capacity_bytes > limit
        || n > limit / src.dtype.size_in_bytes()
    {
        return Ok(None);
    }
    let words = n / lanes;
    let push = Push::new()
        .u(words)
        .u(width / lanes)
        .u(l.start_offset() / lanes)
        .u(il.start_offset())
        .u(il.stride()[0]);
    let k = kernel(dev, "index_rows", 3, 20, || {
        include_str!("index_rows.comp").to_owned()
    })?;
    let out = dev.alloc_buffer(n, src.dtype)?;
    run(dev, &k, &[src, ids, &out], &push.0, groups_1d(dev, words))?;
    Ok(Some(out))
}

fn checked_rows<I: crate::IntDType>(
    src: &VulkanStorage,
    l: &Layout,
    ids: &[I],
    il: &Layout,
    n: usize,
) -> Result<VulkanStorage> {
    src.ensure_host_visible_res()?;
    let size = l.dims()[0];
    let bytes = src.dtype.size_in_bytes();
    let table = &src.as_bytes_raw()[l.start_offset() * bytes..];
    let row_bytes = n / il.dims()[0] * bytes;
    let mut out = src.device.alloc_buffer(n, src.dtype)?;
    for (i, dst) in out.as_bytes_mut()?.chunks_exact_mut(row_bytes).enumerate() {
        let id = ids[il.start_offset() + i * il.stride()[0]];
        if id == I::max_value() {
            dst.fill(0);
            continue;
        }
        let index = id.as_usize();
        if index >= size {
            return Err(Error::InvalidIndex {
                index,
                size,
                op: "index-select",
            }
            .bt());
        }
        let start = index * row_bytes;
        dst.copy_from_slice(&table[start..start + row_bytes]);
    }
    Ok(out)
}
