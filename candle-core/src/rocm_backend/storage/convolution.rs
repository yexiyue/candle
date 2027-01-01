// Adapted for the Candle TTS fork from Qntology 70bb874. See rocm/NOTICE.
use super::*;

impl RocmStorage {
    pub(super) fn conv1d_impl(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        let Some(sfx) = dtype_suffix(self.dtype) else {
            return self.unsupported("conv1d", l);
        };
        if !is_float(self.dtype) || self.dtype != kernel.dtype {
            return self.unsupported("conv1d", l);
        }
        let ty = match self.dtype {
            DType::F32 => GemmType::F32,
            DType::F64 => GemmType::F64,
            DType::F16 => GemmType::F16,
            DType::BF16 => GemmType::BF16,
            _ => {
                return self.unsupported("conv1d", l);
            }
        };
        let l_out = params.l_out();
        let out_elems = params.b_size * params.c_out * l_out;
        if out_elems == 0 {
            let out = self.device.alloc(0)?;
            return Ok(Self::new(out, self.dtype, self.device.clone()));
        }
        let Ok(im2col_fn) = self
            .device
            .get_func(Module::Nn, &format!("im2col_1d_{sfx}"))
        else {
            return self.unsupported("conv1d", l);
        };
        let src_owned;
        let src = if l.is_contiguous() && l.start_offset() == 0 {
            self
        } else {
            src_owned = self.contiguous_copy(l)?;
            &src_owned
        };
        let ker_owned;
        let ker = if kernel_l.is_contiguous() && kernel_l.start_offset() == 0 {
            kernel
        } else {
            ker_owned = kernel.contiguous_copy(kernel_l)?;
            &ker_owned
        };
        let esz = self.esz();
        let ck = params.c_in * params.k_size;
        let col_elems = params.b_size * ck * l_out;
        let col = self.device.alloc(col_elems * esz)?;
        let block = 256u32;
        let mut args = LaunchArgs::new();
        args.ptr(src.buf.as_ptr())
            .ptr(col.as_ptr())
            .usize(params.b_size)
            .usize(params.c_in)
            .usize(params.l_in)
            .usize(params.k_size)
            .usize(l_out)
            .usize(params.padding)
            .usize(params.stride)
            .usize(params.dilation);
        self.device.launch(
            im2col_fn,
            (grid_1d(col_elems, block), 1, 1),
            (block, 1, 1),
            0,
            &mut args,
        )?;

        // Out[b, c_out, l_out] = W[c_out, c_in*k] @ Col[b, c_in*k, l_out]
        // Column-major: C(l_out, c_out) = A(l_out, ck) * B(ck, c_out)
        let out_buf = self.device.alloc(out_elems * esz)?;
        let call = GemmCall {
            ty,
            transa: false,
            transb: false,
            m: l_out,
            n: params.c_out,
            k: ck,
            a: col.as_void_ptr(),
            lda: l_out,
            stride_a: (ck * l_out) as i64,
            b: ker.buf.as_void_ptr(),
            ldb: ck,
            stride_b: 0,
            c: out_buf.as_void_ptr(),
            ldc: l_out,
            stride_c: (params.c_out * l_out) as i64,
            batch: params.b_size,
            batched: params.b_size > 1,
        };
        match self.device.gemm(&call)? {
            GemmOutcome::Done => Ok(Self::new(out_buf, self.dtype, self.device.clone())),
            GemmOutcome::NoKernel(_) => {
                // Retry via F32 GEMM if half GEMM unsupported
                if matches!(self.dtype, DType::F16 | DType::BF16) {
                    let col32 = Self::new(col, self.dtype, self.device.clone())
                        .to_dtype(&Layout::contiguous((col_elems,)), DType::F32)?;
                    let ker32 =
                        ker.to_dtype(&Layout::contiguous((params.c_out * ck,)), DType::F32)?;
                    let out32 = self.device.alloc(out_elems * 4)?;
                    let call32 = GemmCall {
                        ty: GemmType::F32,
                        a: col32.buf.as_void_ptr(),
                        b: ker32.buf.as_void_ptr(),
                        c: out32.as_void_ptr(),
                        ..call
                    };
                    if let GemmOutcome::Done = self.device.gemm(&call32)? {
                        return Self::new(out32, DType::F32, self.device.clone())
                            .to_dtype(&Layout::contiguous((out_elems,)), self.dtype);
                    }
                }
                self.unsupported("conv1d", l)
            }
        }
    }

    pub(super) fn conv_transpose1d_impl(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        let Some(sfx) = dtype_suffix(self.dtype) else {
            return self.unsupported("conv_transpose1d", l);
        };
        if !is_float(self.dtype) || self.dtype != kernel.dtype {
            return self.unsupported("conv_transpose1d", l);
        }
        let ty = match self.dtype {
            DType::F32 => GemmType::F32,
            DType::F64 => GemmType::F64,
            DType::F16 => GemmType::F16,
            DType::BF16 => GemmType::BF16,
            _ => {
                return self.unsupported("conv_transpose1d", l);
            }
        };
        let l_out = params.l_out();
        let out_elems = params.b_size * params.c_out * l_out;
        if out_elems == 0 {
            let out = self.device.alloc(0)?;
            return Ok(Self::new(out, self.dtype, self.device.clone()));
        }
        let Ok(col2im_fn) = self
            .device
            .get_func(Module::Nn, &format!("col2im_1d_{sfx}"))
        else {
            return self.unsupported("conv_transpose1d", l);
        };
        let src_owned;
        let src = if l.is_contiguous() && l.start_offset() == 0 {
            self
        } else {
            src_owned = self.contiguous_copy(l)?;
            &src_owned
        };
        let ker_owned;
        let ker = if kernel_l.is_contiguous() && kernel_l.start_offset() == 0 {
            kernel
        } else {
            ker_owned = kernel.contiguous_copy(kernel_l)?;
            &ker_owned
        };
        let esz = self.esz();
        let ck_out = params.c_out * params.k_size;
        let col_elems = params.b_size * ck_out * params.l_in;
        let col = self.device.alloc(col_elems * esz)?;
        // Col[b, c_out*k, l_in] = W^T[c_out*k, c_in] @ X[b, c_in, l_in]
        // Column-major: C(l_in, ck_out) = A(l_in, c_in) * B^T(c_in, ck_out)
        let call = GemmCall {
            ty,
            transa: false,
            transb: true,
            m: params.l_in,
            n: ck_out,
            k: params.c_in,
            a: src.buf.as_void_ptr(),
            lda: params.l_in,
            stride_a: (params.c_in * params.l_in) as i64,
            b: ker.buf.as_void_ptr(),
            ldb: ck_out,
            stride_b: 0,
            c: col.as_void_ptr(),
            ldc: params.l_in,
            stride_c: (ck_out * params.l_in) as i64,
            batch: params.b_size,
            batched: params.b_size > 1,
        };
        let col_ready = match self.device.gemm(&call)? {
            GemmOutcome::Done => col,
            GemmOutcome::NoKernel(_) => {
                if matches!(self.dtype, DType::F16 | DType::BF16) {
                    let src32 = src.to_dtype(
                        &Layout::contiguous((params.b_size * params.c_in * params.l_in,)),
                        DType::F32,
                    )?;
                    let ker32 =
                        ker.to_dtype(&Layout::contiguous((params.c_in * ck_out,)), DType::F32)?;
                    let col32 = self.device.alloc(col_elems * 4)?;
                    let call32 = GemmCall {
                        ty: GemmType::F32,
                        a: src32.buf.as_void_ptr(),
                        b: ker32.buf.as_void_ptr(),
                        c: col32.as_void_ptr(),
                        ..call
                    };
                    if let GemmOutcome::Done = self.device.gemm(&call32)? {
                        Self::new(col32, DType::F32, self.device.clone())
                            .to_dtype(&Layout::contiguous((col_elems,)), self.dtype)?
                            .buf
                            .take()
                    } else {
                        return self.unsupported("conv_transpose1d", l);
                    }
                } else {
                    return self.unsupported("conv_transpose1d", l);
                }
            }
        };
        let out_buf = self.device.alloc(out_elems * esz)?;
        let block = 256u32;
        let mut args = LaunchArgs::new();
        args.ptr(col_ready.as_ptr())
            .ptr(out_buf.as_ptr())
            .usize(params.b_size)
            .usize(params.c_out)
            .usize(params.l_in)
            .usize(params.k_size)
            .usize(l_out)
            .usize(params.padding)
            .usize(params.stride)
            .usize(params.dilation);
        self.device.launch(
            col2im_fn,
            (grid_1d(out_elems, block), 1, 1),
            (block, 1, 1),
            0,
            &mut args,
        )?;
        Ok(Self::new(out_buf, self.dtype, self.device.clone()))
    }

    pub(super) fn conv2d_impl(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        let Some(sfx) = dtype_suffix(self.dtype) else {
            return self.unsupported("conv2d", l);
        };
        if !is_float(self.dtype) || self.dtype != kernel.dtype {
            return self.unsupported("conv2d", l);
        }
        let ty = match self.dtype {
            DType::F32 => GemmType::F32,
            DType::F64 => GemmType::F64,
            DType::F16 => GemmType::F16,
            DType::BF16 => GemmType::BF16,
            _ => {
                return self.unsupported("conv2d", l);
            }
        };
        let (b, c_in, i_h, i_w) = (params.b_size, params.c_in, params.i_h, params.i_w);
        let (c_out, k_h, k_w) = (params.c_out, params.k_h, params.k_w);
        let o_h = params.out_h();
        let o_w = params.out_w();
        let hw_out = o_h * o_w;
        let out_elems = b * c_out * hw_out;
        let esz = self.esz();
        if out_elems == 0 {
            let out = self.device.alloc(0)?;
            return Ok(Self::new(out, self.dtype, self.device.clone()));
        }

        let src_owned;
        let src = if l.is_contiguous() && l.start_offset() == 0 {
            self
        } else {
            src_owned = self.contiguous_copy(l)?;
            &src_owned
        };
        let k_owned;
        let w = if kernel_l.is_contiguous() && kernel_l.start_offset() == 0 {
            kernel
        } else {
            k_owned = kernel.contiguous_copy(kernel_l)?;
            &k_owned
        };

        let col_rows = c_in * k_h * k_w;
        if col_rows == 0 {
            let out = self.device.alloc_zeros(out_elems * esz)?;
            return Ok(Self::new(out, self.dtype, self.device.clone()));
        }

        // 1x1 stride-1 pad-0 conv: `src` [b, c_in, hw_out] is already the im2col matrix.
        if k_h == 1 && k_w == 1 && params.padding == 0 && params.stride == 1 {
            let w_l = Layout::new((b, c_out, c_in).into(), vec![0, c_in, 1], 0);
            let s_l = Layout::contiguous((b, c_in, hw_out));
            return w.matmul(src, (b, c_out, hw_out, c_in), &w_l, &s_l);
        }

        let im2col_name = format!("im2col_2d_{sfx}");
        let Ok(im2col_fn) = self.device.get_func(Module::Nn, &im2col_name) else {
            return self.unsupported("conv2d", l);
        };

        const TILE_BUDGET: usize = 64 * 1024 * 1024;
        let bytes_per_row_1b = col_rows.saturating_mul(o_w).saturating_mul(esz).max(1);
        let bytes_per_row_all_b = bytes_per_row_1b.saturating_mul(b);

        // Single-shot path when the entire batch's im2col fits within the 64 MiB tile budget.
        if bytes_per_row_all_b.saturating_mul(o_h) <= TILE_BUDGET {
            let col_elems = b * col_rows * hw_out;
            let col_buf = self.device.alloc(col_elems * esz)?;
            let mut args = LaunchArgs::new();
            args.ptr(src.buf.as_ptr())
                .ptr(col_buf.as_ptr())
                .usize(b)
                .usize(c_in)
                .usize(i_h)
                .usize(i_w)
                .usize(k_h)
                .usize(k_w)
                .usize(o_h)
                .usize(o_w)
                .usize(0)
                .usize(o_h)
                .usize(params.padding)
                .usize(params.stride)
                .usize(params.dilation);
            let block = 256u32;
            self.device.launch(
                im2col_fn,
                (grid_1d(col_elems, block), 1, 1),
                (block, 1, 1),
                0,
                &mut args,
            )?;
            let col = Self::new(col_buf, self.dtype, self.device.clone());
            let w_l = Layout::new((b, c_out, col_rows).into(), vec![0, col_rows, 1], 0);
            let c_l = Layout::contiguous((b, col_rows, hw_out));
            return w.matmul(&col, (b, c_out, hw_out, col_rows), &w_l, &c_l);
        }

        // Tiled path: chunk `o_h` (and batch if even 1 row across `b` exceeds budget) so workspace <= 64 MiB.
        let batch_chunk = if bytes_per_row_all_b <= TILE_BUDGET {
            b
        } else {
            1
        };
        let tile_h = (TILE_BUDGET / (bytes_per_row_1b * batch_chunk)).clamp(1, o_h);
        let out_buf = self.device.alloc(out_elems * esz)?;
        let col_buf = self
            .device
            .alloc(batch_chunk * col_rows * tile_h * o_w * esz)?;
        let block = 256u32;
        let in_frame_elems = c_in * i_h * i_w;
        let out_frame_elems = c_out * hw_out;

        for bi in (0..b).step_by(batch_chunk) {
            let cur_b = (b - bi).min(batch_chunk);
            let src_ptr = unsafe { src.buf.as_ptr().add(bi * in_frame_elems * esz) };
            for oh_start in (0..o_h).step_by(tile_h) {
                let cur_h = (o_h - oh_start).min(tile_h);
                let cur_hw = cur_h * o_w;
                let col_elems = cur_b * col_rows * cur_hw;
                let mut args = LaunchArgs::new();
                args.ptr(src_ptr)
                    .ptr(col_buf.as_ptr())
                    .usize(cur_b)
                    .usize(c_in)
                    .usize(i_h)
                    .usize(i_w)
                    .usize(k_h)
                    .usize(k_w)
                    .usize(o_h)
                    .usize(o_w)
                    .usize(oh_start)
                    .usize(cur_h)
                    .usize(params.padding)
                    .usize(params.stride)
                    .usize(params.dilation);
                self.device.launch(
                    im2col_fn,
                    (grid_1d(col_elems, block), 1, 1),
                    (block, 1, 1),
                    0,
                    &mut args,
                )?;

                let out_ptr = unsafe {
                    out_buf
                        .as_ptr()
                        .add((bi * out_frame_elems + oh_start * o_w) * esz)
                        as *mut c_void
                };
                let status = self.device.gemm(&GemmCall {
                    ty,
                    transa: false,
                    transb: false,
                    m: cur_hw,
                    n: c_out,
                    k: col_rows,
                    a: col_buf.as_ptr() as *const c_void,
                    lda: cur_hw.max(1),
                    stride_a: (col_rows * cur_hw) as i64,
                    b: w.buf.as_ptr() as *const c_void,
                    ldb: col_rows.max(1),
                    stride_b: 0,
                    c: out_ptr,
                    ldc: hw_out.max(1),
                    stride_c: out_frame_elems as i64,
                    batch: cur_b,
                    batched: true,
                })?;
                match status {
                    GemmOutcome::Done => {}
                    GemmOutcome::NoKernel(_) => {
                        drop(col_buf);
                        drop(out_buf);
                        return self.unsupported("conv2d", l);
                    }
                }
            }
        }
        Ok(Self::new(out_buf, self.dtype, self.device.clone()))
    }

    pub(super) fn conv_transpose2d_impl(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Self> {
        let Some(sfx) = dtype_suffix(self.dtype) else {
            return self.unsupported("conv_transpose2d", l);
        };
        if !is_float(self.dtype) || self.dtype != kernel.dtype {
            return self.unsupported("conv_transpose2d", l);
        }
        let (b, c_in, i_h, i_w) = (params.b_size, params.c_in, params.i_h, params.i_w);
        let (c_out, k_h, k_w) = (params.c_out, params.k_h, params.k_w);
        let o_h = params.out_h();
        let o_w = params.out_w();
        let out_elems = b * c_out * o_h * o_w;
        let esz = self.esz();
        if out_elems == 0 {
            let out = self.device.alloc(0)?;
            return Ok(Self::new(out, self.dtype, self.device.clone()));
        }

        let col2im_name = format!("col2im_2d_{sfx}");
        let Ok(col2im_fn) = self.device.get_func(Module::Nn, &col2im_name) else {
            return self.unsupported("conv_transpose2d", l);
        };

        let src_owned;
        let src = if l.is_contiguous() && l.start_offset() == 0 {
            self
        } else {
            src_owned = self.contiguous_copy(l)?;
            &src_owned
        };
        let k_owned;
        let w = if kernel_l.is_contiguous() && kernel_l.start_offset() == 0 {
            kernel
        } else {
            k_owned = kernel.contiguous_copy(kernel_l)?;
            &k_owned
        };

        let hw_in = i_h * i_w;
        let col_rows = c_out * k_h * k_w;
        let col_frame_bytes = col_rows.saturating_mul(hw_in).saturating_mul(esz);
        const TILE_BUDGET: usize = 64 * 1024 * 1024;
        let out_buf = self.device.alloc(out_elems * esz)?;
        let block = 256u32;

        if b == 1 || b.saturating_mul(col_frame_bytes) <= TILE_BUDGET {
            let w_l = Layout::new((b, col_rows, c_in).into(), vec![0, 1, col_rows], 0);
            let s_l = Layout::contiguous((b, c_in, hw_in));
            let col = w.matmul(src, (b, col_rows, hw_in, c_in), &w_l, &s_l)?;
            let mut args = LaunchArgs::new();
            args.ptr(col.buf.as_ptr())
                .ptr(out_buf.as_ptr())
                .usize(b)
                .usize(c_out)
                .usize(i_h)
                .usize(i_w)
                .usize(k_h)
                .usize(k_w)
                .usize(o_h)
                .usize(o_w)
                .usize(params.padding)
                .usize(params.stride)
                .usize(params.dilation);
            self.device.launch(
                col2im_fn,
                (grid_1d(out_elems, block), 1, 1),
                (block, 1, 1),
                0,
                &mut args,
            )?;
        } else {
            let in_frame_elems = c_in * hw_in;
            let out_frame_elems = c_out * o_h * o_w;
            let w_l = Layout::new((1, col_rows, c_in).into(), vec![0, 1, col_rows], 0);
            for bi in 0..b {
                let s_l = Layout::new(
                    (1, c_in, hw_in).into(),
                    vec![in_frame_elems, hw_in, 1],
                    bi * in_frame_elems,
                );
                let col = w.matmul(src, (1, col_rows, hw_in, c_in), &w_l, &s_l)?;
                let out_ptr = unsafe { out_buf.as_ptr().add(bi * out_frame_elems * esz) };
                let mut args = LaunchArgs::new();
                args.ptr(col.buf.as_ptr())
                    .ptr(out_ptr)
                    .usize(1)
                    .usize(c_out)
                    .usize(i_h)
                    .usize(i_w)
                    .usize(k_h)
                    .usize(k_w)
                    .usize(o_h)
                    .usize(o_w)
                    .usize(params.padding)
                    .usize(params.stride)
                    .usize(params.dilation);
                self.device.launch(
                    col2im_fn,
                    (grid_1d(out_frame_elems, block), 1, 1),
                    (block, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }
        Ok(Self::new(out_buf, self.dtype, self.device.clone()))
    }
}
