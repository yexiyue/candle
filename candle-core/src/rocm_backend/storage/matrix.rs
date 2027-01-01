// Adapted for the Candle TTS fork from Qntology 70bb874. See rocm/NOTICE.
use super::*;

impl RocmStorage {
    pub(super) fn matmul_impl(
        &self,
        rhs: &Self,
        (b, m, n, k): (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        let ty = match self.dtype {
            DType::F32 => GemmType::F32,
            DType::F64 => GemmType::F64,
            DType::F16 => GemmType::F16,
            DType::BF16 => GemmType::BF16,
            _ => {
                return self.unsupported("matmul", lhs_l);
            }
        };
        let esz = self.esz();
        let out_elems = b * m * n;
        if out_elems == 0 {
            let out = self.device.alloc(0)?;
            return Ok(Self::new(out, self.dtype, self.device.clone()));
        }
        if k == 0 {
            let out = self.device.alloc_zeros(out_elems * esz)?;
            return Ok(Self::new(out, self.dtype, self.device.clone()));
        }
        let cfg = match gemm_config((b, m, n, k), lhs_l, rhs_l) {
            Some(cfg) => cfg,
            None => {
                let lhs_c;
                let rhs_c;
                let (lhs, lhs_l2) =
                    if gemm_config((b, m, n, k), lhs_l, &Layout::contiguous((b, k, n))).is_some() {
                        (self, lhs_l.clone())
                    } else {
                        lhs_c = self.contiguous_copy(lhs_l)?;
                        (&lhs_c, Layout::contiguous(lhs_l.shape()))
                    };
                let (rhs, rhs_l2) =
                    if gemm_config((b, m, n, k), &Layout::contiguous((b, m, k)), rhs_l).is_some() {
                        (rhs, rhs_l.clone())
                    } else {
                        rhs_c = rhs.contiguous_copy(rhs_l)?;
                        (&rhs_c, Layout::contiguous(rhs_l.shape()))
                    };
                return match gemm_config((b, m, n, k), &lhs_l2, &rhs_l2) {
                    Some(_) => lhs.matmul(rhs, (b, m, n, k), &lhs_l2, &rhs_l2),
                    None => Err(crate::Error::MatMulUnexpectedStriding(Box::new(
                        crate::error::MatMulUnexpectedStriding {
                            lhs_l: lhs_l.clone(),
                            rhs_l: rhs_l.clone(),
                            bmnk: (b, m, n, k),
                            msg: "rocm matmul: unsupported strides",
                        },
                    ))
                    .bt()),
                };
            }
        };
        let out = self.device.alloc(out_elems * esz)?;
        let a = rhs.ptr_at(rhs_l.start_offset()) as *const c_void;
        let bp = self.ptr_at(lhs_l.start_offset()) as *const c_void;
        let c = out.as_void_ptr();
        let stride_c = (m * n) as i64;
        // Row-major C = lhs * rhs is computed as the column-major C^T = rhs^T * lhs^T.
        let status = self.device.gemm(&GemmCall {
            ty,
            transa: cfg.transa,
            transb: cfg.transb,
            m: n,
            n: m,
            k,
            a,
            lda: cfg.lda,
            stride_a: cfg.stride_a,
            b: bp,
            ldb: cfg.ldb,
            stride_b: cfg.stride_b,
            c,
            ldc: n,
            stride_c,
            batch: b,
            batched: true,
        })?;
        match status {
            GemmOutcome::Done => {}
            GemmOutcome::NoKernel(_) => {
                drop(out);
                return self.unsupported("matmul", lhs_l);
            }
        }
        Ok(Self::new(out, self.dtype, self.device.clone()))
    }
}
