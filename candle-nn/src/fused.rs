//! Reusable inference layers. Pack immutable parameters once during model load.
use crate::{Linear, Module};
use candle::{DType, Result, Tensor};

/// Two bias-free projections with one shared input followed by SiLU(gate) * up.
/// The output projection remains independent. The packed tensor owns its weights.
#[derive(Clone, Debug)]
pub struct SwiGluProjection(Linear);

impl SwiGluProjection {
    pub fn new(gate: &Tensor, up: &Tensor) -> Result<Self> {
        let (n, k) = gate.dims2()?;
        if n == 0 || k == 0 || gate.shape() != up.shape() || gate.track_op() || up.track_op() {
            candle::bail!("expected equal nonempty constant projection matrices")
        }
        Ok(Self(Linear::new(Tensor::cat(&[gate, up], 0)?, None)))
    }
}

impl Module for SwiGluProjection {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "vulkan")]
        if x.device().is_vulkan() && x.dtype() == DType::F16 && (2..=4).contains(&x.rank()) {
            let w = self.0.weight();
            let n = w.dim(0)? / 2;
            if let Some(y) = candle::vulkan_backend::shaders::try_swiglu_projection(
                x,
                &w.narrow(0, 0, n)?,
                &w.narrow(0, n, n)?,
            )? {
                return Ok(y);
            }
        }
        crate::ops::swiglu(&self.0.forward(x)?)
    }
}

/// Periodic activation for channel-first audio. Parameters and math use F32.
/// Stores frequency and reciprocal magnitude in a single device tensor.
#[derive(Clone, Debug)]
pub struct Snake {
    params: Tensor,
}

impl Snake {
    /// Single-parameter Snake with one positive frequency per channel.
    pub fn new(alpha: &Tensor) -> Result<Self> {
        Self::pack(alpha, alpha)
    }

    /// SnakeBeta takes separate log-frequency and log-magnitude parameters.
    pub fn from_logs(alpha: &Tensor, beta: &Tensor) -> Result<Self> {
        Self::pack(
            &alpha.to_dtype(DType::F32)?.exp()?,
            &beta.to_dtype(DType::F32)?.exp()?,
        )
    }

    fn pack(alpha: &Tensor, beta: &Tensor) -> Result<Self> {
        if alpha.elem_count() == 0
            || alpha.shape() != beta.shape()
            || alpha.track_op()
            || beta.track_op()
        {
            candle::bail!("expected matching constant channel parameters")
        }
        let freq = alpha.to_dtype(DType::F32)?.flatten_all()?;
        let inv = (beta.to_dtype(DType::F32)?.flatten_all()? + 1e-9)?.recip()?;
        Ok(Self {
            params: Tensor::stack(&[freq, inv], 0)?,
        })
    }
}

impl Module for Snake {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (_, c, _) = x.dims3()?;
        if self.params.dim(1)? != c {
            candle::bail!("Snake channel mismatch")
        }
        #[cfg(feature = "rocm")]
        if let Some(y) = candle::rocm_backend::fused::snake(x, &self.params)? {
            return Ok(y);
        }
        #[cfg(feature = "cuda")]
        if let Some(y) = candle::cuda_backend::fused::snake(x, &self.params)? {
            return Ok(y);
        }
        #[cfg(feature = "vulkan")]
        if let Some(y) = candle::vulkan_backend::shaders::fused::snake(x, &self.params)? {
            return Ok(y);
        }
        #[cfg(feature = "metal")]
        if let Some(y) = candle::metal_backend::fused::snake(x, &self.params)? {
            return Ok(y);
        }
        // F32 vocoders paired with Vulkan can run on the CPU. Fuse the
        // elementwise chain into one pass over an owned output buffer.
        #[cfg(feature = "vulkan")]
        if x.device().is_cpu()
            && self.params.device().is_cpu()
            && x.dtype() == DType::F32
            && !x.track_op()
            && x.elem_count() >= 32 * 1024
        {
            use rayon::prelude::*;
            let params = self.params.to_vec2::<f32>()?;
            let mut data = x.flatten_all()?.to_vec1::<f32>()?;
            data.par_chunks_mut(x.dim(2)?)
                .enumerate()
                .for_each(|(i, row)| {
                    let freq = params[0][i % c];
                    let inv = params[1][i % c];
                    for v in row {
                        let wave = (*v * freq).sin();
                        *v += wave * wave * inv;
                    }
                });
            return Tensor::from_vec(data, x.shape(), x.device());
        }
        let freq = self.params.get(0)?.reshape((1, c, 1))?;
        let inv = self.params.get(1)?.reshape((1, c, 1))?;
        let f = x.to_dtype(DType::F32)?;
        let wave = f.broadcast_mul(&freq)?.sin()?.sqr()?.broadcast_mul(&inv)?;
        (f + wave)?.to_dtype(x.dtype())
    }
}

/// Reusable split-half RoPE table. Compute each product in the input dtype
/// before addition, retaining the rounding of the original elementwise graph.
#[derive(Clone, Debug)]
pub struct RotaryTable(Tensor);

impl RotaryTable {
    /// Both tables have shape (positions, head_dim / 2).
    pub fn new(cos: &Tensor, sin: &Tensor) -> Result<Self> {
        let (t, d) = cos.dims2()?;
        if t == 0 || d == 0 || cos.shape() != sin.shape() {
            candle::bail!("expected matching nonempty rotary tables")
        }
        Ok(Self(Tensor::cat(&[cos, sin], 1)?.to_dtype(DType::F32)?))
    }

    /// Rotate a (batch, heads, tokens, head_dim) input at the given position.
    pub fn apply(&self, x: &Tensor, offset: usize) -> Result<Tensor> {
        let (_, _, t, d) = x.dims4()?;
        if self.0.dim(1)? != d
            || offset
                .checked_add(t)
                .is_none_or(|end| end > self.0.dims()[0])
        {
            candle::bail!("rotary table does not cover input")
        }
        let table = self.0.narrow(0, offset, t)?;
        #[cfg(feature = "rocm")]
        if let Some(y) = candle::rocm_backend::fused::rotate_split(x, &table)? {
            return Ok(y);
        }
        #[cfg(feature = "cuda")]
        if let Some(y) = candle::cuda_backend::fused::rotate_split(x, &table)? {
            return Ok(y);
        }
        #[cfg(feature = "vulkan")]
        if let Some(y) = candle::vulkan_backend::shaders::fused::rotate_split(x, &table)? {
            return Ok(y);
        }
        #[cfg(feature = "metal")]
        if let Some(y) = candle::metal_backend::fused::rotate_split(x, &table)? {
            return Ok(y);
        }
        let cs = table.to_dtype(x.dtype())?;
        let (c, s) = (cs.narrow(1, 0, d / 2)?, cs.narrow(1, d / 2, d / 2)?);
        let (a, b) = (x.narrow(3, 0, d / 2)?, x.narrow(3, d / 2, d / 2)?);
        Tensor::cat(
            &[
                (a.broadcast_mul(&c)? - b.broadcast_mul(&s)?)?,
                (b.broadcast_mul(&c)? + a.broadcast_mul(&s)?)?,
            ],
            3,
        )
    }

    /// Rotate query and key heads together using F32 products, then return
    /// each in the input dtype. Both layouts are [batch, heads, tokens, width].
    pub fn apply_qk_f32(&self, q: &Tensor, k: &Tensor, offset: usize) -> Result<(Tensor, Tensor)> {
        let (b, h, t, d) = q.dims4()?;
        let (bk, hk, tk, dk) = k.dims4()?;
        if (b, t, d) != (bk, tk, dk)
            || q.dtype() != k.dtype()
            || d != self.0.dim(1)?
            || offset
                .checked_add(t)
                .is_none_or(|end| end > self.0.dims()[0])
        {
            candle::bail!("incompatible rotary query, key and table")
        }
        #[cfg(feature = "vulkan")]
        if q.device().is_vulkan() {
            if let Some(pair) = candle::vulkan_backend::shaders::try_rotary_qk_packed(
                q,
                k,
                &self.0.narrow(0, offset, t)?,
            )? {
                return Ok(pair);
            }
        }
        let x = Tensor::cat(&[q, k], 1)?.to_dtype(DType::F32)?;
        let y = self.apply(&x, offset)?.to_dtype(q.dtype())?;
        Ok((y.narrow(1, 0, h)?, y.narrow(1, h, hk)?))
    }
}
