// Adapted for the Candle TTS fork from Qntology 70bb874. See rocm/NOTICE.
use super::*;

impl RocmStorage {
    /// `softmax` over the last dimension. Used by `candle_nn::ops::softmax_last_dim`.
    pub fn softmax_last_dim(&self, layout: &Layout) -> Result<Self> {
        let sfx = self.require_float("softmax")?;
        if !layout.is_contiguous() {
            let c = self.contiguous_copy(layout)?;
            return c.softmax_last_dim(&Layout::contiguous(layout.shape()));
        }
        let el = layout.shape().elem_count();
        let ncols = *layout.dims().last().unwrap_or(&1);
        let out = self.device.alloc(el * self.esz())?;
        if el > 0 && ncols > 0 {
            let nrows = el / ncols;
            let func = self
                .device
                .get_func(Module::Nn, &format!("softmax_{sfx}"))?;
            let block = Self::row_kernel_cfg(ncols);
            let mut args = LaunchArgs::new();
            args.ptr(self.ptr_at(layout.start_offset()))
                .ptr(out.as_ptr())
                .usize(nrows)
                .usize(ncols);
            self.device.launch(
                func,
                (nrows.clamp(1, 1 << 20) as u32, 1, 1),
                (block, 1, 1),
                block * 8,
                &mut args,
            )?;
        }
        Ok(Self::new(out, self.dtype, self.device.clone()))
    }

    /// RMS normalization over the last dimension. Used by `candle_nn::ops::rms_norm`.
    pub fn rms_norm(
        &self,
        layout: &Layout,
        alpha: &Self,
        alpha_l: &Layout,
        eps: f32,
    ) -> Result<Self> {
        let sfx = self.require_float("rms-norm")?;
        if alpha.dtype != self.dtype {
            crate::bail!("rms-norm dtype mismatch {:?} {:?}", self.dtype, alpha.dtype)
        }
        if !layout.is_contiguous() {
            let c = self.contiguous_copy(layout)?;
            return c.rms_norm(&Layout::contiguous(layout.shape()), alpha, alpha_l, eps);
        }
        if !alpha_l.is_contiguous() {
            let a = alpha.contiguous_copy(alpha_l)?;
            return self.rms_norm(layout, &a, &Layout::contiguous(alpha_l.shape()), eps);
        }
        let el = layout.shape().elem_count();
        let ncols = *layout.dims().last().unwrap_or(&1);
        let out = self.device.alloc(el * self.esz())?;
        if el > 0 && ncols > 0 {
            let nrows = el / ncols;
            let func = self
                .device
                .get_func(Module::Nn, &format!("rmsnorm_{sfx}"))?;
            let block = Self::row_kernel_cfg(ncols);
            let mut args = LaunchArgs::new();
            args.ptr(self.ptr_at(layout.start_offset()))
                .ptr(out.as_ptr())
                .ptr(alpha.ptr_at(alpha_l.start_offset()))
                .usize(nrows)
                .usize(ncols)
                .f32(eps);
            self.device.launch(
                func,
                (nrows.clamp(1, 1 << 20) as u32, 1, 1),
                (block, 1, 1),
                block * 8,
                &mut args,
            )?;
        }
        Ok(Self::new(out, self.dtype, self.device.clone()))
    }

    /// Layer normalization over the last dimension. Used by `candle_nn::ops::layer_norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm(
        &self,
        layout: &Layout,
        alpha: &Self,
        alpha_l: &Layout,
        beta: &Self,
        beta_l: &Layout,
        eps: f32,
    ) -> Result<Self> {
        let sfx = self.require_float("layer-norm")?;
        if alpha.dtype != self.dtype || beta.dtype != self.dtype {
            crate::bail!("layer-norm dtype mismatch")
        }
        if !layout.is_contiguous() {
            let c = self.contiguous_copy(layout)?;
            return c.layer_norm(
                &Layout::contiguous(layout.shape()),
                alpha,
                alpha_l,
                beta,
                beta_l,
                eps,
            );
        }
        if !alpha_l.is_contiguous() {
            let a = alpha.contiguous_copy(alpha_l)?;
            return self.layer_norm(
                layout,
                &a,
                &Layout::contiguous(alpha_l.shape()),
                beta,
                beta_l,
                eps,
            );
        }
        if !beta_l.is_contiguous() {
            let b = beta.contiguous_copy(beta_l)?;
            return self.layer_norm(
                layout,
                alpha,
                alpha_l,
                &b,
                &Layout::contiguous(beta_l.shape()),
                eps,
            );
        }
        let el = layout.shape().elem_count();
        let ncols = *layout.dims().last().unwrap_or(&1);
        let out = self.device.alloc(el * self.esz())?;
        if el > 0 && ncols > 0 {
            let nrows = el / ncols;
            let func = self
                .device
                .get_func(Module::Nn, &format!("layernorm_{sfx}"))?;
            let block = Self::row_kernel_cfg(ncols);
            let mut args = LaunchArgs::new();
            args.ptr(self.ptr_at(layout.start_offset()))
                .ptr(out.as_ptr())
                .ptr(alpha.ptr_at(alpha_l.start_offset()))
                .ptr(beta.ptr_at(beta_l.start_offset()))
                .usize(nrows)
                .usize(ncols)
                .f32(eps);
            self.device.launch(
                func,
                (nrows.clamp(1, 1 << 20) as u32, 1, 1),
                (block, 1, 1),
                block * 8,
                &mut args,
            )?;
        }
        Ok(Self::new(out, self.dtype, self.device.clone()))
    }

    /// Rotary embeddings. `layout` must be 4D, `cos`/`sin` 2D `(t, d/2)` or 3D `(b, t, d/2)`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        layout: &Layout,
        cos: &Self,
        cos_l: &Layout,
        sin: &Self,
        sin_l: &Layout,
        kind: RopeKind,
    ) -> Result<Self> {
        let sfx = self.require_float("rope")?;
        if cos.dtype != self.dtype || sin.dtype != self.dtype {
            crate::bail!(
                "rope dtype mismatch {:?} {:?} {:?}",
                self.dtype,
                cos.dtype,
                sin.dtype
            )
        }
        if !layout.is_contiguous() {
            let c = self.contiguous_copy(layout)?;
            return c.rope(
                &Layout::contiguous(layout.shape()),
                cos,
                cos_l,
                sin,
                sin_l,
                kind,
            );
        }
        if !cos_l.is_contiguous() {
            let c = cos.contiguous_copy(cos_l)?;
            return self.rope(
                layout,
                &c,
                &Layout::contiguous(cos_l.shape()),
                sin,
                sin_l,
                kind,
            );
        }
        if !sin_l.is_contiguous() {
            let s = sin.contiguous_copy(sin_l)?;
            return self.rope(
                layout,
                cos,
                cos_l,
                &s,
                &Layout::contiguous(sin_l.shape()),
                kind,
            );
        }
        let (d0, d1, d2, d3) = layout.shape().dims4()?;
        let unbatched = (cos_l.dims().len() == 3 && sin_l.dims().len() == 3) as u32;
        let el = layout.shape().elem_count();
        let out = self.device.alloc(el * self.esz())?;
        let pairs = el / 2;
        if pairs > 0 {
            let name = match kind {
                RopeKind::Interleaved => format!("rope_i_{sfx}"),
                RopeKind::Halves => format!("rope_{sfx}"),
                RopeKind::Thd => format!("rope_thd_{sfx}"),
            };
            let func = self.device.get_func(Module::Nn, &name)?;
            let mut args = LaunchArgs::new();
            args.ptr(self.ptr_at(layout.start_offset()))
                .ptr(cos.ptr_at(cos_l.start_offset()))
                .ptr(sin.ptr_at(sin_l.start_offset()))
                .ptr(out.as_ptr())
                .usize(d0)
                .usize(d1)
                .usize(d2)
                .usize(d3)
                .u32(unbatched);
            let block = 256u32;
            self.device.launch(
                func,
                (grid_1d(pairs, block), 1, 1),
                (block, 1, 1),
                0,
                &mut args,
            )?;
        }
        Ok(Self::new(out, self.dtype, self.device.clone()))
    }

    /// Element-wise sigmoid. Used by `candle_nn::ops::sigmoid`.
    pub fn sigmoid(&self, layout: &Layout) -> Result<Self> {
        let sfx = self.require_float("sigmoid")?;
        match self.launch_unary_like(
            layout,
            Module::Unary,
            &format!("usigmoid_{sfx}"),
            self.dtype,
            |_| {},
        )? {
            Some(s) => Ok(s),
            None if layout.is_contiguous() => self.unsupported("sigmoid", layout),
            None => {
                let c = self.contiguous_copy(layout)?;
                c.sigmoid(&Layout::contiguous(layout.shape()))
            }
        }
    }
}
