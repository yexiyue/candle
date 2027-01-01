// Adapted for the Candle TTS fork from Qntology 70bb874. See rocm/NOTICE.
use super::*;

impl RocmStorage {
    pub(super) fn avg_pool2d_impl(
        &self,
        l: &Layout,
        k: (usize, usize),
        s: (usize, usize),
    ) -> Result<Self> {
        let Some(sfx) = dtype_suffix(self.dtype) else {
            return self.unsupported("avg_pool2d", l);
        };
        if !is_float(self.dtype) {
            return self.unsupported("avg_pool2d", l);
        }
        let (b, c, i_h, i_w) = l.shape().dims4()?;
        let o_h = (i_h - k.0) / s.0 + 1;
        let o_w = (i_w - k.1) / s.1 + 1;
        let n = b * c * o_h * o_w;
        if n == 0 {
            return Ok(Self::new(
                self.device.alloc(0)?,
                self.dtype,
                self.device.clone(),
            ));
        }
        let Ok(func) = self
            .device
            .get_func(Module::Nn, &format!("avg_pool2d_{sfx}"))
        else {
            return self.unsupported("avg_pool2d", l);
        };
        let src_owned;
        let src = if l.is_contiguous() && l.start_offset() == 0 {
            self
        } else {
            src_owned = self.contiguous_copy(l)?;
            &src_owned
        };
        let out = self.device.alloc(n * self.esz())?;
        let mut args = LaunchArgs::new();
        args.ptr(src.buf.as_ptr())
            .ptr(out.as_ptr())
            .usize(b)
            .usize(c)
            .usize(i_h)
            .usize(i_w)
            .usize(o_h)
            .usize(o_w)
            .usize(k.0)
            .usize(k.1)
            .usize(s.0)
            .usize(s.1);
        let block = 256u32;
        self.device
            .launch(func, (grid_1d(n, block), 1, 1), (block, 1, 1), 0, &mut args)?;
        Ok(Self::new(out, self.dtype, self.device.clone()))
    }

    pub(super) fn max_pool2d_impl(
        &self,
        l: &Layout,
        k: (usize, usize),
        s: (usize, usize),
    ) -> Result<Self> {
        let Some(sfx) = dtype_suffix(self.dtype) else {
            return self.unsupported("max_pool2d", l);
        };
        if !is_float(self.dtype) {
            return self.unsupported("max_pool2d", l);
        }
        let (b, c, i_h, i_w) = l.shape().dims4()?;
        let o_h = (i_h - k.0) / s.0 + 1;
        let o_w = (i_w - k.1) / s.1 + 1;
        let n = b * c * o_h * o_w;
        if n == 0 {
            return Ok(Self::new(
                self.device.alloc(0)?,
                self.dtype,
                self.device.clone(),
            ));
        }
        let Ok(func) = self
            .device
            .get_func(Module::Nn, &format!("max_pool2d_{sfx}"))
        else {
            return self.unsupported("max_pool2d", l);
        };
        let src_owned;
        let src = if l.is_contiguous() && l.start_offset() == 0 {
            self
        } else {
            src_owned = self.contiguous_copy(l)?;
            &src_owned
        };
        let out = self.device.alloc(n * self.esz())?;
        let mut args = LaunchArgs::new();
        args.ptr(src.buf.as_ptr())
            .ptr(out.as_ptr())
            .usize(b)
            .usize(c)
            .usize(i_h)
            .usize(i_w)
            .usize(o_h)
            .usize(o_w)
            .usize(k.0)
            .usize(k.1)
            .usize(s.0)
            .usize(s.1);
        let block = 256u32;
        self.device
            .launch(func, (grid_1d(n, block), 1, 1), (block, 1, 1), 0, &mut args)?;
        Ok(Self::new(out, self.dtype, self.device.clone()))
    }

    pub(super) fn upsample_nearest1d_impl(&self, l: &Layout, sz: usize) -> Result<Self> {
        let Some(sfx) = dtype_suffix(self.dtype) else {
            return self.unsupported("upsample_nearest1d", l);
        };
        if !is_float(self.dtype) {
            return self.unsupported("upsample_nearest1d", l);
        }
        let (b, c, l_in) = l.shape().dims3()?;
        let n = b * c * sz;
        if n == 0 {
            return Ok(Self::new(
                self.device.alloc(0)?,
                self.dtype,
                self.device.clone(),
            ));
        }
        let Ok(func) = self
            .device
            .get_func(Module::Nn, &format!("upsample_nearest1d_{sfx}"))
        else {
            return self.unsupported("upsample_nearest1d", l);
        };
        let src_owned;
        let src = if l.is_contiguous() && l.start_offset() == 0 {
            self
        } else {
            src_owned = self.contiguous_copy(l)?;
            &src_owned
        };
        let out = self.device.alloc(n * self.esz())?;
        let mut args = LaunchArgs::new();
        args.ptr(src.buf.as_ptr())
            .ptr(out.as_ptr())
            .usize(b)
            .usize(c)
            .usize(l_in)
            .usize(sz);
        let block = 256u32;
        self.device
            .launch(func, (grid_1d(n, block), 1, 1), (block, 1, 1), 0, &mut args)?;
        Ok(Self::new(out, self.dtype, self.device.clone()))
    }

    pub(super) fn upsample_nearest2d_impl(&self, l: &Layout, h: usize, w: usize) -> Result<Self> {
        let Some(sfx) = dtype_suffix(self.dtype) else {
            return self.unsupported("upsample_nearest2d", l);
        };
        if !is_float(self.dtype) {
            return self.unsupported("upsample_nearest2d", l);
        }
        let (b, c, i_h, i_w) = l.shape().dims4()?;
        let n = b * c * h * w;
        if n == 0 {
            let out = self.device.alloc(0)?;
            return Ok(Self::new(out, self.dtype, self.device.clone()));
        }
        let name = format!("upsample_nearest2d_{sfx}");
        let Ok(func) = self.device.get_func(Module::Nn, &name) else {
            return self.unsupported("upsample_nearest2d", l);
        };
        let src_owned;
        let src = if l.is_contiguous() && l.start_offset() == 0 {
            self
        } else {
            src_owned = self.contiguous_copy(l)?;
            &src_owned
        };
        let out = self.device.alloc(n * self.esz())?;
        let mut args = LaunchArgs::new();
        args.ptr(src.buf.as_ptr())
            .ptr(out.as_ptr())
            .usize(b)
            .usize(c)
            .usize(i_h)
            .usize(i_w)
            .usize(h)
            .usize(w);
        let block = 256u32;
        self.device
            .launch(func, (grid_1d(n, block), 1, 1), (block, 1, 1), 0, &mut args)?;
        Ok(Self::new(out, self.dtype, self.device.clone()))
    }

    pub(super) fn upsample_bilinear2d_impl(
        &self,
        l: &Layout,
        h: usize,
        w: usize,
        align_corners: bool,
        scale_h: Option<f64>,
        scale_w: Option<f64>,
    ) -> Result<Self> {
        let Some(sfx) = dtype_suffix(self.dtype) else {
            return self.unsupported("upsample_bilinear2d", l);
        };
        if !is_float(self.dtype) {
            return self.unsupported("upsample_bilinear2d", l);
        }
        let (b, c, i_h, i_w) = l.shape().dims4()?;
        if i_h == h && i_w == w {
            return self.contiguous_copy(l);
        }
        let n = b * c * h * w;
        if n == 0 {
            let out = self.device.alloc(0)?;
            return Ok(Self::new(out, self.dtype, self.device.clone()));
        }
        let name = format!("upsample_bilinear2d_{sfx}");
        let Ok(func) = self.device.get_func(Module::Nn, &name) else {
            return self.unsupported("upsample_bilinear2d", l);
        };
        let sh = if align_corners {
            if h > 1 {
                (i_h - 1) as f64 / (h - 1) as f64
            } else {
                0.0
            }
        } else if let Some(sf) = scale_h {
            1.0 / sf
        } else {
            i_h as f64 / h as f64
        };
        let sw = if align_corners {
            if w > 1 {
                (i_w - 1) as f64 / (w - 1) as f64
            } else {
                0.0
            }
        } else if let Some(sf) = scale_w {
            1.0 / sf
        } else {
            i_w as f64 / w as f64
        };
        let src_owned;
        let src = if l.is_contiguous() && l.start_offset() == 0 {
            self
        } else {
            src_owned = self.contiguous_copy(l)?;
            &src_owned
        };
        let out = self.device.alloc(n * self.esz())?;
        let mut args = LaunchArgs::new();
        args.ptr(src.buf.as_ptr())
            .ptr(out.as_ptr())
            .usize(b)
            .usize(c)
            .usize(i_h)
            .usize(i_w)
            .usize(h)
            .usize(w)
            .f64(sh)
            .f64(sw)
            .u32(if align_corners { 1 } else { 0 });
        let block = 256u32;
        self.device
            .launch(func, (grid_1d(n, block), 1, 1), (block, 1, 1), 0, &mut args)?;
        Ok(Self::new(out, self.dtype, self.device.clone()))
    }
}
