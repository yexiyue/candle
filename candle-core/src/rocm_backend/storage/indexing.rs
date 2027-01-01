// Adapted for the Candle TTS fork from Qntology 70bb874. See rocm/NOTICE.
use super::*;

impl RocmStorage {
    pub(super) fn gather_impl(
        &self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        let isfx = index_suffix(ids.dtype);
        let tsfx = size_suffix(self.esz());
        if let (Some(isfx), Some(tsfx)) = (isfx, tsfx) {
            if !l.is_contiguous() {
                let src = self.contiguous_copy(l)?;
                return src.gather(&Layout::contiguous(l.shape()), ids, ids_l, dim);
            }
            if let Some(ids_c) = Self::ids_contiguous(ids, ids_l)? {
                return self.gather(l, &ids_c, &Layout::contiguous(ids_l.shape()), dim);
            }
            let name = format!("gather_{isfx}_{tsfx}");
            let func = self.device.get_func(Module::Indexing, &name)?;
            let ids_dims = ids_l.dims();
            let left_size: usize = ids_dims[..dim].iter().product();
            let right_size: usize = ids_dims[dim + 1..].iter().product();
            let src_dim_size = l.dims()[dim];
            let ids_dim_size = ids_dims[dim];
            let n = ids_l.shape().elem_count();
            let out = self.device.alloc(n * self.esz())?;
            if n > 0 {
                let mut args = LaunchArgs::new();
                args.usize(n)
                    .ptr(ids.ptr_at(ids_l.start_offset()))
                    .ptr(self.ptr_at(l.start_offset()))
                    .ptr(out.as_ptr())
                    .usize(left_size)
                    .usize(src_dim_size)
                    .usize(ids_dim_size)
                    .usize(right_size);
                let block = 256u32;
                self.device
                    .launch(func, (grid_1d(n, block), 1, 1), (block, 1, 1), 0, &mut args)?;
            }
            return Ok(Self::new(out, self.dtype, self.device.clone()));
        }
        self.unsupported("gather", l)
    }

    pub(super) fn scatter_set_impl(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        let isfx = index_suffix(ids.dtype);
        let tsfx = size_suffix(self.esz());
        if let (Some(isfx), Some(tsfx), true) = (isfx, tsfx, l.is_contiguous()) {
            if let Some(ids_c) = Self::ids_contiguous(ids, ids_l)? {
                return self.scatter_set(
                    l,
                    &ids_c,
                    &Layout::contiguous(ids_l.shape()),
                    src,
                    src_l,
                    dim,
                );
            }
            if !src_l.is_contiguous() {
                let s = src.contiguous_copy(src_l)?;
                return self.scatter_set(
                    l,
                    ids,
                    ids_l,
                    &s,
                    &Layout::contiguous(src_l.shape()),
                    dim,
                );
            }
            let func = self
                .device
                .get_func(Module::Indexing, &format!("s_{isfx}_{tsfx}"))?;
            let ids_dims = ids_l.dims();
            let left_size: usize = ids_dims[..dim].iter().product();
            let right_size: usize = ids_dims[dim + 1..].iter().product();
            let n = left_size * right_size;
            if n > 0 {
                let mut args = LaunchArgs::new();
                args.ptr(ids.ptr_at(ids_l.start_offset()))
                    .ptr(src.ptr_at(src_l.start_offset()))
                    .ptr(self.ptr_at_mut(l.start_offset()))
                    .usize(left_size)
                    .usize(ids_dims[dim])
                    .usize(l.dims()[dim])
                    .usize(right_size);
                let block = 256u32;
                self.device
                    .launch(func, (grid_1d(n, block), 1, 1), (block, 1, 1), 0, &mut args)?;
            }
            return Ok(());
        }
        self.unsupported("scatter_set", l)
    }

    pub(super) fn scatter_add_set_impl(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        let isfx = index_suffix(ids.dtype);
        let tsfx = dtype_suffix(self.dtype);
        if let (Some(isfx), Some(tsfx), true) = (isfx, tsfx, l.is_contiguous()) {
            if let Some(ids_c) = Self::ids_contiguous(ids, ids_l)? {
                return self.scatter_add_set(
                    l,
                    &ids_c,
                    &Layout::contiguous(ids_l.shape()),
                    src,
                    src_l,
                    dim,
                );
            }
            if !src_l.is_contiguous() {
                let s = src.contiguous_copy(src_l)?;
                return self.scatter_add_set(
                    l,
                    ids,
                    ids_l,
                    &s,
                    &Layout::contiguous(src_l.shape()),
                    dim,
                );
            }
            let func = self
                .device
                .get_func(Module::Indexing, &format!("sa_{isfx}_{tsfx}"))?;
            let ids_dims = ids_l.dims();
            let left_size: usize = ids_dims[..dim].iter().product();
            let right_size: usize = ids_dims[dim + 1..].iter().product();
            let n = left_size * right_size;
            if n > 0 {
                let mut args = LaunchArgs::new();
                args.ptr(ids.ptr_at(ids_l.start_offset()))
                    .ptr(src.ptr_at(src_l.start_offset()))
                    .ptr(self.ptr_at_mut(l.start_offset()))
                    .usize(left_size)
                    .usize(ids_dims[dim])
                    .usize(l.dims()[dim])
                    .usize(right_size);
                let block = 256u32;
                self.device
                    .launch(func, (grid_1d(n, block), 1, 1), (block, 1, 1), 0, &mut args)?;
            }
            return Ok(());
        }
        self.unsupported("scatter_add_set", l)
    }

    pub(super) fn index_select_impl(
        &self,
        ids: &Self,
        l: &Layout,
        ids_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        let isfx = index_suffix(ids.dtype);
        let tsfx = size_suffix(self.esz());
        if let (Some(isfx), Some(tsfx), 1) = (isfx, tsfx, ids_l.dims().len()) {
            if let Some(ids_c) = Self::ids_contiguous(ids, ids_l)? {
                return self.index_select(&ids_c, l, &Layout::contiguous(ids_l.shape()), dim);
            }
            let info = match info1(l) {
                Some(i) => i,
                None => {
                    let src = self.contiguous_copy(l)?;
                    return src.index_select(ids, &Layout::contiguous(l.shape()), ids_l, dim);
                }
            };
            let func = self
                .device
                .get_func(Module::Indexing, &format!("is_{isfx}_{tsfx}"))?;
            let dims = l.dims();
            let left_size: usize = dims[..dim].iter().product();
            let right_size: usize = dims[dim + 1..].iter().product();
            let src_dim_size = dims[dim];
            let ids_dim_size = ids_l.dims()[0];
            let n = left_size * ids_dim_size * right_size;
            let out = self.device.alloc(n * self.esz())?;
            if n > 0 {
                let mut args = LaunchArgs::new();
                args.usize(n)
                    .words(info.to_words())
                    .ptr(ids.ptr_at(ids_l.start_offset()))
                    .ptr(self.ptr_at(l.start_offset()))
                    .ptr(out.as_ptr())
                    .usize(left_size)
                    .usize(src_dim_size)
                    .usize(ids_dim_size)
                    .usize(right_size);
                let block = 256u32;
                self.device
                    .launch(func, (grid_1d(n, block), 1, 1), (block, 1, 1), 0, &mut args)?;
            }
            return Ok(Self::new(out, self.dtype, self.device.clone()));
        }
        self.unsupported("index_select", l)
    }

    pub(super) fn index_add_impl(
        &self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        let isfx = index_suffix(ids.dtype);
        let tsfx = dtype_suffix(self.dtype);
        if let (Some(isfx), Some(tsfx), 1) = (isfx, tsfx, ids_l.dims().len()) {
            if let Some(ids_c) = Self::ids_contiguous(ids, ids_l)? {
                return self.index_add(
                    l,
                    &ids_c,
                    &Layout::contiguous(ids_l.shape()),
                    src,
                    src_l,
                    dim,
                );
            }
            if !src_l.is_contiguous() {
                let s = src.contiguous_copy(src_l)?;
                return self.index_add(l, ids, ids_l, &s, &Layout::contiguous(src_l.shape()), dim);
            }
            let func = self
                .device
                .get_func(Module::Indexing, &format!("ia_{isfx}_{tsfx}"))?;
            let out = self.contiguous_copy(l)?;
            let src_dims = src_l.dims();
            let left_size: usize = src_dims[..dim].iter().product();
            let right_size: usize = src_dims[dim + 1..].iter().product();
            let n = left_size * right_size;
            if n > 0 {
                let mut args = LaunchArgs::new();
                args.ptr(ids.ptr_at(ids_l.start_offset()))
                    .usize(ids_l.dims()[0])
                    .ptr(src.ptr_at(src_l.start_offset()))
                    .ptr(out.buf.as_ptr())
                    .usize(left_size)
                    .usize(src_dims[dim])
                    .usize(l.dims()[dim])
                    .usize(right_size);
                let block = 256u32;
                self.device
                    .launch(func, (grid_1d(n, block), 1, 1), (block, 1, 1), 0, &mut args)?;
            }
            return Ok(out);
        }
        self.unsupported("index_add", l)
    }
}
