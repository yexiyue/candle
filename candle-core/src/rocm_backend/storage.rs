// Adapted for the Candle TTS fork from Qntology 70bb874. See rocm/NOTICE.
use super::kernels::Module;
use super::utils::{
    cast_suffix, dtype_suffix, elem_bytes, grid_1d, index_suffix, is_float, size_suffix,
    LaunchArgs, StridedInfo,
};
use super::{GemmCall, GemmOutcome};
use super::{RocmDevice, RocmError, WrapErr};
use crate::backend::{BackendDevice, BackendStorage};
use crate::op::{BinaryOpT, CmpOp, ReduceOp, UnaryOpT};
use crate::{CpuStorage, DType, Layout, Result};
use hip_runtime::blas::GemmType;
use hip_runtime::memory::DeviceBuffer;
use std::ffi::c_void;

mod normalization;

mod convolution;

mod resample;

mod indexing;

mod matrix;

/// GPU resident tensor storage: a raw device allocation plus its element type.
pub struct RocmStorage {
    pub(crate) buf: DeviceBuffer<u8>,
    pub(crate) dtype: DType,
    pub(crate) device: RocmDevice,
}

impl Drop for RocmStorage {
    fn drop(&mut self) {
        self.device.recycle(&mut self.buf);
    }
}

impl std::fmt::Debug for RocmStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RocmStorage")
            .field("dtype", &self.dtype)
            .field("bytes", &self.buf.byte_size())
            .field("device", &self.device)
            .finish()
    }
}

/// Which rotary embedding layout to use in [`RocmStorage::rope`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeKind {
    /// `(b, h, t, d)` with interleaved pairs.
    Interleaved,
    /// `(b, h, t, d)` with the two halves of the last dim rotated together.
    Halves,
    /// `(b, t, h, d)` with the two halves of the last dim rotated together.
    Thd,
}

fn info1(layout: &Layout) -> Option<StridedInfo<1>> {
    if layout.is_contiguous() {
        return Some(StridedInfo::<1>::contiguous());
    }
    StridedInfo::<1>::new(layout.dims(), [layout.stride()])
}

fn cpu_bytes(s: &CpuStorage) -> &[u8] {
    fn b<T>(v: &[T]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
    }
    match s {
        CpuStorage::U8(v) => v,
        CpuStorage::U32(v) => b(v),
        CpuStorage::I16(v) => b(v),
        CpuStorage::I32(v) => b(v),
        CpuStorage::I64(v) => b(v),
        CpuStorage::BF16(v) => b(v),
        CpuStorage::F16(v) => b(v),
        CpuStorage::F32(v) => b(v),
        CpuStorage::F64(v) => b(v),
        CpuStorage::F8E4M3(v) => b(v),
        CpuStorage::F6E2M3(v)
        | CpuStorage::F6E3M2(v)
        | CpuStorage::F4(v)
        | CpuStorage::F8E8M0(v) => v,
    }
}

fn download<T: Copy>(src: *const u8, bytes: usize) -> Result<Vec<T>> {
    let n = bytes / std::mem::size_of::<T>();
    if !bytes.is_multiple_of(std::mem::size_of::<T>()) {
        crate::bail!("invalid ROCm download width")
    }
    let mut v: Vec<T> = Vec::with_capacity(n);
    unsafe {
        hip_runtime::memory::memcpy_dtoh(
            v.as_mut_ptr() as *mut c_void,
            src as *const c_void,
            bytes,
        )
        .w()?;
        v.set_len(n);
    }
    Ok(v)
}

fn scalar_bits(s: crate::scalar::Scalar) -> u64 {
    use crate::scalar::Scalar;
    match s {
        Scalar::U8(v) => v as u64,
        Scalar::U32(v) => v as u64,
        Scalar::I16(v) => v as u16 as u64,
        Scalar::I32(v) => v as u32 as u64,
        Scalar::I64(v) => v as u64,
        Scalar::BF16(v) => v.to_bits() as u64,
        Scalar::F16(v) => v.to_bits() as u64,
        Scalar::F32(v) => v.to_bits() as u64,
        Scalar::F64(v) => v.to_bits(),
        Scalar::F8E4M3(v) => v.to_bits() as u64,
    }
}

struct GemmCfg {
    transa: bool,
    transb: bool,
    lda: usize,
    ldb: usize,
    stride_a: i64,
    stride_b: i64,
}

fn gemm_config(
    (b, m, n, k): (usize, usize, usize, usize),
    lhs_l: &Layout,
    rhs_l: &Layout,
) -> Option<GemmCfg> {
    if b == 0 {
        return None;
    }
    let lhs_stride = lhs_l.stride();
    let rhs_stride = rhs_l.stride();
    if lhs_stride.len() < 2 || rhs_stride.len() < 2 {
        return None;
    }
    let rhs_m1 = rhs_stride[rhs_stride.len() - 1];
    let rhs_m2 = rhs_stride[rhs_stride.len() - 2];
    let lhs_m1 = lhs_stride[lhs_stride.len() - 1];
    let lhs_m2 = lhs_stride[lhs_stride.len() - 2];
    let (lda, transa) = if (rhs_m1 == 1 || n == 1) && (rhs_m2 == n || k == 1) {
        (n, false)
    } else if (rhs_m1 == k || n == 1) && (rhs_m2 == 1 || k == 1) {
        (k, true)
    } else {
        return None;
    };
    let (ldb, transb) = if (lhs_m1 == 1 || k == 1) && (lhs_m2 == k || m == 1) {
        (k, false)
    } else if (lhs_m1 == m || k == 1) && (lhs_m2 == 1 || m == 1) {
        (m, true)
    } else {
        return None;
    };
    let lhs_dims = lhs_l.dims();
    let rhs_dims = rhs_l.dims();
    let stride_b: usize = match lhs_stride[..lhs_stride.len() - 2] {
        [s1, stride] if s1 == stride * lhs_dims[1] => stride,
        [_, stride] if lhs_dims[0] == 1 => stride,
        [stride, _] if lhs_dims[1] == 1 => stride,
        [stride] => stride,
        [] => m * k,
        _ => return None,
    };
    let stride_a: usize = match rhs_stride[..rhs_stride.len() - 2] {
        [s1, stride] if s1 == stride * rhs_dims[1] => stride,
        [_, stride] if rhs_dims[0] == 1 => stride,
        [stride, _] if rhs_dims[1] == 1 => stride,
        [stride] => stride,
        [] => n * k,
        _ => return None,
    };
    Some(GemmCfg {
        transa,
        transb,
        lda: lda.max(1),
        ldb: ldb.max(1),
        stride_a: stride_a as i64,
        stride_b: stride_b as i64,
    })
}

impl RocmStorage {
    pub(crate) fn new(buf: DeviceBuffer<u8>, dtype: DType, device: RocmDevice) -> Self {
        Self { buf, dtype, device }
    }

    /// Raw device pointer to the start of the allocation.
    pub fn device_ptr(&self) -> *const u8 {
        self.buf.as_ptr()
    }

    pub fn device_ptr_mut(&mut self) -> *mut u8 {
        self.buf.as_mut_ptr()
    }

    pub fn byte_len(&self) -> usize {
        self.buf.byte_size()
    }

    pub fn elem_count(&self) -> usize {
        self.buf.byte_size() / elem_bytes(self.dtype).max(1)
    }

    pub fn rocm_device(&self) -> &RocmDevice {
        &self.device
    }

    pub(crate) fn esz(&self) -> usize {
        elem_bytes(self.dtype)
    }

    pub(crate) fn ptr_at(&self, elem_offset: usize) -> *const u8 {
        unsafe { self.buf.as_ptr().add(elem_offset * self.esz()) }
    }

    fn ptr_at_mut(&self, elem_offset: usize) -> *mut u8 {
        unsafe { self.buf.as_mut_ptr().add(elem_offset * self.esz()) }
    }

    pub(crate) fn from_cpu(device: &RocmDevice, storage: &CpuStorage) -> Result<Self> {
        let buf = device.upload(cpu_bytes(storage))?;
        Ok(Self::new(buf, storage.dtype(), device.clone()))
    }

    pub(crate) fn to_cpu(&self) -> Result<CpuStorage> {
        self.device.set_current()?;
        let src = self.buf.as_ptr();
        let bytes = self.buf.byte_size();
        let s = match self.dtype {
            DType::U8 => CpuStorage::U8(download::<u8>(src, bytes)?),
            DType::U32 => CpuStorage::U32(download::<u32>(src, bytes)?),
            DType::I16 => CpuStorage::I16(download::<i16>(src, bytes)?),
            DType::I32 => CpuStorage::I32(download::<i32>(src, bytes)?),
            DType::I64 => CpuStorage::I64(download::<i64>(src, bytes)?),
            DType::BF16 => CpuStorage::BF16(download::<half::bf16>(src, bytes)?),
            DType::F16 => CpuStorage::F16(download::<half::f16>(src, bytes)?),
            DType::F32 => CpuStorage::F32(download::<f32>(src, bytes)?),
            DType::F64 => CpuStorage::F64(download::<f64>(src, bytes)?),
            DType::F8E4M3 => CpuStorage::F8E4M3(download::<float8::F8E4M3>(src, bytes)?),
            DType::F6E2M3 => CpuStorage::F6E2M3(download::<u8>(src, bytes)?),
            DType::F6E3M2 => CpuStorage::F6E3M2(download::<u8>(src, bytes)?),
            DType::F4 => CpuStorage::F4(download::<u8>(src, bytes)?),
            DType::F8E8M0 => CpuStorage::F8E8M0(download::<u8>(src, bytes)?),
        };
        Ok(s)
    }

    fn unsupported<T>(&self, op: &str, layout: &Layout) -> Result<T> {
        crate::bail!(
            "unsupported ROCm {op} on {:?}: {:?}, {layout:?}",
            self.device.location(),
            self.dtype
        )
    }

    /// Copies the elements described by `layout` into a new contiguous storage.
    pub fn contiguous_copy(&self, layout: &Layout) -> Result<Self> {
        check_layout(layout, self.elem_count())?;
        let n = layout.shape().elem_count();
        let esz = self.esz();
        let out = self.device.alloc(n * esz)?;
        let mut dst = Self::new(out, self.dtype, self.device.clone());
        self.copy_strided_src(&mut dst, 0, layout)?;
        Ok(dst)
    }

    fn launch_unary_like(
        &self,
        layout: &Layout,
        module: Module,
        name: &str,
        out_dtype: DType,
        extra: impl FnOnce(&mut LaunchArgs),
    ) -> Result<Option<Self>> {
        let info = match info1(layout) {
            Some(i) => i,
            None => return Ok(None),
        };
        check_layout(layout, self.elem_count())?;
        let n = layout.shape().elem_count();
        let func = match self.device.get_func(module, name) {
            Ok(f) => f,
            Err(_) => return Ok(None),
        };
        let out = self.device.alloc(n * elem_bytes(out_dtype))?;
        if n > 0 {
            let mut args = LaunchArgs::new();
            args.usize(n)
                .words(info.to_words())
                .ptr(self.ptr_at(layout.start_offset()))
                .ptr(out.as_ptr());
            extra(&mut args);
            let block = 256u32;
            self.device
                .launch(func, (grid_1d(n, block), 1, 1), (block, 1, 1), 0, &mut args)?;
        }
        Ok(Some(Self::new(out, out_dtype, self.device.clone())))
    }

    fn binary_like(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
        name: &str,
        out_dtype: DType,
    ) -> Result<Option<Self>> {
        let info = if lhs_l.is_contiguous() && rhs_l.is_contiguous() {
            StridedInfo::<2>::contiguous()
        } else {
            match StridedInfo::<2>::new(lhs_l.dims(), [lhs_l.stride(), rhs_l.stride()]) {
                Some(i) => i,
                None => return Ok(None),
            }
        };
        let func = match self.device.get_func(Module::Binary, name) {
            Ok(f) => f,
            Err(_) => return Ok(None),
        };
        let n = lhs_l.shape().elem_count();
        let out = self.device.alloc(n * elem_bytes(out_dtype))?;
        if n > 0 {
            let mut args = LaunchArgs::new();
            args.usize(n)
                .words(info.to_words())
                .ptr(self.ptr_at(lhs_l.start_offset()))
                .ptr(rhs.ptr_at(rhs_l.start_offset()))
                .ptr(out.as_ptr());
            let block = 256u32;
            self.device
                .launch(func, (grid_1d(n, block), 1, 1), (block, 1, 1), 0, &mut args)?;
        }
        Ok(Some(Self::new(out, out_dtype, self.device.clone())))
    }

    fn reduce_kernel(
        &self,
        op: ReduceOp,
        layout: &Layout,
        reduce_dims: &[usize],
    ) -> Result<Option<Self>> {
        let sfx = match dtype_suffix(self.dtype) {
            Some(s) => s,
            None => return Ok(None),
        };
        let dims = layout.dims();
        let strides = layout.stride();
        let mut nr_dims = Vec::new();
        let mut nr_strides = Vec::new();
        let mut r_dims = Vec::new();
        let mut r_strides = Vec::new();
        for (i, (&d, &s)) in dims.iter().zip(strides.iter()).enumerate() {
            if reduce_dims.contains(&i) {
                r_dims.push(d);
                r_strides.push(s);
            } else {
                nr_dims.push(d);
                nr_strides.push(s);
            }
        }
        let out_numel: usize = nr_dims.iter().product();
        let reduce_size: usize = r_dims.iter().product();
        let trailing = reduce_dims
            .iter()
            .all(|&d| d + reduce_dims.len() >= dims.len());
        let info = if layout.is_contiguous() && trailing {
            StridedInfo::<1>::contiguous()
        } else {
            let perm_dims: Vec<usize> = nr_dims.iter().chain(r_dims.iter()).copied().collect();
            let perm_strides: Vec<usize> =
                nr_strides.iter().chain(r_strides.iter()).copied().collect();
            match StridedInfo::<1>::new(&perm_dims, [&perm_strides]) {
                Some(i) => i,
                None => return Ok(None),
            }
        };
        let (base, out_dtype) = match op {
            ReduceOp::Sum => ("rsum", self.dtype),
            ReduceOp::Max => ("rmax", self.dtype),
            ReduceOp::Min => ("rmin", self.dtype),
            ReduceOp::ArgMax => ("rargmax", DType::U32),
            ReduceOp::ArgMin => ("rargmin", DType::U32),
        };
        let out = self.device.alloc(out_numel * elem_bytes(out_dtype))?;
        if out_numel == 0 {
            return Ok(Some(Self::new(out, out_dtype, self.device.clone())));
        }
        if reduce_size == 0 {
            crate::bail!("rocm reduce: cannot reduce over an empty dimension")
        }
        let small = reduce_size <= 16;
        let name = if small {
            format!("{base}_small_{sfx}")
        } else {
            format!("{base}_{sfx}")
        };
        let func = match self.device.get_func(Module::Reduce, &name) {
            Ok(f) => f,
            Err(_) => return Ok(None),
        };
        let mut args = LaunchArgs::new();
        args.ptr(self.ptr_at(layout.start_offset()))
            .ptr(out.as_ptr())
            .words(info.to_words())
            .usize(out_numel)
            .usize(reduce_size);
        if small {
            let block = 256u32;
            self.device.launch(
                func,
                (grid_1d(out_numel, block), 1, 1),
                (block, 1, 1),
                0,
                &mut args,
            )?;
        } else {
            let block = reduce_size.next_power_of_two().clamp(32, 1024) as u32;
            let grid = out_numel.clamp(1, 1 << 20) as u32;
            let shmem = block * (8 + 4);
            self.device
                .launch(func, (grid, 1, 1), (block, 1, 1), shmem, &mut args)?;
        }
        Ok(Some(Self::new(out, out_dtype, self.device.clone())))
    }

    pub(super) fn row_kernel_cfg(ncols: usize) -> u32 {
        ncols.next_power_of_two().clamp(32, 1024) as u32
    }

    fn require_float(&self, op: &'static str) -> Result<&'static str> {
        if !is_float(self.dtype) {
            return Err(RocmError::UnsupportedDtype {
                dtype: self.dtype,
                op,
            }
            .into());
        }
        Ok(dtype_suffix(self.dtype).unwrap())
    }

    fn ids_contiguous(ids: &Self, ids_l: &Layout) -> Result<Option<Self>> {
        if ids_l.is_contiguous() {
            Ok(None)
        } else {
            Ok(Some(ids.contiguous_copy(ids_l)?))
        }
    }
}

impl BackendStorage for RocmStorage {
    type Device = RocmDevice;

    fn try_clone(&self, _layout: &Layout) -> Result<Self> {
        let bytes = self.buf.byte_size();
        let out = self.device.alloc(bytes)?;
        unsafe {
            hip_runtime::memory::memcpy_dtod(out.as_void_ptr(), self.buf.as_void_ptr(), bytes)
                .w()?;
        }
        Ok(Self::new(out, self.dtype, self.device.clone()))
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn device(&self) -> &Self::Device {
        &self.device
    }

    fn to_cpu_storage(&self) -> Result<CpuStorage> {
        self.to_cpu()
    }

    fn affine(&self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        if let Some(sfx) = dtype_suffix(self.dtype).filter(|_| is_float(self.dtype)) {
            let name = format!("affine_{sfx}");
            if let Some(s) =
                self.launch_unary_like(layout, Module::Unary, &name, self.dtype, |a| {
                    a.f64(mul).f64(add);
                })?
            {
                return Ok(s);
            }
        }
        self.unsupported("affine", layout)
    }

    fn powf(&self, layout: &Layout, e: f64) -> Result<Self> {
        if let Some(sfx) = dtype_suffix(self.dtype).filter(|_| is_float(self.dtype)) {
            let name = format!("upowf_{sfx}");
            if let Some(s) =
                self.launch_unary_like(layout, Module::Unary, &name, self.dtype, |a| {
                    a.f64(e);
                })?
            {
                return Ok(s);
            }
        }
        self.unsupported("powf", layout)
    }

    fn elu(&self, layout: &Layout, alpha: f64) -> Result<Self> {
        if let Some(sfx) = dtype_suffix(self.dtype).filter(|_| is_float(self.dtype)) {
            let name = format!("uelu_{sfx}");
            if let Some(s) =
                self.launch_unary_like(layout, Module::Unary, &name, self.dtype, |a| {
                    a.f64(alpha);
                })?
            {
                return Ok(s);
            }
        }
        self.unsupported("elu", layout)
    }

    fn reduce_op(&self, op: ReduceOp, layout: &Layout, reduce_dims: &[usize]) -> Result<Self> {
        if let Some(s) = self.reduce_kernel(op, layout, reduce_dims)? {
            return Ok(s);
        }
        self.unsupported("reduce_op", layout)
    }

    fn cmp(&self, op: CmpOp, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        if let Some(sfx) = dtype_suffix(self.dtype) {
            let base = match op {
                CmpOp::Eq => "eq",
                CmpOp::Ne => "ne",
                CmpOp::Lt => "lt",
                CmpOp::Le => "le",
                CmpOp::Gt => "gt",
                CmpOp::Ge => "ge",
            };
            if let Some(s) =
                self.binary_like(rhs, lhs_l, rhs_l, &format!("{base}_{sfx}"), DType::U8)?
            {
                return Ok(s);
            }
        }
        self.unsupported("cmp", lhs_l)
    }

    fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self> {
        let is_dummy =
            |d: DType| matches!(d, DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0);
        if is_dummy(dtype) {
            return Err(crate::Error::UnsupportedDTypeForOp(dtype, "to_dtype").bt());
        }
        if is_dummy(self.dtype) {
            return Err(crate::Error::UnsupportedDTypeForOp(self.dtype, "to_dtype").bt());
        }
        if let (Some(src), Some(dst)) = (cast_suffix(self.dtype), cast_suffix(dtype)) {
            let name = format!("cast_{src}_{dst}");
            if let Some(s) = self.launch_unary_like(layout, Module::Cast, &name, dtype, |_| {})? {
                return Ok(s);
            }
        }
        self.unsupported("to_dtype", layout)
    }

    fn unary_impl<B: UnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        if is_float(self.dtype) {
            let sfx = dtype_suffix(self.dtype).unwrap();
            let name = format!("{}_{sfx}", B::KERNEL);
            if let Some(s) =
                self.launch_unary_like(layout, Module::Unary, &name, self.dtype, |_| {})?
            {
                return Ok(s);
            }
        }
        self.unsupported("unary_impl", layout)
    }

    fn binary_impl<B: BinaryOpT>(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        if let Some(sfx) = dtype_suffix(self.dtype) {
            let name = format!("{}_{sfx}", B::KERNEL);
            if let Some(s) = self.binary_like(rhs, lhs_l, rhs_l, &name, self.dtype)? {
                return Ok(s);
            }
        }
        self.unsupported("binary_impl", lhs_l)
    }

    fn where_cond(
        &self,
        layout: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Self> {
        let csfx = index_suffix(self.dtype);
        let tsfx = size_suffix(t.esz());
        if let (Some(csfx), Some(tsfx)) = (csfx, tsfx) {
            let info = if layout.is_contiguous() && t_l.is_contiguous() && f_l.is_contiguous() {
                Some(StridedInfo::<3>::contiguous())
            } else {
                StridedInfo::<3>::new(layout.dims(), [layout.stride(), t_l.stride(), f_l.stride()])
            };
            let name = format!("where_{csfx}_{tsfx}");
            if let (Some(info), Ok(func)) = (info, self.device.get_func(Module::Ternary, &name)) {
                check_layout(layout, self.elem_count())?;
                let n = layout.shape().elem_count();
                let out = self.device.alloc(n * t.esz())?;
                if n > 0 {
                    let mut args = LaunchArgs::new();
                    args.usize(n)
                        .words(info.to_words())
                        .ptr(self.ptr_at(layout.start_offset()))
                        .ptr(t.ptr_at(t_l.start_offset()))
                        .ptr(f.ptr_at(f_l.start_offset()))
                        .ptr(out.as_ptr());
                    let block = 256u32;
                    self.device.launch(
                        func,
                        (grid_1d(n, block), 1, 1),
                        (block, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
                return Ok(Self::new(out, t.dtype, self.device.clone()));
            }
        }
        self.unsupported("where", layout)
    }

    fn conv1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        self.conv1d_impl(l, kernel, kernel_l, params)
    }

    fn conv_transpose1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        self.conv_transpose1d_impl(l, kernel, kernel_l, params)
    }

    fn conv2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        self.conv2d_impl(l, kernel, kernel_l, params)
    }

    fn conv_transpose2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Self> {
        self.conv_transpose2d_impl(l, kernel, kernel_l, params)
    }

    fn avg_pool2d(&self, l: &Layout, k: (usize, usize), s: (usize, usize)) -> Result<Self> {
        self.avg_pool2d_impl(l, k, s)
    }

    fn max_pool2d(&self, l: &Layout, k: (usize, usize), s: (usize, usize)) -> Result<Self> {
        self.max_pool2d_impl(l, k, s)
    }

    fn upsample_nearest1d(&self, l: &Layout, sz: usize) -> Result<Self> {
        self.upsample_nearest1d_impl(l, sz)
    }

    fn upsample_nearest2d(&self, l: &Layout, h: usize, w: usize) -> Result<Self> {
        self.upsample_nearest2d_impl(l, h, w)
    }

    fn upsample_bilinear2d(
        &self,
        l: &Layout,
        h: usize,
        w: usize,
        align_corners: bool,
        scale_h: Option<f64>,
        scale_w: Option<f64>,
    ) -> Result<Self> {
        self.upsample_bilinear2d_impl(l, h, w, align_corners, scale_h, scale_w)
    }

    fn gather(&self, l: &Layout, ids: &Self, ids_l: &Layout, dim: usize) -> Result<Self> {
        self.gather_impl(l, ids, ids_l, dim)
    }

    fn scatter_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        self.scatter_set_impl(l, ids, ids_l, src, src_l, dim)
    }

    fn scatter_add_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        self.scatter_add_set_impl(l, ids, ids_l, src, src_l, dim)
    }

    fn index_select(&self, ids: &Self, l: &Layout, ids_l: &Layout, dim: usize) -> Result<Self> {
        self.index_select_impl(ids, l, ids_l, dim)
    }

    fn index_add(
        &self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        self.index_add_impl(l, ids, ids_l, src, src_l, dim)
    }

    fn matmul(
        &self,
        rhs: &Self,
        (b, m, n, k): (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        self.matmul_impl(rhs, (b, m, n, k), lhs_l, rhs_l)
    }

    fn copy_strided_src(&self, dst: &mut Self, dst_offset: usize, src_l: &Layout) -> Result<()> {
        if dst.dtype != self.dtype {
            crate::bail!(
                "rocm copy_strided_src dtype mismatch {:?} {:?}",
                self.dtype,
                dst.dtype
            )
        }
        self.device.set_current()?;
        if !self.device.same_device(&dst.device) {
            crate::bail!("cross-device ROCm copy")
        }
        check_layout(src_l, self.elem_count())?;
        let n = src_l.shape().elem_count();
        if dst_offset
            .checked_add(n)
            .is_none_or(|x| x > dst.elem_count())
        {
            crate::bail!("ROCm destination out of bounds")
        }
        if n == 0 {
            return Ok(());
        }
        let esz = self.esz();
        if src_l.is_contiguous() {
            unsafe {
                hip_runtime::memory::memcpy_dtod(
                    dst.ptr_at_mut(dst_offset) as *mut c_void,
                    self.ptr_at(src_l.start_offset()) as *const c_void,
                    n * esz,
                )
                .w()?;
            }
            return Ok(());
        }
        let tsfx = size_suffix(esz);
        let info = info1(src_l);
        if let (Some(tsfx), Some(info)) = (tsfx, info) {
            let func = self
                .device
                .get_func(Module::Fill, &format!("copy_strided_{tsfx}"))?;
            let mut args = LaunchArgs::new();
            args.usize(n)
                .words(info.to_words())
                .ptr(self.ptr_at(src_l.start_offset()))
                .ptr(dst.ptr_at_mut(dst_offset));
            let block = 256u32;
            return self.device.launch(
                func,
                (grid_1d(n, block), 1, 1),
                (block, 1, 1),
                0,
                &mut args,
            );
        }
        self.unsupported("copy", src_l)
    }

    fn copy2d(
        &self,
        dst: &mut Self,
        d1: usize,
        d2: usize,
        src_stride1: usize,
        dst_stride1: usize,
        src_offset: usize,
        dst_offset: usize,
    ) -> Result<()> {
        if dst.dtype != self.dtype {
            crate::bail!(
                "rocm copy2d dtype mismatch {:?} {:?}",
                self.dtype,
                dst.dtype
            )
        }
        if d1 == 0 || d2 == 0 {
            return Ok(());
        }
        let esz = self.esz();
        self.device.set_current()?;
        if !self.device.same_device(&dst.device) {
            crate::bail!("cross-device ROCm copy")
        }
        for (offset, stride, cap) in [
            (src_offset, src_stride1, self.elem_count()),
            (dst_offset, dst_stride1, dst.elem_count()),
        ] {
            if (d1 - 1)
                .checked_mul(stride)
                .and_then(|x| x.checked_add(offset))
                .and_then(|x| x.checked_add(d2))
                .is_none_or(|x| x > cap)
            {
                crate::bail!("ROCm copy2d out of bounds")
            }
        }
        if (src_stride1 == d2 && dst_stride1 == d2) || d1 == 1 {
            unsafe {
                hip_runtime::memory::memcpy_dtod(
                    dst.ptr_at_mut(dst_offset) as *mut c_void,
                    self.ptr_at(src_offset) as *const c_void,
                    d1 * d2 * esz,
                )
                .w()?;
            }
            return Ok(());
        }
        let tsfx = match size_suffix(esz) {
            Some(s) => s,
            None => crate::bail!("rocm copy2d: unsupported element size {esz}"),
        };
        let func = self
            .device
            .get_func(Module::Fill, &format!("copy2d_{tsfx}"))?;
        let mut args = LaunchArgs::new();
        args.ptr(self.ptr_at(src_offset))
            .ptr(dst.ptr_at_mut(dst_offset))
            .usize(d1)
            .usize(d2)
            .usize(src_stride1)
            .usize(dst_stride1);
        let block = 256u32;
        self.device.launch(
            func,
            (grid_1d(d1 * d2, block), 1, 1),
            (block, 1, 1),
            0,
            &mut args,
        )
    }

    fn const_set(&mut self, s: crate::scalar::Scalar, l: &Layout) -> Result<()> {
        let n = l.shape().elem_count();
        if n == 0 {
            return Ok(());
        }
        let tsfx = size_suffix(self.esz());
        let info = info1(l);
        if let (Some(tsfx), Some(info), true) = (tsfx, info, s.dtype() == self.dtype) {
            let func = self
                .device
                .get_func(Module::Fill, &format!("const_set_{tsfx}"))?;
            let mut args = LaunchArgs::new();
            args.usize(n)
                .words(info.to_words())
                .bits(scalar_bits(s))
                .ptr(self.ptr_at_mut(l.start_offset()));
            let block = 256u32;
            return self.device.launch(
                func,
                (grid_1d(n, block), 1, 1),
                (block, 1, 1),
                0,
                &mut args,
            );
        }
        self.unsupported("const_set", l)
    }
}

pub(crate) fn check_layout(l: &Layout, capacity: usize) -> Result<()> {
    if l.dims().contains(&0) {
        return Ok(());
    }
    let end = l
        .dims()
        .iter()
        .zip(l.stride())
        .try_fold(l.start_offset(), |sum, (&n, &step)| {
            sum.checked_add((n - 1).checked_mul(step)?)
        });
    if end.is_none_or(|x| x >= capacity) {
        crate::bail!("invalid ROCm span {l:?} for {capacity} elements")
    }
    Ok(())
}
