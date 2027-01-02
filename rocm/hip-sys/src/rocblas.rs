// Adapted for the Candle TTS fork from Qntology 70bb874. See rocm/NOTICE.
//! rocBLAS FFI bindings.

use std::ffi::c_void;
use std::os::raw::c_int;

pub type rocblas_handle = *mut c_void;
pub type rocblas_status = c_int;
pub type rocblas_datatype = c_int;
pub type rocblas_gemm_algo = c_int;

pub const ROCBLAS_STATUS_SUCCESS: rocblas_status = 0;

pub const rocblas_datatype_f16_r: rocblas_datatype = 150;
pub const rocblas_datatype_f32_r: rocblas_datatype = 151;
pub const rocblas_datatype_f64_r: rocblas_datatype = 152;
pub const rocblas_datatype_bf16_r: rocblas_datatype = 168;

pub const rocblas_gemm_algo_standard: rocblas_gemm_algo = 0;

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub enum rocblas_operation {
    rocblas_operation_none = 111,
    rocblas_operation_transpose = 112,
    rocblas_operation_conjugate_transpose = 113,
}

// Keep the library loaded for the lifetime of all handles. Resolve every
// symbol before creating a handle, so a partial SDK cannot start a GEMM.
macro_rules! api {
 ($(pub fn $name:ident($($arg:ident:$ty:ty),* $(,)?) -> rocblas_status;)+) => {
 struct Api{
   _library:libloading::Library,
   $($name:unsafe extern "C" fn($($ty),*)->rocblas_status,)+
 }
 impl Api {
   fn open()->Option<Self>{
     let root=std::path::PathBuf::from(std::env::var_os("ROCM_PATH")?);
     if !root.is_absolute(){return None}
     let path=root.join(if cfg!(windows){"bin/rocblas.dll"}else{"lib/librocblas.so"});
     // SAFETY: ROCM_PATH must name the trusted SDK selected for the process.
     unsafe {
       let lib=libloading::Library::new(path).ok()?;
       Some(Self{$($name:*lib.get(concat!(stringify!($name),"\0").as_bytes()).ok()?,)+_library:lib})
     }
   }
 }
 static API:std::sync::OnceLock<Option<Api>>=std::sync::OnceLock::new();
 $(
 /// # Safety
 /// The caller must uphold the corresponding rocBLAS C API contract.
 pub unsafe fn $name($($arg:$ty),*)->rocblas_status{
   let Some(api)=API.get_or_init(Api::open) else{return 2};
   (api.$name)($($arg),*)
 }
 )+
 }
}
api! {
    pub fn rocblas_set_stream(handle: rocblas_handle, stream: *mut c_void) -> rocblas_status;
    pub fn rocblas_create_handle(handle: *mut rocblas_handle) -> rocblas_status;
    pub fn rocblas_destroy_handle(handle: rocblas_handle) -> rocblas_status;

    pub fn rocblas_sgemm(
        handle: rocblas_handle,
        trans_a: rocblas_operation,
        trans_b: rocblas_operation,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const f32,
        a: *const c_void,
        lda: c_int,
        b: *const c_void,
        ldb: c_int,
        beta: *const f32,
        c: *mut c_void,
        ldc: c_int,
    ) -> rocblas_status;

    pub fn rocblas_sgemm_strided_batched(
        handle: rocblas_handle,
        trans_a: rocblas_operation,
        trans_b: rocblas_operation,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const f32,
        a: *const c_void,
        lda: c_int,
        stride_a: i64,
        b: *const c_void,
        ldb: c_int,
        stride_b: i64,
        beta: *const f32,
        c: *mut c_void,
        ldc: c_int,
        stride_c: i64,
        batch_count: c_int,
    ) -> rocblas_status;

    pub fn rocblas_dgemm_strided_batched(
        handle: rocblas_handle,
        trans_a: rocblas_operation,
        trans_b: rocblas_operation,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const f64,
        a: *const c_void,
        lda: c_int,
        stride_a: i64,
        b: *const c_void,
        ldb: c_int,
        stride_b: i64,
        beta: *const f64,
        c: *mut c_void,
        ldc: c_int,
        stride_c: i64,
        batch_count: c_int,
    ) -> rocblas_status;

    pub fn rocblas_gemm_strided_batched_ex(
        handle: rocblas_handle,
        trans_a: rocblas_operation,
        trans_b: rocblas_operation,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_void,
        a: *const c_void,
        a_type: rocblas_datatype,
        lda: c_int,
        stride_a: i64,
        b: *const c_void,
        b_type: rocblas_datatype,
        ldb: c_int,
        stride_b: i64,
        beta: *const c_void,
        c: *const c_void,
        c_type: rocblas_datatype,
        ldc: c_int,
        stride_c: i64,
        d: *mut c_void,
        d_type: rocblas_datatype,
        ldd: c_int,
        stride_d: i64,
        batch_count: c_int,
        compute_type: rocblas_datatype,
        algo: rocblas_gemm_algo,
        solution_index: i32,
        flags: u32,
    ) -> rocblas_status;
}
