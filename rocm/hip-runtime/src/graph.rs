//! Thread-local routing for single-device, fixed-address HIP graph capture.
use crate::{
    blas::RocBlas,
    error::{check_hip, HipError, Result},
    memory::DeviceBuffer,
};
use hip_sys::hip_runtime::*;
use std::{
    cell::{Cell, RefCell},
    ffi::c_void,
    ptr::null_mut,
    rc::Rc,
};
thread_local! {
    static STREAM: Cell<hipStream_t> = const { Cell::new(null_mut()) };
    static BLAS: RefCell<Option<Rc<RocBlas>>> = const { RefCell::new(None) };
    static KEEP: RefCell<Vec<DeviceBuffer<u8>>> = const { RefCell::new(Vec::new()) };
}
pub(crate) fn stream() -> hipStream_t {
    STREAM.try_with(Cell::get).unwrap_or(null_mut())
}
pub fn capturing() -> bool {
    !stream().is_null()
}
pub fn blas() -> Option<Rc<RocBlas>> {
    BLAS.with(|b| b.borrow().clone())
}
pub(crate) fn retain(b: DeviceBuffer<u8>) {
    KEEP.with(|v| v.borrow_mut().push(b))
}
/// Single-threaded executable. The BLAS handle and captured allocations
/// must remain alive until the last launch has drained.
pub struct Graph {
    stream: hipStream_t,
    graph: *mut c_void,
    exec: *mut c_void,
    handle: Option<Rc<RocBlas>>,
    buffers: Vec<DeviceBuffer<u8>>,
    recording: bool,
    device: i32,
}
impl Graph {
    /// # Safety
    /// Only capture fixed-shape, single-thread device work. All external allocations
    /// must remain stable until graph destruction. Host uploads must be constants.
    pub unsafe fn record<T, E: From<HipError>>(
        use_blas: bool,
        operation: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<(Self, T), E> {
        if capturing() {
            return Err(HipError::HipRuntimeError {
                code: 1,
                msg: "nested HIP capture".into(),
            }
            .into());
        }
        let mut device = 0;
        check_hip(hipGetDevice(&mut device))?;
        let mut g = Self {
            stream: null_mut(),
            graph: null_mut(),
            exec: null_mut(),
            handle: None,
            buffers: Vec::new(),
            recording: false,
            device,
        };
        check_hip(hipStreamCreateWithFlags(
            &mut g.stream,
            hipStreamNonBlocking,
        ))?;
        if use_blas {
            let b = RocBlas::new()?;
            b.bind_capture(g.stream)?;
            g.handle = Some(Rc::new(b));
        }
        // Relaxed mode permits ordered allocation and immutable parameter
        // uploads on the default stream. Launches replay on that same stream.
        const CAPTURE_RELAXED: i32 = 2;
        check_hip(hipStreamBeginCapture(g.stream, CAPTURE_RELAXED))?;
        g.recording = true;
        STREAM.with(|s| s.set(g.stream));
        BLAS.with(|b| b.replace(g.handle.clone()));
        let result = operation()?;
        check_hip(g.finish())?;
        check_hip(hipGraphInstantiate(
            &mut g.exec,
            g.graph,
            null_mut(),
            null_mut(),
            0,
        ))?;
        Ok((g, result))
    }
    unsafe fn finish(&mut self) -> i32 {
        STREAM.with(|s| s.set(null_mut()));
        BLAS.with(|b| b.replace(None));
        self.buffers = KEEP.with(RefCell::take);
        self.recording = false;
        hipStreamEndCapture(self.stream, &mut self.graph)
    }
    /// # Safety
    /// The caller must bind the recording device and preserve every captured address.
    pub unsafe fn launch(&mut self) -> Result<()> {
        check_hip(hipGraphLaunch(self.exec, null_mut()))
    }
}
impl Drop for Graph {
    fn drop(&mut self) {
        unsafe {
            let mut old = 0;
            hipGetDevice(&mut old);
            hipSetDevice(self.device);
            if self.recording {
                self.finish();
            }
            if !self.exec.is_null() {
                hipStreamSynchronize(null_mut());
                hipGraphExecDestroy(self.exec);
            }
            if !self.graph.is_null() {
                hipGraphDestroy(self.graph);
            }
            self.handle.take();
            if !self.stream.is_null() {
                hipStreamDestroy(self.stream);
            }
            hipSetDevice(old);
        }
    }
}
