//! Direct non-variadic OpenVINO C API wrappers shared by Wav2Lip, Silero VAD, and SenseVoice ASR
//! (`openvino-sys 0.11.2` misdeclares variadic `ov_core_set_property` as non-variadic, which segfaults on macOS ARM64).
use anyhow::{bail, Result};
use openvino::Tensor;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::null_mut;

#[repr(C)]
struct OvProperty {
    key: *const c_char,
    value: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct OvDimension {
    min: i64,
    max: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct OvPartialShape {
    rank: OvDimension,
    dims: *mut OvDimension,
}

#[repr(C)]
struct OvShape {
    rank: i64,
    dims: *mut i64,
}

#[link(name = "openvino_c")]
unsafe extern "C" {
    fn ov_core_create(core: *mut *mut c_void) -> i32;
    fn ov_core_free(core: *mut c_void);
    fn ov_core_set_properties(core: *const c_void, dev: *const c_char, n: usize, props: *const OvProperty) -> i32;
    fn ov_core_read_model(core: *const c_void, xml: *const c_char, bin: *const c_char, model: *mut *mut c_void) -> i32;
    fn ov_core_compile_model_props(core: *const c_void, model: *const c_void, dev: *const c_char, n: usize, props: *const OvProperty, out: *mut *mut c_void) -> i32;
    fn ov_core_compile_model_from_file_props(core: *const c_void, xml: *const c_char, dev: *const c_char, n: usize, props: *const OvProperty, out: *mut *mut c_void) -> i32;
    fn ov_model_free(model: *mut c_void);
    fn ov_model_reshape(model: *const c_void, names: *const *const c_char, shapes: *const OvPartialShape, n: usize) -> i32;
    fn ov_model_reshape_single_input(model: *const c_void, shape: OvPartialShape) -> i32;
    fn ov_partial_shape_create_static(rank: i64, dims: *const i64, out: *mut OvPartialShape) -> i32;
    fn ov_partial_shape_free(shape: *mut OvPartialShape);
    fn ov_compiled_model_create_infer_request(cm: *const c_void, req: *mut *mut c_void) -> i32;
    fn ov_compiled_model_free(cm: *mut c_void);
    fn ov_infer_request_set_tensor(req: *mut c_void, name: *const c_char, t: *const c_void) -> i32;
    fn ov_infer_request_set_input_tensor(req: *mut c_void, t: *const c_void) -> i32;
    fn ov_infer_request_get_tensor(req: *mut c_void, name: *const c_char, t: *mut *mut c_void) -> i32;
    fn ov_infer_request_get_output_tensor_by_index(req: *mut c_void, idx: usize, t: *mut *mut c_void) -> i32;
    fn ov_infer_request_infer(req: *mut c_void) -> i32;
    fn ov_infer_request_free(req: *mut c_void);
    fn ov_tensor_create(element_type: u32, shape: OvShape, tensor: *mut *mut c_void) -> i32;
    fn ov_tensor_data(t: *const c_void, data: *mut *mut c_void) -> i32;
    fn ov_tensor_get_size(t: *const c_void, n: *mut usize) -> i32;
    fn ov_tensor_free(t: *mut c_void);
    fn ov_get_last_err_msg() -> *const c_char;
}

fn ck(s: i32, what: &str) -> Result<()> {
    if s != 0 {
        let detail = unsafe {
            let p = ov_get_last_err_msg();
            if p.is_null() { None } else { CStr::from_ptr(p).to_str().ok().map(str::trim).filter(|m| !m.is_empty()) }
        };
        match detail {
            Some(msg) => bail!("{what} failed (ov_status {s}): {msg}"),
            None => bail!("{what} failed (ov_status {s})"),
        }
    }
    Ok(())
}

struct PartialShape(OvPartialShape);
impl PartialShape {
    fn new_static(dims: &[i64]) -> Result<Self> {
        let mut ps = OvPartialShape { rank: OvDimension { min: 0, max: 0 }, dims: null_mut() };
        ck(unsafe { ov_partial_shape_create_static(dims.len() as i64, dims.as_ptr(), &mut ps) }, "ov_partial_shape_create_static")?;
        Ok(Self(ps))
    }
}
impl Drop for PartialShape {
    fn drop(&mut self) {
        unsafe { ov_partial_shape_free(&mut self.0) }
    }
}

pub struct Core(*mut c_void);
impl Core {
    pub fn new() -> Result<Self> {
        let mut p = null_mut();
        ck(unsafe { ov_core_create(&mut p) }, "ov_core_create")?;
        Ok(Self(p))
    }

    pub fn set_property(&self, device: &str, key: &CStr, value: &str) -> Result<()> {
        let (dev, val) = (CString::new(device)?, CString::new(value)?);
        let prop = OvProperty { key: key.as_ptr(), value: val.as_ptr() as *const c_void };
        ck(unsafe { ov_core_set_properties(self.0, dev.as_ptr(), 1, &prop) }, "ov_core_set_properties")
    }

    pub fn configure(&self, device: &str, cache_dir: Option<&str>) {
        if let Some(dir) = cache_dir.filter(|s| !s.is_empty()) {
            let _ = std::fs::create_dir_all(dir);
            if let Err(e) = self.set_property(device, c"CACHE_DIR", dir) {
                crate::log!("openvino {device} CACHE_DIR ignored: {e}");
            }
        }
        let hint = crate::env("OV_HINT", "LATENCY");
        if !hint.is_empty() {
            if let Err(e) = self.set_property(device, c"PERFORMANCE_HINT", &hint) {
                crate::log!("openvino {device} PERFORMANCE_HINT={hint} ignored: {e}");
            }
        }
    }

    pub fn read_model(&self, xml: &str, bin: &str) -> Result<Model> {
        let (x, b) = (CString::new(xml)?, CString::new(bin)?);
        let mut p = null_mut();
        ck(unsafe { ov_core_read_model(self.0, x.as_ptr(), b.as_ptr(), &mut p) }, "ov_core_read_model")?;
        Ok(Model(p))
    }

    pub fn compile_model(&self, model: &Model, device: &str) -> Result<CompiledModel> {
        let dev = CString::new(device)?;
        let mut p = null_mut();
        ck(unsafe { ov_core_compile_model_props(self.0, model.0, dev.as_ptr(), 0, std::ptr::null(), &mut p) }, "ov_core_compile_model_props")?;
        Ok(CompiledModel(p))
    }

    pub fn compile_model_from_file(&self, path: &str, device: &str) -> Result<CompiledModel> {
        let (x, dev) = (CString::new(path)?, CString::new(device)?);
        let mut p = null_mut();
        ck(unsafe { ov_core_compile_model_from_file_props(self.0, x.as_ptr(), dev.as_ptr(), 0, std::ptr::null(), &mut p) }, "ov_core_compile_model_from_file_props")?;
        Ok(CompiledModel(p))
    }
}
impl Drop for Core {
    fn drop(&mut self) {
        unsafe { ov_core_free(self.0) }
    }
}

pub struct Model(*mut c_void);
impl Model {
    pub fn reshape_single_static(&self, dims: &[i64]) -> Result<()> {
        let ps = PartialShape::new_static(dims)?;
        ck(unsafe { ov_model_reshape_single_input(self.0, ps.0) }, "ov_model_reshape_single_input")
    }

    pub fn reshape_named_static(&self, inputs: &[(&CStr, &[i64])]) -> Result<()> {
        let shapes: Vec<PartialShape> = inputs.iter().map(|(_, d)| PartialShape::new_static(d)).collect::<Result<_>>()?;
        let names: Vec<*const c_char> = inputs.iter().map(|(n, _)| n.as_ptr()).collect();
        let raw: Vec<OvPartialShape> = shapes.iter().map(|s| s.0).collect();
        ck(unsafe { ov_model_reshape(self.0, names.as_ptr(), raw.as_ptr(), inputs.len()) }, "ov_model_reshape")
    }
}
impl Drop for Model {
    fn drop(&mut self) {
        unsafe { ov_model_free(self.0) }
    }
}

pub struct CompiledModel(*mut c_void);
unsafe impl Send for CompiledModel {}
impl CompiledModel {
    pub fn create_infer_request(&self) -> Result<InferRequest> {
        let mut p = null_mut();
        ck(unsafe { ov_compiled_model_create_infer_request(self.0, &mut p) }, "ov_compiled_model_create_infer_request")?;
        Ok(InferRequest(p))
    }
}
impl Drop for CompiledModel {
    fn drop(&mut self) {
        unsafe { ov_compiled_model_free(self.0) }
    }
}

pub struct InferRequest(*mut c_void);
unsafe impl Send for InferRequest {}
impl InferRequest {
    pub fn set_tensor(&mut self, name: &CStr, tensor: &Tensor) -> Result<()> {
        ck(unsafe { ov_infer_request_set_tensor(self.0, name.as_ptr(), tensor.as_c_ptr() as *const c_void) }, "ov_infer_request_set_tensor")
    }

    pub fn set_raw_tensor(&mut self, name: &CStr, tensor: &ScalarI64) -> Result<()> {
        ck(unsafe { ov_infer_request_set_tensor(self.0, name.as_ptr(), tensor.0) }, "ov_infer_request_set_tensor")
    }

    pub fn set_input_tensor(&mut self, tensor: &Tensor) -> Result<()> {
        ck(unsafe { ov_infer_request_set_input_tensor(self.0, tensor.as_c_ptr() as *const c_void) }, "ov_infer_request_set_input_tensor")
    }

    pub fn infer(&mut self) -> Result<()> {
        ck(unsafe { ov_infer_request_infer(self.0) }, "ov_infer_request_infer")
    }

    pub fn get_tensor(&self, name: &CStr) -> Result<OutTensor> {
        let mut p = null_mut();
        ck(unsafe { ov_infer_request_get_tensor(self.0, name.as_ptr(), &mut p) }, "ov_infer_request_get_tensor")?;
        Ok(OutTensor(p))
    }

    pub fn get_output_tensor_by_index(&self, idx: usize) -> Result<OutTensor> {
        let mut p = null_mut();
        ck(unsafe { ov_infer_request_get_output_tensor_by_index(self.0, idx, &mut p) }, "ov_infer_request_get_output_tensor_by_index")?;
        Ok(OutTensor(p))
    }
}
impl Drop for InferRequest {
    fn drop(&mut self) {
        unsafe { ov_infer_request_free(self.0) }
    }
}

pub struct OutTensor(*mut c_void);
impl OutTensor {
    pub fn as_f32(&self) -> Result<&[f32]> {
        let (mut data, mut n) = (null_mut(), 0usize);
        ck(unsafe { ov_tensor_data(self.0, &mut data) }, "ov_tensor_data")?;
        ck(unsafe { ov_tensor_get_size(self.0, &mut n) }, "ov_tensor_get_size")?;
        if n == 0 {
            return Ok(&[]);
        }
        Ok(unsafe { std::slice::from_raw_parts(data as *const f32, n) })
    }
}
impl Drop for OutTensor {
    fn drop(&mut self) {
        unsafe { ov_tensor_free(self.0) }
    }
}

/// 0-D scalar I64 tensor (`openvino::Shape::new(&[])` rejects empty slices).
pub struct ScalarI64(*mut c_void);
unsafe impl Send for ScalarI64 {}
impl ScalarI64 {
    pub fn new(value: i64) -> Result<Self> {
        let mut p = null_mut();
        const OV_I64: u32 = 10; // ov_element_type_e::I64
        ck(unsafe { ov_tensor_create(OV_I64, OvShape { rank: 0, dims: null_mut() }, &mut p) }, "ov_tensor_create")?;
        let mut data = null_mut();
        if let Err(e) = ck(unsafe { ov_tensor_data(p, &mut data) }, "ov_tensor_data") {
            unsafe { ov_tensor_free(p) };
            return Err(e);
        }
        unsafe { *(data as *mut i64) = value };
        Ok(Self(p))
    }
}
impl Drop for ScalarI64 {
    fn drop(&mut self) {
        unsafe { ov_tensor_free(self.0) }
    }
}
