//! Safe bindings to libaji's still-image ABI (`aji_image.h`, API version 1, from
//! the-database/animejanai-inference ≥ v0.18.0), loaded **at runtime** with
//! `libloading` — nothing links an inference runtime, so a build carries none of
//! it until a directory with `aji.dll` / `libaji.so` (plus its backends and their
//! runtimes) is pointed at.
//!
//! Ownership follows the C API: an [`Aji`] (the loaded library) opens
//! [`Context`]s (a backend on a device), which load [`Model`]s (an ONNX file at a
//! fixed tile size). Each handle keeps its parents alive, so they can be dropped
//! in any order; the last drop releases the C object.
//!
//! ```no_run
//! # use std::path::Path;
//! use yosh_image::aji::{Aji, Backend, ContextParams, LoadParams, Pixels, PixelsMut, Upscaled};
//! let aji = Aji::load(Path::new("addon"))?;
//! let dev = aji.devices(Backend::DirectMl)?.into_iter().next().ok_or("no GPU")?;
//! let ctx = aji.context(&ContextParams { backend: Backend::DirectMl, device_id: dev.id, ..Default::default() })?;
//! let model = ctx.load_model(&LoadParams::new(Path::new("model.onnx")))?; // blocks through a TRT build
//! let s = model.info()?.scale;
//! let (w, h) = (100u32, 80u32);
//! let input = vec![0u8; (w * h) as usize];
//! let mut out = vec![0u8; (w * s * h * s) as usize];
//! let done = model.upscale(
//!     Pixels::packed(w, h, 1, &input),
//!     PixelsMut::packed(w * s, h * s, 1, &mut out),
//!     None,
//! )?;
//! assert!(matches!(done, Upscaled::Done));
//! # Ok::<(), String>(())
//! ```

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use libloading::Library;

const API_VERSION: u32 = 1;
const LOAD_ASYNC_BUILD: c_int = 1;
const LOAD_EVEN_TILES: c_int = 2;
const OK: c_int = 0;
const CANCELLED: c_int = -4;
const STATE_READY: c_int = 0;
const STATE_BUILDING: c_int = 1;

/// Inference backend (`enum aji_img_backend`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Backend {
    /// The CUDA backend (`AJI_IMG_TENSORRT`): libaji's native CUDA kernels for the models
    /// they run, TensorRT engines for the rest. Without TensorRT, libaji (v0.35.1+) serves it
    /// from `aji_cuda` alone (native kernels only, compute capability 8.0+, the NVIDIA driver
    /// and nothing else), and a model the kernels can't run fails to load
    /// ([`is_native_unsupported`]). libaji's explicit `AJI_IMG_CUDA` (6) isn't a variant here:
    /// this value covers it and keeps working with an older libaji.
    #[default]
    TensorRt = 1,
    /// Windows only.
    DirectMl = 2,
    /// TensorRT for RTX (`aji_trtrtx`, libaji ≥ v0.19.0; Windows only): engines
    /// build in-process in about a second, with no
    /// `trtexec`. Older libaji, or one without `aji_trtrtx.dll` and its runtime,
    /// rejects it ([`Aji::devices`] errors), and there is no automatic fallback:
    /// callers retry on [`Backend::TensorRt`] themselves.
    TensorRtRtx = 3,
    /// libaji's native kernels on Vulkan (`AJI_IMG_VULKAN`, `aji_vk`): Linux and Android GPUs
    /// without the CUDA path. Android ships it in the APK.
    Vulkan = 4,
    /// libaji's native kernels on Metal (`AJI_IMG_METAL`, macOS and iPadOS): `aji_metal`, which
    /// implements the image ABI itself, so [`Aji::load`] can open it directly where no libaji
    /// dispatcher is installed (iPadOS bundles it).
    Metal = 5,
    /// The Hexagon NPU of Snapdragon SoCs through Qualcomm's QNN (`AJI_IMG_QNN`, `aji_qnn`,
    /// Android): each model a graph built on the device the first time (tens of seconds) and
    /// cached.
    Qnn = 7,
}

impl Backend {
    /// The name users see ("TensorRT", "DirectML", "TensorRT-RTX").
    pub fn label(self) -> &'static str {
        match self {
            Backend::TensorRt => "TensorRT",
            Backend::DirectMl => "DirectML",
            Backend::TensorRtRtx => "TensorRT-RTX",
            Backend::Vulkan => "Vulkan",
            Backend::Metal => "Metal",
            Backend::Qnn => "QNN",
        }
    }

    /// Whether this backend runs on CUDA (the TensorRT family).
    pub fn is_cuda(self) -> bool {
        matches!(self, Backend::TensorRt | Backend::TensorRtRtx)
    }

    /// The name an app shows for what upscales: "CUDA" ([`Backend::TensorRt`]: the native
    /// kernels, TensorRT engines for the rest), "CUDA (TensorRT-RTX)", "DirectML". Logs, engine
    /// builds and the memory records keep [`Backend::label`].
    pub fn display_name(self) -> &'static str {
        match self {
            Backend::TensorRt => "CUDA",
            Backend::DirectMl => "DirectML",
            Backend::TensorRtRtx => "CUDA (TensorRT-RTX)",
            Backend::Vulkan => "Vulkan",
            Backend::Metal => "Metal",
            Backend::Qnn => "NPU",
        }
    }
}

/// Whether a model's load error is libaji's for a model its native kernels can't run on the CUDA
/// backend without TensorRT (`aji_cuda`, libaji v0.35.1+): "the native kernels can't run this
/// model (...) and this backend (aji_cuda) has no TensorRT". Installing TensorRT fixes it; any
/// other error (a file that can't be read, say) is the model's own.
pub fn is_native_unsupported(err: &str) -> bool {
    err.contains("the native kernels can't run this model") && err.contains("has no TensorRT")
}

/// Whether the system loader finds the library `name` (loaded and unloaded again): e.g. a
/// system TensorRT's `libnvinfer.so.11`. On Windows this is the default DLL search, PATH
/// included, which isn't where libaji looks for TensorRT's DLLs: don't use it for those.
pub fn library_loads(name: &str) -> bool {
    // SAFETY: only for vendor libraries whose initializers set up their own state.
    unsafe { libloading::Library::new(name) }.is_ok()
}

/// libaji's reason in an [`is_native_unsupported`] error (the text in the parentheses after
/// "can't run this model"), or `None` when it has none.
pub fn native_unsupported_reason(err: &str) -> Option<&str> {
    if !is_native_unsupported(err) {
        return None;
    }
    let start = err.find("can't run this model (")? + "can't run this model (".len();
    let mut depth = 1;
    for (i, c) in err[start..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(err[start..start + i].trim()).filter(|r| !r.is_empty());
                }
            }
            _ => {}
        }
    }
    None
}

/// A device a backend can run on (`aji_img_device`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    /// Stable across runs: the PCI domain/bus/device, the same value on every
    /// backend on single-PCI-segment (desktop) systems (DirectML falls back to
    /// the adapter LUID if Windows reports no address). Pass to
    /// [`ContextParams::device_id`].
    pub id: u64,
    pub name: String,
    pub vram_bytes: u64,
    /// CUDA compute capability (TensorRT, TensorRT-RTX); `None` for DirectML.
    pub compute_capability: Option<(i32, i32)>,
}

/// A model's state ([`Model::state`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelState {
    Ready,
    /// A TensorRT engine is building in the background ([`LoadParams::async_build`]).
    Building,
    /// See [`Context::last_error`].
    Failed,
}

/// What a ready model does ([`Model::info`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    /// Output = `scale` × input, both axes.
    pub scale: u32,
    /// The model's own channel counts (1 or 3).
    pub in_channels: u32,
    pub out_channels: u32,
    /// The effective tile and overlap, in input pixels.
    pub tile_w: u32,
    pub tile_h: u32,
    pub overlap: u32,
}

/// Whether `err`, from [`Context::load_model`], [`Model::info`] or
/// [`Model::upscale`], says the GPU ran out of memory. libaji (after v0.25.0)
/// reports that as "out of GPU memory: …" or "out of GPU memory loading …", with
/// what was needed and how much is free, and a model's own buffers as "out of
/// memory for …". The image ABI has no status code at load (`aji_img_load`
/// returns NULL and a message), so the message is the signal. Another backend on
/// the same GPU would need more memory, not less: don't fall back on this.
pub fn is_out_of_memory(err: &str) -> bool {
    err.starts_with("out of GPU memory") || err.starts_with("out of memory for ")
}

/// GPU memory in bytes, from libaji 0.28.0 ([`Context::memory`], [`Model::memory`]), for sizing
/// tiles to fit: a model's activations and buffers grow with its tile's area.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    /// What can still be allocated on the device now: libaji's figure, or on an NVIDIA GPU NVML's
    /// if lower (on Windows libaji's leaves out other processes' memory).
    pub device_free: u64,
    pub device_total: u64,
    /// What the context holds for all its models (CUDA backends; 0 on DirectML): one activation
    /// buffer as large as the largest loaded model's need, and the GPU tiling scratch.
    pub ctx_activations: u64,
    pub ctx_scratch: u64,
    /// A ready model's weights (an estimate on DirectML), the activations its tile needs (with
    /// even tiles, its largest), and its tile input/output buffers. 0 without a model.
    pub model_weights: u64,
    pub model_activations: u64,
    pub model_buffers: u64,
    /// The model's activations are in `ctx_activations` (CUDA), not held by the model (DirectML).
    pub activations_shared: bool,
}

/// How [`Model::upscale`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Upscaled {
    Done,
    /// The progress callback asked to stop.
    Cancelled,
}

// ---------------- the C ABI ----------------

#[repr(C)]
struct RawDevice {
    id: u64,
    name: [c_char; 128],
    vram_bytes: u64,
    sm_major: c_int,
    sm_minor: c_int,
}

type LogFn = extern "C" fn(*mut c_void, c_int, *const c_char);
type ProgressFn = extern "C" fn(*mut c_void, c_int, c_int) -> c_int;

#[repr(C)]
struct RawCreateParams {
    api_version: u32,
    backend: c_int,
    device_id: u64,
    cache_dir: *const c_char,
    trtexec: *const c_char,
    trtexec_env: *const c_char,
    log: Option<LogFn>,
    log_opaque: *mut c_void,
}

#[repr(C)]
struct RawModelParams {
    onnx_path: *const c_char,
    tile_w: c_int,
    tile_h: c_int,
    overlap: c_int,
    flags: c_int,
}

#[repr(C)]
#[derive(Default)]
struct RawModelInfo {
    scale: c_int,
    in_channels: c_int,
    out_channels: c_int,
    tile_w: c_int,
    tile_h: c_int,
    overlap: c_int,
}

#[repr(C)]
#[derive(Default)]
struct RawMemory {
    device_free: u64,
    device_total: u64,
    ctx_activations: u64,
    ctx_scratch: u64,
    model_weights: u64,
    model_activations: u64,
    model_buffers: u64,
    activations_shared: c_int,
}

#[repr(C)]
struct RawBuffer {
    width: c_int,
    height: c_int,
    channels: c_int,
    stride: isize,
    data: *mut u8,
}

#[derive(Clone, Copy)]
struct Api {
    enum_devices: unsafe extern "C" fn(c_int, *mut RawDevice, c_int) -> c_int,
    create: unsafe extern "C" fn(*const RawCreateParams, *mut c_char, usize) -> *mut c_void,
    load: unsafe extern "C" fn(*mut c_void, *const RawModelParams) -> *mut c_void,
    state: unsafe extern "C" fn(*mut c_void) -> c_int,
    info: unsafe extern "C" fn(*mut c_void, *mut RawModelInfo) -> c_int,
    upscale: unsafe extern "C" fn(*mut c_void, *const RawBuffer, *const RawBuffer, Option<ProgressFn>, *mut c_void)
        -> c_int,
    release: unsafe extern "C" fn(*mut *mut c_void),
    last_error: unsafe extern "C" fn(*mut c_void) -> *const c_char,
    destroy: unsafe extern "C" fn(*mut *mut c_void),
    /// libaji 0.24.0+; `None` in an older one.
    release_device: Option<unsafe extern "C" fn(c_int, u64) -> c_int>,
    /// libaji 0.28.0+; `None` in an older one.
    memory: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, *mut RawMemory) -> c_int>,
    /// libaji 0.29.0+; `None` in an older one.
    native_probe: Option<unsafe extern "C" fn(*mut c_void, *const RawModelParams, *mut RawMemory) -> c_int>,
}

/// A context or model pointer. libaji allows a context from any thread and
/// serializes calls on one model (aji_image.h "Threading"), so these may move
/// and be shared across threads.
#[derive(Clone, Copy)]
struct Handle(*mut c_void);
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}

fn cstring(p: &Path) -> Result<CString, String> {
    let s = p.to_str().ok_or_else(|| format!("non-UTF-8 path: {}", p.display()))?;
    CString::new(s).map_err(|_| format!("path contains NUL: {s}"))
}

// ---------------- Aji (the library) ----------------

struct LibInner {
    api: Api,
    _lib: Library,
}

/// The loaded libaji. Cheap to clone.
#[derive(Clone)]
pub struct Aji(Arc<LibInner>);

impl Aji {
    /// Load `aji.dll` (Windows) / `libaji.so` / `libaji.dylib` (Apple) from `dir`. Its
    /// backends and their runtime libraries are found next to it, and loaded only when a
    /// context for that backend is opened. On Apple, without a dispatcher, `libaji_metal.dylib`
    /// (the Metal backend, which implements the same ABI) is loaded in its place.
    pub fn load(dir: &Path) -> Result<Self, String> {
        if cfg!(target_vendor = "apple") {
            let disp = dir.join("libaji.dylib");
            return Self::load_file(&if disp.is_file() { disp } else { dir.join("libaji_metal.dylib") });
        }
        Self::load_file(&dir.join(if cfg!(windows) { "aji.dll" } else { "libaji.so" }))
    }

    /// Load libaji from an explicit file path.
    pub fn load_file(path: &Path) -> Result<Self, String> {
        // SAFETY: loading libaji runs only its own trivial initializers.
        let lib = unsafe { Library::new(path) }.map_err(|e| format!("{}: {e}", path.display()))?;
        macro_rules! sym {
            ($name:literal) => {
                // SAFETY: the symbol types mirror aji_image.h (API version 1).
                *unsafe { lib.get($name) }.map_err(|e| {
                    format!("{}: {} ({e})", path.display(), String::from_utf8_lossy(&$name[..$name.len() - 1]))
                })?
            };
        }
        let api = Api {
            enum_devices: sym!(b"aji_img_enum_devices\0"),
            create: sym!(b"aji_img_create\0"),
            load: sym!(b"aji_img_load\0"),
            state: sym!(b"aji_img_model_state\0"),
            info: sym!(b"aji_img_model_info_get\0"),
            upscale: sym!(b"aji_img_upscale\0"),
            release: sym!(b"aji_img_release\0"),
            last_error: sym!(b"aji_img_last_error\0"),
            destroy: sym!(b"aji_img_destroy\0"),
            // SAFETY: the type mirrors aji_image.h's aji_img_release_device.
            release_device: unsafe { lib.get(b"aji_img_release_device\0") }.ok().map(|f| *f),
            // SAFETY: the type mirrors aji_image.h's aji_img_memory_get.
            memory: unsafe { lib.get(b"aji_img_memory_get\0") }.ok().map(|f| *f),
            // SAFETY: the type mirrors aji_image.h's aji_img_native_probe.
            native_probe: unsafe { lib.get(b"aji_img_native_probe\0") }.ok().map(|f| *f),
        };
        Ok(Self(Arc::new(LibInner { api, _lib: lib })))
    }

    /// Frees what the process still holds on a device once every context on it is closed: on the
    /// CUDA backends, the CUDA context TensorRT's runtime keeps until the process exits (a few
    /// hundred MB). It resets the device for the whole process, so only when nothing else in it
    /// uses CUDA there. `Ok(false)` when this libaji predates it (0.24.0); an error while a
    /// context on the device is still open.
    pub fn release_device(&self, backend: Backend, device_id: u64) -> Result<bool, String> {
        let Some(f) = self.0.api.release_device else { return Ok(false) };
        // SAFETY: plain values; libaji refuses while a context on the device is open.
        match unsafe { f(backend as c_int, device_id) } {
            0 => Ok(true),
            -2 => Err("a context on the device is still open".into()),
            _ => Err(format!("the {} device could not be released", backend.label())),
        }
    }

    /// Devices `backend` can run on. An error means the backend (or its runtime)
    /// couldn't be loaded — e.g. no NVIDIA driver for TensorRT.
    pub fn devices(&self, backend: Backend) -> Result<Vec<Device>, String> {
        const MAX: usize = 16;
        let mut raw: Vec<RawDevice> = (0..MAX)
            .map(|_| RawDevice { id: 0, name: [0; 128], vram_bytes: 0, sm_major: 0, sm_minor: 0 })
            .collect();
        // SAFETY: `raw` has room for the MAX entries passed as the maximum.
        let n = unsafe { (self.0.api.enum_devices)(backend as c_int, raw.as_mut_ptr(), MAX as c_int) };
        if n < 0 {
            return Err(format!("the {} backend could not be loaded", backend.label()));
        }
        Ok(raw
            .iter()
            .take((n as usize).min(MAX))
            .map(|d| Device {
                id: d.id,
                // SAFETY: aji NUL-terminates the name within its 128 bytes.
                name: unsafe { CStr::from_ptr(d.name.as_ptr()) }.to_string_lossy().into_owned(),
                vram_bytes: d.vram_bytes,
                compute_capability: backend.is_cuda().then_some((d.sm_major, d.sm_minor)),
            })
            .collect())
    }

    /// Open `params.backend` on a device.
    pub fn context(&self, params: &ContextParams) -> Result<Context, String> {
        let cache = params.cache_dir.as_deref().map(cstring).transpose()?;
        let trtexec = params.trtexec.as_deref().map(cstring).transpose()?;
        let trtexec_env = params.trtexec_env.as_deref().map(|e| CString::new(e).map_err(|_| "trtexec_env contains a NUL byte".to_string())).transpose()?;
        // The log sink lives in a stable box the context owns; aji gets its address.
        let log: Option<Box<LogSink>> = params.log.clone().map(Box::new);
        let opaque = log.as_deref().map_or(std::ptr::null_mut(), |l| l as *const LogSink as *mut c_void);
        let raw = RawCreateParams {
            api_version: API_VERSION,
            backend: params.backend as c_int,
            device_id: params.device_id,
            cache_dir: cache.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
            trtexec: trtexec.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
            trtexec_env: trtexec_env.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
            log: log.is_some().then_some(log_trampoline as LogFn),
            log_opaque: opaque,
        };
        let mut err = [0 as c_char; 512];
        // SAFETY: `raw` and the strings it points into outlive the call; `err` is
        // writable for its stated length; the log box outlives the context.
        let ptr = unsafe { (self.0.api.create)(&raw, err.as_mut_ptr(), err.len()) };
        if ptr.is_null() {
            // SAFETY: aji NUL-terminates `err` (zero-initialized otherwise).
            let e = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned();
            return Err(if e.is_empty() { "upscaler initialization failed".into() } else { e });
        }
        Ok(Context(Arc::new(CtxInner { lib: self.clone(), ptr: Handle(ptr), device_id: params.device_id, _log: log })))
    }
}

/// A log callback: `(level, message)`, level as TensorRT's severities (0 internal
/// error, 1 error, 2 warning, 3 info, 4 verbose).
pub type LogSink = Arc<dyn Fn(i32, &str) + Send + Sync>;

extern "C" fn log_trampoline(opaque: *mut c_void, level: c_int, msg: *const c_char) {
    if opaque.is_null() || msg.is_null() {
        return;
    }
    // SAFETY: `opaque` is the context's boxed `LogSink`, alive as long as the
    // context; `msg` is NUL-terminated for the duration of the call.
    let sink = unsafe { &*(opaque as *const LogSink) };
    sink(level, &unsafe { CStr::from_ptr(msg) }.to_string_lossy());
}

/// [`Aji::context`] parameters.
#[derive(Clone, Default)]
pub struct ContextParams {
    pub backend: Backend,
    /// [`Device::id`]; 0 = the first device.
    pub device_id: u64,
    /// TensorRT engine/timing cache; `None` = each model's own directory.
    pub cache_dir: Option<PathBuf>,
    /// The `trtexec` that builds missing TensorRT engines; `None` = next to the
    /// backend library.
    pub trtexec: Option<PathBuf>,
    /// A POSIX shell prefix for the `trtexec` command line (e.g. `LD_LIBRARY_PATH='/opt/x'`), for a
    /// `trtexec` that needs environment to find its libraries; `None` = none. Ignored on Windows
    /// and by backends that build engines in-process.
    pub trtexec_env: Option<String>,
    pub log: Option<LogSink>,
}

// ---------------- Context ----------------

struct CtxInner {
    lib: Aji,
    ptr: Handle,
    /// For [`Context::memory`]'s NVML lookup.
    device_id: u64,
    _log: Option<Box<LogSink>>,
}

impl Drop for CtxInner {
    fn drop(&mut self) {
        let mut p = self.ptr.0;
        // SAFETY: the last reference — every Model holds a Context clone, so all
        // models are already released.
        unsafe { (self.lib.0.api.destroy)(&mut p) };
    }
}

/// A backend open on a device. Cheap to clone; usable from any thread.
#[derive(Clone)]
pub struct Context(Arc<CtxInner>);

impl Context {
    /// The context's last error message (for diagnostics; may be overwritten by
    /// calls on other threads).
    pub fn last_error(&self) -> String {
        // SAFETY: a live context; aji returns a NUL-terminated string it owns.
        unsafe { CStr::from_ptr((self.0.lib.0.api.last_error)(self.0.ptr.0)) }.to_string_lossy().into_owned()
    }

    /// Load an ONNX model. By default a TensorRT model whose engine isn't cached
    /// is built here (up to minutes with TensorRT, about a second with
    /// TensorRT-RTX; once per model/tile/GPU/TensorRT version) and comes back
    /// ready; with [`LoadParams::async_build`] it comes back
    /// [`ModelState::Building`] instead.
    pub fn load_model(&self, params: &LoadParams) -> Result<Model, String> {
        let path = cstring(params.onnx)?;
        let raw = raw_params(params, &path);
        // SAFETY: a live context; `raw` and `path` outlive the call.
        let ptr = unsafe { (self.0.lib.0.api.load)(self.0.ptr.0, &raw) };
        if ptr.is_null() {
            return Err(self.last_error());
        }
        Ok(Model { ctx: self.clone(), ptr: Handle(ptr) })
    }

    /// The device's memory and what this context holds; `None` from a libaji before 0.28.0 (or
    /// a backend that can't tell).
    pub fn memory(&self) -> Option<Memory> {
        self.memory_of(std::ptr::null_mut())
    }

    /// Whether [`Context::load_model`] with `params` would run the model on libaji's native
    /// kernels (no TensorRT engine to build), with the memory it would use there: `Some` with
    /// the model's weights, its own tile buffers as `model_activations` (`activations_shared`
    /// false) and the device's free memory without it. `None` when a load would build an engine
    /// instead, on DirectML, or with a libaji before 0.29.0. Builds the native model at
    /// `params`' tile and frees it again (seconds; nothing is built or kept).
    pub fn native_probe(&self, params: &LoadParams) -> Option<Memory> {
        let f = self.0.lib.0.api.native_probe?;
        let path = cstring(params.onnx).ok()?;
        let raw = raw_params(params, &path);
        let mut m = RawMemory::default();
        // SAFETY: a live context; `raw` and `path` outlive the call; `m` is writable.
        if unsafe { f(self.0.ptr.0, &raw, &mut m) } != OK {
            return None;
        }
        Some(self.memory_from(&m))
    }

    fn memory_of(&self, model: *mut c_void) -> Option<Memory> {
        let f = self.0.lib.0.api.memory?;
        let mut m = RawMemory::default();
        // SAFETY: a live context, and a live model of it or null; `m` is writable.
        if unsafe { f(self.0.ptr.0, model, &mut m) } != OK {
            return None;
        }
        Some(self.memory_from(&m))
    }

    fn memory_from(&self, m: &RawMemory) -> Memory {
        Memory {
            device_free: crate::nvml::memory(self.0.device_id).map_or(m.device_free, |(free, _)| free.min(m.device_free)),
            device_total: m.device_total,
            ctx_activations: m.ctx_activations,
            ctx_scratch: m.ctx_scratch,
            model_weights: m.model_weights,
            model_activations: m.model_activations,
            model_buffers: m.model_buffers,
            activations_shared: m.activations_shared != 0,
        }
    }
}

fn raw_params(params: &LoadParams, path: &CString) -> RawModelParams {
    let (tw, th) = params.tile.unwrap_or((0, 0));
    RawModelParams {
        onnx_path: path.as_ptr(),
        tile_w: tw as c_int,
        tile_h: th as c_int,
        overlap: params.overlap.unwrap_or(0) as c_int,
        flags: (if params.async_build { LOAD_ASYNC_BUILD } else { 0 }) | (if params.even_tiles { LOAD_EVEN_TILES } else { 0 }),
    }
}

/// [`Context::load_model`] parameters.
#[derive(Clone, Debug)]
pub struct LoadParams<'a> {
    pub onnx: &'a Path,
    /// Tile size in input pixels (with `even_tiles`, the largest); `None` =
    /// 512×512. Ignored for fixed-shape models (their shape is the tile).
    pub tile: Option<(u32, u32)>,
    /// Minimum overlap between tiles in input pixels; `None` = libaji's
    /// default (128 since the seam fix; 32 before).
    pub overlap: Option<u32>,
    /// Build a missing TensorRT engine in the background (poll
    /// [`Model::state`]) instead of blocking in `load_model`.
    pub async_build: bool,
    /// TensorRT / TensorRT-RTX: split each image into even tiles of at most
    /// `tile`, from an engine that takes any tile shape
    /// (`AJI_IMG_LOAD_EVEN_TILES`). Fewer pixels inferred, but the
    /// shape-range engine can be slower per pixel (on an RTX 5090: no loss on
    /// TensorRT, ~30% on TensorRT-RTX). Ignored by DirectML and by libaji
    /// builds before the flag.
    pub even_tiles: bool,
}

impl<'a> LoadParams<'a> {
    pub fn new(onnx: &'a Path) -> Self {
        Self { onnx, tile: None, overlap: None, async_build: false, even_tiles: false }
    }
}

// ---------------- Model ----------------

/// A loaded model. Calls on one model are serialized by libaji; different models
/// may run concurrently.
pub struct Model {
    ctx: Context,
    ptr: Handle,
}

impl Drop for Model {
    fn drop(&mut self) {
        let mut p = self.ptr.0;
        // SAFETY: released exactly once; the context is still alive (`self.ctx`).
        unsafe { (self.ctx.0.lib.0.api.release)(&mut p) };
    }
}

/// An input image for [`Model::upscale`]: 8-bit, `channels` 1 (gray) or 3 (RGB),
/// rows `stride` bytes apart.
#[derive(Clone, Copy)]
pub struct Pixels<'a> {
    pub w: u32,
    pub h: u32,
    pub channels: u32,
    pub stride: usize,
    pub data: &'a [u8],
}

impl<'a> Pixels<'a> {
    /// Tightly packed rows (`stride = w * channels`).
    pub fn packed(w: u32, h: u32, channels: u32, data: &'a [u8]) -> Self {
        Self { w, h, channels, stride: (w * channels) as usize, data }
    }
}

/// The output buffer for [`Model::upscale`] (`scale` × the input's size, same
/// channel count).
pub struct PixelsMut<'a> {
    pub w: u32,
    pub h: u32,
    pub channels: u32,
    pub stride: usize,
    pub data: &'a mut [u8],
}

impl<'a> PixelsMut<'a> {
    /// Tightly packed rows (`stride = w * channels`).
    pub fn packed(w: u32, h: u32, channels: u32, data: &'a mut [u8]) -> Self {
        Self { w, h, channels, stride: (w * channels) as usize, data }
    }
}

fn fits(w: u32, h: u32, channels: u32, stride: usize, len: usize) -> bool {
    let row = (w as usize) * (channels as usize);
    w > 0 && h > 0 && stride >= row && (h as usize - 1).checked_mul(stride).and_then(|v| v.checked_add(row)).is_some_and(|need| need <= len)
}

extern "C" fn progress_trampoline(opaque: *mut c_void, done: c_int, total: c_int) -> c_int {
    // SAFETY: `opaque` is the `&mut &mut dyn FnMut` set up in `upscale`, alive
    // and exclusively ours for the duration of that (blocking) call.
    let f = unsafe { &mut *(opaque as *mut &mut dyn FnMut(u32, u32) -> bool) };
    f(done.max(0) as u32, total.max(0) as u32) as c_int
}

impl Model {
    pub fn state(&self) -> ModelState {
        // SAFETY: a live model handle (polling also advances background builds).
        match unsafe { (self.ctx.0.lib.0.api.state)(self.ptr.0) } {
            STATE_READY => ModelState::Ready,
            STATE_BUILDING => ModelState::Building,
            _ => ModelState::Failed,
        }
    }

    /// Scale, channels and tile — once the model is [`ModelState::Ready`].
    pub fn info(&self) -> Result<ModelInfo, String> {
        let mut i = RawModelInfo::default();
        // SAFETY: a live model handle; `i` is writable.
        if unsafe { (self.ctx.0.lib.0.api.info)(self.ptr.0, &mut i) } != OK || i.scale < 1 {
            let e = self.ctx.last_error();
            return Err(if e.is_empty() { format!("model is not ready ({:?})", self.state()) } else { e });
        }
        Ok(ModelInfo {
            scale: i.scale as u32,
            in_channels: i.in_channels as u32,
            out_channels: i.out_channels as u32,
            tile_w: i.tile_w as u32,
            tile_h: i.tile_h as u32,
            overlap: i.overlap as u32,
        })
    }

    /// Upscale `input` into `output` (which must be `scale` × its size with the
    /// same channel count). A gray input to a 3-channel model is replicated in
    /// and channel 0 kept. `progress(done_tiles, total_tiles)` runs between tiles
    /// and returns `true` to cancel. Blocks until done.
    pub fn upscale(
        &self,
        input: Pixels<'_>,
        output: PixelsMut<'_>,
        progress: Option<&mut dyn FnMut(u32, u32) -> bool>,
    ) -> Result<Upscaled, String> {
        if !fits(input.w, input.h, input.channels, input.stride, input.data.len()) {
            return Err("input buffer is smaller than its stated size".into());
        }
        if !fits(output.w, output.h, output.channels, output.stride, output.data.len()) {
            return Err("output buffer is smaller than its stated size".into());
        }
        let inb = RawBuffer {
            width: input.w as c_int,
            height: input.h as c_int,
            channels: input.channels as c_int,
            stride: input.stride as isize,
            data: input.data.as_ptr() as *mut u8, // only read
        };
        let outb = RawBuffer {
            width: output.w as c_int,
            height: output.h as c_int,
            channels: output.channels as c_int,
            stride: output.stride as isize,
            data: output.data.as_mut_ptr(),
        };
        let mut f = progress;
        let (cb, opaque): (Option<ProgressFn>, *mut c_void) = match f.as_mut() {
            Some(f) => (Some(progress_trampoline), f as *mut &mut dyn FnMut(u32, u32) -> bool as *mut c_void),
            None => (None, std::ptr::null_mut()),
        };
        // SAFETY: both buffers were bounds-checked against their stated sizes and
        // outlive this blocking call, as does the callback `opaque` points at.
        let rc = unsafe { (self.ctx.0.lib.0.api.upscale)(self.ptr.0, &inb, &outb, cb, opaque) };
        match rc {
            OK => Ok(Upscaled::Done),
            CANCELLED => Ok(Upscaled::Cancelled),
            _ => Err(self.ctx.last_error()),
        }
    }

    /// [`Context::memory`] plus what this model needs, once it's ready.
    pub fn memory(&self) -> Option<Memory> {
        self.ctx.memory_of(self.ptr.0)
    }

    /// The context this model belongs to.
    pub fn context(&self) -> &Context {
        &self.ctx
    }
}

#[cfg(test)]
mod tests {
    use super::{Backend, fits, is_native_unsupported, is_out_of_memory, native_unsupported_reason};

    #[test]
    fn native_unsupported_errors_are_told_apart_by_libajis_message() {
        // aji_img_trt.cpp built without TensorRT (aji_cuda)
        let e = "4x_Model: the native kernels can't run this model (not 3-channel (gray)), and this backend (aji_cuda) has no TensorRT";
        assert!(is_native_unsupported(e));
        assert_eq!(native_unsupported_reason(e), Some("not 3-channel (gray)"));
        // Both halves of libaji's message: either alone is some other error.
        for other in [
            "out of GPU memory loading x",
            "model not installed: a.onnx",
            "x: can't read the file",
            "m: the native kernels can't run this model (fp32)",
            "aji_trt: has no TensorRT",
        ] {
            assert!(!is_native_unsupported(other), "{other}");
            assert_eq!(native_unsupported_reason(other), None);
        }
        assert_eq!(native_unsupported_reason("m: the native kernels can't run this model (), and aji_cuda has no TensorRT"), None);
    }

    #[test]
    fn the_cuda_backends_show_as_cuda() {
        assert_eq!(Backend::TensorRt.display_name(), "CUDA");
        assert_eq!(Backend::TensorRtRtx.display_name(), "CUDA (TensorRT-RTX)");
        assert_eq!(Backend::DirectMl.display_name(), "DirectML");
        // the labels the memory records and logs are keyed by stay
        assert_eq!(Backend::TensorRt.label(), "TensorRT");
    }

    #[test]
    fn out_of_memory_is_told_apart_by_libajis_messages() {
        // libaji's own wording (aji_img_trt.cpp)
        for e in [
            "out of GPU memory: 4x_MangaJaNai_1500p_V1_ESRGAN_105k_fp16 needs 1351 MB for its activations (420 of 32607 MB of GPU memory free)",
            "out of GPU memory loading 2x_MangaJaNai_1200p_V1_ESRGAN_70k_fp16 (12 of 32607 MB of GPU memory free)",
            "out of memory for 2x_MangaJaNai_1200p_V1_ESRGAN_70k_fp16's tile buffers (12 of 32607 MB of GPU memory free)",
            "out of GPU memory: 2x_model for a 2400x3500 image (90 of 8188 MB of GPU memory free)",
        ] {
            assert!(is_out_of_memory(e), "{e}");
        }
        for e in [
            "TensorRT-RTX engine build failed for m (see m.rtxengine.build.log)",
            "cannot read model: m.onnx",
            "createExecutionContext failed (12 of 32607 MB of GPU memory free)",
            "out of host memory for tiling buffers",
            "",
        ] {
            assert!(!is_out_of_memory(e), "{e}");
        }
    }

    #[test]
    fn buffer_bounds_are_checked_before_crossing_ffi() {
        assert!(fits(4, 3, 1, 4, 12));
        assert!(!fits(4, 3, 1, 4, 11));
        assert!(fits(4, 3, 3, 16, 2 * 16 + 12), "last row needs only w*ch");
        assert!(!fits(4, 3, 3, 10, 100), "stride shorter than a row");
        assert!(!fits(0, 3, 1, 0, 100) && !fits(4, 0, 1, 4, 100));
        assert!(!fits(1, u32::MAX, 1, usize::MAX, usize::MAX), "overflow is a refusal, not a wrap");
    }
}
