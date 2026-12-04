//! The AI-upscaling add-on (see `yosh_engine::sr`): where it lives, whether it's
//! installed, and starting it.
//!
//! The add-on is a directory the app never ships: libaji (`aji.dll` with its
//! DirectML and CUDA backends: the native CUDA kernels `aji_cuda`, and TensorRT (optional) and
//! TensorRT-RTX with their runtime libraries), a `models/` folder of
//! ONNX models, optionally a `rules.json` with the custom upscaling profiles
//! (`profiles.rs`), and a `cache/` the backend fills (TensorRT engines). Until it exists the
//! setting is inert and decoding is exactly as without the feature.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::Receiver;

use yosh_engine::pool::Waker;
use yosh_engine::sr::Upscaler;
use yosh_engine::sr::native::{NativeReport, NativeUse};
use yosh_engine::sr::rules::SrRule;

use crate::config::UpscaleChoice;
#[cfg(feature = "sr")]
use crate::config::{CudaFallback, UpscaleBackend};

/// What the Settings panel shows for the add-on.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Status {
    /// Setting off (nothing loaded).
    #[default]
    Off,
    NotInstalled,
    Starting,
    /// Running on the named device.
    Ready(String),
    Error(String),
    /// The shared pack store was moved to this folder, which is missing now (an unplugged
    /// drive): not started (`addon_store::missing_folder`).
    StoreMissing(String),
}

/// A started upscaler.
pub struct Running {
    pub upscaler: Arc<dyn Upscaler>,
    /// What it runs on ("<GPU> · <backend>": CUDA, CUDA (TensorRT-RTX), DirectML).
    pub device: String,
    /// What was tried first but couldn't start, shown under the Settings status.
    pub fallback: Option<StartFallback>,
}

/// What the app knows about the add-on's TensorRT when it starts the upscaler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrtStart {
    /// libaji in this process can use TensorRT: it's installed, and wasn't added after libaji
    /// had loaded without it (libaji never retries a backend load).
    pub has_trt: bool,
    /// The add-on has *Include TensorRT* (yosh installed it): errors about missing TensorRT
    /// say to tick it ([`yosh_engine::i18n::Strings::upscale_trt_fix`]).
    pub trt_fix: bool,
}

/// Why the upscaler runs on another backend than the one tried first.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(not(feature = "sr"), allow(dead_code))]
pub enum StartFallback {
    /// TensorRT-RTX (chosen, or Auto's pick) couldn't start: why, and what runs instead
    /// ("TensorRT", "CUDA" without TensorRT, or "DirectML" under Auto).
    Failed { from: &'static str, why: String, to: &'static str },
    /// Auto went on to DirectML: these GPUs need TensorRT for CUDA, which isn't installed.
    NeedsTensorRt(String),
}

pub type Started = Result<Running, String>;

/// What Settings and the AI chip say about libaji's native GPU kernels ([`native_text`]).
#[derive(Debug, Default, PartialEq)]
pub struct NativeText {
    /// After the backend on the status line ("native kernels", "... for 1 of 2 models",
    /// "... not used", "... off"); empty on DirectML or before a model loaded.
    pub summary: String,
    /// One line per model loaded, for the status line's hover.
    pub models: Vec<String>,
    /// The models that don't run on them, and why, shown under the status line.
    pub not_used: Vec<String>,
}

/// [`NativeText`] for an upscaler's [`Upscaler::native_kernels`] report (`None`: DirectML).
pub fn native_text(t: &yosh_engine::i18n::Strings, report: Option<&NativeReport>) -> NativeText {
    let Some(r) = report else { return NativeText::default() };
    if r.off {
        return NativeText { summary: t.upscale_native_off.to_string(), ..Default::default() };
    }
    let (native, total) = (r.native(), r.models.len());
    let summary = match native {
        _ if total == 0 => String::new(),
        n if n == total => t.upscale_native_on.to_string(),
        0 => t.upscale_native_none.to_string(),
        n => (t.upscale_native_some)(n, total),
    };
    let mut text = NativeText { summary, ..Default::default() };
    for (model, use_) in &r.models {
        match use_ {
            NativeUse::Native(what) => text.models.push((t.upscale_native_model)(model, what)),
            NativeUse::NotUsed(why) => {
                let line = (t.upscale_native_not_used)(model, why);
                text.models.push(line.clone());
                text.not_used.push(line);
            }
        }
    }
    text
}

/// Where the add-on's models are: its `models/` (the user's own models go there), then, when
/// setup put the add-on's packs in the shared pack store, the model pack folders the add-on's
/// `aji-runtime.json` lists (its `models` key; MangaJaNaiCLI `setup --store`).
pub fn models_dirs(dir: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![dir.join("models")];
    let json = std::fs::read(dir.join("aji-runtime.json")).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
    if let Some(list) = json.as_ref().and_then(|j| j.get("models")).and_then(|m| m.as_array()) {
        dirs.extend(list.iter().filter_map(|v| v.as_str()).map(PathBuf::from));
    }
    dirs
}

/// [`set_native_kernels`] last turned them off (`AJI_NATIVE=off`).
static SET_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// libaji's native GPU kernels on or off for the models loaded from now on: libaji reads
/// `AJI_NATIVE` on each model load and runs TensorRT engines for every model when it says
/// `off`. Called before each upscaler start. With them on, only an `AJI_NATIVE` this
/// function set is removed, so one the user set themselves still applies.
pub fn set_native_kernels(on: bool) {
    use std::sync::atomic::Ordering;
    if on {
        if SET_OFF.swap(false, Ordering::SeqCst) {
            set_env("AJI_NATIVE", None);
        }
    } else {
        SET_OFF.store(true, Ordering::SeqCst);
        set_env("AJI_NATIVE", Some("off"));
    }
}

/// Set or remove a variable where libaji's `getenv` sees it.
fn set_env(name: &str, value: Option<&str>) {
    // SAFETY: called on the UI thread before the upscaler thread starts loading models,
    // which is where libaji reads the variable.
    unsafe {
        match value {
            Some(v) => std::env::set_var(name, v),
            None => std::env::remove_var(name),
        }
    }
    // Windows: libaji reads it with getenv from ucrtbase.dll, whose copy of the environment is
    // taken once and isn't updated by SetEnvironmentVariableW (what set_var calls). yosh's
    // release build links its own C runtime statically (+crt-static), so its own _putenv_s
    // wouldn't reach that copy either: call ucrtbase's. An empty value removes the variable.
    #[cfg(windows)]
    {
        use std::ffi::{CString, c_char, c_int};
        type PutenvS = unsafe extern "C" fn(*const c_char, *const c_char) -> c_int;
        let (Ok(n), Ok(v)) = (CString::new(name), CString::new(value.unwrap_or(""))) else {
            return;
        };
        if let Some(f) = ucrt_proc(c"_putenv_s") {
            // SAFETY: ucrtbase's _putenv_s has this signature (cdecl is the x64/arm64 ABI);
            // both strings are NUL-terminated and outlive the call, and the CRT copies them.
            unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, PutenvS>(f)(n.as_ptr(), v.as_ptr()) };
        }
    }
}

/// A function exported by ucrtbase.dll, the C runtime libaji uses (loaded and kept loaded).
#[cfg(windows)]
fn ucrt_proc(name: &std::ffi::CStr) -> Option<unsafe extern "system" fn() -> isize> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    let dll: Vec<u16> = "ucrtbase.dll\0".encode_utf16().collect();
    // SAFETY: a NUL-terminated name of a system DLL.
    let h = unsafe { LoadLibraryW(dll.as_ptr()) };
    if h.is_null() {
        return None;
    }
    // SAFETY: a live module handle and a NUL-terminated export name.
    unsafe { GetProcAddress(h, name.as_ptr().cast()) }
}

/// Whether the add-on's library is present in `dir`.
pub fn installed(dir: &Path) -> bool {
    dir.join(if cfg!(windows) { "aji.dll" } else { "libaji.so" }).is_file()
}

/// Start the upscaler on a background thread (loading the runtime and opening the
/// device take a moment); the result arrives on the returned channel, after which
/// `wake` is called (send-then-wake).
/// `rules` are the active profile's ([`crate::profiles`]).
pub fn start(dir: PathBuf, choice: UpscaleChoice, trt: TrtStart, rules: Vec<SrRule>, wake: Waker) -> Receiver<Started> {
    let (tx, rx) = std::sync::mpsc::channel();
    let wake2 = wake.clone();
    std::thread::spawn(move || {
        let _ = tx.send(start_blocking(&dir, choice, trt, rules, wake2));
        wake();
    });
    rx
}

/// Whether Auto prefers TensorRT-RTX on a GPU of this CUDA compute capability:
/// the consumer GPUs TensorRT-RTX supports (7.5 RTX 20 / GTX 16, 8.6 RTX 30,
/// 8.9 RTX 40, 12.x RTX 50 and newer). On Turing (7.5) TensorRT-RTX has no FP32
/// GEMMs or 3D convolutions, but none of the models the apps ship by default
/// hit those gaps: MangaJaNai ESRGAN is fp16 convolutions only, IllustrationJaNai
/// FDAT M/XL and SPAN use fp16 MatMuls. Only the optional fp32 IllustrationJaNai
/// DAT2/HAT_L exports use FP32 GEMMs, and a model that fails on TensorRT-RTX
/// falls back to TensorRT on its own (`AjiUpscaler`). The data-center parts
/// (8.0, 9.0, 10.0) stay excluded: TensorRT-RTX 1.7 doesn't support them. The
/// explicit choice runs it anywhere.
#[cfg(feature = "sr")]
fn auto_prefers_tensorrt_rtx((major, minor): (i32, i32)) -> bool {
    matches!((major, minor), (7, 5) | (8, 6) | (8, 9)) || major >= 12
}

/// The backends to try, in order, for `choice`. `rtx_cc` is the compute
/// capability of TensorRT-RTX's first device when the add-on has TensorRT-RTX
/// (only probed where the engine fallback is Auto, on Windows).
///
/// CUDA ([`Backend::TensorRt`] to libaji: the native kernels, TensorRT engines for the rest)
/// takes its engines from TensorRT-RTX first on a GPU it suits under the Auto engine fallback
/// (faster engine builds and pages than TensorRT), else TensorRT; the TensorRT-RTX fallback
/// tries it on any GPU and falls back to TensorRT when it can't start (and per model,
/// `AjiUpscaler`). Auto is CUDA with the Auto fallback, then DirectML, which runs on any
/// DirectX 12 GPU. Off Windows there is only CUDA on TensorRT's library.
#[cfg(feature = "sr")]
fn candidates(choice: UpscaleChoice, windows: bool, rtx_cc: Option<(i32, i32)>) -> &'static [yosh_engine::sr::aji::Backend] {
    use yosh_engine::sr::aji::Backend;
    let rtx_suits = rtx_cc.is_some_and(auto_prefers_tensorrt_rtx);
    match (choice.backend, choice.engines(windows)) {
        (UpscaleBackend::DirectMl, _) => &[Backend::DirectMl],
        _ if !windows => &[Backend::TensorRt],
        (UpscaleBackend::Cuda, CudaFallback::TensorRt) => &[Backend::TensorRt],
        (UpscaleBackend::Cuda, CudaFallback::TensorRtRtx) => &[Backend::TensorRtRtx, Backend::TensorRt],
        (UpscaleBackend::Cuda, CudaFallback::Auto) if rtx_suits => &[Backend::TensorRtRtx, Backend::TensorRt],
        (UpscaleBackend::Cuda, CudaFallback::Auto) => &[Backend::TensorRt],
        (UpscaleBackend::Auto, _) if rtx_suits => &[Backend::TensorRtRtx, Backend::TensorRt, Backend::DirectMl],
        (UpscaleBackend::Auto, _) => &[Backend::TensorRt, Backend::DirectMl],
    }
}

/// What one backend's device list gives [`start_blocking`].
#[cfg(feature = "sr")]
#[derive(Debug, PartialEq)]
enum Pick {
    /// Run on this device (the first one the backend runs on).
    Device(yosh_engine::sr::aji::Device),
    /// Go on to the next backend. `err`: the error to report if none starts (None: keep the one
    /// before); `needs_trt`: the GPUs that only miss TensorRT for CUDA, for Auto's switch to
    /// DirectML.
    Next { err: Option<String>, needs_trt: Option<String> },
}

/// "A, B": the distinct names of `devices`.
#[cfg(feature = "sr")]
fn gpu_names<'a>(devices: impl IntoIterator<Item = &'a yosh_engine::sr::aji::Device>) -> String {
    let mut names: Vec<&str> = Vec::new();
    for d in devices {
        if !names.contains(&d.name.as_str()) {
            names.push(&d.name);
        }
    }
    names.join(", ")
}

/// The device `backend` runs on from what libaji `listed`. CUDA ([`Backend::TensorRt`]) runs
/// where [`crate::cuda::CudaRuntime::state`] says it can: from compute 7.5 with TensorRT, from
/// 8.0 on the native kernels alone; TensorRT-RTX from 7.5. A GPU it can't run on is skipped
/// (Auto goes on to DirectML), and when none is left the error says why: TensorRT to install,
/// or GPUs too old. libaji (v0.35.1+) lists the GPUs through its native kernels when TensorRT
/// is missing; only when CUDA lists none without TensorRT (an older libaji) does `nvml` (the
/// GPUs NVML finds) say which need it. DirectML runs on every device it lists.
#[cfg(feature = "sr")]
fn pick_device(
    backend: yosh_engine::sr::aji::Backend,
    listed: Result<Vec<yosh_engine::sr::aji::Device>, String>,
    rt: crate::cuda::CudaRuntime,
    nvml: impl FnOnce() -> Vec<yosh_engine::sr::aji::Device>,
) -> Pick {
    use crate::cuda::CudaState;
    use yosh_engine::sr::aji::Backend;
    let t = yosh_engine::i18n::tr();
    let mut listed = match listed {
        Ok(d) => d,
        Err(e) => return Pick::Next { err: Some(e), needs_trt: None },
    };
    let state = |d: &yosh_engine::sr::aji::Device| match backend {
        Backend::DirectMl | Backend::Vulkan | Backend::Metal | Backend::Qnn => CudaState::Full,
        Backend::TensorRtRtx => crate::cuda::cuda_state(d.compute_capability, true, false),
        Backend::TensorRt => rt.state(d.compute_capability),
    };
    // NVML's GPUs only explain why CUDA listed none: never run on one (its id is a position,
    // not libaji's device id).
    let from_nvml = listed.is_empty() && backend == Backend::TensorRt && !rt.trt;
    if from_nvml {
        listed = nvml();
        listed.retain(|d| !state(d).usable());
    } else if let Some(d) = listed.iter().find(|d| state(d).usable()) {
        return Pick::Device(d.clone());
    }
    let needs: Vec<_> = listed.iter().filter(|d| state(d) == CudaState::NeedsTensorRt).collect();
    if !needs.is_empty() {
        let names = gpu_names(needs);
        return Pick::Next { err: Some((t.upscale_needs_trt)(&names)), needs_trt: Some(names) };
    }
    if !listed.is_empty() {
        return Pick::Next { err: Some((t.upscale_too_old)(&gpu_names(&listed))), needs_trt: None };
    }
    Pick::Next { err: None, needs_trt: None }
}

/// The NVIDIA GPUs NVML finds, as devices (ids are only positions), for [`pick_device`]'s message.
#[cfg(feature = "sr")]
fn nvml_devices() -> Vec<yosh_engine::sr::aji::Device> {
    yosh_engine::nvml::gpus()
        .into_iter()
        .enumerate()
        .map(|(i, g)| yosh_engine::sr::aji::Device {
            id: i as u64,
            name: g.name,
            vram_bytes: 0,
            compute_capability: Some((g.major, g.minor)),
        })
        .collect()
}

#[cfg(feature = "sr")]
fn start_blocking(dir: &Path, choice: UpscaleChoice, trt: TrtStart, rules: Vec<SrRule>, wake: Waker) -> Started {
    use yosh_engine::sr::aji::{AjiUpscaler, Backend, enum_devices};
    let windows = cfg!(windows);
    // The app's word on TensorRT, not the disk's: TensorRT added beside a loaded libaji is on
    // disk but not in this process.
    let rt = crate::cuda::CudaRuntime { trt: trt.has_trt, native: crate::cuda::native_available(dir) };
    // The Auto engine fallback looks at TensorRT-RTX only when the add-on has it. A device
    // list that fails or comes back empty just leaves it out: no fallback to report.
    let mut rtx_device = (choice.backend != UpscaleBackend::DirectMl
        && choice.engines(windows) == CudaFallback::Auto
        && windows
        && dir.join("aji_trtrtx.dll").is_file())
    .then(|| enum_devices(dir, Backend::TensorRtRtx).ok()?.into_iter().next())
    .flatten();
    let candidates = candidates(choice, windows, rtx_device.as_ref().and_then(|d| d.compute_capability));
    let mut err = String::from("no compatible GPU");
    // Why TensorRT-RTX, listed first, didn't start: whatever starts after it is
    // the fallback (kept apart from `err`, which a later candidate overwrites).
    let mut rtx_failed: Option<String> = None;
    // Auto: the GPUs that need TensorRT for CUDA, said once DirectML has started.
    let mut needs_trt: Option<String> = None;
    for &b in candidates {
        if candidates[0] == Backend::TensorRtRtx && b != Backend::TensorRtRtx {
            rtx_failed.get_or_insert_with(|| err.clone());
        }
        let listed = match rtx_device.take().filter(|_| b == Backend::TensorRtRtx) {
            Some(d) => Ok(vec![d]),
            None => enum_devices(dir, b),
        };
        let device = match pick_device(b, listed, rt, nvml_devices) {
            Pick::Device(d) => d,
            Pick::Next { err: e, needs_trt: n } => {
                if let Some(e) = e {
                    let fix = if n.is_some() && trt.trt_fix { yosh_engine::i18n::tr().upscale_trt_fix } else { "" };
                    err = format!("{e}{fix}");
                }
                needs_trt = n.or(needs_trt);
                continue;
            }
        };
        match AjiUpscaler::new(dir, b, &device, rules.clone(), Some(wake.clone())) {
            Ok(up) => {
                let native = !SET_OFF.load(std::sync::atomic::Ordering::SeqCst);
                // Auto on Windows: a model the native kernels can't run without TensorRT runs
                // on DirectML instead (only such a model: with TensorRT, it builds an engine).
                let dml = choice.backend == UpscaleBackend::Auto && windows && b == Backend::TensorRt;
                let up = up
                    .with_model_dirs(models_dirs(dir).into_iter().skip(1))
                    .with_native_kernels(native)
                    .with_directml_fallback(dml)
                    .with_trt_fix(trt.trt_fix);
                // What runs instead of TensorRT-RTX: CUDA without TensorRT isn't TensorRT.
                let to = if b == Backend::TensorRt && !rt.trt { "CUDA" } else { b.label() };
                let fallback = match rtx_failed {
                    Some(why) => {
                        eprintln!("yosh: [upscale] TensorRT-RTX failed ({why}); using {to}");
                        Some(StartFallback::Failed { from: "TensorRT-RTX", why, to })
                    }
                    None if b == Backend::DirectMl => needs_trt.map(|names| {
                        eprintln!("yosh: [upscale] {names}: CUDA needs TensorRT here; using DirectML");
                        StartFallback::NeedsTensorRt(names)
                    }),
                    None => None,
                };
                let device = format!("{} · {}", device.name, b.display_name());
                return Ok(Running { upscaler: Arc::new(up), device, fallback });
            }
            Err(e) => err = e,
        }
    }
    Err(err)
}

#[cfg(not(feature = "sr"))]
fn start_blocking(_dir: &Path, _choice: UpscaleChoice, _trt: TrtStart, _rules: Vec<SrRule>, _wake: Waker) -> Started {
    Err("this build has no upscaling support".into())
}

/// Open the add-on folder in the file browser, creating it first so there is
/// somewhere to put the files.
pub fn open_folder(dir: &Path) {
    let _ = std::fs::create_dir_all(dir.join("models"));
    #[cfg(windows)]
    let _ = std::process::Command::new("explorer").arg(dir).spawn();
    #[cfg(not(windows))]
    let _ = std::process::Command::new("xdg-open").arg(dir).spawn();
}

#[cfg(all(test, feature = "sr"))]
mod tests {
    use super::*;
    use yosh_engine::sr::aji::Backend::{DirectMl, TensorRt, TensorRtRtx};

    #[test]
    fn models_dirs_add_the_store_packs_from_aji_runtime_json() {
        let dir = std::env::temp_dir().join(format!("yosh-addon-models-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(models_dirs(&dir), vec![dir.join("models")]);
        std::fs::write(dir.join("aji-runtime.json"), br#"{"format":1,"trt":"t","models":["/store/m1","/store/m2"]}"#).unwrap();
        assert_eq!(models_dirs(&dir), vec![dir.join("models"), PathBuf::from("/store/m1"), PathBuf::from("/store/m2")]);
        std::fs::write(dir.join("aji-runtime.json"), b"not json").unwrap();
        assert_eq!(models_dirs(&dir), vec![dir.join("models")]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn auto_prefers_tensorrt_rtx_on_supported_consumer_gpus() {
        for cc in [(7, 5), (8, 6), (8, 9), (12, 0), (12, 1), (13, 0)] {
            assert!(auto_prefers_tensorrt_rtx(cc), "{cc:?}");
        }
        // Pre-Turing, and the data-center parts TensorRT-RTX doesn't support.
        for cc in [(7, 0), (8, 0), (8, 7), (9, 0), (10, 0), (11, 0), (6, 1)] {
            assert!(!auto_prefers_tensorrt_rtx(cc), "{cc:?}");
        }
    }

    fn choice(backend: UpscaleBackend, fallback: CudaFallback) -> UpscaleChoice {
        UpscaleChoice { backend, fallback }
    }

    #[test]
    fn auto_tries_tensorrt_rtx_first_only_when_installed_on_a_suited_gpu() {
        let auto = choice(UpscaleBackend::Auto, CudaFallback::Auto);
        assert_eq!(candidates(auto, true, Some((12, 0))), [TensorRtRtx, TensorRt, DirectMl]);
        assert_eq!(candidates(auto, true, Some((8, 6))), [TensorRtRtx, TensorRt, DirectMl]);
        assert_eq!(candidates(auto, true, Some((7, 5))), [TensorRtRtx, TensorRt, DirectMl]);
        assert_eq!(candidates(auto, true, Some((6, 1))), [TensorRt, DirectMl]);
        assert_eq!(candidates(auto, true, Some((9, 0))), [TensorRt, DirectMl]);
        // Not installed (or no device listed).
        assert_eq!(candidates(auto, true, None), [TensorRt, DirectMl]);
        // Off Windows there is only CUDA.
        assert_eq!(candidates(auto, false, Some((12, 0))), [TensorRt]);
        assert_eq!(candidates(auto, false, None), [TensorRt]);
        // Auto as the backend takes Auto's engines, whatever CUDA's row says.
        let left = choice(UpscaleBackend::Auto, CudaFallback::TensorRt);
        assert_eq!(candidates(left, true, Some((12, 0))), [TensorRtRtx, TensorRt, DirectMl]);
    }

    #[test]
    fn cuda_takes_its_engines_from_the_fallback_and_never_directml() {
        let cuda = |f| choice(UpscaleBackend::Cuda, f);
        // Auto engine fallback: TensorRT-RTX on a GPU it suits, else TensorRT.
        assert_eq!(candidates(cuda(CudaFallback::Auto), true, Some((8, 9))), [TensorRtRtx, TensorRt]);
        assert_eq!(candidates(cuda(CudaFallback::Auto), true, Some((9, 0))), [TensorRt]);
        assert_eq!(candidates(cuda(CudaFallback::Auto), true, None), [TensorRt]);
        for cc in [None, Some((7, 5)), Some((12, 0))] {
            assert_eq!(candidates(cuda(CudaFallback::TensorRt), true, cc), [TensorRt]);
            assert_eq!(candidates(cuda(CudaFallback::TensorRtRtx), true, cc), [TensorRtRtx, TensorRt]);
            assert_eq!(candidates(choice(UpscaleBackend::DirectMl, CudaFallback::TensorRtRtx), true, cc), [DirectMl]);
            // Linux: TensorRT only, whichever fallback was saved.
            for f in [CudaFallback::Auto, CudaFallback::TensorRt, CudaFallback::TensorRtRtx] {
                assert_eq!(candidates(cuda(f), false, cc), [TensorRt]);
            }
        }
    }

    fn dev(id: u64, name: &str, cc: Option<(i32, i32)>) -> yosh_engine::sr::aji::Device {
        yosh_engine::sr::aji::Device { id, name: name.into(), vram_bytes: 8 << 30, compute_capability: cc }
    }

    const FULL: crate::cuda::CudaRuntime = crate::cuda::CudaRuntime { trt: true, native: true };
    const NO_TRT: crate::cuda::CudaRuntime = crate::cuda::CudaRuntime { trt: false, native: true };

    #[test]
    fn cuda_picks_a_gpu_it_runs_on_with_or_without_tensorrt() {
        let t = yosh_engine::i18n::tr();
        let none = Vec::new;
        let (rtx2080, rtx3080, gtx1080) = (dev(1, "RTX 2080", Some((7, 5))), dev(2, "RTX 3080", Some((8, 6))), dev(3, "GTX 1080", Some((6, 1))));
        // With TensorRT: the RTX 20 runs CUDA; a GTX 10 is too old and skipped.
        assert_eq!(pick_device(TensorRt, Ok(vec![gtx1080.clone(), rtx2080.clone()]), FULL, none), Pick::Device(rtx2080.clone()));
        // Without TensorRT: the RTX 20 needs it, the RTX 30 runs the native kernels alone.
        assert_eq!(pick_device(TensorRt, Ok(vec![rtx2080.clone(), rtx3080.clone()]), NO_TRT, none), Pick::Device(rtx3080.clone()));
        assert_eq!(
            pick_device(TensorRt, Ok(vec![rtx2080.clone()]), NO_TRT, none),
            Pick::Next { err: Some((t.upscale_needs_trt)("RTX 2080")), needs_trt: Some("RTX 2080".into()) }
        );
        // Too old either way.
        assert_eq!(
            pick_device(TensorRt, Ok(vec![gtx1080.clone()]), NO_TRT, none),
            Pick::Next { err: Some((t.upscale_too_old)("GTX 1080")), needs_trt: None }
        );
        // TensorRT-RTX from 7.5; DirectML runs on whatever it lists.
        assert_eq!(pick_device(TensorRtRtx, Ok(vec![gtx1080.clone(), rtx2080.clone()]), NO_TRT, none), Pick::Device(rtx2080.clone()));
        assert_eq!(pick_device(DirectMl, Ok(vec![gtx1080.clone()]), NO_TRT, none), Pick::Device(gtx1080.clone()));
        // libaji's own error, and an empty list, go on to the next backend.
        assert_eq!(pick_device(TensorRt, Err("e".into()), FULL, none), Pick::Next { err: Some("e".into()), needs_trt: None });
        assert_eq!(pick_device(TensorRt, Ok(vec![]), FULL, none), Pick::Next { err: None, needs_trt: None });
        // An older libaji lists nothing without TensorRT: NVML says who needs it.
        assert_eq!(
            pick_device(TensorRt, Ok(vec![]), NO_TRT, || vec![rtx2080.clone()]),
            Pick::Next { err: Some((t.upscale_needs_trt)("RTX 2080")), needs_trt: Some("RTX 2080".into()) }
        );
        assert_eq!(pick_device(TensorRt, Ok(vec![]), NO_TRT, || vec![rtx3080.clone()]), Pick::Next { err: None, needs_trt: None });
        // ...and never picks one of NVML's GPUs, even one CUDA would run on.
        assert_eq!(
            pick_device(TensorRt, Ok(vec![]), NO_TRT, || vec![rtx3080.clone(), rtx2080.clone()]),
            Pick::Next { err: Some((t.upscale_needs_trt)("RTX 2080")), needs_trt: Some("RTX 2080".into()) }
        );
        // Two of the same card are named once.
        let twins = vec![dev(1, "RTX 2080", Some((7, 5))), dev(2, "RTX 2080", Some((7, 5)))];
        assert_eq!(gpu_names(&twins), "RTX 2080");
    }
}

#[cfg(test)]
mod native_text_tests {
    use super::{NativeText, native_text};
    use yosh_engine::sr::native::{NativeReport, NativeUse};

    fn report(models: &[(&str, Option<&str>, &str)]) -> NativeReport {
        let models = models
            .iter()
            .map(|&(m, native, why)| {
                (m.to_string(), native.map_or_else(|| NativeUse::NotUsed(why.into()), |w| NativeUse::Native(w.into())))
            })
            .collect();
        NativeReport { off: false, models }
    }

    #[test]
    fn says_whether_the_models_run_on_native_kernels() {
        let t = yosh_engine::i18n::tr();
        // DirectML, and before a model loaded: nothing.
        assert_eq!(native_text(t, None), NativeText::default());
        assert_eq!(native_text(t, Some(&report(&[]))), NativeText::default());
        let off = native_text(t, Some(&NativeReport { off: true, models: Vec::new() }));
        assert_eq!((off.summary.as_str(), off.models.len(), off.not_used.len()), ("native kernels off", 0, 0));

        let all = native_text(t, Some(&report(&[("a", Some("ESRGAN 2x"), ""), ("b", Some("ESRGAN 4x"), "")])));
        assert_eq!(all.summary, "native kernels");
        assert_eq!(all.models, ["a: native kernels (ESRGAN 2x)", "b: native kernels (ESRGAN 4x)"]);
        assert!(all.not_used.is_empty());

        let some = native_text(t, Some(&report(&[("a", Some("ESRGAN 2x"), ""), ("b", None, "not 3-channel")])));
        assert_eq!(some.summary, "native kernels for 1 of 2 models");
        assert_eq!(some.models, ["a: native kernels (ESRGAN 2x)", "Native kernels not used for b: not 3-channel"]);
        assert_eq!(some.not_used, ["Native kernels not used for b: not 3-channel"]);

        let none = native_text(t, Some(&report(&[("b", None, "needs an RTX 30 or newer")])));
        assert_eq!(none.summary, "native kernels not used");
        assert_eq!(none.not_used, ["Native kernels not used for b: needs an RTX 30 or newer"]);
    }
}

#[cfg(test)]
mod native_kernels_tests {
    use super::set_native_kernels;

    /// What libaji's getenv sees: ucrtbase.dll's environment on Windows (yosh's release build
    /// links its own C runtime statically), the C library's elsewhere.
    fn c_getenv(name: &str) -> Option<String> {
        use std::ffi::{CStr, CString, c_char};
        type Getenv = unsafe extern "C" fn(*const c_char) -> *const c_char;
        #[cfg(windows)]
        let getenv: Getenv = {
            let f = super::ucrt_proc(c"getenv").expect("ucrtbase getenv");
            // SAFETY: ucrtbase's getenv has this signature.
            unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, Getenv>(f) }
        };
        #[cfg(not(windows))]
        let getenv: Getenv = {
            unsafe extern "C" {
                fn getenv(name: *const c_char) -> *const c_char;
            }
            getenv
        };
        let n = CString::new(name).unwrap();
        // SAFETY: a NUL-terminated name; the result is copied before the environment changes.
        let v = unsafe { getenv(n.as_ptr()) };
        (!v.is_null()).then(|| unsafe { CStr::from_ptr(v) }.to_string_lossy().into_owned())
    }

    #[test]
    fn native_off_reaches_libajis_c_runtime_and_on_removes_only_ours() {
        set_native_kernels(true);
        assert_eq!(c_getenv("AJI_NATIVE"), None);
        set_native_kernels(false);
        assert_eq!(c_getenv("AJI_NATIVE").as_deref(), Some("off"));
        set_native_kernels(true);
        assert_eq!(c_getenv("AJI_NATIVE"), None);
    }
}
