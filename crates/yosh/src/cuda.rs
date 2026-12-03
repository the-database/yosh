//! What the CUDA backend can do on a GPU: libaji's native CUDA kernels for the models they run,
//! TensorRT engines for the rest. TensorRT is an optional part of the add-on (MangaJaNaiCLI's
//! `setup --no-tensorrt`): without it libaji (v0.35.1+) serves the CUDA backend from its native
//! kernels alone (`aji_cuda`), which need compute capability 8.0 (RTX 30 series) and nothing but
//! the NVIDIA driver. An RTX 20 / GTX 16 series GPU (7.5) then needs TensorRT for CUDA, and an
//! older one can't run CUDA at all. The same rule as MangaJaNaiCLI's `nvml::cuda_support` and
//! MangaJaNai GUI's `GpuSupport.CudaStateOf`.
// Without the add-on loader (`sr` off) only the TensorRT choice in Settings uses this.
#![cfg_attr(not(feature = "sr"), allow(dead_code))]

use std::path::{Path, PathBuf};

/// The oldest compute capability TensorRT (and TensorRT-RTX) runs on: Turing, the RTX 20 /
/// GTX 16 series.
pub const TRT_MIN_COMPUTE: (i32, i32) = (7, 5);

/// The oldest compute capability libaji's native CUDA kernels run on without TensorRT: Ampere,
/// the RTX 30 series.
pub const NATIVE_MIN_COMPUTE: (i32, i32) = (8, 0);

/// TensorRT's main library, of the major libaji's TensorRT backend (`aji_trt`) is built against.
pub const NVINFER_LIB: &str = if cfg!(windows) { "nvinfer_11.dll" } else { "libnvinfer.so.11" };

/// libaji's native CUDA kernels, beside libaji (v0.35.1+).
pub const NATIVE_LIB: &str = if cfg!(windows) { "aji_cuda.dll" } else { "libaji_cuda.so" };

/// How the CUDA backend runs on one GPU ([`cuda_state`]), or on the machine ([`machine_state`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaState {
    /// TensorRT installed: the native kernels first, TensorRT engines for the models they can't run.
    Full,
    /// No TensorRT, an RTX 30 series or newer GPU: the native kernels alone; a model they can't
    /// run fails (Auto on Windows runs it on DirectML instead).
    NativeOnly,
    /// No TensorRT, and the native kernels can't run here: an RTX 20 / GTX 16 series GPU, one whose
    /// compute capability isn't known, or no `aji_cuda` beside libaji.
    NeedsTensorRt,
    /// Older than compute capability 7.5: no CUDA backend at all.
    TooOld,
    /// No NVIDIA GPU ([`machine_state`] only).
    NoNvidia,
}

impl CudaState {
    /// Whether CUDA upscales on this GPU.
    pub fn usable(self) -> bool {
        matches!(self, CudaState::Full | CudaState::NativeOnly)
    }
}

/// [`CudaState`] of a GPU of compute capability `cc` (`None`: unknown, which counts as a GPU the
/// engines run on, as before the native kernels ran alone), with `engines` (TensorRT) installed or
/// not and the native kernels (`native`) beside libaji or not.
pub fn cuda_state(cc: Option<(i32, i32)>, engines: bool, native: bool) -> CudaState {
    if cc.is_some_and(|c| c < TRT_MIN_COMPUTE) {
        return CudaState::TooOld;
    }
    if engines {
        return CudaState::Full;
    }
    match cc {
        Some(c) if native && c >= NATIVE_MIN_COMPUTE => CudaState::NativeOnly,
        _ => CudaState::NeedsTensorRt,
    }
}

/// The best [`CudaState`] among the NVIDIA GPUs of these compute capabilities (`NoNvidia` for
/// none): what the machine can do with CUDA.
pub fn machine_state(ccs: &[(i32, i32)], engines: bool, native: bool) -> CudaState {
    let rank = |s: CudaState| match s {
        CudaState::Full => 0,
        CudaState::NativeOnly => 1,
        CudaState::NeedsTensorRt => 2,
        CudaState::TooOld => 3,
        CudaState::NoNvidia => 4,
    };
    ccs.iter().map(|&cc| cuda_state(Some(cc), engines, native)).min_by_key(|&s| rank(s)).unwrap_or(CudaState::NoNvidia)
}

/// What leaving TensorRT out of the add-on means for this machine's NVIDIA GPUs (Settings → AI
/// upscaling → *Include TensorRT*), from their names and compute capabilities.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TensorRtNeed {
    /// An NVIDIA GPU TensorRT runs on (7.5+) is here: the choice matters. Without one, setup
    /// installs no TensorRT anyway.
    pub nvidia: bool,
    /// The RTX 20 / GTX 16 series GPUs, which need TensorRT for CUDA ("A, B"; empty for none).
    pub needs: String,
    /// It can't be left out: Linux, where CUDA is the only backend, with no GPU the native kernels
    /// run on (MangaJaNaiCLI's setup refuses `--no-tensorrt` there).
    pub required: bool,
}

/// [`TensorRtNeed`] for these GPUs (name, compute capability), on Windows or not.
pub fn tensorrt_need(gpus: &[(String, (i32, i32))], windows: bool) -> TensorRtNeed {
    let ccs: Vec<_> = gpus.iter().map(|(_, cc)| *cc).collect();
    // With TensorRT every GPU from 7.5 runs CUDA; without it, the machine's best state says
    // whether any GPU still does.
    let nvidia = machine_state(&ccs, true, true) == CudaState::Full;
    let without = machine_state(&ccs, false, true);
    let mut needs: Vec<&str> = Vec::new();
    for (name, cc) in gpus {
        if cuda_state(Some(*cc), false, true) == CudaState::NeedsTensorRt && !needs.contains(&name.as_str()) {
            needs.push(name);
        }
    }
    TensorRtNeed { nvidia, needs: needs.join(", "), required: !windows && without == CudaState::NeedsTensorRt }
}

/// What the add-on has for the CUDA backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaRuntime {
    /// TensorRT ([`tensorrt_installed`]).
    pub trt: bool,
    /// libaji's native CUDA kernels ([`native_available`]).
    pub native: bool,
}

impl CudaRuntime {
    /// What the add-on in `dir` has.
    pub fn probe(dir: &Path) -> Self {
        CudaRuntime { trt: tensorrt_installed(dir), native: native_available(dir) }
    }

    /// [`cuda_state`] of a GPU of compute capability `cc` with this runtime.
    pub fn state(self, cc: Option<(i32, i32)>) -> CudaState {
        cuda_state(cc, self.trt, self.native)
    }
}

/// Whether libaji's native CUDA kernels are beside libaji in `dir`.
pub fn native_available(dir: &Path) -> bool {
    dir.join(NATIVE_LIB).is_file()
}

/// Whether the TensorRT runtime libaji's TensorRT backend loads is installed for the add-on in
/// `dir`, as MangaJaNaiCLI decides it: [`NVINFER_LIB`] in the pack folder the add-on's
/// `aji-runtime.json` names for it (a shared pack store install), else beside libaji, else where
/// the system loader finds it (a system TensorRT of that major). `trtexec` alone, or another
/// major's TensorRT, doesn't count.
pub fn tensorrt_installed(dir: &Path) -> bool {
    let json = std::env::var_os("AJI_RUNTIME_JSON")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| dir.join("aji-runtime.json"));
    tensorrt_installed_in(dir, &json, system_nvinfer)
}

/// [`tensorrt_installed`] with the `aji-runtime.json` path and the system loader's answer given.
fn tensorrt_installed_in(dir: &Path, json: &Path, system: impl FnOnce() -> bool) -> bool {
    let packs = runtime_pack(json, "trt").unwrap_or_else(|| dir.to_path_buf());
    packs.join(NVINFER_LIB).is_file() || system()
}

/// The pack folder `key` (`trt`, `trtrtx`) names in the `aji-runtime.json` at `json`, if that
/// folder exists. A relative folder resolves against the file's own folder, as libaji does.
fn runtime_pack(json: &Path, key: &str) -> Option<PathBuf> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(json).ok()?).ok()?;
    let s = match &v[key] {
        serde_json::Value::String(s) => s.as_str(),
        serde_json::Value::Array(a) => a.iter().find_map(|x| x.as_str())?,
        _ => return None,
    };
    let dir = if Path::new(s).is_absolute() { PathBuf::from(s) } else { json.parent()?.join(s) };
    dir.is_dir().then_some(dir)
}

/// Whether the system loader finds [`NVINFER_LIB`] (loaded and unloaded again, once a run: a
/// system install doesn't come and go while yosh runs).
#[cfg(feature = "sr")]
fn system_nvinfer() -> bool {
    static FOUND: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FOUND.get_or_init(|| yosh_engine::sr::aji::library_loads(NVINFER_LIB))
}

#[cfg(not(feature = "sr"))]
fn system_nvinfer() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_follows_the_compute_capability_and_what_is_installed() {
        use CudaState::*;
        // (cc, with TensorRT, without it), the native kernels beside libaji
        for (cc, with, without) in [
            (Some((6, 1)), TooOld, TooOld),             // GTX 10 series
            (Some((7, 0)), TooOld, TooOld),             // V100
            (Some((7, 5)), Full, NeedsTensorRt),        // RTX 20 / GTX 16 series
            (Some((8, 0)), Full, NativeOnly),           // A100
            (Some((8, 6)), Full, NativeOnly),           // RTX 30 series
            (Some((12, 0)), Full, NativeOnly),          // RTX 50 series
            (None, Full, NeedsTensorRt),                // unknown
        ] {
            assert_eq!(cuda_state(cc, true, true), with, "{cc:?} with TensorRT");
            assert_eq!(cuda_state(cc, false, true), without, "{cc:?} without TensorRT");
        }
        // without aji_cuda (an add-on from before libaji v0.35.1), CUDA is TensorRT's alone
        assert_eq!(cuda_state(Some((8, 6)), false, false), NeedsTensorRt);
        assert_eq!(cuda_state(Some((8, 6)), true, false), Full);
        assert!(Full.usable() && NativeOnly.usable());
        assert!(!NeedsTensorRt.usable() && !TooOld.usable() && !NoNvidia.usable());
    }

    #[test]
    fn the_machine_takes_its_best_gpu() {
        use CudaState::*;
        assert_eq!(machine_state(&[], true, true), NoNvidia);
        assert_eq!(machine_state(&[(6, 1)], true, true), TooOld);
        assert_eq!(machine_state(&[(6, 1), (7, 5)], false, true), NeedsTensorRt);
        assert_eq!(machine_state(&[(7, 5), (8, 6)], false, true), NativeOnly);
        assert_eq!(machine_state(&[(7, 5), (8, 6)], true, true), Full);
    }

    #[test]
    fn tensorrt_is_needed_on_rtx_20_and_required_on_linux_without_a_newer_gpu() {
        let g = |name: &str, cc| (name.to_string(), cc);
        // RTX 30 and newer run without it
        let new = [g("RTX 3080", (8, 6))];
        assert_eq!(tensorrt_need(&new, true), TensorRtNeed { nvidia: true, needs: String::new(), required: false });
        assert_eq!(tensorrt_need(&new, false), TensorRtNeed { nvidia: true, needs: String::new(), required: false });
        // an RTX 20 needs it: DirectML instead on Windows, no leaving it out on Linux
        let old = [g("RTX 2080", (7, 5)), g("RTX 2080", (7, 5))];
        assert_eq!(tensorrt_need(&old, true), TensorRtNeed { nvidia: true, needs: "RTX 2080".into(), required: false });
        assert_eq!(tensorrt_need(&old, false), TensorRtNeed { nvidia: true, needs: "RTX 2080".into(), required: true });
        // beside a newer GPU, Linux can leave it out too
        let mixed = [g("RTX 2080", (7, 5)), g("RTX 3080", (8, 6))];
        assert!(!tensorrt_need(&mixed, false).required);
        assert_eq!(tensorrt_need(&mixed, false).needs, "RTX 2080");
        // too old for TensorRT, or no NVIDIA GPU: the choice doesn't matter
        assert_eq!(tensorrt_need(&[g("GTX 1080", (6, 1))], false), TensorRtNeed::default());
        assert_eq!(tensorrt_need(&[], true), TensorRtNeed::default());
    }

    #[test]
    fn tensorrt_counts_only_with_nvinfer() {
        let root = std::env::temp_dir().join(format!("yosh-cuda-runtime-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (addon, pack) = (root.join("addon"), root.join("store").join("trt"));
        std::fs::create_dir_all(&addon).unwrap();
        std::fs::create_dir_all(&pack).unwrap();
        let json = addon.join("aji-runtime.json");
        let no = || false;
        // nothing: no TensorRT, unless the system has it
        assert!(!tensorrt_installed_in(&addon, &json, no));
        assert!(tensorrt_installed_in(&addon, &json, || true));
        // trtexec alone isn't TensorRT
        std::fs::write(addon.join(if cfg!(windows) { "trtexec.exe" } else { "trtexec" }), b"x").unwrap();
        assert!(!tensorrt_installed_in(&addon, &json, no));
        // beside libaji (a private install)
        std::fs::write(addon.join(NVINFER_LIB), b"x").unwrap();
        assert!(tensorrt_installed_in(&addon, &json, no));
        std::fs::remove_file(addon.join(NVINFER_LIB)).unwrap();
        // in the store's pack folder aji-runtime.json names (relative to the file)
        std::fs::write(&json, r#"{"format":1,"trt":"../store/trt","models":[]}"#).unwrap();
        assert!(!tensorrt_installed_in(&addon, &json, no));
        std::fs::write(pack.join(NVINFER_LIB), b"x").unwrap();
        assert!(tensorrt_installed_in(&addon, &json, no));
        // a store install that left TensorRT out names no trt pack
        std::fs::write(&json, r#"{"format":1,"models":[]}"#).unwrap();
        assert!(!tensorrt_installed_in(&addon, &json, no));
        // the native kernels: aji_cuda beside libaji
        assert!(!native_available(&addon));
        std::fs::write(addon.join(NATIVE_LIB), b"x").unwrap();
        assert!(native_available(&addon));
        let _ = std::fs::remove_dir_all(&root);
    }
}
