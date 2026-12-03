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
    /// Ticked by default: an NVIDIA GPU TensorRT runs on, but none the native kernels run on
    /// (8.0+), so CUDA needs it. With an RTX 30 series or newer it's off by default: it's then
    /// only for custom models the native kernels can't run.
    pub default: bool,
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
    let default = without == CudaState::NeedsTensorRt;
    TensorRtNeed { nvidia, needs: needs.join(", "), default, required: !windows && default }
}

/// What a setup-made add-on has, once its install has finished: TensorRT ([`tensorrt_installed`])
/// and whether setup recorded leaving it out (`declined_tensorrt` in setup.json).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrtOnDisk {
    pub trt: bool,
    pub declined: bool,
}

impl TrtOnDisk {
    /// Whether the add-on counts as having TensorRT, given the GPUs' `default` for an add-on that
    /// says neither (installed with no NVIDIA GPU, say). A recorded decline wins over a TensorRT
    /// the system has, which setup can't take away.
    pub fn on(self, default: bool) -> bool {
        if self.declined {
            false
        } else {
            self.trt || default
        }
    }

    /// Whether the add-on has what the user chose, so their choice is applied and can go
    /// (`default`: the GPUs' default, `None` while NVML hasn't answered; it only matters for an
    /// add-on with neither TensorRT nor a decline).
    pub fn applied(self, choice: bool, default: Option<bool>) -> bool {
        let has = if self.declined || self.trt { Some(self.on(false)) } else { default };
        has == Some(choice)
    }
}

/// Settings' *Include TensorRT* box: ticked, and whether it's locked on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrtBox {
    pub on: bool,
    pub locked: bool,
}

/// [`TrtBox`] from the user's change not yet applied (`choice`: before an install, waiting for
/// an update or the next start, or an install that didn't finish), else what a finished add-on
/// has (`disk`), else the GPUs' default. Setup gets `--tensorrt` / `--no-tensorrt` from it.
pub fn tensorrt_box(choice: Option<bool>, disk: Option<TrtOnDisk>, need: &TensorRtNeed) -> TrtBox {
    let on = choice.unwrap_or_else(|| disk.map_or(need.default, |d| d.on(need.default)));
    TrtBox { on: on || need.required, locked: need.required }
}

/// What the add-on has for the CUDA backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaRuntime {
    /// TensorRT ([`tensorrt_installed`]), as far as libaji in this process can use it.
    pub trt: bool,
    /// libaji's native CUDA kernels ([`native_available`]).
    pub native: bool,
}

impl CudaRuntime {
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
/// `aji-runtime.json` names for it (a shared pack store install), else beside libaji, else (Linux)
/// where the system loader finds it (a system TensorRT of that major). `trtexec` alone, or another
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
/// system install doesn't come and go while yosh runs). Linux only: on Windows libaji loads
/// TensorRT's DLLs from its own folder and the pack folders, not PATH, so a TensorRT elsewhere
/// isn't one it uses.
#[cfg(all(feature = "sr", not(windows)))]
fn system_nvinfer() -> bool {
    static FOUND: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FOUND.get_or_init(|| yosh_engine::sr::aji::library_loads(NVINFER_LIB))
}

#[cfg(any(not(feature = "sr"), windows))]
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
        let newer = TensorRtNeed { nvidia: true, needs: String::new(), default: false, required: false };
        assert_eq!(tensorrt_need(&new, true), newer);
        assert_eq!(tensorrt_need(&new, false), newer);
        // an RTX 20 needs it: on by default; DirectML instead on Windows, no leaving it out on Linux
        let old = [g("RTX 2080", (7, 5)), g("RTX 2080", (7, 5))];
        let needs = |required| TensorRtNeed { nvidia: true, needs: "RTX 2080".into(), default: true, required };
        assert_eq!(tensorrt_need(&old, true), needs(false));
        assert_eq!(tensorrt_need(&old, false), needs(true));
        // beside a newer GPU it's optional, on Linux too
        let mixed = [g("RTX 2080", (7, 5)), g("RTX 3080", (8, 6))];
        assert!(!tensorrt_need(&mixed, false).required && !tensorrt_need(&mixed, false).default);
        assert_eq!(tensorrt_need(&mixed, false).needs, "RTX 2080");
        // too old for TensorRT, or no NVIDIA GPU: the choice doesn't matter
        assert_eq!(tensorrt_need(&[g("GTX 1080", (6, 1))], false), TensorRtNeed::default());
        assert_eq!(tensorrt_need(&[], true), TensorRtNeed::default());
    }

    #[test]
    fn the_box_is_off_on_rtx_30_and_newer_unless_tensorrt_is_installed() {
        let g = |cc| vec![("GPU".to_string(), cc)];
        let new = tensorrt_need(&g((8, 6)), true);
        let old_win = tensorrt_need(&g((7, 5)), true);
        let old_linux = tensorrt_need(&g((7, 5)), false);
        let (open, ticked, locked) = (
            TrtBox { on: false, locked: false },
            TrtBox { on: true, locked: false },
            TrtBox { on: true, locked: true },
        );
        // a fresh install: off on an RTX 30+, on for an RTX 20 (locked on Linux)
        assert_eq!(tensorrt_box(None, None, &new), open);
        assert_eq!(tensorrt_box(None, None, &old_win), ticked);
        assert_eq!(tensorrt_box(None, None, &old_linux), locked);
        // an add-on that has TensorRT keeps it; one that left it out stays without
        let has = TrtOnDisk { trt: true, declined: false };
        let left_out = TrtOnDisk { trt: false, declined: true };
        assert_eq!(tensorrt_box(None, Some(has), &new), ticked);
        assert_eq!(tensorrt_box(None, Some(left_out), &new), open);
        assert_eq!(tensorrt_box(None, Some(left_out), &old_win), open);
        // neither (installed without an NVIDIA GPU): the GPUs' default
        assert_eq!(tensorrt_box(None, Some(TrtOnDisk::default()), &new), open);
        assert_eq!(tensorrt_box(None, Some(TrtOnDisk::default()), &old_win), ticked);
        // a decline wins over a system TensorRT setup can't remove
        assert_eq!(tensorrt_box(None, Some(TrtOnDisk { trt: true, declined: true }), &new), open);
        // the user's change not applied yet wins, but Linux can't leave it out
        assert_eq!(tensorrt_box(Some(true), Some(left_out), &new), ticked);
        assert_eq!(tensorrt_box(Some(false), Some(has), &new), open);
        assert_eq!(tensorrt_box(Some(false), None, &old_linux), locked);
    }

    #[test]
    fn a_choice_is_applied_once_the_add_on_has_it() {
        let has = TrtOnDisk { trt: true, declined: false };
        let left_out = TrtOnDisk { trt: false, declined: true };
        let neither = TrtOnDisk::default();
        assert!(has.applied(true, None) && !has.applied(false, Some(false)));
        assert!(left_out.applied(false, None) && !left_out.applied(true, Some(true)));
        // neither: the default decides, and an unknown default keeps the choice
        assert!(neither.applied(false, Some(false)) && !neither.applied(false, None));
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
