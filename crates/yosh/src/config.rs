//! Persisted settings + per-volume last-read page (per-OS config dir via
//! `directories`, stored as JSON).

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Cap on the most-recently-read list (`Settings::recents`). Bounds the persisted
/// JSON and the future recents shelf; the head is the resume target.
pub const RECENTS_CAP: usize = 32;

/// Persisted window geometry so size/position/maximized survive a restart.
/// Coordinates are physical pixels: `x`/`y` are the window's outer top-left
/// (incl. decorations), `w`/`h` are the inner (client-area) size. When
/// `maximized`, the geometry is the *restored* rect to return to on un-maximize.
#[derive(Serialize, Deserialize, Clone, Copy)]
pub struct WindowState {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
    pub maximized: bool,
}

/// Chrome theme preference. `System` follows the OS day/night setting (read via
/// `winit::window::Theme`); `Light`/`Dark` force it. `Light` is the e-ink-friendly
/// mode — a white page letterbox + egui's light visuals; the dark default suits a
/// backlit monitor. The Android shell carries the same three-way choice.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum ThemePref {
    #[default]
    System,
    Light,
    Dark,
}

impl ThemePref {
    /// Resolve to dark-vs-light, consulting the cached OS night-mode flag for `System`.
    /// The Settings panel selects a variant directly, so no label/cycle helpers needed.
    pub fn is_dark(self, system_dark: bool) -> bool {
        match self {
            ThemePref::System => system_dark,
            ThemePref::Light => false,
            ThemePref::Dark => true,
        }
    }
}

/// Performance profile: how hard the reader is allowed to work this machine.
/// A single picker rather than individual knobs — the [`yosh_engine::reader::Budget`]
/// fields are interdependent (a wider prefetch window with a small cache just evicts
/// itself), so exposing them separately would only let a user build a worse
/// configuration. `Auto` (the default) follows the power source: the full desktop
/// budget on AC, the `Mid` tier on battery. The rest pin a tier, which is how a
/// machine can be held at full aggression while unplugged (`High`) or kept quiet
/// even on mains (`Low`/`Mid`). Same four-way choice — and the same wording in the
/// UI — as the Android shell's `PerfPref`.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Default, Debug)]
#[serde(rename_all = "lowercase")]
pub enum PerfPref {
    #[default]
    Auto,
    Low,
    Mid,
    High,
}

impl PerfPref {
    /// The tier this pins, or `None` for `Auto` (resolve it from the power source).
    pub fn tier(self) -> Option<yosh_engine::reader::DeviceTier> {
        use yosh_engine::reader::DeviceTier;
        match self {
            PerfPref::Auto => None,
            PerfPref::Low => Some(DeviceTier::Low),
            PerfPref::Mid => Some(DeviceTier::Mid),
            PerfPref::High => Some(DeviceTier::High),
        }
    }
}

/// Inference backend for the AI-upscaling add-on: Auto, CUDA or DirectML. `Auto` = CUDA on an
/// NVIDIA GPU it runs on, else DirectML on Windows (any DirectX 12 GPU, no engine builds); off
/// Windows, CUDA (see `addon::candidates`).
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Default, Debug)]
#[serde(rename_all = "lowercase")]
pub enum UpscaleBackend {
    #[default]
    Auto,
    #[serde(rename = "directml")]
    DirectMl,
    /// CUDA: libaji's native CUDA kernels for the models they run, TensorRT (or TensorRT-RTX)
    /// engines for the rest ([`CudaFallback`]). Stored as `tensorrt`, the token builds from before
    /// CUDA know (they run TensorRT on it): an older yosh fails the whole state.json parse on an
    /// unknown token, which would reset every setting, position and recent.
    #[serde(rename = "tensorrt", alias = "cuda")]
    Cuda,
}

/// The engines CUDA builds for the models its native kernels can't run (Settings → AI upscaling,
/// the Engine fallback row under CUDA; Windows only, Linux has TensorRT alone), as MangaJaNai GUI
/// has them. `Auto` = TensorRT-RTX where the add-on has it and it suits the GPU, else TensorRT;
/// `TensorRtRtx` falls back to TensorRT when it can't start, and per model.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum CudaFallback {
    #[default]
    Auto,
    TensorRt,
    TensorRtRtx,
}

impl CudaFallback {
    /// The token `upscale_cuda_fallback` stores.
    pub fn token(self) -> &'static str {
        match self {
            CudaFallback::Auto => "auto",
            CudaFallback::TensorRt => "tensorrt",
            CudaFallback::TensorRtRtx => "tensorrt-rtx",
        }
    }

    /// A stored token; one this build doesn't know (a newer yosh's) reads as Auto.
    pub fn from_token(token: &str) -> Self {
        match token {
            "tensorrt" => CudaFallback::TensorRt,
            "tensorrt-rtx" => CudaFallback::TensorRtRtx,
            _ => CudaFallback::Auto,
        }
    }
}

/// The backend choice with CUDA's engine fallback ([`Settings::upscale_choice`]).
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct UpscaleChoice {
    pub backend: UpscaleBackend,
    /// Kept while another backend is chosen, so CUDA gets it back; [`UpscaleChoice::engines`]
    /// is the one that applies.
    pub fallback: CudaFallback,
}

impl UpscaleChoice {
    /// The engine fallback that applies: the chosen one under CUDA on Windows, Auto otherwise
    /// (Auto as the backend uses Auto's; Linux has TensorRT only).
    #[cfg_attr(not(feature = "sr"), allow(dead_code))]
    pub fn engines(self, windows: bool) -> CudaFallback {
        if self.backend == UpscaleBackend::Cuda && windows { self.fallback } else { CudaFallback::Auto }
    }
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(default)]
pub struct Settings {
    pub direction_rtl: bool,
    /// 0 = fit window, 1 = fit width, 2 = fit height.
    pub fit: u8,
    pub layout_spread: bool,
    /// Continuous vertical-strip scroll mode (overrides page-flip layout).
    pub scroll: bool,
    /// Downscale pages on the GPU instead of on the CPU.
    pub gpu: bool,
    /// Last library root folder (browse grid).
    pub library_root: Option<String>,
    /// Most-recently-read volume paths, newest first, deduped, capped at
    /// `RECENTS_CAP`. `recents[0]` is the resume target on a no-arg launch (the
    /// first entry that still exists on disk); the same list backs the future
    /// "recently read" shelf. Same key form as `last_pages`.
    pub recents: Vec<String>,
    /// Resume the most recent volume on a no-arg launch (default on). Toggled from
    /// the top bar.
    pub resume_on_startup: bool,
    /// Volume path (folder or archive) → last-read page index.
    pub last_pages: HashMap<String, usize>,
    /// Volume path → read-tracking pair `(furthest_page_count, total_pages)`, where
    /// `furthest_page_count` is the 1-based count of the furthest page ever shown
    /// (the far page of a spread counts). Drives the library's read-state visuals:
    /// faded "finished" covers, the in-progress bar, and the per-series status. A
    /// volume with a `last_pages` entry but no `progress` entry counts as started.
    pub progress: HashMap<String, (usize, usize)>,
    /// Series folders (by path string) the user collapsed in the library. Absent ⇒
    /// expanded, so the default (everything expanded) stores nothing.
    pub collapsed: HashSet<String>,
    /// Volume path → spread pairing parity offset (0 or 1).
    pub spread_offsets: HashMap<String, u8>,
    /// Whether the keys overlay has been shown once (first-launch onboarding).
    pub help_seen: bool,
    /// Show the bottom seekbar (auto-hides; reveals when the cursor nears the
    /// bottom edge). Toggled with key `B`.
    pub seekbar_enabled: bool,
    /// Animate page flips with a quick slide + soft fade on the outgoing page
    /// (page-flip mode only). Toggled with key `T`. Off by default on desktop — a
    /// fast sweep across a large monitor is more fatiguing than on a phone (Android
    /// enables it unconditionally in its own shell).
    pub page_transition_enabled: bool,
    /// Don't let a fit stretch a page above 100% of its native resolution (issue
    /// #13) — the settings panel shows it inverted, as "Stretch small pages",
    /// because stretching is what yosh has always done. `false` (stretch) keeps
    /// that behavior bit for bit; `true` feeds [`yosh_engine::reader::Reader::fit_no_upscale`].
    /// Toggled with key `Z`.
    pub no_stretch: bool,
    /// Book-gutter shading along the inner edges of an un-joined two-page spread.
    /// Settings-panel only (no key); off by default.
    pub spine_shadow_enabled: bool,
    /// Peak darkening at the seam, 0..1.
    pub spine_shadow_strength: f32,
    /// Mouse-wheel scrolling speed in continuous-scroll mode: a multiplier on the
    /// stock 110 px per wheel line, so `1.0` is the historical feel (issue #9).
    /// Scales the **wheel only** — a finger drag is direct manipulation and stays
    /// 1:1, and a release fling continues the gesture that was actually measured.
    pub scroll_speed: f32,
    /// Chrome theme: System (follow OS) / Light (e-ink) / Dark. Cycled from the top bar.
    pub theme: ThemePref,
    /// Performance profile (Auto = full budget on AC, throttled on battery).
    pub perf: PerfPref,
    /// AI upscaling (the optional add-on): pages shown above their source size are
    /// re-drawn by a model. Off by default, and inert until the add-on is installed.
    pub upscale: bool,
    /// Read through [`Settings::upscale_choice`].
    pub upscale_backend: UpscaleBackend,
    /// Written as CUDA with the TensorRT-RTX engine fallback, so a yosh from before CUDA runs
    /// TensorRT-RTX for it (it read `tensorrt` + this as TensorRT-RTX). Read only to migrate
    /// settings saved before CUDA.
    pub upscale_tensorrt_rtx: bool,
    /// CUDA's engine fallback ([`CudaFallback::token`]). `None` in settings saved before CUDA:
    /// their TensorRT and TensorRT-RTX choices read as CUDA with that engine fallback. A plain
    /// string, so a token from a newer yosh reads as Auto instead of failing the parse.
    pub upscale_cuda_fallback: Option<String>,
    /// *Include TensorRT* as the user set it, until setup has applied it
    /// (`mangajanai setup --tensorrt` / `--no-tensorrt`): before an install, an install that
    /// didn't finish, a change waiting for an update or for the next start. `None`: what the
    /// installed add-on has, else the GPUs' default (`cuda::tensorrt_box`; off with an RTX 30
    /// series or newer, where CUDA runs on the native kernels alone).
    pub addon_tensorrt: Option<bool>,
    /// libaji's native GPU kernels (RTX 30 and newer) instead of TensorRT engines on the
    /// TensorRT backends. On by default, and in settings saved before the key existed;
    /// off runs the upscaler with `AJI_NATIVE=off` ([`crate::addon::set_native_kernels`]).
    pub upscale_native: bool,
    /// The AI-upscaling profile yosh starts on (`profiles::ProfileId::token`:
    /// "quality", "balanced", "performance", "custom1".."custom9"). A plain string,
    /// so a token from a newer yosh reads as Balanced instead of failing the parse.
    pub upscale_profile: String,
    /// Volume paths where AI upscaling was switched off with the per-book toggle
    /// (key `U`). Absent ⇒ on, so the default stores nothing.
    pub upscale_off: HashSet<String>,
    /// The add-on update was asked for while the add-on was loaded (its files
    /// can't be replaced then): run it at the next start, before the upscaler loads.
    pub addon_update_pending: bool,
    /// The same for Remove: delete the add-on at the next start, before it loads.
    pub addon_remove_pending: bool,
    /// A move of the shared pack store asked for while the add-on was loaded (on Windows a
    /// store file in use can't move): the folder to move it to, "" = back to the default path
    /// (`addon_store::Action::from_pending`). Runs at the next start, before the upscaler loads.
    pub addon_store_move_pending: Option<String>,
    /// UI language as a `yosh_engine::i18n::Lang` token ("ja", "zh-Hant", …), or
    /// `None` to follow the OS display language.
    pub language: Option<String>,
    /// Last window geometry (size/position/maximized). None until first saved.
    pub window: Option<WindowState>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            direction_rtl: true, // manga default
            fit: 0,
            layout_spread: false,
            scroll: false,
            gpu: false,
            library_root: None,
            recents: Vec::new(),
            resume_on_startup: true,
            last_pages: HashMap::new(),
            progress: HashMap::new(),
            collapsed: HashSet::new(),
            spread_offsets: HashMap::new(),
            help_seen: false,
            seekbar_enabled: true,
            page_transition_enabled: false, // desktop default off; Android shell forces on
            no_stretch: false,              // stretch-to-fit, as yosh has always done
            spine_shadow_enabled: false,
            spine_shadow_strength: 0.55,
            scroll_speed: 1.0, // the stock 110 px per wheel line
            // Dark by default on desktop (a backlit monitor); intentionally unlike the
            // Android shell, which defaults to System so e-ink panels get Light.
            theme: ThemePref::Dark,
            perf: PerfPref::Auto,
            upscale: false,
            upscale_backend: UpscaleBackend::Auto,
            upscale_tensorrt_rtx: false,
            upscale_cuda_fallback: None,
            addon_tensorrt: None,
            upscale_native: true,
            upscale_profile: "balanced".into(),
            upscale_off: HashSet::new(),
            addon_update_pending: false,
            addon_remove_pending: false,
            addon_store_move_pending: None,
            language: None,
            window: None,
        }
    }
}

impl Settings {
    /// The upscaling backend and CUDA's engine fallback. Settings saved before CUDA chose
    /// TensorRT or TensorRT-RTX as backends: those read as CUDA with that engine fallback, as
    /// MangaJaNai GUI migrates them. A yosh from before CUDA that saves the settings drops
    /// `upscale_cuda_fallback`, so after a trip through one an Auto engine fallback comes back
    /// as TensorRT (TensorRT-RTX survives, in `upscale_tensorrt_rtx`): there is no older key to
    /// keep Auto in.
    pub fn upscale_choice(&self) -> UpscaleChoice {
        let fallback = match &self.upscale_cuda_fallback {
            Some(token) => CudaFallback::from_token(token),
            None if self.upscale_backend == UpscaleBackend::Cuda && self.upscale_tensorrt_rtx => CudaFallback::TensorRtRtx,
            None if self.upscale_backend == UpscaleBackend::Cuda => CudaFallback::TensorRt,
            None => CudaFallback::Auto,
        };
        UpscaleChoice { backend: self.upscale_backend, fallback }
    }

    /// Store a backend choice, in a form a yosh from before CUDA still reads (CUDA as
    /// `tensorrt`, its TensorRT-RTX fallback as `upscale_tensorrt_rtx`).
    pub fn set_upscale_choice(&mut self, c: UpscaleChoice) {
        self.upscale_backend = c.backend;
        self.upscale_cuda_fallback = Some(c.fallback.token().to_string());
        self.upscale_tensorrt_rtx = c.backend == UpscaleBackend::Cuda && c.fallback == CudaFallback::TensorRtRtx;
    }
}

/// Portable mode is on when a `yosh-portable.txt` marker sits next to the exe — or
/// during a `--flipbench` run, which must neither read the user's settings (runs
/// have to be reproducible) nor write them.
fn is_portable_dir(dir: &std::path::Path) -> bool {
    dir.join("yosh-portable.txt").exists() || crate::flipbench_active()
}

fn config_file() -> Option<PathBuf> {
    // Portable mode: a `yosh-portable.txt` marker next to the exe keeps config
    // beside the exe (travels with the app, leaves nothing in %APPDATA%). The
    // portable zip ships the marker; the installer does not.
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
        && is_portable_dir(dir)
    {
        return Some(dir.join("yosh-state.json"));
    }
    directories::ProjectDirs::from("", "the-database", "yosh")
        .map(|d| d.config_dir().join("state.json"))
}

/// Whether this yosh is portable (a `yosh-portable.txt` marker beside the exe).
pub fn portable() -> bool {
    std::env::current_exe().ok().and_then(|e| e.parent().map(is_portable_dir)).unwrap_or(false)
}

/// The AI-upscaling add-on's directory (see `addon.rs`): beside the exe in portable
/// mode, else under the per-OS local data dir. `None` if neither resolves.
pub fn addon_dir() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
        && is_portable_dir(dir)
    {
        return Some(dir.join("yosh-addons").join("upscale"));
    }
    directories::ProjectDirs::from("", "the-database", "yosh")
        .map(|d| d.data_local_dir().join("addons").join("upscale"))
}

/// Directory for the cover-thumbnail cache. Portable mode keeps it beside the exe
/// (so it travels with the app and leaves nothing in the user profile); otherwise
/// it's the per-OS cache dir. `None` if neither can be resolved.
pub fn cache_dir() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
        && is_portable_dir(dir)
    {
        return Some(dir.join("yosh-thumbs"));
    }
    directories::ProjectDirs::from("", "the-database", "yosh")
        .map(|d| d.cache_dir().join("thumbs"))
}

pub fn load() -> Settings {
    config_file()
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

/// Persist the settings. One file holds every setting, reading position and
/// recent, so the write is atomic — a temp file plus a rename over the target
/// (same trick as `thumbcache::store`). A plain `fs::write` killed mid-flight
/// leaves truncated JSON, which `load()` silently discards for defaults; the
/// rename either lands whole or not at all. Both `config_file()` branches keep
/// the temp beside the target, so it's a same-volume atomic replace on Windows
/// and POSIX alike. Best-effort throughout: a failed write leaves the previous
/// state file intact.
pub fn save(settings: &Settings) {
    let Some(path) = config_file() else { return };
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Ok(json) = serde_json::to_vec_pretty(settings) {
        // The UI thread is the only writer, so a fixed temp name can't collide.
        let tmp = path.with_extension("tmp");
        if std::fs::write(&tmp, json).is_ok() {
            let _ = std::fs::rename(&tmp, &path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A state file written by an older build has no `perf` key at all. The
    /// container-level `#[serde(default)]` must fill it from `Settings::default()`
    /// rather than failing the whole parse — a failed parse is silently swallowed by
    /// `load()`, which would reset every setting, position and recent the user had.
    #[test]
    fn old_state_json_without_perf_still_loads() {
        let old = r#"{
            "direction_rtl": false,
            "fit": 2,
            "theme": "light",
            "recents": ["C:\\books\\vol1.cbz"],
            "help_seen": true
        }"#;
        let s: Settings = serde_json::from_str(old).expect("old state.json must still parse");
        assert_eq!(s.perf, PerfPref::Auto, "missing perf defaults to Auto");
        assert!(!s.spine_shadow_enabled, "missing spine shadow defaults to off");
        assert_eq!(s.spine_shadow_strength, 0.55);
        assert_eq!(s.scroll_speed, 1.0, "missing scroll speed keeps the stock wheel feel");
        assert!(!s.no_stretch, "missing no-stretch defaults to off (stretch to fit)");
        // The keys that *were* present survive, so this isn't a silent reset.
        assert!(!s.direction_rtl);
        assert_eq!(s.fit, 2);
        assert!(matches!(s.theme, ThemePref::Light));
        assert_eq!(s.recents.len(), 1);
    }

    /// The persisted tokens are the lowercase variant names, and they round-trip.
    #[test]
    fn perf_pref_round_trips_as_lowercase_tokens() {
        for (pref, token) in [
            (PerfPref::Auto, "\"auto\""),
            (PerfPref::Low, "\"low\""),
            (PerfPref::Mid, "\"mid\""),
            (PerfPref::High, "\"high\""),
        ] {
            assert_eq!(serde_json::to_string(&pref).unwrap(), token);
            assert_eq!(serde_json::from_str::<PerfPref>(token).unwrap(), pref);
        }
    }

    #[test]
    fn native_kernels_default_on_and_round_trip() {
        let old: Settings = serde_json::from_str(r#"{"upscale":true}"#).unwrap();
        assert!(old.upscale_native, "settings saved before the key keep native kernels on");
        let s = Settings { upscale_native: false, ..Default::default() };
        let back: Settings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert!(!back.upscale_native);
    }

    /// Settings saved before CUDA: TensorRT and TensorRT-RTX were backends. They read as CUDA
    /// with that engine fallback; Auto and DirectML stay, with Auto's.
    #[test]
    fn backends_saved_before_cuda_migrate_to_cuda_with_that_fallback() {
        let read = |json: &str| serde_json::from_str::<Settings>(json).unwrap().upscale_choice();
        let cuda = |fallback| UpscaleChoice { backend: UpscaleBackend::Cuda, fallback };
        assert_eq!(read(r#"{"upscale_backend":"tensorrt"}"#), cuda(CudaFallback::TensorRt));
        assert_eq!(read(r#"{"upscale_backend":"tensorrt","upscale_tensorrt_rtx":false}"#), cuda(CudaFallback::TensorRt));
        assert_eq!(read(r#"{"upscale_backend":"tensorrt","upscale_tensorrt_rtx":true}"#), cuda(CudaFallback::TensorRtRtx));
        for (json, backend) in [
            (r#"{}"#, UpscaleBackend::Auto),
            (r#"{"upscale_backend":"auto"}"#, UpscaleBackend::Auto),
            (r#"{"upscale_backend":"directml"}"#, UpscaleBackend::DirectMl),
        ] {
            assert_eq!(read(json), UpscaleChoice { backend, fallback: CudaFallback::Auto }, "{json}");
        }
        // Linux has TensorRT only: a migrated TensorRT-RTX choice applies as Auto there.
        assert_eq!(cuda(CudaFallback::TensorRtRtx).engines(false), CudaFallback::Auto);
        assert_eq!(cuda(CudaFallback::TensorRtRtx).engines(true), CudaFallback::TensorRtRtx);
        // Auto and DirectML use Auto's engines, whatever CUDA's row was left on.
        let auto = UpscaleChoice { backend: UpscaleBackend::Auto, fallback: CudaFallback::TensorRt };
        assert_eq!(auto.engines(true), CudaFallback::Auto);
        // A saved "cuda" (written by hand) and a newer build's fallback token read too.
        assert_eq!(read(r#"{"upscale_backend":"cuda","upscale_cuda_fallback":"auto"}"#), cuda(CudaFallback::Auto));
        assert_eq!(read(r#"{"upscale_backend":"tensorrt","upscale_cuda_fallback":"vulkan"}"#), cuda(CudaFallback::Auto));
    }

    /// Once chosen here, the choice round-trips and the file stays readable by a yosh from
    /// before CUDA, which knows neither the CUDA token nor the fallback key: it runs CUDA as
    /// TensorRT, and the TensorRT-RTX fallback as TensorRT-RTX.
    #[test]
    fn cuda_choices_round_trip_and_stay_readable_by_older_builds() {
        #[derive(Deserialize)]
        struct Old {
            upscale_backend: OldBackend,
            #[serde(default)]
            upscale_tensorrt_rtx: bool,
        }
        #[derive(Deserialize, Debug, PartialEq)]
        #[serde(rename_all = "lowercase")]
        enum OldBackend {
            Auto,
            #[serde(rename = "directml")]
            DirectMl,
            #[serde(rename = "tensorrt")]
            TensorRt,
        }
        use CudaFallback as F;
        use UpscaleBackend as B;
        for backend in [B::Auto, B::DirectMl, B::Cuda] {
            for fallback in [F::Auto, F::TensorRt, F::TensorRtRtx] {
                let c = UpscaleChoice { backend, fallback };
                let mut s = Settings::default();
                s.set_upscale_choice(c);
                let json = serde_json::to_string(&s).unwrap();
                let back: Settings = serde_json::from_str(&json).unwrap();
                assert_eq!(back.upscale_choice(), c, "{json}");
                let old: Old = serde_json::from_str(&json).expect("older builds must still parse");
                let want = match backend {
                    B::Auto => OldBackend::Auto,
                    B::DirectMl => OldBackend::DirectMl,
                    B::Cuda => OldBackend::TensorRt,
                };
                assert_eq!(old.upscale_backend, want, "{json}");
                assert_eq!(old.upscale_tensorrt_rtx, backend == B::Cuda && fallback == F::TensorRtRtx, "{json}");
            }
        }
        assert!(!serde_json::to_string(&UpscaleBackend::Cuda).unwrap().contains("cuda"));
    }

    #[test]
    fn the_addons_tensorrt_has_no_choice_until_the_user_makes_one() {
        assert_eq!(Settings::default().addon_tensorrt, None);
        let old: Settings = serde_json::from_str(r#"{"upscale":true}"#).unwrap();
        assert_eq!(old.addon_tensorrt, None, "settings saved before the key take the GPUs' default");
        let off: Settings = serde_json::from_str(r#"{"addon_tensorrt":false}"#).unwrap();
        assert_eq!(off.addon_tensorrt, Some(false));
    }

    /// `Auto` defers to the power source; every other choice pins its tier.
    #[test]
    fn perf_pref_tier_mapping() {
        use yosh_engine::reader::DeviceTier;
        assert_eq!(PerfPref::Auto.tier(), None);
        assert_eq!(PerfPref::Low.tier(), Some(DeviceTier::Low));
        assert_eq!(PerfPref::Mid.tier(), Some(DeviceTier::Mid));
        assert_eq!(PerfPref::High.tier(), Some(DeviceTier::High));
    }
}
