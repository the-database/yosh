//! The OS seam: what the shell asks of the platform crate.

use super::*;
use yosh_engine::sr::native::NativeReport;
use yosh_engine::sr::rules::SrRule;
use yosh_engine::sr::{SrFallback, SrOutcome};

/// The slow half of opening a picked document: read and parse it into a page
/// source. Built on the UI thread by [`Platform::open_picked`], run on the open
/// worker.
pub type PickedJob = Box<dyn FnOnce() -> Result<Arc<dyn PageSource>, String> + Send>;

/// The slow half of starting an AI upscaler (loading the library, opening the GPU
/// context): built on the UI thread by [`Platform::upscaler`], run on a worker so it
/// never stalls a frame. `Err`: why it couldn't start, shown under the setting.
pub type UpscalerJob = Box<dyn FnOnce() -> Result<Arc<dyn Upscaler>, String> + Send>;

/// Everything the mobile shell asks of the OS. Android implements it over JNI to
/// `YoshActivity` plus `/proc` and sysfs probes (`yosh_android::AndroidPlatform`).
///
/// Every method is called on the event-loop thread, so an implementation may hold
/// thread-bound OS objects; only the jobs it returns ([`PickedJob`], [`UpscalerJob`])
/// cross threads.
pub trait Platform: 'static {
    /// The app-private directory the shell's state files live in.
    fn data_dir(&self) -> Option<PathBuf>;
    /// The library folder used until the user picks one (and the test for "no
    /// library configured yet").
    fn default_library_root(&self) -> PathBuf;
    /// Whether the app may browse the library folder by path.
    fn has_library_access(&self) -> bool;
    /// Ask the user for that access (Android: the all-files settings screen).
    fn request_library_access(&self);
    /// Show the system document picker; its result is collected by `take_picked`.
    fn launch_picker(&self);
    /// The identity key of a document the picker has returned, if one has.
    fn take_picked(&self) -> Option<String>;
    /// The identity key of a document another app opened in this one ("Open in"), if one is
    /// waiting. Checked on every frame and at launch (where it wins over resuming), so it
    /// must be cheap; opened through `open_picked` like a picked one.
    fn take_opened(&self) -> Option<String> {
        None
    }
    /// Whether a `resumed` after `suspended` tears down and rebuilds the GPU context and the
    /// whole App. Android: yes (a new surface, which some GPUs reject against the old
    /// adapter). iOS: no. winit sends suspended/resumed for every resign/become-active
    /// (Control Center, a banner, the app switcher), the surface stays valid, and the shell
    /// sheds memory when the window is occluded (the app entered the background) instead.
    /// Default: yes.
    fn rebuild_on_resume(&self) -> bool {
        true
    }
    /// The name of a book the platform is still getting ready to hand over (iOS: copying
    /// one another app opened in yosh), for the shell's "Opening…" card meanwhile; asked
    /// every frame, so keep it cheap. Default: none.
    fn pending_open(&self) -> Option<String> {
        None
    }
    /// A failure the platform hit outside any call (iOS: copying a book another app handed
    /// over), for the shell to show once. Default: none.
    fn take_error(&self) -> Option<String> {
        None
    }
    /// Whether [`Platform::upscaler`] can provide AI upscaling here; shows the settings row.
    /// Asked once per App build. Default: no.
    fn can_upscale(&self) -> bool {
        false
    }
    /// The job that starts an AI upscaler ([`yosh_engine::sr`]) for the reader, asked for when
    /// the user turns upscaling on (or at launch with it on) and run on a worker thread; keep
    /// this call itself cheap. `waker` schedules a frame when a model becomes ready. `None`:
    /// it can't start (already logged). Default: none.
    fn upscaler(&self, _waker: Option<Waker>) -> Option<UpscalerJob> {
        None
    }
    /// Resolve a picked document's key on this thread and return the job that
    /// reads it. `None` = it couldn't be opened (already logged).
    fn open_picked(&self, key: &str) -> Option<PickedJob>;
    /// The OS is in dark mode (resolves the `System` theme).
    fn system_dark(&self) -> bool;
    /// The UI locale's BCP-47 tag ("" if unknown, which resolves to English).
    fn locale_tag(&self) -> String;
    /// Hold (true) / release (false) the screen awake.
    fn set_keep_screen_on(&self, on: bool);
    /// Hide (true) / show (false) the system bars.
    fn set_immersive(&self, on: bool);
    /// How far chrome must sit below the top edge while the bars show, in px.
    fn top_inset_px(&self) -> i32;
    /// `(total, available)` device RAM in MB.
    fn mem_mb(&self) -> (u64, u64);
    /// Highest CPU clock the device advertises, in kHz, if readable.
    fn max_cpu_khz(&self) -> Option<u64>;
    /// A CJK font collection (Noto Sans CJK face order) for the UI's fallback.
    fn cjk_font_bytes(&self) -> Option<Vec<u8>>;
    /// The CJK fallback fonts, most preferred first, as (font file, face in it), for
    /// the UI language's CJK preference `lang_face` (Noto Sans CJK's face order:
    /// 0 Japanese, 1 Korean, 2 Simplified Chinese, 3 Traditional Chinese). For
    /// platforms whose CJK fonts are separate files; the slices live for the process
    /// (typically mapped, not copied). Default `None`: the one collection from
    /// `cjk_font_bytes`, at face `lang_face`.
    fn cjk_fonts(&self, _lang_face: u32) -> Option<Vec<(&'static [u8], u32)>> {
        None
    }
    /// A key press the shell didn't use (Android: a volume key goes back to the
    /// system volume).
    fn unused_key(&self, code: KeyCode);
    /// How the library's location reads in the library header. Default: the path.
    /// (iOS: the app's own folder, as the Files app names it.)
    fn library_label(&self, root: &Path) -> String {
        root.display().to_string()
    }
    /// Whether the user may point the library at another folder ("Change library…").
    /// Default yes. (iOS: no; the sandbox only lets the app browse its own folder.)
    fn can_change_library(&self) -> bool {
        true
    }
    /// Whether `default_library_root` can move between runs, so paths under it are
    /// persisted relative to it (`@lib/…`). Default no: the files keep absolute paths,
    /// as before. (iOS: yes; the app's container path changes on reinstall, and Apple
    /// doesn't promise it across updates.)
    fn relocatable_library(&self) -> bool {
        false
    }
}

/// An upscaler that logs one line per page (size, model, time): on a device the log is
/// the only place that shows what upscaling costs. For a platform's [`Platform::upscaler`].
pub struct LoggedUpscaler<U>(pub U);

impl<U: Upscaler> Upscaler for LoggedUpscaler<U> {
    fn upscale(
        &self,
        w: u32,
        h: u32,
        channels: u32,
        pixels: &[u8],
        target_scale: f32,
        cancel: &dyn Fn() -> bool,
    ) -> SrOutcome {
        let t = Instant::now();
        let out = self.0.upscale(w, h, channels, pixels, target_scale, cancel);
        let ms = t.elapsed().as_millis();
        match &out {
            SrOutcome::Done { scale, model, .. } => log::info!("upscale: {w}x{h} x{scale} {model}: {ms} ms"),
            SrOutcome::Skip => log::info!("upscale: {w}x{h}: no model"),
            SrOutcome::NotReady => log::info!("upscale: {w}x{h}: not ready"),
            SrOutcome::Cancelled => log::info!("upscale: {w}x{h}: cancelled after {ms} ms"),
            SrOutcome::Failed(e) => log::warn!("upscale: {w}x{h}: {e}"),
        }
        out
    }
    fn epoch(&self) -> u64 {
        self.0.epoch()
    }
    fn model_for(&self, src_h: u32, gray: bool, target_scale: f32) -> Option<Arc<str>> {
        self.0.model_for(src_h, gray, target_scale)
    }
    fn auto_levels(&self, src_h: u32, gray: bool, target_scale: f32) -> bool {
        self.0.auto_levels(src_h, gray, target_scale)
    }
    fn set_rules(&self, rules: Vec<SrRule>) {
        self.0.set_rules(rules)
    }
    fn fallback(&self) -> Option<SrFallback> {
        self.0.fallback()
    }
    fn native_kernels(&self) -> Option<NativeReport> {
        self.0.native_kernels()
    }
    fn release_gpu(&self) -> bool {
        self.0.release_gpu()
    }
    fn idle_since(&self) -> Option<Instant> {
        self.0.idle_since()
    }
}
