//! iOS / iPadOS shell for yosh: the platform glue under the shared mobile shell
//! ([`yosh_mobile`]).
//!
//! `yosh_ios_main` (called from the Xcode wrapper app's `main`, `app/main.m`) builds a
//! [`Shell`] over [`IosPlatform`] and runs it on winit's iOS event loop, which runs
//! `UIApplicationMain` itself and never returns. `IosPlatform` is the shell's view of the OS
//! through UIKit:
//! - the library is the app's own Documents folder, which the Files app shows as
//!   "On My iPad › yosh" (the wrapper's Info.plist turns that on): books copied there are plain
//!   files, so they reopen on launch and next / previous book works;
//! - the document picker imports a copy of the picked book (or folder) into that same folder;
//! - theme, locale, keep-awake, the status bar's inset and memory come from UIKit / Foundation.
//!
//! The whole crate is iOS-only; the desktop shell is `crates/yosh`.
#![cfg(target_os = "ios")]

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{define_class, msg_send, MainThreadMarker, MainThreadOnly, Message};
use objc2_foundation::{NSArray, NSObject, NSObjectProtocol, NSProcessInfo, NSString, NSURL};
use objc2_ui_kit::{
    UIApplication, UIDocumentPickerDelegate, UIDocumentPickerViewController, UIScreen, UITraitCollection,
    UIUserInterfaceStyle, UIWindow,
};
use objc2_uniform_type_identifiers::UTType;
use winit::event_loop::EventLoop;
use winit::keyboard::KeyCode;

use yosh_engine::source::{FolderSource, PageSource, SevenzSource, ZipSource};
use yosh_mobile::{PickedJob, Platform, Shell};

/// Entry point the wrapper app's `main` calls. Never returns: winit's iOS event loop runs
/// `UIApplicationMain` and the process ends with the app.
#[unsafe(no_mangle)]
pub extern "C" fn yosh_ios_main() {
    let _ = log::set_logger(&LOGGER).map(|()| log::set_max_level(log::LevelFilter::Info));
    log::info!("yosh-ios starting");
    let platform: Rc<dyn Platform> = Rc::new(IosPlatform::new());
    let mut shell = Shell::new(platform);
    let event_loop = EventLoop::new().expect("build event loop");
    if let Err(e) = event_loop.run_app(&mut shell) {
        log::error!("event loop exited with error: {e}");
    }
}

// --- logging -----------------------------------------------------------------

/// Log lines to stderr, which Xcode's console and `devicectl --console` show.
struct StderrLogger;
static LOGGER: StderrLogger = StderrLogger;
impl log::Log for StderrLogger {
    fn enabled(&self, m: &log::Metadata) -> bool {
        m.level() <= log::Level::Info
    }
    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) {
            eprintln!("{} {}: {}", r.level(), r.target(), r.args());
        }
    }
    fn flush(&self) {}
}

// --- the document picker -----------------------------------------------------

/// The picked book's path (in Documents), waiting for the shell's `take_picked`.
static PICKED: Mutex<Option<String>> = Mutex::new(None);

define_class!(
    // SAFETY: NSObject has no subclassing requirements; the delegate holds no state.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "YoshPickerDelegate"]
    struct PickerDelegate;

    unsafe impl NSObjectProtocol for PickerDelegate {}

    unsafe impl UIDocumentPickerDelegate for PickerDelegate {
        #[unsafe(method(documentPicker:didPickDocumentsAtURLs:))]
        fn did_pick(&self, _picker: &UIDocumentPickerViewController, urls: &NSArray<NSURL>) {
            let Some(url) = urls.firstObject() else { return };
            let Some(path) = url.path() else { return };
            let src = PathBuf::from(path.to_string());
            match import_into_library(&src) {
                Ok(dst) => {
                    log::info!("picked {} -> {}", src.display(), dst.display());
                    *PICKED.lock().unwrap() = Some(dst.to_string_lossy().into_owned());
                    // the shell collects it on its next redraw: ask for one
                    if let Some(mtm) = MainThreadMarker::new() {
                        request_redraw(mtm);
                    }
                }
                Err(e) => log::warn!("import {}: {e}", src.display()),
            }
        }

        #[unsafe(method(documentPickerWasCancelled:))]
        fn cancelled(&self, _picker: &UIDocumentPickerViewController) {
            if let Some(mtm) = MainThreadMarker::new() {
                request_redraw(mtm);
            }
        }
    }
);

impl PickerDelegate {
    fn new(mtm: MainThreadMarker) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(());
        unsafe { msg_send![super(this), init] }
    }
}

/// Move (the picker gave us a copy in our tmp inbox) or copy `src` into the library folder,
/// under a name that doesn't clash with a book already there.
fn import_into_library(src: &Path) -> std::io::Result<PathBuf> {
    let lib = documents_dir().ok_or_else(|| std::io::Error::other("no Documents folder"))?;
    let name = src.file_name().ok_or_else(|| std::io::Error::other("no file name"))?;
    let mut dst = lib.join(name);
    let (stem, ext) = (
        Path::new(name).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
        Path::new(name).extension().map(|s| format!(".{}", s.to_string_lossy())).unwrap_or_default(),
    );
    let mut n = 2;
    while dst.exists() {
        dst = lib.join(format!("{stem} ({n}){ext}"));
        n += 1;
    }
    std::fs::rename(src, &dst).or_else(|_| copy_any(src, &dst))?;
    Ok(dst)
}

fn copy_any(src: &Path, dst: &Path) -> std::io::Result<()> {
    if src.is_dir() {
        std::fs::create_dir_all(dst)?;
        for e in std::fs::read_dir(src)? {
            let e = e?;
            copy_any(&e.path(), &dst.join(e.file_name()))?;
        }
        Ok(())
    } else {
        std::fs::copy(src, dst).map(|_| ())
    }
}

/// The key window (winit's), if the app has one yet.
fn key_window(mtm: MainThreadMarker) -> Option<Retained<UIWindow>> {
    let app = UIApplication::sharedApplication(mtm);
    #[allow(deprecated)]
    app.keyWindow()
}

/// Ask winit's view to draw, which delivers `RedrawRequested` to the shell.
fn request_redraw(mtm: MainThreadMarker) {
    if let Some(w) = key_window(mtm)
        && let Some(vc) = w.rootViewController()
        && let Some(v) = vc.view()
    {
        v.setNeedsDisplay();
    }
}

fn documents_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Documents"))
}

// --- IosPlatform -------------------------------------------------------------

/// [`Platform`] over UIKit and Foundation.
struct IosPlatform {
    /// The picker's delegate (UIKit holds it weakly).
    delegate: RefCell<Option<Retained<PickerDelegate>>>,
}

impl IosPlatform {
    fn new() -> Self {
        if let Some(d) = documents_dir() {
            let _ = std::fs::create_dir_all(d);
        }
        Self { delegate: RefCell::new(None) }
    }
}

/// A page source for a book path: an archive or an image folder.
fn source_for(path: &Path) -> Result<Arc<dyn PageSource>, String> {
    if path.is_dir() {
        return FolderSource::new(path).map(|s| Arc::new(s) as Arc<dyn PageSource>).map_err(|e| e.to_string());
    }
    let ext = path.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase());
    match ext.as_deref() {
        Some("cb7" | "7z") => SevenzSource::new(path).map(|s| Arc::new(s) as Arc<dyn PageSource>).map_err(|e| e.to_string()),
        _ => ZipSource::new(path).map(|s| Arc::new(s) as Arc<dyn PageSource>).map_err(|e| e.to_string()),
    }
}

impl Platform for IosPlatform {
    fn data_dir(&self) -> Option<PathBuf> {
        // Library/Application Support: kept and backed up, not shown in the Files app
        let d = PathBuf::from(std::env::var_os("HOME")?).join("Library").join("Application Support").join("yosh");
        let _ = std::fs::create_dir_all(&d);
        Some(d)
    }
    fn default_library_root(&self) -> PathBuf {
        documents_dir().unwrap_or_else(|| PathBuf::from("/"))
    }
    /// The library is the app's own Documents folder: always readable.
    fn has_library_access(&self) -> bool {
        true
    }
    fn request_library_access(&self) {}
    fn launch_picker(&self) {
        let Some(mtm) = MainThreadMarker::new() else { return };
        let Some(root) = key_window(mtm).and_then(|w| w.rootViewController()) else {
            log::warn!("no view controller to present the picker from");
            return;
        };
        let types = NSArray::from_retained_slice(&[
            UTType::typeWithFilenameExtension(&NSString::from_str("cbz")),
            UTType::typeWithFilenameExtension(&NSString::from_str("cb7")),
            Some(unsafe { objc2_uniform_type_identifiers::UTTypeZIP }.retain()),
            Some(unsafe { objc2_uniform_type_identifiers::UTTypeFolder }.retain()),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>());
        let picker = UIDocumentPickerViewController::initForOpeningContentTypes_asCopy(
            UIDocumentPickerViewController::alloc(mtm),
            &types,
            true,
        );
        let delegate = PickerDelegate::new(mtm);
        picker.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
        *self.delegate.borrow_mut() = Some(delegate);
        root.presentViewController_animated_completion(&picker, true, None);
    }
    fn take_picked(&self) -> Option<String> {
        PICKED.lock().unwrap().take()
    }
    fn open_picked(&self, key: &str) -> Option<PickedJob> {
        let path = PathBuf::from(key);
        Some(Box::new(move || source_for(&path)))
    }
    fn system_dark(&self) -> bool {
        let Some(_mtm) = MainThreadMarker::new() else { return false };
        // SAFETY: called on the main thread (MainThreadMarker above)
        unsafe { UITraitCollection::currentTraitCollection().userInterfaceStyle() == UIUserInterfaceStyle::Dark }
    }
    fn locale_tag(&self) -> String {
        objc2_foundation::NSLocale::preferredLanguages()
            .firstObject()
            .map(|s| s.to_string())
            .unwrap_or_default()
    }
    fn set_keep_screen_on(&self, on: bool) {
        if let Some(mtm) = MainThreadMarker::new() {
            UIApplication::sharedApplication(mtm).setIdleTimerDisabled(on);
        }
    }
    /// The status bar follows the system (a later change: prefersStatusBarHidden on winit's
    /// view controller).
    fn set_immersive(&self, _on: bool) {}
    fn top_inset_px(&self) -> i32 {
        let Some(mtm) = MainThreadMarker::new() else { return 0 };
        let Some(w) = key_window(mtm) else { return 0 };
        #[allow(deprecated)]
        let scale = UIScreen::mainScreen(mtm).scale();
        (w.safeAreaInsets().top * scale).round() as i32
    }
    fn mem_mb(&self) -> (u64, u64) {
        let total = NSProcessInfo::processInfo().physicalMemory() / (1024 * 1024);
        // what this process may still allocate before iOS terminates it
        unsafe extern "C" {
            fn os_proc_available_memory() -> usize;
        }
        let avail = unsafe { os_proc_available_memory() } as u64 / (1024 * 1024);
        (total, avail)
    }
    fn max_cpu_khz(&self) -> Option<u64> {
        None
    }
    fn cjk_font_bytes(&self) -> Option<Vec<u8>> {
        None
    }
    fn unused_key(&self, _code: KeyCode) {}
}

