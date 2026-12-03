// yosh — high-throughput local manga/comic reader.
// M1.1: app shell (winit + wgpu + egui).
//
// Release builds are GUI-subsystem (no console window on double-click); a startup
// shim reattaches to the parent console when launched from a terminal so CLI
// stdout/stderr still work. Debug keeps a normal console for dev.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod addon;
mod addon_setup;
mod addon_store;
mod app;
mod config;
mod cuda;
#[cfg(feature = "flipbench")]
mod flipbench;
mod gpu;
mod library;
mod mwf;
mod profile_editor;
mod profiles;
mod ui;
mod update;

use winit::event_loop::{ControlFlow, EventLoop};

fn main() {
    reattach_console();
    set_app_user_model_id();
    if std::env::args().any(|a| a == "--version" || a == "-V") {
        println!("yosh {}", env!("CARGO_PKG_VERSION"));
        return;
    }

    #[allow(unused_mut)] // only the flipbench build edits the list
    let mut args: Vec<String> = std::env::args().collect();
    #[cfg(feature = "flipbench")]
    flipbench::init(&mut args);
    let path = args.get(1).map(std::path::PathBuf::from);
    let start_index = args.get(2).and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);

    let event_loop = EventLoop::new().expect("create event loop");
    // On-demand rendering: sleep until an event instead of free-running. Frames are
    // driven by input events, by background threads waking the loop when a result
    // lands, by the timer deadlines `about_to_wait` schedules, and by `render()`
    // re-requesting itself while something is animating — so the app costs ~zero
    // CPU/GPU on a static page but still never misses a decode landing. The initial
    // control flow set here is the baseline `about_to_wait` returns to when it has
    // no deadline armed.
    event_loop.set_control_flow(ControlFlow::Wait);

    let mut app = app::App::new(path, start_index);
    event_loop.run_app(&mut app).expect("run app");
}

/// Is a `--flipbench` run in progress? Always `false` (and compiled away) unless
/// built with `--features flipbench`.
pub(crate) fn flipbench_active() -> bool {
    #[cfg(feature = "flipbench")]
    return flipbench::active();
    #[cfg(not(feature = "flipbench"))]
    false
}

/// On Windows, when the GUI-subsystem exe is launched from a terminal, attach to
/// the parent console and rebind std handles so stdout/stderr appear there.
/// No-op when double-clicked (no parent console) or in debug (already a console).
#[cfg(windows)]
fn reattach_console() {
    use windows_sys::Win32::Foundation::{GENERIC_READ, GENERIC_WRITE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
    };
    use windows_sys::Win32::System::Console::{
        AttachConsole, GetStdHandle, SetStdHandle, ATTACH_PARENT_PROCESS, STD_ERROR_HANDLE,
        STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
    };
    unsafe {
        // If stdout is already connected (redirected to a file/pipe, or an
        // inherited console), don't touch it — preserves `yosh > out.txt`.
        let existing = GetStdHandle(STD_OUTPUT_HANDLE);
        if !existing.is_null() && existing != INVALID_HANDLE_VALUE {
            return;
        }
        if AttachConsole(ATTACH_PARENT_PROCESS) == 0 {
            return; // no parent console (double-clicked) — leave handles as-is
        }
        let open = |name: &str| {
            let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
            CreateFileW(
                wide.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                std::ptr::null(),
                OPEN_EXISTING,
                0,
                std::ptr::null_mut(),
            )
        };
        let out = open("CONOUT$");
        if out != INVALID_HANDLE_VALUE {
            SetStdHandle(STD_OUTPUT_HANDLE, out);
            SetStdHandle(STD_ERROR_HANDLE, out);
        }
        let inp = open("CONIN$");
        if inp != INVALID_HANDLE_VALUE {
            SetStdHandle(STD_INPUT_HANDLE, inp);
        }
    }
}

#[cfg(not(windows))]
fn reattach_console() {}

/// Give the process an explicit AppUserModelID so the Windows taskbar treats yosh
/// as its own app — a clean identity (not the exe path) so it groups correctly and
/// shows the window's icon rather than a stale per-path cached one. Must run before
/// any window is created.
#[cfg(windows)]
fn set_app_user_model_id() {
    use windows_sys::Win32::UI::Shell::SetCurrentProcessExplicitAppUserModelID;
    let id: Vec<u16> = "the-database.yosh\0".encode_utf16().collect();
    unsafe {
        let _ = SetCurrentProcessExplicitAppUserModelID(id.as_ptr());
    }
}

#[cfg(not(windows))]
fn set_app_user_model_id() {}
