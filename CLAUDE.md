# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

**yosh** is a from-scratch, high-throughput local manga/comic reader in Rust (`winit` + `wgpu` + `egui`).
The single defining feature is **zero-hitch page turning and continuous scrolling**: a parallel
decode-ahead pipeline keeps display-ready GPU textures buffered ahead of the read position, so a page
change is just a texture swap. Performance is the point — treat the decode/render hot path as
load-bearing and don't regress seek throughput (target ≈ 83 pages/sec; the real pipeline measures ~300 pps
gray / ~175 pps color at a 1440-px target with `seek_bench`, and page turns are display-capped at the refresh rate).

Cargo workspace:
- `crates/yosh` — the desktop application shell (window, input, egui chrome).
- `crates/yosh-engine` — the reader engine: decode pool, page/texture/cache layer, reading math (also used
  by `crates/yosh-mobile`).
- `crates/yosh-mobile` — the touch-first mobile shell (winit frame loop, library, egui chrome,
  persistence). Platform-neutral and builds on the host (`cargo check -p yosh-mobile`); everything it
  needs from the OS goes through its `Platform` trait.
- `crates/yosh-android` — the Android glue under yosh-mobile: `android_main`, `AndroidPlatform` (JNI
  to the `YoshActivity` Java bridge, `/proc` + sysfs probes). Compiles empty off Android; see its README.
- `crates/yosh-image` — the **GPU-free** imaging core the engine is built on: decoders, ICC, tone curves,
  HQ resize, folder/archive page sources, whole-archive entry streaming (`archive`), libaji tile
  sizing by page size and GPU memory (`tiles`), and (feature `aji`) safe runtime-loaded bindings to
  libaji's image ABI. No wgpu/winit/egui, so batch tools can depend on it
  too; the engine re-exports `icc`, `source`, `tone`. **Its public API has other consumers**:
  [MangaJaNaiCLI](https://github.com/the-database/MangaJaNaiCLI) (MangaJaNai GUI's upscaling backend
  and the `mangajanai` command line) depends on it as a git dependency pinned to a commit of this
  repo. Change it deliberately, keep changes additive where possible (a breaking change means a
  MangaJaNaiCLI change when it bumps its pin), and keep its decode/resize output bit-identical for
  yosh (`decode_digest`, below).
- `crates/decode_bench`, `crates/present_bench` — throwaway Phase-0 spikes that validated the
  throughput ceiling before the real build. See `SPIKES_RESULTS.md`. Not part of the app.

## Commands

```sh
cargo run -p yosh -- "<path>" [start_page]            # dev (debug; keeps a console for logs)
cargo run --release -p yosh -- "<path>" [start_page]  # release (perf-representative; GUI-subsystem)
cargo build --release -p yosh                          # build the shipping binary
cargo check -p yosh                                    # fast type-check while iterating
cargo test  -p yosh                                    # unit tests (live in layout.rs: spread/RTL pairing math)
cargo test  -p yosh spread                             # run a subset of tests by name substring (e.g. spread_navigation)

# Performance — run these when touching the decode path, the frame loop, or egui/wgpu/winit versions:
cargo run --release -p yosh-engine --example seek_bench -- "<book>" [target_h] [runs]   # engine pages/sec
cargo run --release -p yosh-engine --example decode_digest -- "<book>" [target_h ...] > a.txt  # per-page output digests:
                                                       # run before + after a decode-path refactor and diff (must be identical)
scripts/flipbench.ps1 -Base <ref> -Book "<book>" [-LibraryRoot "<dir>"]                # UI frame timing, base vs working tree
```

- `seek_bench` drives the real `DecodePool` (read → decode → HQ resize → GPU upload) on a book: *bulk*
  (whole book queued) and *seek* (holding "next" through the reader's prefetch window) pages/sec.
- `flipbench` is an off-by-default feature (`--features flipbench`; the shipped binary contains none of
  it): `yosh --flipbench <report> [book]` flips through the book at full speed (or redraws the library
  600 frames) and writes per-frame `pre`/`acquire`/`ui`/`post` timings + frame intervals. A flipbench run
  is always portable (never reads/writes the user's settings). `scripts/flipbench.ps1` builds both
  sides into `target/flipbench-*`, alternates runs, and prints a side-by-side table; `-Base` must
  already contain the feature.

- `<path>` = a folder of images, or a `.cbz/.zip`, `.cbr/.rar`, or `.7z/.cb7` archive. No arg → library grid / keys overlay.
- **The default build needs no C toolchain** — all decoders are pure-Rust (`png`, `jpeg-decoder`,
  `image`, `qcms`), TLS for self-update is `ureq` over rustls+**ring** (not aws-lc). **Preserve this.**
  The one exception is AVIF, gated behind an off-by-default feature:
  `cargo build --release -p yosh --features avif` (needs `nasm` + `dav1d`).
- No rustfmt/clippy config, no toolchain pin; edition 2024 (uses let-chains). Standard `cargo fmt` / `cargo clippy`.
- Release builds are GUI-subsystem on Windows (`#![cfg_attr(not(debug_assertions), windows_subsystem="windows")]`),
  so no console on double-click; `main.rs::reattach_console()` rebinds stdio to the parent console when
  launched from a terminal. Debug builds keep a normal console.

## Architecture (the big picture)

### The decode-ahead pipeline (the heart of the app)
- **`pool.rs` — `DecodePool`**: N worker threads. Each worker reads → decodes → downscales → uploads a
  page to its own GPU texture, **entirely off the main thread** (wgpu `Device`/`Queue` are `Send+Sync`,
  so workers call `write_texture` themselves). The main thread only swaps in finished textures.
  - The scheduler rebuilds the **nearest-first** job list on *every* navigation (`set_jobs`), so workers
    always grab the highest-priority page relative to the latest position. `poll()` drains finished pages.
  - `inflight` dedups; jobs already running are not re-queued.
- **`yosh-image/src/source/mod.rs` — `PageSource` trait** (`Send + Sync`): the abstraction the pool pulls from —
  `read_page(index) -> bytes`, `len`, `name`, `modified`. Implementations: `FolderSource`, `ZipSource`
  (parallel reads), `RarSource` + `SevenzSource` (sequential formats: a reader thread decompresses into
  an in-memory map, then reads are served from there).
- **Decode + HQ downscale**: the primitives live in `yosh-image` (`decode.rs` magic-byte routing to
  png / jpeg-decoder / jxl-oxide / psd / image; `resize.rs`; `tone.rs`; `icc.rs`), and the engine's
  `decode.rs` composes them into the display pipeline (exact targets, LQ tier, animations, SR). The
  yosh-image decoders turn pages upright by EXIF Orientation (JPEG, PNG `eXIf`, WebP, TIFF; jxl-oxide
  does JPEG XL's), on every path including the LQ IDCT-scaled JPEG one, so `src_w`/`src_h` and
  `meta::probe` are the upright size; an untagged file decodes exactly as before. `decode::animation`
  tells animated GIF/WebP/APNG/JPEG XL/AVIF from stills by their headers (MangaJaNaiCLI copies those
  instead of upscaling a frame; the engine's `is_multi_image` uses its WebP check). This
  is subtle and deliberate:
  - **Grayscale path** downscales in **true linear light** (sRGB → 16-bit linear → Catmull-Rom resample →
    re-encode through the Dot Gain 20% curve in `tone.rs`). This is what kills halftone-screentone moiré;
    resampling in gamma/perceptual space does **not**. Don't "simplify" it back to a gamma-space resize.
  - **Color path**: Lanczos3, plus `qcms` ICC → sRGB color management (`icc.rs`), applied *before* resize.
  - Color decodes that are *visually* grayscale are detected (`rgba_is_grayscale`) and routed to the gray path.
  - **Single-resize invariant (load-bearing for quality — do not regress).** A page displayed at ≤ its
    native resolution must be resampled **exactly once**, by the HQ CPU resize above. The GPU then samples
    that texture **1:1** at draw time; there must be no second (bilinear, no-mipmap) downscale at draw, which
    would soften the image and re-introduce screentone moiré. The *only* permitted GPU resample is
    **upscaling** when zoomed past native resolution (magnification — there's no source detail to do a CPU
    resize, and the texture is capped at the source size). The per-page decode target is bounded only by the
    GPU's real `max_texture_dimension_2d` (`decode::MAX_TEX_DIM`, aspect-aware so the width fits too) — **not**
    a smaller fixed cap. A former fixed 3840-px cap silently forced a GPU *upscale* (→ moiré) on any page
    taller than 3840 viewed near native, because the texture couldn't be decoded to the shown size; decoding to
    the display size (up to the GPU limit) keeps the GPU at 1:1 below native. A *transient* GPU resample
    is tolerated only while a re-decode is still in flight (a zoom/resize hasn't `settled` yet) — it keeps
    transitions fast and **must converge back to 1:1**. To keep this verifiable, the info overlay's **Resize**
    line shows the live pipeline (CPU path → `GPU 1:1` / `↑upscale` / `↓downscale`), and a debug warning fires
    if a *settled* page-flip view is ever still GPU-downscaling (the invariant violated).
  - **1:1 needs whole-pixel placement, not just a size match.** The page sampler is bilinear, so even at the
    exact 1:1 size it only reads texel centers (an identity, no resample) if the quad is positioned on whole
    device pixels; a fractional offset (e.g. a 1537-px page centred on 3840 → x = 1151.5) makes it blend each
    column 50/50 — a horizontal smear that beats against halftones. So `single_quad`/`build_quads` **round the
    page's screen position and size to integers** in the page-flip path. (Scroll keeps sub-pixel placement so
    motion stays smooth — its transient softness is acceptable.)
  - **How the invariant is enforced — exact per-page decode targets.** `reader.rs::page_target_h(i)` computes
    each page's *exact* on-screen displayed pixel height (from its source aspect + the active fit/zoom/layout,
    pairing-aware for spreads, width-based for scroll), and `prefetch` passes it per page to the pool as
    `(index, target_h)` jobs — so the CPU resize lands the texture at its drawn size and the GPU samples 1:1.
    No quantization. `update_decode_view` debounces on `(surface_w, surface_h, zoom)` so a resize/zoom *drag*
    re-decodes once it settles (not every frame), and page-flipping between same-size pages never changes a
    target, so it never re-decodes. 1:1 (`FitMode::Actual`) targets the displayed height too — `src_h × zoom`,
    with `single_quad` sizing the box from the *source* dims so it's decode-independent — so zooming **out**
    re-decodes to the shown size (HQ resize, GPU samples 1:1) instead of GPU-downscaling a full-res texture;
    `target_dims` still caps at the source height, so at zoom ≥ 1 it keeps full res and magnification
    GPU-upscales (the one allowed GPU resample). The `TexturePool`
    is globally bounded (`max_total`) with eviction, since exact targets mint more distinct texture sizes.
  - There is intentionally **no GPU-downscale path**: a single bilinear blit can't match the HQ CPU resize,
    and a second GPU downscale is exactly what the invariant forbids. (An old dormant `Downscaler` blit was
    removed; recover it from git history if a *high-quality* GPU resize is ever attempted.) The only GPU
    resampling is the page-draw sampler, which is a no-op at the 1:1 sizes the exact targets produce — see
    the `decode_target_matches_drawn_size{,_rotated,_actual_zoomed_out}` tests in `reader.rs`, which prove the
    decode target equals the drawn size (GPU samples 1:1) across fits, 90° rotation, and 1:1 zoom-out.

> **Where the reading math lives.** `page_target_h`, `single_quad`/`build_quads`, `Viewport`, and the
> invariant tests are in `crates/yosh-engine/src/reader.rs`; `FitMode`/`fit_scale` are in
> `yosh-engine/src/page.rs`. `crates/yosh/src/app.rs` is the *shell* — window, input, egui chrome — and
> feeds the engine a `Viewport` each frame. (These moved out of `app.rs` in the engine extraction.)

### AI upscaling add-on (optional)
- **Opt-in and inert by default.** `yosh_engine::sr` defines the `Upscaler` trait; `sr::aji` (engine
  feature `sr` = `yosh-image/aji`, on via the `yosh` crate's default `sr` feature — `libloading` only, no
  C toolchain) is yosh's rules-driven upscaler over the low-level `yosh_image::aji` bindings, which load
  libaji's still-image ABI (`aji_image.h`, the-database/animejanai-inference >= v0.18.0) at
  runtime from the add-on directory (`config::addon_dir()`: `%LOCALAPPDATA%\the-database\yosh\data\addons\upscale`,
  or `yosh-addons\upscale` beside the exe in portable mode; `crates/yosh/src/addon.rs`). That directory
  holds `aji.dll` + backends + their runtimes, `models/*.onnx`, an optional `rules.json`, and `cache/`
  (TensorRT `*.engine` and TensorRT-RTX `*.rtxengine` + `*.jitcache`; libaji's stale cleanup keeps
  them apart). Without an installed + enabled add-on there is no upscaler, no SR lane, and
  decoding is bit-identical to a build without it.
- **The SR lane** (`pool.rs`): one extra pool thread, spawned on the first `set_upscaler`, with its own
  lowest-priority queue (`set_sr_jobs`) and condvar — never the decode window or thumbnails. The reader
  queues the pages of the prefetch window (nearest-first) once the normal decode shows each at its
  settled size **above** its source size (where the GPU would magnify); the upscaled texture then
  swaps in place. The lane runs one page at a time, so while a page in view still waits for its
  plain decode (not decoded, LQ, or at a stale size) it gets only the view: a neighbour decoded
  first used to hold it for a whole inference after a jump or cold open. A page that will never get
  another plain decode (failed, at or below source size, skipped) isn't waited for. The job in
  flight and results `poll` hasn't delivered yet aren't queued again (`JobState::replace_sr_jobs`),
  which used to make the lane re-size the page it had just made. The lane never reports `Msg::Failed` (that would hide a good page) — it sends
  `Msg::SrSkipped { reason }` instead.
  How far around the view it upscales follows the Performance tier (`Budget::sr_ahead`/`sr_behind`):
  High = the whole prefetch window, Mid (Auto on battery) = 3 ahead / 1 behind, Low = the view only.
- **Single-resize invariant holds:** `decode::decode_sr` runs the model on the whole page, then the same
  HQ CPU resize (`sr_from_master`) to the exact target, so the GPU samples 1:1. The model's full-size
  output (`SrMaster`) is kept per page (`MasterCache`, per pool), so a zoom/resize/fullscreen switch of
  an upscaled page only re-sizes it — no read, decode or inference — and skips the plain re-decode.
  What it keeps follows the tier's reach: each prefetch drops the pages more than 2 past
  `sr_ahead`/`sr_behind` (`Reader`, `DecodePool::retain_sr_masters`), and `Budget::sr_master_mb`
  (the reader's RAM slice, 256 MB – 4 GB) caps it, least recently used out. A tier change's new pool
  takes the old one's (`adopt_sr_masters`). (A fixed 256 MB used to evict most of a High-tier reach of
  colour or 4x pages, so a resize re-ran the model on nearly every page ahead.)
- **Transparent pages** (any alpha < 255) upscale the way MangaJaNaiCLI does (`decode::upscale_with_alpha`):
  uniform alpha upscales the color once and rebuilds the alpha; otherwise the color is composited onto
  black and onto white, both are upscaled (**two inferences**, so twice the time), and the alpha is
  recovered from the difference. Gray pages still go to the model as luma (gray models), color as RGB.
  The `SrMaster` keeps straight gray + alpha / RGBA, and `sr_from_master` premultiplies it before the
  one Lanczos3 resize (like a transparent page's normal decode), so it uploads as an RGBA texture.
  Opaque pages take the unchanged path. Still skipped: GIFs, `.ico`s and animations (`SrSkip::Unsupported`,
  "AI ×" in the chip) and pages shown at or below source size (`SrSkip::NotNeeded`, "AI –").
- **Model choice is data:** `sr::rules` mirrors MangaJaNaiConverterGui's chain rules (first match on
  source height, gray/color, target scale), including a chain's "Auto Adjust Levels on Grayscale
  Images" (`SrRule::auto_levels`, on in the default workflow's gray chains, so in all three built-in
  profiles): `decode::decode_sr` stretches a gray page's luma with `sr::levels` (MangaJaNaiCLI's
  `levels.rs`) before the model and before any alpha compositing; the kept `SrMaster` and the page
  record it (`levels`/`sr_levels`), so a rule change that only flips it re-runs the page.
  **Profiles** (`profiles.rs`, laid out like mpv-AnimeJaNai's
  slots) pick the rule table: built-in Quality / Balanced / Performance (Shift+1/2/3; `quality_rules`,
  `default_rules` = MangaJaNai GUI's default workflow, `performance_rules`) and nine custom slots
  (Ctrl+1..9) that the egui editor (`profile_editor.rs`, Settings → AI upscaling → Edit profiles) fills
  and saves to the add-on's `rules.json` (`{"profiles":[{slot, name, rules}]}`); Shift/Ctrl+0 = off for
  the session. An older bare-array `rules.json` loads as slot 1 and becomes the default profile
  (`Settings::upscale_profile`, a plain string token). A switch hands the new rules to the running
  upscaler (`Upscaler::set_rules`) and `Reader::upscaler_rules_changed` re-runs pages upscaled with a
  model the new rules don't pick. Import .mwf (`mwf.rs`) reads a MangaJaNai GUI workflow export the
  way MangaJaNaiCLI does, auto levels included; width limits, resize-before-upscale, a model tile
  size (yosh picks tiles itself, below) and a grayscale detection
  threshold other than 12 (`GRAYSCALE_THRESHOLD`) have no yosh equivalent and are reported in the
  editor as not carried over. The editor's rule table has an *Auto levels* column (gray rules with
  a model); `rules.json` stores `"auto_levels": true` only when on, so older files read as off.
  Model files are named after their ONNX precision, as MangaJaNai GUI 2.0 ships them (the defaults are
  all `_fp16`). The lookup (`sr::aji::lookup_order`) is variant-tolerant, so add-ons built from older or
  newer GUI model files both work and a `rules.json` naming older files keeps working. The exact name
  comes first. A name ending in `_fp16`/`_bf16`/`_fp32` then tries the same model's other precisions
  (bf16, fp16, fp32 on TensorRT/TensorRT-RTX with compute capability >= 8.0, else fp16, fp32) and then
  its unsuffixed name (older add-ons); a `_bf16` name on DirectML goes last. Any other name (an older
  `rules.json`'s unsuffixed MangaJaNai names) then tries itself + each suffix in the same order, so
  `4x_MangaJaNai_1200p_V1_ESRGAN_70k` finds `..._70k_fp16.onnx`; for custom models those files don't
  exist, so nothing changes. When the file used isn't the named one, a log line says which.
- **Tiles** (`sr::aji`, module docs) are sized to the GPU's free memory (`yosh_image::tiles::Budget`:
  libaji 0.28.0's `aji_img_memory_get`, with NVML's device-wide free memory, since on Windows
  libaji's own figure leaves out other processes'). Each model's measured memory use is recorded
  in the add-on's `cache/` (`aji-model-memory.txt`), as MangaJaNaiCLI does. On TensorRT a model
  loads as one even-tiles engine of up to 1024 (768/512 when memory is short) that serves every
  page size. A model on libaji's native kernels (its memory record's activations not shared)
  builds no engine, so for a page larger than 1024 it loads with even tiles of 1536 or 2048
  (`tiles::big_tiles_for`) when the model, probed at that tile (`native_probe`), plus the page's
  tiling scratch fits free memory and an eighth of the GPU (`tiles::big_tile_cap`): fewer tiles,
  less overlap. For a striped output or a scale of 4 or higher, that tile must hold the whole page. A
  later oversized page switches to the ordinary even grid. A subsequent page that benefits from
  the promotion restores it if memory still permits. The reader caches one grid per model.
  On TensorRT-RTX/DirectML it loads on the 512 square, and for a page size whose best
  tile shape (`yosh_image::tiles::fit`) saves enough and fits in memory, an engine fitted to it
  loads in the background from that size's second page; its pages switch to it when it's ready
  (1200x1800 with 2x MangaJaNai on an RTX 5090, TensorRT-RTX: 1216x992, 122 ms a page against
  239 ms), and back to the square if it's no faster on its first three pages or fails. One built
  before loads at once (`aji-fitted-engines.txt` in `cache/`, which MangaJaNaiCLI writes too).
  Mixed sizes build nothing; at most two stay loaded per model. Manual test:
  `a_fitted_engine_takes_over_a_volume` (`--ignored`, `--features sr`; `YOSH_TEST_ADDON` = a *copy*
  of an add-on, `YOSH_TEST_MODEL` = a 2x model stem, `YOSH_TEST_BACKEND`).
- **TensorRT-RTX (Windows):** needs libaji >= v0.19.0 with `aji_trtrtx.dll` and its
  runtime (the `aji-trtrtx-windows-x64.zip` release asset) in the add-on. Engines build in ~5-10 s instead of
  TensorRT's ~35 s (2x MangaJaNai, 512 tiles, RTX 5090) and pages ran ~15% faster, output visually identical.
  Auto tries it first (`addon::candidates`) when `aji_trtrtx.dll` is in the add-on and TensorRT-RTX's first
  device has compute capability 7.5, 8.6, 8.9 or 12.x+ (`auto_prefers_tensorrt_rtx`: GeForce RTX 20 / GTX 16
  series and newer). Turing is included although TensorRT-RTX has no FP32 GEMMs or 3D convolutions there: no
  model the apps ship by default needs them (only the optional fp32 IllustrationJaNai DAT2/HAT_L exports use
  FP32 GEMMs, and a failing model falls back to TensorRT per model). Not on the data-center parts
  TensorRT-RTX doesn't support (8.0, 9.0, 10.0); the explicit choice runs it on any GPU. Skipping it
  (not installed, older GPU, device list failed) is silent. Auto off Windows is CUDA only.
  Under CUDA on Windows the *engine fallback* (`upscale_cuda_fallback`: auto, tensorrt,
  tensorrt_rtx) picks the engines: Auto tries TensorRT-RTX first as above, TensorRT never does.
  The image ABI has no fallback of its own, so `start_blocking` tries CUDA (Auto: then DirectML) when it can't start, and
  `AjiUpscaler` retries a model on a lazily opened TensorRT context when it fails to load or build
  (the other models stay on TensorRT-RTX), except when it ran out of GPU memory
  (`yosh_image::aji::is_out_of_memory`, libaji's "out of GPU memory" message): a second CUDA context
  and another copy of the model would only need more, and the fallback would hide the reason. Either fallback shows as a warning under the Settings status
  and in the AI chip's tooltip (`addon::Running::fallback`, `Upscaler::fallback`), and MangaJaNaiCLI
  prints a `BACKEND_FALLBACK` line that MangaJaNaiConverterGui shows in its status bar. CUDA is stored as
  `upscale_backend: "tensorrt"` (reads "cuda" too) and the engine fallback as a plain string, with a
  TensorRT-RTX choice mirrored into `upscale_tensorrt_rtx: true` (`Settings::upscale_choice` /
  `set_upscale_choice`; a state.json from before the fallback migrates from that flag), never as new
  enum tokens: an older yosh fails the whole state.json parse on an unknown token, which would reset
  every setting.
- **CUDA without TensorRT** (`cuda.rs`): TensorRT is an optional part of the add-on (setup's
  `--no-tensorrt`, recorded as `declined_tensorrt` in setup.json). The CUDA backend is libaji's
  `AJI_IMG_TENSORRT`, which (v0.35.1+) falls back to its native kernels alone (`aji_cuda`) when
  TensorRT can't load: compute 8.0+ only. `CudaState` per GPU: Full (TensorRT installed, 7.5+),
  NativeOnly (8.0+ without it), NeedsTensorRt (7.5 without it), TooOld (< 7.5), NoNvidia.
  `addon::pick_device` skips GPUs CUDA can't run on and says why (Auto goes on to DirectML and
  names the GPUs that need TensorRT). On NativeOnly a model the native kernels can't run
  (`yosh_image::aji::is_native_unsupported`) runs on DirectML under Auto on Windows (a per-model
  fallback, `AjiUpscaler::with_directml_fallback`), else fails naming TensorRT as the fix.
  TensorRT counts as installed only with `nvinfer_11.dll` / `libnvinfer.so.11` in the runtime
  pack, beside libaji, or (Linux only) on the system (`tensorrt_installed`): libaji loads
  TensorRT's DLLs with `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | DEFAULT_DIRS`, not PATH, so a Windows
  PATH TensorRT doesn't count. Without it the native kernels are forced on, and on a machine
  with an NVIDIA GPU their switch is locked. "Turn on *Include TensorRT*" is only appended
  (`upscale_trt_fix`, `AjiUpscaler::with_trt_fix`, `addon::TrtStart`) where yosh installed the
  add-on: a hand-made one has no such checkbox.
- **GPU memory is given back while idle** (`Upscaler::release_gpu`, libaji >= v0.24.0's
  `aji_img_release_device`): `AjiUpscaler` closes its models and contexts and frees the device —
  on TensorRT/TensorRT-RTX that drops the CUDA context the runtime would keep until exit (an RTX 5090
  with a 2x MangaJaNai loaded: TensorRT 998 MiB → 0, TensorRT-RTX 818 → 0; dropping the upscaler used
  to leave 562 / 432 MiB). The shell releases it when the window is minimized/occluded (`State::park`)
  and after `SR_IDLE_RELEASE` (2 min) with no page upscaled (`about_to_wait`, from `idle_since`), and
  dropping the upscaler (upscaling switched off, a restart) does the same. The next page reopens the
  context and reloads its model from the engine cache (~0.7 s). A release is refused while an upscale
  runs or an engine builds. Opening contexts, listing devices and freeing a device share one
  process-wide lock (`sr::aji`), since a device reset must not overlap another context opening.
  Manual test: `release_gpu_frees_the_device_and_reloads` (`--ignored`, `--features sr`, Windows;
  `YOSH_TEST_ADDON` = an add-on folder, `YOSH_TEST_BACKEND`).
- **Native kernels** (libaji >= 0.29.0, CUDA/TensorRT-RTX; setting `upscale_native`, off =
  `AJI_NATIVE=off` via `addon::set_native_kernels`): at each model load libaji logs (info)
  `native kernels: <model> (<what>)` or `native kernels not used for <model>: <why>; using ...`.
  `sr::aji`'s contexts keep those lines instead of printing them; each load takes the one about
  its model (`sr::native::parse`), or for a model libaji doesn't consider (1-channel, fixed input
  size: no line) the reason from its native probe, and keeps the latest per model file
  (`Upscaler::native_kernels`). Settings' status line ends `· native kernels`, `· native kernels
  for k of n models`, `· native kernels not used` or `· native kernels off` (`addon::native_text`),
  with each model on its hover and the ones not on them, with libaji's reason, under it; the AI
  chip's tooltip says the same. DirectML: nothing. A fitted engine's line only goes to stderr.
- **Mobile (`yosh-mobile`)**: the platform supplies the upscaler (`Platform::can_upscale`,
  `Platform::upscaler`; the private iOS shell's is aji_metal, libaji's Metal backend, with the
  models in the app). `upscaler` returns a job that `App::start_upscaler` runs on a worker
  (loading the library and opening the GPU context never run on the UI thread) and
  `poll_upscaler` installs; a failed start keeps the setting on and says why under it. The
  upscaler being replaced, switched off or shed is dropped on a worker (its last reference frees
  the device). Away from the app it's dropped (Android: suspend; iOS, where the App is kept across
  brief interruptions, `Platform::rebuild_on_resume` false: the window's occlusion) and started
  again on return; it releases its GPU memory after `SR_IDLE_RELEASE` idle, and a memory warning
  drops the kept outputs too. `mobile_budget`: Auto upscales 3 ahead / 1 behind (always on
  battery), and the kept outputs get half the reader's memory slice.
- UI: Settings → AI upscaling (on/off; backend Auto = TensorRT-RTX if suited, then CUDA, then DirectML; CUDA; DirectML on Windows; engine fallback under CUDA on Windows; *Include TensorRT*); top-bar "AI" chip +
  corner spinner (`Reader::sr_view_state`; right-click = profile menu); key `U` = per-book switch; info overlay "AI model" row.
- **Installing it (`addon_setup.rs`):** Settings → AI upscaling → *Install the add-on* makes the add-on
  folder a MangaJaNaiCLI install: it downloads the `mangajanai` release archive pinned in `CLI_VERSION` /
  `CLI_ASSET` (SHA-256 checked; zip on Windows, tar.zst on Linux, unpacked flat), then runs
  `mangajanai setup --progress lines` there (no console window) and shows its `SETUP_*` lines as a
  progress bar. Setup picks the runtime packs for the GPUs it finds and installs the models into
  `models/`; yosh duplicates none of that. `yosh-addon.json` records the release: an older one
  offers *Update*, a missing one beside `mangajanai` means an unfinished install (Install again), and
  a hand-made add-on (no `mangajanai`) is left alone. libaji's files can't be replaced while it's
  loaded, so an Update asked for after an upscaler started in this process is saved as
  `addon_update_pending` and runs at the next start, before the upscaler loads. *Remove the add-on*
  (with a confirmation giving its size) deletes the folder but a `rules.json`, the same way
  (`addon_remove_pending`); the Windows uninstaller deletes the add-ons folder too. The record also
  keeps the NVIDIA GPUs' compute capabilities setup ran for; on each upscaler start a background check
  (`needs_setup_for_gpus`, NVML via `yosh_image::nvml`, independent of the add-on) offers *Install for
  this GPU* when one here is new (a portable yosh moved, a GPU swap): `Mode::SetupOnly` re-runs only
  setup, which only adds files, so it runs while libaji is loaded. To bump: a MangaJaNaiCLI
  release opens the PR here (`bump-pins.yml` runs `scripts/bump_pins.py mangajanai-cli <tag>`,
  which updates `CLI_VERSION` and both `CLI_ASSET` pins from the downloaded archives). `YOSH_ADDON_ARCHIVE=<archive>`
  installs from a local MangaJaNaiCLI build instead (not pin-checked); `install_end_to_end` is the
  manual whole-install test (`--ignored`; `YOSH_TEST_NO_TENSORRT=1` installs without TensorRT).
  *Include TensorRT* passes `--tensorrt` / `--no-tensorrt` to setup, always explicitly, when its
  `--help` lists them (`Features`). The box (`cuda::tensorrt_box`): the user's change not yet
  applied (`addon_tensorrt`, `Some` until the add-on has it), else what a finished add-on has
  (`addon_setup::trt_on_disk`: declined → off, TensorRT installed → on; `None` for an unfinished
  install, so its retry keeps the choice), else the GPUs' default: off when any NVIDIA GPU is 8.0+
  (TensorRT is then only for custom models the native kernels can't run), on when the NVIDIA GPUs
  are all 7.5, locked on there on Linux (setup refuses the decline). Never call it recommended.
  Adding TensorRT runs setup at once (libaji, which never retries a backend load, uses it after a
  restart, and `upscale_has_trt` stays false until then); removing it while libaji is loaded waits
  for the next start (`State::trt_change_due`). On an add-on that needs its Update the change
  waits for the Update; it never starts one.
- **Shared pack store:**
  - An installed (not portable) yosh runs setup with `--store --app-id yosh-addon --app-path
    <the add-on's mangajanai>`, when the add-on's mangajanai has it (`Features::store`).
    TensorRT, its GPU files, TensorRT-RTX and the models then live once per user in
    `%LOCALAPPDATA%\the-database\aji` (aji-runtime), shared with MangaJaNaiCLI and the other apps.
    An older add-on's matching files move there instead of downloading again.
  - The switch happens only in a full install/update (never a setup-only run beside a loaded
    libaji).
  - The ref is tied to the add-on's program, so it lives as long as the add-on folder.
  - The add-on's `aji-runtime.json` points libaji at the packs and lists the model folders:
    `addon::models_dirs` = `models/` (the user's own models, which *Add model* copies there)
    first, then the store's, used by `sr::aji` (`with_model_dirs`), the profiles and the editor.
  - *Remove the add-on* and the Windows uninstaller (`[UninstallRun]`) run
    `mangajanai setup --remove` before deleting the folder.
  - Portable yosh keeps everything in its own add-on folder.
  - **Storage** (`addon_store.rs`, Settings → AI upscaling, like MangaJaNai GUI's App Settings >
    Storage): shown for a store install whose mangajanai has `store` (`mangajanai store location
    --json` succeeds; older add-ons hide it). It shows the store's folder and size, *Move…*
    (folder picker; a folder with files gets a `JaNai shared runtime` subfolder; confirmation with
    the size; `store move --progress lines`, `STORE_MOVE` lines as a progress bar) and *Move back*
    (`store move --default`). While a moved store's folder is missing: *Try again* (re-checks,
    restarts the upscaler) and *Reset* (`store reset`, then a setup-only run installs the packs
    again). The commands run off the UI thread, without a console window. On Windows a move
    asked for after an upscaler started waits for the next start (`addon_store_move_pending`):
    libaji has TensorRT loaded from the store. While the folder is missing the upscaler doesn't
    start (`addon::Status::StoreMissing`, checked with a stat of the default path's link). The
    engine cache stays in the add-on's `cache/`. Manual test: `store_move_end_to_end`
    (`--ignored`).
  - Tests: `YOSH_ADDON_MIRROR=<folder>` passes `--mirror` (the shared runtime release's archives
    and index), and `AJI_RUNTIME_STORE` points the store at a test folder; never test against the
    real one. The manual tests are `install_end_to_end`, `store_addon_end_to_end` and
    `store_remove_end_to_end`, run in that order with `--ignored`.

### Central state and the frame loop
- **`app.rs` — `State`** is the winit `ApplicationHandler` and owns the shell: gpu, egui, the `Reader`
  (which itself holds the `PageSource`, `DecodePool`, `PageCache`, and nav/layout/zoom/pan/scroll state),
  and persisted settings.
  - The page is drawn by wgpu directly onto the surface and the egui chrome is painted *over* it
    afterwards, so the top bar would cover the page unless the shell reserves space: `top_inset_px()` /
    `content_viewport()` shrink `reader.viewport` and `set_viewport` on the page pass draws below the bar.
    Only the *pinned* (windowed) bar insets — the fullscreen hover-reveal bar animates its height, and the
    viewport feeds `page_target_h` → `JobsKey`, so insetting by it would churn the decode target.
  - **`render()`** is the per-frame heart: drain the pool, recompute+debounce the decode view
    (`update_decode_view`), build draw quads, draw pages, then the egui chrome. Re-read this before touching
    frame behavior.
  - Input: keyboard → `Action` enum via `action_from()` → `apply_action()`. The keymap is the source of truth
    for shortcuts (README/F1 help mirror it).
  - **Two reading modes** gated by `scroll_mode`: discrete page-flip (with `single`/two-page-spread `Layout`)
    vs continuous vertical scroll (anchor page + `top_offset`, `normalize()` rolls the anchor across bounds).
- **`layout.rs`**: spread pairing math — single vs two-page, RTL/LTR, and the spread-pairing parity `offset`
  (key `O`). `view_start/next/prev/view_pages`. This is the unit-tested module.
- **Cache & reuse**: `cache.rs` (bounded `PageCache`), `texpool.rs` (`TexturePool` recycles GPU textures keyed
  by gray/w/h), `prefetch.rs`. `prefetch` re-queues a page if **missing OR its decode target is stale** — stale
  pages re-decode *in place* (old texture keeps showing until the new one lands), so zoom/resize never flash black.
- **`ui.rs`**: egui top bar, F1 help, info overlay, loading spinner, library grid. UI sets request flags that
  `app.rs` consumes *after* the egui frame (don't mutate `State` mid-egui).
- **`config.rs`**: settings + per-volume reading position as JSON. Normal location is
  `%APPDATA%\the-database\yosh` (via `directories`); **portable mode** is selected by a `yosh-portable.txt`
  marker next to the exe → config saved as `yosh-state.json` beside the exe.

### Self-update and Windows packaging
- **`update.rs`**: a startup background thread checks the **public** GitHub Releases API of
  `the-database/yosh` (the canonical repo; the old `yosh-rust` name 301-redirects). If newer, the top bar
  offers a one-click in-place update: download the platform asset, **validate it's a real executable
  (MZ/ELF magic) before** `self_replace`, then relaunch. Works for installed and portable builds.
- **Windows icon/identity**: `build.rs` embeds `assets/yosh.ico` via `winresource` (Explorer/installer icon)
  and, via `embed-manifest`, the same application manifest as MangaJaNaiCLI: UTF-8 active code page (older
  libaji and the TensorRT-RTX runtime take paths through the process code page; a non-ASCII add-on path needs it),
  long paths, Common Controls v6, per-monitor v2 DPI awareness, Windows 10/11 compatibility;
  at runtime `app.rs::bind_exe_icon()` pulls that square multi-res icon back out of the exe (`ExtractIconExW`)
  and binds it as the window/taskbar icon — the bundled `yosh.png` is non-square and the taskbar's large slot
  rejects it. `main.rs` sets an explicit AppUserModelID that the installer shortcut must match.
- **Installer**: `crates/yosh/installer/yosh.iss` (Inno Setup, per-user, no admin, optional file associations).

## Release process (project-specific — follow exactly)

- **Commit authorship**: author/committer **must** be
  `the-database <25811902+the-database@users.noreply.github.com>`, and **no `Co-Authored-By` trailer**
  (this overrides the default Claude Code trailer). Use
  `git -c user.name="the-database" -c user.email="25811902+the-database@users.noreply.github.com" commit ...`.
- **To cut a release**: bump `version` in `crates/yosh/Cargo.toml`, commit, then
  `git tag -a vX.Y.Z -m "..."`. Push `main` and the tag as **two separate commands**
  (`git push origin main` then `git push origin vX.Y.Z`). The tag **must** match the
  `Cargo.toml` version — CI fails the release build otherwise (see below), so don't
  tag without bumping.
- **CI** (`.github/workflows/release.yml`) builds + publishes a GitHub Release (Windows installer + portable
  zip + bare exe, and the Linux binary) **only on `v*` tags**. `workflow_dispatch` builds artifacts **without**
  releasing. Pushing to `main` alone runs **no** CI. **Be sparing with CI runs** — don't tag/dispatch to "test";
  validate locally first.
- A release's last job (`notify-downstream.yml`) asks MangaJaNaiCLI to re-pin yosh-image to the tagged
  commit; its bump PR opens only if `crates/yosh-image` changed. Needs the `JANAI_BUMP_TOKEN` secret,
  as does `bump-pins.yml` (the MangaJaNaiCLI bump PRs here).
- The version string the app reports (CLI `--version`, F1 help, self-update compare) comes from
  `CARGO_PKG_VERSION`, so the `Cargo.toml` bump is the single source of truth.
