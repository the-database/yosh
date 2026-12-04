//! The chrome's fonts: Phosphor icon glyphs plus the platform's CJK fallback.

use super::*;

/// The system CJK fallback font (`Noto Sans CJK`), loaded **once per process**.
///
/// egui's bundled fonts have no CJK glyphs, so Japanese comic and file names would
/// render as tofu squares without this. The catch is that the file is ~40 MB and a
/// resume rebuilds the whole egui context: re-reading and re-copying it on every
/// foreground was one of the biggest single costs on the resume path. `FontData` is
/// immutable and egui takes it behind an `Arc`, so every egui context this process
/// builds can be handed the same one. `None` ⇒ the device has no such font (older /
/// non-CJK builds), and the fallback is simply not installed.
///
/// The bytes are leaked once (process lifetime anyway) so each egui context — and
/// each language switch — can borrow them as a `FontData` for whichever face of
/// the collection the UI language wants, with no 31 MB copy.
fn cjk_font(platform: &dyn Platform, face: u32) -> Option<Arc<egui::FontData>> {
    static CJK_BYTES: std::sync::OnceLock<Option<&'static [u8]>> = std::sync::OnceLock::new();
    let bytes = (*CJK_BYTES.get_or_init(|| {
        let bytes = platform.cjk_font_bytes()?;
        log::info!("loaded CJK fallback font ({} KB)", bytes.len() / 1024);
        Some(&*Box::leak(bytes.into_boxed_slice()))
    }))?;
    let mut data = egui::FontData::from_static(bytes);
    data.index = face;
    Some(Arc::new(data))
}

/// Install the chrome fonts: Phosphor icon glyphs (seekbar buttons) plus the CJK
/// fallbacks for UI-language face `cjk_face`. Phosphor is installed unconditionally;
/// egui's bundled fonts have no CJK glyphs, so the system's CJK fonts go in as
/// fallbacks when present (Android: Noto Sans CJK; or `Platform::cjk_fonts`, those
/// shifted onto the primary font's baseline), for the UI's own CJK text and Japanese
/// comic / file names. Re-run on a language switch that changes the face.
pub(crate) fn install_fonts(ctx: &egui::Context, platform: &dyn Platform, cjk_face: u32) {
    let mut fonts = egui::FontDefinitions::default();
    egui_phosphor::add_to_fonts(&mut fonts, egui_phosphor::Variant::Fill);
    let cjk: Vec<Arc<egui::FontData>> = match platform.cjk_fonts(cjk_face) {
        Some(list) => {
            let primary = fonts
                .families
                .get(&egui::FontFamily::Proportional)
                .and_then(|f| f.first())
                .and_then(|name| fonts.font_data.get(name))
                .cloned();
            list.into_iter()
                .map(|(bytes, face)| {
                    let mut data = egui::FontData::from_static(bytes);
                    data.index = face;
                    if let Some(primary) = &primary {
                        data.tweak.y_offset_factor = baseline_shift(primary, &data);
                    }
                    Arc::new(data)
                })
                .collect()
        }
        None => cjk_font(platform, cjk_face).into_iter().collect(),
    };
    for (i, data) in cjk.into_iter().enumerate() {
        let name = if i == 0 { "cjk".to_owned() } else { format!("cjk{i}") };
        fonts.font_data.insert(name.clone(), data);
        for fam in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            fonts.families.entry(fam).or_default().push(name.clone());
        }
    }
    ctx.set_fonts(fonts);
}

/// The `FontTweak::y_offset_factor` that puts `fallback`'s baseline on `primary`'s.
///
/// egui centres a fallback glyph's line (ascent − descent + line gap) on the primary
/// font's, so a fallback with a taller line draws high: Hiragino Sans, with its
/// 0.5 em line gap, sat 0.23 em above Ubuntu's baseline. 0 if either can't be read.
fn baseline_shift(primary: &egui::FontData, fallback: &egui::FontData) -> f32 {
    use skrifa::MetadataProvider;
    let em_metrics = |d: &egui::FontData| {
        let font = skrifa::FontRef::from_index((*d.font).as_ref(), d.index).ok()?;
        let m = font.metrics(skrifa::instance::Size::unscaled(), skrifa::instance::LocationRef::default());
        let em = f32::from(m.units_per_em);
        // (ascent, line height), in em.
        Some((m.ascent / em, (m.ascent - m.descent + m.leading) / em))
    };
    let (Some((pa, ph)), Some((fa, fh))) = (em_metrics(primary), em_metrics(fallback)) else {
        return 0.0;
    };
    pa - (fa + 0.5 * (ph - fh))
}
