//! Typography and colour theme.
//!
//! Fonts are embedded in the binary. The theme is read from
//! `config/ui.json` at build time. Nothing is read from disk at run time.

use egui::Color32;

/// The embedded font files. `symbols` is a fallback that carries the
/// astronomy and arrow glyphs that Inter and JetBrains Mono lack.
pub struct EmbeddedFonts {
    pub mono_regular: &'static [u8],
    pub mono_bold: &'static [u8],
    pub sans_regular: &'static [u8],
    pub sans_medium: &'static [u8],
    pub symbols: &'static [u8],
}

/// If a file is missing, `cargo build` fails with "couldn't read ...".
/// That is the expected failure. Put the five .ttf files in `assets/fonts/`.
/// `DejaVuSans.ttf` (free licence, see `LICENSE_DEJAVU`) is the symbol fallback.
pub fn embedded_fonts() -> EmbeddedFonts {
    EmbeddedFonts {
        mono_regular: include_bytes!("../assets/fonts/JetBrainsMono-Regular.ttf"),
        mono_bold: include_bytes!("../assets/fonts/JetBrainsMono-Bold.ttf"),
        sans_regular: include_bytes!("../assets/fonts/Inter-Regular.ttf"),
        sans_medium: include_bytes!("../assets/fonts/Inter-Medium.ttf"),
        symbols: include_bytes!("../assets/fonts/DejaVuSans.ttf"),
    }
}

/// Named family for Inter Medium (section headings).
pub fn medium() -> egui::FontFamily {
    static F: std::sync::OnceLock<egui::FontFamily> = std::sync::OnceLock::new();
    F.get_or_init(|| egui::FontFamily::Name("inter-medium".into()))
        .clone()
}

/// Named family for JetBrains Mono Bold (panel title).
pub fn bold_mono() -> egui::FontFamily {
    static F: std::sync::OnceLock<egui::FontFamily> = std::sync::OnceLock::new();
    F.get_or_init(|| egui::FontFamily::Name("jbm-bold".into()))
        .clone()
}

/// Font family fallback chains, highest priority first: egui uses the first
/// face in the list that has the glyph, so a symbol only needs to exist in the
/// last entry (DejaVu Sans). `install_fonts` installs exactly these lists and
/// the glyph-coverage test at the bottom of this file reads them, so a face
/// cannot go missing from one place and stay in the other.
///
/// These five faces are the *only* glyph sources in the app: epaint's
/// `default_fonts` feature is not enabled (`epaint_default_fonts` is absent
/// from `Cargo.lock`), so `FontDefinitions::default()` starts with no fonts at
/// all and nothing falls back to an egui built-in. A code point that none of
/// these chains carries renders as a blank box.
pub const MONO_CHAIN: &[&str] = &["jbm-regular", "dejavu-symbols"];
pub const PROP_CHAIN: &[&str] = &["inter-regular", "dejavu-symbols"];
/// Inter Medium for section headings (see [`medium`]).
pub const MEDIUM_CHAIN: &[&str] = &["inter-medium", "inter-regular", "dejavu-symbols"];
/// JetBrains Mono Bold for panel titles (see [`bold_mono`]).
pub const BOLD_MONO_CHAIN: &[&str] = &["jbm-bold", "jbm-regular", "dejavu-symbols"];

/// Register the fonts. JetBrains Mono Regular leads the Monospace family and
/// Inter Regular leads the Proportional family, with DejaVu Sans last as the
/// symbol fallback: it draws the astronomy and arrow glyphs no other face has
/// (★ ☾ ✦ ✹ ● ⊕ ☉ ♃ ☰ ⚠ ▲ ▼ ▶ → ≥ ∞ and more).
///
/// Medium and Bold are separate named families (`medium()`, `bold_mono()`):
/// egui picks a font by family, not by weight, so listing them in the default
/// families would only make them unused fallbacks.
pub fn install_fonts(ctx: &egui::Context) {
    let f = embedded_fonts();
    let mut fonts = egui::FontDefinitions::default();
    // egui 0.30 and older store `FontData` directly. From egui 0.31 the map
    // holds `Arc<FontData>`: wrap each value in `std::sync::Arc::new(..)`.
    for (name, bytes) in [
        ("jbm-regular", f.mono_regular),
        ("jbm-bold", f.mono_bold),
        ("inter-regular", f.sans_regular),
        ("inter-medium", f.sans_medium),
        ("dejavu-symbols", f.symbols),
    ] {
        fonts.font_data.insert(
            name.to_owned(),
            std::sync::Arc::new(egui::FontData::from_static(bytes)),
        );
    }
    for (family, chain) in [
        (egui::FontFamily::Monospace, MONO_CHAIN),
        (egui::FontFamily::Proportional, PROP_CHAIN),
        (medium(), MEDIUM_CHAIN),
        (bold_mono(), BOLD_MONO_CHAIN),
    ] {
        fonts.families.insert(
            family,
            chain.iter().map(|name| (*name).to_owned()).collect(),
        );
    }
    ctx.set_fonts(fonts);
}

#[derive(Clone, Debug, serde::Deserialize)]
pub struct UiTheme {
    pub colors: ThemeColors,
    pub spacing: ThemeSpacing,
    pub fonts: ThemeFonts,
}

#[derive(Clone, Debug, serde::Deserialize)]
pub struct ThemeColors {
    pub panel_fill: [u8; 4],
    pub window_fill: [u8; 4],
    pub accent: [u8; 3],
    pub warn: [u8; 3],
    pub good: [u8; 3],
    pub dim: [u8; 3],
    pub selection_bg: [u8; 3],
    pub text: [u8; 3],
}

#[derive(Clone, Debug, serde::Deserialize)]
pub struct ThemeSpacing {
    pub item_spacing: [f32; 2],
    pub button_padding: [f32; 2],
    pub window_margin: f32,
    pub window_rounding: f32,
    pub panel_margin: f32,
}

#[derive(Clone, Debug, serde::Deserialize)]
pub struct ThemeFonts {
    pub body_size: f32,
    pub small_size: f32,
    pub heading_size: f32,
    pub mono_size: f32,
}

impl ThemeColors {
    pub fn panel_fill(&self) -> Color32 {
        let c = self.panel_fill;
        Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3])
    }
    pub fn window_fill(&self) -> Color32 {
        let c = self.window_fill;
        Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3])
    }
    pub fn accent(&self) -> Color32 {
        Color32::from_rgb(self.accent[0], self.accent[1], self.accent[2])
    }
    pub fn warn(&self) -> Color32 {
        Color32::from_rgb(self.warn[0], self.warn[1], self.warn[2])
    }
    pub fn good(&self) -> Color32 {
        Color32::from_rgb(self.good[0], self.good[1], self.good[2])
    }
    pub fn dim(&self) -> Color32 {
        Color32::from_rgb(self.dim[0], self.dim[1], self.dim[2])
    }
    pub fn selection_bg(&self) -> Color32 {
        let c = self.selection_bg;
        Color32::from_rgb(c[0], c[1], c[2])
    }
    pub fn text(&self) -> Color32 {
        Color32::from_rgb(self.text[0], self.text[1], self.text[2])
    }
}

/// The theme from `config/ui.json`, parsed once.
pub fn theme() -> &'static UiTheme {
    static T: std::sync::OnceLock<UiTheme> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        serde_json::from_str(include_str!("../config/ui.json"))
            .expect("config/ui.json is malformed; see the source for the schema")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn theme_json_parses() {
        let t = crate::theme::theme();
        assert!(t.fonts.body_size >= 10.0 && t.fonts.body_size <= 20.0);
        assert!(t.colors.panel_fill[3] > 0, "panel_fill must be visible");
        assert!(t.spacing.item_spacing[0] > 0.0);
    }

    #[test]
    fn fonts_are_nonempty() {
        let f = crate::theme::embedded_fonts();
        assert!(f.mono_regular.len() > 10_000);
        assert!(f.mono_bold.len() > 10_000);
        assert!(f.sans_regular.len() > 10_000);
        assert!(f.sans_medium.len() > 10_000);
        assert!(f.symbols.len() > 10_000);
    }

    // -----------------------------------------------------------------------
    // Glyph coverage
    // -----------------------------------------------------------------------
    //
    // egui is built without its bundled fonts, so the five embedded faces are
    // the whole font stack (`MONO_CHAIN` and friends). A character that none of
    // them maps draws as a blank box and nothing warns about it — the timeline
    // bar shipped with `⏮ ⏸ ⏭` that way. The tests below walk every string and
    // char literal in `src/` and check each non-ASCII character against every
    // chain.

    fn u16_at(d: &[u8], o: usize) -> u16 {
        u16::from_be_bytes([d[o], d[o + 1]])
    }

    fn u32_at(d: &[u8], o: usize) -> u32 {
        u32::from_be_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
    }

    /// Code points mapped by a TrueType `cmap` table, formats 4 and 12 — the
    /// two a `.ttf` this size uses. Hand-rolled on purpose: the test only needs
    /// "is this code point mapped at all", and pulling in a font crate for that
    /// would add a dependency to the whole build.
    fn face_code_points(bytes: &[u8]) -> std::collections::BTreeSet<u32> {
        let mut out = std::collections::BTreeSet::new();
        let num_tables = u16_at(bytes, 4) as usize;
        let cmap = (0..num_tables)
            .map(|i| 12 + 16 * i)
            .find(|&rec| &bytes[rec..rec + 4] == b"cmap")
            .map(|rec| u32_at(bytes, rec + 8) as usize);
        let Some(base) = cmap else { return out };
        let subtables = u16_at(bytes, base + 2) as usize;
        for i in 0..subtables {
            let sub = base + u32_at(bytes, base + 8 + 8 * i) as usize;
            match u16_at(bytes, sub) {
                4 => {
                    // Format 4: segmented mapping. Only the code points matter
                    // here, so the id-delta / glyph-offset work is skipped.
                    let segs = u16_at(bytes, sub + 6) as usize / 2;
                    let ends = sub + 14;
                    let starts = ends + segs * 2 + 2;
                    for s in 0..segs {
                        let end = u16_at(bytes, ends + 2 * s);
                        let start = u16_at(bytes, starts + 2 * s);
                        if start != 0xFFFF {
                            out.extend((start..=end.min(0xFFFE)).map(u32::from));
                        }
                    }
                }
                12 => {
                    let groups = u32_at(bytes, sub + 12) as usize;
                    for g in 0..groups {
                        let rec = sub + 16 + 12 * g;
                        let start = u32_at(bytes, rec);
                        let end = u32_at(bytes, rec + 4).min(0x10FFFF);
                        out.extend(start..=end);
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// Parsed `cmap` of every embedded face, built once per test binary: the
    /// coverage test asks for thousands of lookups and re-parsing a `.ttf` each
    /// time would dominate the run.
    fn faces() -> &'static [(&'static str, std::collections::BTreeSet<u32>)] {
        static FACES: std::sync::OnceLock<Vec<(&'static str, std::collections::BTreeSet<u32>)>> =
            std::sync::OnceLock::new();
        FACES.get_or_init(|| {
            let f = crate::theme::embedded_fonts();
            [
                ("jbm-regular", f.mono_regular),
                ("jbm-bold", f.mono_bold),
                ("inter-regular", f.sans_regular),
                ("inter-medium", f.sans_medium),
                ("dejavu-symbols", f.symbols),
            ]
            .into_iter()
            .map(|(name, bytes)| (name, face_code_points(bytes)))
            .collect()
        })
    }

    /// Whether any face in `chain` maps `cp`, i.e. whether egui can draw it.
    fn chain_covers(chain: &[&str], cp: u32) -> bool {
        chain.iter().any(|name| {
            faces()
                .iter()
                .find(|(n, _)| n == name)
                .unwrap_or_else(|| {
                    panic!("unknown face {name}: add it here and to `install_fonts`")
                })
                .1
                .contains(&cp)
        })
    }

    fn rs_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("read src dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                rs_files(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
    }

    /// Append the text of the string and char literals in `src` to `out`,
    /// skipping `//` and `/* */` comments. A `'` only opens a char literal when
    /// it closes after one character (or one escape), so lifetimes and loop
    /// labels stay code.
    fn literal_text(src: &str, out: &mut String) {
        let b = src.as_bytes();
        let mut i = 0;
        while i < b.len() {
            match b[i] {
                b'/' if b.get(i + 1) == Some(&b'/') => {
                    i = src[i..].find('\n').map_or(b.len(), |k| i + k);
                }
                b'/' if b.get(i + 1) == Some(&b'*') => {
                    i = src[i + 2..].find("*/").map_or(b.len(), |k| i + 2 + k + 2);
                }
                b'r' if b.get(i + 1) == Some(&b'"') || b.get(i + 1) == Some(&b'#') => {
                    // Raw string `r"..."` / `r#"..."#`, with no escapes.
                    let mut k = i + 1;
                    while b.get(k) == Some(&b'#') {
                        k += 1;
                    }
                    if b.get(k) != Some(&b'"') {
                        i += 1;
                        continue;
                    }
                    let close = format!("\"{}", "#".repeat(k - (i + 1)));
                    match src[k + 1..].find(&close) {
                        Some(rel) => {
                            out.push_str(&src[k + 1..k + 1 + rel]);
                            i = k + 1 + rel + close.len();
                        }
                        None => {
                            out.push_str(&src[k + 1..]);
                            i = b.len();
                        }
                    }
                }
                b'"' => {
                    let mut j = i + 1;
                    while j < b.len() && b[j] != b'"' {
                        j += if b[j] == b'\\' { 2 } else { 1 };
                    }
                    out.push_str(&src[i + 1..j]);
                    i = j + 1;
                }
                b'\'' => {
                    let mut j = i + 1;
                    if b.get(j) == Some(&b'\\') {
                        j += 2;
                    } else if let Some(c) = src[j..].chars().next() {
                        j += c.len_utf8();
                    }
                    if b.get(j) == Some(&b'\'') {
                        out.push_str(&src[i + 1..j]);
                        i = j + 1;
                    } else {
                        i += 1;
                    }
                }
                _ => i += 1,
            }
        }
    }

    #[test]
    fn the_literal_scanner_skips_comments_and_reads_lifetimes_as_code() {
        let mut out = String::new();
        literal_text(
            r##"
            // a comment with ☉ and ✹
            /* block ☰ ☾ */
            fn f<'a>(x: &'a str) -> &'a str { "drawn ×" }
            let c = '°';
            let raw = r#"raw ✦ "quoted" inside"#;
            "escaped \" still one literal →"
            "##,
            &mut out,
        );
        // The escape sequence is passed through verbatim: the scanner only
        // needs the characters, not their cooked values.
        assert_eq!(
            out,
            r#"drawn ×°raw ✦ "quoted" insideescaped \" still one literal →"#
        );
    }

    /// Every non-ASCII character in a string or char literal anywhere in `src/`
    /// must be drawable by the embedded fonts, in every family chain: a label
    /// can be drawn proportionally or with `FontId::monospace`, so a character
    /// that only survives one of them is still a latent blank box.
    ///
    /// When this fails, either pick a different character (ones DejaVu Sans has
    /// are always safe) or add a face that covers it to `embedded_fonts` and to
    /// the chains above. Do not paper over it with an allowlist: a glyph that no
    /// face draws is invisible on screen, and there is no runtime warning.
    #[test]
    fn every_literal_glyph_exists_in_the_embedded_fonts() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files = Vec::new();
        rs_files(&root.join("src"), &mut files);
        assert!(files.len() > 20, "scanned only {} files", files.len());

        let chains = [
            ("monospace", MONO_CHAIN),
            ("proportional", PROP_CHAIN),
            ("medium", MEDIUM_CHAIN),
            ("bold mono", BOLD_MONO_CHAIN),
        ];
        let mut seen = std::collections::BTreeSet::new();
        let mut failures = Vec::new();
        for path in &files {
            let src = std::fs::read_to_string(path).expect("read a source file");
            let mut text = String::new();
            literal_text(&src, &mut text);
            for ch in text.chars().filter(|c| !c.is_ascii()) {
                seen.insert(ch);
                let cp = ch as u32;
                for (label, chain) in chains {
                    if !chain_covers(chain, cp) {
                        let rel = path.strip_prefix(root).unwrap_or(path).display();
                        failures.push(format!(
                            "{rel}: U+{cp:04X} {ch:?} is in no face of the {label} chain"
                        ));
                    }
                }
            }
        }
        // A guard on the scanner itself: if it stopped finding literals, the
        // assertion below would pass vacuously.
        assert!(
            seen.len() > 25,
            "found {} distinct non-ASCII characters in literals: has the scanner broken?",
            seen.len()
        );
        assert!(
            failures.is_empty(),
            "characters the embedded fonts cannot draw:\n{}",
            failures.join("\n")
        );
    }
}
