//! egui user interface: control dock, status bar, body panel, body list,
//! event log, help, and the on-canvas overlays (selection ring, labels, scale bar).
//!
//! Threading contract
//! ------------------
//! `draw` is called from the render thread **while it holds the bodies lock**.
//! That means:
//!   * this file may read `Bodies` freely but must not mutate it.
//!   * it must be fast — `find_parent` is O(n) and the stats snapshot re-runs
//!     it for every planet, so the body list and the selection panel are the
//!     two places where a large `n` can hurt.
//!   * it must never block. No locks, no I/O, no `sleep`.
//!
//! Every user action is accumulated into `Actions` and applied by the caller
//! (`main.rs`'s `apply_actions`), *not* performed here. This is what lets a
//! frame be assembled from a single lock acquisition.

use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use egui::{Align2, Color32, FontId, RichText, Stroke};

use crate::physics::{self as ph, Bodies, BodyKind, BodyOrigin};
use crate::theme::{bold_mono, install_fonts, medium, theme};
use crate::view::View3;

mod diagnostics;
use diagnostics::*;
mod edit;
use edit::*;
mod events;
use events::*;
mod history;
pub use history::*;
mod inspector;
use inspector::*;
mod list;
use list::*;
mod plots;
use plots::*;
mod saves;
pub use saves::*;
mod stats;
pub use stats::*;
mod stability;
use stability::*;
mod systems;
use systems::*;

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------
//
// These helpers share a convention: the `si` argument selects physical units
// vs. simulation units. When `si == false`, everything is in raw sim units
// (Gm, Earth masses, time units). When `si == true`, values are formatted
// in the most natural scale — AU for distances, M_sun / M_jup / M_earth for
// masses, years for times. The `si` path is for the user who wants to know
// "what would this look like?", the non-`si` path is for cross-checking the
// integrator.

pub fn fmt_len(gm: f64, si: bool) -> String {
    if !gm.is_finite() {
        return "–".into();
    }
    if !si {
        return format!("{:.3} u", gm);
    }
    let a = gm.abs();
    let au = ph::au_in_gm();
    // The AU threshold is 0.1 AU, not 1 AU: a value of "0.5 AU" is much
    // easier to read at a glance than "75 Gm". Below 0.1 AU, Gm becomes
    // useful (planet-sized things); below 1 Gm, km becomes useful.
    if a >= 0.1 * au {
        format!("{:.3} AU", gm / au)
    } else if a >= 1.0 {
        format!("{:.2} Gm", gm)
    } else if a * 1e6 >= 100.0 {
        format!("{:.0} km", gm * 1e6)
    } else if a * 1e6 >= 1.0 {
        // Small moons and compact remnants. One decimal, not whole km: a
        // neutron star spans only 13.3 → 12.2 km over its entire 1.2–2.4 M☉
        // mass range, so rounding to whole km prints the same "13 km" for a
        // 1.2 M☉ and a 1.5 M☉ remnant and hides the mass–radius law. The
        // threshold is 100 km so planets (Earth 6 371 km), white dwarfs
        // (8 600 km) and the scale bar at system zoom keep their old shape.
        format!("{:.1} km", gm * 1e6)
    } else {
        // Sub-km bodies (the smallest debris) get scientific notation.
        format!("{:.2e} km", gm * 1e6)
    }
}

pub fn fmt_mass(me: f64, si: bool) -> String {
    if !si {
        return format!("{:.4} u", me);
    }
    // The M_sun threshold (5 % of a solar mass) is where "M_sun" becomes
    // more informative than "M_jup": at 5 % M_sun, the body is already a
    // brown dwarf or low-mass star, and M_jup numbers get unwieldy
    // (~523 M_jup for a 0.5 M_sun object).
    if me >= 0.05 * ph::M_SUN_ME {
        format!("{:.3} M☉", me / ph::M_SUN_ME)
    } else if me >= 30.0 {
        format!("{:.2} M♃", me / ph::JUPITER_MASS)
    } else if me >= 1e-3 {
        format!("{:.3} M⊕", me)
    } else {
        // Below 1e-3 M_earth (the smallest debris), kg is more intuitive
        // than "1.5e-3 M_earth".
        format!("{:.2e} kg", me * ph::MASS_KG)
    }
}

pub fn fmt_time(t: f64, si: bool) -> String {
    if !t.is_finite() {
        return "–".into();
    }
    if !si {
        return format!("{:.3} tu", t);
    }
    let s = t * ph::time_unit_s();
    let day = 86_400.0;
    let yr = 365.25 * day;
    // The unit thresholds here are tuned for the actual sim speeds:
    //   * < 2h: "minutes" is the natural scale for a close encounter.
    //   * < 2 days: "hours" for a fast moon.
    //   * < 1.5 yr: "days" for the inner planets.
    //   * < 1e4 yr: "years" for the outer planets.
    //   * < 1e7 yr: "kiloyears" for a long sim run.
    //   * else: "megayears" — the sim can't reach gigayears at 100× speed,
    //     so Myr is the terminal unit.
    if s < 2.0 * 3600.0 {
        format!("{:.0} min", s / 60.0)
    } else if s < 2.0 * day {
        format!("{:.1} h", s / 3600.0)
    } else if s < 1.5 * yr {
        format!("{:.1} d", s / day)
    } else if s < 1e4 * yr {
        format!("{:.2} yr", s / yr)
    } else if s < 1e7 * yr {
        format!("{:.2} kyr", s / (1e3 * yr))
    } else {
        format!("{:.2} Myr", s / (1e6 * yr))
    }
}

pub fn fmt_speed(v: f64, si: bool) -> String {
    if !si {
        return format!("{:.2} u/t", v);
    }
    // The conversion: 1 sim length unit = 1e6 km, 1 sim time unit ≈ 50 days.
    // So `v * LEN_KM / time_unit_s()` gives km/s. (LEN_KM = 1e6, so
    // `v * 1e6 / 4.3e6 ≈ v * 0.23`: a body moving at `v = 1` sim length unit
    // per sim time unit moves at about 0.23 km/s.)
    let kms = v * ph::LEN_KM / ph::time_unit_s();
    if kms >= 1000.0 {
        format!("{:.0} km/s", kms)
    } else {
        format!("{:.2} km/s", kms)
    }
}

fn fmt_pct(p: Option<f64>) -> String {
    match p {
        // The 0.001 % floor switches to scientific notation so a
        // "perfectly conserving" run doesn't display as "0.000 %" and make
        // the user wonder if the test is broken. Showing "1.2e-7 %" makes
        // it clear that *something* is being measured.
        Some(v) if v.abs() < 0.001 => format!("{:.1e} %", v),
        Some(v) => format!("{:.3} %", v),
        None => "n/a".into(),
    }
}

fn fmt_count(n: u64) -> String {
    // The 10k threshold is chosen so the widest possible count
    // ("9999") still fits in the stats grid column. "10.0k" is more compact
    // and conveys the same magnitude.
    if n >= 10_000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else {
        n.to_string()
    }
}

// ---------------------------------------------------------------------------
// State shared with main
// ---------------------------------------------------------------------------
//
// `SortKey` and `ListRow` are the body-list cache. `ListRow` is a *denormalized*
// snapshot: it's computed once per ~300 ms so the list window can render
// without touching `Bodies` (which would need the parent lookup — O(n) per
// row). If you add a column, add the field to `ListRow` and fill it in
// `refresh_rows`, not in the render loop.

/// Sort key of the system list.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SysSort {
    Index,
    Name,
    Bodies,
    Mass,
    Radius,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SortKey {
    Id,
    Mass,
    Radius,
    Dist,
    Speed,
    Period,
}

/// One spawned system in a multi-system run, found by `refresh_systems`.
#[derive(Clone)]
pub struct SysEntry {
    /// Id of the system's main star (the heaviest host in it).
    pub root_id: u64,
    pub label: String,
    pub n: usize,
    pub mass: f64,
    pub x: f64,
    pub y: f64,
    /// Distance from the main star that holds 95 % of the bodies, Gm.
    pub radius: f64,
}

/// One body that orbits the selected body.
#[derive(Clone)]
pub struct KidRow {
    pub id: u64,
    pub label: String,
    pub class: String,
    pub m: f64,
    pub dist: f64,
    pub period: f64,
}

pub struct ListRow {
    pub id: u64,
    pub label: String,
    pub class: String,
    pub m: f64,
    pub r: f64,
    pub dist: f64,
    pub speed: f64,
    pub period: f64,
}

/// One row in the Generate tab's system library.
#[derive(Clone, Debug)]
struct PresetEntry {
    slug: String,
    name: String,
    reference: Option<String>,
    /// `None` for a user file that failed to parse.
    summary: Option<ph::PresetSummary>,
    source: PresetSource,
    /// Parse/read error, shown in red in the row.
    error: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PresetSource {
    Embedded,
    User,
}

/// All UI-owned state that isn't in `SimState` and isn't in `Bodies`.
///
/// `pending_count` / `pending_seed` are *pending* because they only take
/// effect when the user clicks Generate (or presses the corresponding key).
/// They can diverge from the live `view.body_count` / `view.seed` while the
/// user is typing a new count into the slider.
pub struct UiState {
    pub units_si: bool,
    pub show_labels: bool,
    pub show_list: bool,
    pub show_help: bool,
    pub show_dock: bool,
    /// Timeline bar along the bottom (J).
    pub show_timeline: bool,
    /// System list window (beside the body list).
    pub show_systems: bool,
    /// Event log window.
    pub show_events: bool,
    /// Pair-stability window for the selected star's system.
    pub show_stability: bool,
    /// Draw the selected body's spin axis on the canvas.
    pub show_spin_axes: bool,
    /// Filter text for the Generate tab's system library.
    pub preset_query: String,
    /// Which Statistics sections are shown: System, Population, Events,
    /// Conservation, Solver.
    pub stats_sections: [bool; 5],
    /// Active dock tab: 0 Stats, 1 View, 2 Generate, 3 Advanced.
    pub dock_tab: usize,
    /// Sections shown in the selected-body window: Physical, Stellar,
    /// Climate, Orbit, State, Orbiting it.
    pub sel_sections: [bool; 6],
    /// Edit menu sliders and text.
    pub edit_mass: f64,
    pub edit_vel: f64,
    pub edit_moons: usize,
    pub edit_ring: usize,
    pub edit_name: String,
    pub edit_name_for: Option<u64>,
    /// Delete needs a second click. Holds the body id and the time of the first click.
    pub edit_confirm_delete: Option<(u64, Instant)>,
    /// The Saves window is open.
    pub show_saves: bool,
    /// Text in the save-name box.
    pub save_name: String,
    /// Cached list of files in the save folder.
    pub save_list: Vec<ph::SaveEntry>,
    pub save_list_time: Instant,
    /// Last save or load result: text, success, time.
    pub save_msg: Option<(String, bool, Instant)>,
    /// First click of an overwrite or delete: name, action, time.
    pub save_confirm: Option<(String, SaveConfirm, Instant)>,
    /// Sort order of the system list.
    pub sys_sort: SysSort,
    pub sys_sort_desc: bool,
    /// Slug of the preset that is loaded now, if any.
    pub loaded_preset_slug: Option<String>,
    /// Slug selected in the system library's detail pane. Selecting a row does
    /// not load it; the Load button does.
    pub selected_preset_slug: Option<String>,
    /// Cached library rows (name, reference and summary) for the Generate tab.
    preset_library: Vec<PresetEntry>,
    preset_library_time: Instant,
    pub diag: DiagHistory,
    pub elem: ElemHistory,
    pub light: LightCurve,
    pub pending_count: usize,
    /// Seed text in base62 (6 chars max). Parse with `commit_seed_text`.
    pub pending_seed_text: String,
    /// The seed text is not valid base62 (shows a red hint).
    pub seed_text_invalid: bool,
    /// Value of the "systems" slider. Applies to both presets.
    pub pending_systems: usize,
    /// Single-system random primary constraint.
    pub random_primary: ph::PrimaryClass,
    /// Use the star-formation history instead of a fixed age.
    pub random_age_any: bool,
    /// Fixed system age in Gyr (ignored while `random_age_any` is set).
    pub random_age_gyr: f64,
    pub sort: SortKey,
    pub sort_desc: bool,
    pub list_limit: usize,
    /// Text typed in the body-list search box (matches name or class).
    pub list_query: String,
    /// Bodies ticked in the body list, by id. Edits apply to all of them.
    pub multi: std::collections::BTreeSet<u64>,
    /// Bit mask of event kinds shown in the Events list (see `event_bit`).
    pub event_mask: u16,
    pub list_rows: Vec<ListRow>,
    /// Main-star id of the system the body list is limited to, if any.
    pub system_filter: Option<u64>,
    pub systems: Vec<SysEntry>,
    systems_time: Instant,
    /// What orbits the selected body: (selected id, time, rows). `None`
    /// rows mean the system is too large to search.
    pub kids: Option<(u64, Instant, Option<Vec<KidRow>>)>,
    list_time: Instant,
    pub stats: StatsSnapshot,
    stats_time: Instant,
    /// Cached adjacent-planet stability table: `(star id, body count, pairs)`.
    /// The window redraws every frame; the O(n) member scan and the table are
    /// rebuilt at `stats`'s cadence instead.
    pub(super) stability_cache: Option<(u64, usize, Vec<ph::PairStability>)>,
    stability_time: Instant,
}

/// A fresh random seed that uses all `SEED_LEN` base62 digits, so the text
/// shown in the seed box never starts with a long run of zeros.
///
/// The source is the clock and the address of a stack value, mixed with an
/// LCG. It is not cryptographic. It only has to differ between launches.
pub fn random_seed() -> u128 {
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let probe = 0u8;
    let mut x = (d.subsec_nanos() as u64)
        ^ d.as_secs().wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (&probe as *const u8 as u64).wrapping_mul(2_654_435_761);
    let mut v: u128 = 0;
    for _ in 0..ph::SEED_LEN {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        v = v * 62 + ((x >> 33) % 62) as u128;
    }
    v
}

/// Parse seed text as base62. Return `fallback` when the text is not valid.
pub fn commit_seed_text(text: &str, fallback: u128) -> u128 {
    ph::seed_from_base62(text.trim()).unwrap_or(fallback)
}

impl UiState {
    /// Show `seed` in the seed input box.
    pub fn set_pending_seed(&mut self, seed: u128) {
        self.pending_seed_text = ph::seed_to_base62(seed);
    }

    /// Seed value of the input box, or `fallback` if the text is invalid.
    pub fn pending_seed(&self, fallback: u128) -> u128 {
        commit_seed_text(&self.pending_seed_text, fallback)
    }

    /// Show a result line in the Saves window and in the toast.
    pub fn set_save_msg(&mut self, text: impl Into<String>, ok: bool) {
        self.save_msg = Some((text.into(), ok, Instant::now()));
    }

    /// Preset library rows, re-read at most every 5 s instead of on every
    /// frame. The summary is cheap but the `String` clones are not.
    fn preset_library(&mut self) -> &[PresetEntry] {
        if self.preset_library.is_empty()
            || self.preset_library_time.elapsed() > Duration::from_secs(5)
        {
            self.preset_library = ph::load_presets()
                .iter()
                .map(|(slug, p)| PresetEntry {
                    slug: slug.clone(),
                    name: p.name.clone(),
                    reference: p.reference.clone(),
                    summary: Some(p.summary()),
                    source: PresetSource::Embedded,
                    error: None,
                })
                .collect();
            let (user, errors) = ph::load_user_presets();
            self.preset_library
                .extend(user.into_iter().map(|e| PresetEntry {
                    slug: e.slug,
                    name: e.preset.name.clone(),
                    reference: e.preset.reference.clone(),
                    summary: Some(e.preset.summary()),
                    source: PresetSource::User,
                    error: None,
                }));
            self.preset_library.extend(errors.into_iter().map(|e| {
                let file_name = e
                    .path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("user preset")
                    .to_string();
                PresetEntry {
                    slug: format!("error:{}", e.slug),
                    name: if e.slug.is_empty() { file_name } else { e.slug },
                    reference: None,
                    summary: None,
                    source: PresetSource::User,
                    error: Some(e.message),
                }
            }));
            self.preset_library_time = Instant::now();
        }
        &self.preset_library
    }

    /// Constraints for the next single-system random generation.
    ///
    /// A multi-system population deliberately drops these: forcing a whole
    /// cluster to one primary type or age would be artificial.
    pub fn random_options(&self) -> ph::SpawnOptions {
        if self.pending_systems > 1 {
            return ph::SpawnOptions::default();
        }
        ph::SpawnOptions {
            primary: self.random_primary,
            age_gyr: if self.random_age_any {
                None
            } else {
                Some(self.random_age_gyr)
            },
        }
    }

    /// Read the save folder again now.
    pub fn refresh_saves(&mut self) {
        self.save_list = ph::list_saves();
        self.save_list_time = Instant::now();
    }

    /// Clear every cache that belongs to the old system. Call after a load.
    pub fn reset_after_load(
        &mut self,
        body_count: usize,
        seed: u128,
        systems: usize,
        slug: Option<String>,
    ) {
        let old = Instant::now() - Duration::from_secs(10);
        self.pending_count = body_count;
        self.set_pending_seed(seed);
        self.seed_text_invalid = false;
        self.pending_systems = systems;
        self.loaded_preset_slug = slug.clone();
        self.selected_preset_slug = slug;
        self.multi.clear();
        self.kids = None;
        self.edit_mass = 1.0;
        self.edit_vel = 1.0;
        self.edit_name_for = None;
        self.edit_confirm_delete = None;
        self.system_filter = None;
        self.systems.clear();
        self.stats_time = old;
        self.systems_time = old;
        self.list_time = old;
        let visible = self.diag.visible;
        self.diag = DiagHistory::new();
        self.diag.visible = visible;
        self.elem.clear();
        self.light.clear();
    }

    pub fn new(body_count: usize, seed: u128) -> Self {
        let old = Instant::now() - Duration::from_secs(10);
        Self {
            units_si: true,
            show_labels: false,
            show_list: false,
            show_help: false,
            show_dock: true,
            show_timeline: true,
            show_systems: false,
            show_events: false,
            show_stability: false,
            show_spin_axes: false,
            preset_query: String::new(),
            stats_sections: [true, true, false, true, false],
            dock_tab: 0,
            sel_sections: [true, true, true, true, false, true],
            edit_mass: 1.0,
            edit_vel: 1.0,
            edit_moons: 1,
            edit_ring: 25,
            edit_name: String::new(),
            edit_name_for: None,
            edit_confirm_delete: None,
            show_saves: false,
            save_name: String::from("my save"),
            save_list: Vec::new(),
            save_list_time: Instant::now() - Duration::from_secs(10),
            save_msg: None,
            save_confirm: None,
            sys_sort: SysSort::Index,
            sys_sort_desc: false,
            loaded_preset_slug: None,
            selected_preset_slug: None,
            preset_library: Vec::new(),
            preset_library_time: Instant::now() - Duration::from_secs(60),
            diag: DiagHistory::new(),
            elem: ElemHistory::new(),
            light: LightCurve::new(),
            pending_count: body_count,
            pending_seed_text: ph::seed_to_base62(seed),
            seed_text_invalid: false,
            pending_systems: 1,
            random_primary: ph::PrimaryClass::Any,
            random_age_any: true,
            random_age_gyr: 4.6,
            // Default sort is descending by mass, which puts the star and
            // giant planets at the top of the list — the bodies a new user
            // is most likely to want to click.
            sort: SortKey::Mass,
            sort_desc: true,
            list_limit: 100,
            list_query: String::new(),
            multi: std::collections::BTreeSet::new(),
            event_mask: 0x1FF,
            list_rows: Vec::new(),
            system_filter: None,
            systems: Vec::new(),
            systems_time: old,
            kids: None,
            // `old` is 10 seconds ago so the first `stats_time.elapsed()`
            // is large and the first frame computes stats immediately.
            list_time: old,
            stats: StatsSnapshot::default(),
            stats_time: old,
            stability_cache: None,
            stability_time: old,
        }
    }
}

/// Everything the UI needs to know about the view, read-only.
/// Built once per frame in `main.rs` from `SimState` + `Shared`. Keeping this
/// as a plain struct means `ui.rs` has no dependency on `main.rs`.
pub struct ViewInfo {
    pub paused: bool,
    pub speed: f64,
    pub fps: f32,
    pub steps_per_sec: f32,
    pub zoom: f32,
    pub cam: [f64; 3],
    /// View angles in radians: yaw about the sim z axis, pitch away from top-down.
    pub yaw: f64,
    pub pitch: f64,
    pub viewport_px: [f32; 2],
    pub ppp: f32,
    pub seed: u128,
    /// Bodies per system (the "bodies" slider target). For Solar this is
    /// the spawned system's body count; for Random it's the user's `pending_count` at spawn time.
    pub body_count: usize,
    /// Number of systems currently spawned (the "systems" slider target).
    pub systems: usize,
    /// Current live body count across all systems (`b.len()`). Differs from
    /// `body_count * systems` after merges/escapes.
    pub total_bodies: usize,
    /// A random population is being generated in the background.
    pub generating: bool,
    pub show_orbits: bool,
    pub show_debris_orbits: bool,
    pub follow: bool,
    pub selected: Option<u64>,
    pub follow_smooth: Option<(u64, [f64; 3])>,
    pub preset: crate::Preset,
    pub vsync: bool,
    pub behind: bool,
    /// Pause the simulation when a merger, impact or tidal break-up happens.
    pub pause_on_event: bool,
    pub trails_enabled: bool,
    pub trail_age: f64,
    pub trail_bodies: usize,
    pub trail_non_rubble: bool,
    pub sn_kicks: bool,
    pub mass_transfer: bool,
    /// Stellar aging speed relative to real time.
    pub aging_mult: f64,
    /// Recorded history, once there is any.
    pub timeline: Option<TimelineInfo>,
}

/// Body types offered by the single-body and multi-body edit menus.
const KIND_CHOICES: [(BodyKind, &str); 7] = [
    (BodyKind::Planet, "planet"),
    (BodyKind::DwarfPlanet, "dwarf planet"),
    (BodyKind::BrownDwarf, "brown dwarf"),
    (BodyKind::Star, "star"),
    (BodyKind::WhiteDwarf, "white dwarf"),
    (BodyKind::NeutronStar, "neutron star"),
    (BodyKind::BlackHole, "black hole"),
];

/// A single body edit requested by the UI. Applied by `SimState::apply_actions`
/// in `main.rs`. `MassMul` is a *factor* so the same enum variant can serve
/// both "double" and "halve."
pub enum Edit {
    /// Multiply the mass by a factor.
    MassMul(f64),
    SetKind(BodyKind),
    Circularize,
    Delete,
    /// Add this many moons.
    SpawnMoon(usize),
    /// Add a ring of this many particles.
    AddRing(usize),
    /// Scale the speed relative to the parent (or primary) by a factor.
    VelMul(f64),
    /// Give the body a name (empty text clears it).
    Rename(String),
}

/// A user-triggered visitor spawned into the live system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpawnKind {
    /// A small interstellar object on an inbound hyperbolic trajectory.
    Interstellar,
    /// A gas-giant-mass rogue planet on the same kind of trajectory.
    Rogue,
}

/// Accumulated actions for one frame. `Option<T>` means "user requested T
/// this frame"; `None` means "user said nothing about T" (so the current
/// value should be preserved). `bool` means "event happened this frame."
///
/// This is deliberately a flat struct, not an enum-of-enums: the render
/// loop applies actions in order in `apply_actions`, and flatness keeps
/// the match arms simple.
/// One timeline interaction from the UI.
#[derive(Clone, Copy, Debug)]
pub enum TimelineAct {
    /// Show the recorded moment nearest this simulation time.
    Scrub(f64),
    /// Back to the live simulation.
    Live,
    Play(bool),
    /// One recorded frame back (-1) or forward (+1).
    Step(i32),
}

/// What the timeline bar needs to know, built once per frame.
#[derive(Clone, Copy, Debug)]
pub struct TimelineInfo {
    pub t_min: f64,
    pub t_max: f64,
    /// `Some` while replaying: the time being shown.
    pub t_now: Option<f64>,
    pub playing: bool,
    pub frames: usize,
    pub mb: f32,
}

#[derive(Default)]
pub struct Actions {
    pub timeline: Option<TimelineAct>,
    pub reset: bool,
    pub toggle_pause: bool,
    pub step_once: bool,
    pub speed: Option<f64>,
    pub body_count: Option<usize>,
    pub seed: Option<u128>,
    pub orbits: Option<bool>,
    pub debris_orbits: Option<bool>,
    pub zoom_mul: Option<f32>,
    pub fit: bool,
    /// New view angles `(yaw, pitch)` in radians.
    pub view_angles: Option<(f64, f64)>,
    pub select: Option<Option<u64>>,
    pub center_on: Option<[f64; 2]>,
    pub follow: Option<bool>,
    pub cycle: i32,
    pub edit: Option<Edit>,
    pub preset: Option<crate::Preset>,
    /// Number of systems requested by the "systems" slider. Applies to
    /// both presets.
    pub systems: Option<usize>,
    pub vsync: Option<bool>,
    pub trails: Option<bool>,
    pub diag_visible: Option<bool>,
    pub pause_on_event: Option<bool>,
    /// One edit applied to many bodies (ids from the body list), committed once.
    pub multi_edit: Option<(Vec<u64>, Edit)>,
    /// Save the whole state under this (clean) name.
    pub save: Option<String>,
    /// Load the save with this name.
    pub load: Option<String>,
    /// Move the camera to (x, y) and zoom to show `radius` (Gm): x, y, radius.
    pub focus: Option<[f64; 3]>,
    /// Slug of a preset from the library to load.
    pub load_preset: Option<String>,
    /// Slug of a scenario from the Generate tab to load.
    pub load_scenario: Option<String>,
    pub trail_age: Option<f64>,
    pub trail_bodies: Option<usize>,
    pub trail_non_rubble: Option<bool>,
    pub sn_kicks: Option<bool>,
    pub mass_transfer: Option<bool>,
    pub aging_mult: Option<f64>,
    /// Spawn a visitor into the live system (interstellar object or rogue).
    pub spawn: Option<SpawnKind>,
}

impl Actions {
    /// Whether applying these actions edits, steps or saves the bodies, so the
    /// physics step in flight must be finished first.
    pub fn changes_bodies(&self) -> bool {
        self.edit.is_some()
            || self.multi_edit.is_some()
            || self.step_once
            || self.save.is_some()
            || self.spawn.is_some()
            || self.load_scenario.is_some()
    }

    /// Only the actions that change how the scene is viewed, not the
    /// simulation. Used while a timeline replay is showing.
    pub fn view_only(self) -> Self {
        Self {
            toggle_pause: self.toggle_pause,
            speed: self.speed,
            orbits: self.orbits,
            debris_orbits: self.debris_orbits,
            zoom_mul: self.zoom_mul,
            fit: self.fit,
            view_angles: self.view_angles,
            select: self.select,
            center_on: self.center_on,
            follow: self.follow,
            cycle: self.cycle,
            vsync: self.vsync,
            trails: self.trails,
            diag_visible: self.diag_visible,
            focus: self.focus,
            trail_age: self.trail_age,
            trail_bodies: self.trail_bodies,
            trail_non_rubble: self.trail_non_rubble,
            ..Self::default()
        }
    }
}

// ---------------------------------------------------------------------------
// Styling
// ---------------------------------------------------------------------------

// Colours come from `config/ui.json` through `theme()`.

/// Apply the app's look to the egui context. Called once at startup.
/// Overriding `Visuals::dark()` (rather than building from scratch) means
/// most widgets keep sensible defaults; only the ones we care about are
/// touched.
pub fn setup_style(ctx: &egui::Context) {
    // Fonts first.
    install_fonts(ctx);

    let t = theme();
    let mut v = egui::Visuals::dark();
    v.panel_fill = t.colors.panel_fill();
    v.window_fill = t.colors.window_fill();
    v.window_stroke = Stroke::new(1.0_f32, Color32::from_gray(48));
    v.window_corner_radius = egui::CornerRadius::same(t.spacing.window_rounding as u8);
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, Color32::from_gray(40));
    v.selection.bg_fill = t.colors.selection_bg();
    v.override_text_color = Some(t.colors.text());
    ctx.set_visuals(v);

    let mut style = (*ctx.global_style()).clone();
    // Tighter spacing than egui's default: the dock is dense, and the
    // default 8×4 px item spacing makes it 20 % taller for no benefit.
    style.spacing.item_spacing = egui::vec2(t.spacing.item_spacing[0], t.spacing.item_spacing[1]);
    style.spacing.button_padding =
        egui::vec2(t.spacing.button_padding[0], t.spacing.button_padding[1]);
    use egui::{FontFamily, FontId, TextStyle};
    style.text_styles = [
        (
            TextStyle::Body,
            FontId::new(t.fonts.body_size, FontFamily::Proportional),
        ),
        (
            TextStyle::Button,
            FontId::new(t.fonts.body_size, FontFamily::Proportional),
        ),
        (
            TextStyle::Small,
            FontId::new(t.fonts.small_size, FontFamily::Proportional),
        ),
        (
            TextStyle::Heading,
            FontId::new(t.fonts.heading_size, FontFamily::Proportional),
        ),
        (
            TextStyle::Monospace,
            FontId::new(t.fonts.mono_size, FontFamily::Monospace),
        ),
    ]
    .into();
    // Hover tooltips (the "i" explanations) appear after a one second pause.
    style.interaction.tooltip_delay = 1.0;
    // Thin scroll bars that float over the content instead of taking a column.
    // Reserve a gutter for the bar so it never covers the numbers beside it.
    style.spacing.scroll = egui::style::ScrollStyle::floating();
    style.spacing.scroll.floating_allocated_width = style.spacing.scroll.bar_width + 4.0;
    ctx.set_global_style(style);
}
fn panel_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(theme().colors.panel_fill())
        .inner_margin(egui::Margin::same(theme().spacing.panel_margin as i8))
        .stroke(Stroke::new(1.0_f32, Color32::from_gray(40)))
}

/// Key-value row in an `egui::Grid`. Assumes a 2-column grid. The caller
/// must call `ui.end_row()` after the pair — that's why this takes `ui`
/// and not a grid handle.
fn kv(ui: &mut egui::Ui, k: &str, v: impl Into<String>) {
    key_cell(ui, k);
    value_cell(ui, v.into(), None);
    ui.end_row();
}

/// Same as `kv` but colors the value. Used for pass/fail (green/red/orange).
fn kv_color(ui: &mut egui::Ui, k: &str, v: impl Into<String>, c: Color32) {
    key_cell(ui, k);
    value_cell(ui, v.into(), Some(c));
    ui.end_row();
}

/// Sub-row indented under a header or primary row. Same grid layout as
/// `kv`; the two leading spaces indent the label visually and are
/// trimmed for the `info_text` lookup.
fn sub_kv(ui: &mut egui::Ui, k: &str, v: impl Into<String>) {
    key_cell(ui, &format!("  {}", k));
    value_cell(ui, v.into(), None);
    ui.end_row();
}

/// Value cell. Long text wraps so it cannot widen the dock.
fn value_cell(ui: &mut egui::Ui, v: String, c: Option<Color32>) {
    let mut t = RichText::new(&v).monospace();
    if let Some(c) = c {
        t = t.color(c);
    }
    if v.chars().count() > 18 {
        ui.scope(|ui| {
            ui.set_max_width(ui.available_width());
            ui.add(egui::Label::new(t).wrap_mode(egui::TextWrapMode::Wrap));
        });
    } else {
        // Right-align the text so it pushes against the right edge of the column
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(t);
        });
    }
}

/// Draw the circled "i" for `k` if `info_text(k)` has an entry, with
/// hover/click behaviour. Does nothing otherwise. Shared by `key_cell`
/// and `heading_row` so both styles get the tooltip.
fn info_icon(ui: &mut egui::Ui, k: &str) {
    let Some(text) = info_text(k) else {
        return;
    };
    // Salted by the widget position, so rows that share a label (for
    // example "white dwarfs" in two sections) keep separate open state.
    let id = ui.auto_id_with(("stat_info", k.trim()));
    let open = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(false);
    let (rect, mut r) = ui.allocate_exact_size(egui::vec2(13.0, 13.0), egui::Sense::click());
    if r.clicked() {
        ui.data_mut(|d| d.insert_temp(id, !open));
    }
    let col = if open || r.hovered() {
        theme().colors.accent()
    } else {
        theme().colors.dim()
    };
    ui.painter()
        .circle_stroke(rect.center(), 5.5, Stroke::new(1.0_f32, col));
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        "i",
        FontId::proportional(9.0),
        col,
    );
    if !open {
        r = r.on_hover_ui(|ui| {
            ui.set_max_width(240.0);
            ui.label(RichText::new(text).small());
        });
    }
    if open {
        let area = egui::Area::new(id.with("box"))
            .order(egui::Order::Foreground)
            .fixed_pos(r.rect.left_bottom() + egui::vec2(0.0, 4.0))
            .show(ui.ctx(), |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.set_max_width(240.0);
                    ui.label(RichText::new(text).small());
                });
            });
        let outside = ui.input(|i| i.pointer.any_pressed())
            && !area.response.contains_pointer()
            && !r.contains_pointer();
        if outside {
            ui.data_mut(|d| d.insert_temp(id, false));
        }
    }
}

/// Label cell of a key-value row. Rows that have an explanation get a
/// circled "i": hover for a second, or click, to see a small box.
fn key_cell(ui: &mut egui::Ui, k: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(k).color(theme().colors.dim()));
        info_icon(ui, k);
    });
}

/// Plain-language explanation of each statistic, keyed by its row label.
fn info_text(k: &str) -> Option<&'static str> {
    Some(match k.trim() {
        // ---- System ----
        "elapsed" => "Simulated time since this system was created.",
        "seed" => {
            "Base62 code that rebuilds this exact random system. Type it into the seed box and press Generate to get it again."
        }
        "systems" => "Number of separate planetary systems, times the target body count of each.",
        "loaded" => "Name of the library preset that is loaded.",
        "bodies" => {
            "Live number of bodies, with a breakdown: stars (★), brown dwarfs (☾), white dwarfs (✦), neutron stars (✹), black holes (●), planets, moons, comets and debris."
        }
        "total mass" => "Sum of the masses of every body.",
        "phase mix" => {
            "How many stars are on the main sequence or are giants, and how many remnants exist (white dwarfs, neutron stars, black holes)."
        }
        "mass split" => {
            "Share of the total mass held by stars and remnants, by planets, and by debris."
        }
        // ---- Population ----
        "primary" => {
            "The most massive star-like body. Most distances and orbits are measured from it."
        }
        "heaviest planet" => "The most massive planet that was spawned with the system.",
        "farthest bound" => {
            "The body farthest from the primary that is still gravitationally bound to it."
        }
        "on escape orbits" => {
            "Bodies moving fast enough to leave the primary for good (kinetic energy above the gravitational pull)."
        }
        "in habitable zone" => {
            "Planets inside the habitable zone (Kopparapu limits, which depend on the star's colour; about 0.36 to 1.1 times Earth's sunlight for a Sun-like star). This ignores atmosphere, so it is a rough guide."
        }
        "oldest star" => "Age of the oldest star, in billions of years.",
        "planet eccentricity" => {
            "Eccentricity is how stretched an orbit is: 0 is a circle, close to 1 is a long thin ellipse. Shows the mean and maximum over planets."
        }
        // ---- Events ----
        "merges" => "Collisions slow enough that two bodies joined into one.",
        "impacts" => "Fast collisions that threw out debris.",
        "torn apart" => {
            "Bodies broken up by tides after passing inside the Roche limit of a heavier body."
        }
        "escaped" => "Bodies that left the system and were removed.",
        // ---- Conservation ----
        "integrator drift" => {
            "How much the total energy has changed because of numerical error in the solver, as a percent of the starting energy. Near 0 is good; above 1 % means the integration is struggling."
        }
        "heat / escapes" => {
            "Energy removed or added by physical events (mergers, break-ups, escapes) as a percent. This is real loss, not solver error."
        }
        "ang. momentum" => {
            "Total angular momentum (how much the whole system spins around). It should stay nearly constant when nothing leaves."
        }
        "kinetic energy" => {
            "Total energy of motion, half of mass times speed squared, summed over all bodies. In simulation units."
        }
        "barycentre offset" => "Distance of the system's centre of mass from the origin.",
        "barycentre speed" => {
            "Speed of the centre of mass. It should be near zero unless a body was kicked or left."
        }
        // ---- Solver ----
        "gravity" => {
            "Method used to compute gravity: direct pair sums (exact), the same in parallel, or the Barnes-Hut tree (approximate, fast for many bodies; theta sets the accuracy)."
        }
        "base step" => "Length of one basic time step, in simulated hours.",
        "integrator" => {
            "Numerical method that advances the bodies: Yoshida 4th order for small calm systems, block leapfrog with variable steps otherwise."
        }
        "fine ticks / step" => {
            "Close encounters make the solver cut the step into smaller pieces. This is how many pieces were used, and the rung is the depth of subdivision."
        }
        "steps/s" => "How many base steps the simulation runs per real second.",
        "zoom" => "Screen pixels per gigametre (1 Gm = a million km).",
        // ---- Physical ----
        "mass" => "How much matter the body contains.",
        "vs Earth" => "Mass divided by the mass of Earth.",
        "horizon radius" => {
            "Radius of the event horizon, the point of no return around a black hole."
        }
        "capture radius" => "How close another body must come to be swallowed.",
        "escape speed" => {
            "Speed needed to leave the body's surface and never fall back. For a black hole it is the speed of light."
        }
        "radius" => "Distance from the centre to the surface.",
        "bulk density" | "density" => {
            "Mass divided by volume, in grams per cubic centimetre. Water is 1, rock about 3 to 5, iron about 8."
        }
        "surface gravity" => "Strength of gravity at the surface, in multiples of Earth's.",
        "obliquity" => {
            "Tilt of the body's spin axis away from its orbital plane: Earth is 23.44°, Uranus 97.77° (on its side)."
        }
        "spin axis" => {
            "Direction of the body's rotation axis in the simulation frame (a unit vector)."
        }
        "composition" => {
            "Illustrative split of the planet's mass into iron and silicate, inferred from its bulk density and class."
        }
        "envelope" | "ice" => {
            "Volatile share of the planet: hydrogen/helium for a gas giant, water ice for an icy world."
        }
        "core radius" => {
            "Approximate iron-core radius as a fraction of the planet's radius, from the iron mass fraction."
        }
        // ---- Stellar ----
        "luminosity" => "Energy output in units of the Sun's (L☉).",
        "temperature" => "Surface temperature in kelvin.",
        "age" | "cooling age" => {
            "Age of the star in billions of years. For a remnant it is the time since it cooled."
        }
        "initial mass" => "Mass at birth, before the star lost material.",
        "mass lost" => "Share of the birth mass lost through stellar winds and evolution.",
        "phase" => {
            "Stage of the star's life: main sequence, subgiant, red giant, asymptotic giant, red supergiant or Wolf–Rayet."
        }
        "time to remnant" => "Time left until the star ends its life and leaves a remnant.",
        "will become" => {
            "The remnant it will leave, with its mass: white dwarf, neutron star or black hole."
        }
        "stage" => "This body is a stellar remnant and no longer evolves as a star.",
        "habitable zone" => {
            "Range of distances, in AU, where a planet could have liquid water on the surface."
        }
        // ---- Climate ----
        "stellar flux" => {
            "Starlight received, as a multiple of what Earth gets from the Sun (S⊕). Summed over every luminous body."
        }
        "equilibrium temp" => {
            "Temperature a bare rock would settle to from starlight alone, without a greenhouse effect. Real surfaces are usually warmer."
        }
        "rotation" => {
            "How fast the body spins. A planet whose day equals its year always shows one face to its star (tidally locked)."
        }
        "tidal heating" => {
            "Heat from flexing as the body is squeezed along an eccentric orbit (Io is the Solar System's example). Earth's internal heat is about 0.09 W/m²."
        }
        "zone" => {
            "Whether the flux is too hot, in the habitable range (star-colour dependent, ~0.36 to 1.1 S⊕ for the Sun), or too cold."
        }
        // ---- Orbit ----
        "orbits" => "The body this one is gravitationally bound to (its parent).",
        "distance" => "Current distance to the parent.",
        "speed" => "Speed relative to the parent.",
        "direction" => {
            "Whether it goes around its parent counter-clockwise or clockwise as seen on screen."
        }
        "speed / circular" => {
            "Current speed divided by the speed of a circular orbit at this distance. 1 is circular, above 1 is faster, and about 1.41 or more means escape."
        }
        "specific ang. mom." => {
            "Angular momentum per unit mass about the parent. It sets the shape and size of the orbit."
        }
        "mass / parent" => "Mass of this body divided by the mass of its parent.",
        "semi-major axis" => "Half the longest width of the orbit ellipse: the average orbit size.",
        "eccentricity" => {
            "How stretched the orbit is: 0 is a circle, close to 1 is a long thin ellipse."
        }
        "period" => "Time for one full orbit.",
        "periapsis" => "Closest distance to the parent on the orbit.",
        "apoapsis" => "Farthest distance from the parent on the orbit.",
        "warning" => {
            "Shown when the orbit will pass through the parent's surface, so a collision is coming."
        }
        "state" => {
            "Shown when the orbit is unbound: the body is on an escape path and will not return."
        }
        "Hill sphere of parent" => {
            "Region around the parent where its gravity beats that of the star. A moon must stay inside it to remain bound."
        }
        "Hill radius" => {
            "Radius of the region around this planet where its own gravity wins over the star's. Moons must orbit inside it."
        }
        "Roche limit" => {
            "Distance inside which tides from the parent are stronger than the body's own gravity and tear it apart. Orange when within 1.5 times the limit."
        }
        // ---- State ----
        "position" => "Coordinates in the simulation frame.",
        "speed (frame)" => "Speed in the simulation's own frame, not relative to the parent.",
        "momentum" => "Mass times speed.",
        "spin ang. momentum" => "Angular momentum of the body's own rotation.",
        "distance from primary" => "Distance to the most massive star-like body.",
        "mass rank" => "Position in the list of all bodies sorted by mass (1 is the heaviest).",
        "fragment immunity" => {
            "Time left of the birth-step grace period of a fresh fragment, which cannot re-impact the body it was born from."
        }
        "origin" => {
            "How the body came to exist: comet, belt body, debris from an impact, interstellar visitor or rogue planet."
        }
        // ---- Diagnostics ----
        "energy drift" => {
            "Change of total energy because of solver error, in percent of the start value."
        }
        "energy dissipated" => {
            "Energy removed or added by mergers, break-ups and escapes, in percent."
        }
        "ang. momentum change" => {
            "Change of total angular momentum since the baseline, in percent."
        }
        "steps / s" => "Base simulation steps per real second.",
        "fine steps" => {
            "Number of small sub-steps used in the last step. More means a close encounter."
        }
        "events logged" => "Number of entries in the event log.",
        // ---- Stats sub-rows: body counts ----
        "stars" => "Hydrogen-burning stars (giants are counted here too).",
        "brown dwarfs" => "Objects below the hydrogen-burning limit (~0.08 M☉).",
        "white dwarfs" => "Cooling white-dwarf remnants of low- and intermediate-mass stars.",
        "neutron stars" => "Neutron-star remnants of core-collapse supernovae.",
        "black holes" => "Stellar-mass black holes.",
        "planets" => "Full-sized planets orbiting the primary.",
        "dwarf planets" => {
            "Dwarf planets (Pluto-like: massive enough to be round, not to clear their neighbourhood)."
        }
        "moons" => "Moons orbiting planets and dwarf planets.",
        "comets" => "Comets (origin = Comet), reported separately from planets.",
        "interstellar" => "Interstellar objects currently passing through the system.",
        "rogues" => "Rogue planets currently passing through the system.",
        "debris" => "Belt tracers, rubble (impact and tidal fragments), and background debris.",
        // ---- Stats sub-rows: phase mix ----
        "main sequence" => "Stars burning hydrogen on the main sequence.",
        "giants" => {
            "Stars in a late phase: red giant, asymptotic giant, red supergiant or Wolf–Rayet."
        }
        // ---- Stats sub-rows: mass split ----
        "by stars" => "Fraction of total mass held by stars and remnants.",
        "by planets" => "Fraction of total mass held by planets and dwarf planets.",
        "by debris" => "Fraction of total mass held by belts, rubble, comets, and other debris.",
        // ---- Stats sub-rows: farthest bound ----
        "body" => "Index and type of the farthest bound body.",
        "from primary" => "Current distance from the primary star.",
        // ---- Stats sub-rows: planet eccentricity ----
        "mean" => "Mean eccentricity across all planets.",
        "max" => "Maximum eccentricity among all planets.",
        "sampled" => "Number of planets sampled.",
        _ => return None,
    })
}

/// Section divider in the stats grid: strong, colored, spans one cell.
/// The empty second cell is filled with `ui.label("")` so the grid layout
/// doesn't collapse to a single column for the header row.
fn heading_row(ui: &mut egui::Ui, text: &str) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(text)
                .family(medium())
                .color(theme().colors.accent()),
        );
        info_icon(ui, text);
    });
    ui.label("");
    ui.end_row();
}
// ---------------------------------------------------------------------------
// Main entry
// ---------------------------------------------------------------------------

/// Draw everything for one frame and return the accumulated actions.
///
/// Order matters: the panels are added first — each claims space from `root`
/// in turn — and the canvas overlays are painted afterwards into the rect they
/// leave over. `Context::content_rect()` cannot be used as that rect: egui
/// only subtracts OS notches from it, never panels, so a scale bar pinned to
/// its bottom edge ends up *underneath* the timeline.
pub fn draw(
    root: &mut egui::Ui,
    ui_state: &mut UiState,
    view: &ViewInfo,
    b: &Bodies,
    positions: Option<&crate::present::RenderPositions<'_>>,
) -> Actions {
    let ctx = &root.ctx().clone();
    let mut act = Actions::default();

    // Stats are O(n²) for moons — recompute only every 250 ms, not every
    // frame. This is the main reason `stats` is a cached snapshot rather
    // than a live query.
    if ui_state.stats_time.elapsed() > Duration::from_millis(250) {
        ui_state.stats = compute_stats(b);
        ui_state.stats_time = Instant::now();
    }

    if view.systems > 1 {
        if ui_state.systems_time.elapsed() > Duration::from_millis(1000)
            || ui_state.systems.is_empty()
        {
            refresh_systems(ui_state, b);
            ui_state.systems_time = Instant::now();
        }
    } else if !ui_state.systems.is_empty() || ui_state.system_filter.is_some() {
        ui_state.systems.clear();
        ui_state.system_filter = None;
    }

    // Panels first: they claim space from `root`, and the overlays are then
    // painted into what is left over (see `overlay_rect`).
    let screen = ctx.content_rect();
    let status_rect = status_bar(root, ui_state, view, b);
    let timeline_rect = timeline_bar(root, ui_state, view, &mut act);
    save_toast(ctx, ui_state);
    let dock_rect = if ui_state.show_dock {
        Some(dock(root, ui_state, view, b, &mut act))
    } else {
        None
    };
    draw_overlays(
        ctx,
        overlay_rect(screen, status_rect, timeline_rect, dock_rect),
        ui_state,
        view,
        b,
        positions,
    );
    if ui_state.diag.visible {
        diag_window(ctx, ui_state, view, b, &mut act);
    }
    let replaying = view.timeline.as_ref().is_some_and(|t| t.t_now.is_some());
    ui_state.elem.track(b, view.selected, replaying);
    if ui_state.elem.visible {
        elements_window(ctx, ui_state, view, b);
    }
    ui_state.light.track(b, view.selected, replaying);
    if ui_state.light.visible {
        light_curve_window(ctx, ui_state, view, b);
    }
    // Selection window only shows if the selected body still exists. This
    // is the "the selection body merged away last frame" case: `view.selected`
    // is Some(id) but `b.index_of_id(id)` is None. Clear via the `if let`
    // falling through, which is why the check lives here and not in
    // `main.rs`'s cleanup.
    if let Some(id) = view.selected
        && let Some(i) = b.index_of_id(id)
    {
        selection_window(ctx, ui_state, view, b, i, &mut act);
    }
    if ui_state.show_list {
        list_window(ctx, ui_state, view, b, &mut act);
    }
    if ui_state.show_systems {
        systems_window(ctx, ui_state, &mut act);
    }
    if ui_state.show_events {
        events_window(ctx, ui_state, b, &mut act);
    }
    if ui_state.show_stability {
        stability_window(ctx, ui_state, view, b);
    }
    if ui_state.show_saves {
        saves_window(ctx, ui_state, &mut act);
    }
    if ui_state.show_help {
        help_window(ctx, ui_state);
    }
    act
}

// ---------------------------------------------------------------------------
// Overlays drawn on the canvas
// ---------------------------------------------------------------------------

/// Distance from the canvas edges to the scale bar, in points. Large enough
/// that the end ticks and the label's backing do not touch the panel borders.
const SCALE_BAR_INSET: f32 = 16.0;

/// Narrowest useful timeline slider, in points. Below this the slider is only
/// a few pixels per frame, so the timeline drops it rather than showing a stub.
const MIN_TIMELINE_SLIDER_W: f32 = 120.0;

/// Width of `text` in `font`, in points. Used to reserve space for the widgets
/// that close a row (see `timeline_bar`): egui has no cheaper way to ask "how
/// wide would this label be" without adding it to the layout.
fn text_width(ui: &egui::Ui, text: &str, font: egui::FontId) -> f32 {
    ui.painter()
        .layout_no_wrap(text.to_owned(), font, Color32::WHITE)
        .size()
        .x
}

/// Convert world → screen **points** (not pixels). egui works in points
/// (logical pixels), so the result is divided by `ppp`. The `viewport_px`
/// field name is a bit of a misnomer — it's pixels, but we're converting
/// to points here.
fn world_to_screen(view: &ViewInfo, x: f64, y: f64, z: f64) -> egui::Pos2 {
    let v = View3::new(view.cam, view.yaw, view.pitch, view.zoom as f64);
    let p = v.to_screen([x, y, z], view.viewport_px);
    egui::pos2(p[0] as f32 / view.ppp, p[1] as f32 / view.ppp)
}

/// Snap a length to a "nice" value (1, 2, 5 × 10^k) for the scale bar.
/// This is the standard "human-readable number line" algorithm: take the
/// floor of the decade, then pick the closest of {1, 2, 5, 10} × decade.
fn nice_length(target: f64) -> f64 {
    let p = 10f64.powf(target.log10().floor());
    let f = target / p;
    let n = if f < 1.5 {
        1.0
    } else if f < 3.5 {
        2.0
    } else if f < 7.5 {
        5.0
    } else {
        10.0
    };
    n * p
}

/// World-space position to draw body `i` at. For the followed body this
/// returns the smoothed position from `ViewInfo::follow_smooth`; for
/// everything else it returns the raw physics position.
#[inline]
fn drawn_pos(
    view: &ViewInfo,
    b: &Bodies,
    i: usize,
    positions: Option<&crate::present::RenderPositions<'_>>,
) -> (f64, f64, f64) {
    // The renderer draws from the presentation overlay whenever it is active;
    // every other on-screen position (labels, selection ring, spin axes) must
    // read the same source or it lags the scene by up to a whole step.
    if let Some(p) = positions {
        let v = p.get(i);
        return (v[0], v[1], v[2]);
    }
    if let Some((id, pos)) = view.follow_smooth
        && b.id[i] == id
    {
        return (pos[0], pos[1], pos[2]);
    }
    (b.x[i], b.y[i], b.z[i])
}

/// The rect of the viewport the 3D scene is actually visible through: the
/// viewport minus the panels that are open.
///
/// `Context::content_rect()` is only the viewport minus OS notches, so it
/// happily overlaps the dock and the timeline; anything drawn against it (the
/// scale bar, the label culling) ends up under a panel. `timeline` and `dock`
/// are `None` when those panels are hidden or absent.
///
/// The result is clamped to be non-negative: a window dragged smaller than the
/// chrome leaves a degenerate rect, not an inverted one.
fn overlay_rect(
    screen: egui::Rect,
    status: egui::Rect,
    timeline: Option<egui::Rect>,
    dock: Option<egui::Rect>,
) -> egui::Rect {
    let mut r = screen;
    r.min.y = r.min.y.max(status.max.y);
    if let Some(t) = timeline {
        r.max.y = r.max.y.min(t.min.y);
    }
    if let Some(d) = dock {
        r.min.x = r.min.x.max(d.max.x);
    }
    r.max = egui::pos2(r.max.x.max(r.min.x), r.max.y.max(r.min.y));
    r
}

/// Draw the selection ring, labels, and scale bar. All three are drawn on
/// the `background` layer so they appear under egui's own layers (the dock,
/// the status bar) but over the wgpu scene. `screen` is the canvas rect from
/// `overlay_rect`, not the viewport.
fn draw_overlays(
    ctx: &egui::Context,
    screen: egui::Rect,
    st: &UiState,
    view: &ViewInfo,
    b: &Bodies,
    positions: Option<&crate::present::RenderPositions<'_>>,
) {
    if !screen.is_positive() {
        return;
    }
    let painter = ctx.layer_painter(egui::LayerId::background());

    // Selection ring.
    if let Some(id) = view.selected
        && let Some(i) = b.index_of_id(id)
    {
        let (bx, by, bz) = drawn_pos(view, b, i, positions);
        let c = world_to_screen(view, bx, by, bz);
        // Use the same displayed radius the sphere pipeline uses: the
        // interpolated radius, floored at the renderer's per-kind minimum in
        // screen pixels. Scaling the raw physical radius here made the ring
        // detach from a small planet (which is drawn at the floor) and drift
        // as the zoom changed.
        let r_world = positions.map_or(b.r[i], |p| p.radius(i));
        let body_px = crate::render::displayed_screen_radius(
            b.kind[i],
            b.origin[i],
            r_world,
            view.zoom as f64,
        );
        // Ring is 5 points outside the drawn body.
        let r = body_px as f32 / view.ppp + 5.0;
        painter.circle_stroke(c, r, Stroke::new(1.5_f32, theme().colors.accent()));
        let label = b.name[i].clone().unwrap_or_else(|| format!("#{}", b.id[i]));
        painter.text(
            c + egui::vec2(r + 4.0, -r),
            Align2::LEFT_BOTTOM,
            format!("{} {}", label, ph::class_name(b, i)),
            FontId::monospace(11.0),
            theme().colors.accent(),
        );
    }

    // Spin axis of the selected body: a short world-space arrow projected
    // onto the canvas. Drawn here rather than in the renderer so it does not
    // need another instance layout or pipeline.
    if st.show_spin_axes
        && let Some(id) = view.selected
        && let Some(i) = b.index_of_id(id)
        && let Some(axis) = ph::body_spin_axis(b, i)
    {
        let (bx, by, bz) = drawn_pos(view, b, i, positions);
        let len = (b.r[i] * 4.0).max(12.0 * view.ppp as f64 / view.zoom.max(1e-6) as f64);
        let tip = [bx + axis[0] * len, by + axis[1] * len, bz + axis[2] * len];
        let c = world_to_screen(view, bx, by, bz);
        let t = world_to_screen(view, tip[0], tip[1], tip[2]);
        if (t - c).length() > 2.0 {
            painter.line_segment([c, t], Stroke::new(1.5_f32, theme().colors.accent()));
            painter.circle_filled(t, 2.0, theme().colors.accent());
        }
    }

    // Labels.
    // Gated on `b.len() <= 5000` because every label is a text shaping +
    // glyph layout call, and 5000 is roughly where that starts to be the
    // dominant cost in a frame.
    if st.show_labels && b.len() <= 5000 {
        for i in 0..b.len() {
            if !matches!(b.origin[i], BodyOrigin::Spawned | BodyOrigin::MoonEmbryo) {
                continue;
            }
            let (bx, by, bz) = drawn_pos(view, b, i, positions);
            let c = world_to_screen(view, bx, by, bz);
            // Cull off-screen labels — `painter.text` still does layout
            // work even for off-screen glyphs on some backends.
            if !screen.contains(c) {
                continue;
            }
            let r_world = positions.map_or(b.r[i], |p| p.radius(i));
            let body_pt = crate::render::displayed_screen_radius(
                b.kind[i],
                b.origin[i],
                r_world,
                view.zoom as f64,
            ) as f32
                / view.ppp;
            let text = b.name[i].clone().unwrap_or_else(|| format!("#{}", b.id[i]));
            // One layout, two paints: a 1-point dark shadow under the (dim,
            // 9-point) text is what keeps it readable over a bright star or a
            // trail, and laying the galley out twice would double the cost.
            let galley = painter.layout_no_wrap(
                text,
                FontId::monospace(9.0),
                Color32::from_white_alpha(130),
            );
            let anchor = c + egui::vec2(body_pt.max(2.0) + 3.0, 0.0);
            let top_left = anchor - egui::vec2(0.0, galley.size().y * 0.5);
            painter.galley(
                top_left + egui::vec2(1.0, 1.0),
                galley.clone(),
                Color32::from_black_alpha(170),
            );
            painter.galley(top_left, galley, Color32::from_white_alpha(150));
        }
    }

    // Scale bar, in the bottom-left corner of the canvas.
    // Target screen length is 110 points; convert to world units at the
    // current zoom, snap to a nice number, then convert back to points.
    // `nice_length` rounds to the nearest 1/2/5 × 10^k, so the drawn
    // length can overshoot 110 points (up to ~157); that's fine for a
    // decorative bar but not a strict bound. It is capped to the canvas so
    // the end cap never runs off the edge of the view.
    let target_px = 110.0 * view.ppp as f64;
    let len_gm = nice_length(target_px / view.zoom as f64);
    let len_px = ((len_gm * view.zoom as f64) as f32 / view.ppp)
        .min(screen.width() - 2.0 * SCALE_BAR_INSET)
        .max(1.0);
    let x0 = screen.left() + SCALE_BAR_INSET;
    let x1 = x0 + len_px;
    let y = screen.bottom() - SCALE_BAR_INSET;
    let cx = (x0 + x1) * 0.5;
    let col = Color32::from_white_alpha(190);
    // Laid out first: the label's height decides the top of the backing.
    let galley = painter.layout_no_wrap(fmt_len(len_gm, st.units_si), FontId::monospace(11.0), col);
    let (tw, th) = (galley.size().x, galley.size().y);
    // A dark backing keeps the bar readable over a bright star.
    painter.rect_filled(
        egui::Rect::from_min_max(
            egui::pos2(x0.min(cx - tw * 0.5) - 6.0, y - 6.0 - th - 4.0),
            egui::pos2(x1.max(cx + tw * 0.5) + 6.0, y + 6.0),
        ),
        4.0,
        Color32::from_black_alpha(110),
    );
    painter.line_segment(
        [egui::pos2(x0, y), egui::pos2(x1, y)],
        Stroke::new(1.5_f32, col),
    );
    // End caps: 4-point vertical ticks at each end.
    for x in [x0, x1] {
        painter.line_segment(
            [egui::pos2(x, y - 4.0), egui::pos2(x, y + 4.0)],
            Stroke::new(1.5_f32, col),
        );
    }
    painter.galley(egui::pos2(cx - tw * 0.5, y - 5.0 - th), galley, col);
}

// ---------------------------------------------------------------------------
// Status bar
// ---------------------------------------------------------------------------

/// Top-of-window status strip: running state, speed, time, body count, fps,
/// warnings, and a hint about the help key. Returns the strip's rect so the
/// canvas overlays can avoid it.
fn status_bar(root: &mut egui::Ui, st: &mut UiState, view: &ViewInfo, b: &Bodies) -> egui::Rect {
    let ctx = &root.ctx().clone();
    let _ = ctx;
    egui::Panel::top("status")
        .frame(panel_frame().inner_margin(egui::Margin::symmetric(10, 4)))
        .show(root, |ui| {
            ui.horizontal(|ui| {
                // Facts are separated by space, not by rules: six separators in
                // a 20-point strip read as a comb and cost more width than the
                // numbers between them.
                let gap = 9.0;
                // If the dock is hidden, surface a way to bring it back. The
                // button label is "☰ panel" to match the hamburger menu
                // idiom; the tooltip shows the keyboard shortcut.
                if !st.show_dock {
                    if ui
                        .small_button("☰ panel")
                        .on_hover_text("show the control panel (`)")
                        .clicked()
                    {
                        st.show_dock = true;
                    }
                    ui.add_space(gap);
                }
                let (txt, col) = if view.paused {
                    ("■ paused", theme().colors.warn())
                } else {
                    ("▶ running", theme().colors.good())
                };
                ui.label(RichText::new(txt).color(col).strong());
                ui.add_space(gap);
                ui.label(RichText::new(format!("{:.2}×", view.speed)).monospace());
                ui.add_space(gap);
                ui.label(
                    RichText::new(format!("t = {}", fmt_time(b.time, st.units_si))).monospace(),
                );
                ui.add_space(gap);
                let count_txt = if view.systems > 1 {
                    format!("{} bodies ({} systems)", view.total_bodies, view.systems)
                } else {
                    format!("{} bodies", view.total_bodies)
                };
                ui.label(RichText::new(count_txt).monospace());
                ui.add_space(gap);
                // fps alone hides a bogged-down simulation (a paused or slow
                // physics thread still renders at the display rate), so the
                // step rate sits next to it.
                ui.label(
                    RichText::new(format!("{:.0} fps", view.fps))
                        .monospace()
                        .color(theme().colors.dim()),
                );
                ui.add_space(gap);
                ui.label(
                    RichText::new(format!("{:.0} steps/s", view.steps_per_sec))
                        .monospace()
                        .color(theme().colors.dim()),
                )
                .on_hover_text(
                    "physics steps per second; this is what drops when the simulation gets heavy",
                );
                // Right-aligned "? help" so the top-right corner is a
                // consistent affordance regardless of what's left-aligned.
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button("? help")
                        .on_hover_text("keyboard shortcuts (H)")
                        .clicked()
                    {
                        st.show_help = !st.show_help;
                    }
                });
            });
        })
        .response
        .rect
}

// ---------------------------------------------------------------------------
// Timeline
// ---------------------------------------------------------------------------

/// Simulation time as a readable span ("37 d", "4.2 yr", "1.3 Myr").
fn format_sim_time(t: f64) -> String {
    let days = t * crate::physics::time_unit_s() / 86_400.0;
    let yr = days / 365.25;
    let a = yr.abs();
    if a < 1.0 {
        format!("{:.0} d", days)
    } else if a < 1_000.0 {
        format!("{yr:.1} yr")
    } else if a < 1.0e6 {
        format!("{:.1} kyr", yr / 1e3)
    } else {
        format!("{:.2} Myr", yr / 1e6)
    }
}

/// Bottom bar: scrub back through recorded history. Replays are view-only;
/// "Live" returns to the running simulation. Returns the bar's rect, or
/// `None` when there is no history to scrub or the bar is hidden.
///
/// The button glyphs are deliberately `◀ ▶ ‖` (U+25C0, U+25B6, U+2016) and
/// not the media controls `⏮ ⏸ ⏭`: egui is built without its bundled fonts
/// (`epaint_default_fonts` is not in `Cargo.lock`), and those three are in
/// none of the five embedded faces, so they drew as blank boxes. The
/// coverage test in `theme.rs` keeps this from happening again.
fn timeline_bar(
    root: &mut egui::Ui,
    st: &mut UiState,
    view: &ViewInfo,
    act: &mut Actions,
) -> Option<egui::Rect> {
    let tl = view.timeline?;
    if !st.show_timeline {
        return None;
    }
    let live = tl.t_now.is_none();
    let shown = egui::Panel::bottom("timeline")
        .frame(panel_frame().inner_margin(egui::Margin::symmetric(10, 4)))
        .show(root, |ui| {
            ui.horizontal(|ui| {
                if ui
                    .small_button("◀◀")
                    .on_hover_text("previous frame")
                    .clicked()
                {
                    act.timeline = Some(TimelineAct::Step(-1));
                }
                let play = if tl.playing { "‖" } else { "▶" };
                if ui
                    .add_enabled(!live, egui::Button::new(play).small())
                    .on_hover_text("play / pause the replay")
                    .clicked()
                {
                    act.timeline = Some(TimelineAct::Play(!tl.playing));
                }
                if ui.small_button("▶▶").on_hover_text("next frame").clicked() {
                    act.timeline = Some(TimelineAct::Step(1));
                }
                let now = tl.t_now.unwrap_or(tl.t_max);
                let label = if live {
                    format!("live  t = {}", format_sim_time(tl.t_max))
                } else {
                    format!(
                        "replay  t = {}  ({} ago)",
                        format_sim_time(now),
                        format_sim_time(tl.t_max - now)
                    )
                };
                // Reserve exactly what the trailing widgets need, measured in
                // the fonts they are drawn with: a hard-coded reserve overflows
                // the row as soon as the replay label grows (the old 330 points
                // did, pushing whatever came last off the right edge) and wastes
                // row space on a wide window.
                let reserve =
                    text_width(ui, &label, egui::TextStyle::Monospace.resolve(ui.style()))
                        + text_width(ui, "● Live", egui::TextStyle::Body.resolve(ui.style()))
                        + 2.0 * ui.spacing().button_padding.x
                        + 4.0 * ui.spacing().item_spacing.x;
                let w = ui.available_width() - reserve;
                // Below this the slider is a stub that scrubs by whole frames,
                // so drop it and leave the label to describe the replay.
                if w >= MIN_TIMELINE_SLIDER_W {
                    if tl.t_max - tl.t_min > 1e-9 {
                        let mut t = now;
                        ui.spacing_mut().slider_width = w;
                        let r = ui.add(
                            egui::Slider::new(&mut t, tl.t_min..=tl.t_max)
                                .show_value(false)
                                .trailing_fill(true),
                        );
                        if r.changed() {
                            act.timeline = Some(TimelineAct::Scrub(t));
                        }
                    } else {
                        ui.add_space(w);
                    }
                }
                ui.label(RichText::new(label).monospace())
                    .on_hover_text(format!("{} frames recorded, {:.0} MB", tl.frames, tl.mb));
                if ui
                    .selectable_label(live, "● Live")
                    .on_hover_text("return to the running simulation")
                    .clicked()
                {
                    act.timeline = Some(TimelineAct::Live);
                }
            });
        });
    Some(shown.response.rect)
}

// ---------------------------------------------------------------------------
// Dock
// ---------------------------------------------------------------------------

/// Slots in the floating-window cascade, in the order a new session tends to
/// open them. `egui::Window` only uses `default_pos` on the first frame and
/// remembers where the user drags a window afterwards, so these decide the
/// initial layout and nothing else.
///
/// Distinct slots matter: two windows that open at the same place look like one
/// window, and the lower one is unreachable until the upper one is moved. Help
/// and Events both used to open at `[340, 80]`.
///
/// The top-left cluster starts just right of the dock and steps down-right by
/// one title bar per window; the diagnostics windows sit in their own column,
/// where a plot is wide and tall enough to be worth reading.
pub(super) const WIN_BODIES: [f32; 2] = [250.0, 56.0];
pub(super) const WIN_EVENTS: [f32; 2] = [278.0, 96.0];
pub(super) const WIN_HELP: [f32; 2] = [306.0, 136.0];
pub(super) const WIN_SYSTEMS: [f32; 2] = [334.0, 176.0];
pub(super) const WIN_SAVES: [f32; 2] = [362.0, 216.0];
pub(super) const WIN_STABILITY: [f32; 2] = [390.0, 256.0];
pub(super) const WIN_DIAG: [f32; 2] = [640.0, 56.0];
pub(super) const WIN_ELEM: [f32; 2] = [640.0, 320.0];
pub(super) const WIN_LIGHT: [f32; 2] = [640.0, 520.0];

/// The left control panel. Everything is a `CollapsingHeader` so the panel
/// can be scrolled to whatever the user cares about. Returns the panel's rect
/// so the canvas overlays can avoid it.
fn dock(
    root: &mut egui::Ui,
    st: &mut UiState,
    view: &ViewInfo,
    b: &Bodies,
    act: &mut Actions,
) -> egui::Rect {
    let ctx = &root.ctx().clone();
    let _ = ctx;
    egui::Panel::left("dock")
        .frame(panel_frame())
        .default_size(235.0)
        .size_range(190.0..=320.0)
        .resizable(true)
        .show(root, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Orbital N-Body")
                        .family(bold_mono())
                        .size(15.0),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button("hide")
                        .on_hover_text("hide this panel (`)")
                        .clicked()
                    {
                        st.show_dock = false;
                    }
                });
            });
            ui.add_space(2.0);
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    // Section order is deliberate: the controls a new user
                    // needs first are at the top (Simulation, Statistics),
                    // and the ones that mutate the system (Generate) are
                    // near the bottom so a misclick on "New system" doesn't
                    // immediately reset a system they just made.
                    section_simulation(ui, st, view, b, act);
                    ui.add_space(4.0);
                    // Wrapped, not a plain row: four tabs do not fit on one
                    // line at the dock's 190-point minimum width, and a clipped
                    // tab is unreachable.
                    ui.horizontal_wrapped(|ui| {
                        for (k, name) in
                            ["Stats", "View", "Generate", "Advanced"].iter().enumerate()
                        {
                            if ui.selectable_label(st.dock_tab == k, *name).clicked() {
                                st.dock_tab = k;
                            }
                        }
                    });
                    ui.separator();
                    match st.dock_tab {
                        0 => section_stats(ui, st, view, b),
                        1 => section_view(ui, st, view, act),
                        2 => section_generate(ui, st, view, act),
                        _ => section_advanced(ui, st, view, act),
                    }
                });
        })
        .response
        .rect
}

fn section_simulation(
    ui: &mut egui::Ui,
    _st: &mut UiState,
    view: &ViewInfo,
    _b: &Bodies,
    act: &mut Actions,
) {
    ui.vertical(|ui| {
        ui.horizontal(|ui| {
            let label = if view.paused { "Resume" } else { "Pause" };
            if ui.button(label).on_hover_text("Space").clicked() {
                act.toggle_pause = true;
            }
            if ui.button("Step").on_hover_text("one step (.)").clicked() {
                act.step_once = true;
            }
        });
        // Speed slider is logarithmic: the useful range spans 0.001× to
        // 100×, and a linear slider would spend 99 % of its length on
        // 0.001×–2×. The slow end exists for events that last hours of
        // simulated time, such as a giant impact's disk wrapping round the
        // planet (a step is ~2.5 h, ~4 s of wall time at 0.001×).
        let mut speed_log = view.speed.log10();
        let slider = egui::Slider::new(&mut speed_log, -3.0..=2.0)
            .text("speed")
            .custom_formatter(|v, _| {
                let s = 10f64.powf(v);
                if s < 0.0095 {
                    format!("{s:.3}×")
                } else {
                    format!("{s:.2}×")
                }
            });
        if ui.add(slider).changed() {
            // Only emit an action when the value actually changed, so
            // dragging the slider doesn't spam `act.speed` every frame.
            act.speed = Some(10f64.powf(speed_log));
        }
        // Relative speed steps. Six absolute buttons (`0.1×` … `64×`) needed
        // two rows in the dock's minimum width, and a user who wants 1× has the
        // `1×` button; the slider's own label shows the current value.
        ui.horizontal(|ui| {
            if ui
                .small_button("÷10")
                .on_hover_text("ten times slower")
                .clicked()
            {
                act.speed = Some(view.speed / 10.0);
            }
            if ui
                .small_button("1×")
                .on_hover_text("real-time speed")
                .clicked()
            {
                act.speed = Some(1.0);
            }
            if ui
                .small_button("×10")
                .on_hover_text("ten times faster")
                .clicked()
            {
                act.speed = Some(view.speed * 10.0);
            }
        });
    });
}

fn section_stats(ui: &mut egui::Ui, st: &mut UiState, view: &ViewInfo, b: &Bodies) {
    let si = st.units_si;
    ui.vertical(|ui| {
        stats_section_tabs(ui, st);
        let sec = st.stats_sections;
        // `st.stats` is the cached snapshot from `draw` (recomputed every
        // 250 ms), not a live query.
        let s = &st.stats;

        let col_w = (ui.available_width() - 10.0) / 2.0;
        egui::Grid::new("stats_grid")
            .num_columns(2)
            .spacing([10.0, 2.0])
            .min_col_width(col_w)
            .max_col_width(col_w)
            .striped(true)
            .show(ui, |ui| {
                if sec[0] {
                    stats_system_rows(ui, st, s, view, b, si);
                }
                if sec[1] {
                    stats_population_rows(ui, st, s, si);
                }
                if sec[2] {
                    stats_event_rows(ui, b);
                }
                if sec[3] {
                    stats_conservation_rows(ui, s, si);
                }
                if sec[4] {
                    stats_solver_rows(ui, b, view);
                }
            });
    });
}

/// Toggle chips choosing which statistics sections are shown.
fn stats_section_tabs(ui: &mut egui::Ui, st: &mut UiState) {
    ui.horizontal_wrapped(|ui| {
        for (k, name) in ["System", "Population", "Events", "Conservation", "Solver"]
            .iter()
            .enumerate()
        {
            let on = st.stats_sections[k];
            let colour = if on {
                theme().colors.accent()
            } else {
                theme().colors.dim()
            };
            if ui
                .selectable_label(on, RichText::new(*name).small().color(colour))
                .clicked()
            {
                st.stats_sections[k] = !on;
            }
        }
    });
}

/// "System": elapsed time, seed, body counts by kind, mass totals and splits.
fn stats_system_rows(
    ui: &mut egui::Ui,
    st: &UiState,
    s: &StatsSnapshot,
    view: &ViewInfo,
    b: &Bodies,
    si: bool,
) {
    heading_row(ui, "System");
    kv(ui, "elapsed", fmt_time(b.time, si));
    kv(ui, "seed", ph::seed_to_base62(view.seed));
    kv(
        ui,
        "systems",
        format!("{} × {} bodies", view.systems, view.body_count),
    );
    if let Some(slug) = &st.loaded_preset_slug {
        kv(ui, "loaded", slug.clone());
    }
    kv(ui, "bodies", format!("{}", s.n));
    sub_kv(ui, "stars", format!("{}", s.stars));
    if s.brown_dwarfs > 0 {
        sub_kv(ui, "brown dwarfs", format!("{}", s.brown_dwarfs));
    }
    if s.white_dwarfs > 0 {
        sub_kv(ui, "white dwarfs", format!("{}", s.white_dwarfs));
    }
    if s.neutron_stars > 0 {
        sub_kv(ui, "neutron stars", format!("{}", s.neutron_stars));
    }
    if s.black_holes > 0 {
        sub_kv(ui, "black holes", format!("{}", s.black_holes));
    }
    sub_kv(ui, "planets", format!("{}", s.planets));
    if s.dwarf_planets > 0 {
        sub_kv(ui, "dwarf planets", format!("{}", s.dwarf_planets));
    }
    if let Some(m) = s.moons {
        sub_kv(ui, "moons", format!("{}", m));
    }
    if s.comets > 0 {
        sub_kv(ui, "comets", format!("{}", s.comets));
    }
    if s.interstellar > 0 {
        sub_kv(ui, "interstellar", format!("{}", s.interstellar));
    }
    if s.rogues > 0 {
        sub_kv(ui, "rogues", format!("{}", s.rogues));
    }
    let debris_val = if s.belt_bodies > 0 && s.belt_bodies == s.rubble {
        format!("{} (all belt)", s.rubble)
    } else if s.belt_bodies > 0 {
        format!("{} ({} belt)", s.rubble, s.belt_bodies)
    } else {
        format!("{}", s.rubble)
    };
    sub_kv(ui, "debris", debris_val);
    kv(ui, "total mass", fmt_mass(s.total_mass, si));
    heading_row(ui, "phase mix");
    sub_kv(
        ui,
        "main sequence",
        format!("{}", s.stars.saturating_sub(s.giants)),
    );
    sub_kv(ui, "giants", format!("{}", s.giants));
    sub_kv(ui, "white dwarfs", format!("{}", s.white_dwarfs));
    sub_kv(ui, "neutron stars", format!("{}", s.neutron_stars));
    sub_kv(ui, "black holes", format!("{}", s.black_holes));

    if s.total_mass > 0.0 {
        let pc = |x: f64| 100.0 * x / s.total_mass;
        heading_row(ui, "mass split");
        sub_kv(ui, "by stars", format!("{:.2} %", pc(s.mass_stellar)));
        sub_kv(ui, "by planets", format!("{:.3} %", pc(s.mass_planets)));
        sub_kv(ui, "by debris", format!("{:.4} %", pc(s.mass_debris)));
    }
}

/// "Population": primary, heaviest planet, farthest bound body, eccentricities.
fn stats_population_rows(ui: &mut egui::Ui, st: &UiState, s: &StatsSnapshot, si: bool) {
    heading_row(ui, "Population");
    if let Some((name, m)) = &s.primary {
        kv(ui, "primary", format!("{} ({})", name, fmt_mass(*m, si)));
    }
    if let Some((name, m)) = &s.heaviest_planet {
        kv(
            ui,
            "heaviest planet",
            format!("{} ({})", name, fmt_mass(*m, si)),
        );
    }
    if let Some((name, d)) = &s.farthest {
        heading_row(ui, "farthest bound");
        sub_kv(ui, "body", name.clone());
        sub_kv(ui, "from primary", fmt_len(*d, si));
    }
    kv(ui, "on escape orbits", format!("{}", s.unbound));
    if let Some(hz) = s.hz_planets {
        kv(ui, "in habitable zone", format!("{}", hz));
    }
    if let Some(age) = s.oldest_star_gyr {
        kv(ui, "oldest star", format!("{:.3} Gyr", age));
    }
    let eccs = &st.diag.eccs;
    if !eccs.is_empty() {
        let mean = eccs.iter().sum::<f64>() / eccs.len() as f64;
        let max = eccs.iter().copied().fold(0.0_f64, f64::max);
        heading_row(ui, "planet eccentricity");
        sub_kv(ui, "mean", format!("{:.3}", mean));
        sub_kv(ui, "max", format!("{:.3}", max));
        sub_kv(ui, "sampled", format!("{}", eccs.len()));
    }
}

/// "Events": cumulative collision and escape counters.
fn stats_event_rows(ui: &mut egui::Ui, b: &Bodies) {
    heading_row(ui, "Events");
    kv(ui, "merges", fmt_count(b.stats.merges));
    kv(ui, "impacts", fmt_count(b.stats.impacts));
    kv(ui, "torn apart", fmt_count(b.stats.tidal));
    kv(ui, "escaped", fmt_count(b.stats.escaped));
}

/// "Conservation": integrator drift, ang. momentum, barycentre motion.
fn stats_conservation_rows(ui: &mut egui::Ui, s: &StatsSnapshot, si: bool) {
    heading_row(ui, "Conservation");
    // Green if drift < 1 %, orange if > 1 %, gray if no data.
    // 1 % is a rough "this is fine for a toy" threshold; at
    // 4th-order accuracy and rung-0 integration, well-behaved
    // sims stay under 0.1 %, so 1 % is the point where
    // something is likely wrong.
    let drift_col = match s.drift {
        Some(d) if d.abs() > 1.0 => theme().colors.warn(),
        Some(_) => theme().colors.good(),
        None => theme().colors.dim(),
    };
    kv_color(ui, "integrator drift", fmt_pct(s.drift), drift_col);
    kv(ui, "heat / escapes", fmt_pct(s.dissipated));
    kv(ui, "ang. momentum", format!("{:.4e}", s.ang_mom));
    kv(ui, "kinetic energy", format!("{:.4e}", s.kinetic));
    kv(ui, "barycentre offset", fmt_len(s.com_dist, si));
    kv(ui, "barycentre speed", fmt_speed(s.com_speed, si));
}

/// "Solver": which gravity and integration scheme is in use right now.
fn stats_solver_rows(ui: &mut egui::Ui, b: &Bodies, view: &ViewInfo) {
    heading_row(ui, "Solver");
    // The solver names are hardcoded to match `physics.rs`'s
    // thresholds (PAR_DIRECT_MIN, BH_THRESHOLD). If those
    // constants change, this display lies. It's cheap enough
    // not to bother with a single source of truth.
    let solver = if b.len() < ph::PAR_DIRECT_MIN {
        "direct pairs".to_string()
    } else if b.len() < ph::BH_THRESHOLD {
        "direct, parallel".to_string()
    } else {
        format!("Barnes-Hut θ={:.2}", ph::BH_THETA)
    };
    kv(ui, "gravity", solver);
    let dt_s = ph::DT * ph::time_unit_s();
    kv(ui, "base step", format!("{:.1} h", dt_s / 3600.0));
    let integ = if b.stats.max_rung == 0 && b.len() < ph::YOSHIDA_MAX_N {
        "Yoshida 4th order"
    } else {
        "block leapfrog"
    };
    kv(ui, "integrator", integ);
    kv(
        ui,
        "fine ticks / step",
        format!("{} (rung {})", b.stats.last_nsub, b.stats.max_rung),
    );
    kv(ui, "steps/s", format!("{:.0}", view.steps_per_sec));
    kv(ui, "zoom", format!("{:.4} px/Gm", view.zoom));
}

fn section_view(ui: &mut egui::Ui, st: &mut UiState, view: &ViewInfo, act: &mut Actions) {
    ui.vertical(|ui| {
        ui.horizontal(|ui| {
            if ui
                .button("Fit")
                .on_hover_text("fit the system (F)")
                .clicked()
            {
                act.fit = true;
            }
            if ui
                .button("Top-down")
                .on_hover_text("look straight down the z axis (T)")
                .clicked()
            {
                act.view_angles = Some((0.0, 0.0));
            }
            if ui
                .button("Underside")
                .on_hover_text("look up at the system from below (180° tilt)")
                .clicked()
            {
                act.view_angles = Some((0.0, std::f64::consts::PI));
            }
        });
        // Tilt the camera to see inclined orbits and the underside of the
        // system. Right-drag in the scene does the same; pitch is an angle, so
        // 0-360° covers top-down, edge-on (90°), underneath (180°) and
        // edge-on from the far side (270°). Right-drag does not wrap the
        // spin, so it is wrapped for display: past half a turn the slider
        // would otherwise sit pinned at its end and stop tracking the view.
        let (mut yaw_deg, mut pitch_deg) = (
            crate::view::wrap_pitch(view.yaw).to_degrees(),
            view.pitch.rem_euclid(std::f64::consts::TAU).to_degrees(),
        );
        let c1 = ui
            .add(egui::Slider::new(&mut pitch_deg, 0.0..=360.0).text("tilt°"))
            .changed();
        let c2 = ui
            .add(egui::Slider::new(&mut yaw_deg, -180.0..=180.0).text("spin°"))
            .changed();
        if c1 || c2 {
            act.view_angles = Some((yaw_deg.to_radians(), pitch_deg.to_radians()));
        }
        let mut orbits = view.show_orbits;
        if ui.checkbox(&mut orbits, "orbit lines (O)").changed() {
            act.orbits = Some(orbits);
        }
        let mut follow = view.follow;
        if ui.checkbox(&mut follow, "follow selected (C)").changed() {
            act.follow = Some(follow);
        }
        ui.checkbox(&mut st.show_labels, "labels (L)");
        ui.checkbox(&mut st.show_spin_axes, "spin axes")
            .on_hover_text("draw the selected body's spin axis, with its obliquity shown in the inspector");
        ui.checkbox(&mut st.units_si, "physical units (U)");
        let mut diag_vis = st.diag.visible;
        if ui.checkbox(&mut diag_vis, "diagnostics (G)").changed() {
            st.diag.visible = diag_vis;
            act.diag_visible = Some(diag_vis);
        }
        ui.checkbox(&mut st.elem.visible, "orbit elements (X)");
        ui.checkbox(&mut st.light.visible, "observer (I)")
            .on_hover_text("light curve, radial velocity and transit estimates for the selected star");
        let mut hz = ph::hz_shell();
        if ui
            .checkbox(&mut hz, "habitable zone shell (Z)")
            .on_hover_text("draws each star's habitable zone as a translucent green shell; the limits follow its luminosity and colour")
            .changed()
        {
            ph::set_hz_shell(hz);
        }
        ui.horizontal_wrapped(|ui| {
            ui.toggle_value(&mut st.show_list, "Body list (B)");
            ui.toggle_value(&mut st.show_systems, "System list (Y)");
            ui.toggle_value(&mut st.show_events, "Events (E)");
            ui.toggle_value(&mut st.show_stability, "Stability (Q)");
            ui.toggle_value(&mut st.show_saves, "Saves (K)");
        });
    });
}

fn section_advanced(ui: &mut egui::Ui, st: &mut UiState, view: &ViewInfo, act: &mut Actions) {
    let si = st.units_si;
    ui.vertical(|ui| {
        ui.label(
            RichText::new("Display")
                .small()
                .color(theme().colors.accent()),
        );
        let mut debris = view.show_debris_orbits;
        if ui.checkbox(&mut debris, "debris orbits (;)").changed() {
            act.debris_orbits = Some(debris);
        }
        let mut comets = ph::comet_orbits();
        if ui
            .checkbox(&mut comets, "comet orbits (')")
            .on_hover_text("comets have their own orbit toggle, separate from planets and debris; off by default")
            .changed()
        {
            ph::set_comet_orbits(comets);
        }
        let mut vsync = view.vsync;
        if ui
            .checkbox(&mut vsync, "vsync (V)")
            .on_hover_text("disabled = faster rendering, screen tearing")
            .changed()
        {
            act.vsync = Some(vsync);
        }

        ui.add_space(4.0);
        ui.label(
            RichText::new("Trails")
                .small()
                .color(theme().colors.accent()),
        );
        let mut trails = view.trails_enabled;
        if ui.checkbox(&mut trails, "trails").changed() {
            act.trails = Some(trails);
        }
        let mut age = view.trail_age;
        if ui
            .add(
                egui::Slider::new(&mut age, 0.2..=30.0)
                    .logarithmic(true)
                    .custom_formatter(|v, _| fmt_time(v, si))
                    .text("length"),
            )
            .on_hover_text("longest time a trail is kept (never more than one orbit)")
            .changed()
        {
            act.trail_age = Some(age);
        }
        let mut tb = view.trail_bodies as f64;
        if ui
            .add(
                egui::Slider::new(&mut tb, 1.0..=256.0)
                    .integer()
                    .text("bodies"),
            )
            .on_hover_text("trails are drawn for at most this many bodies")
            .changed()
        {
            act.trail_bodies = Some(tb as usize);
        }
        let mut nr = view.trail_non_rubble;
        if ui
            .checkbox(&mut nr, "skip belts and debris")
            .on_hover_text("draw trails only for planets, moons and stars")
            .changed()
        {
            act.trail_non_rubble = Some(nr);
        }

        ui.add_space(4.0);
        ui.label(
            RichText::new("Physics")
                .small()
                .color(theme().colors.accent()),
        );
        // Lives here rather than next to Play/Pause: it is a behaviour switch,
        // not a transport control, and it cost a row in the dock's first screen.
        let mut pause_ev = view.pause_on_event;
        if ui
            .checkbox(&mut pause_ev, "pause on merger / impact")
            .on_hover_text("pause when a merger, impact or tidal break-up happens")
            .changed()
        {
            act.pause_on_event = Some(pause_ev);
        }
        let mut sn = view.sn_kicks;
        if ui
            .checkbox(&mut sn, "supernova kicks")
            .on_hover_text("neutron stars and black holes get a random velocity kick at birth")
            .changed()
        {
            act.sn_kicks = Some(sn);
        }
        let mut mt = view.mass_transfer;
        if ui
            .checkbox(&mut mt, "mass transfer")
            .on_hover_text("close binaries can move mass from one star to the other")
            .changed()
        {
            act.mass_transfer = Some(mt);
        }
        let mut disk = ph::gas_disk();
        if ui
            .checkbox(&mut disk, "force gas disk")
            .on_hover_text("young stars (under ~20 Myr) already have a fading gas disk; this forces one around every star. Planets feel it: they spiral in, their orbits circularize, and converging pairs lock into resonances. Sped up so it is visible.")
            .changed()
        {
            ph::set_gas_disk(disk);
        }
        let mut ddrag = ph::disk_drag_enabled();
        if ui
            .checkbox(&mut ddrag, "disk drag")
            .on_hover_text(
                "debris bound to a planet is dragged toward the circular orbit about it, as the solids are in a gas-rich protolunar disk. The eccentricity and tilt an impact leaves behind damp within a few orbits, which is what lets such a disk accrete into a moon instead of grinding itself up.",
            )
            .changed()
        {
            ph::set_disk_drag(ddrag);
        }
        let mut early = ph::early_evolution();
        if ui
            .checkbox(&mut early, "early evolution on generate")
            .on_hover_text("young systems (host under 0.5 Gyr, about 5% of generated ones) first run a time-compressed version of their youth: planets migrate in a fading gas disk, then some packed giant pairs scatter once the gas is gone, and crowded inner planets can merge. Older systems are taken as already settled. Costs up to ~2 s per generate; belts and dust are not part of it.")
            .changed()
        {
            ph::set_early_evolution(early);
        }
        let mut accel = !ph::physical_mode();
        if ui
            .checkbox(&mut accel, "accelerated tides and drag")
            .on_hover_text("speeds up tides, Poynting-Robertson drag and Yarkovsky drift so they show within a session; off uses the physical rates")
            .changed()
        {
            ph::set_physical_mode(!accel);
        }
        let mut inc = ph::inclination_scale();
        let r = ui
            .add(egui::Slider::new(&mut inc, 0.0..=1.0).text("inclination scale"))
            .on_hover_text(
                "multiplies every random orbital tilt: 0 gives coplanar systems, 1 is the realistic spread; presets keep their own tilts",
            );
        if r.changed() {
            ph::set_inclination_scale(inc);
        }
        if ui
            .small_button("realistic")
            .on_hover_text("restore the full random inclination spread")
            .clicked()
        {
            ph::set_inclination_scale(1.0);
        }
        let mut age_mult = view.aging_mult;
        let r = ui
            .add(
                egui::Slider::new(&mut age_mult, 1.0..=1e10)
                    .logarithmic(true)
                    .text("star aging ×"),
            )
            .on_hover_text(
                "1 = real time (stars do not visibly change). Raise it to watch stars evolve.",
            );
        if r.changed() {
            act.aging_mult = Some(age_mult);
        }
    });
}

fn section_generate(ui: &mut egui::Ui, st: &mut UiState, view: &ViewInfo, act: &mut Actions) {
    ui.vertical(|ui| {
        system_library(ui, st, view, act);
        ui.add_space(6.0);
        ui.separator();
        scenario_list(ui, view, act);
        ui.add_space(6.0);
        ui.separator();
        random_system_controls(ui, st, view, act);
    });
}

/// Curated demonstration scenarios. They are separate from the measured
/// library because they are experiments, not a catalogue entry.
fn scenario_list(ui: &mut egui::Ui, view: &ViewInfo, act: &mut Actions) {
    ui.label(
        RichText::new("Scenarios")
            .small()
            .color(theme().colors.accent()),
    );
    ui.label(
        RichText::new("Small experiments: load one, then press play.")
            .small()
            .color(theme().colors.dim()),
    );
    // A timeline replay is view-only: `update_locked` strips loads and edits
    // from the action set. Disable the button rather than letting a click do
    // nothing with no feedback.
    let replaying = view.timeline.as_ref().is_some_and(|t| t.t_now.is_some());
    for sc in ph::all_scenarios() {
        ui.horizontal(|ui| {
            let load = ui.add_enabled(!replaying, egui::Button::new("Load"));
            if load.clicked() {
                act.load_scenario = Some(sc.slug.to_string());
            }
            if replaying {
                load.on_hover_text("exit the timeline replay to load a scenario");
            }
            ui.label(RichText::new(sc.name).strong());
        });
        ui.label(
            RichText::new(sc.description)
                .small()
                .color(theme().colors.dim()),
        );
        ui.add_space(3.0);
    }
}

/// Scrollable catalogue of the real-system presets, with a detail pane for
/// the selected row. Selecting does not load; the Load button does.
fn system_library(ui: &mut egui::Ui, st: &mut UiState, view: &ViewInfo, act: &mut Actions) {
    ui.label(
        RichText::new("System library")
            .small()
            .color(theme().colors.accent()),
    );
    let random_selected = view.preset == crate::Preset::Random && st.loaded_preset_slug.is_none();
    if ui
        .selectable_label(random_selected, "Random field")
        .on_hover_text("return to the realistic field mixture")
        .clicked()
    {
        act.preset = Some(crate::Preset::Random);
    }

    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut st.preset_query)
                .hint_text("search systems")
                .desired_width(150.0),
        );
        if !st.preset_query.is_empty() && ui.small_button("clear").clicked() {
            st.preset_query.clear();
        }
        if ui
            .small_button("reload")
            .on_hover_text("re-read embedded presets and user_presets/")
            .clicked()
        {
            st.preset_library.clear();
            st.preset_library_time = Instant::now() - Duration::from_secs(60);
        }
    });
    let query = st.preset_query.trim().to_lowercase();
    let entries: Vec<PresetEntry> = st
        .preset_library()
        .iter()
        .filter(|e| {
            if query.is_empty() {
                return true;
            }
            let hay = format!(
                "{} {} {} {}",
                e.name,
                e.slug,
                e.reference.as_deref().unwrap_or(""),
                e.summary
                    .as_ref()
                    .map(preset_star_label)
                    .unwrap_or_default()
            )
            .to_lowercase();
            hay.contains(&query)
        })
        .cloned()
        .collect();
    if entries.is_empty() {
        ui.label(
            RichText::new("no systems match that search")
                .small()
                .color(theme().colors.dim()),
        );
        return;
    }
    if st.selected_preset_slug.is_none() {
        st.selected_preset_slug = entries.first().map(|e| e.slug.clone());
    }
    let mut picked: Option<String> = None;
    egui::ScrollArea::vertical()
        .id_salt("system_library_scroll")
        .max_height(230.0)
        .show(ui, |ui| {
            for e in &entries {
                let selected = st.selected_preset_slug.as_deref() == Some(e.slug.as_str());
                let loaded = st.loaded_preset_slug.as_deref() == Some(e.slug.as_str())
                    || (e.slug == "solar_system"
                        && view.preset == crate::Preset::SolarSystem
                        && st.loaded_preset_slug.is_none());
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(selected, RichText::new(&e.name).strong())
                        .clicked()
                    {
                        picked = Some(e.slug.clone());
                    }
                    if e.source == PresetSource::User {
                        ui.label(RichText::new("user").small().color(theme().colors.accent()));
                    }
                    if loaded {
                        ui.label(
                            RichText::new("loaded")
                                .small()
                                .color(theme().colors.accent()),
                        );
                    }
                });
                if let Some(err) = &e.error {
                    ui.label(RichText::new(err).small().color(theme().colors.warn()));
                } else if let Some(s) = &e.summary {
                    ui.label(
                        RichText::new(format!(
                            "{} · {} planets · {}",
                            preset_star_label(s),
                            s.planets,
                            fmt_preset_age(s.age_gyr),
                        ))
                        .small()
                        .color(theme().colors.dim()),
                    );
                }
                ui.add_space(2.0);
            }
        });
    if let Some(slug) = picked {
        st.selected_preset_slug = Some(slug);
    }

    let selected = st
        .selected_preset_slug
        .as_deref()
        .and_then(|slug| entries.iter().find(|e| e.slug == slug));
    if let Some(e) = selected {
        system_library_detail(ui, e, act);
    }
}

/// Detail and Load button for the selected library row.
fn system_library_detail(ui: &mut egui::Ui, e: &PresetEntry, act: &mut Actions) {
    ui.separator();
    ui.label(RichText::new(&e.name).strong());
    if let Some(err) = &e.error {
        ui.label(RichText::new(err).small().color(theme().colors.warn()));
        ui.label(
            RichText::new("Fix or remove this file, then press Reload.")
                .small()
                .color(theme().colors.dim()),
        );
        return;
    }
    let Some(s) = &e.summary else {
        return;
    };
    if let Some(reference) = &e.reference {
        ui.label(RichText::new(reference).small().color(theme().colors.dim()));
    }
    if e.source == PresetSource::User {
        ui.label(
            RichText::new("from user_presets/")
                .small()
                .color(theme().colors.accent()),
        );
    }
    ui.label(format!(
        "{} · {} planets · {} moons",
        preset_star_label(s),
        s.planets,
        s.moons
    ));
    ui.label(format!(
        "{} · {} · {}",
        fmt_preset_age(s.age_gyr),
        if s.has_belts { "belts" } else { "no belts" },
        if s.companions == 1 {
            "1 companion".to_string()
        } else {
            format!("{} companions", s.companions)
        },
    ));
    let mass = if s.star_kind == BodyKind::BrownDwarf {
        format!("{:.1} M_jup", s.star_mass_earth / ph::JUPITER_MASS)
    } else {
        format!("{:.3} M_sun", s.star_mass_earth / ph::M_SUN_ME)
    };
    ui.label(
        RichText::new(format!("{mass} · [Fe/H] {:+.2}", s.metallicity))
            .small()
            .color(theme().colors.dim()),
    );
    let load = if e.slug == "solar_system" {
        "Load Solar System"
    } else {
        "Load system"
    };
    if ui
        .button(load)
        .on_hover_text("replace the current scene with this real system")
        .clicked()
    {
        if e.slug == "solar_system" {
            act.preset = Some(crate::Preset::SolarSystem);
        } else {
            act.load_preset = Some(e.slug.clone());
        }
    }
}

fn preset_star_label(s: &ph::PresetSummary) -> String {
    match s.star_kind {
        BodyKind::Star => format!("{}-type star", ph::star_class(s.star_mass_earth)),
        BodyKind::BrownDwarf => format!("{}-type brown dwarf", ph::bd_class(s.star_mass_earth)),
        BodyKind::WhiteDwarf => "white dwarf".to_string(),
        BodyKind::NeutronStar => "neutron star".to_string(),
        BodyKind::BlackHole => "black hole".to_string(),
        _ => "object".to_string(),
    }
}

fn fmt_preset_age(age_gyr: f64) -> String {
    if age_gyr < 0.1 {
        format!("{:.0} Myr", age_gyr * 1000.0)
    } else {
        format!("{:.2} Gyr", age_gyr)
    }
}

/// Population controls, single-system constraints, seed box and Generate.
fn random_system_controls(ui: &mut egui::Ui, st: &mut UiState, view: &ViewInfo, act: &mut Actions) {
    ui.label(
        RichText::new("Random system")
            .small()
            .color(theme().colors.accent()),
    );
    // Body count: the per-system target. With realistic belts this is a
    // *ceiling*, not the actual spawn count: a typical system has ~15 planets
    // and a handful of belt tracers, far below the slider value.
    ui.add(
        egui::Slider::new(&mut st.pending_count, 10..=50_000)
            .logarithmic(true)
            .text("bodies"),
    );
    // Systems: committed on drag-release so dragging doesn't rebuild the sim
    // every frame. Placed before the type/age controls because those are
    // single-system choices and disappear as soon as this goes above one.
    let r = ui.add(
        egui::Slider::new(&mut st.pending_systems, 1..=ph::MAX_SOLAR_SYSTEMS)
            .logarithmic(true)
            .text("systems"),
    );
    if r.drag_stopped() || (r.changed() && !r.dragged()) {
        act.systems = Some(st.pending_systems);
    }
    body_cap_warning(ui, st.pending_systems, st.pending_count);
    if st.pending_systems == 1 {
        primary_type_row(ui, st);
        age_row(ui, st);
    } else {
        ui.label(
            RichText::new(
                "Multi-system generation uses the realistic field mixture; \
                 type and age apply to single-system generation.",
            )
            .small()
            .color(theme().colors.dim()),
        );
    }
    seed_row(ui, st, view);
    population_status_line(ui, view);
    if view.generating {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(
                RichText::new("generating… (the current scene keeps running)")
                    .small()
                    .color(theme().colors.dim()),
            );
        });
    }
    if ui
        .button("Generate random")
        .on_hover_text("replace the current scene with a newly generated population")
        .clicked()
    {
        act.preset = Some(crate::Preset::Random);
        act.body_count = Some(st.pending_count);
        act.seed = Some(commit_seed_text(&st.pending_seed_text, view.seed));
    }
}

fn primary_choice_label(primary: ph::PrimaryClass) -> &'static str {
    match primary {
        ph::PrimaryClass::Any => "Any (field mixture)",
        ph::PrimaryClass::SingleStar => "Single star",
        ph::PrimaryClass::Binary => "Binary / multiple",
        ph::PrimaryClass::BrownDwarf => "Brown dwarf",
        ph::PrimaryClass::WhiteDwarf => "White dwarf",
        ph::PrimaryClass::NeutronStar => "Neutron star",
        ph::PrimaryClass::BlackHole => "Black hole",
    }
}

fn primary_type_row(ui: &mut egui::Ui, st: &mut UiState) {
    ui.horizontal(|ui| {
        ui.label("primary");
        egui::ComboBox::from_id_salt("random_primary")
            .selected_text(primary_choice_label(st.random_primary))
            .width(170.0)
            .show_ui(ui, |ui| {
                for primary in [
                    ph::PrimaryClass::Any,
                    ph::PrimaryClass::SingleStar,
                    ph::PrimaryClass::Binary,
                    ph::PrimaryClass::BrownDwarf,
                    ph::PrimaryClass::WhiteDwarf,
                    ph::PrimaryClass::NeutronStar,
                    ph::PrimaryClass::BlackHole,
                ] {
                    ui.selectable_value(
                        &mut st.random_primary,
                        primary,
                        primary_choice_label(primary),
                    );
                }
            });
    });
}

fn age_row(ui: &mut egui::Ui, st: &mut UiState) {
    let min_age = ph::min_age_gyr(st.random_primary).max(0.01);
    if !st.random_age_any && st.random_age_gyr < min_age {
        st.random_age_gyr = min_age;
    }
    ui.horizontal(|ui| {
        let mut any = st.random_age_any;
        if ui
            .checkbox(&mut any, "any age")
            .on_hover_text("draw the age from the realistic star-formation history")
            .changed()
        {
            st.random_age_any = any;
        }
        if !st.random_age_any {
            ui.add(
                egui::Slider::new(&mut st.random_age_gyr, min_age..=ph::AGE_UNIVERSE_GYR)
                    .logarithmic(true)
                    .custom_formatter(|v, _| fmt_preset_age(v))
                    .text("age"),
            )
            .on_hover_text(
                "total system age. The mass draw is conditioned so the selected \
                 primary type can exist at this age.",
            );
        }
    });
    if min_age > 0.01 {
        ui.label(
            RichText::new(format!(
                "{} systems need at least {}",
                primary_choice_label(st.random_primary),
                fmt_preset_age(min_age)
            ))
            .small()
            .color(theme().colors.dim()),
        );
    }
}

/// Warn when the requested systems × bodies exceeds `MAX_BODIES`.
/// `spawn_random_systems_impl` clamps the per-system count to fit, but the
/// user should see that happening rather than discover it from the live count.
fn body_cap_warning(ui: &mut egui::Ui, n_systems: usize, n_bodies: usize) {
    if n_bodies.saturating_mul(n_systems) <= ph::MAX_BODIES {
        return;
    }
    let effective_per_system = ph::MAX_BODIES / n_systems.max(1);
    ui.label(
        RichText::new(format!(
            "⚠ {n_systems} × {n_bodies} > {}: each system capped at {effective_per_system}",
            ph::MAX_BODIES
        ))
        .small()
        .color(theme().colors.warn()),
    );
}

/// Seed text box (base62), with Random and Copy buttons.
fn seed_row(ui: &mut egui::Ui, st: &mut UiState, view: &ViewInfo) {
    ui.horizontal(|ui| {
        ui.label("seed");
        let r = ui.add(
            egui::TextEdit::singleline(&mut st.pending_seed_text)
                .char_limit(ph::SEED_LEN)
                .desired_width(150.0),
        );
        if r.changed() {
            // An invalid value holds the old seed: `commit_seed_text` falls back.
            st.seed_text_invalid = ph::seed_from_base62(&st.pending_seed_text).is_none();
        }
        if st.seed_text_invalid {
            r.on_hover_text(
                RichText::new("invalid base62 seed").color(Color32::from_rgb(220, 60, 60)),
            );
        }
        if ui
            .button("Random")
            .on_hover_text("roll a new random seed")
            .clicked()
        {
            st.pending_seed_text = ph::seed_to_base62(random_seed());
            st.seed_text_invalid = false;
        }
        if ui
            .button("Copy")
            .on_hover_text("copy the seed of the current system")
            .clicked()
        {
            ui.ctx().copy_text(ph::seed_to_base62(view.seed));
        }
    });
}

/// `body_count` is the per-system *target*; the live count shows what
/// actually spawned. They differ because realistic belts are sparse: a typical
/// 4.6-Gyr G dwarf has ~15 planets and ~5 debris tracers, not the thousands a
/// full belt would hold.
fn population_status_line(ui: &mut egui::Ui, view: &ViewInfo) {
    let live_per_system = view.total_bodies.checked_div(view.systems).unwrap_or(0);
    ui.label(
        RichText::new(format!(
            "{} system{} × {} target • {} live ({} per system)",
            view.systems,
            if view.systems == 1 { "" } else { "s" },
            view.body_count,
            view.total_bodies,
            live_per_system,
        ))
        .small()
        .color(theme().colors.dim()),
    );
}

/// Most "orbiting it" rows listed in the selection window.
const KIDS_LISTED: usize = 60;

/// The floating window shown when a body is selected. Everything here is
/// read-only except the buttons at the bottom, which emit `Edit` actions.
fn selection_window(
    ctx: &egui::Context,
    st: &mut UiState,
    view: &ViewInfo,
    b: &Bodies,
    i: usize,
    act: &mut Actions,
) {
    let si = st.units_si;
    let mut open = true;
    // One O(n) `find_parent` per frame, reused for the title (moon vs
    // planet) and the Orbit section below.
    let parent = parent_of(b, i);
    refresh_kids_cache(st, b, i);
    sync_edit_fields_to_selection(st, b, i);
    let kind = b.kind[i];
    let stellar = matches!(
        kind,
        BodyKind::Star | BodyKind::BrownDwarf | BodyKind::WhiteDwarf | BodyKind::NeutronStar
    );
    let planetish = matches!(kind, BodyKind::Planet | BodyKind::DwarfPlanet);
    let label = b.name[i].clone().unwrap_or_else(|| format!("#{}", b.id[i]));
    let title = format!("{}  {}", label, ph::body_class_with_parent(b, i, parent));
    egui::Window::new(title)
        .id(egui::Id::unique("selection"))
        .open(&mut open)
        // Opens at the right edge, clear of the dock and of the window
        // cascade, but as a `default_pos` rather than an `anchor`: anchoring
        // pins the window every frame, and a pinned window cannot be dragged
        // out of the way of whatever it is sitting on.
        .default_pos(ctx.content_rect().right_top() + egui::vec2(-280.0, 40.0))
        .resizable(false)
        .collapsible(true)
        .default_width(260.0)
        .show(ctx, |ui| {
            selection_headline(ui, si, b, i, parent);
            selection_follow_row(ui, view, b, parent, act);
            let sec = section_toggles(ui, st, stellar, planetish, parent.is_some());
            // Height is capped to "screen height minus 300 points", so the
            // window never overflows on small screens.
            egui::ScrollArea::vertical()
                .id_salt(("sel_scroll", b.id[i]))
                .max_height((ctx.content_rect().height() - 300.0).max(120.0))
                .show(ui, |ui| {
                    if sec[0] || sec[1] || sec[2] || sec[3] || sec[4] {
                        // Half the available width, minus half the spacing (10.0 / 2).
                        let col_w = (ui.available_width() - 10.0) / 2.0;
                        egui::Grid::new("sel_grid")
                            .num_columns(2)
                            .spacing([10.0, 2.0])
                            .min_col_width(col_w) // Force columns to fill the space
                            .max_col_width(col_w)
                            .striped(true)
                            .show(ui, |ui| {
                                selection_rows(ui, si, b, i, parent, sec);
                            });
                    }
                    if sec[5]
                        && let Some((_, _, kids)) = &st.kids
                    {
                        kids_section(ui, kids, si, act);
                    }
                });
            // ---- Edit menu, pinned under the list, closed by default ----
            ui.separator();
            edit_menu(ui, st, b, i, parent, planetish, act);
        });
    // If the user closed the window (the little X), clear the selection.
    if !open {
        act.select = Some(None);
    }
}

/// Recompute the "what orbits this body" list when the selection changed or
/// the cached list is older than half a second.
fn refresh_kids_cache(st: &mut UiState, b: &Bodies, i: usize) {
    let stale = match &st.kids {
        Some((id, t, _)) => *id != b.id[i] || t.elapsed() > Duration::from_millis(500),
        None => true,
    };
    if stale {
        st.kids = Some((b.id[i], Instant::now(), compute_kids(b, i)));
    }
}

/// The rename / scale boxes follow the selection: reset them when it changes.
fn sync_edit_fields_to_selection(st: &mut UiState, b: &Bodies, i: usize) {
    if st.edit_name_for != Some(b.id[i]) {
        st.edit_name_for = Some(b.id[i]);
        st.edit_name = b.name[i].clone().unwrap_or_default();
        st.edit_mass = 1.0;
        st.edit_vel = 1.0;
        st.edit_confirm_delete = None;
    }
}

/// One line under the title with the facts the panel is usually opened for:
/// mass, radius, and (for an orbiting body) distance and period. They are also
/// in the "Physical" / "Orbit" sections below, but those are behind a section
/// toggle and a scroll, so the window used to answer "what is this?" only after
/// the user went looking.
fn selection_headline(ui: &mut egui::Ui, si: bool, b: &Bodies, i: usize, parent: Option<usize>) {
    let mut parts = vec![fmt_mass(b.m[i], si), fmt_len(b.r[i], si)];
    if let Some(p) = parent {
        let o = ph::orbit_info(b, i, p);
        parts.push(format!("{} out", fmt_len(o.dist, si)));
        if o.bound && o.period.is_finite() {
            parts.push(format!("P = {}", fmt_time(o.period, si)));
        }
    }
    ui.label(
        RichText::new(parts.join("  ·  "))
            .monospace()
            .small()
            .color(theme().colors.dim()),
    );
}

/// Follow checkbox and the "select parent" shortcut at the top of the window.
fn selection_follow_row(
    ui: &mut egui::Ui,
    view: &ViewInfo,
    b: &Bodies,
    parent: Option<usize>,
    act: &mut Actions,
) {
    ui.horizontal_wrapped(|ui| {
        let mut follow = view.follow;
        if ui.checkbox(&mut follow, "follow").changed() {
            act.follow = Some(follow);
        }
        if let Some(p) = parent
            && ui
                .small_button("select parent")
                .on_hover_text(ph::tag(b, p))
                .clicked()
        {
            act.select = Some(Some(b.id[p]));
        }
    });
}

/// Section toggles. Only the sections that exist for this body are offered.
/// Returns which of the six sections are shown.
fn section_toggles(
    ui: &mut egui::Ui,
    st: &mut UiState,
    stellar: bool,
    planetish: bool,
    has_parent: bool,
) -> [bool; 6] {
    const NAMES: [&str; 6] = [
        "Physical",
        "Stellar",
        "Climate",
        "Orbit",
        "State",
        "Orbiting it",
    ];
    let applicable = [true, stellar, planetish, has_parent, true, true];
    ui.horizontal_wrapped(|ui| {
        for k in 0..6 {
            if !applicable[k] {
                continue;
            }
            let on = st.sel_sections[k];
            let colour = if on {
                theme().colors.accent()
            } else {
                theme().colors.dim()
            };
            if ui
                .selectable_label(on, RichText::new(NAMES[k]).small().color(colour))
                .clicked()
            {
                st.sel_sections[k] = !on;
            }
        }
    });
    [
        st.sel_sections[0],
        stellar && st.sel_sections[1],
        planetish && st.sel_sections[2],
        has_parent && st.sel_sections[3],
        st.sel_sections[4],
        st.sel_sections[5],
    ]
}

/// The "Orbiting this body" list, or a note when it is empty or too large.
fn kids_section(ui: &mut egui::Ui, kids: &Option<Vec<KidRow>>, si: bool, act: &mut Actions) {
    let dim = theme().colors.dim();
    match kids {
        None => {
            ui.label(
                RichText::new("Too many bodies to list what orbits this one.")
                    .small()
                    .color(dim),
            );
        }
        Some(rows) if rows.is_empty() => {
            ui.label(
                RichText::new("Nothing orbits this body.")
                    .small()
                    .color(dim),
            );
        }
        Some(rows) => {
            ui.label(
                RichText::new(format!("Orbiting this body ({})", rows.len()))
                    .strong()
                    .color(theme().colors.accent()),
            );
            egui::ScrollArea::vertical()
                .max_height(170.0)
                .id_salt("kids_scroll")
                .show(ui, |ui| {
                    egui::Grid::new("kids_grid")
                        .num_columns(4)
                        .spacing([10.0, 2.0])
                        .striped(true)
                        .show(ui, |ui| {
                            for r in rows.iter().take(KIDS_LISTED) {
                                if ui.selectable_label(false, &r.label).clicked() {
                                    act.select = Some(Some(r.id));
                                }
                                ui.label(&r.class);
                                ui.label(RichText::new(fmt_len(r.dist, si)).monospace());
                                ui.label(RichText::new(fmt_time(r.period, si)).monospace());
                                ui.end_row();
                            }
                        });
                    if rows.len() > KIDS_LISTED {
                        ui.label(
                            RichText::new(format!("+{} more", rows.len() - KIDS_LISTED))
                                .small()
                                .color(dim),
                        );
                    }
                });
        }
    }
}

/// Rebuild the body-list snapshot. Called every ~300 ms or after a sort.
///
/// Cost: O(n log n) for the sort, plus O(n) `find_parent` calls (each O(n))
/// for the distance/speed/period columns. The latter is why `body_class` is
/// gated on `n <= 3000` below — above that, the O(n²) `find_parent` cost
/// dominates the sort. The list rows still show distance/speed/period for
/// large n because those *do* need `find_parent` — there's no way around
/// it without a cache. So the list is effectively "O(n²) every 300 ms" for
/// large n, and `list_limit` (max 1000) bounds the *display* cost, not the
/// compute cost.
///
/// If you want this to scale, the fix is to make `find_parent` O(1) via a
/// precomputed Hill-sphere census, and use that here. Until then, don't
/// open the body list on a 10k-body sim.
/// Which spawned system every body belongs to.
struct SystemMap {
    /// Index of each system's main star, in body-index order.
    roots: Vec<usize>,
    /// System number of each body (index into `roots`), `u32::MAX` if none.
    of_body: Vec<u32>,
}

/// Group bodies into systems. The array stores no system id, so systems are
/// rebuilt from the stars. A star that is bound to a heavier star joins that
/// star's system (binaries and triples stay together). Every other body goes
/// to the system of the nearest star. The nearest-star search sorts the stars
/// by x, so it stays fast for 100 000 bodies.
fn assign_systems(b: &Bodies) -> SystemMap {
    use std::cmp::Ordering;
    let n = b.len();
    let hosts: Vec<usize> = (0..n).filter(|&i| ph::is_host_kind(b.kind[i])).collect();
    if hosts.is_empty() {
        return SystemMap {
            roots: Vec::new(),
            of_body: vec![u32::MAX; n],
        };
    }
    let mut by_mass = hosts.clone();
    by_mass.sort_by(|&a, &c| b.m[c].partial_cmp(&b.m[a]).unwrap_or(Ordering::Equal));
    let mut root_of: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::with_capacity(hosts.len());
    if by_mass.len() <= 2000 {
        for (pos, &h) in by_mass.iter().enumerate() {
            let mut best: Option<(usize, f64)> = None;
            for &k in &by_mass[..pos] {
                let dx = b.x[k] - b.x[h];
                let dy = b.y[k] - b.y[h];
                let dz = b.z[k] - b.z[h];
                let w = b.m[k] / (dx * dx + dy * dy + dz * dz).max(1e-12);
                if best.is_none_or(|(_, bw)| w > bw) {
                    best = Some((k, w));
                }
            }
            let mut root = h;
            if let Some((k, _)) = best {
                let dx = b.x[h] - b.x[k];
                let dy = b.y[h] - b.y[k];
                let dz = b.z[h] - b.z[k];
                let d = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
                let dvx = b.vx[h] - b.vx[k];
                let dvy = b.vy[h] - b.vy[k];
                let dvz = b.vz[h] - b.vz[k];
                let mu = ph::G * (b.m[h] + b.m[k]);
                if 0.5 * (dvx * dvx + dvy * dvy + dvz * dvz) - mu / d < 0.0 {
                    root = root_of.get(&k).copied().unwrap_or(k);
                }
            }
            root_of.insert(h, root);
        }
    } else {
        for &h in &hosts {
            root_of.insert(h, h);
        }
    }
    let roots: Vec<usize> = hosts
        .iter()
        .copied()
        .filter(|h| root_of.get(h) == Some(h))
        .collect();
    let sys_num: std::collections::HashMap<usize, u32> = roots
        .iter()
        .enumerate()
        .map(|(k, &r)| (r, k as u32))
        .collect();
    let mut hx: Vec<(f64, f64, u32)> = hosts
        .iter()
        .map(|&h| {
            (
                b.x[h],
                b.y[h],
                sys_num.get(&root_of[&h]).copied().unwrap_or(0),
            )
        })
        .collect();
    hx.sort_by(|p, q| p.0.partial_cmp(&q.0).unwrap_or(Ordering::Equal));
    let nearest = |x: f64, y: f64| -> u32 {
        let pos = hx.partition_point(|h| h.0 < x);
        let (mut l, mut r) = (pos, pos);
        let mut best = f64::INFINITY;
        let mut sys = u32::MAX;
        loop {
            let mut moved = false;
            if l > 0 {
                let h = hx[l - 1];
                let dx = x - h.0;
                if dx * dx < best {
                    let d2 = dx * dx + (y - h.1) * (y - h.1);
                    if d2 < best {
                        best = d2;
                        sys = h.2;
                    }
                    l -= 1;
                    moved = true;
                }
            }
            if r < hx.len() {
                let h = hx[r];
                let dx = h.0 - x;
                if dx * dx < best {
                    let d2 = dx * dx + (y - h.1) * (y - h.1);
                    if d2 < best {
                        best = d2;
                        sys = h.2;
                    }
                    r += 1;
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        sys
    };
    let of_body: Vec<u32> = (0..n).map(|i| nearest(b.x[i], b.y[i])).collect();
    SystemMap { roots, of_body }
}

/// Bodies belonging to `star`'s spawned system, including the star. Used by
/// the observer window for the barycentre and the transit table. Dead bodies
/// are excluded. Falls back to just the star when the map has no system.
pub(super) fn system_members(b: &Bodies, star: usize) -> Vec<usize> {
    if star >= b.len() {
        return Vec::new();
    }
    let map = assign_systems(b);
    let sys = map.of_body[star];
    if sys == u32::MAX {
        return vec![star];
    }
    (0..b.len())
        .filter(|&i| !b.dead[i] && map.of_body[i] == sys)
        .collect()
}

/// Rebuild the system list (call about once a second).
fn refresh_systems(st: &mut UiState, b: &Bodies) {
    use std::cmp::Ordering;
    let map = assign_systems(b);
    let k = map.roots.len();
    let mut counts = vec![0usize; k];
    let mut masses = vec![0.0f64; k];
    let mut dists: Vec<Vec<f64>> = vec![Vec::new(); k];
    for i in 0..b.len() {
        let s = map.of_body[i];
        if s == u32::MAX {
            continue;
        }
        let s = s as usize;
        let r = map.roots[s];
        let dx = b.x[i] - b.x[r];
        let dy = b.y[i] - b.y[r];
        let dz = b.z[i] - b.z[r];
        counts[s] += 1;
        masses[s] += b.m[i];
        dists[s].push((dx * dx + dy * dy + dz * dz).sqrt());
    }
    let mut out = Vec::with_capacity(k);
    for (s, &root) in map.roots.iter().enumerate() {
        let mut d = std::mem::take(&mut dists[s]);
        let radius = if d.is_empty() {
            50.0
        } else {
            let q = ((d.len() as f64 * 0.95) as usize).min(d.len() - 1);
            d.select_nth_unstable_by(q, |a, c| a.partial_cmp(c).unwrap_or(Ordering::Equal));
            d[q]
        };
        out.push(SysEntry {
            root_id: b.id[root],
            label: ph::tag(b, root),
            n: counts[s],
            mass: masses[s],
            x: b.x[root],
            y: b.y[root],
            radius: radius.max(10.0),
        });
    }
    st.systems = out;
    if let Some(f) = st.system_filter
        && !st.systems.iter().any(|s| s.root_id == f)
    {
        st.system_filter = None;
    }
}

/// The heavier star that star `k` is bound to, if any. `hosts` lists every
/// host-kind body, so the search is O(hosts) instead of O(n).
fn host_parent(b: &Bodies, hosts: &[usize], k: usize) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for &h in hosts {
        if h == k {
            continue;
        }
        if b.m[h] < b.m[k] || (b.m[h] == b.m[k] && h > k) {
            continue;
        }
        let dx = b.x[h] - b.x[k];
        let dy = b.y[h] - b.y[k];
        let dz = b.z[h] - b.z[k];
        let w = b.m[h] / (dx * dx + dy * dy + dz * dz).max(1e-12);
        if best.is_none_or(|(_, bw)| w > bw) {
            best = Some((h, w));
        }
    }
    let (h, _) = best?;
    let dx = b.x[k] - b.x[h];
    let dy = b.y[k] - b.y[h];
    let dz = b.z[k] - b.z[h];
    let d = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
    let dvx = b.vx[k] - b.vx[h];
    let dvy = b.vy[k] - b.vy[h];
    let dvz = b.vz[k] - b.vz[h];
    let mu = ph::G * (b.m[h] + b.m[k]);
    (0.5 * (dvx * dvx + dvy * dvy + dvz * dvz) - mu / d < 0.0).then_some(h)
}

/// Every body that orbits body `i`, nearest first. `None` when the system is
/// too large to search without the parent cache.
fn compute_kids(b: &Bodies, i: usize) -> Option<Vec<KidRow>> {
    let n = b.len();
    let cached = b.parent_cache_valid && b.parent_cache.len() == n;
    if !cached && n > 2000 {
        return None;
    }
    let mut rows = Vec::new();
    let hosts: Vec<usize> = (0..n).filter(|&h| ph::is_host_kind(b.kind[h])).collect();
    // Binary search among stars is O(hosts²); skip it in huge clusters.
    let search_hosts = hosts.len() <= 2000;
    for k in 0..n {
        if k == i {
            continue;
        }
        let parent = if ph::is_host_kind(b.kind[k]) {
            if search_hosts {
                host_parent(b, &hosts, k)
            } else {
                None
            }
        } else if cached {
            b.parent_cache[k]
        } else {
            ph::find_parent(b, k)
        };
        if parent != Some(i) {
            continue;
        }
        let o = ph::orbit_info(b, k, i);
        rows.push(KidRow {
            id: b.id[k],
            label: b.name[k].clone().unwrap_or_else(|| format!("#{}", b.id[k])),
            class: ph::body_class_with_parent(b, k, Some(i)).into_owned(),
            m: b.m[k],
            dist: o.dist,
            period: o.period,
        });
    }
    rows.sort_by(|a, c| {
        a.dist
            .partial_cmp(&c.dist)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Some(rows)
}

fn refresh_rows(st: &mut UiState, b: &Bodies) {
    let n = b.len();
    let prim = ph::primary_index(b);
    let key = st.sort;

    // Cache `find_parent` once: sort and display share it, so belt bodies
    // get real values (orbit about the primary) instead of 0 / ∞.
    let owned: Vec<Option<usize>>;
    let parents: &[Option<usize>] = if b.parent_cache_valid && b.parent_cache.len() == n {
        &b.parent_cache
    } else {
        owned = (0..n).map(|i| ph::find_parent(b, i)).collect();
        &owned
    };
    let orbital = |i: usize| -> (f64, f64, f64) {
        match parents[i].or_else(|| prim.filter(|&p| p != i)) {
            Some(p) => {
                let o = ph::orbit_info(b, i, p);
                (o.dist, o.speed_rel, o.period)
            }
            None => (0.0, 0.0, f64::INFINITY),
        }
    };

    let mut idx: Vec<usize> = (0..n).collect();
    if let Some(root_id) = st.system_filter {
        let map = assign_systems(b);
        if let Some(sn) = map.roots.iter().position(|&r| b.id[r] == root_id) {
            idx.retain(|&i| map.of_body[i] == sn as u32);
        }
    }
    let val = |i: usize| -> f64 {
        match key {
            SortKey::Id => b.id[i] as f64,
            SortKey::Mass => b.m[i],
            SortKey::Radius => b.r[i],
            SortKey::Dist => orbital(i).0,
            SortKey::Speed => orbital(i).1,
            SortKey::Period => orbital(i).2,
        }
    };
    // Sort keys once per body: `val` can call `orbit_info`, which is too slow
    // to repeat inside the comparator.
    let mut keyed: Vec<(f64, usize)> = idx.iter().map(|&i| (val(i), i)).collect();
    keyed.sort_by(|a, c| a.0.partial_cmp(&c.0).unwrap_or(std::cmp::Ordering::Equal));
    idx = keyed.into_iter().map(|(_, i)| i).collect();
    if st.sort_desc {
        idx.reverse();
    }
    let q = st.list_query.trim().to_lowercase();
    if !q.is_empty() {
        idx.retain(|&i| {
            let label = b.name[i]
                .clone()
                .unwrap_or_else(|| format!("#{}", b.id[i]))
                .to_lowercase();
            label.contains(&q) || ph::class_name(b, i).to_lowercase().contains(&q)
        });
    }
    idx.truncate(st.list_limit);

    st.list_rows = idx
        .into_iter()
        .map(|i| {
            let (dist, speed, period) = orbital(i);
            let label = b.name[i].clone().unwrap_or_else(|| format!("#{}", b.id[i]));
            ListRow {
                id: b.id[i],
                label,
                class: if n <= 3000 {
                    ph::body_class_with_parent(b, i, parents[i]).into_owned()
                } else {
                    ph::class_name(b, i).into_owned()
                },
                m: b.m[i],
                r: b.r[i],
                dist,
                speed,
                period,
            }
        })
        .collect();

    // Drop ticked ids that no longer exist here, not every frame: the live-id
    // set is population-sized and this refresh is already throttled to 300 ms.
    if !st.multi.is_empty() {
        let alive: std::collections::HashSet<u64> = b.id.iter().copied().collect();
        st.multi.retain(|id| alive.contains(id));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padded_range_pads_both_sides() {
        let (y0, y1) = padded_range(100.0, 150.0);
        assert!(y0 < 100.0, "y0={y0} should pad below min 100");
        assert!(y1 > 150.0, "y1={y1} should pad above max 150");
        let (y0, y1) = padded_range(200.0, 200.0);
        assert!(y1 - y0 >= 1.0, "flat range too small: {y0}..{y1}");
    }

    #[test]
    fn random_seed_fits_the_seed_space() {
        let s = random_seed();
        assert!(s < ph::SEED_SPACE);
        assert_eq!(ph::seed_to_base62(s).len(), ph::SEED_LEN);
    }

    /// Type/age are single-system constraints. A population always returns
    /// the realistic field mixture, even if the hidden fields still hold an
    /// earlier single-system choice.
    #[test]
    fn random_options_only_apply_to_one_system() {
        let mut st = UiState::new(100, 1);
        st.random_primary = ph::PrimaryClass::BlackHole;
        st.random_age_any = false;
        st.random_age_gyr = 2.0;
        st.pending_systems = 1;
        assert_eq!(
            st.random_options(),
            ph::SpawnOptions {
                primary: ph::PrimaryClass::BlackHole,
                age_gyr: Some(2.0),
            }
        );
        st.pending_systems = 2;
        assert_eq!(st.random_options(), ph::SpawnOptions::default());
    }

    #[test]
    fn preset_labels_and_age_formatting_are_readable() {
        let solar = ph::load_preset_by_slug("solar_system").expect("solar_system");
        assert_eq!(preset_star_label(&solar.summary()), "G-type star");
        assert_eq!(fmt_preset_age(0.05), "50 Myr");
        assert_eq!(fmt_preset_age(4.6), "4.60 Gyr");
    }

    /// `fmt_len` must not round compact remnants to whole km. A neutron star's
    /// radius moves 13.3 → 12.2 km across its whole 1.2–2.4 M☉ mass range, so
    /// whole-km rounding printed "13 km" for every common remnant and made the
    /// mass–radius law look like a constant. Bodies at planet scale and above
    /// keep the old whole-km display.
    #[test]
    fn fmt_len_keeps_a_decimal_on_compact_remnants() {
        assert_eq!(fmt_len(ph::ns_radius_gm(ph::NS_R_M_REF), true), "13.0 km");
        assert_eq!(fmt_len(ph::ns_radius_gm(ph::NS_M_MAX), true), "12.2 km");
        assert_eq!(fmt_len(ph::ns_radius_gm(ph::NS_M_MIN), true), "13.3 km");
        // Planet scale and up: unchanged, still whole km / Gm / AU.
        assert_eq!(fmt_len(ph::R_EARTH_GM, true), "6371 km");
        assert_eq!(fmt_len(1.5, true), "1.50 Gm");
        assert_eq!(fmt_len(1.0, true), "1.00 Gm");
    }

    #[test]
    fn event_bits_are_distinct() {
        let mut mask = 0u16;
        for (k, _) in EVENT_KINDS {
            let bit = event_bit(k);
            assert_eq!(mask & bit, 0);
            mask |= bit;
        }
        assert_eq!(mask, 0x1FF);
    }

    /// The canvas rect must leave the panels out. `Context::content_rect()`
    /// does not (it only knows about OS notches), which is what put the scale
    /// bar underneath the timeline.
    #[test]
    fn overlay_rect_excludes_the_panels() {
        let screen = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1000.0, 800.0));
        let status = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1000.0, 28.0));

        // No timeline yet (nothing recorded) and no dock: everything below the
        // status bar is canvas.
        let r = overlay_rect(screen, status, None, None);
        assert_eq!(r.min, egui::pos2(0.0, 28.0));
        assert_eq!(r.max, egui::pos2(1000.0, 800.0));

        // Timeline at the bottom, dock on the left: both are cut out.
        let timeline = egui::Rect::from_min_max(egui::pos2(0.0, 770.0), egui::pos2(1000.0, 800.0));
        let dock = egui::Rect::from_min_max(egui::pos2(0.0, 28.0), egui::pos2(235.0, 770.0));
        let r = overlay_rect(screen, status, Some(timeline), Some(dock));
        assert_eq!(r.min, egui::pos2(235.0, 28.0));
        assert_eq!(r.max, egui::pos2(1000.0, 770.0));
        // The scale bar sits `SCALE_BAR_INSET` above the canvas bottom, so it
        // has to clear the timeline's top edge.
        assert!(r.bottom() - SCALE_BAR_INSET < timeline.top());
    }

    /// A window dragged smaller than the chrome leaves no canvas at all, and
    /// the rect must stay degenerate rather than inverted.
    #[test]
    fn overlay_rect_stays_degenerate_when_the_chrome_fills_the_window() {
        let screen = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(300.0, 200.0));
        let status = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(300.0, 250.0));
        let timeline = egui::Rect::from_min_max(egui::pos2(0.0, 150.0), egui::pos2(300.0, 200.0));
        let r = overlay_rect(screen, status, Some(timeline), None);
        assert!(!r.is_positive(), "an empty canvas must not be drawn into");
        assert!(
            r.width() >= 0.0 && r.height() >= 0.0,
            "rect inverted: {r:?}"
        );
    }
}
