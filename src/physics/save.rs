//! Save and load of the full simulation state.
//!
//! A save is one JSON file in the `saves/` folder (see `SAVE_DIR`). It holds
//! every body, the dust fields, the event log, the RNG state, the energy
//! bookkeeping and a few app settings (camera, speed, selection).
//!
//! ## Design rules
//!
//! * **Exact resume.** Floating-point values are written in shortest
//!   round-trip form. `serde_json` needs its `float_roundtrip` feature to read
//!   them back bit for bit (see `Cargo.toml`). With that feature, a loaded
//!   system continues with the same numbers that were saved.
//! * **Derived data is not saved.** Accelerations (`ax`, `ay`), previous
//!   positions, the parent cache and the Barnes–Hut tree are rebuilt on load.
//! * **Dead bodies are not saved.** Indices change, so dust-field `primary`
//!   indices are remapped. A dust field whose primary is gone is dropped.
//! * **Load is all or nothing.** The file is checked and a new `Bodies` is
//!   built first. The live state is replaced only when that succeeds.
//! * **No new dependencies.** Enums are written as short text names, so the
//!   physics types need no `serde` derives.
//!
//! Non-finite numbers cannot be written in JSON. Fields that may be infinite
//! (`dtl`, `imm`, grain `ttl`) use `None` or `f64::MAX` as the marker. Every
//! other number is checked and `capture_save` refuses to save a NaN.

use super::*;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Value of the `format` field. A file without it is not one of our saves.
pub const SAVE_FORMAT: &str = "nbody-rust-save";
/// Bump when the layout changes in a way old code cannot read.
///
/// Version 9 added the `moon_embryo` origin. Version 8 added the scenario slug
/// to `AppSave`. Version 7 added visual ring groups. Version 6 and older load
/// with no groups and keep their ring particles as point tracers.
///
/// Version 6 added the `spin_x`/`spin_y` components of the spin angular
/// momentum; version 5 files load with both at zero, so their z-only spin is
/// unchanged. Version 5 added the per-body `pole` (equatorial spin axis).
/// Version 4 files load unchanged with `pole = None`, so their satellites and
/// rings fall back to the mean regular-satellite plane, then the orbital plane.
/// Poles are normalised on save and load; a zero or non-finite pole is rejected.
///
/// Version 4 added the `damocloid`, `active_asteroid`, `interstellar_comet`
/// and `irregular_moon` origins. Version 3 files load unchanged (no field was
/// added or reordered, and they cannot contain the new strings); the bump
/// exists so a *v3* build rejects a v4 file through the version check instead
/// of failing on an unknown origin string. Version 3 added `centaur` and
/// `near_earth`; version 2 files still load.
///
/// Version 13 changed the energy diagnostic to the source-mass convention (no
/// layout change; v12 and older files carry `energy0`/`energy_offset` in the
/// old convention and are rebased on load). Version 14 added
/// `SimSave::disk_gas_until`, the circumplanetary-gas deadline; v13 and older
/// files load with no deadline (`f64::INFINITY`, the pre-v14 behaviour), so a
/// v13 save taken during a live Moon-forming disk still loses the gas window.
/// Version 15 added `SimSave::disk_gas_host`, the planet whose impact disk owns
/// the gas window; v14 and older files load `None`, which keeps the pre-v15
/// rule (the Roche infall drains every host while the gas lasts).
/// Version 16 added `SimSave::inner_disk`, the Roche-interior fluid disk of a
/// giant impact; v15 and older files load `None` (no inner disk, so a save
/// taken mid-disk resumes without the material it held).
/// Version 12 added the per-body
/// `temp_k` (post-impact temperature); older files load 0.0, meaning
/// unknown/ambient. Version 11 added the per-body `core_frac` (iron mass
/// fraction). Older files load with 0.0, which `Bodies::core_frac_of` reads as
/// "derive from the class and bulk density".
pub const SAVE_VERSION: u32 = 16;
/// Folder for save files, relative to the working directory.
pub const SAVE_DIR: &str = "saves";
/// End of every save file name.
pub const SAVE_EXT: &str = ".nbody.json";
/// Upper limit on bodies in one save file: the engine cap, `MAX_BODIES`.
///
/// Defined *from* `MAX_BODIES` rather than as its own number, because a file
/// the engine cannot hold is not a loadable save: `restore_save` builds a
/// fresh `Bodies` and everything downstream (body budgeting, the tree, the
/// renderer) assumes the live count fits under the cap. The two constants were
/// once 2 000 000 and 256 000, so a 2 M-body file passed validation and then
/// filled the engine past its limit.
pub const SAVE_MAX_BODIES: usize = MAX_BODIES;
/// Longest save name, in characters.
const SAVE_NAME_MAX: usize = 48;

/// Upper bound on the encoded size of one save file.
///
/// A body row is at most ~1 kB of JSON and a grain ~120 bytes, so this is a
/// generous cap — but it stops a damaged or hostile multi-gigabyte file from
/// being read into memory before `check_body_count` can run. `read_save`
/// checks the file's metadata first.
pub const SAVE_MAX_BYTES: u64 = (SAVE_MAX_BODIES as u64) * 4096 + (1 << 20);

/// Gives each load a new dust-field version range, so the renderer sees the
/// loaded fields as changed even when the old and new version numbers match.
static LOAD_EPOCH: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// File layout
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SaveFile {
    pub format: String,
    pub version: u32,
    /// Seconds since the Unix epoch when the file was made.
    pub saved_unix: u64,
    pub sim: SimSave,
    pub app: AppSave,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SimSave {
    pub time: f64,
    pub next_id: u64,
    pub metallicity: f64,
    pub rng_state: u32,
    pub sn_kicks: bool,
    pub mass_transfer: bool,
    pub evolution_rate: f64,
    /// Simulation time at which the circumplanetary gas dissipates. `None`
    /// means no cut-off (`f64::INFINITY`). Added in version 14; older files
    /// load with `None`, the pre-v14 behaviour.
    #[serde(default)]
    pub disk_gas_until: Option<f64>,
    /// Id of the planet whose impact disk owns the gas window. Added in
    /// version 15; older files load `None` (every host, the pre-v15 rule).
    #[serde(default)]
    pub disk_gas_host: Option<u64>,
    /// The Roche-interior fluid disk, if one is spreading. Added in version
    /// 16; older files load `None`.
    #[serde(default)]
    pub inner_disk: Option<super::inner_disk::InnerDisk>,
    pub stats: StatsSave,
    pub bodies: Vec<BodySave>,
    pub dust: Vec<DustSave>,
    /// Visual ring groups. Absent in v6 and older saves.
    #[serde(default)]
    pub rings: Vec<RingSave>,
    pub events: Vec<EventSave>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct StatsSave {
    pub merges: u64,
    pub impacts: u64,
    pub tidal: u64,
    pub escaped: u64,
    pub steps: u64,
    pub last_nsub: u32,
    pub max_rung: u8,
    pub energy0: f64,
    pub energy_offset: f64,
    pub coalesces: u64,
    pub bounces: u64,
    /// Version 10 added the impact bookkeeping. Older files default to zero.
    #[serde(default)]
    pub ejected_mass: f64,
    #[serde(default)]
    pub disk_mass: f64,
    #[serde(default)]
    pub hit_runs: u64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct BodySave {
    pub id: u64,
    pub name: Option<String>,
    pub kind: String,
    pub origin: String,
    pub class: String,
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
    /// Out-of-plane position and velocity (version 2). Version 1 files have
    /// none and load as 0.
    #[serde(default)]
    pub z: f64,
    #[serde(default)]
    pub vz: f64,
    pub m: f64,
    pub r: f64,
    /// `None` means "not finite" (read back as infinity for `dtl`, 0 for `imm`).
    pub imm: Option<f64>,
    pub dtl: Option<f64>,
    pub bulk_density: f64,
    /// Iron mass fraction (version 11). Older saves load with 0.0, which the
    /// collision model reads as "derive from the class and bulk density".
    #[serde(default)]
    pub core_frac: f64,
    /// Post-impact bulk temperature (K, version 12). Older saves load 0.0.
    #[serde(default)]
    pub temp_k: f64,
    /// z component of the spin angular momentum. Version 6 adds the x/y
    /// components below; older files load with both at zero.
    pub spin: f64,
    #[serde(default)]
    pub spin_x: f64,
    #[serde(default)]
    pub spin_y: f64,
    /// Equatorial spin pole in world coordinates (version 5). Absent in older
    /// saves and for bodies that never had one.
    #[serde(default)]
    pub pole: Option<[f64; 3]>,
    pub age_gyr: f64,
    pub m_init: f64,
    pub rung: u8,
    pub coalesce_counter: u32,
    pub comet_grains: u32,
    pub disrupting: bool,
    pub rlof: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DustSave {
    /// Index into `SimSave::bodies` (already remapped).
    pub primary: usize,
    pub extent_gm: f64,
    pub version: u64,
    /// One grain per row: `[x, y, vx, vy, mass, size_um, ttl]`.
    /// `ttl == f64::MAX` stands for "never expires".
    /// `[x, y, vx, vy, mass, size, ttl]`, plus `z, vz` appended in v2 saves.
    pub grains: Vec<Vec<f64>>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct EventSave {
    pub time: f64,
    pub kind: String,
    pub text: String,
    pub x: f64,
    pub y: f64,
}

/// One visual ring group; `primary` indexes `SimSave::bodies`.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct RingSave {
    pub primary: usize,
    pub r_in: f64,
    pub r_out: f64,
    pub normal: [f64; 3],
    pub opacity: f32,
    pub color: [f32; 3],
}

/// App-level state: what the camera sees and how the run is controlled.
/// The binary builds this from `SimState` and applies it again after a load.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct AppSave {
    pub cam: [f64; 2],
    /// Focus height and view angles; absent in older saves (top-down view).
    #[serde(default)]
    pub cam_z: f64,
    #[serde(default)]
    pub yaw: f64,
    #[serde(default)]
    pub pitch: f64,
    pub zoom: f32,
    pub speed: f64,
    pub paused: bool,
    /// Base62 text, same as the seed box in the UI.
    pub seed: String,
    pub body_count: usize,
    /// `"random"` or `"solar"`.
    pub preset: String,
    pub systems: usize,
    pub library_preset: Option<String>,
    /// Scenario that `R` reloads, if the save came from one.
    #[serde(default)]
    pub scenario: Option<String>,
    pub selected: Option<u64>,
    pub follow: bool,
    pub show_orbits: bool,
    pub show_debris_orbits: bool,
    pub aging_mult: f64,
    /// Process-wide switches (version 2+). `None` in older saves: the
    /// current settings are left as they are.
    #[serde(default)]
    pub physical_mode: Option<bool>,
    #[serde(default)]
    pub gas_disk: Option<bool>,
    /// Gas drag on circumplanetary (protolunar) disks; version 9+ added it as
    /// an optional key, so older saves keep the current setting.
    #[serde(default)]
    pub disk_drag: Option<bool>,
    #[serde(default)]
    pub early_evolution: Option<bool>,
    #[serde(default)]
    pub inclination_scale: Option<f64>,
}

// ---------------------------------------------------------------------------
// Enum <-> text
// ---------------------------------------------------------------------------

/// Builds a `to_name` and a `from_name` function for one enum. The `match` in
/// `to_name` has no `_` arm, so a new variant is a compile error here and
/// cannot be forgotten.
macro_rules! name_table {
    ($to:ident, $from:ident, $ty:ty, { $($v:path => $s:literal),+ $(,)? }) => {
        fn $to(x: $ty) -> &'static str {
            match x { $($v => $s),+ }
        }
        fn $from(s: &str) -> Result<$ty, String> {
            match s {
                $($s => Ok($v),)+
                _ => Err(format!("unknown {} \"{}\"", stringify!($ty), s)),
            }
        }
    };
}

name_table!(kind_to_str, kind_from_str, BodyKind, {
    BodyKind::Star => "star",
    BodyKind::BrownDwarf => "brown_dwarf",
    BodyKind::WhiteDwarf => "white_dwarf",
    BodyKind::NeutronStar => "neutron_star",
    BodyKind::BlackHole => "black_hole",
    BodyKind::Planet => "planet",
    BodyKind::DwarfPlanet => "dwarf_planet",
});

/// The origin table lives on `BodyOrigin` itself, so the save format and the
/// preset parser cannot drift apart. A new variant is a compile error in
/// `BodyOrigin::name`; `every_origin_survives_the_round_trip` covers the
/// reverse direction.
fn origin_to_str(x: BodyOrigin) -> &'static str {
    x.name()
}
fn origin_from_str(s: &str) -> Result<BodyOrigin, String> {
    BodyOrigin::from_name(s).ok_or_else(|| format!("unknown BodyOrigin \"{s}\""))
}

name_table!(class_to_str, class_from_str, BodyClass, {
    BodyClass::C => "c",
    BodyClass::S => "s",
    BodyClass::M => "m",
    BodyClass::V => "v",
    BodyClass::Icy => "icy",
    BodyClass::Rocky => "rocky",
});

name_table!(event_to_str, event_from_str, EventKind, {
    EventKind::Merge => "merge",
    EventKind::Impact => "impact",
    EventKind::Tidal => "tidal",
    EventKind::Escape => "escape",
    EventKind::User => "user",
    EventKind::Evolve => "evolve",
    EventKind::Comet => "comet",
    EventKind::Interstellar => "interstellar",
    EventKind::Eject => "eject",
});

// ---------------------------------------------------------------------------
// Capture and restore
// ---------------------------------------------------------------------------

fn need_finite(what: &str, vals: &[f64]) -> Result<(), String> {
    if vals.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(format!("{what} has a value that is not a finite number"))
    }
}

/// Normalise a saved spin pole, rejecting zero, non-finite or overflowing
/// vectors. `hypot` is used instead of squaring so a large-but-finite pole
/// does not overflow to infinity before it can be normalised.
fn normalize_pole(what: &str, p: [f64; 3]) -> Result<[f64; 3], String> {
    let len = p[0].hypot(p[1]).hypot(p[2]);
    if !p.iter().all(|v| v.is_finite()) || !len.is_finite() || !(len > 0.0) {
        return Err(format!(
            "{what} has a spin pole that is not a finite, non-zero vector"
        ));
    }
    Ok([p[0] / len, p[1] / len, p[2] / len])
}

fn finite_or(v: f64, fallback: f64) -> f64 {
    if v.is_finite() { v } else { fallback }
}

/// Copy the full simulation state into a `SaveFile`.
///
/// Reads only. Fails if a body holds a NaN or infinity in a field that JSON
/// cannot store; the error names the body, so the user can find the cause.
pub fn capture_save(b: &Bodies, app: AppSave) -> Result<SaveFile, String> {
    let mut app = app;
    app.physical_mode = Some(physical_mode());
    app.gas_disk = Some(gas_disk());
    app.disk_drag = Some(disk_drag_enabled());
    app.early_evolution = Some(early_evolution());
    app.inclination_scale = Some(inclination_scale());
    let (bodies, remap) = capture_bodies(b)?;
    let dust = capture_dust(b, &remap)?;
    let rings = capture_rings(b, &remap)?;
    let events = capture_events(b);
    need_finite(
        "the simulation",
        &[
            b.time,
            b.metallicity,
            b.evolution_rate,
            b.stats.energy0,
            b.stats.energy_offset,
        ],
    )?;
    Ok(SaveFile {
        format: SAVE_FORMAT.to_string(),
        version: SAVE_VERSION,
        saved_unix: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        sim: SimSave {
            time: b.time,
            next_id: b.next_id,
            metallicity: b.metallicity,
            rng_state: b.rng.s,
            sn_kicks: b.sn_kicks,
            mass_transfer: b.mass_transfer,
            evolution_rate: b.evolution_rate,
            disk_gas_until: b.disk_gas_until.is_finite().then_some(b.disk_gas_until),
            disk_gas_host: b.disk_gas_host,
            inner_disk: b.inner_disk,
            stats: capture_stats(&b.stats),
            bodies,
            dust,
            rings,
            events,
        },
        app,
    })
}

/// The live bodies, plus a map from old index to new index (`usize::MAX` for dead bodies).
fn capture_bodies(b: &Bodies) -> Result<(Vec<BodySave>, Vec<usize>), String> {
    let n = b.len();
    let mut remap = vec![usize::MAX; n];
    let mut bodies: Vec<BodySave> = Vec::with_capacity(n);
    for i in (0..n).filter(|&i| !b.dead[i]) {
        let what = format!("body #{}", b.id[i]);
        need_finite(
            &what,
            &[
                b.x[i],
                b.y[i],
                b.vx[i],
                b.vy[i],
                b.z[i],
                b.vz[i],
                b.m[i],
                b.r[i],
                b.bulk_density[i],
                b.core_frac[i],
                b.temp_k[i],
                b.spin[i],
                b.spin_x[i],
                b.spin_y[i],
                b.age_gyr[i],
                b.m_init[i],
            ],
        )?;
        let pole = match b.pole[i] {
            Some(p) => Some(normalize_pole(&what, p)?),
            None => None,
        };
        remap[i] = bodies.len();
        bodies.push(capture_body(b, i, pole));
    }
    Ok((bodies, remap))
}

fn capture_body(b: &Bodies, i: usize, pole: Option<[f64; 3]>) -> BodySave {
    BodySave {
        id: b.id[i],
        name: b.name[i].clone(),
        kind: kind_to_str(b.kind[i]).to_string(),
        origin: origin_to_str(b.origin[i]).to_string(),
        class: class_to_str(b.class[i]).to_string(),
        x: b.x[i],
        y: b.y[i],
        vx: b.vx[i],
        vy: b.vy[i],
        z: b.z[i],
        vz: b.vz[i],
        m: b.m[i],
        r: b.r[i],
        imm: b.imm[i].is_finite().then_some(b.imm[i]),
        dtl: b.dtl[i].is_finite().then_some(b.dtl[i]),
        bulk_density: b.bulk_density[i],
        core_frac: b.core_frac[i],
        temp_k: b.temp_k[i],
        spin: b.spin[i],
        spin_x: b.spin_x[i],
        spin_y: b.spin_y[i],
        pole,
        age_gyr: b.age_gyr[i],
        m_init: b.m_init[i],
        rung: b.rung[i],
        coalesce_counter: b.coalesce_counter[i],
        comet_grains: b.comet_grains[i],
        disrupting: b.disrupting[i],
        rlof: b.rlof[i],
    }
}

/// The dust fields whose primary survived, with the primary index remapped.
fn capture_dust(b: &Bodies, remap: &[usize]) -> Result<Vec<DustSave>, String> {
    let mut dust = Vec::with_capacity(b.dust_fields.len());
    for f in &b.dust_fields {
        let primary = match remap.get(f.primary) {
            Some(&p) if p != usize::MAX => p,
            _ => continue, // The primary is gone: the field has no anchor.
        };
        need_finite("a dust field", &[f.extent_gm])?;
        let grains = f
            .grains
            .iter()
            .map(capture_grain)
            .collect::<Result<Vec<_>, _>>()?;
        dust.push(DustSave {
            primary,
            extent_gm: f.extent_gm,
            version: f.version,
            grains,
        });
    }
    Ok(dust)
}

/// The ring groups whose planet survived, with the primary index remapped.
fn capture_rings(b: &Bodies, remap: &[usize]) -> Result<Vec<RingSave>, String> {
    let mut rings = Vec::with_capacity(b.rings.len());
    for r in &b.rings {
        let primary = match remap.get(r.primary) {
            Some(&p) if p != usize::MAX => p,
            _ => continue,
        };
        need_finite(
            "a ring group",
            &[r.r_in, r.r_out, r.normal[0], r.normal[1], r.normal[2]],
        )?;
        if !(r.r_in > 0.0) || !(r.r_out > r.r_in) {
            return Err("a ring group has an invalid radial band".to_string());
        }
        let normal = normalize_pole("a ring group", r.normal)?;
        if !(r.opacity.is_finite() && (0.0..=1.0).contains(&r.opacity))
            || !r.color.iter().all(|v| v.is_finite())
        {
            return Err("a ring group has an invalid opacity or colour".to_string());
        }
        rings.push(RingSave {
            primary,
            r_in: r.r_in,
            r_out: r.r_out,
            normal,
            opacity: r.opacity,
            color: r.color,
        });
    }
    Ok(rings)
}

/// One grain as `x y vx vy mass size ttl z vz`; an infinite lifetime becomes `f64::MAX`.
fn capture_grain(g: &Grain) -> Result<Vec<f64>, String> {
    need_finite("a dust grain", &[g.x, g.y, g.vx, g.vy, g.mass, g.size_um])?;
    let ttl = if g.ttl.is_finite() {
        g.ttl as f64
    } else {
        f64::MAX
    };
    Ok(vec![
        g.x, g.y, g.vx, g.vy, g.mass, g.size_um, ttl, g.z, g.vz,
    ])
}

fn capture_events(b: &Bodies) -> Vec<EventSave> {
    b.events
        .iter()
        .map(|e| EventSave {
            time: finite_or(e.time, 0.0),
            kind: event_to_str(e.kind).to_string(),
            text: e.text.clone(),
            x: finite_or(e.x, 0.0),
            y: finite_or(e.y, 0.0),
        })
        .collect()
}

fn capture_stats(s: &Stats) -> StatsSave {
    StatsSave {
        merges: s.merges,
        impacts: s.impacts,
        tidal: s.tidal,
        escaped: s.escaped,
        steps: s.steps,
        last_nsub: s.last_nsub,
        max_rung: s.max_rung,
        energy0: s.energy0,
        energy_offset: s.energy_offset,
        coalesces: s.coalesces,
        bounces: s.bounces,
        ejected_mass: s.ejected_mass,
        disk_mass: s.disk_mass,
        hit_runs: s.hit_runs,
    }
}

/// Replace `b` with the state in `f`.
///
/// The file is checked while a new `Bodies` is built. If anything is wrong,
/// the function returns an error and `b` is **not** changed. After the swap,
/// accelerations are recomputed once. The energy baseline from the file is
/// kept, so the drift display continues where it stopped.
///
/// This restores simulation state only: the process-wide switches in
/// `AppSave` are applied by the caller with `apply_saved_switches`, so a
/// library restore never mutates global state as a side effect.
pub fn restore_save(b: &mut Bodies, f: &SaveFile) -> Result<(), String> {
    *b = restore_save_into(f)?;
    Ok(())
}

/// Build a `Bodies` from a save without touching the live one.
///
/// `load_game` uses this so validation, restoration and the O(n²) acceleration
/// pass all run **before** the bodies lock is taken; the old `restore_save`
/// did the whole job under the lock and stalled the physics thread for a large
/// file. The live state is replaced only after this returns `Ok`.
pub fn restore_save_into(f: &SaveFile) -> Result<Bodies, String> {
    check_save_header(f)?;
    let s = &f.sim;
    let mut nb = Bodies::with_capacity(s.bodies.len());
    restore_bodies(&mut nb, s)?;
    restore_sim_settings(&mut nb, s);
    restore_events(&mut nb, s)?;
    restore_dust(&mut nb, s)?;
    restore_rings(&mut nb, s)?;
    nb.parent_cache_valid = false;
    compute_accel(&mut nb);
    // Version 13 changed the energy diagnostic to the source-mass convention
    // (rubble tracers scaled by `RUBBLE_GRAV_FRAC` in both KE and PE). Older
    // files carry a baseline in the old convention; rebase it so the drift
    // plot starts from zero instead of showing a convention jump.
    if f.version < 13 {
        rebase_energy(&mut nb);
    }
    Ok(nb)
}

/// Apply the app-level physics switches recorded in a save.
///
/// Separate from `restore_save` on purpose: the switches are process-global,
/// and tests restore saves while running in parallel, so a restore must not
/// flip them. The app calls this once after a successful `restore_save`.
/// Absent (older saves) or non-finite values leave the current setting alone.
pub fn apply_saved_switches(a: &AppSave) {
    if let Some(v) = a.physical_mode {
        set_physical_mode(v);
    }
    if let Some(v) = a.gas_disk {
        set_gas_disk(v);
    }
    if let Some(v) = a.disk_drag {
        set_disk_drag(v);
    }
    if let Some(v) = a.early_evolution {
        set_early_evolution(v);
    }
    if let Some(v) = a.inclination_scale.filter(|v| v.is_finite()) {
        set_inclination_scale(v);
    }
}
/// Reject files that are not saves, are too new, or are empty or too large.
fn check_save_header(f: &SaveFile) -> Result<(), String> {
    if f.format != SAVE_FORMAT {
        return Err("this file is not an n-body save".to_string());
    }
    if f.version > SAVE_VERSION {
        return Err(format!(
            "this save has format version {} but this program reads up to {}",
            f.version, SAVE_VERSION
        ));
    }
    let s = &f.sim;
    if s.bodies.is_empty() {
        return Err("the save has no bodies".to_string());
    }
    check_body_count(s.bodies.len())?;
    need_finite(
        "the simulation",
        &[
            s.time,
            s.metallicity,
            s.stats.energy0,
            s.stats.energy_offset,
        ],
    )
}

/// Reject a body count this build cannot hold.
///
/// Kept separate from `check_save_header` so the boundary can be tested
/// without materialising a 256 000-entry save, and public so a caller can
/// reject an oversized file from its metadata before parsing it.
pub fn check_body_count(count: usize) -> Result<(), String> {
    if count > SAVE_MAX_BODIES {
        return Err(format!(
            "the save has {count} bodies but this build supports at most {SAVE_MAX_BODIES}"
        ));
    }
    Ok(())
}

/// Reject a save file larger than this build will read.
///
/// Kept separate from `read_save` so the boundary can be tested without
/// writing a multi-gigabyte file.
pub fn check_save_size(bytes: u64) -> Result<(), String> {
    if bytes > SAVE_MAX_BYTES {
        return Err(format!(
            "the save is {bytes} bytes but this build reads at most {SAVE_MAX_BYTES}"
        ));
    }
    Ok(())
}

/// Rebuild every body, checking values and id uniqueness as it goes.
fn restore_bodies(nb: &mut Bodies, s: &SimSave) -> Result<(), String> {
    let mut seen: HashSet<u64> = HashSet::with_capacity(s.bodies.len());
    let mut max_id = 0u64;
    for bs in &s.bodies {
        let what = format!("body #{}", bs.id);
        need_finite(
            &what,
            &[
                bs.x,
                bs.y,
                bs.vx,
                bs.vy,
                bs.z,
                bs.vz,
                bs.m,
                bs.r,
                bs.bulk_density,
                bs.spin,
                bs.spin_x,
                bs.spin_y,
                bs.age_gyr,
                bs.m_init,
            ],
        )?;
        if !(bs.m > 0.0) || !(bs.r > 0.0) {
            return Err(format!("{what} has a mass or radius that is not valid"));
        }
        if !seen.insert(bs.id) {
            return Err(format!("{what} appears twice"));
        }
        max_id = max_id.max(bs.id);
        restore_body(nb, bs)?;
    }
    nb.next_id = s.next_id.max(max_id.saturating_add(1));
    Ok(())
}

/// Push one saved body, defaulting optional fields that are missing or not finite.
fn restore_body(nb: &mut Bodies, bs: &BodySave) -> Result<(), String> {
    let kind = kind_from_str(&bs.kind)?;
    let i = nb.push(bs.x, bs.y, bs.vx, bs.vy, bs.m, kind);
    nb.z[i] = bs.z;
    nb.vz[i] = bs.vz;
    nb.id[i] = bs.id;
    nb.name[i] = bs.name.clone();
    nb.origin[i] = origin_from_str(&bs.origin)?;
    nb.class[i] = class_from_str(&bs.class)?;
    nb.r[i] = bs.r;
    nb.imm[i] = bs.imm.filter(|v| v.is_finite()).unwrap_or(0.0);
    nb.dtl[i] = bs.dtl.filter(|v| v.is_finite()).unwrap_or(f64::INFINITY);
    nb.bulk_density[i] = bs.bulk_density;
    nb.core_frac[i] = bs.core_frac.clamp(0.0, 1.0);
    nb.temp_k[i] = if bs.temp_k.is_finite() {
        bs.temp_k.max(0.0)
    } else {
        0.0
    };
    nb.spin[i] = bs.spin;
    nb.spin_x[i] = bs.spin_x;
    nb.spin_y[i] = bs.spin_y;
    nb.pole[i] = match bs.pole {
        Some(p) => Some(normalize_pole(&format!("body #{}", bs.id), p)?),
        None => None,
    };
    nb.age_gyr[i] = bs.age_gyr;
    nb.m_init[i] = bs.m_init;
    nb.rung[i] = bs.rung.min(MAX_RUNG);
    nb.coalesce_counter[i] = bs.coalesce_counter;
    nb.comet_grains[i] = bs.comet_grains;
    nb.disrupting[i] = bs.disrupting;
    nb.rlof[i] = bs.rlof;
    Ok(())
}

/// Clock, RNG, stellar-evolution options and the statistics counters.
fn restore_sim_settings(nb: &mut Bodies, s: &SimSave) {
    nb.time = s.time;
    nb.metallicity = s.metallicity;
    nb.rng = XorShift {
        s: s.rng_state.max(1),
    };
    nb.sn_kicks = s.sn_kicks;
    nb.mass_transfer = s.mass_transfer;
    nb.evolution_rate = if s.evolution_rate.is_finite() && s.evolution_rate > 0.0 {
        s.evolution_rate
    } else {
        0.0
    };
    nb.disk_gas_until = s
        .disk_gas_until
        .filter(|v| v.is_finite())
        .unwrap_or(f64::INFINITY);
    nb.disk_gas_host = s.disk_gas_host;
    nb.inner_disk = s
        .inner_disk
        .filter(|d| d.mass.is_finite() && d.mass > 0.0 && d.l.iter().all(|v| v.is_finite()));
    nb.stats = Stats {
        merges: s.stats.merges,
        impacts: s.stats.impacts,
        tidal: s.stats.tidal,
        escaped: s.stats.escaped,
        steps: s.stats.steps,
        last_nsub: s.stats.last_nsub,
        max_rung: s.stats.max_rung,
        energy0: s.stats.energy0,
        energy_offset: s.stats.energy_offset,
        coalesces: s.stats.coalesces,
        bounces: s.stats.bounces,
        ejected_mass: s.stats.ejected_mass,
        disk_mass: s.stats.disk_mass,
        hit_runs: s.stats.hit_runs,
    };
}

/// The event log, trimmed to its maximum length.
fn restore_events(nb: &mut Bodies, s: &SimSave) -> Result<(), String> {
    for e in &s.events {
        nb.events.push_back(Event {
            time: e.time,
            kind: event_from_str(&e.kind)?,
            text: e.text.clone(),
            x: e.x,
            y: e.y,
        });
    }
    while nb.events.len() > EVENT_LOG_MAX {
        nb.events.pop_front();
    }
    Ok(())
}

/// The dust fields. Each gets a version stamped with the load epoch, which the
/// renderer compares to find changed fields.
fn restore_dust(nb: &mut Bodies, s: &SimSave) -> Result<(), String> {
    let epoch = LOAD_EPOCH.fetch_add(1, AtomicOrdering::Relaxed);
    for d in &s.dust {
        if d.primary >= nb.len() {
            return Err("a dust field points to a body that is not in the save".to_string());
        }
        need_finite("a dust field", &[d.extent_gm])?;
        let grains = d
            .grains
            .iter()
            .map(|g| restore_grain(g))
            .collect::<Result<Vec<_>, _>>()?;
        nb.dust_fields.push(DustField {
            primary: d.primary,
            extent_gm: d.extent_gm,
            grains,
            version: (epoch << 32) | (d.version & 0xFFFF_FFFF),
        });
    }
    Ok(())
}

/// Visual ring groups (version 7). Indices refer to the already-restored body
/// order. Invalid groups are rejected rather than silently dropped, so a
/// corrupt save cannot half-materialise rings.
fn restore_rings(nb: &mut Bodies, s: &SimSave) -> Result<(), String> {
    for r in &s.rings {
        if r.primary >= nb.len() {
            return Err("a ring group points to a body that is not in the save".to_string());
        }
        need_finite("a ring group", &[r.r_in, r.r_out])?;
        if !(r.r_in > 0.0) || !(r.r_out > r.r_in) {
            return Err("a ring group has an invalid radial band".to_string());
        }
        let normal = normalize_pole("a ring group", r.normal)?;
        if !(r.opacity.is_finite() && (0.0..=1.0).contains(&r.opacity))
            || !r.color.iter().all(|v| v.is_finite())
        {
            return Err("a ring group has an invalid opacity or colour".to_string());
        }
        nb.rings.push(Ring {
            primary: r.primary,
            r_in: r.r_in,
            r_out: r.r_out,
            normal,
            opacity: r.opacity,
            color: r.color,
        });
    }
    Ok(())
}

/// One grain from its saved values: 7 (planar, older saves) or 9 numbers
/// `x y vx vy mass size ttl [z vz]`. An infinite lifetime is stored as a huge number.
fn restore_grain(g: &[f64]) -> Result<Grain, String> {
    if g.len() != 7 && g.len() != 9 {
        return Err("a dust grain has the wrong number of values".to_string());
    }
    need_finite("a dust grain", &g[..6])?;
    let (gz, gvz) = if g.len() == 9 {
        (g[7], g[8])
    } else {
        (0.0, 0.0)
    };
    need_finite("a dust grain", &[gz, gvz])?;
    if !g[6].is_finite() {
        return Err("a dust grain has a lifetime that is not valid".to_string());
    }
    let ttl = if g[6] >= f32::MAX as f64 {
        f32::INFINITY
    } else {
        g[6] as f32
    };
    Ok(Grain {
        x: g[0],
        y: g[1],
        z: gz,
        vx: g[2],
        vy: g[3],
        vz: gvz,
        mass: g[4],
        size_um: g[5],
        ttl,
    })
}

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------

/// Turn user text into a safe file name stem, or `None` if nothing is left.
///
/// Keeps letters, digits, space, `-` and `_`. Everything else (path
/// separators, dots, control characters) is removed, so a name can never
/// leave the `saves/` folder.
pub fn sanitize_save_name(raw: &str) -> Option<String> {
    let s: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | ' '))
        .take(SAVE_NAME_MAX)
        .collect();
    let s = s.trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}

fn save_path(clean_name: &str) -> PathBuf {
    PathBuf::from(SAVE_DIR).join(format!("{clean_name}{SAVE_EXT}"))
}

/// Does a save with this (already clean) name exist?
pub fn save_exists(clean_name: &str) -> bool {
    save_path(clean_name).is_file()
}

/// Write `file` to `saves/<name>.nbody.json`.
///
/// The data goes to a temporary file first and is renamed at the end, so a
/// crash or a full disk cannot destroy an older save with the same name.
pub fn write_save(name: &str, file: &SaveFile) -> Result<PathBuf, String> {
    let clean = sanitize_save_name(name).ok_or("the name is empty")?;
    std::fs::create_dir_all(SAVE_DIR).map_err(|e| format!("cannot make folder: {e}"))?;
    let path = save_path(&clean);
    let tmp = path.with_extension("json.tmp");
    {
        let out = std::fs::File::create(&tmp).map_err(|e| format!("cannot write file: {e}"))?;
        let mut out = std::io::BufWriter::new(out);
        serde_json::to_writer(&mut out, file).map_err(|e| format!("cannot encode save: {e}"))?;
        std::io::Write::flush(&mut out).map_err(|e| format!("cannot write file: {e}"))?;
    }
    std::fs::rename(&tmp, &path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("cannot finish file: {e}")
    })?;
    Ok(path)
}

/// Read and parse `saves/<name>.nbody.json`. Does not change any state.
pub fn read_save(name: &str) -> Result<SaveFile, String> {
    let clean = sanitize_save_name(name).ok_or("the name is empty")?;
    let path = save_path(&clean);
    // Reject an oversized file from its metadata before reading it: the body
    // count check can only run after parsing, and parsing allocates the whole
    // file as a string first.
    let meta = std::fs::metadata(&path).map_err(|e| format!("cannot read file: {e}"))?;
    check_save_size(meta.len())?;
    let bytes = std::fs::read(&path).map_err(|e| format!("cannot read file: {e}"))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("the file is damaged: {e}"))
}

/// Remove `saves/<name>.nbody.json`.
pub fn delete_save(name: &str) -> Result<(), String> {
    let clean = sanitize_save_name(name).ok_or("the name is empty")?;
    std::fs::remove_file(save_path(&clean)).map_err(|e| format!("cannot delete file: {e}"))
}

/// One row of the save list. Only file metadata is read, so listing stays
/// fast even when a save is many megabytes.
#[derive(Clone, Debug)]
pub struct SaveEntry {
    pub name: String,
    pub bytes: u64,
    pub modified: Option<SystemTime>,
}

/// All saves in `SAVE_DIR`, newest first. A missing folder gives an empty list.
pub fn list_saves() -> Vec<SaveEntry> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(SAVE_DIR) else {
        return out;
    };
    for ent in rd.flatten() {
        let fname = ent.file_name().to_string_lossy().into_owned();
        let Some(stem) = fname.strip_suffix(SAVE_EXT) else {
            continue;
        };
        let Ok(meta) = ent.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        out.push(SaveEntry {
            name: stem.to_string(),
            bytes: meta.len(),
            modified: meta.modified().ok(),
        });
    }
    out.sort_by(|a, b| {
        b.modified
            .cmp(&a.modified)
            .then_with(|| a.name.cmp(&b.name))
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_app() -> AppSave {
        AppSave {
            cam: [1.5, -2.5],
            cam_z: 0.0,
            yaw: 0.0,
            pitch: 0.0,
            zoom: 0.7,
            speed: 1.0,
            paused: false,
            seed: "0000000000000abc".to_string(),
            body_count: 0,
            preset: "solar".to_string(),
            systems: 1,
            library_preset: None,
            scenario: None,
            selected: None,
            follow: false,
            show_orbits: true,
            show_debris_orbits: false,
            aging_mult: 1.0,
            physical_mode: None,
            gas_disk: None,
            disk_drag: None,
            early_evolution: None,
            inclination_scale: None,
        }
    }

    #[test]
    fn switches_are_captured_and_old_saves_still_load() {
        let mut a = Bodies::with_capacity(64);
        spawn_solar_system(&mut a);
        let file = capture_save(&a, test_app()).unwrap();
        // The switches are process-global, and this module cannot take the
        // `SimMode` guard, so a parallel test can legitimately flip them between
        // the capture and a re-read. Assert that they were *recorded*; the
        // apply/no-op contract is pinned separately below.
        assert!(file.app.physical_mode.is_some());
        assert!(file.app.gas_disk.is_some());
        assert!(file.app.disk_drag.is_some());
        assert!(file.app.early_evolution.is_some());
        assert!(file.app.inclination_scale.is_some());

        // An old save has none of the five keys.
        let mut v: serde_json::Value = serde_json::to_value(&file).unwrap();
        let app = v["app"].as_object_mut().unwrap();
        for k in [
            "physical_mode",
            "gas_disk",
            "disk_drag",
            "early_evolution",
            "inclination_scale",
            "scenario",
        ] {
            app.remove(k);
        }
        let old: SaveFile = serde_json::from_value(v).unwrap();
        assert!(old.app.physical_mode.is_none() && old.app.inclination_scale.is_none());
        assert!(old.app.scenario.is_none());
        let mut c = Bodies::with_capacity(1);
        restore_save(&mut c, &old).unwrap();
    }

    #[test]
    fn ring_groups_round_trip_and_old_saves_default_to_none() {
        let mut a = Bodies::with_capacity(64);
        spawn_solar_system(&mut a);
        assert!(!a.rings.is_empty(), "the Solar System declares rings");
        let file = capture_save(&a, test_app()).unwrap();
        assert_eq!(file.sim.rings.len(), a.rings.len());
        assert!(
            file.sim
                .rings
                .iter()
                .all(|r| r.primary < file.sim.bodies.len())
        );

        let mut c = Bodies::with_capacity(0);
        restore_save(&mut c, &file).unwrap();
        assert_eq!(c.rings.len(), a.rings.len());
        for (r, q) in a.rings.iter().zip(&c.rings) {
            assert_eq!(r.primary, q.primary);
            assert_eq!(r.r_in.to_bits(), q.r_in.to_bits());
            assert_eq!(r.r_out.to_bits(), q.r_out.to_bits());
            assert!(r.normal.iter().all(|v| v.is_finite()));
            assert!((q.normal[0] - r.normal[0]).abs() < 1e-12);
        }

        // A version-6 file has no `rings` key; serde must leave it empty.
        let mut v: serde_json::Value = serde_json::to_value(&file).unwrap();
        v["sim"].as_object_mut().unwrap().remove("rings");
        let old: SaveFile = serde_json::from_value(v).unwrap();
        let mut d = Bodies::with_capacity(0);
        restore_save(&mut d, &old).unwrap();
        assert!(d.rings.is_empty());
    }

    #[test]
    fn solar_system_round_trips_exactly() {
        let mut a = Bodies::with_capacity(64);
        spawn_solar_system(&mut a);
        let file = capture_save(&a, test_app()).unwrap();
        let json = serde_json::to_string(&file).unwrap();
        let back: SaveFile = serde_json::from_str(&json).unwrap();

        let mut c = Bodies::with_capacity(1);
        restore_save(&mut c, &back).unwrap();

        assert_eq!(a.len(), c.len());
        for i in 0..a.len() {
            assert_eq!(a.id[i], c.id[i]);
            assert_eq!(a.kind[i], c.kind[i]);
            assert_eq!(a.origin[i], c.origin[i]);
            assert_eq!(a.name[i], c.name[i]);
            assert_eq!(a.x[i].to_bits(), c.x[i].to_bits());
            assert_eq!(a.y[i].to_bits(), c.y[i].to_bits());
            assert_eq!(a.vx[i].to_bits(), c.vx[i].to_bits());
            assert_eq!(a.vy[i].to_bits(), c.vy[i].to_bits());
            assert_eq!(a.z[i].to_bits(), c.z[i].to_bits());
            assert_eq!(a.vz[i].to_bits(), c.vz[i].to_bits());
            assert_eq!(a.m[i].to_bits(), c.m[i].to_bits());
            assert_eq!(a.spin[i].to_bits(), c.spin[i].to_bits());
            assert_eq!(a.spin_x[i].to_bits(), c.spin_x[i].to_bits());
            assert_eq!(a.spin_y[i].to_bits(), c.spin_y[i].to_bits());
            match (a.pole[i], c.pole[i]) {
                (Some(p), Some(q)) => {
                    for k in 0..3 {
                        assert!(
                            (p[k] - q[k]).abs() < 1e-12,
                            "pole[{i}][{k}] {} -> {}",
                            p[k],
                            q[k]
                        );
                    }
                }
                (None, None) => {}
                (p, q) => panic!("pole[{i}] changed presence: {p:?} -> {q:?}"),
            }
        }
        assert!(c.next_id >= a.next_id);
        assert_eq!(a.rng.s, c.rng.s);
        assert_eq!(a.stats.energy0.to_bits(), c.stats.energy0.to_bits());
    }

    #[test]
    fn every_origin_survives_the_round_trip() {
        // The name table is the only thing between a saved body and a lost
        // population label: a missing arm would silently reload as `Spawned`.
        let origins = [
            BodyOrigin::Spawned,
            BodyOrigin::AsteroidBelt,
            BodyOrigin::KuiperCold,
            BodyOrigin::KuiperHot,
            BodyOrigin::KuiperResonant,
            BodyOrigin::KuiperScattered,
            BodyOrigin::Trojan,
            BodyOrigin::Hilda,
            BodyOrigin::ImpactDebris,
            BodyOrigin::TidalDebris,
            BodyOrigin::BackgroundDebris,
            BodyOrigin::Comet,
            BodyOrigin::Interstellar,
            BodyOrigin::RoguePlanet,
            BodyOrigin::Centaur,
            BodyOrigin::NearEarth,
            BodyOrigin::Damocloid,
            BodyOrigin::ActiveAsteroid,
            BodyOrigin::InterstellarComet,
            BodyOrigin::IrregularMoon,
            BodyOrigin::MoonEmbryo,
        ];
        let mut a = Bodies::with_capacity(origins.len());
        for &o in &origins {
            let i = a.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
            a.origin[i] = o;
        }
        let file = capture_save(&a, test_app()).unwrap();
        let mut c = Bodies::with_capacity(0);
        restore_save(&mut c, &file).unwrap();
        assert_eq!(c.len(), origins.len());
        for (k, &o) in origins.iter().enumerate() {
            assert_eq!(c.origin[k], o, "origin {o:?} at body {k}");
        }
    }

    /// A version 2 file predates the Centaur/NEO origins and must still load:
    /// everything else about the layout is unchanged.
    #[test]
    fn version_2_files_still_load() {
        let mut a = Bodies::with_capacity(64);
        spawn_solar_system(&mut a);
        let mut file = capture_save(&a, test_app()).unwrap();
        file.version = 2;
        let n = a.len();
        let mut c = Bodies::with_capacity(0);
        restore_save(&mut c, &file).unwrap();
        assert_eq!(c.len(), n);
    }

    /// A version 3 file predates the new small-body origins and must still
    /// load: everything else about the layout is unchanged.
    #[test]
    fn version_3_files_still_load() {
        let mut a = Bodies::with_capacity(64);
        spawn_solar_system(&mut a);
        let mut file = capture_save(&a, test_app()).unwrap();
        file.version = 3;
        let n = a.len();
        let mut c = Bodies::with_capacity(0);
        restore_save(&mut c, &file).unwrap();
        assert_eq!(c.len(), n);
    }

    /// A version 4 file has no `pole` key at all. It must load with every pole
    /// unset, which makes satellite/ring placement fall back to the old
    /// mean-plane/orbital-plane behaviour.
    #[test]
    fn version_4_files_still_load_without_poles() {
        let mut a = Bodies::with_capacity(64);
        spawn_solar_system(&mut a);
        let file = capture_save(&a, test_app()).unwrap();
        let mut v = serde_json::to_value(&file).unwrap();
        v["version"] = serde_json::json!(4);
        for body in v["sim"]["bodies"].as_array_mut().unwrap() {
            body.as_object_mut().unwrap().remove("pole");
        }
        let old: SaveFile = serde_json::from_value(v).unwrap();
        let n = a.len();
        let mut c = Bodies::with_capacity(0);
        restore_save(&mut c, &old).unwrap();
        assert_eq!(c.len(), n);
        assert!(c.pole.iter().all(Option::is_none));
    }

    /// A version 5 file predates the vector spin columns. It must load with
    /// `spin_x = spin_y = 0`, preserving its z-only spin exactly.
    #[test]
    fn version_5_files_load_without_vector_spin() {
        let mut a = Bodies::with_capacity(64);
        spawn_solar_system(&mut a);
        let file = capture_save(&a, test_app()).unwrap();
        let mut v = serde_json::to_value(&file).unwrap();
        v["version"] = serde_json::json!(5);
        for body in v["sim"]["bodies"].as_array_mut().unwrap() {
            body.as_object_mut().unwrap().remove("spin_x");
            body.as_object_mut().unwrap().remove("spin_y");
        }
        let old: SaveFile = serde_json::from_value(v).unwrap();
        let mut c = Bodies::with_capacity(0);
        restore_save(&mut c, &old).unwrap();
        assert_eq!(c.len(), a.len());
        for i in 0..c.len() {
            assert_eq!(c.spin[i], a.spin[i], "z spin[{i}]");
            assert_eq!(c.spin_x[i], 0.0, "spin_x[{i}]");
            assert_eq!(c.spin_y[i], 0.0, "spin_y[{i}]");
        }
    }

    /// Version 10 added the impact mass counters. A v9 file has no such keys
    /// and must load with them at zero; the current version round-trips them.
    #[test]
    fn version_9_files_load_without_collision_counters() {
        let mut a = Bodies::with_capacity(64);
        spawn_solar_system(&mut a);
        a.stats.ejected_mass = 0.25;
        a.stats.disk_mass = 0.1;
        a.stats.hit_runs = 3;
        let file = capture_save(&a, test_app()).unwrap();

        let mut c = Bodies::with_capacity(0);
        restore_save(&mut c, &file).unwrap();
        assert_eq!(c.stats.ejected_mass, 0.25);
        assert_eq!(c.stats.disk_mass, 0.1);
        assert_eq!(c.stats.hit_runs, 3);

        let mut v = serde_json::to_value(&file).unwrap();
        v["version"] = serde_json::json!(9);
        let stats = v["sim"]["stats"].as_object_mut().unwrap();
        for k in ["ejected_mass", "disk_mass", "hit_runs"] {
            stats.remove(k);
        }
        let old: SaveFile = serde_json::from_value(v).unwrap();
        let mut d = Bodies::with_capacity(0);
        restore_save(&mut d, &old).unwrap();
        assert_eq!(d.stats.ejected_mass, 0.0);
        assert_eq!(d.stats.disk_mass, 0.0);
        assert_eq!(d.stats.hit_runs, 0);
    }

    /// A v4 save has no poles. Its rings and new moons fall back to the mean
    /// regular-satellite plane, which is the only way to recover an equatorial
    /// plane for a planet that had one; it is not the old orbital plane once a
    /// regular satellite exists.
    #[test]
    fn version_4_saves_use_the_regular_moon_plane() {
        let mut a = Bodies::with_capacity(64);
        spawn_solar_system(&mut a);
        let file = capture_save(&a, test_app()).unwrap();
        let mut v = serde_json::to_value(&file).unwrap();
        v["version"] = serde_json::json!(4);
        for body in v["sim"]["bodies"].as_array_mut().unwrap() {
            body.as_object_mut().unwrap().remove("pole");
        }
        let old: SaveFile = serde_json::from_value(v).unwrap();
        let mut c = Bodies::with_capacity(0);
        restore_save(&mut c, &old).unwrap();
        assert!(c.pole.iter().all(Option::is_none));

        for (name, lo, hi) in [("Earth", 1.0, 10.0), ("Saturn", 20.0, 35.0)] {
            let p = (0..c.len())
                .find(|&i| c.name[i].as_deref() == Some(name))
                .unwrap_or_else(|| panic!("missing {name}"));
            let n = satellite_plane_normal(&c, p);
            let orbit = planet_orbital_normal(&c, p);
            let dot = (n[0] * orbit[0] + n[1] * orbit[1] + n[2] * orbit[2]).clamp(-1.0, 1.0);
            let angle = dot.acos().to_degrees();
            assert!(
                angle > lo && angle < hi,
                "{name} v4 fallback is {angle:.2}° from its orbit, expected [{lo}, {hi}]"
            );
        }
    }

    /// The iron reservoir is part of the exact-resume contract; a pre-v11 file
    /// has no key and must load with 0.0 ("derive from class/density").
    #[test]
    fn core_fraction_round_trips_and_old_saves_default_to_zero() {
        let mut a = Bodies::with_capacity(1);
        let i = a.push(1.0, 2.0, 0.1, 0.2, 1.0, BodyKind::Planet);
        a.core_frac[i] = 0.31;
        let file = capture_save(&a, test_app()).unwrap();
        assert_eq!(file.sim.bodies[0].core_frac.to_bits(), 0.31f64.to_bits());

        let mut c = Bodies::with_capacity(0);
        restore_save(&mut c, &file).unwrap();
        assert_eq!(c.core_frac[0].to_bits(), 0.31f64.to_bits());

        let mut v: serde_json::Value = serde_json::to_value(&file).unwrap();
        v["sim"]["bodies"][0]
            .as_object_mut()
            .unwrap()
            .remove("core_frac");
        let old: SaveFile = serde_json::from_value(v).unwrap();
        let mut d = Bodies::with_capacity(0);
        restore_save(&mut d, &old).unwrap();
        assert_eq!(d.core_frac[0], 0.0);
    }

    /// The post-impact temperature is part of the exact-resume contract; a
    /// pre-v12 file has no key and must load with 0.0 (unknown/ambient).
    #[test]
    fn temperature_round_trips_and_old_saves_default_to_zero() {
        let mut a = Bodies::with_capacity(1);
        let i = a.push(1.0, 2.0, 0.1, 0.2, 1.0, BodyKind::Planet);
        a.temp_k[i] = 1830.5;
        let file = capture_save(&a, test_app()).unwrap();
        assert_eq!(file.sim.bodies[0].temp_k.to_bits(), 1830.5f64.to_bits());

        let mut c = Bodies::with_capacity(0);
        restore_save(&mut c, &file).unwrap();
        assert_eq!(c.temp_k[0].to_bits(), 1830.5f64.to_bits());

        let mut v: serde_json::Value = serde_json::to_value(&file).unwrap();
        v["sim"]["bodies"][0]
            .as_object_mut()
            .unwrap()
            .remove("temp_k");
        let old: SaveFile = serde_json::from_value(v).unwrap();
        let mut d = Bodies::with_capacity(0);
        restore_save(&mut d, &old).unwrap();
        assert_eq!(d.temp_k[0], 0.0);
    }

    #[test]
    fn vector_spin_round_trips_exactly() {
        let mut a = Bodies::with_capacity(1);
        let i = a.push(1.0, 2.0, 0.1, 0.2, 1.0, BodyKind::Planet);
        a.set_spin_vec(i, [0.25, -0.5, 0.75]);
        let file = capture_save(&a, test_app()).unwrap();
        let mut c = Bodies::with_capacity(0);
        restore_save(&mut c, &file).unwrap();
        assert_eq!(c.spin_x[0].to_bits(), 0.25f64.to_bits());
        assert_eq!(c.spin_y[0].to_bits(), (-0.5f64).to_bits());
        assert_eq!(c.spin[0].to_bits(), 0.75f64.to_bits());
    }

    /// Poles are stored as unit vectors. A non-unit pole is normalised on save
    /// and load; a zero or non-finite pole is refused instead of becoming a
    /// silent fallback to the orbital plane.
    #[test]
    fn saved_poles_are_normalized_and_invalid_ones_are_rejected() {
        let mut a = Bodies::with_capacity(1);
        let i = a.push(1.0, 2.0, 0.1, 0.2, 1.0, BodyKind::Planet);
        a.pole[i] = Some([0.0, 3.0, 4.0]);
        let file = capture_save(&a, test_app()).unwrap();
        assert_eq!(file.sim.bodies[0].pole, Some([0.0, 0.6, 0.8]));

        let mut b = Bodies::with_capacity(1);
        restore_save(&mut b, &file).unwrap();
        let p = b.pole[0].expect("normalised pole survives the restore");
        assert!((p[1] - 0.6).abs() < 1e-12 && (p[2] - 0.8).abs() < 1e-12);

        a.pole[i] = Some([0.0, 0.0, 0.0]);
        assert!(capture_save(&a, test_app()).is_err());
        a.pole[i] = Some([f64::NAN, 0.0, 1.0]);
        assert!(capture_save(&a, test_app()).is_err());

        let mut bad = file.clone();
        bad.sim.bodies[0].pole = Some([0.0, 0.0, 0.0]);
        assert!(restore_save(&mut b, &bad).is_err());
        assert_eq!(b.len(), 1, "a failed restore must not replace the state");
        assert!(b.pole[0].is_some());
    }

    #[test]
    fn newer_version_is_refused_and_state_is_kept() {
        let mut a = Bodies::with_capacity(64);
        spawn_solar_system(&mut a);
        let mut file = capture_save(&a, test_app()).unwrap();
        file.version = SAVE_VERSION + 1;
        let n = a.len();
        assert!(restore_save(&mut a, &file).is_err());
        assert_eq!(a.len(), n);
    }

    #[test]
    fn duplicate_ids_are_refused() {
        let mut a = Bodies::with_capacity(64);
        spawn_solar_system(&mut a);
        let mut file = capture_save(&a, test_app()).unwrap();
        let first = file.sim.bodies[0].id;
        file.sim.bodies[1].id = first;
        assert!(restore_save(&mut a, &file).is_err());
    }

    #[test]
    fn dead_bodies_are_not_saved() {
        let mut a = Bodies::with_capacity(64);
        spawn_solar_system(&mut a);
        let n = a.len();
        a.dead[1] = true;
        let file = capture_save(&a, test_app()).unwrap();
        assert_eq!(file.sim.bodies.len(), n - 1);
    }

    #[test]
    fn names_cannot_leave_the_save_folder() {
        assert_eq!(sanitize_save_name("  my save-1 "), Some("my save-1".into()));
        assert_eq!(
            sanitize_save_name("../../etc/passwd"),
            Some("etcpasswd".into())
        );
        assert_eq!(sanitize_save_name("a/b\\c.d"), Some("abcd".into()));
        assert_eq!(sanitize_save_name("..."), None);
        assert_eq!(sanitize_save_name("   "), None);
    }

    /// The app-level switches are applied by `apply_saved_switches`, never by
    /// `restore_save` (that keeps library restores free of global side
    /// effects). A missing field — every save older than this feature — and a
    /// non-finite inclination must leave the current settings alone.
    #[test]
    fn switches_absent_or_nonfinite_leave_globals_alone() {
        let before = (
            physical_mode(),
            gas_disk(),
            early_evolution(),
            inclination_scale(),
        );
        let mut app = test_app(); // all four fields are None
        app.inclination_scale = Some(f64::NAN);
        apply_saved_switches(&app);
        assert_eq!(physical_mode(), before.0);
        assert_eq!(gas_disk(), before.1);
        assert_eq!(early_evolution(), before.2);
        assert_eq!(inclination_scale().to_bits(), before.3.to_bits());
    }

    /// Version 13 changed the energy diagnostic to the source-mass convention.
    /// A v12 file's baseline is in the old convention and must be rebased on
    /// load, not carried over; a v13 file round-trips it bit-exactly.
    #[test]
    fn v12_energy_baseline_is_rebased() {
        // A small system keeps the diagnostic under `ENERGY_MAX_N` (the Solar
        // System preset exceeds it, so `total_energy` returns `None` there).
        let mut a = Bodies::with_capacity(2);
        a.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        a.push(1.0, 0.0, 0.0, (G * M_SUN_ME).sqrt(), 1.0, BodyKind::Planet);
        rebase_energy(&mut a);
        let mut file = capture_save(&a, test_app()).unwrap();
        file.version = 12;
        file.sim.stats.energy0 = -12345.0;
        file.sim.stats.energy_offset = 7.0;
        let mut c = Bodies::with_capacity(0);
        restore_save(&mut c, &file).unwrap();
        let e = total_energy(&c).expect("finite energy");
        assert!(
            (c.stats.energy0 - e).abs() <= 1e-12 * e.abs().max(1.0),
            "v12 baseline {} was not rebased to {e}",
            c.stats.energy0
        );
        assert_eq!(c.stats.energy_offset, 0.0);

        let file = capture_save(&a, test_app()).unwrap();
        let mut d = Bodies::with_capacity(0);
        restore_save(&mut d, &file).unwrap();
        assert_eq!(d.stats.energy0.to_bits(), a.stats.energy0.to_bits());
        assert_eq!(
            d.stats.energy_offset.to_bits(),
            a.stats.energy_offset.to_bits()
        );
    }

    /// `restore_save_into` builds exactly what `restore_save` installs; the app
    /// uses it so validation, restoration and `compute_accel` run before the
    /// bodies lock is taken.
    #[test]
    fn restore_save_into_matches_restore_save() {
        let mut a = Bodies::with_capacity(2);
        a.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        a.push(1.0, 0.0, 0.0, (G * M_SUN_ME).sqrt(), 1.0, BodyKind::Planet);
        let file = capture_save(&a, test_app()).unwrap();
        let mut via_old = Bodies::with_capacity(0);
        restore_save(&mut via_old, &file).unwrap();
        let via_new = restore_save_into(&file).unwrap();
        assert_eq!(via_old.len(), via_new.len());
        for i in 0..via_old.len() {
            assert_eq!(via_old.x[i].to_bits(), via_new.x[i].to_bits());
            assert_eq!(via_old.vx[i].to_bits(), via_new.vx[i].to_bits());
            assert_eq!(via_old.m[i].to_bits(), via_new.m[i].to_bits());
            assert_eq!(via_old.id[i], via_new.id[i]);
        }
    }

    /// A zero-mass or zero-radius body has no physical trajectory and several
    /// collision/drag paths divide by it; it is refused at load.
    #[test]
    fn zero_mass_or_radius_is_refused() {
        let mut a = Bodies::with_capacity(1);
        a.push(1.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
        let file = capture_save(&a, test_app()).unwrap();
        let mut bad = file.clone();
        bad.sim.bodies[0].m = 0.0;
        let mut out = Bodies::with_capacity(0);
        let err = restore_save(&mut out, &bad).expect_err("zero mass must be refused");
        assert!(err.contains("mass or radius"), "{err}");
        let mut bad_r = file.clone();
        bad_r.sim.bodies[0].r = 0.0;
        assert!(restore_save(&mut out, &bad_r).is_err());
        // A finite, positive body still loads.
        assert!(restore_save(&mut out, &file).is_ok());
    }

    /// The circumplanetary gas deadline is part of the exact-resume contract
    /// (version 14). A v13 file has no key and loads with no deadline, the
    /// pre-v14 behaviour.
    #[test]
    fn disk_gas_window_round_trips_and_old_saves_load_without_one() {
        let mut a = Bodies::with_capacity(2);
        a.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        a.push(1.0, 0.0, 0.0, 1.0, 1.0, BodyKind::Planet);
        a.disk_gas_until = 123.5;
        a.disk_gas_host = Some(a.id[1]);
        let file = capture_save(&a, test_app()).unwrap();
        assert_eq!(file.version, SAVE_VERSION);
        let mut c = Bodies::with_capacity(0);
        restore_save(&mut c, &file).unwrap();
        assert_eq!(c.disk_gas_until.to_bits(), 123.5f64.to_bits());
        assert_eq!(c.disk_gas_host, Some(a.id[1]), "the disk host was lost");

        // A v14 file has the deadline but no host: it loads `None`, the
        // pre-v15 every-host rule.
        let mut v14 = serde_json::to_value(&file).unwrap();
        v14["version"] = serde_json::json!(14);
        v14["sim"].as_object_mut().unwrap().remove("disk_gas_host");
        let old14: SaveFile = serde_json::from_value(v14).unwrap();
        let mut e = Bodies::with_capacity(0);
        restore_save(&mut e, &old14).unwrap();
        assert_eq!(e.disk_gas_until.to_bits(), 123.5f64.to_bits());
        assert!(e.disk_gas_host.is_none());

        let mut v = serde_json::to_value(&file).unwrap();
        v["version"] = serde_json::json!(13);
        v["sim"].as_object_mut().unwrap().remove("disk_gas_until");
        v["sim"].as_object_mut().unwrap().remove("disk_gas_host");
        let old: SaveFile = serde_json::from_value(v).unwrap();
        assert!(old.sim.disk_gas_until.is_none());
        let mut d = Bodies::with_capacity(0);
        restore_save(&mut d, &old).unwrap();
        assert!(
            d.disk_gas_until.is_infinite() && d.disk_gas_until > 0.0,
            "a v13 save must keep the no-cut-off behaviour"
        );
    }

    /// The Roche-interior fluid disk is part of the exact-resume contract
    /// (version 16); a v15 file has no key and loads without one.
    #[test]
    fn inner_disk_round_trips_and_old_saves_load_without_one() {
        let mut a = Bodies::with_capacity(2);
        a.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        a.push(1.0, 0.0, 0.0, 1.0, 1.0, BodyKind::Planet);
        let disk = crate::physics::inner_disk::InnerDisk {
            host: a.id[1],
            mass: 0.0123,
            l: [1e-9, -2e-9, 3.5e-6],
            spawned: 7,
        };
        a.inner_disk = Some(disk);
        let file = capture_save(&a, test_app()).unwrap();
        let mut c = Bodies::with_capacity(0);
        restore_save(&mut c, &file).unwrap();
        assert_eq!(c.inner_disk, Some(disk), "the inner disk was lost");

        let mut v15 = serde_json::to_value(&file).unwrap();
        v15["version"] = serde_json::json!(15);
        v15["sim"].as_object_mut().unwrap().remove("inner_disk");
        let old: SaveFile = serde_json::from_value(v15).unwrap();
        let mut d = Bodies::with_capacity(0);
        restore_save(&mut d, &old).unwrap();
        assert!(d.inner_disk.is_none());
    }

    /// The size check runs from the file's metadata, before the whole file is
    /// read; test the boundary without materialising a giant save.
    #[test]
    fn oversized_saves_are_rejected_before_reading() {
        assert!(check_save_size(SAVE_MAX_BYTES).is_ok());
        assert!(check_save_size(SAVE_MAX_BYTES + 1).is_err());
    }
}
