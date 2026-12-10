//! Curated scenario presets. Unlike the measured library, these are small
//! demonstrations of a process: a Moon-forming giant impact, a migrating
//! giant, mass transfer, stellar death and accretion onto a black hole.
//!
//! Each builder leaves a fully finalised `Bodies` (centre of mass, forces,
//! parent cache, energy baseline and dust). `Scenario::apply` then carries the
//! per-Bodies switches; the UI applies the process-wide switches, speed, pause
//! state and camera focus after the spawn, so a scenario reloads
//! deterministically.

use super::*;

/// Playback and physics switches that make the scenario readable.
#[derive(Clone, Copy, Debug)]
pub struct ScenarioSettings {
    pub speed: f64,
    pub aging_mult: f64,
    pub paused: bool,
    pub gas_disk: bool,
    pub mass_transfer: bool,
    /// Supernova kicks (`Bodies::sn_kicks`). `None` keeps the app's current
    /// setting; `Some` forces it (the core-collapse demo needs the kick).
    pub sn_kicks: Option<bool>,
    pub physical_mode: bool,
    /// Body name to select and follow, if present.
    pub focus: Option<&'static str>,
    /// Close-up framing radius about `focus`, in Earth radii. `None` frames the
    /// whole system, which is right for a scenario about the system: at 1 AU a
    /// planet is a sub-pixel dot, so an encounter the user is meant to watch
    /// needs its own framing.
    pub focus_re: Option<f64>,
    /// A second body to keep in frame with `focus`. The Moon-forming scenario
    /// starts with the Proto-Earth and Theia ~0.9 AU apart; a `focus_re`
    /// close-up would show the founder alone for the whole approach. The pair
    /// fit is the only automatic camera action: the user zooms and changes
    /// speed afterwards. The founder is renamed Earth at the impact, but the
    /// app's selection and framing are by body id, so the camera follows it.
    pub focus_pair: Option<(&'static str, &'static str)>,
    /// Gas drag on circumplanetary debris (`physics::set_disk_drag`). A disk of
    /// rubble only accretes instead of grinding itself up when the eccentricity
    /// the impact leaves behind is damped, which is what the gas does.
    pub disk_drag: bool,
    /// Pre-impact rotation period of the Moon-forming founder, in hours.
    ///
    /// The canonical impact assumes a slowly rotating target (`Some(24.0)`,
    /// the same day the lazy tide initializer gives a planet). A fast-rotator
    /// scenario (Cuk & Stewart 2012) sets 2-3 h instead; that adds a large
    /// amount of spin angular momentum to the pair and must be retuned.
    pub proto_earth_day_hours: Option<f64>,
    /// Keep the stars at their scenario age for the whole run. The Moon-forming
    /// scenario sets it so the Sun stays at its 50 Myr age regardless of the app's
    /// aging multiplier: the default multiplier is already real time, but a
    /// long high-speed disk phase is easier to trust when the clock is pinned.
    pub freeze_aging: bool,
}

impl ScenarioSettings {
    pub const DEFAULT: Self = Self {
        speed: 1.0,
        aging_mult: 1.0,
        // A scenario opens paused so the initial state is visible; the UI's
        // scenario list tells the user to press play. Every scenario inherits
        // this unless it opts into auto-play.
        paused: true,
        gas_disk: false,
        mass_transfer: false,
        sn_kicks: None,
        // Scenarios are curated physics demonstrations, not arcade runs:
        // accelerated tides/PR can circularize an impactor or a tight binary
        // before the process being demonstrated happens. The UI checkbox still
        // lets the user opt into the boosts.
        physical_mode: true,
        focus: None,
        focus_re: None,
        focus_pair: None,
        disk_drag: false,
        proto_earth_day_hours: None,
        freeze_aging: false,
    };
}

impl Default for ScenarioSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A curated scenario.
pub struct Scenario {
    pub slug: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub settings: ScenarioSettings,
    build: fn(&mut Bodies) -> Vec<String>,
}

impl Scenario {
    /// Build the scenario into `b`, replacing its state.
    pub fn spawn(&self, b: &mut Bodies) -> Vec<String> {
        (self.build)(b)
    }

    /// Apply the scenario's physics switches to `b` and return the playback
    /// settings the UI should adopt.
    ///
    /// This is the single place that turns `ScenarioSettings` into simulation
    /// state. Load and Reset both call it, so the two paths cannot drift (the
    /// old code applied the evolution rate before the aging multiplier, which
    /// silently dropped `stellar_death`'s 1e8).
    ///
    /// The process-wide switches (`gas_disk`, `physical_mode`) and the optional
    /// `sn_kicks` override are returned rather than applied here, so library
    /// tests can call this without racing the rest of the suite. The app applies
    /// them after the call; they are not restored when the user leaves the
    /// scenario, and the Advanced checkboxes keep showing their current values.
    pub fn apply(&self, b: &mut Bodies) -> ScenarioRun {
        let s = &self.settings;
        b.mass_transfer = s.mass_transfer;
        let aging_mult = if s.aging_mult.is_finite() {
            s.aging_mult.max(1.0)
        } else {
            1.0
        };
        set_evolution_rate(
            b,
            if s.freeze_aging {
                0.0
            } else {
                evolution_rate_for_aging(aging_mult)
            },
        );
        // The founder's pre-impact day is a scenario input, not a tide default:
        // it is the target's spin L that the impact redistributes. Set it after
        // the spawn (the body exists) and before the first physics step, so the
        // lazy 24 h initializer never sees a zero spin.
        if let Some(hours) = s.proto_earth_day_hours
            && hours.is_finite()
            && hours > 0.0
            && let Some(i) = b
                .name
                .iter()
                .position(|n| matches!(n.as_deref(), Some("Proto-Earth" | "Earth")))
        {
            let spin = spin_for_period(BodyKind::Planet, b.m[i], b.r[i], hours * 3600.0);
            let axis = b.pole[i].unwrap_or([0.0, 0.0, 1.0]);
            b.set_spin_vec(i, [spin * axis[0], spin * axis[1], spin * axis[2]]);
            b.pole[i] = Some(axis);
        }
        ScenarioRun {
            speed: s.speed.clamp(0.01, 100.0),
            aging_mult,
            paused: s.paused,
            mass_transfer: s.mass_transfer,
            sn_kicks: s.sn_kicks,
            gas_disk: s.gas_disk,
            physical_mode: s.physical_mode,
            focus: s.focus,
            focus_re: s.focus_re,
            focus_pair: s.focus_pair,
            disk_drag: s.disk_drag,
            freeze_aging: s.freeze_aging,
        }
    }
}

/// Playback state a scenario load/reset hands back to the app.
#[derive(Clone, Copy, Debug)]
pub struct ScenarioRun {
    pub speed: f64,
    pub aging_mult: f64,
    pub paused: bool,
    pub mass_transfer: bool,
    /// `None` = keep the app's current setting; `Some` = force it.
    pub sn_kicks: Option<bool>,
    /// Process-wide switch the app must apply with `set_gas_disk`.
    pub gas_disk: bool,
    /// Process-wide switch the app must apply with `set_physical_mode`.
    pub physical_mode: bool,
    pub focus: Option<&'static str>,
    /// Close-up framing radius about `focus`, in Earth radii.
    pub focus_re: Option<f64>,
    /// Two-body framing: keep this pair on screen together (see
    /// [`ScenarioSettings::focus_pair`]).
    pub focus_pair: Option<(&'static str, &'static str)>,
    /// Process-wide switch the app must apply with `set_disk_drag`.
    pub disk_drag: bool,
    /// The scenario keeps its stars frozen at their scenario age.
    pub freeze_aging: bool,
}

/// All scenarios, in display order.
pub const SCENARIOS: &[Scenario] = &[
    Scenario {
        slug: "moon_impact",
        name: "Moon-forming impact",
        description: "A Mars-mass Theia hits the young Earth at 45°. Glowing debris builds most of the Moon within a decade; the molten disk inside the Roche limit then feeds it new moonlets for centuries. Speed up after impact.",
        settings: ScenarioSettings {
            // Theia falls in over ~150 days. At 0.25x (about 6 days per wall
            // second) that is a 25-second approach. The app does not change the
            // speed or zoom at the impact; the user controls playback.
            speed: 0.25,
            focus: Some("Proto-Earth"),
            // Frame the founder and Theia together: a 20 R⊕ close-up would show
            // the founder alone until the last step, and the whole point is to
            // see the encounter. The founder is renamed Earth at the impact;
            // the app's selection is by body id, so the camera stays on it.
            focus_pair: Some(("Proto-Earth", "Theia")),
            // The resolved disk is made of rubble: without the gas drag it
            // heats through elastic bounces and rains onto Earth instead of
            // accreting (see `disk_drag` and `MOON_EMBRYO_FRAC`).
            disk_drag: true,
            // Canonical late impact: the target is slowly rotating. Use 2-3 h
            // for the fast-rotator (Cuk & Stewart 2012) branch; it adds a large
            // amount of spin L and needs its own tuning.
            proto_earth_day_hours: Some(24.0),
            // The Sun must stay at 50 Myr through the approach and accretion.
            freeze_aging: true,
            ..ScenarioSettings::DEFAULT
        },
        build: build_moon_impact,
    },
    Scenario {
        slug: "hot_jupiter_migration",
        name: "Hot-Jupiter migration",
        description: "A giant planet spirals inward through a young star's gas disk.",
        settings: ScenarioSettings {
            // A 0.5 Myr star still has a real (age-based) gas disk: disk_level
            // = exp(-0.5/2) = 0.78. Gap-opening (Type II) migration from 3 AU
            // takes a few 10⁵ yr; migration runs on the stellar-evolution
            // clock, which also disperses the disk, so a 10⁴ aging multiplier
            // compresses both together into ~40 yr of simulated time (the disk
            // ages ~0.4 Myr meanwhile). 16x gives a ~40 s demo. The forced
            // `gas_disk` switch is not needed, and the age-based disk is the
            // physical one.
            speed: 16.0,
            aging_mult: 1e4,
            gas_disk: false,
            focus: Some("Giant"),
            ..ScenarioSettings::DEFAULT
        },
        build: build_hot_jupiter,
    },
    Scenario {
        slug: "algol_transfer",
        name: "Algol-type mass transfer",
        description: "A compact Algol-type binary: the evolved donor overflows its Roche lobe onto a main-sequence companion.",
        settings: ScenarioSettings {
            // Roche-lobe transfer runs on the stellar-evolution clock: its rapid
            // phase is capped by the donor's thermal (Kelvin–Helmholtz) rate,
            // ~1.4e-7 M☉/yr, so it takes a few Myr. A 3×10⁶ aging multiplier
            // compresses it into ~200 simulated days, ~16 s at 0.25x.
            speed: 0.25,
            aging_mult: 3e6,
            mass_transfer: true,
            focus: Some("Donor"),
            ..ScenarioSettings::DEFAULT
        },

        build: build_algol,
    },
    Scenario {
        slug: "stellar_death",
        name: "Stellar death",
        description: "A Sun-like red giant swells, swallows its inner planet and sheds its envelope as a white dwarf; the outer planet's orbit widens as the star loses mass.",
        settings: ScenarioSettings {
            speed: 1.0,
            aging_mult: 1e8,
            focus: Some("Sun"),
            // Frame ~2 AU so the planetary-nebula shell (launched at the AGB
            // envelope radius, ~1.5 AU) is in view from the start.
            focus_re: Some(2.0 * AU_KM / LEN_KM / R_EARTH_GM),
            ..ScenarioSettings::DEFAULT
        },
        build: build_stellar_death,
    },
    Scenario {
        slug: "black_hole_accretion",
        name: "Black-hole accretion",
        description: "An aging giant overflows its Roche lobe onto a 10 M☉ black hole, which swallows the gas below its Eddington limit.",
        settings: ScenarioSettings {
            // The donor's growth up the asymptotic giant branch drives the
            // transfer, so it runs on the evolution clock: a 3×10⁷ aging
            // multiplier strips the envelope in ~10 simulated years (~40 s at
            // 4x). The hole accretes below its Eddington rate throughout.
            speed: 4.0,
            aging_mult: 3e7,
            mass_transfer: true,
            focus: Some("Donor"),
            ..ScenarioSettings::DEFAULT
        },
        build: build_black_hole_accretion,
    },
    Scenario {
        slug: "core_collapse_supernova",
        name: "Core-collapse supernova",
        description: "An 18 M☉ red supergiant ends its life in a Type II supernova, leaving a neutron star and setting a wide companion loose.",
        settings: ScenarioSettings {
            speed: 1.0,
            aging_mult: 1e5,
            sn_kicks: Some(true),
            focus: Some("Progenitor"),
            ..ScenarioSettings::DEFAULT
        },
        build: build_core_collapse_supernova,
    },
    Scenario {
        slug: "giant_instability",
        name: "Giant-planet instability",
        description: "Three packed giants scatter onto eccentric orbits.",
        settings: ScenarioSettings {
            speed: 4.0,
            // Follow the middle giant: it takes the first strong kick (its a
            // drops from 1.35 to ~1.1 AU and e reaches ~0.35 within ~2 yr).
            // Following the innermost pair member showed almost no motion.
            focus: Some("Giant B"),
            ..ScenarioSettings::DEFAULT
        },
        build: build_giant_instability,
    },
    Scenario {
        slug: "stellar_flyby",
        name: "Stellar flyby",
        description: "A solar-mass star passes through the outer system and throws a wide-orbit giant onto a highly eccentric orbit.",
        settings: ScenarioSettings {
            // The star reaches periastron about six years in; at 4x
            // (100 days per wall second) that is a ~20 s approach.
            speed: 4.0,
            focus: Some("Giant"),
            // Frame the giant and the incoming star together: the system-wide
            // fit leaves both as dots, and a close-up would not show the
            // approach.
            focus_pair: Some(("Giant", "Passing star")),
            ..ScenarioSettings::DEFAULT
        },
        build: build_stellar_flyby,
    },
];

pub fn all_scenarios() -> &'static [Scenario] {
    SCENARIOS
}

pub fn find_scenario(slug: &str) -> Option<&'static Scenario> {
    SCENARIOS.iter().find(|s| s.slug == slug)
}

fn finish(b: &mut Bodies) {
    recenter_com(b);
    compute_accel(b);
    rebase_energy(b);
    b.refresh_parent_cache();
    lock_despun_planets(b);
    // Every preset star gets its Skumanich rotation; a zero-spin scenario star
    // is not physical and would leave the tidal model starting from rest.
    for i in 0..b.len() {
        if matches!(b.kind[i], BodyKind::Star | BodyKind::BrownDwarf) {
            super::spawn::binary::spin_new_stellar_body(b, i);
        }
    }
    dust::init_fields(b, None);
}

// ---- Moon-forming disk -----------------------------------------------------

/// Total disk mass the giant impact leaves in orbit, in Earth masses. The
/// canonical Moon-forming disk is one to two lunar masses; 0.0246 M⊕ is
/// 2.0 M_Moon, the upper end of that range, which is what lets the resolved
/// disk assemble a nearly lunar Moon out of a small seed.
const MOON_DISK_MASS: f64 = 0.0246;

/// Smallest impact-debris mass the seeder will resolve, in Earth masses. Below
/// this there is not enough material to assemble a Moon out of, so the impact
/// is left alone (and retried on a later one) rather than staged.
const MOON_DISK_MIN: f64 = 0.005;

/// Share of the disk mass placed in the protolunar embryo the Moon grows from
/// (0.26 of 2 M_Moon ≈ 0.52 M_Moon). The resolved disk needs a nucleus: it has
/// no way to assemble one from tracers alone (see `disk_drag`), and the disk
/// settles into one oligarchic clump per annulus, so a smaller seed never
/// reaches lunar mass. At this share the Moon accretes ~40-50 % of its final
/// mass from the disk, ending near 0.9-1.1 M_Moon depending on the staging.
const MOON_EMBRYO_FRAC: f64 = 0.26;

/// Number of tracer bodies used to sample the unresolved disk. Kept below
/// `PAR_DIRECT_MIN` so the scenario does not contaminate the parallel test
/// suite's rayon pool.
const MOON_DISK_TRACERS: usize = 120;

/// Radial range of the disk, in Earth radii. The inner edge sits just outside
/// the fluid Roche limit (~2.9 R⊕ at 3.34 g/cm³), and the outer edge is the
/// canonical ~8 R⊕: the embryo at 3.5-5.5 R⊕ sweeps it and the finished Moon
/// stays at the canonical 3-5 R⊕ instead of being stranded wide.
pub(super) const MOON_DISK_R_MIN_RE: f64 = 3.2;
const MOON_DISK_R_MAX_RE: f64 = 8.0;

/// Bulk density of the disk in g/cm³: Earth-mantle material, which is what a
/// giant-impact disk is made of and what leaves the finished Moon at its real
/// 3.34. A *fixed* density is also what keeps the Roche limit small enough for
/// the disk to coalesce: the planet mass–radius law inflates small bodies
/// until `inside_common_roche` blocks every merge.
const MOON_DISK_DENSITY: f64 = MANTLE_DENSITY_GCC;

/// Earth's post-impact rotation period. The 5 h day is the canonical outcome
/// of the Moon-forming impact (Stevenson 1987; Canup 2004).
const MOON_IMPACT_DAY_HOURS: f64 = 5.0;

/// Fallback obliquity when the impact leaves no usable spin axis. The disk
/// plane is normally the Earth's post-impact equator, derived from the
/// pair-relative impact angular momentum, not this present-day value.
const MOON_IMPACT_OBLIQUITY_DEG: f64 = 23.5;

/// Proto-Earth mass (M⊕). Present Earth+Moon is 1.0123 M⊕; this keeps the
/// final system within ~4-5 % of it after the impact's escaping debris (the
/// 45° realisation measures 1.059 M⊕). Lowering it to ~0.91 would close that
/// gap, but would re-open the impact/disk calibration; the Moon-forming
/// targets are the 45° geometry and the disk, so the proto mass is left at
/// the value the disk calibration was built on.
const MOON_IMPACT_PROTO_EARTH: f64 = 0.950_0;

/// Earth's orbital phase at t = 0, tuned for the canonical 45° giant impact.
/// The prograde side is chosen so the pair's angular momentum is prograde. The
/// exact two-body contact solve measures b ≈ 0.707 (45.0°) and ~1.12 v_esc,
/// and `impact_table` gives a ~1.7 M_Moon disk. The previous point sat at
/// b ≈ 0.556 (33.8°) and gave a ~1.17 M_Moon disk. The 45° point needs the
/// lower Theia e below, not just a phase change: at e = 0.16 the same angle is
/// a v ≈ 1.49 impact with only a ~1.0 M_Moon disk.
const MOON_IMPACT_EARTH_PHASE: f64 = 2.592_86;

/// Theia's orbit: a Mars-class impactor on a crossing orbit, tuned for the
/// canonical ~1.0-1.2 v_esc encounter (Canup 2004). These are the planar
/// targeting base's elements; the tilted encounter re-propagates Theia from
/// the contact state and its actual osculating orbit is a ≈ 1.12 AU,
/// e ≈ 0.19.
const MOON_IMPACT_THEIA_A_AU: f64 = 1.1;
const MOON_IMPACT_THEIA_E: f64 = 0.14;

/// Step budget for the staged Moon-forming disk. The physical default is a
/// 60-step release (~6 days) and 8 000 accretion steps (~2.3 years); the
/// compressed budget keeps the fast tests quick.
#[derive(Clone, Copy, Debug)]
pub struct MoonDiskTiming {
    pub disk_steps: u32,
    pub accrete_steps: u32,
}

impl MoonDiskTiming {
    /// Physical formation: the disk is assembled within days of the impact
    /// (60 release steps ≈ 6 days — it is already there, the release is a
    /// visual device), and the N-body accretion runs for ~2.3 years
    /// (8 000 steps), which is when the gas has drained the disk and the
    /// leftover solids are swept up. The stage then ends and the Moon recedes
    /// normally; the ignored end-to-end test advances another ~30 years to
    /// prove the outcome is stable.
    ///
    /// The window is deliberately not the canonical 10–100 years: the resolved
    /// tracers are twice the embryo's mass, and stretching the drain over
    /// decades either drags the assembled Moon into Earth (fast drain) or
    /// strands a dense ring that torques it in (slow drain). Measured: the Moon
    /// falls into Earth at ~60 years with a 95-year window. The live
    /// (unstaged) path follows the same logic: its sub-grid completion runs at
    /// the named nucleus's isolation mass (typically ~1.5–2 years), while the
    /// physical gas lifetime may still be decades; waiting for the gas end
    /// drains the bound disk and leaves a pebble-only Moon.
    pub const PHYSICAL: Self = Self {
        disk_steps: 60,
        accrete_steps: 8_000,
    };
    /// Fast-test budget: 60 steps ≈ 6 days of release + 1,200 steps ≈ 125 days
    /// of accretion.
    pub const COMPRESSED: Self = Self {
        disk_steps: 60,
        accrete_steps: 1_200,
    };
}

impl Default for MoonDiskTiming {
    fn default() -> Self {
        Self::PHYSICAL
    }
}

/// One body the staged disk will spawn, stored relative to Earth: semi-major
/// axis (Gm), orbital phase, the small plane tilt `push_circular_about` takes,
/// and mass (M⊕).
#[derive(Clone)]
struct DiskSpec {
    a: f64,
    phi: f64,
    tilt: (f64, f64),
    m: f64,
}

/// A one-shot, stepwise resolution of the impact debris into a circumplanetary
/// disk. Owned by `Bodies::moon_seed`; `moon_condense` advances it once per
/// base physics step and clears it when the disk is complete.
#[derive(Clone)]
pub struct MoonSeed {
    earth_id: u64,
    /// Steps still to release.
    steps_left: u32,
    /// Total steps the disk was planned for.
    steps_total: u32,
    /// Total accretion steps planned.
    accrete_total: u32,
    /// Accretion steps left before the sub-grid completion.
    accrete_left: u32,
    /// Protolunar embryo: its orbit and final mass.
    embryo: DiskSpec,
    embryo_mass: f64,
    embryo_id: Option<u64>,
    /// One entry per tracer, in release order.
    tracers: Vec<DiskSpec>,
    next_tracer: usize,
    /// Tracers released per step.
    per_step: usize,
    /// Ids of the debris the disk is made from, most disk-like first. Frozen
    /// at planning: the fragments sit on e≈1 orbits whose `bound` flag flips
    /// inside a single step, so re-deriving the budget on the first slice
    /// would abandon the stage and leave no Moon at all.
    claim: Vec<u64>,
    /// Ids of the remaining bound debris, which reaccretes onto Earth on the
    /// first slice (a leftover lunar-mass planetesimal in orbit ploughs
    /// through the resolved disk). Unbound ejecta is not listed and escapes.
    fallback: Vec<u64>,
    /// Disk plane normal (Earth's post-impact equator).
    normal: [f64; 3],
    /// Total mass the disk claims from the debris. Updated to the actually
    /// claimed mass by the first slice.
    disk_mass: f64,
    /// The debris has been trimmed and the unclaimed remainder returned to
    /// Earth (done on the first slice, not at planning, so the paused frame
    /// still shows the real debris field).
    trimmed: bool,
    /// `claimed / planned disk mass`; 1 unless debris was lost before the
    /// first slice.
    scale: f64,
}

impl Scenario {
    /// Resolve the sparse impact debris of the Moon-forming scenario into a
    /// dense circumplanetary disk and grow the Moon.
    ///
    /// This is the immediate form: it plans the disk and runs every release
    /// slice at once. The staged path (kept for tests and the sub-grid
    /// completion) uses [`Scenario::start_after_impact`] so the disk condenses
    /// over the physical [`MoonDiskTiming::PHYSICAL`] steps instead of
    /// appearing whole; the same disk mass and population result. The app
    /// itself uses the live disk the collision model produces.
    ///
    /// Returns false when the scenario has no Earth, no impact debris to
    /// resolve, or the disk has already been staged (a second call would
    /// build a second Moon).
    pub fn seed_after_impact(&self, b: &mut Bodies, seed: u128) -> bool {
        self.seed_after_impact_with_timing(b, seed, MoonDiskTiming::PHYSICAL)
    }

    /// The instant form with an explicit step budget. Tests use
    /// [`MoonDiskTiming::COMPRESSED`] so the fast suite stays fast.
    pub fn seed_after_impact_with_timing(
        &self,
        b: &mut Bodies,
        seed: u128,
        timing: MoonDiskTiming,
    ) -> bool {
        if !self.start_after_impact_with_timing(b, seed, timing) {
            return false;
        }
        // Release every slice; the caller's advance loop runs the accretion.
        while b.moon_seed.as_ref().is_some_and(|s| s.steps_left > 0) {
            moon_condense(b);
        }
        // The instant form hands the released disk to the caller; drop the
        // stage so the app's accretion countdown does not run twice.
        b.moon_seed = None;
        true
    }

    /// Plan the disk's release and store it in `Bodies::moon_seed`. This call
    /// does not edit the bodies (apart from folding the analytic inner disk
    /// back into Earth); it only records the plan, so a caller can inspect the
    /// real impact debris field before the condensation begins.
    ///
    /// The claimed mass is removed from the debris on the first slice (an
    /// `ImpactDebris` body that loses only part of its mass contributes the
    /// rest to Earth), and the unclaimed remainder reaccretes onto the
    /// proto-Earth (mass, momentum and centre of mass conserved). That
    /// reaccretion is a sub-grid approximation, but the alternative — leaving
    /// the remainder in orbit — puts a lunar-mass planetesimal through the
    /// resolved disk and grinds it down.
    pub fn start_after_impact(&self, b: &mut Bodies, seed: u128) -> bool {
        self.start_after_impact_with_timing(b, seed, MoonDiskTiming::PHYSICAL)
    }

    /// Plan the disk with an explicit step budget. The staged path uses the
    /// default (physical) timing; tests use [`MoonDiskTiming::COMPRESSED`].
    pub fn start_after_impact_with_timing(
        &self,
        b: &mut Bodies,
        seed: u128,
        timing: MoonDiskTiming,
    ) -> bool {
        if self.slug != "moon_impact" || b.moon_seed.is_some() {
            return false;
        }
        // A second call would eat the first disk: the tracers carry the same
        // `ImpactDebris` origin, so they would be consumed and a second body
        // named "Moon" created. The scenario is staged once per world.
        if b.origin.contains(&BodyOrigin::MoonEmbryo) {
            return false;
        }
        // The founder is named `Proto-Earth` until the giant impact renames it
        // `Earth` (see `collisions::promote_founder_name`). Accept either
        // spelling so the staged API works before and after the impact.
        let Some(earth) = b
            .name
            .iter()
            .position(|n| matches!(n.as_deref(), Some("Earth" | "Proto-Earth")))
            .filter(|&i| !b.dead[i])
        else {
            return false;
        };
        let earth_id = b.id[earth];

        // Take the canonical disk mass from the debris, most disk-like first:
        // the most circular bound fragment is the closest to the disk this
        // replaces, and the e≈1 plungers are claimed last. The claim and the
        // reaccretion list are frozen here by id — the `bound` flag of a
        // near-parabolic fragment flips inside one step, so a re-check would
        // abandon the stage and leave no Moon. The actual trim happens on the
        // first condensation slice, so the paused impact frame still shows the
        // real debris field.
        let mut debris = bound_impact_debris(b, earth);
        let debris_mass: f64 = debris.iter().map(|&i| b.m[i]).sum();
        if debris_mass < MOON_DISK_MIN {
            return false;
        }
        debris.sort_by(|&i, &j| {
            let (oi, oj) = (orbit_info(b, i, earth), orbit_info(b, j, earth));
            oi.ecc
                .total_cmp(&oj.ecc)
                .then(oi.semi_major.total_cmp(&oj.semi_major))
                .then(b.id[i].cmp(&b.id[j]))
        });
        let selected_mass = debris_mass.min(MOON_DISK_MASS);
        if selected_mass < MOON_DISK_MIN {
            return false;
        }
        // Split the bound material into the disk's claim and the reaccreting
        // remainder.
        let mut claim = Vec::new();
        let mut fallback = Vec::new();
        let mut running = 0.0;
        for &i in &debris {
            if running < selected_mass {
                claim.push(b.id[i]);
                running += b.m[i];
            } else {
                fallback.push(b.id[i]);
            }
        }
        // The disk adds one embryo and `MOON_DISK_TRACERS` tracers over the
        // stage; every grower of `Bodies` has to respect the hard cap.
        if b.len() + MOON_DISK_TRACERS + 1 > MAX_BODIES {
            return false;
        }

        // The disk plane is the impact's total pair-relative angular momentum:
        // the fragments carry most of the L, so the survivor's residual spin is
        // only a fallback. The spin magnitude is set on the first condensation
        // slice, after the reaccreting remainder has been returned to Earth, so
        // the 5 h day uses the final mass/radius.
        let normal = impact_l_dir(b)
            .or_else(|| earth_spin_axis(b, earth))
            .unwrap_or_else(|| {
                let obl = MOON_IMPACT_OBLIQUITY_DEG.to_radians();
                [obl.sin(), 0.0, obl.cos()]
            });

        // The embryo is the coalescence nucleus; naming it before the disk is
        // let go guarantees the final survivor is the Moon. `pick_survivor`
        // keeps it against any tracer it absorbs (see `MOON_NUCLEUS_MAX_MASS`),
        // so the name and origin follow the assembled mass.
        let embryo_mass = MOON_EMBRYO_FRAC * selected_mass;
        let tracer_mass = selected_mass - embryo_mass;
        let per_tracer = tracer_mass / MOON_DISK_TRACERS as f64;
        let mut rng = XorShift::new(seed ^ (earth_id as u128).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let tau = std::f64::consts::TAU;
        // Draw order matters: axis, then phase, then the two tilt angles. It is
        // the sequence the pre-staging seeder used, so the disk layout is
        // unchanged for a given seed.
        let draw = |rng: &mut XorShift, m: f64, r_min: f64, r_span: f64| DiskSpec {
            a: R_EARTH_GM * super::sample_disk_radius(rng, r_min, r_min + r_span, DISK_SIGMA_SLOPE),
            phi: rng.next_f64() * tau,
            tilt: (0.015 * rng.next_f64(), rng.next_f64() * tau),
            m,
        };
        let embryo = draw(&mut rng, embryo_mass, MOON_DISK_R_MAX_RE - 4.5, 2.0);
        let mut tracers = Vec::with_capacity(MOON_DISK_TRACERS);
        for _ in 0..MOON_DISK_TRACERS {
            tracers.push(draw(
                &mut rng,
                per_tracer,
                MOON_DISK_R_MIN_RE,
                MOON_DISK_R_MAX_RE - MOON_DISK_R_MIN_RE,
            ));
        }

        // The staged disk is rebuilt from the resolved debris alone, so the
        // impact's Roche-interior disk goes back into Earth (its mass already
        // is Earth's; its angular momentum rejoins the spin, which the first
        // slice resets anyway).
        super::inner_disk::release_to_planet(b);
        b.moon_seed = Some(MoonSeed {
            earth_id,
            steps_left: timing.disk_steps,
            steps_total: timing.disk_steps,
            accrete_total: timing.accrete_steps,
            accrete_left: timing.accrete_steps,
            embryo,
            embryo_mass,
            embryo_id: None,
            tracers,
            next_tracer: 0,
            per_step: (MOON_DISK_TRACERS as u32).div_ceil(timing.disk_steps.max(1)) as usize,
            claim,
            fallback,
            normal,
            disk_mass: selected_mass,
            trimmed: false,
            scale: 1.0,
        });
        b.parent_cache_valid = false;
        b.refresh_parent_cache();
        // The gas that drives the headwind dissipates on the disk's physical
        // lifetime: the same mass/vapour scaling as the live path.
        let (gas_m, gas_t) = if let Some(r) = &b.last_impact {
            (
                r.m_disk.max(selected_mass),
                super::shock_temperature(r.e_heat, (r.m_a + r.m_b).max(1e-30), 300.0),
            )
        } else {
            (selected_mass, 300.0)
        };
        let gas_years = super::disk_gas_years(gas_m, gas_t);
        b.disk_gas_until = b.time + gas_years * SECONDS_PER_GYR / 1e9 / time_unit_s();
        b.disk_gas_host = Some(earth_id);
        rebase_energy(b);
        true
    }
}
/// Live impact debris bound to Earth. The disk and the reaccretion budget are
/// made from this material; unbound fragments are escaping ejecta and stay in
/// the world.
fn bound_impact_debris(b: &Bodies, earth: usize) -> Vec<usize> {
    (0..b.len())
        .filter(|&i| {
            !b.dead[i] && b.origin[i] == BodyOrigin::ImpactDebris && orbit_info(b, i, earth).bound
        })
        .collect()
}

/// Unit spin axis of Earth after the impact, if it has one. The collision
/// model derives this from the pair-relative angular momentum, so it is the
/// trustworthy post-impact pole (unlike a difference of heliocentric terms).
fn earth_spin_axis(b: &Bodies, earth: usize) -> Option<[f64; 3]> {
    let s = b.spin_vec(earth);
    let len = s[0].hypot(s[1]).hypot(s[2]);
    (len.is_finite() && len > 0.0).then(|| [s[0] / len, s[1] / len, s[2] / len])
}

/// Unit direction of the last impact's total pair-relative angular momentum.
/// This is the physically meaningful disk plane: the fragments can carry most
/// of the L and leave the survivor's residual spin pointing the other way, so
/// the residual spin is only a fallback.
fn impact_l_dir(b: &Bodies) -> Option<[f64; 3]> {
    let l = b.last_impact_l_dir;
    let len = l[0].hypot(l[1]).hypot(l[2]);
    (len.is_finite() && len > 0.5).then_some(l)
}

/// Trim the disk's frozen claim from the debris and return the reaccreting
/// remainder to Earth, conserving mass, momentum and the centre of mass.
/// Unbound fragments are escaping ejecta and are left untouched. Returns the
/// mass actually claimed (below `target` only if a fragment died before the
/// first slice).
fn trim_moon_debris(
    b: &mut Bodies,
    earth_id: u64,
    claim: &[u64],
    fallback: &[u64],
    target: f64,
) -> f64 {
    let Some(earth) = b.index_of_id(earth_id) else {
        return 0.0;
    };
    let mut claimed = 0.0;
    let mut fallback_m = 0.0;
    let mut fallback_pv = [0.0f64; 6]; // mass-weighted position, then velocity
    // The claim is taken from the disk-like fragments in the order the
    // planner chose. A fragment that lost part of its mass keeps the rest in
    // orbit; the rest of a fragment that has already died is simply gone.
    for &id in claim {
        let Some(i) = b.index_of_id(id) else {
            continue;
        };
        if b.dead[i] || b.origin[i] != BodyOrigin::ImpactDebris {
            continue;
        }
        let m = b.m[i];
        let take = (target - claimed).clamp(0.0, m);
        claimed += take;
        let rest = m - take;
        if rest > 0.0 {
            fallback_m += rest;
            fallback_pv[0] += rest * b.x[i];
            fallback_pv[1] += rest * b.y[i];
            fallback_pv[2] += rest * b.z[i];
            fallback_pv[3] += rest * b.vx[i];
            fallback_pv[4] += rest * b.vy[i];
            fallback_pv[5] += rest * b.vz[i];
        }
        b.dead[i] = true;
    }
    // The rest of the bound debris reaccretes: a leftover planetesimal in
    // orbit ploughs through the resolved disk at km/s and grinds it down.
    for &id in fallback {
        let Some(i) = b.index_of_id(id) else {
            continue;
        };
        if b.dead[i] || b.origin[i] != BodyOrigin::ImpactDebris {
            continue;
        }
        let m = b.m[i];
        fallback_m += m;
        fallback_pv[0] += m * b.x[i];
        fallback_pv[1] += m * b.y[i];
        fallback_pv[2] += m * b.z[i];
        fallback_pv[3] += m * b.vx[i];
        fallback_pv[4] += m * b.vy[i];
        fallback_pv[5] += m * b.vz[i];
        b.dead[i] = true;
    }
    if fallback_m > 0.0 {
        let total = b.m[earth] + fallback_m;
        b.x[earth] = (b.m[earth] * b.x[earth] + fallback_pv[0]) / total;
        b.y[earth] = (b.m[earth] * b.y[earth] + fallback_pv[1]) / total;
        b.z[earth] = (b.m[earth] * b.z[earth] + fallback_pv[2]) / total;
        b._px[earth] = b.x[earth];
        b._py[earth] = b.y[earth];
        b._pz[earth] = b.z[earth];
        b.vx[earth] = (b.m[earth] * b.vx[earth] + fallback_pv[3]) / total;
        b.vy[earth] = (b.m[earth] * b.vy[earth] + fallback_pv[4]) / total;
        b.vz[earth] = (b.m[earth] * b.vz[earth] + fallback_pv[5]) / total;
        b.set_mass(earth, total);
        b.m_init[earth] += fallback_m;
    }
    if b.any_dead() {
        b.compact();
    }
    claimed
}

/// Advance the staged Moon disk by one base physics step. The first
/// `steps_total` calls release the embryo/tracers; the next `accrete_total`
/// let the N-body disk accrete; the final call merges the leftover bound
/// moonlets into Earth and rebaselines the world.
pub fn moon_condense(b: &mut Bodies) {
    let Some(mut seed) = b.moon_seed.take() else {
        return;
    };
    let Some(mut earth) = b.index_of_id(seed.earth_id) else {
        return;
    };
    // The added mass and the debris trim are deliberate: book the energy
    // change as an offset rather than letting `settle_energy` report it as
    // integrator drift.
    mark_energy(b);
    if !seed.trimmed {
        // Re-check the frozen claim: an integration step may have reimpacted
        // one of the claimed fragments between planning and this first slice.
        // The ids are stable, so this cannot be flipped by the e≈1 `bound`
        // classification. Abandoning here leaves the remaining debris
        // untouched, so no mass is lost (the trim never runs on a budget below
        // the minimum).
        let claim_alive: f64 = seed
            .claim
            .iter()
            .filter_map(|&id| b.index_of_id(id))
            .filter(|&i| !b.dead[i] && b.origin[i] == BodyOrigin::ImpactDebris)
            .map(|i| b.m[i])
            .sum();
        if claim_alive < MOON_DISK_MIN {
            return;
        }
        let claimed = trim_moon_debris(
            b,
            seed.earth_id,
            &seed.claim,
            &seed.fallback,
            seed.disk_mass,
        );
        seed.trimmed = true;
        if claimed < MOON_DISK_MIN {
            return;
        }
        seed.scale = (claimed / seed.disk_mass).clamp(0.0, 1.0);
        seed.disk_mass = claimed;
        let Some(e) = b.index_of_id(seed.earth_id) else {
            return;
        };
        earth = e;
        // The collision already set Earth's spin from the residual pair L, so
        // keep that magnitude: the 5 h day is an outcome now, not an input.
        // Only align the axis with the impact plane, which is the disk's
        // equatorial plane. Fall back to the canonical day only if a staged
        // seed starts from a spinless body (no collision in the world).
        let mut spin = b.spin_mag(earth);
        if !(spin > 0.0) || !spin.is_finite() {
            spin = spin_for_period(
                BodyKind::Planet,
                b.m[earth],
                b.r[earth],
                MOON_IMPACT_DAY_HOURS * 3600.0,
            );
        }
        b.set_spin_vec(
            earth,
            [
                spin * seed.normal[0],
                spin * seed.normal[1],
                spin * seed.normal[2],
            ],
        );
        b.pole[earth] = Some(seed.normal);
    }
    if seed.steps_left > 0 {
        let slice = seed.embryo_mass * seed.scale / seed.steps_total as f64;

        if let Some(id) = seed.embryo_id {
            if let Some(i) = b.index_of_id(id) {
                let m = b.m[i] + slice;
                b.set_mass(i, m);
                b.m_init[i] = m;
                super::tides::set_synchronous_spin(b, i, earth);
            }
        } else {
            let i = push_disk_spec(b, earth, &seed.normal, &seed.embryo, slice);
            b.name[i] = Some("Moon".to_string());
            // A live impact may already have named its largest disk fragment
            // "Moon"; the staged embryo is the Moon from here on, and a
            // duplicate name would make `scenario_body`/the completion pick the
            // wrong body.
            for k in 0..b.len() {
                if k != i && b.name[k].as_deref() == Some("Moon") {
                    b.name[k] = None;
                }
            }
            b.origin[i] = BodyOrigin::MoonEmbryo;
            super::tides::set_synchronous_spin(b, i, earth);
            seed.embryo_id = Some(b.id[i]);
        }

        let end = (seed.next_tracer + seed.per_step).min(seed.tracers.len());
        for k in seed.next_tracer..end {
            let spec = seed.tracers[k].clone();
            let m = spec.m * seed.scale;
            push_disk_spec(b, earth, &seed.normal, &spec, m);
        }
        seed.next_tracer = end;
        seed.steps_left -= 1;
        b.parent_cache_valid = false;

        if seed.steps_left > 0 {
            b.moon_seed = Some(seed);
            return;
        }
    }
    // Final slice: top the embryo up to its planned mass if rounding left it
    // short. Never overwrite it downward: the embryo may have accreted tracers
    // during the condensation.
    if seed.accrete_left == seed.accrete_total {
        if let Some(id) = seed.embryo_id
            && let Some(i) = b.index_of_id(id)
        {
            let target = seed.embryo_mass * seed.scale;
            if b.m[i] < target {
                b.set_mass(i, target);
                b.m_init[i] = target;
            }
        }
        recenter_com(b);
        b.refresh_parent_cache();
        compute_accel(b);
        rebase_energy(b);
        let tracers = seed.next_tracer;
        let Some(earth) = b.index_of_id(seed.earth_id) else {
            return;
        };
        let text = format!(
            "Moon-forming disk resolved: {tracers} tracers, {:.3} M⊕ Moon embryo, {:.3} M⊕ disk",
            seed.embryo_mass, seed.disk_mass
        );
        let (x, y) = (b.x[earth], b.y[earth]);
        b.log(EventKind::Evolve, text, x, y);
    }
    if seed.accrete_left > 0 {
        seed.accrete_left -= 1;
        b.moon_seed = Some(seed);
        return;
    }
    finish_moon_accretion(b, seed.earth_id);
}

// The staged disk's gas lifetime is `super::disk_gas_years` (the same
// mass/vapour scaling as the live path). The drag's sub-Keplerian headwind is
// the gas, and letting it act for the whole ~2.3-year accretion window drains
// the disk in days and then drags the assembled Moon into Earth through
// dynamical friction (measured: the Moon falls in at ~60 years).

/// Mass of a live body by id, or 0 if it is gone.
fn mass_of_id(b: &Bodies, id: u64) -> f64 {
    b.index_of_id(id).map(|i| b.m[i]).unwrap_or(0.0)
}

/// A body that is the assembled Moon or its live-path nucleus: the staged
/// path uses `MoonEmbryo`, while the live impact names the largest disk
/// fragment (an `ImpactDebris`) "Moon" and the pebble pass re-designates the
/// winner. The completion and circularisation must follow both.
fn is_moon_body(b: &Bodies, i: usize) -> bool {
    !b.dead[i]
        && (b.origin[i] == BodyOrigin::MoonEmbryo
            || (b.name[i].as_deref() == Some("Moon") && b.origin[i].is_rubble()))
}

/// The Moon body to finish/circularise: the staged `MoonEmbryo` if one exists,
/// otherwise the live path's named rubble body. A live impact can leave a named
/// "Moon" disk fragment in the world when the staged seed later creates its
/// embryo; preferring the embryo keeps the staged path on its own Moon.
fn find_moon_body(b: &Bodies) -> Option<usize> {
    (0..b.len())
        .find(|&i| !b.dead[i] && b.origin[i] == BodyOrigin::MoonEmbryo)
        .or_else(|| {
            (0..b.len()).find(|&i| {
                !b.dead[i] && b.name[i].as_deref() == Some("Moon") && b.origin[i].is_rubble()
            })
        })
}

/// Put the assembled Moon on a circular, prograde orbit about Earth at its
/// current distance, transferring the momentum change to Earth.
///
/// The completion's merges conserve momentum but can leave the Moon on a very
/// eccentric orbit (measured e ≈ 0.26, and a variant that plunges into Earth on
/// the next step). The gas disk damps that within a few orbits, so this is the
/// same sub-grid approximation the rest of the completion makes. The mechanics
/// live in `tides::circularise_about`, shared with the live-path Moon guard.
fn circularise_moon(b: &mut Bodies, earth_id: u64) {
    let Some(earth) = b.index_of_id(earth_id) else {
        return;
    };
    let Some(moon) = find_moon_body(b) else {
        return;
    };
    if moon == earth {
        return;
    }
    mark_energy(b);
    super::tides::circularise_about(b, earth, moon, None);
}

/// Canonical final Moon mass (M⊕): 1.0 lunar mass. The completion tops the
/// assembled Moon up to this from the bound leftovers before the rest of the
/// disk reaccretes onto Earth.
const MOON_TARGET_MASS: f64 = 0.0123;

/// Merge the remaining bound disk rubble into the Moon and Earth and finalise
/// the stage.
///
/// The N-body disk leaves a few oligarchs on non-crossing orbits, and the
/// 2.3-year staged window does not deliver all of the disk; a real gas disk
/// does. This sub-grid completion keeps the scenario's outcome a single
/// canonical Moon: bound leftovers are merged into the Moon until it reaches
/// [`MOON_TARGET_MASS`], and the rest into Earth. It conserves mass, momentum
/// and the centre of mass through `merge`; the spin is then reset to the
/// canonical 5 h day because the completion does not model the disk's
/// angular-momentum transfer.
pub(super) fn finish_moon_accretion(b: &mut Bodies, earth_id: u64) {
    mark_energy(b);
    let Some(earth) = b.index_of_id(earth_id) else {
        return;
    };
    let leftover: Vec<u64> = bound_impact_debris(b, earth)
        .iter()
        .map(|&i| b.id[i])
        .collect();
    // The Moon's disk radius before the top-up merges: the merges' momentum
    // kicks can drag it inward, and the sub-grid completion re-places it at
    // this radius before circularising.
    let moon_r0 = find_moon_body(b)
        .map(|m| orbit_info(b, m, earth).dist)
        .filter(|&d| d.is_finite() && d > 0.0);
    // The Moon first, until it reaches its canonical mass: the disk material
    // belongs to the Moon before it belongs to Earth. Smallest fragments first,
    // so the top-up lands near the target instead of overshooting by one
    // oligarch (a single leftover can be half a lunar mass).
    // `merge` can replace the Moon's body id with a more massive clump (the
    // name transfers to the survivor), so the Moon must be re-resolved by
    // identity on every step, not followed by its initial id. The same holds
    // for the exact-gap transfer at the end.
    if find_moon_body(b).is_some() {
        // `merge` compacts the arrays, so the leftover list must stay as ids:
        // a stale index would point at a different body (the Moon included).
        let mut by_mass: Vec<(u64, f64)> =
            leftover.iter().map(|&id| (id, mass_of_id(b, id))).collect();
        by_mass.sort_by(|a, c| a.1.total_cmp(&c.1));
        for &(id, _) in &by_mass {
            let Some(moon) = find_moon_body(b) else {
                break;
            };
            // Skip a fragment that would overshoot the target; it reaccretes
            // onto Earth instead.
            let gap = MOON_TARGET_MASS - b.m[moon];
            if gap <= 0.0 {
                break;
            }
            let Some(i) = b.index_of_id(id) else {
                continue;
            };
            if b.dead[i] || b.m[i] <= 0.0 || b.m[i] > gap * 1.5 {
                continue;
            }
            // The completion restores the Moon's pre-merge disk radius and
            // circularises it (see below), so the inner clumps' low angular
            // momentum no longer drags the assembled Moon inside the Roche
            // limit; they can contribute to the canonical mass instead of
            // being dropped to Earth.
            if i == moon {
                continue;
            }
            super::collisions::merge(b, moon, i);
        }
        // The whole-fragment rule leaves a gap when the next clump is larger
        // than what remains (measured: 0.82 lunar before this transfer). The
        // sub-grid completion transfers exactly the gap's worth from the
        // smallest clump that exceeds it, so the Moon lands on the canonical
        // mass; the rest reaccretes onto Earth below.
        if let Some(moon) = find_moon_body(b) {
            let gap = MOON_TARGET_MASS - b.m[moon];
            if gap > 0.0 {
                for &(id, _) in &by_mass {
                    let Some(i) = b.index_of_id(id) else {
                        continue;
                    };
                    if b.dead[i] || i == moon || b.m[i] <= gap {
                        continue;
                    }
                    let m0 = b.m[moon];
                    let m1 = m0 + gap;
                    let (vx, vy, vz) = (b.vx[i], b.vy[i], b.vz[i]);
                    b.vx[moon] = (m0 * b.vx[moon] + gap * vx) / m1;
                    b.vy[moon] = (m0 * b.vy[moon] + gap * vy) / m1;
                    b.vz[moon] = (m0 * b.vz[moon] + gap * vz) / m1;
                    b.set_mass(moon, m1);
                    b.set_mass(i, b.m[i] - gap);
                    break;
                }
            }
        }
    }
    // The rest reaccretes onto Earth.
    for id in leftover {
        let Some(earth) = b.index_of_id(earth_id) else {
            return;
        };
        let Some(i) = b.index_of_id(id) else {
            continue;
        };
        if b.dead[i] || i == earth || is_moon_body(b, i) {
            continue;
        }
        super::collisions::merge(b, earth, i);
    }
    // The resolved tail: a fragment that was temporarily unbound when the
    // leftover list was captured is not swept by the loop above, but can still
    // pass through the Moon's neighbourhood and throw the assembled Moon into
    // Earth (measured with 8 unbound fragments at the isolation-mass
    // completion). The physical disk is swept, so merge every remaining
    // non-Moon ImpactDebris still within the disk's outer neighbourhood.
    let tail: Vec<u64> = (0..b.len())
        .filter(|&i| {
            !b.dead[i] && b.origin[i] == BodyOrigin::ImpactDebris && !is_moon_body(b, i) && {
                let Some(e) = b.index_of_id(earth_id) else {
                    return false;
                };
                let (dx, dy, dz) = (b.x[i] - b.x[e], b.y[i] - b.y[e], b.z[i] - b.z[e]);
                (dx * dx + dy * dy + dz * dz).sqrt() / R_EARTH_GM < 20.0
            }
        })
        .map(|i| b.id[i])
        .collect();
    for id in tail {
        let Some(earth) = b.index_of_id(earth_id) else {
            break;
        };
        let Some(i) = b.index_of_id(id) else {
            continue;
        };
        if b.dead[i] || i == earth || is_moon_body(b, i) {
            continue;
        }
        super::collisions::merge(b, earth, i);
    }
    if b.any_dead() {
        b.compact();
    }
    // The top-up's momentum kicks can drag the Moon inward during the merges
    // (measured: 5.3 R⊕ down to 0.5 R⊕, inside Earth's contact, where the next
    // collision pass absorbs it). The completion is sub-grid, so restore the
    // disk radius the Moon had before the merges; the circularisation below
    // then sets its stable orbit.
    if let (Some(moon), Some(earth), Some(r0)) =
        (find_moon_body(b), b.index_of_id(earth_id), moon_r0)
    {
        let (dx, dy, dz) = (
            b.x[moon] - b.x[earth],
            b.y[moon] - b.y[earth],
            b.z[moon] - b.z[earth],
        );
        let d = (dx * dx + dy * dy + dz * dz).sqrt();
        if d > 0.0 && d < r0 {
            let s = r0 / d;
            b.x[moon] = b.x[earth] + dx * s;
            b.y[moon] = b.y[earth] + dy * s;
            b.z[moon] = b.z[earth] + dz * s;
            b._px[moon] = b.x[moon];
            b._py[moon] = b.y[moon];
            b._pz[moon] = b.z[moon];
        }
    }
    // The merges conserve momentum but leave the Moon on whatever eccentric
    // orbit the clumps' phases add up to — measured: e ≈ 0.26, and one variant
    // plunges into Earth on the next step. A gas-rich disk damps that within a
    // few orbits, so the completion leaves the Moon on the circular, prograde
    // orbit the disk would have delivered it to.
    circularise_moon(b, earth_id);
    let Some(earth) = b.index_of_id(earth_id) else {
        return;
    };
    // The leftover-disk merges above already transferred their angular
    // momentum to Earth's spin, so the post-impact day is an outcome now.
    // Keep that magnitude and align the axis with the disk plane; fall back to
    // the canonical day only if the completion started from a spinless body.
    let normal = b.pole[earth]
        .or_else(|| impact_l_dir(b))
        .unwrap_or([0.0, 0.0, 1.0]);
    let mut spin = b.spin_mag(earth);
    if !(spin > 0.0) || !spin.is_finite() {
        spin = spin_for_period(
            BodyKind::Planet,
            b.m[earth],
            b.r[earth],
            MOON_IMPACT_DAY_HOURS * 3600.0,
        );
    }
    b.set_spin_vec(
        earth,
        [spin * normal[0], spin * normal[1], spin * normal[2]],
    );
    b.pole[earth] = Some(normal);
    recenter_com(b);
    b.refresh_parent_cache();
    compute_accel(b);
    rebase_energy(b);
    let (x, y) = (b.x[earth], b.y[earth]);
    b.log(
        EventKind::Evolve,
        "Moon accretion completed: leftover disk merged into Earth".to_string(),
        x,
        y,
    );
}

/// Collapse a half-finished Moon stage to its end state. Used before a save or
/// a replay snapshot so the world is never stored half-condensed or
/// half-accreted.
///
/// The release slices are run, then the accretion countdown is collapsed: the
/// staged budget is 8 000 accretion steps (~2.3 years, ~46 s at the test
/// rate), which must not run on the UI thread inside a save. The N-body disk has not run, so
/// its bound material goes to the completion pass, which merges it into Earth.
pub fn finish_moon_seed(b: &mut Bodies) {
    while b.moon_seed.as_ref().is_some_and(|s| s.steps_left > 0) {
        moon_condense(b);
    }
    if let Some(mut seed) = b.moon_seed.take() {
        // Zero, not one: the countdown branch stores the stage and returns, so
        // the completion would need a second call.
        seed.accrete_left = 0;
        b.moon_seed = Some(seed);
        // This call runs `finish_moon_accretion`.
        moon_condense(b);
    }
}

/// Spawn one disk body from a [`DiskSpec`] about the current Earth state.
fn push_disk_spec(
    b: &mut Bodies,
    earth: usize,
    normal: &[f64; 3],
    spec: &DiskSpec,
    m: f64,
) -> usize {
    let i = super::spawn::push_circular_about(
        b,
        earth,
        *normal,
        spec.tilt,
        spec.a,
        spec.phi,
        m,
        BodyKind::Planet,
    );
    b.origin[i] = BodyOrigin::ImpactDebris;
    b.class[i] = BodyClass::Rocky;
    b.bulk_density[i] = MOON_DISK_DENSITY;
    b.core_frac[i] = DISK_IRON_FRAC;
    b.r[i] = radius_from_density(m, MOON_DISK_DENSITY);
    b.imm[i] = 0.0;
    b.coalesce_counter[i] = 0;
    b.age_gyr[i] = 0.0;
    b.m_init[i] = m;
    b.spin[i] = 0.0;
    b.spin_x[i] = 0.0;
    b.spin_y[i] = 0.0;
    b.pole[i] = None;
    i
}

/// Theia's mass in Earth masses: a Mars-class impactor (Mars is 0.107 M_E).
/// 0.11 at the 45° point gives a ~1.7 M_Moon disk; the calibration harness
/// can sweep it, but the assembly is non-monotonic above ~0.11 (m = 0.12
/// measured only 0.55 M_Moon), so the canonical disk is best matched here.
const MOON_IMPACT_THEIA_M: f64 = 0.11;

/// Inclination of Theia's orbit about the Sun–encounter line in the tilted
/// variant. The impact L (and the disk plane) tilts with it; the Earth's
/// obliquity is then an outcome, not a constant.
const MOON_IMPACT_TILT_DEG: f64 = 10.0;

/// Parameters of the Moon-forming encounter.
///
/// `BASELINE` is exactly the scenario. The calibration harness overrides one
/// or more fields, so the encounter can be tuned (phase for b, Theia a/e for
/// v, tilt for the vertical component, impactor mass for the disk) without
/// editing constants between runs.
#[derive(Clone, Copy, Debug)]
pub(super) struct MoonImpactParams {
    pub earth_phase: f64,
    pub theia_a_au: f64,
    pub theia_e: f64,
    pub tilt_deg: f64,
    pub proto_earth_m: f64,
    pub theia_m: f64,
}

impl MoonImpactParams {
    pub const BASELINE: Self = Self {
        earth_phase: MOON_IMPACT_EARTH_PHASE,
        theia_a_au: MOON_IMPACT_THEIA_A_AU,
        theia_e: MOON_IMPACT_THEIA_E,
        tilt_deg: MOON_IMPACT_TILT_DEG,
        proto_earth_m: MOON_IMPACT_PROTO_EARTH,
        theia_m: MOON_IMPACT_THEIA_M,
    };
}

/// Rotate `v` about the unit `axis` by `angle` (Rodrigues).
fn rotate_about_axis(v: [f64; 3], axis: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let dot = v[0] * axis[0] + v[1] * axis[1] + v[2] * axis[2];
    let cross = [
        axis[1] * v[2] - axis[2] * v[1],
        axis[2] * v[0] - axis[0] * v[2],
        axis[0] * v[1] - axis[1] * v[0],
    ];
    [
        v[0] * c + cross[0] * s + axis[0] * dot * (1.0 - c),
        v[1] * c + cross[1] * s + axis[1] * dot * (1.0 - c),
        v[2] * c + cross[2] * s + axis[2] * dot * (1.0 - c),
    ]
}

/// The Moon-forming encounter targets the encounter from the planar **contact**
/// state: the contact point and impact parameter are kept, only the relative
/// velocity is tilted about the Sun–Earth axis, and the resulting impactor
/// state is propagated backward to t = 0 with the universal two-body solver.
/// This is exact for the Sun–Theia conic; the Earth's gravity perturbs only the
/// last approach, the same way it focuses the planar encounter. The impact L
/// (disk plane, Earth's pole, and hence the obliquity) is therefore an outcome
/// of the encounter, not a hand-placed orbit. The planar builder is the
/// targeting base and is not itself a scenario.
fn build_moon_impact(b: &mut Bodies) -> Vec<String> {
    build_moon_impact_params(b, MoonImpactParams::BASELINE)
}

/// The tilted Moon-making encounter for explicit parameters. The calibration
/// harness calls this with non-baseline values; the scenario uses `BASELINE`.
pub(super) fn build_moon_impact_params(b: &mut Bodies, p: MoonImpactParams) -> Vec<String> {
    build_moon_impact_planar_params(b, p);
    // The tilted encounter is targeted from the planar **contact** state: the
    // contact point and impact parameter are kept, only the relative velocity
    // is tilted about the Sun–Earth axis, and the resulting impactor state is
    // propagated backward to t = 0 with the universal two-body solver. This is
    // exact for the Sun–Theia conic; the Earth's gravity perturbs only the last
    // approach (the planar encounter itself is focused the same way).
    let mut prev = b.clone();
    let mut steps = 0;
    while prev.stats.impacts == 0 && steps < 20_000 {
        let before = prev.clone();
        advance(&mut prev, DT);
        steps += 1;
        if prev.stats.impacts > 0 {
            prev = before;
            break;
        }
    }
    if prev.stats.impacts > 0 {
        finish(b);
        return vec!["tilted Moon scenario: no pre-impact step found".to_string()];
    }
    let find = |n: &str| prev.name.iter().position(|x| x.as_deref() == Some(n));
    let (Some(sun), Some(earth), Some(theia)) = (
        find("Sun"),
        find("Earth").or_else(|| find("Proto-Earth")),
        find("Theia"),
    ) else {
        finish(b);
        return vec!["tilted Moon scenario: missing Sun/founder/impactors".to_string()];
    };
    let rr = prev.contact_r(earth) + prev.contact_r(theia);
    // The next step's sample from the pre-impact state (the chord drift; the
    // step's kick is negligible over this last approach).
    let mut probe = prev.clone();
    for k in 0..probe.len() {
        probe._px[k] = probe.x[k];
        probe._py[k] = probe.y[k];
        probe._pz[k] = probe.z[k];
        probe._pvx[k] = probe.vx[k];
        probe._pvy[k] = probe.vy[k];
        probe._pvz[k] = probe.vz[k];
        probe.x[k] += probe.vx[k] * DT;
        probe.y[k] += probe.vy[k] * DT;
        probe.z[k] += probe.vz[k] * DT;
    }
    let (tc, pe, ve, pt, vt) = if let Some(state) =
        super::collisions::pair_contact_two_body(&probe, earth, theia, rr, DT)
    {
        state
    } else {
        let tc = super::collisions::contact_time(&probe, earth, theia, rr).clamp(0.05, 0.95);
        let (pe, ve) = super::collisions::state_at(&probe, earth, tc, true, DT);
        let (pt, vt) = super::collisions::state_at(&probe, theia, tc, true, DT);
        (tc, pe, ve, pt, vt)
    };
    // The Sun's state at the contact (chord; its barycentric drift is < 0.01 R_E).
    let sun_c = [
        prev.x[sun] + prev.vx[sun] * tc * DT,
        prev.y[sun] + prev.vy[sun] * tc * DT,
        prev.z[sun] + prev.vz[sun] * tc * DT,
    ];
    let sun_v = [prev.vx[sun], prev.vy[sun], prev.vz[sun]];
    let axis_raw = [pe[0] - sun_c[0], pe[1] - sun_c[1], pe[2] - sun_c[2]];
    let axis_len = axis_raw[0].hypot(axis_raw[1]).hypot(axis_raw[2]);
    if !(axis_len > 0.0) {
        finish(b);
        return vec!["tilted Moon scenario: degenerate encounter axis".to_string()];
    }
    let axis = [
        axis_raw[0] / axis_len,
        axis_raw[1] / axis_len,
        axis_raw[2] / axis_len,
    ];
    let vrel = [vt[0] - ve[0], vt[1] - ve[1], vt[2] - ve[2]];
    let vrel_t = rotate_about_axis(vrel, axis, p.tilt_deg.to_radians());
    let vt_t = [ve[0] + vrel_t[0], ve[1] + vrel_t[1], ve[2] + vrel_t[2]];
    let r0 = [pt[0] - sun_c[0], pt[1] - sun_c[1], pt[2] - sun_c[2]];
    let v0 = [vt_t[0] - sun_v[0], vt_t[1] - sun_v[1], vt_t[2] - sun_v[2]];
    let t_star = prev.time + tc * DT;
    let (ri, vi) = super::collisions::kepler_propagate(r0, v0, G * M_SUN_ME, -t_star);
    let sun0 = [prev.x[sun], prev.y[sun], prev.z[sun]];
    let sun0_v = [prev.vx[sun], prev.vy[sun], prev.vz[sun]];
    b.x[theia] = sun0[0] + ri[0];
    b.y[theia] = sun0[1] + ri[1];
    b.z[theia] = sun0[2] + ri[2];
    b.vx[theia] = sun0_v[0] + vi[0];
    b.vy[theia] = sun0_v[1] + vi[1];
    b.vz[theia] = sun0_v[2] + vi[2];
    b._px[theia] = b.x[theia];
    b._py[theia] = b.y[theia];
    b._pz[theia] = b.z[theia];
    finish(b);
    Vec::new()
}

/// Planar targeting base with explicit parameters, so the 45° contact can be
/// re-tuned without editing the constants. The tilted scenario is built from
/// this state's contact geometry.
pub(super) fn build_moon_impact_planar_params(b: &mut Bodies, p: MoonImpactParams) -> Vec<String> {
    *b = Bodies::with_capacity(8);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.name[sun] = Some("Sun".to_string());
    // The Moon formed ~50-100 Myr after the Solar System's first solids
    // (Barboni et al. 2017; Thiemens et al. 2019), so the Sun is a young
    // main-sequence star at ~70 % of today's luminosity, not the present-day
    // 4.5 Gyr Sun. 50 Myr is past the 20 Myr gas-disk age, so no nebular disk
    // switches on; the scenario freezes stellar aging so the Sun stays there
    // through the impact and accretion.
    b.age_gyr[sun] = 0.05;
    // Proto-Earth on a near-circular 1 AU orbit. The phase is tuned so the
    // founder meets Theia at the outbound crossing with the canonical 45°
    // geometry (b ≈ 0.707). It keeps the `Proto-Earth` name until the impact
    // resolves, which is when the collision model renames the survivor.
    let earth = super::presets::push_orbit(b, sun, 1.0, 0.02, p.proto_earth_m, p.earth_phase);
    b.name[earth] = Some("Proto-Earth".to_string());
    // Theia: a Mars-mass impactor on a crossing orbit. Starting at aphelion
    // gives ~150 days of approach; the tuned crossing is the canonical
    // moderate-velocity ~1.0-1.1 v_esc encounter (Canup 2004).
    let theia = super::presets::push_orbit(
        b,
        sun,
        p.theia_a_au,
        p.theia_e,
        p.theia_m,
        std::f64::consts::PI,
    );
    b.name[theia] = Some("Theia".to_string());
    finish(b);
    Vec::new()
}

fn build_hot_jupiter(b: &mut Bodies) -> Vec<String> {
    *b = Bodies::with_capacity(8);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.name[sun] = Some("Sun".to_string());
    b.age_gyr[sun] = 0.0005;
    let giant = super::presets::push_orbit(b, sun, 3.0, 0.05, 318.0, 0.0);
    b.name[giant] = Some("Giant".to_string());
    finish(b);
    Vec::new()
}

fn build_algol(b: &mut Bodies) -> Vec<String> {
    *b = Bodies::with_capacity(8);
    // A self-contained Algol-type pair. The real `algol` preset cannot model
    // the paradox directly: its 3.17 M☉ primary is older than its ~0.39 Gyr
    // main-sequence life at the preset's 0.57 Gyr age, and the 0.7 M☉ donor is
    // coeval, hence still on the main sequence. A stripped donor that is
    // evolved at its *current* mass needs either an age beyond the universe
    // or a different pre-transfer mass, so the demo uses a purpose-built pair.
    //
    // Donor: 1.2 M☉, 4.75 Gyr (early subgiant, ≈1.92 R☉), so its surface
    // overfills the Roche lobe at a = 0.0205 AU by ~7.3%. Companion: 0.9 M☉,
    // coeval and still on the main sequence. q = 1.33 is below the 1.4
    // giant-donor stability limit, so this transfers rather than merging.
    //
    // The post-MS radius is anchored on the initial mass (`star_state`), so the
    // donor keeps its ~1.92 R☉ radius as the envelope is stripped and the
    // overflow grows as q falls. The transfer runs to the donor's remnant
    // floor (~0.52 M☉) and the companion ends near 1.55 M☉ — the Algol mass
    // reversal. The ~100-day transfer is a demo; the model's dynamical rate
    // law is far above a real Algol's. The 0.744 d period is the compact end
    // of what this 1.92 R☉ subgiant supports: at 5.0 Gyr the model is already
    // a 70 R☉ red giant, so there is no donor radius between the two that
    // gives a 2-3 d Algol. The donor reaches the model's WD floor in the demo;
    // a real Algol donor stays a stripped subgiant for ~10^8 yr.
    let donor_m = 1.2 * M_SUN_ME;
    let companion_m = 0.9 * M_SUN_ME;
    let donor = b.push(0.0, 0.0, 0.0, 0.0, donor_m, BodyKind::Star);
    b.name[donor] = Some("Donor".to_string());
    b.age_gyr[donor] = 4.75;
    set_star_age(b, donor, 4.75);
    let companion = super::presets::push_orbit(b, donor, 0.0205, 0.0, companion_m, 0.0);
    b.kind[companion] = BodyKind::Star;
    b.name[companion] = Some("Companion".to_string());
    b.age_gyr[companion] = 4.75;
    set_star_age(b, companion, 4.75);
    finish(b);
    Vec::new()
}

fn build_stellar_death(b: &mut Bodies) -> Vec<String> {
    *b = Bodies::with_capacity(8);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.name[sun] = Some("Sun".to_string());
    let t_ms = star_lifetime_gyr(BodyKind::Star, M_SUN_ME);
    // Start on the red giant branch at ~0.4 AU (85 R☉), so the star visibly
    // grows past the inner planet. Starting on the asymptotic giant branch at
    // 1.07 AU put the 0.8 AU planet inside the star at t = 0.
    set_star_age(b, sun, t_ms * (1.0 + EVO_POST_MS_FRAC * 0.58));
    let p = super::presets::push_orbit(b, sun, 1.2, 0.03, 1.0, 0.0);
    b.name[p] = Some("Planet".to_string());
    // A second, inner planet is swallowed as the envelope reaches ~0.8 AU,
    // about ten seconds in. That engulfment goes through the ordinary contact
    // test: the star's current radius is its contact radius.
    let inner = super::presets::push_orbit(b, sun, 0.8, 0.03, 1.0, 0.0);
    b.name[inner] = Some("Inner planet".to_string());
    finish(b);
    Vec::new()
}

fn build_black_hole_accretion(b: &mut Bodies) -> Vec<String> {
    *b = Bodies::with_capacity(8);
    let m_bh = 10.0 * M_SUN_ME;
    let bh = b.push(0.0, 0.0, 0.0, 0.0, m_bh, BodyKind::BlackHole);
    b.name[bh] = Some("Black hole".to_string());
    // A 1 M☉ star at 11.2 Gyr is on the asymptotic giant branch (radius
    // ≈1.0 AU). Set the age through `set_star_age` so the donor's mass is the
    // model's own wind mass at that age (~0.68 M☉): the old direct mass write
    // left a 1 M☉ star at an age whose mass–age relation is 0.68, and the
    // first evolution step dumped the accumulated wind in one burst. With the
    // corrected mass the 222 R☉ radius overfills the lobe at 4.8 AU by ~14%,
    // deep enough to strip the envelope in a few decades (period ~1 160 d, a
    // symbiotic X-ray binary). A main-sequence donor at 0.018 AU
    // gave a huge overflow whose 2%-per-step cap detached it at once.
    let donor = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.name[donor] = Some("Donor".to_string());
    set_star_age(b, donor, 11.2);
    let a = 4.8 * au_in_gm();
    let v = (G * (m_bh + b.m[donor]) / a).sqrt();
    b.x[donor] = a;
    b._px[donor] = a;
    b.vy[donor] = v;
    finish(b);
    Vec::new()
}

fn build_core_collapse_supernova(b: &mut Bodies) -> Vec<String> {
    *b = Bodies::with_capacity(8);
    let m = 18.0 * M_SUN_ME;
    let star = b.push(0.0, 0.0, 0.0, 0.0, m, BodyKind::Star);
    b.name[star] = Some("Progenitor".to_string());
    // 90% of the way through the post-MS phase: a red supergiant (~800 R☉),
    // with ~0.06 Myr left before core collapse. A single 18 M☉ star keeps its
    // hydrogen envelope to the end (Wolf–Rayet stars need ~25 M☉ or more), so
    // this is a Type II-P progenitor. `set_star_age` applies the model's wind
    // mass (~14.8 M☉) so the pre-SN state is internally consistent.
    let t_ms = star_lifetime_gyr(BodyKind::Star, m);
    set_star_age(b, star, t_ms * (1.0 + EVO_POST_MS_FRAC_MASSIVE * 0.9));
    // A 1 M☉ companion at 50 AU. The sudden 14.8 -> 1.67 M☉ loss unbinds it;
    // the SN kick adds the recoil.
    let companion = super::presets::push_orbit(b, star, 50.0, 0.0, M_SUN_ME, 0.0);
    b.kind[companion] = BodyKind::Star;
    b.name[companion] = Some("Companion".to_string());
    b.age_gyr[companion] = 0.0066;
    b.set_mass(companion, M_SUN_ME);
    finish(b);
    Vec::new()
}

fn build_giant_instability(b: &mut Bodies) -> Vec<String> {
    *b = Bodies::with_capacity(8);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.name[sun] = Some("Sun".to_string());
    b.age_gyr[sun] = 0.1;
    // A compact chain of three Jupiter-class giants. The adjacent pairs sit
    // at ~2.5 and ~2.2 mutual Hill radii, inside the code's own < 3
    // "likely to scatter" band (`stability.rs`), so the chain is unstable
    // after ~2 orbits rather than merely close. The old 3/5/8 M_J chain at
    // 1.0/1.45/2.1 AU only ever exchanged its inner pair: the outer giant
    // stayed circular for decades and the demo had nothing to show.
    //
    // Masses and small eccentricities/inclinations are a plausible young
    // compact system, not a hand-tuned arcade state. The 2-4 M_J range is
    // Jupiter-class; the inclinations (0, +2, -2 deg) give the scattering a
    // vertical component without making the system unrealistically thin.
    for (name, a_au, m_j, phase_deg, inc_deg) in [
        ("Giant A", 1.0, 2.0, 0.0_f64, 0.0_f64),
        ("Giant B", 1.35, 3.0, 70.0, 2.0),
        ("Giant C", 1.8, 4.0, 190.0, -2.0),
    ] {
        let i = super::presets::push_orbit_incl(
            b,
            sun,
            a_au,
            0.03,
            m_j * JUPITER_MASS,
            phase_deg.to_radians(),
            0.0,
            inc_deg.to_radians(),
            0.0,
        );
        b.name[i] = Some(name.to_string());
    }
    finish(b);
    Vec::new()
}

/// Radius of the wide-orbit giant the flyby is aimed at, in AU.
const FLYBY_GIANT_A_AU: f64 = 15.0;

/// The giant's mass in Jupiter masses: a Jupiter-class wide-orbit giant.
const FLYBY_GIANT_M_J: f64 = 5.0;

/// The Sun–star periastron separation, in AU. The two stars orbit their
/// barycentre, so each sits half of this from it at closest approach and the
/// star's closest heliocentric distance is ~15 AU, at the giant's orbit. The
/// measured closest star–giant approach is ~17 AU: a wide but strong
/// encounter that pumps the giant's eccentricity instead of ejecting it.
const FLYBY_PERI_AU: f64 = 30.0;

/// Asymptotic speed of the passing star, in km/s. This is a typical field-star
/// flyby. A near-parabolic interloper (the previous 1 km/s intent, which a
/// unit slip turned into 54 m/s) would be captured by the energy it hands the
/// planet, not pass through.
const FLYBY_V_INF_KMS: f64 = 25.0;

/// Distance of the passing star from the Sun at t = 0, in AU. The demo opens
/// a few years before periastron, so the approach is visible without a wait.
const FLYBY_START_AU: f64 = 45.0;

/// Inclination of the flyby's orbit to the system plane, in degrees. A real
/// flyby arrives on an arbitrary plane; 10 degrees also makes the 3D scatter
/// visible.
const FLYBY_INC_DEG: f64 = 10.0;

/// The giant's mean anomaly at t = 0. Chosen so that, when the star reaches
/// periastron about six years later, the giant is near the periastron
/// direction: the closest star-giant approach is ~17 AU, which throws the
/// giant onto a bound, highly eccentric (~0.88) orbit rather than ejecting it.
const FLYBY_GIANT_PHASE_DEG: f64 = -60.0;

fn build_stellar_flyby(b: &mut Bodies) -> Vec<String> {
    *b = Bodies::with_capacity(8);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.name[sun] = Some("Sun".to_string());
    b.age_gyr[sun] = 4.6;
    // A wide-orbit Jupiter-class giant at 15 AU on a nearly circular orbit.
    let giant = super::presets::push_orbit(
        b,
        sun,
        FLYBY_GIANT_A_AU,
        0.05,
        FLYBY_GIANT_M_J * JUPITER_MASS,
        FLYBY_GIANT_PHASE_DEG.to_radians(),
    );
    b.name[giant] = Some("Giant".to_string());
    // A solar-mass field star on a hyperbolic orbit about the Sun. The state
    // is built from its hyperbola (periastron q, asymptotic speed v_inf)
    // rather than by aiming a straight line: the Sun's gravity bends the
    // approach by ~20 degrees, so a straight-line start does not produce the
    // intended periastron. The speed conversion is `time_unit_s() / LEN_KM`
    // (1 km/s = 4.31 LEN_KM/TU); the old `LEN_KM / time_unit_s()` was the
    // reciprocal and gave the star a 54 m/s excess instead of 1 km/s, which
    // made it bound to the Sun after the encounter.
    let m_star = M_SUN_ME;
    let mu = G * (b.m[sun] + m_star);
    let v_inf = FLYBY_V_INF_KMS * time_unit_s() / LEN_KM;
    let q = FLYBY_PERI_AU * au_in_gm();
    let e = 1.0 + q * v_inf * v_inf / mu;
    let a = -mu / (v_inf * v_inf);
    let p = a * (1.0 - e * e);
    let r = FLYBY_START_AU * au_in_gm();
    // Incoming branch (true anomaly < 0) at the chosen start radius.
    let cos_nu = ((p / r) - 1.0) / e;
    let nu = -cos_nu.clamp(-1.0, 1.0).acos();
    let speed = (mu / p).sqrt();
    let (x_orb, y_orb) = (r * nu.cos(), r * nu.sin());
    let (vx_orb, vy_orb) = (-speed * nu.sin(), speed * (e + nu.cos()));
    let (si, ci) = FLYBY_INC_DEG.to_radians().sin_cos();
    let flyby = b.push(
        b.x[sun] + x_orb,
        b.y[sun] + y_orb * ci,
        b.vx[sun] + vx_orb,
        b.vy[sun] + vy_orb * ci,
        m_star,
        BodyKind::Star,
    );
    b.z[flyby] = b.z[sun] + y_orb * si;
    b._pz[flyby] = b.z[flyby];
    b.vz[flyby] = b.vz[sun] + vy_orb * si;
    b.name[flyby] = Some("Passing star".to_string());
    b.age_gyr[flyby] = 1.0;
    finish(b);
    Vec::new()
}
