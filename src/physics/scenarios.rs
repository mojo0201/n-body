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
    pub physical_mode: bool,
    /// Body name to select and follow, if present.
    pub focus: Option<&'static str>,
    /// Close-up framing radius about `focus`, in Earth radii. `None` frames the
    /// whole system, which is right for a scenario about the system: at 1 AU a
    /// planet is a sub-pixel dot, so an encounter the user is meant to watch
    /// needs its own framing.
    pub focus_re: Option<f64>,
    /// Pause when the scenario's staged aftermath is ready. The Moon-forming
    /// scenario uses it twice: on the impact's debris field, and again when
    /// the condensed disk exists, so neither moment is missed at any speed.
    pub pause_after_impact: bool,
    /// Gas drag on circumplanetary debris (`physics::set_disk_drag`). A disk of
    /// rubble only accretes instead of grinding itself up when the eccentricity
    /// the impact leaves behind is damped, which is what the gas does.
    pub disk_drag: bool,
    /// Keep the stars at their scenario age for the whole run. The Moon-forming
    /// scenario needs it: its ~159-day approach plus ~125-day accretion would
    /// otherwise age the Sun by ~6 Gyr at the app's default 1 Gyr per time
    /// unit, so the Moon would form around a 7-8 Gyr old star.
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
        // Scenarios are curated physics demonstrations, not arcade runs:
        // accelerated tides/PR can circularize an impactor or a tight binary
        // before the process being demonstrated happens. The UI checkbox still
        // lets the user opt into the boosts.
        physical_mode: true,
        focus: None,
        focus_re: None,
        pause_after_impact: false,
        disk_drag: false,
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
    /// silently dropped `stellar_death`'s 1e6).
    ///
    /// The two process-wide switches (`gas_disk`, `physical_mode`) are returned
    /// rather than applied here, so library tests can call this without racing
    /// the rest of the suite. The app applies them after the call; they are not
    /// restored when the user leaves the scenario, and the Advanced checkboxes
    /// keep showing their current values.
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
        ScenarioRun {
            speed: s.speed.clamp(0.01, 100.0),
            aging_mult,
            paused: s.paused,
            mass_transfer: s.mass_transfer,
            gas_disk: s.gas_disk,
            physical_mode: s.physical_mode,
            focus: s.focus,
            focus_re: s.focus_re,
            pause_after_impact: s.pause_after_impact,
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
    /// Process-wide switch the app must apply with `set_gas_disk`.
    pub gas_disk: bool,
    /// Process-wide switch the app must apply with `set_physical_mode`.
    pub physical_mode: bool,
    pub focus: Option<&'static str>,
    /// Close-up framing radius about `focus`, in Earth radii.
    pub focus_re: Option<f64>,
    /// Pause once the scenario's staged aftermath exists.
    pub pause_after_impact: bool,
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
        description: "Earth–Theia giant impact. The impact itself is a single step at any speed, so the scenario pauses on the debris it throws off; press play and the bound debris condenses into a disk over a few days, then drop to 0.01× to watch the disk accrete into a single ~lunar-mass Moon.",
        settings: ScenarioSettings {
            // Theia falls in over ~150 days. At 0.25x (about 6 days per wall
            // second) that is a 25-second approach rather than a two-minute
            // stare at an empty close-up; the impact itself is one physics
            // step at any speed, which is why the scenario pauses on the debris
            // field. Press play: the disk condenses over the next 60 steps.
            // Drop to 0.01x for the disk phase that follows.
            speed: 0.25,
            focus: Some("Earth"),
            // Without this the encounter happens 1 AU from the camera, where
            // Earth is a 0.02-pixel dot.
            focus_re: Some(20.0),
            pause_after_impact: true,
            // The resolved disk is made of rubble: without the gas drag it
            // heats through elastic bounces and rains onto Earth instead of
            // accreting (see `disk_drag` and `MOON_EMBRYO_FRAC`).
            disk_drag: true,
            // The Sun must stay at 4.5 Gyr through the approach and accretion.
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
            speed: 4.0,
            gas_disk: true,
            focus: Some("Giant"),
            ..ScenarioSettings::DEFAULT
        },
        build: build_hot_jupiter,
    },
    Scenario {
        slug: "algol_transfer",
        name: "Algol-type mass transfer",
        description: "A classic Algol-type binary: the evolved donor overflows its Roche lobe onto a main-sequence companion.",
        settings: ScenarioSettings {
            speed: 1.0,
            mass_transfer: true,
            focus: Some("Donor"),
            ..ScenarioSettings::DEFAULT
        },

        build: build_algol,
    },
    Scenario {
        slug: "stellar_death",
        name: "Stellar death",
        description: "A Sun-like star near the end of its life swells and sheds its envelope.",
        settings: ScenarioSettings {
            speed: 1.0,
            aging_mult: 1e8,
            focus: Some("Sun"),
            ..ScenarioSettings::DEFAULT
        },
        build: build_stellar_death,
    },
    Scenario {
        slug: "black_hole_accretion",
        name: "Black-hole accretion",
        description: "A donor star feeds a 10 M☉ black hole through Roche-lobe overflow.",
        settings: ScenarioSettings {
            speed: 2.0,
            mass_transfer: true,
            focus: Some("Donor"),
            ..ScenarioSettings::DEFAULT
        },
        build: build_black_hole_accretion,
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
/// (0.24 of 2 M_Moon ≈ 0.48 M_Moon). The resolved disk needs a nucleus: it has
/// no way to assemble one from tracers alone (see `disk_drag`), and the disk
/// settles into one oligarchic clump per annulus, so a smaller seed never
/// reaches lunar mass. At this share the Moon accretes ~40-50 % of its final
/// mass from the disk, ending near 0.8-1.2 M_Moon depending on the staging.
const MOON_EMBRYO_FRAC: f64 = 0.24;

/// Number of tracer bodies used to sample the unresolved disk. Kept below
/// `PAR_DIRECT_MIN` so the scenario does not contaminate the parallel test
/// suite's rayon pool.
const MOON_DISK_TRACERS: usize = 120;

/// Radial range of the disk, in Earth radii. The inner edge sits just outside
/// the fluid Roche limit (~2.9 R⊕ at 3.34 g/cm³), and the outer edge is close
/// enough to the canonical ~10 R⊕ disk that the embryo can sweep it.
const MOON_DISK_R_MIN_RE: f64 = 3.2;
const MOON_DISK_R_MAX_RE: f64 = 10.0;

/// Bulk density of the disk in g/cm³: Earth-mantle material, which is what a
/// giant-impact disk is made of and what leaves the finished Moon at its real
/// 3.34. A *fixed* density is also what keeps the Roche limit small enough for
/// the disk to coalesce: the planet mass–radius law inflates small bodies
/// until `inside_common_roche` blocks every merge.
const MOON_DISK_DENSITY: f64 = 3.34;

/// Earth's post-impact rotation period. The 5 h day is the canonical outcome
/// of the Moon-forming impact (Stevenson 1987; Canup 2004).
const MOON_IMPACT_DAY_HOURS: f64 = 5.0;

/// Fallback obliquity when the impact leaves no usable spin axis. The disk
/// plane is normally the Earth's post-impact equator, derived from the
/// pair-relative impact angular momentum, not this present-day value.
const MOON_IMPACT_OBLIQUITY_DEG: f64 = 23.5;

/// Proto-Earth mass (M⊕). Present Earth+Moon is 1.0123 M⊕; the proto-Earth is
/// set so the final system, after the impact's escaping debris, matches it to
/// within ~0.5 %.
const MOON_IMPACT_PROTO_EARTH: f64 = 0.952_2;

/// Earth's orbital phase at t = 0, tuned for the grazing giant impact. The
/// prograde side is chosen so the pair's angular momentum is prograde; the
/// model's bound-disk solution is b ≈ 0.6 (~36°), within the literature's
/// 30-60° range, because the canonical 45° prograde geometry leaves too little
/// bound material in this collision model.
const MOON_IMPACT_EARTH_PHASE: f64 = 2.554_256;

/// Theia's orbit: a Mars-mass impactor on a crossing orbit, tuned for the
/// canonical ~1.0-1.1 v_esc encounter (Canup 2004).
const MOON_IMPACT_THEIA_A_AU: f64 = 1.1;
const MOON_IMPACT_THEIA_E: f64 = 0.16;

/// Number of physics steps the resolved disk takes to condense. The tracers
/// and the embryo are released in slices over this many base steps, so the
/// impact's debris field is seen first and the disk grows into place instead
/// of appearing whole in the impact frame.
const MOON_DISK_STEPS: u32 = 60;

/// Steps the finished disk is left to accrete in the N-body model before the
/// sub-grid completion merges the leftover moonlets into Earth. ~125 days at
/// the base step; the canonical disk takes tens of years, so this is a
/// compressed demo, not the physical timescale.
const MOON_ACCRETE_STEPS: u32 = 1200;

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
    /// slice at once. The app uses [`Scenario::start_after_impact`] so the
    /// disk condenses over `MOON_DISK_STEPS` physics steps instead of
    /// appearing whole; the same disk mass and population result.
    ///
    /// Returns false when the scenario has no Earth, no impact debris to
    /// resolve, or the disk has already been staged (a second call would
    /// build a second Moon).
    pub fn seed_after_impact(&self, b: &mut Bodies, seed: u128) -> bool {
        if !self.start_after_impact(b, seed) {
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
    /// does not edit the bodies; it only records the plan, so the app can
    /// pause on the real impact debris field before the condensation begins.
    ///
    /// The claimed mass is removed from the debris on the first slice (an
    /// `ImpactDebris` body that loses only part of its mass contributes the
    /// rest to Earth), and the unclaimed remainder reaccretes onto the
    /// proto-Earth (mass, momentum and centre of mass conserved). That
    /// reaccretion is a sub-grid approximation, but the alternative — leaving
    /// the remainder in orbit — puts a lunar-mass planetesimal through the
    /// resolved disk and grinds it down.
    pub fn start_after_impact(&self, b: &mut Bodies, seed: u128) -> bool {
        if self.slug != "moon_impact" || b.moon_seed.is_some() {
            return false;
        }
        // A second call would eat the first disk: the tracers carry the same
        // `ImpactDebris` origin, so they would be consumed and a second body
        // named "Moon" created. The scenario is staged once per world.
        if b.origin.contains(&BodyOrigin::MoonEmbryo) {
            return false;
        }
        let Some(earth) = b
            .name
            .iter()
            .position(|n| n.as_deref() == Some("Earth"))
            .filter(|&i| !b.dead[i])
        else {
            return false;
        };
        let earth_id = b.id[earth];

        let debris = bound_impact_debris(b, earth);
        let debris_mass: f64 = debris.iter().map(|&i| b.m[i]).sum();
        if debris_mass < MOON_DISK_MIN {
            return false;
        }
        // Take the canonical disk mass from the debris, in ascending order.
        // The actual trim and the unclaimed remainder's reaccretion happen on
        // the first condensation slice, so the paused impact frame still shows
        // the real debris field. The remainder reaccretes onto the proto-Earth
        // conserving mass, momentum and the centre of mass: a leftover
        // lunar-mass planetesimal in orbit ploughs through the resolved disk
        // at km/s and grinds it down.
        let selected_mass = debris_mass.min(MOON_DISK_MASS);
        if selected_mass < MOON_DISK_MIN {
            return false;
        }
        // The disk adds one embryo and `MOON_DISK_TRACERS` tracers over the
        // stage; every grower of `Bodies` has to respect the hard cap.
        if b.len() + MOON_DISK_TRACERS + 1 > MAX_BODIES {
            return false;
        }

        // The disk plane is Earth's post-impact equator, taken from the spin
        // axis the collision model derived from the pair-relative impact L.
        // The spin magnitude is set on the first condensation slice, after the
        // unclaimed bound ejecta has been returned to Earth, so the 5 h day
        // uses the final mass/radius.
        let normal = impact_l_dir(b)
            .or_else(|| earth_spin_axis(b, earth))
            .unwrap_or_else(|| {
                let obl = MOON_IMPACT_OBLIQUITY_DEG.to_radians();
                [obl.sin(), 0.0, obl.cos()]
            });

        // The embryo is the coalescence nucleus; naming it before the disk is
        // let go guarantees the final survivor is the Moon. `pick_survivor`
        // keeps the heavier body of a pair, so every merge it takes part in
        // ends with it surviving and the name following the assembled mass.
        let embryo_mass = MOON_EMBRYO_FRAC * selected_mass;
        let tracer_mass = selected_mass - embryo_mass;
        let per_tracer = tracer_mass / MOON_DISK_TRACERS as f64;
        let mut rng = XorShift::new(seed ^ (earth_id as u128).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let tau = std::f64::consts::TAU;
        // Draw order matters: axis, then phase, then the two tilt angles. It is
        // the sequence the pre-staging seeder used, so the disk layout is
        // unchanged for a given seed.
        let draw = |rng: &mut XorShift, m: f64, r_min: f64, r_span: f64| DiskSpec {
            a: R_EARTH_GM * (r_min + r_span * rng.next_f64()),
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

        b.moon_seed = Some(MoonSeed {
            earth_id,
            steps_left: MOON_DISK_STEPS,
            steps_total: MOON_DISK_STEPS,
            accrete_left: MOON_ACCRETE_STEPS,
            embryo,
            embryo_mass,
            embryo_id: None,
            tracers,
            next_tracer: 0,
            per_step: (MOON_DISK_TRACERS as u32).div_ceil(MOON_DISK_STEPS) as usize,
            normal,
            disk_mass: selected_mass,
            trimmed: false,
            scale: 1.0,
        });
        b.parent_cache_valid = false;
        b.refresh_parent_cache();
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

/// Trim the bound debris by the disk's claim and return the unclaimed bound
/// remainder to Earth, conserving mass, momentum and the centre of mass.
/// Unbound fragments are escaping ejecta and are left untouched. Returns the
/// mass actually claimed (which is below `target` only if debris was lost
/// before the first slice).
fn trim_moon_debris(b: &mut Bodies, earth_id: u64, target: f64) -> f64 {
    let Some(earth) = b.index_of_id(earth_id) else {
        return 0.0;
    };
    // Only bound debris can feed the disk or reaccrete. Unbound fragments are
    // escaping ejecta and are left untouched. Claim the most circular bound
    // material first: it is the closest to the disk this replaces.
    let mut debris: Vec<(usize, f64)> = bound_impact_debris(b, earth)
        .into_iter()
        .map(|i| (i, orbit_info(b, i, earth).ecc))
        .collect();
    debris.sort_by(|a, c| a.1.total_cmp(&c.1).then(a.0.cmp(&c.0)));
    let mut claimed = 0.0;
    let mut fallback_m = 0.0;
    let mut fallback = [0.0f64; 6]; // mass-weighted position, then velocity
    for &(i, _) in &debris {
        let m = b.m[i];
        let take = (target - claimed).clamp(0.0, m);
        claimed += take;
        let rest = m - take;
        if rest > 0.0 {
            fallback_m += rest;
            fallback[0] += rest * b.x[i];
            fallback[1] += rest * b.y[i];
            fallback[2] += rest * b.z[i];
            fallback[3] += rest * b.vx[i];
            fallback[4] += rest * b.vy[i];
            fallback[5] += rest * b.vz[i];
        }
        b.dead[i] = true;
    }
    if fallback_m > 0.0 {
        let total = b.m[earth] + fallback_m;
        b.x[earth] = (b.m[earth] * b.x[earth] + fallback[0]) / total;
        b.y[earth] = (b.m[earth] * b.y[earth] + fallback[1]) / total;
        b.z[earth] = (b.m[earth] * b.z[earth] + fallback[2]) / total;
        b._px[earth] = b.x[earth];
        b._py[earth] = b.y[earth];
        b._pz[earth] = b.z[earth];
        b.vx[earth] = (b.m[earth] * b.vx[earth] + fallback[3]) / total;
        b.vy[earth] = (b.m[earth] * b.vy[earth] + fallback[4]) / total;
        b.vz[earth] = (b.m[earth] * b.vz[earth] + fallback[5]) / total;
        b.set_mass(earth, total);
        b.m_init[earth] += fallback_m;
    }
    if b.any_dead() {
        b.compact();
    }
    claimed
}

/// Advance the staged Moon disk by one base physics step. The first
/// `MOON_DISK_STEPS` calls release the embryo/tracers; the next
/// `MOON_ACCRETE_STEPS` let the N-body disk accrete; the final call merges the
/// leftover bound moonlets into Earth and rebaselines the world.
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
        // Re-check the budget: one integration step may have reimpacted a
        // debris fragment between planning and this first slice. Abandoning
        // the stage here leaves the remaining debris untouched, so no mass is
        // lost (the trim should never be run on a budget below the minimum).
        let debris_mass: f64 = bound_impact_debris(b, earth).iter().map(|&i| b.m[i]).sum();
        if debris_mass < MOON_DISK_MIN {
            return;
        }
        let claimed = trim_moon_debris(b, seed.earth_id, seed.disk_mass);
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
        // Post-impact Earth: a ~5 h day along the impact's angular-momentum
        // axis. The circumplanetary disk follows that equatorial plane. The
        // spin is set here, after the fallback mass, so its inertia matches the
        // final Earth.
        let spin = spin_for_period(
            BodyKind::Planet,
            b.m[earth],
            b.r[earth],
            MOON_IMPACT_DAY_HOURS * 3600.0,
        );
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
            }
        } else {
            let i = push_disk_spec(b, earth, &seed.normal, &seed.embryo, slice);
            b.name[i] = Some("Moon".to_string());
            b.origin[i] = BodyOrigin::MoonEmbryo;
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
    if seed.accrete_left == MOON_ACCRETE_STEPS {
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

/// Merge the remaining bound disk rubble into Earth and finalise the stage.
///
/// The N-body disk leaves a few oligarchs on non-crossing orbits; a real gas
/// disk delivers that material to the planet. This sub-grid completion keeps
/// the scenario's outcome a single Moon instead of a Moon plus stranded
/// moonlets. It conserves mass, momentum and the centre of mass through
/// `merge`; the spin is then reset to the canonical 5 h day because the
/// completion does not model the disk's angular-momentum transfer.
fn finish_moon_accretion(b: &mut Bodies, earth_id: u64) {
    mark_energy(b);
    let Some(earth) = b.index_of_id(earth_id) else {
        return;
    };
    let leftover = bound_impact_debris(b, earth);
    for i in leftover {
        if b.dead[i] {
            continue;
        }
        let Some(earth) = b.index_of_id(earth_id) else {
            return;
        };
        if i == earth {
            continue;
        }
        super::collisions::merge(b, earth, i);
    }
    if b.any_dead() {
        b.compact();
    }
    let Some(earth) = b.index_of_id(earth_id) else {
        return;
    };
    // The completion is sub-grid: it does not model the disk's angular
    // momentum transfer, so keep the canonical 5 h post-impact day instead of
    // letting the merged rubble spin Earth up arbitrarily.
    let normal = b.pole[earth]
        .or_else(|| impact_l_dir(b))
        .unwrap_or([0.0, 0.0, 1.0]);
    let spin = spin_for_period(
        BodyKind::Planet,
        b.m[earth],
        b.r[earth],
        MOON_IMPACT_DAY_HOURS * 3600.0,
    );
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

/// Run the remaining release slices and the accretion countdown now. Used
/// before a save or a replay snapshot so the world is never stored
/// half-condensed or half-accreted. The accretion steps need real physics, so
/// this advances the world rather than just draining the stage.
pub fn finish_moon_seed(b: &mut Bodies) {
    while b.moon_seed.as_ref().is_some_and(|s| s.steps_left > 0) {
        moon_condense(b);
    }
    while b.moon_seed.is_some() {
        advance(b, DT);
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

fn build_moon_impact(b: &mut Bodies) -> Vec<String> {
    *b = Bodies::with_capacity(8);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.name[sun] = Some("Sun".to_string());
    // The Moon formed ~4.5 Gya; the scenario freezes stellar aging so the Sun
    // stays at the present-day 4.5 Gyr through the impact and accretion.
    b.age_gyr[sun] = 4.5;
    // Proto-Earth on a near-circular 1 AU orbit. The phase is tuned so Earth
    // meets Theia at the outbound crossing with the canonical 45° geometry
    // (b ≈ 0.707).
    let earth = super::presets::push_orbit(
        b,
        sun,
        1.0,
        0.02,
        MOON_IMPACT_PROTO_EARTH,
        MOON_IMPACT_EARTH_PHASE,
    );
    b.name[earth] = Some("Earth".to_string());
    // Theia: a Mars-mass impactor on a crossing orbit. Starting at aphelion
    // gives ~150 days of approach; the tuned crossing is the canonical
    // moderate-velocity ~1.0-1.1 v_esc encounter (Canup 2004).
    let theia = super::presets::push_orbit(
        b,
        sun,
        MOON_IMPACT_THEIA_A_AU,
        MOON_IMPACT_THEIA_E,
        0.1,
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
    b.age_gyr[sun] = 0.005;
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
    // Donor: 1.2 M☉, 4.75 Gyr (early subgiant, ≈1.9 R☉), so its surface
    // overfills the Roche lobe at a = 0.0215 AU. Companion: 0.9 M☉, coeval
    // and still on the main sequence. q = 1.33 is below the 1.4 giant-donor
    // stability limit, so this transfers rather than merging.
    let donor_m = 1.2 * M_SUN_ME;
    let companion_m = 0.9 * M_SUN_ME;
    let donor = b.push(0.0, 0.0, 0.0, 0.0, donor_m, BodyKind::Star);
    b.name[donor] = Some("Donor".to_string());
    b.age_gyr[donor] = 4.75;
    b.set_mass(donor, donor_m);
    let companion = super::presets::push_orbit(b, donor, 0.0215, 0.0, companion_m, 0.0);
    b.kind[companion] = BodyKind::Star;
    b.name[companion] = Some("Companion".to_string());
    b.age_gyr[companion] = 4.75;
    b.set_mass(companion, companion_m);
    finish(b);
    Vec::new()
}

fn build_stellar_death(b: &mut Bodies) -> Vec<String> {
    *b = Bodies::with_capacity(8);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.name[sun] = Some("Sun".to_string());
    let t_ms = star_lifetime_gyr(BodyKind::Star, M_SUN_ME);
    set_star_age(b, sun, t_ms * (1.0 + EVO_POST_MS_FRAC * 0.82));
    let p = super::presets::push_orbit(b, sun, 1.2, 0.03, 1.0, 0.0);
    b.name[p] = Some("Planet".to_string());
    finish(b);
    Vec::new()
}

fn build_black_hole_accretion(b: &mut Bodies) -> Vec<String> {
    *b = Bodies::with_capacity(8);
    let m_bh = 10.0 * M_SUN_ME;
    let bh = b.push(0.0, 0.0, 0.0, 0.0, m_bh, BodyKind::BlackHole);
    b.name[bh] = Some("Black hole".to_string());
    // A 1 M☉ star at 11.2 Gyr is on the asymptotic giant branch (radius
    // ≈1.0 AU). At 4.8 AU its Roche lobe is just under that radius, so the
    // overflow is small and the donor stays in contact long enough for the
    // accretion disk to remain lit. A main-sequence donor at 0.018 AU gave a
    // huge overflow whose 2%-per-step cap detached it within one step.
    let donor = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.name[donor] = Some("Donor".to_string());
    b.age_gyr[donor] = 11.2;
    b.set_mass(donor, M_SUN_ME);
    let a = 4.8 * au_in_gm();
    let v = (G * (m_bh + b.m[donor]) / a).sqrt();
    b.x[donor] = a;
    b._px[donor] = a;
    b.vy[donor] = v;
    finish(b);
    Vec::new()
}
