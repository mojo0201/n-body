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
    /// Pause once the scenario's staged aftermath exists (the Moon-forming disk
    /// has been resolved), so the moment is not missed at any speed.
    pub pause_after_impact: bool,
    /// Gas drag on circumplanetary debris (`physics::set_disk_drag`). A disk of
    /// rubble only accretes instead of grinding itself up when the eccentricity
    /// the impact leaves behind is damped, which is what the gas does.
    pub disk_drag: bool,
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
        set_evolution_rate(b, evolution_rate_for_aging(aging_mult));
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
}

/// All scenarios, in display order.
pub const SCENARIOS: &[Scenario] = &[
    Scenario {
        slug: "moon_impact",
        name: "Moon-forming impact",
        description: "Earth–Theia giant impact. The impact itself is a single step at any speed, so the scenario pauses as the disk forms; drop to 0.01× to watch the disk accrete into the Moon.",
        settings: ScenarioSettings {
            // Theia falls in over ~150 days. At 0.25x (about 6 days per wall
            // second) that is a 25-second approach rather than a two-minute
            // stare at an empty close-up; the impact itself is one physics
            // step at any speed, which is why the scenario pauses as the disk
            // is resolved. Drop to 0.01x for the disk phase that follows.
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
/// (0.15 of 2 M_Moon ≈ 0.3 M_Moon). The resolved disk needs a nucleus: it has
/// no way to assemble one from tracers alone (see `disk_drag`), and the disk
/// settles into one oligarchic clump per annulus, so a smaller seed never
/// reaches lunar mass. At this share the Moon accretes ~60 % of its final mass
/// from the disk, ending near 0.7 M_Moon.
const MOON_EMBRYO_FRAC: f64 = 0.15;

/// Number of tracer bodies used to sample the unresolved disk. Kept below
/// `PAR_DIRECT_MIN` so the scenario does not contaminate the parallel test
/// suite's rayon pool.
const MOON_DISK_TRACERS: usize = 120;

/// Radial range of the disk, in Earth radii. It lies outside the Roche limit
/// (~1.9 R⊕ at this density), so the whole disk can coalesce.
const MOON_DISK_R_MIN_RE: f64 = 4.0;
const MOON_DISK_R_MAX_RE: f64 = 11.0;

/// Bulk density of the disk in g/cm³: Earth-mantle material, which is what a
/// giant-impact disk is made of and what leaves the finished Moon at its real
/// 3.3. A *fixed* density is also what keeps the Roche limit small enough for
/// the disk to coalesce: the planet mass–radius law inflates small bodies
/// until `inside_common_roche` blocks every merge.
const MOON_DISK_DENSITY: f64 = 3.3;

/// Earth's post-impact rotation period and obliquity.
const MOON_IMPACT_DAY_HOURS: f64 = 5.0;
const MOON_IMPACT_OBLIQUITY_DEG: f64 = 23.5;

impl Scenario {
    /// Resolve the sparse impact debris of the Moon-forming scenario into a
    /// dense circumplanetary disk and grow the Moon.
    ///
    /// Called once, after the collision has produced `ImpactDebris` bodies.
    /// The seeder takes up to `MOON_DISK_MASS` of the impact debris as the
    /// resolved circumplanetary disk, returns the rest to the proto-Earth,
    /// replaces the disk with a named `MoonEmbryo` plus tracers, gives Earth
    /// its post-impact spin, and lets the existing `coalesce_debris` pass
    /// accrete the disk onto the embryo. Returns false when the scenario has no
    /// Earth, no impact debris to resolve, or the disk has already been staged
    /// (a second call would build a second Moon).
    pub fn seed_after_impact(&self, b: &mut Bodies, seed: u128) -> bool {
        if self.slug != "moon_impact" {
            return false;
        }
        seed_moon_disk(b, seed)
    }
}
fn seed_moon_disk(b: &mut Bodies, seed: u128) -> bool {
    // A second call would eat the first disk: the tracers carry the same
    // `ImpactDebris` origin, so they would be consumed and a second body named
    // "Moon" created. The scenario is staged once per world.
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

    // Split the impact debris in two: the canonical disk mass becomes the
    // resolved circumplanetary disk, and everything else the impact threw off
    // reaccretes onto the proto-Earth. A giant impact's ejecta settles into the
    // disk, escapes, or reaccretes; the model resolves only a few large
    // fragments, so leaving the unclaimed remainder in orbit would put a
    // lunar-mass planetesimal through the resolved disk at kilometres per
    // second, and nothing here (no gas, no collisional damping) would stop it
    // grinding the disk apart.
    let debris: Vec<usize> = (0..b.len())
        .filter(|&i| !b.dead[i] && b.origin[i] == BodyOrigin::ImpactDebris)
        .collect();
    let debris_mass: f64 = debris.iter().map(|&i| b.m[i]).sum();
    if debris_mass < MOON_DISK_MIN {
        return false;
    }
    let selected_mass = debris_mass.min(MOON_DISK_MASS);
    // Everything the disk does not claim reaccretes onto the proto-Earth,
    // conserving mass, momentum and the centre of mass.
    let mut fallback_m = 0.0;
    let mut fallback = [0.0f64; 6]; // mass-weighted position, then velocity
    let mut claimed = 0.0;
    for &i in &debris {
        let m = b.m[i];
        let take = (selected_mass - claimed).clamp(0.0, m);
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
    b.compact();
    let Some(earth) = b.index_of_id(earth_id) else {
        return false;
    };

    // Post-impact Earth: a ~5 h day and the canonical 23.5° obliquity. The
    // circumplanetary disk follows the equatorial plane.
    let obl = MOON_IMPACT_OBLIQUITY_DEG.to_radians();
    let normal = [obl.sin(), 0.0, obl.cos()];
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

    // The embryo is the coalescence nucleus; naming it before the disk is let
    // go guarantees the final survivor is the Moon. `pick_survivor` keeps the
    // heavier body of a pair, so every merge it takes part in ends with it
    // surviving and the name following the assembled mass.
    let embryo_mass = MOON_EMBRYO_FRAC * selected_mass;
    let tracer_mass = selected_mass - embryo_mass;
    let mut rng = XorShift::new(seed ^ (earth_id as u128).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let tau = std::f64::consts::TAU;

    let push_disk_body = |b: &mut Bodies, m: f64, r_re: f64, rng: &mut XorShift| -> usize {
        let a = R_EARTH_GM * r_re;
        let phi = rng.next_f64() * tau;
        let tilt = (0.015 * rng.next_f64(), rng.next_f64() * tau);
        let i =
            super::spawn::push_circular_about(b, earth, normal, tilt, a, phi, m, BodyKind::Planet);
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
    };

    let embryo = push_disk_body(
        b,
        embryo_mass,
        MOON_DISK_R_MIN_RE + 1.5 + rng.next_f64() * 2.0,
        &mut rng,
    );
    b.name[embryo] = Some("Moon".to_string());
    b.origin[embryo] = BodyOrigin::MoonEmbryo;

    if tracer_mass > 0.0 {
        let per = tracer_mass / MOON_DISK_TRACERS as f64;
        for _ in 0..MOON_DISK_TRACERS {
            let u = rng.next_f64();
            let r_re = MOON_DISK_R_MIN_RE + (MOON_DISK_R_MAX_RE - MOON_DISK_R_MIN_RE) * u;
            push_disk_body(b, per, r_re, &mut rng);
        }
    }

    // The disk replaces debris with different momenta, so the barycentre would
    // drift; recentring is the same step `finish` takes for a builder.
    recenter_com(b);
    b.parent_cache_valid = false;
    b.refresh_parent_cache();
    compute_accel(b);
    rebase_energy(b);
    let tracers = if tracer_mass > 0.0 {
        MOON_DISK_TRACERS
    } else {
        0
    };
    let text = format!(
        "Moon-forming disk resolved: {tracers} tracers and a {:.3} M⊕ Moon embryo",
        embryo_mass
    );
    let (x, y) = (b.x[earth], b.y[earth]);
    b.log(EventKind::Evolve, text, x, y);
    true
}

fn build_moon_impact(b: &mut Bodies) -> Vec<String> {
    *b = Bodies::with_capacity(8);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.name[sun] = Some("Sun".to_string());
    // Earth sits on a near-circular 1 AU orbit. The exact phase is chosen so
    // it reaches the orbital intersection with Theia's orbit as Theia falls
    // through it; the small offset makes the impact grazing (b ≈ 0.65).
    let earth = super::presets::push_orbit(b, sun, 1.0, 0.02, 1.0, 2.144_55);
    b.name[earth] = Some("Earth".to_string());
    // Theia: a Mars-sized impactor on a 1.1 AU, e = 0.35 orbit. Starting at
    // aphelion gives ~150 days of approach; the inbound crossing at 1 AU is at
    // ~1.4× the pair escape speed, the grazing giant-impact regime rather than
    // the old ~1.6–1.9× crossing.
    let theia = super::presets::push_orbit(b, sun, 1.1, 0.35, 0.1, std::f64::consts::PI);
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
