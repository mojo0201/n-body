//! Curated scenario presets. Unlike the measured library, these are small
//! demonstrations of a process: a giant impact, a migrating giant, mass
//! transfer, stellar death and accretion onto a black hole.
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
}

/// All scenarios, in display order.
pub const SCENARIOS: &[Scenario] = &[
    Scenario {
        slug: "moon_impact",
        name: "Giant impact",
        description: "A Mars-sized body strikes the proto-Earth, throwing off a debris disk.",
        settings: ScenarioSettings {
            speed: 1.0,
            focus: Some("Earth"),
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

fn build_moon_impact(b: &mut Bodies) -> Vec<String> {
    *b = Bodies::with_capacity(8);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.name[sun] = Some("Sun".to_string());
    // Earth sits on a near-circular 1 AU orbit. Its mean anomaly is chosen so
    // it reaches the orbital intersection at ~258° just as Theia falls
    // through it. The two orbits cross where r_E(ν) = r_T(ν), at ν ≈ 4.5045;
    // the +8.7e-5 rad offset shifts the meeting point by about 0.6 contact
    // radii, making the impact grazing rather than head-on.
    let earth = super::presets::push_orbit(b, sun, 1.0, 0.02, 1.0, 1.410_95);
    b.name[earth] = Some("Earth".to_string());
    // Theia is a Mars-sized impactor on a 1.2 AU, e = 0.5 orbit. Starting at
    // aphelion gives the user ~180 days of approach before the inbound
    // crossing at 1 AU, where the relative speed is about 15 km/s (≈1.6× the
    // pair escape speed). That is above the merge threshold, so the collision
    // runs the disruption/disk branch; the 1.02 AU e = 0.12 orbit this
    // scenario used before crossed at ~3 km/s and always merged.
    let theia = super::presets::push_orbit(b, sun, 1.2, 0.5, 0.1, std::f64::consts::PI);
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
