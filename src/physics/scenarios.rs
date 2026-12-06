//! Curated scenario presets. Unlike the measured library, these are small
//! demonstrations of a process: a moon-forming impact, a migrating giant, mass
//! transfer, stellar death and accretion onto a black hole.
//!
//! Each builder leaves a fully finalised `Bodies` (centre of mass, forces,
//! parent cache, energy baseline and dust). The UI applies the settings and
//! camera after the spawn, so a scenario can be reloaded deterministically.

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
        paused: false,
        gas_disk: false,
        mass_transfer: false,
        physical_mode: false,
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
}

/// All scenarios, in display order.
pub const SCENARIOS: &[Scenario] = &[
    Scenario {
        slug: "moon_impact",
        name: "Moon-forming impact",
        description: "A Mars-sized body strikes the proto-Earth. Watch the debris disk coalesce into a moon.",
        settings: ScenarioSettings {
            speed: 2.0,
            paused: false,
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
        name: "Algol mass transfer",
        description: "The evolved donor overflows its Roche lobe onto its companion, the classic Algol paradox.",
        settings: ScenarioSettings {
            speed: 1.0,
            mass_transfer: true,
            aging_mult: 1.0,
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
            aging_mult: 1e6,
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
    let earth = super::presets::push_orbit(b, sun, 1.0, 0.02, 1.0, 0.0);
    b.name[earth] = Some("Earth".to_string());
    let theia = super::presets::push_orbit(b, sun, 1.02, 0.12, 0.1, 0.0);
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
    *b = Bodies::with_capacity(64);
    match load_preset_by_slug("algol") {
        Some(preset) => spawn_from_preset(b, &preset),
        None => Vec::new(),
    }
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
    let a = 0.12 * au_in_gm();
    let v = (G * (m_bh + M_SUN_ME) / a).sqrt();
    let donor = b.push(a, 0.0, 0.0, v, M_SUN_ME, BodyKind::Star);
    b.name[donor] = Some("Donor".to_string());
    finish(b);
    Vec::new()
}
