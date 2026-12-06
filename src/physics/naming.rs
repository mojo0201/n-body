//! Classification and human-readable naming for every body in the simulation.
//!
//! Two naming layers are provided:
//!   * `class_name` — a coarse physical label ("rocky", "red giant", ...).
//!   * `body_class` — same, but promotes a spawned planet that orbits another
//!     spawned planet to "moon".
//!
//! Heavy callers (UI tables, tooltips) hit these functions every frame, so the
//! static-string variants return `Cow<'static, str>` to avoid heap allocation.

use std::borrow::Cow;
use std::fmt::Write;

use super::*;

// ---------------------------------------------------------------------------
// Mass -> class mappings (pure, allocation-free).
// ---------------------------------------------------------------------------

/// Bulk-composition class for a planet, from its mass in Earth masses.
///
/// `MASS_CLASS_NAMES` is indexed by `mass_class_index`, and `planet_thermal_class`
/// indexes its label table by the same number, so the two can never disagree.
pub fn planet_class(m: f64) -> &'static str {
    MASS_CLASS_NAMES[mass_class_index(m)]
}

/// Names of the five mass classes, in ascending mass order.
const MASS_CLASS_NAMES: [&str; 5] = [
    "rocky",
    "super-earth",
    "ice giant",
    "gas giant",
    "super-jupiter",
];

/// Index into `MASS_CLASS_NAMES` / `THERMAL_LABELS` for a mass in Earth masses.
///
/// Non-finite masses fall through every `<` and land on `super-jupiter`, which
/// is what the old `planet_class` chain did too.
#[inline]
fn mass_class_index(m: f64) -> usize {
    if m < CLASS_ROCKY_MAX {
        0
    } else if m < CLASS_SE_MAX {
        1
    } else if m < CLASS_ICE_MAX {
        2
    } else if m < CLASS_GAS_MAX {
        3
    } else {
        4
    }
}

/// Thermal descriptor labels: `[mass class][thermal band]`, band 0 = frozen,
/// 1 = temperate/warm, 2 = hot, 3 = ultra-hot. Static strings because the body
/// list and the inspector call `class_name` for every visible body every frame.
const THERMAL_LABELS: [[&str; 4]; 5] = [
    [
        "frozen rocky world",
        "temperate rocky world",
        "hot rocky world",
        "lava world",
    ],
    [
        "frozen super-earth",
        "temperate super-earth",
        "hot super-earth",
        "lava super-earth",
    ],
    [
        "ice giant",
        "warm ice giant",
        "hot ice giant",
        "ultra-hot ice giant",
    ],
    [
        "gas giant",
        "warm gas giant",
        "hot Jupiter",
        "ultra-hot Jupiter",
    ],
    [
        "super-jupiter",
        "warm super-Jupiter",
        "hot super-Jupiter",
        "ultra-hot super-Jupiter",
    ],
];

// One row per mass class, four bands per row: a row added to one table but not
// the other would be an out-of-bounds index at runtime.
const _: () =
    assert!(MASS_CLASS_NAMES.len() == THERMAL_LABELS.len() && THERMAL_LABELS[0].len() == 4);

/// Main-sequence spectral class (M..O) from mass, expressed in solar masses.
pub fn star_class(m: f64) -> char {
    let s = m / M_SUN_ME;
    if s < CLASS_STAR_M_MAX {
        'M'
    } else if s < CLASS_STAR_K_MAX {
        'K'
    } else if s < CLASS_STAR_G_MAX {
        'G'
    } else if s < CLASS_STAR_F_MAX {
        'F'
    } else if s < CLASS_STAR_A_MAX {
        'A'
    } else if s < CLASS_STAR_B_MAX {
        'B'
    } else {
        'O'
    }
}

/// Spectral class for a brown dwarf from its *mass* (in Jupiter masses).
///
/// Note this is the mass-based approximation; use `bd_class_for_temp` when a
/// surface temperature is already available.
pub fn bd_class(m: f64) -> char {
    let mj = m / JUPITER_MASS;
    if mj >= 55.0 {
        'M'
    } else if mj >= 35.0 {
        'L'
    } else if mj >= 20.0 {
        'T'
    } else {
        'Y'
    }
}

/// Promotes a small body in the dwarf-planet mass window to `DwarfPlanet`,
/// otherwise leaves it as `Planet`.
pub fn classify_small_body(m: f64) -> BodyKind {
    if (BELT_DWARF_M_MIN..=DWARF_M_MAX).contains(&m) {
        BodyKind::DwarfPlanet
    } else {
        BodyKind::Planet
    }
}

// ---------------------------------------------------------------------------
// Bodies -> human-readable class labels.
// ---------------------------------------------------------------------------

/// Thermal band index into `THERMAL_LABELS`: 0 frozen, 1 temperate, 2 hot,
/// 3 ultra-hot.
#[inline]
fn thermal_band(t: f64) -> usize {
    if t >= CLASS_THERMAL_ULTRA_HOT_MAX {
        3
    } else if t >= CLASS_THERMAL_HOT_MAX {
        2
    } else if t >= CLASS_THERMAL_WARM_MAX {
        1
    } else {
        0
    }
}

/// Thermal descriptor for a planet, from the light of its host.
///
/// Combines the mass class (`planet_class`) with the equilibrium temperature of
/// `climate::planet_equilibrium_temp` — the same estimate the colour ramp uses,
/// so label and colour cannot disagree. Returns `None` when there is no host
/// light to judge by: a stale parent cache, no host, or a host without a
/// photosphere (a black hole). Callers fall back to the bare mass class.
///
/// The bands are `CLASS_THERMAL_*`; throughout, "hot Jupiter" is a gas giant at
/// 900 K+ and "lava world" is bare rock at 2000 K+, which is how both read in
/// the planet panel.
pub fn planet_thermal_class(b: &Bodies, i: usize) -> Option<&'static str> {
    let t = planet_equilibrium_temp(b, i)?;
    if !t.is_finite() {
        return None;
    }
    Some(THERMAL_LABELS[mass_class_index(b.m[i])][thermal_band(t)])
}

/// Coarse physical classification of a body, ignoring hierarchy.
///
/// Static labels are returned as borrowed `Cow`s so that the common callers
/// (table rendering, `Display` impls) don't allocate. Only the star and
/// brown-dwarf branches build a string with `format!`.
pub fn class_name(b: &Bodies, i: usize) -> Cow<'static, str> {
    // Hoist the discriminant; the `Spawned` arm needs it again.
    let kind = b.kind[i];
    match kind {
        BodyKind::BlackHole => "black hole".into(),
        BodyKind::NeutronStar => {
            // A neutron star's label is its rotation: recycled millisecond
            // pulsars, ordinary radio pulsars, and everything spun past the
            // death line, which no longer beams. `spin_period_s` is INFINITY for
            // an unspun body, so that falls through to "neutron star".
            let p = spin_period_s(b, i);
            if p <= NS_SPIN_MS_MAX_S {
                "millisecond pulsar".into()
            } else if p <= NS_SPIN_PULSAR_MAX_S {
                "pulsar".into()
            } else {
                "neutron star".into()
            }
        }
        BodyKind::WhiteDwarf => "white dwarf".into(),
        BodyKind::BrownDwarf => match bd_class_for_temp(bd_state(b.m[i], b.age_gyr[i]).temperature)
        {
            'M' => "M-type brown dwarf",
            'L' => "L-type brown dwarf",
            'T' => "T-type brown dwarf",
            _ => "Y-type brown dwarf",
        }
        .into(),
        BodyKind::Star => match phase_of(b, i) {
            Some(StellarPhase::RedGiant) => "red giant".into(),
            Some(StellarPhase::Subgiant) => "subgiant".into(),
            Some(StellarPhase::AsymptoticGiant) => "asymptotic giant".into(),
            Some(StellarPhase::RedSupergiant) => "red supergiant".into(),
            Some(StellarPhase::WolfRayet) => "Wolf-Rayet star".into(),
            _ => match star_class(b.m[i]) {
                'M' => "M-type star",
                'K' => "K-type star",
                'G' => "G-type star",
                'F' => "F-type star",
                'A' => "A-type star",
                'B' => "B-type star",
                _ => "O-type star",
            }
            .into(),
        },
        BodyKind::Planet | BodyKind::DwarfPlanet => match b.origin[i] {
            BodyOrigin::AsteroidBelt => "asteroid".into(),
            BodyOrigin::KuiperCold => "cold classical KBO".into(),
            BodyOrigin::KuiperHot => "hot classical KBO".into(),
            BodyOrigin::KuiperResonant => "resonant KBO".into(),
            BodyOrigin::KuiperScattered => "scattered KBO".into(),
            BodyOrigin::Trojan => "Trojan".into(),
            BodyOrigin::Hilda => "Hilda".into(),
            BodyOrigin::ImpactDebris => "fragment".into(),
            BodyOrigin::TidalDebris => "tidal fragment".into(),
            BodyOrigin::BackgroundDebris => "debris".into(),
            BodyOrigin::Comet => "comet".into(),
            BodyOrigin::Interstellar => "interstellar object".into(),
            BodyOrigin::RoguePlanet => "rogue planet".into(),
            BodyOrigin::Centaur => "Centaur".into(),
            BodyOrigin::NearEarth => "near-Earth object".into(),
            BodyOrigin::Damocloid => "Damocloid".into(),
            BodyOrigin::ActiveAsteroid => "active asteroid".into(),
            BodyOrigin::InterstellarComet => "interstellar comet".into(),
            BodyOrigin::IrregularMoon => "irregular moon".into(),
            BodyOrigin::MoonEmbryo => "moon embryo".into(),
            BodyOrigin::Spawned => {
                if kind == BodyKind::Planet {
                    // The host's light is what a planet's label should say
                    // ("hot Jupiter", "lava world"); fall back to the mass
                    // class when there is no host to judge by — a stale parent
                    // cache, an orphan, or a dark host.
                    match planet_thermal_class(b, i) {
                        Some(t) => t.into(),
                        None => planet_class(b.m[i]).into(),
                    }
                } else {
                    "dwarf planet".into()
                }
            }
        },
    }
}

/// `class_name`, but upgrades a spawned planet orbiting another spawned
/// planet to the label "moon".
pub fn body_class(b: &Bodies, i: usize) -> Cow<'static, str> {
    body_class_with_parent(b, i, find_parent(b, i))
}

/// Same as `body_class`, but accepts a pre-computed parent index so callers
/// that need the parent for other columns don't call `find_parent` twice.
pub fn body_class_with_parent(b: &Bodies, i: usize, parent: Option<usize>) -> Cow<'static, str> {
    let kind_i = b.kind[i];
    if matches!(kind_i, BodyKind::Planet | BodyKind::DwarfPlanet)
        && matches!(b.origin[i], BodyOrigin::Spawned | BodyOrigin::MoonEmbryo)
        && let Some(p) = parent
    {
        // Read each field once; `matches!` + the origin check would
        // otherwise re-bounds-check.
        let kind_p = b.kind[p];
        if matches!(kind_p, BodyKind::Planet | BodyKind::DwarfPlanet)
            && b.origin[p] == BodyOrigin::Spawned
        {
            return "moon".into();
        }
    }
    class_name(b, i)
}

// ---------------------------------------------------------------------------
// Mass / tag formatting.
// ---------------------------------------------------------------------------

/// Appends the mass-with-unit string into `out`.
///
/// Split from `mass_str` so `tag` can build its final string in one buffer
/// instead of allocating a temporary per mass.
fn write_mass(out: &mut String, m: f64) {
    if m >= 1e4 {
        let _ = write!(out, "{:.2} M☉", m / M_SUN_ME);
    } else if m < 10.0 {
        let _ = write!(out, "{:.2} M⊕", m);
    } else {
        let _ = write!(out, "{:.0} M⊕", m);
    }
}

/// Standalone mass formatter. Equivalent to the old implementation, but
/// writes into a pre-sized buffer and avoids an extra allocation.
pub fn mass_str(m: f64) -> String {
    // Worst case "1234.56 M☉" ≈ 12 bytes; 24 is comfortable.
    let mut s = String::with_capacity(24);
    write_mass(&mut s, m);
    s
}

/// One-line display tag for a body: either "Name (mass)" or, for unnamed
/// bodies, "#id class (mass)".
///
/// Builds the result in a single pre-sized `String`; the old version
/// allocated once for `mass_str` and again for the join.
pub fn tag(b: &Bodies, i: usize) -> String {
    let mut s = String::with_capacity(48);
    match &b.name[i] {
        Some(n) => {
            s.push_str(n);
            s.push_str(" (");
            write_mass(&mut s, b.m[i]);
            s.push(')');
        }
        None => {
            let _ = write!(s, "#{} {} (", b.id[i], class_name(b, i));
            write_mass(&mut s, b.m[i]);
            s.push(')');
        }
    }
    s
}

/// Brown-dwarf spectral class from surface temperature (K).
///
/// Thresholds match the standard M/L/T/Y sequence; keep them in sync with
/// `bd_class` (which uses mass thresholds from the same temperature mapping).
pub fn bd_class_for_temp(t: f64) -> char {
    if t >= 2300.0 {
        'M'
    } else if t >= 1300.0 {
        'L'
    } else if t >= 500.0 {
        'T'
    } else {
        'Y'
    }
}
