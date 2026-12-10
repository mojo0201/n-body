//! Data-driven system presets, belt specs, and Solar System spawning.
//!
//! Three layers live in this file:
//!
//! 1. **Presets** (`SystemPreset` and friends): serde-deserialized JSON
//!    describing a single system — star, companions, planets, moons, belts.
//! 2. **Belt specs** (`BeltSpec`, `InnerBelt`, `OuterBelt`, `OuterPopulation`):
//!    the *runtime* description of a small-body population. Presets map into
//!    specs, and so does the procedural `belt_spec_for` path used by the
//!    non-preset spawn code.
//! 3. **Spawners**: functions that turn a preset into `Bodies` — either a
//!    single system, or a cluster of Solar System copies arranged on a ring.

use super::*;
use std::fs;
use std::path::{Path, PathBuf};

/// Coarse classification of a system's small-body architecture. Picked by
/// `belt_spec_for` from the star, its age/metallicity, and the planets'
/// arrangement; lets other code (UI labels, statistics) reason about "what
/// kind of system is this" without re-deriving it from the individual belts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BeltArchetype {
    SolarType,
    YoungDebrisDisk,
    HotJupiter,
    CompactChain,
    /// Old, quiet, giant-poor system with a modest outer belt only.
    Sparse,
    /// A giant-free system with a cold Neptune just outside the snow line.
    /// The Neptune sculpts the Kuiper belt instead of a Jupiter/Saturn pair:
    /// 3:2 and 2:1 resonances, a scattered tail tied to its pericentre, and
    /// an asteroid belt whose outer edge is the planet's orbit.
    NeptuneSculpted,
    NoBelt,
    BinaryS,
    BinaryP,
    Evolved,
}

/// Runtime description of every small-body population in a system.
///
/// Two mass budgets are carried separately because they are drawn from
/// different physical populations and are spawned by different code paths:
///
/// * `total_mass` is the *inner* budget — main-belt asteroids, Hildas,
///   Trojans. Lumped together because the spawner treats them as "rocky,
///   short-period small bodies".
/// * `outer_mass` is the *outer* (Kuiper-like) budget, split across the
///   `OuterPopulation`s in `outer`.
///
/// Keeping them separate avoids a whole class of "belt mass went to the
/// wrong reservoir" bugs that appear when a single mass is divided between
/// inner and outer populations.
#[derive(Clone, Debug)]
pub struct BeltSpec {
    pub archetype: BeltArchetype,
    /// Inner/trojan/Hilda mass budget, in Earth masses.
    pub total_mass: f64,
    /// Outer/Kuiper mass budget, in Earth masses. Distinct from `total_mass`;
    /// see the type-level comment.
    pub outer_mass: f64,
    pub inner: Option<InnerBelt>,
    pub outer: Option<OuterBelt>,
    pub trojans: Vec<Trojan>,
    pub gaps: Vec<Gap>,
}

/// A single asteroid-belt-like annulus: a radial span, a share of the
/// system's inner-belt mass, and a broken-power-law size distribution.
#[derive(Clone, Debug)]
pub struct InnerBelt {
    pub a_lo_au: f64,
    pub a_hi_au: f64,
    /// Fraction of the parent belt's `total_mass` that this belt receives.
    pub mass_frac: f64,
    /// Rayleigh scale of orbital eccentricities. 0.10 is the classic
    /// main-belt value; higher values produce a more dynamically hot belt.
    pub e_sigma: f64,
    /// Log-log slope of the cumulative mass function.
    pub plaw: f64,
    pub m_min: f64,
    pub m_max: f64,
    /// Authored tracer count. `None` (every procedurally generated belt) means
    /// "let the spawner decide from the mass"; `Some(n)` pins this part to `n`
    /// bodies, taken off the top of the budget before the mass-proportional
    /// split. It changes only *where* the tracers sit, not the belt's mass, so
    /// it cannot make a preset spawn more than `belt_budget` bodies.
    pub tracers: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct OuterBelt {
    pub populations: Vec<OuterPopulation>,
}

/// One dynamical class of outer-belt body (cold classical, hot classical,
/// resonant, scattered). Populations overlap radially; they are separated
/// by their eccentricity distribution and, for scattered bodies, by a
/// pericentre prescription.
#[derive(Clone, Debug)]
pub struct OuterPopulation {
    pub kind: BodyOrigin,
    pub a_lo_au: f64,
    pub a_hi_au: f64,
    /// Fraction of the parent outer-belt mass assigned to this population.
    /// The `mass_frac` values across an `OuterBelt` sum to ~0.9 by design —
    /// the remainder is the "grains/dust" tail (see `spawn_belts`).
    pub mass_frac: f64,
    pub e_sigma: f64,
    /// When `Some(a_giant)`, eccentricities are drawn so the pericentre
    /// lands near `a_giant`. Used to model scattered objects, whose orbits
    /// were raised by close encounters with that giant.
    pub q_frac: Option<f64>,
    pub plaw: f64,
    pub m_min: f64,
    pub m_max: f64,
    /// Authored tracer count; see `InnerBelt::tracers`.
    pub tracers: Option<usize>,
}

/// A Trojan cloud at a giant planet's L4/L5 point.
#[derive(Clone, Debug)]
pub struct Trojan {
    /// Semi-major axis of the parent giant, in AU.
    pub giant_a_au: f64,
    /// Fraction of Trojans placed at the leading (L4) point. The rest go to
    /// L5. Real clouds are slightly asymmetric; 0.5 is the neutral choice.
    pub leading_frac: f64,
    pub mass_frac: f64,
}

/// A Kirkwood-style gap in the belt, e.g. the 3:1 resonance with Jupiter.
#[derive(Clone, Debug)]
pub struct Gap {
    pub a_au: f64,
    pub width_au: f64,
}

impl BeltSpec {
    pub fn empty() -> Self {
        Self {
            archetype: BeltArchetype::NoBelt,
            total_mass: 0.0,
            outer_mass: 0.0,
            inner: None,
            outer: None,
            trojans: Vec::new(),
            gaps: Vec::new(),
        }
    }

    /// True when no belt would actually spawn anything. The thresholds sit
    /// above the minimum particle mass so that rounding noise can't cause
    /// a "belt exists but contains zero bodies" ghost state.
    pub fn is_empty(&self) -> bool {
        self.total_mass < 1e-6
            && self.outer_mass < 1e-6
            && self.inner.is_none()
            && self.outer.is_none()
    }
}

/// Pick the belt architecture of a procedurally generated system.
///
/// The decision tree below is deliberately shallow: the branches correspond
/// to observational categories (hot-Jupiter systems, compact chains, young
/// debris disks, Solar analogues, quiet old systems), not to any detailed
/// dynamical simulation. Each branch also scales the drawn belt masses by a
/// category-specific factor, so a hot-Jupiter system is not merely "a Solar
/// System with the giant moved inward" but a genuinely belt-poor system.
///
/// `planets` is `(index, mass_earth, a_au)`. Only the mass and orbital
/// radius are used here; the index is carried for symmetry with other
/// planetary summarisers and costs nothing.
#[allow(clippy::too_many_arguments)]
pub(super) fn belt_spec_for(
    _b: &Bodies,
    m_star: f64,
    feh: f64,
    age_gyr: f64,
    planets: &[(usize, f64, f64)],
    snow_line_au: f64,
    a_lo_au: f64,
    a_hi_au: f64,
    rng: &mut XorShift,
) -> BeltSpec {
    let m_sun = m_star / M_SUN_ME;

    // First gate: does this star even have a debris belt at all? This is the
    // *intrinsic* (formation) rate, not an IR-detection rate; `spawn_census`
    // reports the detectable yield separately (`debris_excess_detectability`).
    // Drawn before any geometry to keep the RNG stream independent of the
    // planet-arrangement statistics below.
    let p_belt = debris_belt_occurrence_fraction(m_sun, age_gyr);
    if rng.next_f64() > p_belt {
        return BeltSpec::empty();
    }

    let arch = PlanetSummary::of(planets, snow_line_au);
    let window = RadialWindow {
        lo_au: a_lo_au,
        hi_au: a_hi_au,
        snow_line_au,
    };

    // Every archetype starts from a baseline "Solar-like" belt mass. The
    // branches scale that up or down to reflect how much the architecture
    // depletes small bodies.
    let mut spec = BeltSpec {
        archetype: BeltArchetype::NoBelt,
        total_mass: belt_mass_earth(m_sun, feh, age_gyr, rng),
        outer_mass: 0.0,
        inner: None,
        outer: None,
        trojans: Vec::new(),
        gaps: Vec::new(),
    };

    if arch.has_hot_jupiter {
        hot_jupiter_belt(&mut spec, &arch, &window, (m_sun, feh, age_gyr), rng);
    } else if arch.n_compact >= 4 && arch.giants.is_empty() {
        compact_chain_belt(&mut spec, &window, (m_sun, feh, age_gyr), rng);
    } else if arch.giants.is_empty() && m_sun > 1.2 && age_gyr < 0.5 {
        young_debris_disk_belt(&mut spec, &window, (m_sun, feh, age_gyr), rng);
    } else if !arch.giants.is_empty() {
        solar_type_belt(&mut spec, &arch, &window, (m_sun, feh, age_gyr), rng);
    } else if arch.a_ice > 0.0 {
        neptune_sculpted_belt(&mut spec, &arch, &window, (m_sun, feh, age_gyr), rng);
    } else {
        sparse_belt(&mut spec, &window, (m_sun, feh, age_gyr), rng);
    }

    sculpt_belt_with_planets(&mut spec, &arch, snow_line_au, planets, rng);
    fit_truncated_belt(&mut spec, &window);
    spec
}

/// A stable window narrow enough to reject every archetype's preferred radius —
/// a companion's S-type zone, a circumbinary disk — still has its debris.
/// Rather than leaving the star with no belt at all, place a cold belt in what
/// window is left, reusing the mass the archetype already scaled so a belt-poor
/// architecture stays belt-poor.
///
/// A single star is untouched: its window has no upper edge, so every
/// archetype's preferred annulus fits and this never runs.
fn fit_truncated_belt(spec: &mut BeltSpec, win: &RadialWindow) {
    if spec.inner.is_some() || spec.outer.is_some() {
        return;
    }
    // Outside the snow line (that is what a debris belt is made of), inside the
    // stability limit. 40 snow lines is the outer edge `classical_kuiper_belt`
    // uses, and it keeps a window with no upper edge from yielding an infinite
    // semi-major axis.
    let lo = win.snow_line_au.max(win.lo_au);
    let hi = win.hi_au.min(win.snow_line_au * 40.0);
    // 1.05, not 1.2: an S-type companion zone can be only a few AU wide, and a
    // narrow annulus is still a belt. The old 1.2 floor left exactly the
    // smallest companion zones with no debris at all.
    if !(hi > 1.05 * lo) {
        return;
    }
    let mass = if spec.outer_mass > 0.0 {
        spec.outer_mass
    } else {
        spec.total_mass * 0.1
    };
    if !(mass > 0.0) {
        return;
    }
    spec.outer = single_cold_belt(lo, hi, 0.08, MASS_KUIPER_MIN, MASS_KUIPER_MAX);
    spec.outer_mass = mass;
}

/// Carve the inner belt with the planets that actually exist.
///
/// The archetype picks the *shape*; this adds the two effects the planets have
/// on it: Kirkwood gaps at the strongest interior resonances with the
/// outermost giant (3:1, 5:2, 2:1 — the empty lanes in the real belt), and a
/// mass depletion proportional to the compact chain's total mass, since the
/// planets that cleared those orbits also ground the belt down.
fn sculpt_belt_with_planets(
    spec: &mut BeltSpec,
    arch: &PlanetSummary,
    snow_line_au: f64,
    planets: &[(usize, f64, f64)],
    rng: &mut XorShift,
) {
    let chain_mass: f64 = planets
        .iter()
        .filter(|&&(_, m, a)| m <= 50.0 && a < snow_line_au)
        .map(|&(_, m, _)| m)
        .sum();
    spec.total_mass *= (1.0 / (1.0 + chain_mass / 8.0)).clamp(0.25, 1.0);

    let ag = arch.a_giant_outer;
    if !(ag > 0.0) || !ag.is_finite() {
        return;
    }
    let (lo, hi) = match &spec.inner {
        Some(inner) => (inner.a_lo_au, inner.a_hi_au),
        None => return,
    };
    for (p, q) in [(1.0f64, 3.0f64), (2.0, 5.0), (1.0, 2.0)] {
        let a = ag * (p / q).powf(2.0 / 3.0) * (1.0 + 0.01 * (rng.next_f64() - 0.5));
        if a > lo * 1.02 && a < hi * 0.98 && spec.gaps.len() < 16 {
            spec.gaps.push(Gap {
                a_au: a,
                width_au: (0.02 * a).max(0.01),
            });
        }
    }
}

/// The caller's radial window for belts, plus the star's snow line.
struct RadialWindow {
    lo_au: f64,
    hi_au: f64,
    snow_line_au: f64,
}

/// Summary of a planet list: everything the belt archetypes branch on.
/// Computed in one pass so the decision tree stays linear in planet count.
struct PlanetSummary {
    /// `(mass_earth, a_au)` of every planet above 50 M⊕.
    giants: Vec<(f64, f64)>,
    has_hot_jupiter: bool,
    a_giant_inner: f64,
    a_giant_outer: f64,
    /// Small planets inside 1 AU (the TRAPPIST-1 / Kepler-90 regime).
    n_compact: usize,
    /// Outer edge of the compact chain inside the snow line.
    a_compact: f64,
    /// Outermost cold Neptune-class planet: sets the Kuiper resonances.
    a_ice: f64,
}

impl PlanetSummary {
    /// `planets` is `(index, mass_earth, a_au)`.
    fn of(planets: &[(usize, f64, f64)], snow_line_au: f64) -> Self {
        let mut sum = Self {
            giants: Vec::new(),
            has_hot_jupiter: false,
            a_giant_inner: f64::INFINITY,
            a_giant_outer: 0.0,
            n_compact: 0,
            a_compact: 0.0,
            a_ice: 0.0,
        };
        for &(_, m, a) in planets {
            if (10.0..=50.0).contains(&m) && a >= snow_line_au && a > sum.a_ice {
                sum.a_ice = a;
            }
            if m > 50.0 {
                sum.giants.push((m, a));
                if a < 0.1 {
                    sum.has_hot_jupiter = true;
                }
                sum.a_giant_inner = sum.a_giant_inner.min(a);
                sum.a_giant_outer = sum.a_giant_outer.max(a);
            }
            // Only planets inside the snow line belong to the compact chain.
            // A cold Neptune must not push the asteroid belt outward.
            if m <= 30.0 && a < snow_line_au {
                sum.a_compact = sum.a_compact.max(a);
                if a < 1.0 {
                    sum.n_compact += 1;
                }
            }
        }
        sum
    }
}

/// `(star mass in M☉, [Fe/H], age in Gyr)`: what the belt-mass laws take.
type StarProps = (f64, f64, f64);

/// An outer belt modelled as one cold classical population.
fn single_cold_belt(
    a_lo: f64,
    a_hi: f64,
    e_sigma: f64,
    m_min: f64,
    m_max: f64,
) -> Option<OuterBelt> {
    Some(OuterBelt {
        populations: vec![OuterPopulation {
            kind: BodyOrigin::KuiperCold,
            a_lo_au: a_lo,
            a_hi_au: a_hi,
            mass_frac: 1.0,
            e_sigma,
            q_frac: None,
            plaw: MASS_PLAW_KUIPER,
            m_min,
            m_max,
            tracers: None,
        }],
    })
}

/// Hot Jupiters: the giant migrated inward, scattering whatever belt was
/// inside its present orbit. Both budgets shrink by 10x and the surviving
/// outer belt is a narrow annulus just beyond the giant.
fn hot_jupiter_belt(
    spec: &mut BeltSpec,
    arch: &PlanetSummary,
    win: &RadialWindow,
    (m_sun, feh, age_gyr): StarProps,
    rng: &mut XorShift,
) {
    spec.archetype = BeltArchetype::HotJupiter;
    let start = (arch.a_giant_inner * 3.0).max(10.0).max(win.lo_au);
    let end = (start * 5.0).min(win.hi_au);
    if end > start {
        spec.outer = single_cold_belt(start, end, 0.05, MASS_KUIPER_MIN, MASS_KUIPER_MAX);
    }
    spec.total_mass *= 0.1;
    spec.outer_mass = belt_mass_earth_outer(m_sun, feh, age_gyr, rng) * 0.1;
}

/// Compact chains: four or more small planets inside 1 AU. Same depletion
/// as hot Jupiters; the belt sits just outside the snow line.
fn compact_chain_belt(
    spec: &mut BeltSpec,
    win: &RadialWindow,
    (m_sun, feh, age_gyr): StarProps,
    rng: &mut XorShift,
) {
    spec.archetype = BeltArchetype::CompactChain;
    let start = (win.snow_line_au * 5.0).max(win.lo_au);
    let end = (start * 3.0).min(win.hi_au);
    if end > start {
        spec.outer = single_cold_belt(start, end, 0.08, MASS_KUIPER_MIN, MASS_KUIPER_MAX);
    }
    spec.total_mass *= 0.1;
    spec.outer_mass = belt_mass_earth_outer(m_sun, feh, age_gyr, rng) * 0.1;
}

/// Young, massive, giant-free systems host the bright debris disks that
/// ALMA / Herschel see (Beta Pic analogues). Two orders of magnitude above
/// baseline, with an unusually low eccentricity: the dust is dynamically cold.
fn young_debris_disk_belt(
    spec: &mut BeltSpec,
    win: &RadialWindow,
    (m_sun, feh, age_gyr): StarProps,
    rng: &mut XorShift,
) {
    spec.archetype = BeltArchetype::YoungDebrisDisk;
    // Disk radius follows stellar luminosity: 8 to 16 snow lines.
    let (start, end) = (
        win.lo_au.max(win.snow_line_au * 8.0),
        win.hi_au.min(win.snow_line_au * 16.0),
    );
    if end > start {
        spec.outer = single_cold_belt(start, end, 0.02, 1e-3, 1e-1);
    }
    spec.total_mass *= 100.0;
    spec.outer_mass = belt_mass_earth_outer(m_sun, feh, age_gyr, rng) * 100.0;
}

/// Sparse: old, quiet, giant-poor. The inner belt was cleared by migration
/// or never formed, but a modest outer belt persists (ALMA, old K dwarfs;
/// Matrà 2018).
fn sparse_belt(
    spec: &mut BeltSpec,
    win: &RadialWindow,
    (m_sun, feh, age_gyr): StarProps,
    rng: &mut XorShift,
) {
    spec.archetype = BeltArchetype::Sparse;
    spec.outer_mass = belt_mass_earth_outer(m_sun, feh, age_gyr, rng) * 0.3;
    let start = (win.snow_line_au * 5.0).max(win.lo_au);
    let end = (start * 5.0).min(win.hi_au);
    if end > start {
        spec.outer = single_cold_belt(start, end, 0.10, MASS_KUIPER_MIN, MASS_KUIPER_MAX);
    }
}

/// Solar analogue: giants present, no hot Jupiter. The canonical
/// four-population Kuiper belt plus a main asteroid belt, Trojans at the
/// most massive giant, and Kirkwood gaps at that giant's resonances.
fn solar_type_belt(
    spec: &mut BeltSpec,
    arch: &PlanetSummary,
    win: &RadialWindow,
    (m_sun, feh, age_gyr): StarProps,
    rng: &mut XorShift,
) {
    spec.archetype = BeltArchetype::SolarType;
    spec.outer_mass = belt_mass_earth_outer(m_sun, feh, age_gyr, rng);
    // Computed before the inner belt so its mass fraction can take the
    // remainder of `total_mass`.
    let trojan_frac = add_trojans_and_gaps(spec, &arch.giants);
    spec.inner = main_asteroid_belt(arch, win, trojan_frac, arch.a_giant_inner);
    spec.outer = classical_kuiper_belt(
        arch,
        win,
        arch.a_giant_outer,
        (arch.a_giant_outer * 1.5)
            .max(win.snow_line_au * 10.0)
            .max(arch.a_ice * 1.3),
    );
}

/// A giant-free system with a cold Neptune (10–50 M⊕) beyond the snow line.
///
/// Neptune is the only perturber: the Kuiper belt starts at its 3:2 resonance
/// and the scattered tail's pericentre is tied to its orbit, exactly the
/// architecture the real Kuiper belt has. The asteroid belt's outer edge is
/// the planet's orbit rather than a giant's. Trojans and Kirkwood gaps are
/// omitted — a Neptune-mass perturber does not carve the deep gaps a Jupiter
/// does.
fn neptune_sculpted_belt(
    spec: &mut BeltSpec,
    arch: &PlanetSummary,
    win: &RadialWindow,
    (m_sun, feh, age_gyr): StarProps,
    rng: &mut XorShift,
) {
    spec.archetype = BeltArchetype::NeptuneSculpted;
    spec.outer_mass = belt_mass_earth_outer(m_sun, feh, age_gyr, rng);
    spec.inner = main_asteroid_belt(arch, win, 0.0, arch.a_ice);
    // Start the belt outside the Neptune's own orbit (1.2 x) but inside its
    // 3:2 resonance (1.31 x): the plutino population must not be cut off.
    spec.outer = classical_kuiper_belt(
        arch,
        win,
        arch.a_ice,
        (win.snow_line_au * 2.0).max(arch.a_ice * 1.2),
    );
}

/// Only the single most massive giant gets a substantial Trojan cloud. Real
/// Jupiter Trojans are ~8% of the main belt; Saturn's are unobservable and
/// Neptune's likely a few per cent of Jupiter's. Below ~30 M⊕ the L4/L5
/// resonance is not deep enough to capture a cloud at all. Also adds the
/// Kirkwood gaps. Returns the Trojan mass fraction (0 when there is none).
fn add_trojans_and_gaps(spec: &mut BeltSpec, giants: &[(f64, f64)]) -> f64 {
    let Some(&(gm, ga)) = giants
        .iter()
        .filter(|(m, a)| *m >= 30.0 && *a > 0.3)
        .max_by(|a, b| a.0.total_cmp(&b.0))
    else {
        return 0.0;
    };
    let m_jup = gm / JUPITER_MASS;
    let frac = (0.08 * m_jup.powf(1.5)).clamp(0.005, 0.10);
    spec.trojans.push(Trojan {
        giant_a_au: ga,
        leading_frac: 0.5,
        mass_frac: frac,
    });
    // `kirkwood_gaps` assumes a Jupiter-mass giant; width ~ mu^(2/7).
    let gap_scale = m_jup.powf(2.0 / 7.0);
    spec.gaps.extend(kirkwood_gaps(ga).into_iter().map(|g| Gap {
        width_au: g.width_au * gap_scale,
        ..g
    }));
    frac
}

/// The main belt sits between the outermost compact planet and the
/// innermost giant (or the outermost ice giant, for a Neptune-sculpted
/// system), never inside the snow line or outside the caller's window.
/// `total_mass` is the asteroid belt itself; Trojans and Hildas take their
/// share first and the inner belt gets the remainder, so a Jupiter analogue
/// spawns the belt plus an 8% Trojan cloud without over-spending the
/// calibrated total.
fn main_asteroid_belt(
    arch: &PlanetSummary,
    win: &RadialWindow,
    trojan_frac: f64,
    a_outer_au: f64,
) -> Option<InnerBelt> {
    let lo = (arch.a_compact * 1.2)
        .max(win.snow_line_au * 0.7)
        .max(win.lo_au);
    let hi = (a_outer_au * 0.6).min(win.hi_au);
    if hi <= lo {
        return None;
    }
    Some(InnerBelt {
        a_lo_au: lo,
        a_hi_au: hi,
        mass_frac: (1.0 - trojan_frac - belts::HILDA_MASS_FRAC).max(0.0),
        e_sigma: 0.10,
        plaw: MASS_PLAW_ASTEROID,
        m_min: MASS_ASTEROID_MIN,
        m_max: MASS_ASTEROID_MAX,
        tracers: None,
    })
}

/// The Kuiper belt starts just outside the outermost perturber (a giant, or
/// the cold Neptune itself), but never inside `snow_floor` snow lines — 10 for
/// a giant-dominated system, 2 when the belt is sculpted by a Neptune whose
/// 3:2 resonance must fall inside the belt. The four populations are the
/// standard dynamical split; their `mass_frac` sum to 0.9, the missing 0.1
/// being the dust tail that `spawn_belts` adds to every outer belt.
fn classical_kuiper_belt(
    arch: &PlanetSummary,
    win: &RadialWindow,
    perturber_au: f64,
    lo_min_au: f64,
) -> Option<OuterBelt> {
    let lo = lo_min_au.max(win.lo_au);
    let hi = (win.snow_line_au * 40.0).min(win.hi_au);
    if hi <= lo {
        return None;
    }
    let span = hi - lo;
    // Resonant objects need a perturber: 3:2 and 2:1 resonances of the cold
    // Neptune. Without a fit, they become hot classicals.
    let a_32 = arch.a_ice * 1.5f64.powf(2.0 / 3.0);
    let a_21 = arch.a_ice * 2.0f64.powf(2.0 / 3.0);
    let res_ok = arch.a_ice > 0.0 && a_32 >= lo && a_21 <= hi;
    let (r_kind, lo1, hi1, lo2, hi2) = if res_ok {
        (
            BodyOrigin::KuiperResonant,
            a_32 * 0.98,
            a_32 * 1.02,
            a_21 * 0.98,
            a_21 * 1.02,
        )
    } else {
        (BodyOrigin::KuiperHot, lo, hi, lo, hi)
    };
    let pop = |kind, a_lo, a_hi, mass_frac, e_sigma, q_frac| OuterPopulation {
        kind,
        a_lo_au: a_lo,
        a_hi_au: a_hi,
        mass_frac,
        e_sigma,
        q_frac,
        plaw: MASS_PLAW_KUIPER,
        m_min: MASS_KUIPER_MIN,
        m_max: MASS_KUIPER_MAX,
        tracers: None,
    };
    Some(OuterBelt {
        populations: vec![
            // Cold classicals: tight eccentricities, inner 40% of the belt.
            pop(
                BodyOrigin::KuiperCold,
                lo,
                lo + span * 0.4,
                0.40,
                0.03,
                None,
            ),
            // Hot classicals: wider eccentricities, full span.
            pop(BodyOrigin::KuiperHot, lo, hi, 0.30, 0.15, None),
            // Resonant objects (Plutinos etc.).
            pop(r_kind, lo1, hi1, 0.07, 0.10, None),
            pop(r_kind, lo2, hi2, 0.03, 0.10, None),
            // Scattered: pericentre tied to the outer giant.
            pop(
                BodyOrigin::KuiperScattered,
                lo,
                hi,
                0.10,
                0.30,
                Some(perturber_au),
            ),
        ],
    })
}

/// Belt around an evolved remnant (white dwarf, neutron star, black hole).
///
/// A low-mass remnant plus a 30 % die roll yields a small scattered belt
/// inside 40 AU — the observed signature of a tidally disrupted planet or
/// asteroid that fell onto the remnant. Everything else gets no belt, which
/// is consistent with the majority of observed evolved systems.
pub(super) fn belt_spec_for_evolved(
    m_remnant_sun: f64,
    _age_gyr: f64,
    rng: &mut XorShift,
) -> BeltSpec {
    if m_remnant_sun < 1.0 && rng.next_f64() < 0.3 {
        let total = 1e-4 * rng.next_f64();
        BeltSpec {
            archetype: BeltArchetype::Evolved,
            total_mass: total,
            outer_mass: total,
            inner: None,
            outer: Some(OuterBelt {
                populations: vec![OuterPopulation {
                    kind: BodyOrigin::KuiperScattered,
                    a_lo_au: 5.0,
                    a_hi_au: 40.0,
                    mass_frac: 1.0,
                    e_sigma: 0.30,
                    q_frac: None,
                    plaw: MASS_PLAW_KUIPER,
                    m_min: MASS_KUIPER_MIN,
                    m_max: MASS_KUIPER_MAX,
                    tracers: None,
                }],
            }),
            trojans: Vec::new(),
            gaps: Vec::new(),
        }
    } else {
        BeltSpec::empty()
    }
}

/// Multiplies the initial dust density. Default 1 (see `SystemPreset`).
pub(super) fn default_dust_boost() -> f64 {
    1.0
}

/// A planetary system read from JSON (see `assets/presets/solar_system.json`).
///
/// Presets are *declarative*: they name masses, orbits and flags, not
/// positions or velocities. `spawn_from_preset_seeded` resolves them into
/// concrete state via Kepler solves. The only non-declarative field is
/// `dust_boost`, a display knob that scales the spawned dust cloud.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SystemPreset {
    pub name: String,
    /// Where the numbers come from — the discovery paper, the catalogue, the
    /// epoch. Provenance only: no code path reads it, but
    /// `every_preset_declares_its_reference` requires every preset to carry
    /// one. A preset is a set of measured values, and the next audit needs to
    /// know which measurement each one was pinned to before it can judge
    /// whether the value is still current.
    #[serde(default)]
    pub reference: Option<String>,
    /// Multiplies the initial dust density. Default 1.
    #[serde(default = "default_dust_boost")]
    pub dust_boost: f64,
    pub star: StarPreset,
    #[serde(default)]
    pub companions: Vec<CompanionPreset>,
    pub planets: Vec<PlanetPreset>,
    /// Small-body belts (asteroids, Kuiper populations, Trojans, gaps).
    /// Absent means "no belts at all", which `spawn_belts` skips.
    #[serde(default)]
    pub belts: Option<BeltPreset>,
}

/// Compact, allocation-free description of a preset for the system library.
///
/// The UI lists every real system with its star type, planet count and age.
/// Keeping the summary in `physics` means the list and any future headless
/// catalogue share one interpretation of the preset instead of each
/// re-deriving `kind` and body counts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PresetSummary {
    pub star_kind: BodyKind,
    pub star_mass_earth: f64,
    pub age_gyr: f64,
    pub metallicity: f64,
    pub planets: usize,
    pub moons: usize,
    pub companions: usize,
    pub has_belts: bool,
}

impl SystemPreset {
    /// Summarise this preset for a catalogue row or detail pane.
    pub fn summary(&self) -> PresetSummary {
        PresetSummary {
            star_kind: parse_body_kind(self.star.kind.as_deref(), self.star.mass_earth),
            star_mass_earth: self.star.mass_earth,
            age_gyr: self.star.age_gyr,
            metallicity: self.star.metallicity,
            planets: self.planets.len(),
            moons: self.planets.iter().map(|p| p.moons.len()).sum(),
            companions: self.companions.len(),
            has_belts: self.belts.is_some(),
        }
    }
}

/// Companion phase is uniform in *time*, so the mean anomaly is uniformly
/// distributed in [0, 1). 0.5 is the apocentre, which tends to look
/// "interesting" in the initial frame — companions visibly separated from
/// their primary rather than superimposed on it.
pub(super) fn default_phase() -> f64 {
    0.5
}

/// A secondary star (or compact object) in a preset.
///
/// Companions are placed in list order. Each `a_au` is the semi-major axis
/// about the centre of mass of *everything already placed* (the primary plus
/// earlier companions), so list inner companions first: Algol Aa2 (0.06 AU)
/// before Algol Ab (2.7 AU), Alpha Cen B before Proxima.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompanionPreset {
    pub name: String,
    pub mass_earth: f64,
    #[serde(default)]
    pub age_gyr: Option<f64>,
    #[serde(default)]
    pub kind: Option<String>,
    /// Rotation period in seconds. Absent: a neutron star gets its id-seeded
    /// birth spin and everything else keeps its lazy default.
    #[serde(default)]
    pub spin_period_s: Option<f64>,
    pub a_au: f64,
    #[serde(default)]
    pub e: f64,
    #[serde(default = "default_phase")]
    pub phase: f64,
    /// Argument of periapsis of the companion's orbit, degrees. Default 0.
    #[serde(default)]
    pub omega_deg: f64,
    /// Inclination to the system mid-plane (z = 0), degrees. Default 0.
    #[serde(default)]
    pub inc_deg: f64,
    /// Longitude of the ascending node, degrees. Default 0.
    #[serde(default)]
    pub node_deg: f64,
}

/// Belt definition inside a preset. Every `mass_frac` — inside `inner`, in
/// each outer population, and in each `trojans` entry — is a *fraction of
/// `total_mass_earth`*, which is used as both the inner and the outer budget
/// (`BeltPreset::to_spec`). The spawner multiplies, it does not renormalise,
/// so a preset's fractions should sum to 1.0 (Hildas then take
/// `belts::HILDA_MASS_FRAC` of the inner belt's mass on top);
/// `preset_belt_fractions_sum_to_one` holds the shipped files to that. The
/// inner belt is only the *unnamed* asteroids: the preset's named ones
/// (Ceres, Vesta, ...) are not subtracted from it.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BeltPreset {
    /// Star the belt surrounds, by name, or "barycentre" for a circumbinary
    /// belt. Absent = the primary (the old behaviour).
    #[serde(default)]
    pub host: Option<String>,
    /// The budget each `mass_frac` is a fraction of, in Earth masses. One
    /// number serves both reservoirs, so `0.05` with an inner `mass_frac` of
    /// 0.0026 means a 1.3e-4 M⊕ asteroid belt, and the outer populations
    /// share what their own fractions take of the same 0.05 M⊕.
    pub total_mass_earth: f64,
    /// Number of belt bodies to spawn. Default is `PRESET_BELT_BUDGET`.
    #[serde(default)]
    pub belt_budget: Option<usize>,
    #[serde(default)]
    pub inner: Option<InnerBeltPreset>,
    #[serde(default)]
    pub outer: Option<OuterBeltPreset>,
    #[serde(default)]
    pub trojans: Vec<TrojanPreset>,
    #[serde(default)]
    pub gaps: Vec<GapPreset>,
}

/// Preset-side asteroid-belt description. Only the radial span and mass
/// share are user-controlled; the eccentricity scale, slope and size bounds
/// are filled in by `BeltPreset::to_spec` with main-belt-typical values so
/// that hand-edited JSON stays short.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InnerBeltPreset {
    pub a_lo_au: f64,
    pub a_hi_au: f64,
    pub mass_frac: f64,
    /// Pin this belt to an exact tracer count instead of letting the spawner
    /// derive it from `mass_frac`. Absent = derived, which is what every
    /// procedurally generated belt does. The count comes out of `belt_budget`,
    /// so pinning one part takes tracers *away* from the others rather than
    /// adding bodies.
    #[serde(default)]
    pub tracers: Option<usize>,
}

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OuterBeltPreset {
    pub populations: Vec<PopulationPreset>,
}

/// Preset-side description of one outer-belt population. `kind` is matched
/// against a fixed string table in `BeltPreset::to_spec`, and an unknown kind
/// is a hard error rather than a fallback: the kind decides which physical
/// population owns this mass share, so silently promoting a typo'd
/// `resonant` to a cold classical belt would mislabel real mass.
/// `parse_preset` runs `to_spec` at load time, so a typo in a shipped preset
/// fails the first `load_presets()` instead of spawning the wrong population.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PopulationPreset {
    pub kind: String,
    pub a_lo_au: f64,
    pub a_hi_au: f64,
    pub mass_frac: f64,
    #[serde(default = "default_e_sigma")]
    pub e_sigma: f64,
    /// Pericentre in AU for scattered objects. When set, eccentricity is
    /// drawn so pericentre lands near this distance.
    #[serde(default)]
    pub q_frac: Option<f64>,
    /// Pin this population to an exact tracer count; see
    /// `InnerBeltPreset::tracers`.
    #[serde(default)]
    pub tracers: Option<usize>,
}

/// Default eccentricity scale for populations that don't specify one.
/// Matches the main-belt value used by `InnerBelt`'s Solar-analogue branch.
pub(super) fn default_e_sigma() -> f64 {
    0.10
}

/// Resolve a preset's `kind` string (or its absence) to a `BodyKind`.
///
/// The mass fallback is the important bit: a preset that says nothing about
/// kind still needs to be correctly classified. Anything at or above the
/// hydrogen-burning limit (`STAR_M_MIN`) is a star; below it, a brown dwarf.
/// Explicit compact-object kinds take precedence over the mass guess, so a
/// 1.2 M_sun white dwarf stays a white dwarf rather than being "corrected"
/// into a star.
pub(super) fn parse_body_kind(s: Option<&str>, mass: f64) -> BodyKind {
    match s {
        Some("white_dwarf") => BodyKind::WhiteDwarf,
        Some("neutron_star") => BodyKind::NeutronStar,
        Some("black_hole") => BodyKind::BlackHole,
        Some("brown_dwarf") => BodyKind::BrownDwarf,
        Some("star") | None => {
            if mass >= STAR_M_MIN {
                BodyKind::Star
            } else {
                BodyKind::BrownDwarf
            }
        }
        Some(other) => panic!("unknown body kind in preset: {other}"),
    }
}

/// Insert a companion into `b` such that the existing bodies and the new
/// companion orbit their common centre of mass, with the COM at rest.
///
/// The existing bodies are rescaled by their COM-frame position: the
/// primary shifts by `-f_in * r` and the companion lands at `+f_out * r`,
/// where `f_in = m_companion / (M + m_companion)` and `f_out = M / (M +
/// m_companion)`. This reproduces the two-body solution exactly and keeps
/// any pre-existing planets glued to the primary's new position, since
/// their offsets relative to the primary are unchanged.
pub(super) fn place_companion(b: &mut Bodies, c: &CompanionPreset, default_age: f64) -> usize {
    let n = b.len();
    let (mut mt, mut cx, mut cy, mut cz) = (0.0, 0.0, 0.0, 0.0);
    let (mut vx, mut vy, mut vz) = (0.0, 0.0, 0.0);
    for i in 0..n {
        mt += b.m[i];
        cx += b.m[i] * b.x[i];
        cy += b.m[i] * b.y[i];
        cz += b.m[i] * b.z[i];
        vx += b.m[i] * b.vx[i];
        vy += b.m[i] * b.vy[i];
        vz += b.m[i] * b.vz[i];
    }
    (cx, cy, cz) = (cx / mt, cy / mt, cz / mt);
    (vx, vy, vz) = (vx / mt, vy / mt, vz / mt);
    let mt_total = mt + c.mass_earth;
    let a_gm = c.a_au * au_in_gm();
    let m_anom = c.phase * std::f64::consts::TAU;
    let nu = true_anomaly(solve_kepler(m_anom, c.e), c.e);
    let (inc, node) = (c.inc_deg.to_radians(), c.node_deg.to_radians());
    let omega = if node == 0.0 {
        c.omega_deg.to_radians()
    } else {
        (c.omega_deg - c.node_deg).to_radians()
    };
    let (rx, ry, rz, rvx, rvy, rvz) =
        kepler_state_incl(G * mt_total, a_gm, c.e, nu, omega, inc, node);
    let f_in = c.mass_earth / mt_total;
    let f_out = mt / mt_total;
    for i in 0..n {
        b.x[i] -= f_in * rx;
        b.y[i] -= f_in * ry;
        b.z[i] -= f_in * rz;
        b.vx[i] -= f_in * rvx;
        b.vy[i] -= f_in * rvy;
        b.vz[i] -= f_in * rvz;
        b._px[i] = b.x[i];
        b._py[i] = b.y[i];
        b._pz[i] = b.z[i];
    }
    let kind = parse_body_kind(c.kind.as_deref(), c.mass_earth);
    let idx = push3(
        b,
        [cx + f_out * rx, cy + f_out * ry, cz + f_out * rz],
        [vx + f_out * rvx, vy + f_out * rvy, vz + f_out * rvz],
        c.mass_earth,
        kind,
    );
    b.name[idx] = Some(c.name.clone());
    b.age_gyr[idx] = c.age_gyr.unwrap_or(default_age);
    b.set_mass(idx, c.mass_earth);
    if let Some(p) = c.spin_period_s {
        b.spin[idx] = spin_for_period(kind, b.m[idx], b.r[idx], p);
    } else if kind == BodyKind::NeutronStar {
        b.spin[idx] = ns_birth_spin(b, idx);
    }
    idx
}

/// Holman-Wiegert S-type limit (AU) for a planet around a preset star.
/// `host` is `None` for the primary, `Some(k)` for `companions[k]`.
fn s_type_limit_au(preset: &SystemPreset, host: Option<usize>) -> Option<f64> {
    let m_star = preset.star.mass_earth;
    let (c, m_host, m_other) = match host {
        None => {
            let c = preset.companions.first()?;
            (c, m_star, c.mass_earth)
        }
        Some(k) => {
            let c = preset.companions.get(k)?;
            let inner = m_star
                + preset.companions[..k]
                    .iter()
                    .map(|x| x.mass_earth)
                    .sum::<f64>();
            (c, c.mass_earth, inner)
        }
    };
    Some(hw_critical_s(c.a_au, c.e, m_other / (m_host + m_other)))
}

/// Snow line (AU) for a host. Remnants use a fixed 3 AU, like
/// `spawn_evolved_system`, since their geometric snow line is far too small.
fn snow_line_for(b: &Bodies, host: usize) -> f64 {
    match b.kind[host] {
        BodyKind::WhiteDwarf | BodyKind::NeutronStar | BodyKind::BlackHole => 3.0,
        _ => 2.7 * luminosity_of(b, host).max(1e-6).sqrt(),
    }
}

/// Holman-Wiegert P-type limit (AU) about the first companion's binary.
fn p_type_limit_au(preset: &SystemPreset) -> Option<f64> {
    let c = preset.companions.first()?;
    let mu = c.mass_earth / (preset.star.mass_earth + c.mass_earth);
    Some(hw_critical_p(c.a_au, c.e, mu))
}

/// Innermost and outermost radius a belt preset spans, in AU.
fn belt_extent_au(bp: &BeltPreset) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
    if let Some(i) = &bp.inner {
        lo = lo.min(i.a_lo_au);
        hi = hi.max(i.a_hi_au);
    }
    if let Some(o) = &bp.outer {
        for p in &o.populations {
            lo = lo.min(p.a_lo_au);
            hi = hi.max(p.a_hi_au);
        }
    }
    (hi > 0.0).then_some((lo, hi))
}

/// Mass-weighted centre (x, y, vx, vy, total mass) of the given stars.
fn host_barycentre(b: &Bodies, stars: &[usize]) -> (f64, f64, f64, f64, f64) {
    let (mut mt, mut cx, mut cy, mut vx, mut vy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &i in stars {
        mt += b.m[i];
        cx += b.m[i] * b.x[i];
        cy += b.m[i] * b.y[i];
        vx += b.m[i] * b.vx[i];
        vy += b.m[i] * b.vy[i];
    }
    (cx / mt, cy / mt, vx / mt, vy / mt, mt)
}

/// Push a planet that orbits the *barycentre* of the stellar hosts rather
/// than any single star. Used for P-type (circumbinary) planets, whose
/// `a_au` is well outside the binary separation so the binary can be
/// treated as a point mass.
///
/// Unlike `place_companion`, the existing bodies are not shifted: this is
/// called when adding a *planet*, and the hosts' mutual orbit is already
/// established. The two-body state is computed about the host COM in its
/// current (possibly moving) frame.
pub(super) fn push_circumbinary(
    b: &mut Bodies,
    a_au: f64,
    e: f64,
    m_me: f64,
    mean_anomaly: f64,
) -> usize {
    let n = b.len();
    let (mut mt, mut cx, mut cy, mut vx, mut vy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        if !is_host_kind(b.kind[i]) {
            continue;
        }
        mt += b.m[i];
        cx += b.m[i] * b.x[i];
        cy += b.m[i] * b.y[i];
        vx += b.m[i] * b.vx[i];
        vy += b.m[i] * b.vy[i];
    }
    (cx, cy, vx, vy) = (cx / mt, cy / mt, vx / mt, vy / mt);
    let a = a_au * au_in_gm();
    let mu = G * (mt + m_me);
    let nu = true_anomaly(solve_kepler(mean_anomaly, e), e);
    let (x, y, vx_rel, vy_rel) = kepler_state(mu, a, e, nu, 0.0);
    b.push(
        cx + x,
        cy + y,
        vx + vx_rel,
        vy + vy_rel,
        m_me,
        BodyKind::Planet,
    )
}

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrojanPreset {
    pub giant_a_au: f64,
    pub mass_frac: f64,
}

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GapPreset {
    pub a_au: f64,
    pub width_au: f64,
}

impl BeltPreset {
    /// Resolve a preset-side belt into the runtime `BeltSpec`.
    ///
    /// Preset JSON is deliberately sparse: it exposes radial spans and mass
    /// shares, and this method fills in the physical parameters (eccentricity
    /// scales, slopes, size bounds) with the same defaults the procedural
    /// Solar-analogue branch uses. This keeps hand-written presets short
    /// without losing fidelity for the common case; a preset that needs
    /// unusual physics can still reach the runtime `BeltSpec` directly via
    /// `belt_spec_for`.
    pub fn to_spec(&self) -> BeltSpec {
        self.try_to_spec().unwrap_or_else(|e| panic!("{e}"))
    }

    /// Checked version of `to_spec`. The embedded library calls `to_spec` and
    /// panics on a shipped typo; user presets call this and surface the error
    /// in the library instead of taking down the app.
    pub fn try_to_spec(&self) -> Result<BeltSpec, String> {
        // `BeltSpec::total_mass` is the inner (asteroid, Trojan, Hilda)
        // budget, as in a generated system. A preset authors one budget for
        // both reservoirs, so with an inner belt its mass becomes that budget
        // and the inner and Trojan fractions are rescaled to keep their
        // spawned masses. Without the rescale the Hildas (`HILDA_MASS_FRAC`
        // of `total_mass`) took 0.2 % of the Kuiper-dominated total: 1e-4 M⊕
        // in the Solar System, a quarter of its asteroid belt.
        let inner_budget = self
            .inner
            .as_ref()
            .map(|i| self.total_mass_earth * i.mass_frac)
            .filter(|m| *m > 0.0);
        let total_mass = inner_budget.unwrap_or(self.total_mass_earth);
        let rescale = self.total_mass_earth / total_mass;
        let inner = self.inner.as_ref().map(|i| InnerBelt {
            a_lo_au: i.a_lo_au,
            a_hi_au: i.a_hi_au,
            mass_frac: if inner_budget.is_some() {
                1.0
            } else {
                i.mass_frac
            },
            e_sigma: 0.10,
            plaw: MASS_PLAW_ASTEROID,
            m_min: MASS_ASTEROID_MIN,
            m_max: MASS_ASTEROID_MAX,
            tracers: i.tracers,
        });
        let outer = match self.outer.as_ref() {
            Some(o) => {
                let populations = o
                    .populations
                    .iter()
                    .map(|p| {
                        // An unknown kind is a hard error, deliberately: it
                        // selects which physical population owns this mass
                        // share, so a silent fallback would mislabel the belt
                        // rather than merely mislabel a string.
                        let kind = match p.kind.as_str() {
                            "cold_classical" => BodyOrigin::KuiperCold,
                            "hot_classical" => BodyOrigin::KuiperHot,
                            "resonant" => BodyOrigin::KuiperResonant,
                            "scattered" => BodyOrigin::KuiperScattered,
                            other => {
                                return Err(format!(
                                    "unknown belt population kind in preset: {other}"
                                ));
                            }
                        };
                        Ok(OuterPopulation {
                            kind,
                            a_lo_au: p.a_lo_au,
                            a_hi_au: p.a_hi_au,
                            mass_frac: p.mass_frac,
                            e_sigma: p.e_sigma,
                            q_frac: p.q_frac,
                            plaw: MASS_PLAW_KUIPER,
                            m_min: MASS_KUIPER_MIN,
                            m_max: MASS_KUIPER_MAX,
                            tracers: p.tracers,
                        })
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                Some(OuterBelt { populations })
            }
            None => None,
        };
        Ok(BeltSpec {
            archetype: BeltArchetype::SolarType,
            total_mass,
            outer_mass: self.total_mass_earth,
            inner,
            outer,
            trojans: self
                .trojans
                .iter()
                .map(|t| Trojan {
                    giant_a_au: t.giant_a_au,
                    leading_frac: 0.5,
                    mass_frac: t.mass_frac * rescale,
                })
                .collect(),
            gaps: self
                .gaps
                .iter()
                .map(|g| Gap {
                    a_au: g.a_au,
                    width_au: g.width_au,
                })
                .collect(),
        })
    }
}

/// The primary of a preset system. `kind` is optional so simple presets
/// (a plain Sun-like star) can just specify mass, age and metallicity.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StarPreset {
    #[serde(default)]
    pub name: Option<String>,
    /// Star mass in Earth masses.
    pub mass_earth: f64,
    pub age_gyr: f64,
    /// [Fe/H] in dex.
    pub metallicity: f64,
    /// Primary kind: "white_dwarf" | "neutron_star" | "black_hole" |
    /// "brown_dwarf" | "star". Defaults by mass.
    #[serde(default)]
    pub kind: Option<String>,
    /// Rotation period in seconds — this is what makes a preset pulsar read as a
    /// millisecond pulsar rather than as the 0.5 s median a birth-spin draw
    /// gives it. Absent: the id-seeded birth spin for a neutron star, nothing
    /// for everything else.
    #[serde(default)]
    pub spin_period_s: Option<f64>,
}

/// A planet in a preset. Orbits are expressed relative to the primary (or,
/// for P-type planets, the binary barycentre).
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanetPreset {
    pub name: String,
    /// Star this planet orbits, by name. "barycentre" forces a P-type orbit.
    /// Absent = old behaviour (primary, or barycentre past the cutoff).
    #[serde(default)]
    pub host: Option<String>,
    /// Argument of periapsis in degrees, counter-clockwise from +x. Default 0.
    /// When `node_deg` is set this is the *longitude* of periapsis
    /// (Ω + ω), as tabulated for the Solar System; the argument of
    /// periapsis used for the orbit is `omega_deg - node_deg`.
    #[serde(default)]
    pub omega_deg: f64,
    /// Inclination to the system mid-plane (z = 0), degrees. Default 0.
    /// Retrograde orbits (Halley) are above 90.
    #[serde(default)]
    pub inc_deg: f64,
    /// Longitude of the ascending node, degrees. Default 0.
    #[serde(default)]
    pub node_deg: f64,
    /// Axial tilt to the planet's orbital plane, degrees. 0 puts the pole
    /// along the orbit normal; values above 90 are retrograde. Absent means
    /// no stored pole: its moons keep their own `inc_deg` and a ring follows
    /// the regular-satellite plane, or the orbital plane when there are no
    /// regular satellites.
    #[serde(default)]
    pub obliquity_deg: Option<f64>,
    /// Azimuth of the axial tilt about the orbit normal, degrees, measured
    /// from the orbit's ascending node. Default 0. Only meaningful with
    /// `obliquity_deg`.
    #[serde(default)]
    pub pole_node_deg: Option<f64>,
    pub a_au: f64,
    pub e: f64,
    pub m_earth: f64,
    /// Bulk density in g/cm³. When absent, it is drawn (rocky or icy).
    #[serde(default)]
    pub density_gcc: Option<f64>,
    /// True for IAU dwarf planets (Ceres, Pluto, ...).
    #[serde(default)]
    pub is_dwarf: bool,
    /// Body origin: `"comet"` makes it a comet. Absent → `Spawned`.
    #[serde(default)]
    pub origin: Option<String>,
    /// Mean anomaly at spawn in [0, 1). When absent (the common case),
    /// a random phase is drawn as before. Set to `0.0` to start at
    /// perihelion, `0.5` at aphelion. Setting `Some(..)` consumes no RNG,
    /// so a pinned comet does not shift the phase stream for later bodies.
    #[serde(default)]
    pub phase: Option<f64>,
    /// Mean-motion resonance with a planet listed earlier: the phase is
    /// derived from that planet's instead of drawn, so a resonant pair
    /// (Pluto and Neptune) starts at its libration centre rather than at a
    /// random, possibly close, conjunction. Overrides `phase`.
    #[serde(default)]
    pub resonance: Option<ResonancePreset>,
    /// Moons of this planet. Each moon's `a_au` is measured from the
    /// planet, not the star.
    #[serde(default)]
    pub moons: Vec<MoonPreset>,
    /// A ring system, in planet radii. In the shipped library only the four
    /// giants and the centaur Chariklo have one.
    #[serde(default)]
    pub rings: Option<RingPreset>,
}

/// A planetary ring declared by a preset, measured in planet radii.
///
/// The defaults are Saturn-like — a faint ring spanning the classical ring
/// system — so `"rings": {}` gives a realistic gas-giant ring. The edit panel's
/// `add_ring` deliberately uses a much heavier default (1e-4 of the planet)
/// because a real ring is invisible at system zoom; a preset that wants the
/// measured object passes its own `mass_frac` and radii.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RingPreset {
    /// Particles to spawn, clamped to 1..=30 like the edit panel.
    #[serde(default = "default_ring_particles")]
    pub particles: usize,
    /// Ring mass as a fraction of the planet's mass. Saturn's is ~2.6e-8.
    #[serde(default = "default_ring_mass_frac")]
    pub mass_frac: f64,
    /// Inner edge, in planet radii (must exceed 1: the ring is outside the disc).
    #[serde(default = "default_ring_r_inner")]
    pub r_in: f64,
    /// Outer edge, in planet radii.
    #[serde(default = "default_ring_r_outer")]
    pub r_out: f64,
    /// Explicit ring-plane inclination to the planet's orbital plane, degrees.
    /// Absent follows the planet's stored pole (then its regular-satellite
    /// plane, then the orbital plane). A value above 90 is retrograde.
    #[serde(default)]
    pub inc_deg: Option<f64>,
    /// Node of an explicit ring tilt, degrees, measured from the planet's
    /// orbital ascending node. Default 0.
    #[serde(default)]
    pub node_deg: Option<f64>,
}

fn default_ring_particles() -> usize {
    24
}
fn default_ring_mass_frac() -> f64 {
    2.6e-8
}
fn default_ring_r_inner() -> f64 {
    RING_DEFAULT_R_INNER
}
fn default_ring_r_outer() -> f64 {
    RING_DEFAULT_R_OUTER
}

/// Reference plane for a preset moon's `inc_deg`/`node_deg`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoonPlane {
    /// The planet's orbital plane (the historical default).
    #[default]
    Orbit,
    /// The planet's equatorial plane: its stored pole, then its regular
    /// satellites' mean plane, then the orbital plane.
    Equator,
}

/// A moon of a preset planet. The eccentricity defaults to 0 because most
/// Solar System moons are near-circular and a nonzero default would
/// surprise anyone editing the JSON by hand.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoonPreset {
    pub name: String,
    /// Semi-major axis about the *planet*, in AU.
    pub a_au: f64,
    #[serde(default)]
    pub e: f64,
    pub m_earth: f64,
    #[serde(default)]
    pub density_gcc: Option<f64>,
    #[serde(default)]
    pub is_dwarf: bool,
    /// `"irregular_moon"` marks a captured moon (retrograde/high-inclination).
    /// Other origins are rejected with a warning: a moon's hierarchy comes from
    /// its parent, not from a belt label.
    #[serde(default)]
    pub origin: Option<String>,
    /// Plane that `inc_deg`/`node_deg` are measured from. Default `orbit`.
    #[serde(default)]
    pub inc_from: MoonPlane,
    /// Inclination to `inc_from`, degrees. Default 0.
    #[serde(default)]
    pub inc_deg: f64,
    /// Node of that tilt, degrees. Default 0. For `inc_from = "orbit"` this
    /// is an azimuth in the reference plane; for `"equator"` it is measured
    /// from the planet's equator basis.
    #[serde(default)]
    pub node_deg: f64,
    /// Mean-motion resonance with a moon of the same planet listed earlier
    /// (Hyperion with Titan). Preset moons have their periapsis on the
    /// plane's node line, so the partner must share this moon's plane
    /// (`inc_from`, `inc_deg`, `node_deg`) for the angle to mean anything.
    #[serde(default)]
    pub resonance: Option<ResonancePreset>,
}

/// A p:q mean-motion resonance between a body and an inner partner placed
/// before it. The body's phase is chosen so that its resonant angle
///
/// `φ = p·λ − q·λ_with − (p − q)·ϖ`
///
/// equals `angle_deg` at spawn, where `λ` is a mean longitude and `ϖ` is the
/// body's own longitude of periapsis (the angle that librates for Pluto
/// about 180°, Pluto's conjunctions with Neptune falling near its
/// aphelion). The main-stream phase draw is still consumed, so the bodies
/// after it keep their phases.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResonancePreset {
    /// Name of the inner partner.
    pub with: String,
    /// Outer integer of the period ratio `p:q`, `p > q ≥ 1`.
    pub p: u32,
    pub q: u32,
    /// Resonant angle at spawn, degrees.
    pub angle_deg: f64,
}

/// Mean anomaly (radians) that puts a body with longitude of periapsis
/// `varpi` at the resonance's angle, given its partner's mean longitude.
/// `None` (with a warning) when the resonance is malformed or its partner
/// has not been placed.
fn resonant_mean_anomaly(
    r: &ResonancePreset,
    who: &str,
    varpi: f64,
    placed: &[(String, f64)],
    warnings: &mut Vec<String>,
) -> Option<f64> {
    if !(r.p > r.q && r.q >= 1) || !r.angle_deg.is_finite() {
        warnings.push(format!(
            "preset: {who} declares an invalid {}:{} resonance; drawing its phase",
            r.p, r.q
        ));
        return None;
    }
    let Some(&(_, lambda_with)) = placed.iter().find(|(n, _)| *n == r.with) else {
        warnings.push(format!(
            "preset: {who} resonates with '{}', which is not listed before it; drawing its phase",
            r.with
        ));
        return None;
    };
    let (p, q) = (r.p as f64, r.q as f64);
    let lambda = (r.angle_deg.to_radians() + q * lambda_with + (p - q) * varpi) / p;
    Some((lambda - varpi).rem_euclid(std::f64::consts::TAU))
}

/// The Solar System, embedded from `assets/presets/solar_system.json` at
/// build time.
///
/// The parse result is cached on first use because every call site — the
/// single-system spawner, the cluster spawner, the UI reload path — hits
/// this function, and `serde_json::from_str` is a few milliseconds per
/// invocation on the embedded blob. The returned value is an owned clone,
/// matching the original owned-return contract so call sites are unchanged.
pub fn solar_system_preset() -> SystemPreset {
    static CACHE: OnceLock<SystemPreset> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            serde_json::from_str(include_str!("../../assets/presets/solar_system.json"))
                .expect("embedded solar_system.json is malformed")
        })
        .clone()
}

/// The preset library: (slug, parsed preset) pairs, in display order.
///
/// Cached after the first call. Each entry is a distinct physical system:
/// exoplanet archetypes, compact objects, binary stars, debris disks, and
/// the Solar System itself. Parsing all ~40 embedded JSONs costs milliseconds,
/// so paying it once at startup is strictly preferable to paying it per
/// UI keystroke.
pub fn load_presets() -> &'static [(String, SystemPreset)] {
    static LIB: OnceLock<Vec<(String, SystemPreset)>> = OnceLock::new();
    LIB.get_or_init(|| {
        PRESET_SOURCES
            .iter()
            .map(|(name, json)| parse_preset(name, json))
            .collect()
    })
}

/// Every preset is guaranteed to parse: the JSON is embedded at build time, so
/// a parse error here is a build regression, not a runtime condition. The
/// panic message names the offending slug.
fn parse_preset(name: &str, json: &str) -> (String, SystemPreset) {
    parse_preset_checked(name, json)
        .unwrap_or_else(|e| panic!("failed to parse preset {name}: {e}"))
}

/// Parse one preset without panicking. Used by the embedded loader (which
/// turns the error into a build-time-style panic) and by the user library
/// (which shows it in the Generate tab).
pub fn parse_preset_checked(name: &str, json: &str) -> Result<(String, SystemPreset), String> {
    let preset: SystemPreset =
        serde_json::from_str(json).map_err(|e| format!("failed to parse preset {name}: {e}"))?;
    if let Some(bp) = &preset.belts {
        bp.try_to_spec()?;
    }
    Ok((name.to_string(), preset))
}

/// The embedded JSON of `assets/presets/<file>.json`.
macro_rules! embed {
    ($file:literal) => {
        include_str!(concat!("../../assets/presets/", $file, ".json"))
    };
}

/// (slug, JSON) pairs in display order.
const PRESET_SOURCES: &[(&str, &str)] = &[
    ("2mass_j1207", embed!("2mass_j1207")),
    ("hot_jupiter", embed!("51_pegasi_b")),
    ("55_cancri", embed!("55_cancri")),
    ("algol", embed!("algol")),
    ("alpha_centauri", embed!("alpha_centauri")),
    ("au_microscopii", embed!("au_microscopii")),
    ("beta_pictoris", embed!("beta_pictoris")),
    ("cygnus_x1", embed!("cygnus_x1")),
    ("epsilon_eridani", embed!("epsilon_eridani")),
    ("fomalhaut", embed!("fomalhaut")),
    ("gaia_bh1", embed!("gaia_bh1")),
    ("gaia_bh3", embed!("gaia_bh3")),
    ("gamma_cephei", embed!("gamma_cephei")),
    ("gliese_876", embed!("gliese_876")),
    ("hd_40307", embed!("hd_40307")),
    ("hd_80606", embed!("hd_80606")),
    ("hl_tau", embed!("hl_tau")),
    ("hr_8799", embed!("hr_8799")),
    ("kelt_9", embed!("kelt_9")),
    ("kepler_11", embed!("kepler_11")),
    ("kepler_16", embed!("kepler_16")),
    ("kepler_1625", embed!("kepler_1625")),
    ("kepler_36", embed!("kepler_36")),
    ("kepler_47", embed!("kepler_47")),
    ("kepler_51", embed!("kepler_51")),
    ("kepler_90", embed!("kepler_90")),
    ("luhman_16", embed!("luhman_16")),
    ("pds_70", embed!("pds_70")),
    ("psr_b1257_plus_12", embed!("psr_b1257_plus_12")),
    ("psr_b1620_26", embed!("psr_b1620_26")),
    ("sgr_a_star", embed!("sgr_a_star")),
    ("sirius", embed!("sirius")),
    ("solar_system", embed!("solar_system")),
    ("trappist_1", embed!("trappist_1")),
    ("vega", embed!("vega")),
    ("wasp_12b", embed!("wasp_12b")),
    ("wasp_17b", embed!("wasp_17b")),
    ("wd_1145_plus_017", embed!("wd_1145_plus_017")),
    ("wd_1856_534", embed!("wd_1856_534")),
];

/// Look up a preset by slug. Returns an owned clone, so the caller can
/// mutate `Bodies` while the returned preset is still alive (the preset
/// library itself is behind an immutable `&'static` and would otherwise
/// create borrow conflicts at spawn sites).
pub fn load_preset_by_slug(slug: &str) -> Option<SystemPreset> {
    load_presets()
        .iter()
        .find(|(s, _)| s == slug)
        .map(|(_, p)| p.clone())
}

/// Folder for user-authored presets, relative to the working directory.
pub const USER_PRESET_DIR: &str = "user_presets";

/// One loadable user preset.
#[derive(Clone, Debug)]
pub struct UserPresetEntry {
    pub slug: String,
    pub preset: SystemPreset,
    pub path: PathBuf,
}

/// One user file that could not be loaded. The UI shows these as red rows
/// instead of hiding them, so a typo is visible.
#[derive(Clone, Debug)]
pub struct UserPresetError {
    pub slug: String,
    pub path: PathBuf,
    pub message: String,
}

/// Read every `*.json` file in `dir`. Missing folders are not an error.
/// Slugs that collide with an embedded preset or with another user file are
/// rejected; a malformed file becomes an error row, not a panic.
pub fn load_user_presets_from(dir: &Path) -> (Vec<UserPresetEntry>, Vec<UserPresetError>) {
    let mut out = Vec::new();
    let mut errors = Vec::new();
    let Ok(read) = fs::read_dir(dir) else {
        return (out, errors);
    };
    let mut paths: Vec<PathBuf> = read
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("json"))
        })
        .collect();
    paths.sort();
    let embedded: std::collections::HashSet<&str> =
        load_presets().iter().map(|(s, _)| s.as_str()).collect();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    for path in paths {
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            errors.push(UserPresetError {
                slug: String::new(),
                path,
                message: "file name is not valid UTF-8".to_string(),
            });
            continue;
        };
        let slug = stem.to_string();
        if slug.is_empty()
            || !slug
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            errors.push(UserPresetError {
                slug,
                path,
                message: "slug must contain only letters, digits, '_' or '-'".to_string(),
            });
            continue;
        }
        if embedded.contains(slug.as_str()) {
            errors.push(UserPresetError {
                slug,
                path,
                message: "slug collides with an embedded preset".to_string(),
            });
            continue;
        }
        if !seen.insert(slug.clone()) {
            errors.push(UserPresetError {
                slug,
                path,
                message: "another user preset already uses this slug".to_string(),
            });
            continue;
        }
        match fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|json| parse_preset_checked(&slug, &json))
        {
            Ok((_, preset)) => out.push(UserPresetEntry { slug, preset, path }),
            Err(message) => errors.push(UserPresetError {
                slug,
                path,
                message,
            }),
        }
    }
    (out, errors)
}

/// `load_user_presets_from(USER_PRESET_DIR)`.
pub fn load_user_presets() -> (Vec<UserPresetEntry>, Vec<UserPresetError>) {
    load_user_presets_from(Path::new(USER_PRESET_DIR))
}

/// Embedded library first, then user files.
pub fn load_any_preset_by_slug(slug: &str) -> Option<SystemPreset> {
    load_preset_by_slug(slug).or_else(|| {
        load_user_presets()
            .0
            .into_iter()
            .find(|e| e.slug == slug)
            .map(|e| e.preset)
    })
}

/// Belt bodies of a preset system without its own `belt_budget`. The frame rate
/// no longer limits this; the Solar System preset already uses 1000.
pub(super) const PRESET_BELT_BUDGET: usize = 600;

/// Seed of the planet phases of the single-system Solar System preset.
/// Kept distinct from the runtime RNG seed so a "Reload" with the default
/// seed reproduces the canonical Solar System layout.
pub(super) const SOLAR_PHASE_SEED: u128 = 0xC0DE;

/// Spawn a preset system with its star at the origin (centre of mass at rest).
///
/// Returns the loader's warnings (a mass the model contradicts, a planet
/// outside its host's stability limit, …). The app has no other channel for
/// them, so its preset-load paths pass them to `log_preset_warnings`; tests
/// and examples assert on the vector directly.
pub fn spawn_from_preset(b: &mut Bodies, preset: &SystemPreset) -> Vec<String> {
    spawn_from_preset_seeded(b, preset, SOLAR_PHASE_SEED)
}

/// Spawn a preset with its own phase seed (fresh phases each time).
pub fn spawn_preset_with_seed(
    b: &mut Bodies,
    preset: &SystemPreset,
    phase_seed: u128,
) -> Vec<String> {
    spawn_from_preset_seeded(b, preset, phase_seed)
}

/// Put a preset load's warnings in the event log.
///
/// Loading a preset is a user action and the events panel already has a
/// "user" kind (the ring-add path logs the same way), so the warnings surface
/// where the user is already looking instead of in a new panel.
pub fn log_preset_warnings(b: &mut Bodies, warnings: &[String]) {
    let (x, y) = if b.is_empty() {
        (0.0, 0.0)
    } else {
        (b.x[0], b.y[0])
    };
    for w in warnings {
        b.log(EventKind::User, w.clone(), x, y);
    }
}

/// Build star, companions, planets, moons and belts into `b`, **without**
/// the expensive finalisation step (`recenter_com`, `compute_accel`,
/// `rebase_energy`, `refresh_parent_cache`, `lock_despun_planets`,
/// `dust::init_fields`).
///
/// The split exists so `spawn_solar_systems_impl` can build N temporary
/// systems cheaply: it needs each system's body list to compute its reach
/// and mass, but it would throw away any finalisation done on the temporary
/// `Bodies`. Doing finalisation once on the combined system turns an
/// O(N · n²) spawn into O(N · n + (N·n)²).
///
/// Every caller of this function must subsequently call the finalisation
/// step exactly once on the returned `Bodies`.
///
/// Returns one warning per preset flag that the masses contradict.
pub(super) fn spawn_from_preset_bodies(
    b: &mut Bodies,
    preset: &SystemPreset,
    phase_seed: u128,
) -> Vec<String> {
    let mut warnings: Vec<String> = Vec::new();
    reset_for_preset(b, preset, phase_seed);
    let star = place_primary_star(b, preset);
    let (hosts, star_idxs) = place_companions(b, preset, star, &mut warnings);

    let ctx = PlanetContext {
        star,
        snow_line: snow_line_for(b, star),
        // Planets farther than this from the primary are treated as
        // circumbinary and orbit the host barycentre instead. `HW_MARGIN_P`
        // is the standard P-type stability margin for a binary, so the choice
        // of reference frame matches the physical stability boundary.
        p_type_cutoff: preset
            .companions
            .first()
            .map(|c| c.a_au * HW_MARGIN_P)
            .unwrap_or(f64::INFINITY),
        hosts: &hosts,
        // Carried for the ring stream: a ring must not draw from `b.rng`.
        phase_seed,
    };
    // (name, mean longitude at spawn) of every planet placed so far, for
    // `PlanetPreset::resonance`.
    let mut longitudes: Vec<(String, f64)> = Vec::with_capacity(preset.planets.len());
    for p in &preset.planets {
        place_preset_planet(b, preset, &ctx, p, &mut longitudes, &mut warnings);
    }
    if let Some(belt_preset) = &preset.belts {
        spawn_preset_belts(b, preset, belt_preset, &ctx, &star_idxs, &mut warnings);
    }
    warnings
}

/// Where the preset's planets and belts go: the primary, its snow line, the
/// circumbinary cutoff and the named hosts `(name, body index, slot)` (slot
/// is `None` for the primary).
struct PlanetContext<'a> {
    star: usize,
    snow_line: f64,
    p_type_cutoff: f64,
    hosts: &'a [(String, usize, Option<usize>)],
    /// The spawn's phase seed: the ring stream is derived from it, so a ring
    /// never takes a draw from `b.rng` (whose order is a reproducibility
    /// contract).
    phase_seed: u128,
}

/// Start from an empty `Bodies` sized for the whole preset.
fn reset_for_preset(b: &mut Bodies, preset: &SystemPreset, phase_seed: u128) {
    let n_stars = 1 + preset.companions.len();
    let n_moons: usize = preset.planets.iter().map(|p| p.moons.len()).sum();
    // Reserve enough capacity for the belt spawn too. Belt budgets are
    // several hundred bodies per preset system; without this the inner `push` loop
    // triggers a reallocation cascade across every SoA column for every
    // belt body, which dominates spawn time for cluster spawns.
    let belt_capacity = preset
        .belts
        .as_ref()
        .map(|bp| bp.belt_budget.unwrap_or(PRESET_BELT_BUDGET))
        .unwrap_or(0);
    *b = Bodies::with_capacity(n_stars + preset.planets.len() + n_moons + belt_capacity);
    b.rng = XorShift::new(phase_seed);
    b.metallicity = preset.star.metallicity;
}

/// The primary star sits at the origin. Companions and planets are placed
/// relative to it, and the COM is recentred in the finalisation step.
fn place_primary_star(b: &mut Bodies, preset: &SystemPreset) -> usize {
    let kind = parse_body_kind(preset.star.kind.as_deref(), preset.star.mass_earth);
    let star = b.push(0.0, 0.0, 0.0, 0.0, preset.star.mass_earth, kind);
    b.name[star] = preset.star.name.clone();
    b.age_gyr[star] = preset.star.age_gyr;
    b.set_mass(star, preset.star.mass_earth);
    // Rotation: a preset may pin it (B1257+12 is a 6 ms pulsar, not the 0.5 s
    // median a draw would give it). A neutron star otherwise takes its
    // id-seeded birth spin so it is never an inert, non-rotating remnant.
    if let Some(p) = preset.star.spin_period_s {
        b.spin[star] = spin_for_period(kind, b.m[star], b.r[star], p);
    } else if kind == BodyKind::NeutronStar {
        b.spin[star] = ns_birth_spin(b, star);
    }
    star
}

/// Place the companion stars. Returns the named hosts and every star index.
fn place_companions(
    b: &mut Bodies,
    preset: &SystemPreset,
    star: usize,
    warnings: &mut Vec<String>,
) -> (Vec<(String, usize, Option<usize>)>, Vec<usize>) {
    let mut hosts = Vec::with_capacity(1 + preset.companions.len());
    let mut star_idxs = vec![star];
    if let Some(n) = &preset.star.name {
        hosts.push((n.clone(), star, None));
    }
    for (k, comp) in preset.companions.iter().enumerate() {
        if k > 0 && comp.a_au < preset.companions[k - 1].a_au {
            warnings.push(format!(
                "preset: companion {} (a = {} AU) is listed after a wider one; list inner companions first",
                comp.name, comp.a_au
            ));
        }
        let ci = place_companion(b, comp, preset.star.age_gyr);
        hosts.push((comp.name.clone(), ci, Some(k)));
        star_idxs.push(ci);
    }
    (hosts, star_idxs)
}

/// Which body a planet orbits.
struct ResolvedHost {
    index: usize,
    slot: Option<usize>,
    /// The planet orbits the host barycentre: forced by `"host":
    /// "barycentre"`, or implied by an orbit beyond the P-type cutoff of a
    /// multiple system.
    circumbinary: bool,
}

/// Look up the planet's named host, warning about unknown names and about
/// planets beyond the S-type stability limit of their host.
///
/// The S-type check runs for the implicit-primary case too (`"host"` absent
/// and the orbit inside the P-type cutoff). A planet silently placed around
/// the primary of a binary is exactly what an author is most likely to get
/// wrong, so it is the case that most needs the warning.
fn resolve_planet_host(
    preset: &SystemPreset,
    ctx: &PlanetContext,
    p: &PlanetPreset,
    warnings: &mut Vec<String>,
) -> ResolvedHost {
    let mut host = ResolvedHost {
        index: ctx.star,
        slot: None,
        circumbinary: false,
    };
    match p.host.as_deref() {
        None => {}
        Some("barycentre") | Some("barycenter") => host.circumbinary = true,
        Some(name) => match ctx.hosts.iter().find(|(n, _, _)| n == name) {
            Some(&(_, i, slot)) => {
                host.index = i;
                host.slot = slot;
            }
            None => warnings.push(format!(
                "preset: planet {} names unknown host '{name}'; using the primary",
                p.name
            )),
        },
    }
    host.circumbinary |= p.host.is_none() && p.a_au > ctx.p_type_cutoff;
    if !host.circumbinary
        && let Some(limit) = s_type_limit_au(preset, host.slot)
        && p.a_au > limit
    {
        warnings.push(format!(
            "preset: {} (a = {:.3} AU) is beyond the S-type stability limit of {:.3} AU for its host",
            p.name, p.a_au, limit
        ));
    }
    host
}

/// Place one preset planet with its moons. The RNG draw order is part of the
/// reproducibility contract: phase, density, then per moon phase and density.
fn place_preset_planet(
    b: &mut Bodies,
    preset: &SystemPreset,
    ctx: &PlanetContext,
    p: &PlanetPreset,
    longitudes: &mut Vec<(String, f64)>,
    warnings: &mut Vec<String>,
) {
    // `phase: Some(..)` pins the mean anomaly without consuming an RNG draw.
    // This matters when a preset wants e.g. a comet exactly at perihelion
    // without shifting the phase stream for any body after it (which would
    // perturb reproducibility of other bodies).
    let angle = match p.phase {
        Some(ph) => ph * std::f64::consts::TAU,
        None => b.rng.next_f64() * std::f64::consts::TAU,
    };
    let host = resolve_planet_host(preset, ctx, p, warnings);
    let circumbinary = host.circumbinary;
    // The orbit's longitude of periapsis: `omega_deg` is one when a node is
    // given, and with no node the argument of periapsis equals it. A
    // circumbinary orbit is placed with its periapsis on +x.
    let varpi = if circumbinary {
        0.0
    } else {
        p.omega_deg.to_radians()
    };
    let angle = match &p.resonance {
        Some(r) => resonant_mean_anomaly(r, &p.name, varpi, longitudes, warnings).unwrap_or(angle),
        None => angle,
    };
    longitudes.push((p.name.clone(), varpi + angle));
    let idx = if circumbinary {
        push_circumbinary(b, p.a_au, p.e, p.m_earth, angle)
    } else {
        // `omega_deg` is a longitude of periapsis when a node is given.
        let omega = if p.node_deg == 0.0 {
            p.omega_deg.to_radians()
        } else {
            (p.omega_deg - p.node_deg).to_radians()
        };
        push_orbit_incl(
            b,
            host.index,
            p.a_au,
            p.e,
            p.m_earth,
            angle,
            omega,
            p.inc_deg.to_radians(),
            p.node_deg.to_radians(),
        )
    };
    let planet_snow_line = if circumbinary || host.index == ctx.star {
        ctx.snow_line
    } else {
        snow_line_for(b, host.index)
    };
    b.name[idx] = Some(p.name.clone());
    if p.is_dwarf {
        apply_dwarf_flag(b, idx, warnings);
    }
    // `rogue` and `neo` are the old preset spellings; canonical names
    // (`rogue_planet`, `near_earth`) come from the shared table. A typo'd
    // origin must not pass for an ordinary planet: `origin` drives the body's
    // class, its label and which motion the integrator allows it, so
    // "centuar" would silently spawn a plain planet in the wrong place.
    let origin = match p.origin.as_deref() {
        None => BodyOrigin::Spawned,
        Some("rogue") => BodyOrigin::RoguePlanet,
        Some("neo") => BodyOrigin::NearEarth,
        Some(name) => match BodyOrigin::from_name(name) {
            Some(o) => o,
            None => {
                warnings.push(format!(
                    "preset: {} declares unknown origin '{name}'; using a spawned planet",
                    p.name
                ));
                BodyOrigin::Spawned
            }
        },
    };
    b.origin[idx] = origin;
    b.class[idx] = planet_class(p.m_earth, origin, p.a_au, planet_snow_line);
    let cls = b.class[idx];
    let rho = p
        .density_gcc
        .unwrap_or_else(|| draw_density(&mut b.rng, cls));
    b.bulk_density[idx] = rho;
    b.r[idx] = b.radius_now(idx);
    place_preset_pole(b, p, idx, warnings);

    place_preset_moons(b, p, idx, host.index, circumbinary, warnings);
    place_preset_rings(b, p, idx, ctx.phase_seed, warnings);
}

/// Store a preset planet's spin pole, if it declares an obliquity.
///
/// The tilt is measured from the planet's orbital plane, and `pole_node_deg`
/// is measured from the orbit's ascending node. For a circumbinary planet the
/// reference is the pair's barycentric orbit, not the lead star's relative
/// orbit.
fn place_preset_pole(b: &mut Bodies, p: &PlanetPreset, idx: usize, warnings: &mut Vec<String>) {
    let Some(obliquity) = p.obliquity_deg else {
        return;
    };
    if !obliquity.is_finite() {
        warnings.push(format!(
            "preset: {} declares a non-finite obliquity; ignoring it",
            p.name
        ));
        return;
    }
    let node = p.pole_node_deg.unwrap_or(0.0);
    if !node.is_finite() {
        warnings.push(format!(
            "preset: {} declares a non-finite pole node; using 0",
            p.name
        ));
    }
    let normal = planet_orbital_normal(b, idx);
    let node_ref = planet_orbital_node(b, idx);
    let node = if node.is_finite() { node } else { 0.0 };
    b.pole[idx] = Some(tilted_normal_about(
        normal,
        node_ref,
        (obliquity.to_radians(), node.to_radians()),
    ));
}

/// Spawn the ring a preset declares, from a private stream.
///
/// `place_preset_planet`'s draw order is a documented reproducibility contract
/// (the phase, then the density, then each moon's phase and density), so the
/// ring must not take a draw from `b.rng`. A preset mistake that the mass model
/// would turn into a moon-destroying disc is reported as a warning rather than
/// silently clipped: the author can see it and decide.
fn place_preset_rings(
    b: &mut Bodies,
    p: &PlanetPreset,
    idx: usize,
    phase_seed: u128,
    warnings: &mut Vec<String>,
) {
    let Some(ring) = &p.rings else {
        return;
    };
    if ring.mass_frac > RING_WARN_MASS_FRAC {
        warnings.push(format!(
            "preset: {} rings hold {:.0e} of the planet's mass; real rings are ~1e-8, and this torques the moons",
            p.name, ring.mass_frac
        ));
    }
    if !(ring.r_in > 1.0) {
        warnings.push(format!(
            "preset: {} rings start at {:.2} planet radii, at or inside the planet",
            p.name, ring.r_in
        ));
    }
    // A moon inside the band sits *in* the ring, which the two-body model cannot
    // represent: the particles and the moon pass straight through each other.
    for moon in &p.moons {
        let r_p = moon.a_au * au_in_gm() / b.r[idx];
        if r_p > ring.r_in && r_p < ring.r_out {
            warnings.push(format!(
                "preset: moon {} orbits at {:.2} planet radii, inside the rings of {}",
                moon.name, r_p, p.name
            ));
        }
    }
    let mut rng = XorShift::new(ring_seed(&p.name, phase_seed));
    let parts = if let Some(inc) = ring.inc_deg {
        add_ring_with_tilt(
            b,
            idx,
            ring.particles,
            ring.mass_frac,
            ring.r_in,
            ring.r_out,
            (inc.to_radians(), ring.node_deg.unwrap_or(0.0).to_radians()),
            &mut rng,
        )
    } else {
        add_ring_with_satellite_plane(
            b,
            idx,
            ring.particles,
            ring.mass_frac,
            ring.r_in,
            ring.r_out,
            &mut rng,
        )
    };
    if parts.is_empty() && ring.particles > 0 && ring.mass_frac > 0.0 && ring.r_out > ring.r_in {
        warnings.push(format!("preset: {} rings were not spawned", p.name));
    }
}

/// Private stream seed for a preset's ring: the planet's name hashed with the
/// system's phase seed, so two planets (and two spawns with different phases)
/// get different rings while the shared stream stays untouched.
fn ring_seed(name: &str, phase_seed: u128) -> u128 {
    // FNV-1a over the name, then folded with the phase seed.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in name.bytes() {
        h = (h ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    (h as u128) ^ (phase_seed << 32) ^ 0x5249_4E47_0000_0000
}

/// Class comes from the body's position relative to the snow line, except
/// comets which are always Icy regardless of where they sit, and gas giants,
/// which are Icy wherever they sit (same rule as `spawn_planet`).
fn planet_class(m_earth: f64, origin: BodyOrigin, a_au: f64, snow_line_au: f64) -> BodyClass {
    if m_earth >= GIANT_DENSITY_M_MIN && matches!(origin, BodyOrigin::Spawned) {
        BodyClass::Icy
    } else {
        class_for(origin, a_au, snow_line_au)
    }
}

/// Place a planet's moons in the plane selected by `MoonPreset::inc_from`
/// (plus any preset tilt). The default is the planet's orbital plane; an
/// `"equator"` moon follows the planet's stored pole or its regular-satellite
/// plane, which lets a preset with `obliquity_deg` keep a regular moon system
/// equatorial without writing every moon's tilt by hand.
///
/// Moons are placed outward-in (the presets list them by increasing `a`), and
/// each one sees the heaviest moon already placed inside its orbit as part of
/// its frame: that is what puts the four outer Plutonian moons on Pluto-Charon
/// barycentric orbits. After every placement the group is re-centred on the
/// planet's original state, so the moons' orbital momentum is balanced by a
/// recoil of the planet instead of being added to the system's.
fn place_preset_moons(
    b: &mut Bodies,
    p: &PlanetPreset,
    planet: usize,
    host_idx: usize,
    circumbinary: bool,
    warnings: &mut Vec<String>,
) {
    let anchor = [
        b.x[planet],
        b.y[planet],
        b.z[planet],
        b.vx[planet],
        b.vy[planet],
        b.vz[planet],
    ];
    let mut members: Vec<usize> = vec![planet];
    // (index, semi-major axis) of the moons placed so far, outward-in.
    let mut placed: Vec<(usize, f64)> = Vec::with_capacity(p.moons.len());
    // (name, mean longitude in the moon's own plane) of the moons placed so
    // far, for `MoonPreset::resonance`. A preset moon's periapsis lies on its
    // plane's node line, so its mean longitude there is its mean anomaly.
    let mut longitudes: Vec<(String, f64)> = Vec::with_capacity(p.moons.len());
    for moon in &p.moons {
        // Always drawn, so a resonant moon keeps the later draws in place.
        let drawn = b.rng.next_f64() * std::f64::consts::TAU;
        let mangle = match &moon.resonance {
            Some(r) => {
                resonant_mean_anomaly(r, &moon.name, 0.0, &longitudes, warnings).unwrap_or(drawn)
            }
            None => drawn,
        };
        longitudes.push((moon.name.clone(), mangle));
        let normal = if moon.inc_from == MoonPlane::Equator {
            satellite_plane_normal(b, planet)
        } else if circumbinary {
            [0.0, 0.0, 1.0]
        } else {
            let host_state = [
                b.x[host_idx],
                b.y[host_idx],
                b.z[host_idx],
                b.vx[host_idx],
                b.vy[host_idx],
                b.vz[host_idx],
            ];
            orbit_normal(b, planet, host_state)
        };
        let tilt = (moon.inc_deg.to_radians(), moon.node_deg.to_radians());
        let companion = placed
            .iter()
            .filter(|(_, a)| *a < moon.a_au)
            .max_by(|x, y| b.m[x.0].total_cmp(&b.m[y.0]))
            .map(|(i, _)| *i);
        let frame = MoonFrame {
            primary: planet,
            companion,
        };
        let mi = push_moon_orbit(
            b,
            &frame,
            moon.a_au,
            moon.e,
            moon.m_earth,
            mangle,
            normal,
            tilt,
        );
        b.name[mi] = Some(moon.name.clone());
        if moon.is_dwarf {
            apply_dwarf_flag(b, mi, warnings);
        }
        if let Some(origin) = moon.origin.as_deref() {
            match BodyOrigin::from_name(origin) {
                Some(BodyOrigin::IrregularMoon) => b.origin[mi] = BodyOrigin::IrregularMoon,
                Some(BodyOrigin::Spawned) => {}
                Some(other) => warnings.push(format!(
                    "preset: moon {} declares origin '{}'; only 'irregular_moon' is supported for a moon",
                    moon.name,
                    other.name()
                )),
                None => warnings.push(format!(
                    "preset: moon {} declares unknown origin '{origin}'; using an ordinary moon",
                    moon.name
                )),
            }
        }
        // Moons inherit the parent planet's class, so Earth's Moon is Rocky
        // but Ganymede is Icy. This matches the physical trend where a
        // moon's composition is set by its formation location in the
        // circumplanetary disk, not by heliocentric distance.
        b.class[mi] = b.class[planet];
        let mcls = b.class[mi];
        b.bulk_density[mi] = moon
            .density_gcc
            .unwrap_or_else(|| draw_density(&mut b.rng, mcls));
        b.r[mi] = b.radius_now(mi);
        members.push(mi);
        recentre_moon_group(b, &members, anchor);
        placed.push((mi, moon.a_au));
    }
}

/// `(x, y, vx, vy, mass)` of the body a belt is centred on.
type BeltCentre = (f64, f64, f64, f64, f64);

/// Spawn the preset's belts around their host, warning when they sit inside
/// a stability limit or name an unknown host.
fn spawn_preset_belts(
    b: &mut Bodies,
    preset: &SystemPreset,
    belt_preset: &BeltPreset,
    ctx: &PlanetContext,
    star_idxs: &[usize],
    warnings: &mut Vec<String>,
) {
    let spec = belt_preset.to_spec();
    let belt_budget = belt_preset.belt_budget.unwrap_or(PRESET_BELT_BUDGET);
    let (centre, belt_snow_line) = belt_centre(b, preset, belt_preset, ctx, star_idxs, warnings);
    // Swap the RNG out and back so belt draws do not perturb the planet-draw
    // sequence. Reproducibility of planet phases across belt-presence
    // changes is a hard requirement for preset tests.
    let mut rng = std::mem::replace(&mut b.rng, XorShift::new(1));
    spawn_belts(b, centre, &spec, belt_snow_line, belt_budget, &mut rng);
    b.rng = rng;
}

/// Where the belt is centred, and the snow line to use for it.
fn belt_centre(
    b: &Bodies,
    preset: &SystemPreset,
    belt_preset: &BeltPreset,
    ctx: &PlanetContext,
    star_idxs: &[usize],
    warnings: &mut Vec<String>,
) -> (BeltCentre, f64) {
    let star = ctx.star;
    let primary_centre = (b.x[star], b.y[star], b.vx[star], b.vy[star], b.m[star]);
    let extent = belt_extent_au(belt_preset);
    match belt_preset.host.as_deref() {
        None => {
            // A belt around the primary of a *multiple* system is usually a
            // forgotten `"host"`: the belt's Kepler velocities then use the
            // primary's mass alone, so a circumbinary belt ends up on orbits
            // ~1.5–2x too wide. `luhman_16` shipped that way.
            if !preset.companions.is_empty() {
                warnings.push(
                    "preset: belt has no host in a multiple system; assuming the primary (a circumbinary belt wants \"host\": \"barycentre\")"
                        .to_string(),
                );
            }
            (primary_centre, ctx.snow_line)
        }
        Some("barycentre") | Some("barycenter") => {
            if let (Some((lo, _)), Some(limit)) = (extent, p_type_limit_au(preset))
                && lo < limit
            {
                warnings.push(format!(
                        "preset: circumbinary belt starts at {lo:.1} AU, inside the P-type limit of {limit:.1} AU"
                    ));
            }
            (host_barycentre(b, star_idxs), ctx.snow_line)
        }
        Some(name) => match ctx.hosts.iter().find(|(n, _, _)| n == name) {
            Some(&(_, i, slot)) => {
                if let (Some((_, hi)), Some(limit)) = (extent, s_type_limit_au(preset, slot))
                    && hi > limit
                {
                    warnings.push(format!(
                            "preset: belt reaches {hi:.1} AU, beyond the S-type limit of {limit:.1} AU for its host"
                        ));
                }
                (
                    (b.x[i], b.y[i], b.vx[i], b.vy[i], b.m[i]),
                    2.7 * luminosity_of(b, i).max(1e-6).sqrt(),
                )
            }
            None => {
                warnings.push(format!(
                    "preset: belt names unknown host '{name}'; using the primary"
                ));
                (primary_centre, ctx.snow_line)
            }
        },
    }
}

/// Like `spawn_from_preset`, with the seed that picks each planet's phase.
/// Returns one warning for each preset flag that the masses contradict.
pub(super) fn spawn_from_preset_seeded(
    b: &mut Bodies,
    preset: &SystemPreset,
    phase_seed: u128,
) -> Vec<String> {
    let warnings = spawn_from_preset_bodies(b, preset, phase_seed);
    recenter_com(b);
    compute_accel(b);
    rebase_energy(b);
    b.refresh_parent_cache();
    // Same spawn rule as a random system: 51 Peg b is observed locked, and a
    // 10 h birth day would make its own tide drive it outward first.
    lock_despun_planets(b);
    dust::init_fields(b, None);
    // `dust_boost` defaults to 1.0; the common case is a no-op multiply
    // across every grain, so skip the traversal entirely when the boost is
    // the identity. Bit-for-bit identical to the unconditional version.
    if preset.dust_boost != 1.0 {
        for f in b.dust_fields.iter_mut() {
            for g in f.grains.iter_mut() {
                g.mass *= preset.dust_boost;
            }
        }
    }
    warnings
}

/// Copy every body of `src` into `dst`, shifted by `(cx, cy)`. Returns the
/// index range the copies now occupy. Evolution state (age, mass loss,
/// spin, tidal locks, merger counters) comes along so a cluster member
/// keeps its evolutionary history.
///
/// Velocities are *not* adjusted here: the caller adds its own systemic
/// velocity offset afterwards, because the offset depends on the slot the
/// system lands in rather than on the source system.
pub(super) fn append_system(dst: &mut Bodies, src: &Bodies, cx: f64, cy: f64) -> (usize, usize) {
    let start = dst.len();
    for i in 0..src.len() {
        let idx = dst.push(
            src.x[i] + cx,
            src.y[i] + cy,
            src.vx[i],
            src.vy[i],
            src.m[i],
            src.kind[i],
        );
        dst.z[idx] = src.z[i];
        dst._pz[idx] = src.z[i];
        dst.vz[idx] = src.vz[i];
        dst._pvx[idx] = src._pvx[i];
        dst._pvy[idx] = src._pvy[i];
        dst._pvz[idx] = src._pvz[i];
        dst.origin[idx] = src.origin[i];
        dst.bulk_density[idx] = src.bulk_density[i];
        dst.core_frac[idx] = src.core_frac[i];
        dst.temp_k[idx] = src.temp_k[i];
        dst.class[idx] = src.class[i];
        dst.age_gyr[idx] = src.age_gyr[i];
        dst.m_init[idx] = src.m_init[i];
        dst.spin[idx] = src.spin[i];
        dst.spin_x[idx] = src.spin_x[i];
        dst.spin_y[idx] = src.spin_y[i];
        dst.pole[idx] = src.pole[i];
        dst.imm[idx] = src.imm[i];
        dst.rlof[idx] = src.rlof[i];
        dst.coalesce_counter[idx] = src.coalesce_counter[i];
        dst.name[idx] = src.name[i].clone();
        dst.r[idx] = dst.radius_now(idx);
    }
    for ring in &src.rings {
        let mut r = *ring;
        r.primary += start;
        dst.rings.push(r);
    }
    (start, dst.len())
}

/// Push a planet on an orbit about `sun`, which may sit anywhere and move.
///
/// The relative state is computed in the sun's current frame; the caller's
/// existing motion of `sun` is added on top. This means a planet spawned
/// around a moving star gets the correct inertial velocity without any
/// special case for "moving star" vs. "stationary star".
pub(super) fn push_orbit(
    b: &mut Bodies,
    sun: usize,
    a_au: f64,
    e: f64,
    m_me: f64,
    mean_anomaly: f64,
) -> usize {
    push_orbit_omega(b, sun, a_au, e, m_me, mean_anomaly, 0.0)
}

/// `push_orbit` with an argument of periapsis `omega` in radians,
/// counter-clockwise from +x. `omega = 0.0` reproduces the old behaviour.
pub(super) fn push_orbit_omega(
    b: &mut Bodies,
    sun: usize,
    a_au: f64,
    e: f64,
    m_me: f64,
    mean_anomaly: f64,
    omega: f64,
) -> usize {
    push_orbit_incl(b, sun, a_au, e, m_me, mean_anomaly, omega, 0.0, 0.0)
}

/// `push_orbit_omega` with inclination and ascending node (radians), measured
/// from the mid-plane z = 0. `omega` is the argument of periapsis from the
/// node. With `inc == node == 0` the result is the planar orbit exactly.
#[allow(clippy::too_many_arguments)]
pub(super) fn push_orbit_incl(
    b: &mut Bodies,
    sun: usize,
    a_au: f64,
    e: f64,
    m_me: f64,
    mean_anomaly: f64,
    omega: f64,
    inc: f64,
    node: f64,
) -> usize {
    let a = a_au * au_in_gm();
    // Include the orbiter's mass so a close-in moon of a comparable-mass
    // planet (Charon about Pluto) gets the right period.
    let mu = G * (b.m[sun] + m_me);
    // The angle is a mean anomaly, so the phase is uniform in time.
    let nu = true_anomaly(solve_kepler(mean_anomaly, e), e);
    let (x, y, z, vx, vy, vz) = kepler_state_incl(mu, a, e, nu, omega, inc, node);
    let (sx, sy, sz) = (b.x[sun], b.y[sun], b.z[sun]);
    let (svx, svy, svz) = (b.vx[sun], b.vy[sun], b.vz[sun]);
    push3(
        b,
        [sx + x, sy + y, sz + z],
        [svx + vx, svy + vy, svz + vz],
        m_me,
        BodyKind::Planet,
    )
}

/// The centre a moon's orbit is measured against: its primary alone, or the
/// primary plus the heaviest moon orbiting *inside* it (`Pluto` + `Charon`
/// for the four outer Plutonian moons).
///
/// This is the only place the spawner has to resolve a three-body hierarchy,
/// and getting it wrong is not cosmetic. Charon is 12 % of Pluto's mass, so
/// the system has two distinct centres 10 760 km apart, and the two published
/// conventions for a moon's `a` differ by exactly that: Charon's 19 591 km is
/// measured from Pluto's centre, while Styx's 42 656 km is measured from the
/// Pluto-Charon *barycentre* (that is how JPL tables the small moons).
#[derive(Clone, Copy)]
pub(super) struct MoonFrame {
    /// The planet the moon belongs to.
    primary: usize,
    /// Heaviest already-placed moon inside this one's orbit, if any.
    companion: Option<usize>,
}

/// Position, velocity and mass of a frame's centre of mass.
fn moon_frame_state(b: &Bodies, frame: &MoonFrame) -> ([f64; 3], [f64; 3], f64) {
    let p = frame.primary;
    let pos = |i: usize| [b.x[i], b.y[i], b.z[i]];
    let vel = |i: usize| [b.vx[i], b.vy[i], b.vz[i]];
    let Some(q) = frame.companion else {
        return (pos(p), vel(p), b.m[p]);
    };
    let (mp, mq) = (b.m[p], b.m[q]);
    let m = mp + mq;
    let (pp, pq) = (pos(p), pos(q));
    let (vp, vq) = (vel(p), vel(q));
    (
        [0, 1, 2].map(|k| (mp * pp[k] + mq * pq[k]) / m),
        [0, 1, 2].map(|k| (mp * vp[k] + mq * vq[k]) / m),
        m,
    )
}

/// Push a moon on a Kepler orbit about `frame`'s centre of mass.
///
/// Two ingredients are needed together, and getting only one of them is what
/// made both earlier versions wrong:
///
/// * **The frame.** A moon outside a heavy companion orbits the pair, so it is
///   placed about the pair's barycentre with `μ = G(m₁ + m₂ + m)`.
/// * **The recoil.** Placing a moon on an orbit about `p` without moving `p`
///   leaves the group carrying `Σ mᵢvᵢ` of momentum: the primary stays on its
///   authored heliocentric orbit while the barycentre does not, and every
///   moon then reads back as a highly eccentric orbit about the primary.
///   `place_preset_moons` re-centres the group after each placement, so the
///   moons' momentum is balanced by a recoil of the primary.
///
/// Measured: planet-frame placement with no recoil left Styx on an `e = 0.33`
/// orbit whose periapsis coincided with Charon's orbit, and Styx was absorbed
/// between t = 31 d and 42 d (`tmp_pluto` diagnostic). Barycentre placement
/// with the group's total mass but *also* no recoil (the version before that)
/// ran Styx 21 % fast about Pluto and gave `e = 0.45`.
#[allow(clippy::too_many_arguments)]
pub(super) fn push_moon_orbit(
    b: &mut Bodies,
    frame: &MoonFrame,
    a_au: f64,
    e: f64,
    m_me: f64,
    mean_anomaly: f64,
    normal: [f64; 3],
    tilt: (f64, f64),
) -> usize {
    let a = a_au * au_in_gm();
    let (c, cv, m) = moon_frame_state(b, frame);
    let nu = true_anomaly(solve_kepler(mean_anomaly, e), e);
    // Planar orbit about +z, then rotate it into the planet's plane.
    let (x, y, vx, vy) = kepler_state(G * (m + m_me), a, e, nu, 0.0);
    let n2 = tilted_normal(normal, tilt);
    let (p, v) = if n2 == [0.0, 0.0, 1.0] {
        ([x, y, 0.0], [vx, vy, 0.0])
    } else {
        let (e1, e2) = plane_basis_pub(n2);
        (
            [0, 1, 2].map(|k| x * e1[k] + y * e2[k]),
            [0, 1, 2].map(|k| vx * e1[k] + vy * e2[k]),
        )
    };
    push3(
        b,
        [c[0] + p[0], c[1] + p[1], c[2] + p[2]],
        [cv[0] + v[0], cv[1] + v[1], cv[2] + v[2]],
        m_me,
        BodyKind::Planet,
    )
}

/// Shift a planet and its moons as a unit so their centre of mass sits on
/// `anchor` — the planet's state before its first moon was placed.
///
/// This is the recoil half of the hierarchy: the moons move about the primary,
/// so the primary must move about their common centre of mass, and the *group*
/// (not the planet alone) is what follows the orbit the preset declares. Every
/// member gets the same offset, so relative orbits — and therefore what
/// `orbit_info` reads back for each moon — are untouched.
fn recentre_moon_group(b: &mut Bodies, members: &[usize], anchor: [f64; 6]) {
    let mut m_tot = 0.0;
    let mut c = [0.0f64; 6];
    for &i in members {
        let m = b.m[i];
        m_tot += m;
        c[0] += m * b.x[i];
        c[1] += m * b.y[i];
        c[2] += m * b.z[i];
        c[3] += m * b.vx[i];
        c[4] += m * b.vy[i];
        c[5] += m * b.vz[i];
    }
    if !(m_tot > 0.0) {
        return;
    }
    let d = [0, 1, 2, 3, 4, 5].map(|k| anchor[k] - c[k] / m_tot);
    for &i in members {
        b.x[i] += d[0];
        b.y[i] += d[1];
        b.z[i] += d[2];
        b.vx[i] += d[3];
        b.vy[i] += d[4];
        b.vz[i] += d[5];
    }
}

/// Most Solar Systems the UI slider can ask for.
pub const MAX_SOLAR_SYSTEMS: usize = 256;

/// Distance in Gm between neighbouring systems on the ring (about 200 AU).
/// Neptune is at 4500 Gm, so a neighbour's tide on it stays below 1 %.
pub const SOLAR_SYSTEM_SPACING_GM: f64 = 30_000.0;

/// Outer edge of one system (Neptune's apoapsis plus a margin), in Gm.
pub(super) const SOLAR_SYSTEM_RADIUS_GM: f64 = 5_000.0;

/// Radius of the ring that holds `n` systems, in Gm. Zero for one system.
pub fn solar_ring_radius_gm(n: usize) -> f64 {
    if n <= 1 {
        0.0
    } else {
        SOLAR_SYSTEM_SPACING_GM / (2.0 * (std::f64::consts::PI / n as f64).sin())
    }
}

/// Distance from the centre to the farthest planet of the outer system, in Gm.
pub fn solar_extent_gm(n: usize) -> f64 {
    solar_ring_radius_gm(n) + SOLAR_SYSTEM_RADIUS_GM
}

pub fn spawn_solar_system(b: &mut Bodies) {
    spawn_solar_system_seeded(b, SOLAR_PHASE_SEED);
}

/// Single Solar System with a caller-chosen phase seed, so "Reload (R)"
/// actually gives fresh planet phases (the previous implementation
/// always used `SOLAR_PHASE_SEED`).
pub fn spawn_solar_system_seeded(b: &mut Bodies, seed: u128) {
    let preset = solar_system_preset();
    spawn_from_preset_seeded(b, &preset, seed);
}

/// Spawn `count` copies of the Solar System (clamped to 1..=`MAX_SOLAR_SYSTEMS`).
///
/// Each copy is built by `spawn_from_preset` from `solar_system_preset()`.
/// The systems sit on a ring, evenly spaced `SOLAR_SYSTEM_SPACING_GM` apart.
/// Each one moves at the circular speed about the common centre, so the group
/// stays together and does not fall into one clump. Each system has its own
/// random planet phases. System 0 keeps the seed of the single-system preset.
pub fn spawn_solar_systems(b: &mut Bodies, count: usize) {
    spawn_solar_systems_impl(b, count);
}

/// `spawn_solar_systems`, and the ring radius and index range of every system.
///
/// Performance note: each temporary system is built via
/// `spawn_from_preset_bodies` (no finalisation), because the temporary
/// `Bodies` are only inspected for reach and mass and are then copied into
/// the output. Finalising N temporaries would cost N full dust inits and N
/// O(n²) acceleration passes that are immediately discarded; the combined
/// system is finalised exactly once at the end instead.
pub(super) fn spawn_solar_systems_impl(b: &mut Bodies, count: usize) -> (f64, Vec<(usize, usize)>) {
    let count = count.clamp(1, MAX_SOLAR_SYSTEMS);
    let preset = solar_system_preset();

    // Build each system as bodies only (`spawn_from_preset_bodies` replaces
    // `*temp` wholesale, so the placeholder capacity is irrelevant), and stop as
    // soon as the next one would not fit. The engine cap is enforced against the
    // bodies a system *actually* produces: a hand-written estimate went stale the
    // moment the Solar System preset grew rings, whose 48 particles come out of
    // budget arithmetic that no estimate of `planets + moons + belt_budget` sees.
    let mut temps: Vec<Bodies> = Vec::with_capacity(count);
    let mut total = 0usize;
    for k in 0..count {
        // Each system has its own planet phases. The multiplier is an odd prime
        // so the sequence of phase seeds has no short cycle relative to typical
        // `count` values.
        let seed = SOLAR_PHASE_SEED.wrapping_add((k as u128).wrapping_mul(0x9E37_79B9));
        let mut temp = Bodies::with_capacity(0);
        spawn_from_preset_bodies(&mut temp, &preset, seed);
        // One system is nearly three orders of magnitude below `MAX_BODIES`, so
        // the first pass always fits and `temps` is never empty.
        if total + temp.len() > MAX_BODIES {
            break;
        }
        total += temp.len();
        temps.push(temp);
    }
    let n = temps.len();
    *b = Bodies::with_capacity(total + 16);
    b.metallicity = preset.star.metallicity;

    // Cluster layout needs each system's physical reach and total mass, so
    // compute those before deciding slot positions. Both are cheap
    // reductions over the temporary systems.
    let reaches: Vec<f64> = temps.iter().map(system_reach_gm).collect();
    let masses: Vec<f64> = temps.iter().map(|t| t.m.iter().sum::<f64>()).collect();
    let slots = cluster_slots(SOLAR_PHASE_SEED, &reaches, &masses);

    // Copy each system into the output at its slot, then add the slot's
    // systemic velocity. Copy and velocity offset are separate so the
    // copy logic stays position-only (see `append_system`).
    let mut ranges = Vec::with_capacity(n);
    // Several systems: each copy gets its own random orientation.
    if n > 1 {
        for (k, temp) in temps.iter_mut().enumerate() {
            orient_system(
                temp,
                0x50_1A2 ^ (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
        }
    }
    for (k, temp) in temps.iter().enumerate() {
        let (x, y, vx, vy) = slots[k];
        let (start, end) = append_system(b, temp, x, y);
        for i in start..end {
            b.vx[i] += vx;
            b.vy[i] += vy;
        }
        ranges.push((start, end));
    }

    // The runtime RNG must not stay at the default seed; mixing in a
    // distinctive constant ensures cluster runs aren't accidentally
    // correlated with the phase seed used to lay out the systems.
    b.rng = XorShift::new(SOLAR_PHASE_SEED ^ 0xDEAD_BEEF);
    recenter_com(b);
    compute_accel(b);
    rebase_energy(b);
    // Orbit lines and colours read the parent of every body. Fill the cache
    // now, or the first frame draws every system about the first star.
    b.refresh_parent_cache();
    lock_despun_planets(b);
    b.dust_fields.clear();
    dust::init_fields(b, Some(&ranges));
    // Effective scale of the cluster, for the caller (`t_multi_system_ring`
    // divides initial sun radii by this). With the Plummer layout there is
    // no ring, so this is the largest initial sun distance from the origin.
    let radius = slots
        .iter()
        .map(|(x, y, _, _)| x.hypot(*y))
        .fold(0.0f64, f64::max)
        .max(1.0);
    (radius, ranges)
}

/// Set the kind of a preset body flagged `is_dwarf` from its mass.
///
/// The mass is authoritative: a preset that flags an object as a dwarf but
/// gives it a planetary mass (or vice versa) gets a corrected kind plus a
/// logged warning. Silently honouring the flag would let bad presets inject
/// physically impossible bodies into the simulation, and silently honouring
/// the mass without logging would make debugging preset edits painful.
fn apply_dwarf_flag(b: &mut Bodies, i: usize, warnings: &mut Vec<String>) {
    let kind = classify_small_body(b.m[i]);
    b.kind[i] = kind;
    if kind != BodyKind::DwarfPlanet {
        let text = format!(
            "preset: {} is flagged dwarf but its mass is outside the dwarf range",
            tag(b, i)
        );
        let (x, y) = (b.x[i], b.y[i]);
        warnings.push(text.clone());
        b.log(EventKind::User, text, x, y);
    }
}
