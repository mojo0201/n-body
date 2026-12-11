//! N-body physics: structure-of-arrays bodies, direct / Barnes–Hut gravity,
//! a 4th-order Yoshida symplectic integrator for small systems and block
//! leapfrog for large ones, swept collision detection at true physical radii,
//! Roche-limit tidal disruption, debris-disk coalescence, stellar evolution
//! (main sequence → giant branch → white dwarf / neutron star / black hole),
//! energy bookkeeping and an event log.
//!
//! Units: length 1 Gm (1e6 km), mass 1 Earth mass, G = 7.4. One simulation
//! time unit is about 50 days (see `time_unit_s`).

#![allow(dead_code)]

pub mod barnes_hut;
pub mod climate;
pub mod collisions;
pub mod debris;
pub mod disk_drag;
pub mod dust;
pub mod early;
pub mod edit;
pub mod energy;
pub mod evolution;
pub mod forces;
mod impact_table;
pub mod inner_disk;
pub mod integrator;
pub mod interior;
pub mod migration;
pub mod names;
pub mod naming;
pub mod orbit_lines;
pub mod orbits;
mod pebble;
pub mod presets;
pub mod rng;
pub mod save;
pub mod scenarios;
pub mod spawn;
pub mod stability;
#[cfg(test)]
mod tests;
pub mod tides;
pub mod transit;
pub mod yarkovsky;

pub use barnes_hut::*;
// `collisions` has no public items, so a plain `use` re-exports it to siblings.
use collisions::*;
pub use debris::*;
pub use dust::*;

/// Speed of light in simulation units (≈1.29×10⁶).
///
/// Derived once from `time_unit_s()` (≈4.31×10⁶ s) and the length unit
/// (`LEN_KM × 1000` m). Used by the post-Newtonian corrections and by
/// Poynting-Robertson drag in `dust.rs`.
pub fn c_sim() -> f64 {
    static C: OnceLock<f64> = OnceLock::new();
    *C.get_or_init(|| 299_792_458.0 * time_unit_s() / (LEN_KM * 1000.0))
}
pub use climate::*;
pub use disk_drag::*;
pub use early::*;
pub use edit::*;
pub use energy::*;
pub use evolution::*;
pub use forces::*;
pub use integrator::*;
pub use interior::*;
pub use migration::*;
pub use names::*;
pub use naming::*;
pub use orbit_lines::*;
pub use orbits::*;
pub use presets::*;
pub use rng::*;
pub use save::*;
pub use scenarios::*;
pub use spawn::*;
pub use stability::*;
pub use tides::*;
pub use transit::*;
pub use yarkovsky::*;

use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering as AtomicOrdering;

static DUST_VERSION_COUNTER: AtomicU64 = AtomicU64::new(1);

// ---- Physics constants -----------------------------------------------------

/// Gravitational constant in simulation units. One time unit is 49.9 days
/// (see `time_unit_s`), so a body at 1 AU around 1 M☉ has an orbital period
/// of about 7.32 time units (1 year).
pub const G: f64 = 7.4;

/// Squared gravitational softening length: 1e-4 Gm (100 km). At the
/// distance of Phobos from Mars (9.4e-3 Gm) the force error is about
/// 1.5·(ε/r)² = 0.017 %. The old value (1000 km) gave 1.7 %. For a neutron
/// star (1e-5 Gm) or a stellar-mass black hole, this length is still larger
/// than the body, so close encounters stay regularised.
pub const SOFT2: f64 = 1e-8;

// ---- Integration -----------------------------------------------------------

/// Base step. Bodies on the finest rung advance by `DT`; a body on rung `r`
/// advances by `DT / 2^r`.
pub const DT: f64 = 1.0 / 480.0;

/// Yoshida (1990) 4th-order symplectic coefficients. The composite step uses
/// three drift–kick–drift sub-steps with weights `(Y_W1, Y_W0, Y_W1)`.
pub const Y_W1: f64 = 1.3512071919596578;

pub const Y_W0: f64 = -1.7024143839193153;

/// Barnes–Hut opening threshold: a cell is accepted when
/// `half-width / d < BH_THETA`, `d` being the softened distance to its centre
/// of mass. `Node::size` is the cell's *half*-width, so 0.25 is the textbook
/// `edge / d < 0.5`. Do not raise it to 0.5: that is a textbook θ of 1.0, past
/// the 1/√3 at which a body can accept a cell that contains it (48 bodies of
/// the Solar preset did, with errors up to 2.5 % of their total acceleration).
/// Measured at 0.25 against the direct sum on the Solar preset: median 1e-5 and
/// worst 1.2e-4 of the total acceleration; at most 4e-4 of a planet's
/// non-solar pull.
pub const BH_THETA: f64 = 0.25;

/// Below this body count the exact O(n²) pair sum is used instead of a tree
/// (serial below `PAR_DIRECT_MIN`, parallel above it).
pub const BH_THRESHOLD: usize = 600;

/// Direct-sum floor: below this body count the inner loop stays serial even
/// if it is selected as the parallel path.
pub const PAR_DIRECT_MIN: usize = 150;

/// Minimum work (active bodies × total bodies) before spawning rayon threads
/// pays for itself. At n = 10 000, a single active body is ~50 µs of work,
/// well above rayon's ~10 µs dispatch cost, so this threshold alone is the
/// right gate. At small n it keeps short ticks serial.
pub const PAR_WORK_MIN: usize = 20_000;

/// Block time steps: body i takes steps of `DT / 2^rung`, at most `MAX_RUNG`
/// halvings below the base step.
pub const MAX_RUNG: u8 = 8;

/// Per-pair dynamical-time limit: dt ≤ ETA_GRAV · sqrt(d³ / (G M)).
pub const ETA_GRAV: f64 = 0.015;

/// Per-pair crossing-time limit: dt ≤ ETA_VEL · d / v_rel. Catches fast
/// fly-bys that the dynamical-time limit alone misses.
pub const ETA_VEL: f64 = 0.03;

/// Systems this small and quiet use the 4th-order Yoshida step instead of
/// block leapfrog (whose per-body sub-steps have lower order).
pub const YOSHIDA_MAX_N: usize = 1500;

/// Largest work for the Yoshida path in one `advance`, in pair evaluations
/// (0.5 M is about 2.5 ms on one core; above it the block stepper is 5–10x
/// cheaper at ~25x the energy error, still ~0.004 % over a year):
/// `n² · 3 · 2^kmax`. Above this, `advance` uses the block stepper.
pub const YOSHIDA_WORK_MAX: usize = 500_000;

// ---- Unit conversion -------------------------------------------------------

/// Astronomical unit in km (IAU 2012).
pub const AU_KM: f64 = 1.495_978_707e8;

/// One simulation length unit in km.
pub const LEN_KM: f64 = 1e6;

/// One simulation mass unit in kg (Earth mass).
pub const MASS_KG: f64 = 5.9722e24;

/// Gravitational constant in SI. Used only by `time_unit_s`.
pub const G_SI: f64 = 6.6743e-11;

// ---- Mass–radius relations -------------------------------------------------

/// Solar mass in Earth masses.
pub const M_SUN_ME: f64 = 332_946.0;

/// Solar radius in Gm.
pub const R_SUN_GM: f64 = 0.696;

/// Earth radius in Gm.
pub const R_EARTH_GM: f64 = 0.006371;

/// Main-sequence radius anchors: `(M / M☉, R / R☉)`, present-day (half-way
/// through an MS lifetime) values from the empirical tables — Pecaut &
/// Mamajek (2013) below the Sun, Schmidt-Kaler above it.
///
/// Two fitted power laws (R ∝ M^0.8 below 1 M☉, M^0.57 above) reproduce the
/// Sun but are 32 % too large at 0.1 M☉ and 25 % too small at 8 M☉; the
/// log–log interpolation over measured anchors is good to ~10 % everywhere.
/// These anchors must stay in step with `STAR_L_TABLE`: `star_temperature`
/// combines them through Stefan-Boltzmann, so changing one without the other
/// silently reddens or blues the main sequence.
pub const STAR_R_TABLE: [(f64, f64); 16] = [
    (0.08, 0.11),
    (0.10, 0.12),
    (0.20, 0.22),
    (0.30, 0.32),
    (0.50, 0.47),
    (0.80, 0.78),
    (1.00, 1.00),
    (1.20, 1.25),
    (1.50, 1.60),
    (2.00, 1.80),
    (3.00, 2.30),
    (5.00, 3.20),
    (10.0, 4.80),
    (20.0, 7.50),
    (40.0, 11.0),
    (100.0, 16.0),
];

/// Main-sequence luminosity anchors: `(M / M☉, L / L☉)`, the same objects as
/// `STAR_R_TABLE`. Implied effective temperatures run 2 500 K at the hydrogen
/// limit to 43 000 K at 100 M☉, which is the observed main sequence.
pub const STAR_L_TABLE: [(f64, f64); 16] = [
    (0.08, 4.5e-4),
    (0.10, 8.0e-4),
    (0.20, 3.6e-3),
    (0.30, 1.25e-2),
    (0.50, 4.5e-2),
    (0.80, 0.35),
    (1.00, 1.00),
    (1.20, 2.6),
    (1.50, 7.0),
    (2.00, 20.0),
    (3.00, 65.0),
    (5.00, 550.0),
    (10.0, 5.5e3),
    (20.0, 4.0e4),
    (40.0, 1.5e5),
    (100.0, 8.0e5),
];

/// Schwarzschild radius in Gm per Earth mass: R_s = 2GM/c².
pub const SCHWARZSCHILD_GM_PER_ME: f64 = 8.87e-12;

/// Mass of a 1 M☉ star in simulation units.
pub const STAR_M: f64 = M_SUN_ME;

/// Minimum mass for sustained hydrogen fusion: 0.08 M☉.
pub const STAR_M_MIN: f64 = 0.08 * M_SUN_ME;

/// Minimum mass for a stellar-mass black hole: 3 M☉.
pub const BH_M_MIN: f64 = 3.0 * M_SUN_ME;

/// Jupiter's mass in Earth masses.
pub const JUPITER_MASS: f64 = 318.0;

// ---- Brown dwarfs: deuterium-fusing, ~13–80 M♃, roughly Jupiter-sized ------

pub const BD_M_MIN: f64 = 13.0 * JUPITER_MASS;

pub const BD_M_MAX: f64 = 80.0 * JUPITER_MASS;

/// Brown dwarf radius in Earth radii at the reference mass (1 M♃). Field
/// brown dwarfs span 0.85–1.0 R♃ from 13 to 80 M♃.
pub const BD_R_EARTH: f64 = 10.97;

/// Brown dwarf mass–radius exponent (slightly negative: more massive is
/// slightly smaller).
pub const BD_R_EXP: f64 = -0.04;

// ---- White dwarfs: degenerate carbon / oxygen cores ------------------------

pub const WD_M_MIN: f64 = 0.5 * M_SUN_ME;

pub const WD_M_MAX: f64 = 1.4 * M_SUN_ME;

/// White dwarf mass–radius anchors: `(M / M☉, R / R⊕)`.
///
/// The classic `R ∝ M^(-1/3)` law is the *non-relativistic* degenerate result
/// and is much too shallow: the radius collapses as the electrons go
/// relativistic on the way to the Chandrasekhar limit. The anchors are
/// measured objects where they exist — 40 Eri B (0.573 M☉, 8 600 km),
/// Procyon B (0.592 M☉, 8 600 km), Sirius B (1.017 M☉, 5 840 km) and
/// ZTF J1901+1458 (1.33–1.37 M☉, 2 140 +160/−230 km; Caiazzo et al. 2021) —
/// and above 1 M☉ otherwise the zero-temperature Nauenberg (1972) relation for
/// a carbon/oxygen core (M_Ch = 1.44 M☉): 3 850 km at 1.2 M☉, 2 880 at 1.3,
/// 2 290 at 1.35, 1 510 at 1.4. The rows sit a few per cent above it at 1.2
/// and fade to it by 1.35, the way the finite-temperature correction does
/// (Sirius B, at 25 000 K, is 9 % above the zero-temperature radius); a
/// massive white dwarf's degenerate core is too stiff for its temperature to
/// inflate it much, and crystallization does not enlarge it at all.
pub const WD_R_TABLE: [(f64, f64); 10] = [
    (0.20, 2.40),   // 15 300 km
    (0.40, 1.73),   // 11 000 km
    (0.60, 1.37),   //  8 700 km
    (0.80, 1.10),   //  7 000 km
    (1.00, 0.93),   //  5 900 km
    (1.017, 0.917), // 5 840 km, Sirius B (measured)
    (1.20, 0.628),  //  4 000 km
    (1.30, 0.460),  //  2 930 km
    (1.35, 0.345),  //  2 200 km, ZTF J1901+1458 (measured 2 140 km)
    (1.40, 0.235),  //  1 500 km
];

// ---- Neutron stars ---------------------------------------------------------

/// Lowest measured neutron-star mass: the companion of PSR J0453+1559, 1.174 M☉.
pub const NS_M_MIN: f64 = 1.17 * M_SUN_ME;

/// Highest measured neutron-star mass: PSR J0952−0607, 2.35 M☉.
pub const NS_M_MAX: f64 = 2.35 * M_SUN_ME;

/// Neutron-star radius at the `NS_R_M_REF` reference mass: 13.0 km, the central
/// NICER value for PSR J0030+0451 (1.44 M☉, 13.02 km). Paired with `NS_R_EXP`
/// the same anchor also lands on PSR J0740+6620 (2.08 M☉, 12.39 km), so the law
/// passes through both measured points: the radius is nearly flat over the
/// observed range because degenerate matter stiffens as it is compressed (the
/// density stays a few ρ₀ instead of collapsing) and GR counts the internal
/// energy as gravitating mass. There is no TOV solve behind this — see the
/// README's "Not yet modelled".
pub const NS_R_GM: f64 = 1.3e-5;

/// Mass at which `NS_R_GM` applies.
pub const NS_R_M_REF: f64 = 1.4 * M_SUN_ME;

/// Neutron-star mass–radius exponent, `R ∝ M^(-0.12)`: the mild slope between
/// the two NICER mass–radius measurements (13.0 km at 1.4 M☉ → 12.4 at 2.08).
pub const NS_R_EXP: f64 = -0.12;

/// Radius clamps (10.5–14 km). They only bind outside the observed mass range:
/// the floor needs a mass above ~8 M☉, the ceiling a mass below `NS_M_MIN`
/// (1.17 M☉ gives 13.3 km, which is why the ceiling sits above the anchor).
pub const NS_R_MIN_GM: f64 = 1.05e-5;

pub const NS_R_MAX_GM: f64 = 1.4e-5;

// Neutron-star rotation. A neutron star is born spinning near breakup and spins
// down through the radio-pulsar population: the ATNF catalogue's median period
// is ~0.5 s, about 10 % of the population has been recycled to millisecond
// periods by accretion, and past ~30 s the beam mechanism fails (the death
// line), so a slow remnant is a bare neutron star rather than a pulsar. The
// birth spin is drawn per body from a private id-seeded RNG — see
// `evolution::ns_birth_spin`.

/// Share of neutron stars recycled into millisecond pulsars.
pub const NS_SPIN_MS_FRAC: f64 = 0.10;

/// Millisecond-pulsar period range: PSR J1748−2446ad is 1.396 ms (the fastest
/// known), and 30 ms is the conventional millisecond boundary.
pub const NS_SPIN_MS_MIN_S: f64 = 0.0016;

pub const NS_SPIN_MS_MAX_S: f64 = 0.03;

/// Ordinary radio-pulsar period range: log-uniform from 50 ms to 3 s, which
/// brackets the catalogue's median. A young remnant is born at the fast end;
/// spin-down makes the old ones slow.
pub const NS_SPIN_NORMAL_MIN_S: f64 = 0.05;

pub const NS_SPIN_NORMAL_MAX_S: f64 = 3.0;

/// Pulsar death line: a neutron star spinning slower than this no longer emits
/// a coherent radio beam, so `class_name` calls it a plain neutron star.
pub const NS_SPIN_PULSAR_MAX_S: f64 = 30.0;

/// Largest mass still classed as a dwarf planet: 0.005 M⊕ (≈ Ceres is 1.6e-4).
pub const DWARF_M_MAX: f64 = 0.005;

/// Smallest belt object classed as a dwarf planet, roughly Pluto–Eris scale.
pub const BELT_DWARF_M_MIN: f64 = 1e-4;

/// Black holes capture bodies that pass within this many Schwarzschild radii.
pub const BH_CAPTURE_HORIZONS: f64 = 3.0;

/// Floor on the black-hole capture radius in Gm, so a tiny PBH still eats.
///
/// 1 km, not 1 000 km: 3 Schwarzschild radii exceed this only above ~113 M☉,
/// so the old 1e-3 Gm floor inflated the capture cross-section of every
/// stellar-mass hole (a 10 M☉ hole captured at 1 000 km instead of ~88 km,
/// 11× its radius and ~130× its area).
pub const BH_MIN_CAPTURE: f64 = 1e-6;

// ---- Stellar evolution -----------------------------------------------------
//
// Evolution is OFF until `Bodies::evolution_rate` is set (see
// `set_evolution_rate`). A star keeps `BodyKind::Star` through its whole life;
// its phase follows from its age and initial mass (`star_state`). At the end
// of its life it becomes a white dwarf, neutron star or black hole
// (`remnant_of`).

/// Radius growth over the main sequence.
pub const EVO_MS_RADIUS_GROWTH: f64 = 0.4;

/// Luminosity growth over the main sequence (the Sun goes from ~0.7 to ~1.35 L☉).
pub const EVO_MS_LUM_GROWTH: f64 = 0.9;

/// The mass–radius and mass–luminosity relations describe a star about halfway
/// through its main sequence (the Sun, 4.6 of ~10 Gyr: 1 R☉, 1 L☉). The growth
/// factors below are normalised to be exactly 1 there.
pub const EVO_MS_REF_FRAC: f64 = 0.46;

/// Radius multiplier at fraction `f` of the main sequence.
#[inline]
pub fn ms_radius_factor(f: f64) -> f64 {
    (1.0 + EVO_MS_RADIUS_GROWTH * f) / (1.0 + EVO_MS_RADIUS_GROWTH * EVO_MS_REF_FRAC)
}

/// Luminosity multiplier at fraction `f` of the main sequence.
#[inline]
pub fn ms_lum_factor(f: f64) -> f64 {
    (1.0 + EVO_MS_LUM_GROWTH * f) / (1.0 + EVO_MS_LUM_GROWTH * EVO_MS_REF_FRAC)
}

/// Length of the giant phase as a fraction of the main-sequence lifetime.
pub const EVO_POST_MS_FRAC: f64 = 0.15;

/// Same, for stars at or above `EVO_MASSIVE_M` (they leave the MS faster).
pub const EVO_POST_MS_FRAC_MASSIVE: f64 = 0.10;

/// Stars at or above this initial mass end as supernovae (NS or BH).
pub const EVO_MASSIVE_M: f64 = 8.0 * M_SUN_ME;

/// Stars at or above this initial mass leave a black hole, not a neutron star.
pub const EVO_BH_PROGENITOR_M: f64 = 20.0 * M_SUN_ME;

/// Peak giant radius of a 1 M☉ star (scales with sqrt(mass)), in R☉.
pub const EVO_GIANT_R_SUN: f64 = 200.0;

/// Peak supergiant radius of a 20 M☉ star (scales with sqrt(mass)), in R☉.
pub const EVO_SUPERGIANT_R_SUN: f64 = 800.0;

pub const EVO_GIANT_T: f64 = 3500.0;

pub const EVO_SUPERGIANT_T: f64 = 3600.0;

/// Fraction of the giant phase over which the surface cools to its final
/// temperature.
pub const EVO_COOL_FRAC: f64 = 0.25;

/// Post-MS progress where a low/intermediate-mass star leaves the subgiant
/// branch for the red-giant plateau.
pub const EVO_SUBGIANT_FRAC_LOW: f64 = 0.25;
/// Post-MS progress where the red giant becomes an asymptotic giant.
pub const EVO_AGB_FRAC_LOW: f64 = 0.70;
/// Post-MS progress where a massive star leaves the subgiant branch.
pub const EVO_SUBGIANT_FRAC_MASSIVE: f64 = 0.20;
/// Post-MS progress where a red supergiant becomes a Wolf–Rayet star.
pub const EVO_WR_FRAC_MASSIVE: f64 = 0.80;
/// Least initial mass of a single star that sheds its hydrogen envelope and
/// becomes a Wolf–Rayet star (~25 M☉ at solar metallicity; Crowther 2007,
/// Ekström et al. 2012). Lighter massive stars (8–25 M☉) die as red
/// supergiants in Type II-P supernovae (Smartt 2009).
pub const EVO_WR_MIN_M: f64 = 25.0 * M_SUN_ME;

/// Fraction of its mass a massive star loses in winds before it explodes.
pub const EVO_WIND_LOSS_MASSIVE: f64 = 0.2;

/// Main-sequence wind mass-loss rate at L = R = M = 1 M☉ (the Sun loses about
/// 2e-14 M☉/yr). Scales as L·R/M in solar units (Reimers form).
pub const MS_WIND_MDOT_SUN: f64 = 2e-14;

/// Fraction of that wind captured by a close companion.
pub const WIND_ACCRETION_FRAC: f64 = 0.1;

/// Companions farther than this (Gm, about 6.7 AU) capture no wind.
pub const WIND_ACCRETION_MAX_GM: f64 = 1000.0;

/// Natal kick: per-component Maxwellian sigma for a neutron star (Hobbs et al.
/// 2005).
pub const SN_KICK_SIGMA_KMS: f64 = 265.0;

/// Demo rate: a 1 M☉ star would live about 10 time units (about 500 days).
/// Not used by the app. The app sets the real rate through
/// `evolution_rate_for_aging(aging_mult)` (default 1.0).
pub const EVO_RATE_DEMO: f64 = 1.0;

// White dwarf cooling, L ∝ M · t^(-α) with t the cooling age, in two regimes.
// Young white dwarfs follow the Mestel law (α = 7/5). Past about 1 Gyr cooling
// slows (Debye cooling, crystallisation): detailed models of a 0.6 M☉ DA dwarf
// (Bédard et al. 2020) give Teff ≈ 15 000 K at 0.1 Gyr, 6 500 K at 1 Gyr,
// 5 100 K at 3 Gyr and 4 000 K at 10 Gyr, a slope of about 0.85 after 1 Gyr.

/// Luminosity in L☉ of a 0.6 M☉ white dwarf at a cooling age of 1 Gyr.
pub const WD_COOL_L_REF: f64 = 2e-4;

/// Slope before 1 Gyr (Mestel).
pub const WD_COOL_EXP_EARLY: f64 = 7.0 / 5.0;
/// Slope after 1 Gyr.
pub const WD_COOL_EXP_LATE: f64 = 0.85;

/// Offset that keeps a new white dwarf's luminosity finite (10 000 yr).
pub const WD_COOL_T0_GYR: f64 = 1e-5;

/// Cooling age of a white dwarf made by `push`. A 0.6 M☉ star of this age has
/// L = 1e-3 L☉.
pub const WD_DEFAULT_AGE_GYR: f64 = 0.25;

// Brown dwarf cooling: L ∝ M^2.64 t^(-1.3).

/// Luminosity in L☉ of an 80 M♃ brown dwarf at `BD_DEFAULT_AGE_GYR`.
pub const BD_L_REF: f64 = 1e-4;

pub const BD_L_MASS_EXP: f64 = 2.64;

pub const BD_L_TIME_EXP: f64 = 1.3;

/// Young brown dwarfs stay at the brightness of this age.
pub const BD_AGE_FLOOR_GYR: f64 = 0.05;

pub const BD_DEFAULT_AGE_GYR: f64 = 1.0;

/// Extra radius (fraction) of a newborn brown dwarf, and its contraction time.
pub const BD_R_YOUNG_EXCESS: f64 = 0.5;

pub const BD_R_CONTRACT_GYR: f64 = 0.3;

/// Age of the universe in Gyr. No star of a random system is older than this,
/// however long its total lifetime is (a 0.5 M☉ star lives ~56 Gyr).
pub const AGE_UNIVERSE_GYR: f64 = 13.8;

// Mass transfer in binaries (Roche-lobe overflow).

/// Transfer rate = coeff · M_donor / t_dyn · x³, with x = (R - R_lobe) / R.
pub const MT_RATE_COEFF: f64 = 10.0;

/// A donor loses at most this fraction of its mass in one step.
pub const MT_MAX_FRAC_PER_STEP: f64 = 0.02;

/// `G M☉² / (R☉ L☉)` in years: the Kelvin–Helmholtz time of the Sun. A
/// donor cannot give up mass faster than `M / τ_KH` for long: its envelope
/// would fall out of thermal equilibrium (the rapid phase of Algol transfer
/// runs at about this rate).
pub const KH_TIME_SUN_YR: f64 = 3.14e7;

/// Electron-scattering Eddington accretion rate per solar mass at an
/// efficiency of 1, in M☉/yr: `4πG M☉ / (κ c)` with κ = 0.34 cm²/g. Divide
/// by the accretor's radiative efficiency η.
pub const EDDINGTON_MDOT_PER_MSUN: f64 = 2.59e-9;

/// Speed of the stellar-evolution clock relative to real time, never below 1.
/// The slow processes the stars and their disks drive (Roche-lobe transfer,
/// gas-disk migration) run on this clock, so an aging multiplier compresses
/// them together with the evolution that drives them, and the app's default
/// 1× is real time.
pub fn clock_speedup(b: &Bodies) -> f64 {
    let real = time_unit_s() / SECONDS_PER_GYR;
    let f = b.evolution_rate / real;
    if f > 1.0 { f } else { 1.0 }
}

/// A star can only overflow if a companion is within this many stellar radii.
pub const MT_NEAR_RADII: f64 = 25.0;

// ---- Realistic initial conditions -----------------------------------------

pub const MAX_PLANETS: usize = 15;

/// Kroupa (2001) IMF: lower endpoint, the two-piece break, and the top of the
/// sampled range, in solar masses. `spawn::sample_imf_mass` derives both
/// pieces *and* the low-mass branch weight from these three, so the weight can
/// never drift from the mass range (it was hard-coded at 0.76 while the
/// integral over [0.08, 50] gives 0.614, which biased every draw toward
/// low-mass stars).
const IMF_M_LO_SUN: f64 = 0.08;
const IMF_M_BREAK_SUN: f64 = 0.50;
const IMF_M_HI_SUN: f64 = 50.0;

/// Fraction of main-sequence stars that host a compact chain of planets.
const P_COMPACT_CHAIN: f64 = 0.40;

/// Fraction of giant-planet hosts whose giants form tightly packed and are
/// dynamically unstable (2–4 giants within ~2–3.5 mutual Hill radii). The
/// N-body integrator then scatters, ejects or merges them: a "young unstable
/// system". The other hosts keep the stable 1.5–2.2 period spacing.
///
/// Only young hosts take this branch (`EARLY_MAX_AGE_GYR`): the early-evolution
/// relaxation that removes the packing only runs on systems that young, so an
/// old host spawned packed would keep an initial condition that no relaxed
/// field system can have.
const P_UNSTABLE_GIANTS: f64 = 0.20;

/// Probability of keeping a compact chain together with a packed multi-giant
/// system. The channels are otherwise independent, but no observed system
/// combines a Kepler chain with a young, unstable packed-giant configuration;
/// the joint prior keeps only a quarter of that overlap. Drawn from a private
/// stream keyed on the frame, so no main-spawn draw moves.
const P_KEEP_CHAIN_MULTI_GIANT: f64 = 0.25;

/// Fraction of old giant hosts that get a torque-only formation-history pass.
/// Old systems have no gas left (`disk_level` is zero), so the live
/// early-evolution migration never runs on them; this pass applies the same
/// torque for a short burst before the belts are cut, moving a giant inward by
/// 10–30 % without an N-body integration. Young hosts are skipped: they get
/// the real early-evolution pass instead.
pub const P_MIGRATION_HISTORY: f64 = 0.6;

/// Fraction of old giant hosts whose giants get a scattering end-state after
/// the migration-history pass: a Rayleigh kick in eccentricity and inclination
/// (e ≤ 0.8, i ≤ 40°) that preserves the semi-major axes and every moon's
/// relative orbit, applied only when the resulting layout is still
/// Hill-stable and no two giant orbits cross. Scattering is what makes the
/// observed old giant population eccentric; the pass is an end-state proxy,
/// not an N-body integration, and draws from the same private history stream.
pub const P_SCATTER_HISTORY: f64 = 0.25;

/// Effective time (simulation units) of the history pass. The pass shrinks
/// each giant's orbit by `T / τ_a`, clamped to 10–30 %, using the same
/// migration-time law as the live disk; it is an orbit-averaged torque, not a
/// fixed-phase kick and not an N-body integration.
pub const MIGRATION_HISTORY_TIME: f64 = 20.0;

/// Fraction of hot-Jupiter hosts with a distant giant companion. Roughly half
/// of hot Jupiters have a massive outer companion (Knutson et al. 2014); the
/// companion itself may be a star or brown dwarf, and this places the
/// planet-mass subset of them, beyond 1 AU so the inner orbit is untouched.
const P_HJ_COMPANION: f64 = 0.50;

/// Fraction of main-sequence hosts with a hot or warm Neptune (5–20 M⊕ at
/// 0.04–0.15 AU) and no compact chain or hot Jupiter. Close Neptunes are a
/// distinct architecture occurring around a couple of percent of stars, with
/// the P < 4 d desert left empty (Bean et al. 2021).
const P_HOT_NEPTUNE: f64 = 0.02;

/// Fraction of main-sequence hosts with an ultra-short-period planet
/// (P = 0.2–1 d, 0.5–3 M⊕). Kepler finds ~0.5–0.7 % of FGK stars hosting one
/// (Sanchis-Ojeda et al. 2014; Winn et al. 2018); USPs are suppressed around
/// hot-Jupiter hosts and are not drawn in circumbinary frames. Drawn from a
/// private stream keyed on the frame, so it adds no draw to the spawner's
/// shared sequence.
const P_USP: f64 = 0.007;

/// Mutual-inclination spread (Rayleigh σ, degrees) of a five-planet system.
/// Spreads fall with the number of planets (Zhu et al. 2018; He, Ford &
/// Ragozzine 2020): `σ_i(k) = INC_SIGMA_K5_DEG · (k/5)^INC_SIGMA_SLOPE`,
/// clamped to `INC_SIGMA_RANGE_DEG`, times a per-system factor of 0.5–2.
/// Kepler multis sit at ~1–2° (Fabrycky et al. 2014); two-planet systems are
/// several degrees hotter.
pub const INC_SIGMA_K5_DEG: f64 = 1.5;
/// Power-law slope of the mutual-inclination spread in the planet count.
pub const INC_SIGMA_SLOPE: f64 = -1.5;
/// Clamp on the mutual-inclination spread, degrees.
pub const INC_SIGMA_RANGE_DEG: (f64, f64) = (0.8, 6.0);

/// Rayleigh σ of compact-chain eccentricities in a three-planet system.
/// Kepler multis are nearly circular, mean e ~0.04–0.08 (Xie et al. 2016;
/// Van Eylen et al. 2019; Mills et al. 2019), and the spread falls with the
/// number of planets (Zhu et al. 2018; He et al. 2020):
/// `σ_e(k) = CHAIN_E_SIGMA_K3 · (3/k)`, clamped to `CHAIN_E_SIGMA_RANGE`.
pub const CHAIN_E_SIGMA_K3: f64 = 0.05;
/// Clamp on the compact-chain eccentricity spread.
pub const CHAIN_E_SIGMA_RANGE: (f64, f64) = (0.02, 0.10);

/// Effective temperature (K) of the Kraft break. Hotter stars have thin
/// convective envelopes, weak tidal realignment, and a broad obliquity
/// distribution for hot-Jupiter hosts (Winn et al. 2010; Albrecht et al. 2012).
pub const KRAFT_BREAK_TEFF_K: f64 = 6250.0;

/// Fraction of stars whose birth cluster brought another star within
/// `FLYBY_Q_MAX_AU`. Typical closest approaches in the clusters most stars form
/// in are several hundred to ~1000 AU (Adams 2010); with gravitational
/// focusing the encounter rate grows ∝ q, so q is uniform below the cap and
/// ~3 % of stars had one inside 100 AU.
pub const P_BIRTH_FLYBY: f64 = 0.30;
/// Widest birth-cluster periastron that is modelled, AU.
pub const FLYBY_Q_MAX_AU: f64 = 1000.0;
/// Closest birth-cluster periastron drawn, AU. Closer passes are rarer than
/// the uniform law gives (they also capture or disrupt the disc outright).
pub const FLYBY_Q_MIN_AU: f64 = 50.0;
/// Eccentricity a flyby leaves at the truncation radius; inside it falls as
/// `(a / r_t)^(5/2)` (Heggie & Rasio 1996; Kobayashi & Ida 2001).
pub const FLYBY_E_AT_TRUNC: f64 = 0.3;

/// Chance that a binary has a third star in a hierarchical orbit. About 70 %
/// of these fit the stability limit, so ~10 % of Sun-like stars end up in a
/// triple or higher multiple (Raghavan 2010, Tokovinin 2014).
const P_TRIPLE_GIVEN_BINARY: f64 = 0.30;

/// Chance that a triple has a fourth star (a 3+1 quadruple).
const P_QUAD_GIVEN_TRIPLE: f64 = 0.20;

/// Outermost allowed semi-major axis of a hierarchical star, AU.
const OUTER_A_MAX_AU: f64 = 3000.0;

/// Fewest ring tracers an outer star keeps when its budget is shared with a
/// planetary system. Matches `BELT_MIN_TRACERS`, so even a star whose frame
/// used every other body still shows a ring.
pub const OUTER_RING_MIN: usize = 3;

/// Fraction of a Kuiper-law belt mass that survives as an outer star's cold
/// debris ring. A hierarchical companion's disc is truncated by the inner
/// system, so it keeps only a modest share of the `belt_mass_earth_outer`
/// value; the ring's tracers are a display sample of that measured mass.
pub const OUTER_RING_MASS_FRAC: f64 = 0.2;

pub const GIANT_FRACTION: f64 = 0.40;

pub const ROCKY_A_MIN: f64 = 0.4;

pub const ROCKY_A_MAX: f64 = 2.5;

pub const GIANT_A_MIN: f64 = 4.0;

pub const GIANT_A_MAX: f64 = 15.0;

pub const ASTEROID_A_MIN: f64 = 2.0;

pub const ASTEROID_A_SPAN: f64 = 1.3;

pub const KUIPER_A_MIN: f64 = 20.0;

pub const KUIPER_A_SPAN: f64 = 20.0;

pub const ROCKY_SPACING_LO: f64 = 1.35;

pub const ROCKY_SPACING_HI: f64 = 1.60;

pub const GIANT_SPACING_LO: f64 = 1.50;

pub const GIANT_SPACING_HI: f64 = 2.00;

pub const PLANET_JITTER: f64 = 0.10;

pub const ECC_ROCKY: f64 = 0.04;

pub const ECC_GIANT: f64 = 0.07;

pub const ECC_ASTEROID: f64 = 0.15;

pub const ECC_KUIPER: f64 = 0.12;

pub const MASS_PLAW_ROCKY: f64 = 1.5;

pub const MASS_PLAW_GIANT: f64 = 1.2;

pub const MASS_PLAW_ASTEROID: f64 = 11.0 / 6.0;

pub const MASS_PLAW_KUIPER: f64 = 11.0 / 6.0;

pub const MASS_ROCKY_MIN: f64 = 0.1;

pub const MASS_ROCKY_MAX: f64 = 5.0;

pub const MASS_GIANT_MIN: f64 = 50.0;

pub const MASS_GIANT_MAX: f64 = 3000.0; // about 9.4 Jupiter masses, below BD_M_MIN

pub const MASS_ASTEROID_MIN: f64 = 1e-10;

pub const MASS_ASTEROID_MAX: f64 = 1e-3;

pub const MASS_KUIPER_MIN: f64 = 1e-11;

pub const MASS_KUIPER_MAX: f64 = 0.013;

// ---- Binary stars ---------------------------------------------------------

/// Binary period distribution (Raghavan et al. 2010): log-normal in log10(days).
pub const BIN_LOGP_MEAN: f64 = 5.03;

pub const BIN_LOGP_SIGMA: f64 = 2.28;

/// Shortest binary period generated, in days. Below about 2 d the block time
/// steps (`MAX_RUNG` halvings) can no longer resolve the orbit.
pub const BIN_P_MIN_D: f64 = 3.0;

/// Widest binary generated. Keeps both stars (and S-type planets around the
/// companion) well inside `CULL_DIST`.
pub const BIN_A_MAX_AU: f64 = 300.0;

/// Binaries tighter than this period are tidally circularised (e = 0).
pub const BIN_CIRC_P_D: f64 = 7.0;

/// Periastron must clear this many summed stellar radii.
pub const BIN_PERI_CLEAR: f64 = 2.0;

/// Systems with fewer bodies than this stay single.
pub const BIN_MIN_BODIES: usize = 6;

/// Fraction of single FGK main-sequence stars with a wide brown-dwarf
/// companion (10–300 AU, outside the 5-AU brown-dwarf desert). RV and imaging
/// surveys find roughly 1 % of FGK stars hosting one (Grether & Lineweaver
/// 2006; Grieves et al. 2021); M dwarfs are about five times rarer, and the
/// channel is not drawn for primaries above 2 M☉. Drawn on a private stream
/// keyed on the seed, so the main spawn sequence is untouched.
const P_BD_COMPANION: f64 = 0.01;

/// S-type planets stay inside this fraction of the Holman–Wiegert limit,
/// P-type planets outside this multiple of it.
pub const HW_MARGIN_S: f64 = 0.7;

pub const HW_MARGIN_P: f64 = 1.25;

/// Below / above these separations the architecture is P-type / S-type; in
/// between the probability falls linearly in log(a).
pub const BIN_P_TYPE_BELOW_AU: f64 = 0.3;

pub const BIN_S_TYPE_ABOVE_AU: f64 = 20.0;

/// A body farther than this many binary separations from the barycentre is
/// treated as orbiting the pair as a whole.
pub const CIRCUMBINARY_FACTOR: f64 = 3.0;

/// Occurrence suppression for one component of an S-type pair at zero
/// separation (the close-pair floor). `s_type_occurrence_scale` ramps it to
/// 1 by ~100 AU; the old `(a/200).clamp(0.1, 1.0)` suppressed a 20 AU pair by
/// 10×, which the binary-planet surveys do not support.
pub const BIN_OCC_S: f64 = 0.5;

pub const BIN_OCC_P: f64 = 0.6;

/// Disc–orbit alignment in a binary, as a function of the pair's separation.
///
/// ALMA surveys of protoplanetary discs in binaries find that close pairs keep
/// their discs aligned with the binary orbit, intermediate separations show a
/// broad spread, and the widest pairs are essentially randomly oriented. The
/// two S-type components draw their disc tilts independently from this law, so
/// their planetary systems need not be coplanar with each other or with the
/// pair. A circumbinary (P-type) disc stays in the pair's plane — it formed
/// there.
pub const DISC_SIGMA_CLOSE_DEG: f64 = 6.0;

pub const DISC_SIGMA_MID_DEG: f64 = 15.0;

/// Below this separation the discs follow the close-pair Rayleigh scale; below
/// `DISC_TILT_ISOTROPIC_AU` the intermediate one.
pub const DISC_TILT_MID_AU: f64 = 20.0;

/// Above this separation the two discs are drawn isotropically.
pub const DISC_TILT_ISOTROPIC_AU: f64 = 100.0;

/// Probability that a close binary (separation below `BIN_P_TYPE_BELOW_AU`)
/// hosts a circumbinary planet at all, before the ramp to zero for wide pairs.
/// Kepler finds circumbinary planets around a few to ~20 % of the tightest
/// eclipsing binaries (Zorotovic & Schreiber 2023), not around all of them.
const CBP_OCC_MAX: f64 = 0.20;

// ---- Culling ---------------------------------------------------------------

/// Distance (Gm) at which ordinary escaped bodies are removed. Rogues are
/// exempt and continue out to `HARD_CULL_DIST`.
pub const CULL_DIST: f64 = 100_000.0;

/// Absolute maximum distance (Gm): even rogues and interstellar objects are
/// removed here.
pub const HARD_CULL_DIST: f64 = 1_000_000.0;

/// Hard cap on the number of bodies.
///
/// `Bodies::push` does not enforce this itself — every caller that can add
/// bodies does (`collisions::room`, the interstellar/rogue spawns, the
/// UI's body-count clamp, and `save::check_body_count` on load). Anything
/// that grows a `Bodies` without checking is a bug.
pub const MAX_BODIES: usize = 256_000;

// ---- Collisions & debris ---------------------------------------------------

/// Approach speed (as a fraction of escape velocity) below which two bodies
/// merge rather than produce debris.
pub const MERGE_VEL_RATIO: f64 = 0.9;

/// Fractional impact-parameter weight used to blend impact angles in mergers.
pub const MERGE_B_WEIGHT: f64 = 0.5;

/// Fraction of the smaller body's mass thrown off as debris in a head-on
/// impact.
pub const DEBRIS_MAX_FRAC_HEADON: f64 = 0.6;

/// Impact parameter above which an impact is a hit-and-run grazing pass.
pub const HIT_RUN_B: f64 = 0.8;

/// Minimum approach speed (as a fraction of escape velocity) for hit-and-run.
pub const HIT_RUN_VEL_RATIO: f64 = 1.2;

/// Mass fraction lost on a hit-and-run.
pub const HIT_RUN_LOSS: f64 = 0.25;

/// Coefficient of restitution for a hit-and-run bounce.
pub const HIT_RUN_RESTITUTION: f64 = 0.5;

/// Impact energy (in `Q/Q*_D`) above which a grazing encounter disrupts
/// instead of hit-and-running. The hit-and-run regime is a wedge in
/// `(impact parameter, energy)`; this is its upper energy bound.
pub const X_HIT_RUN_MAX: f64 = 0.4;

/// Fractional width of the accretion→erosion transition, as a fraction of the
/// merge velocity boundary. The resolved ejecta ramps from zero over this band
/// instead of jumping at a hard speed threshold.
pub const MERGE_BLEND: f64 = 0.10;

/// Reference normal speed (in escape-speed units) at which the restitution
/// falls to half its low-speed value. Porous/rubble bodies damp quickly;
/// planets keep some elasticity out to a few tenths of `v_esc`.
pub const RESTITUTION_V_REF: f64 = 0.35;

/// Leinhardt & Stewart (2012) catastrophic-disruption scale factor for stars.
pub const LS_C_STAR: f64 = 1.9;

/// Leinhardt & Stewart (2012) velocity-coupling parameter `μ̄`. It sets the
/// exponent `2/(3μ̄) − 1` (about 0.80) of the mass-ratio factor in `Q*_RD`.
/// Check the value against the paper for the regime that you model.
pub const LS_MU_BAR: f64 = 0.37;

/// Strength-regime reference specific disruption energy at a 1 km target
/// radius, in J/kg. Values are order-of-magnitude material estimates; the
/// gravity term dominates once the target is large enough.
pub const Q_STRENGTH_CARBON_JKG: f64 = 2.0e4;
pub const Q_STRENGTH_STONY_JKG: f64 = 1.0e5;
pub const Q_STRENGTH_METAL_JKG: f64 = 5.0e5;
pub const Q_STRENGTH_BASALT_JKG: f64 = 1.5e5;
pub const Q_STRENGTH_ICE_JKG: f64 = 2.0e4;
pub const Q_STRENGTH_ROCKY_JKG: f64 = 1.0e5;

/// Strength falls as `r^-0.5` from the 1 km reference: small bodies are
/// stronger per unit mass, while the gravity regime takes over for planets.
pub const Q_STRENGTH_SIZE_EXP: f64 = 0.5;

/// Fraction of the strength removed at full porosity.
pub const STRENGTH_POROSITY_LOSS: f64 = 0.7;

/// Smallest resolved fragment mass floor, relative to the smaller collider.
/// The absolute cap is still `DEBRIS_MIN_MASS`; this lets small belt bodies
/// fragment without pretending a 1 km asteroid can only merge.
pub const DEBRIS_MIN_MASS_REL: f64 = 0.05;

/// Hard numerical floor for a resolved fragment, in Earth masses.
pub const DEBRIS_MIN_MASS_FLOOR: f64 = 1e-12;

/// Smallest impactor mass (M⊕) that counts as the Moon-forming collision for
/// the `Proto-Earth` → `Earth` rename. The scenario's Theia is 0.1 M⊕; a stray
/// asteroid or a rubble clump must not turn a proto-Earth named founder into
/// Earth before the giant impact arrives. The rename itself lives in
/// `collisions::promote_founder_name`.
pub const PROTO_EARTH_IMPACT_MIN: f64 = 0.01;

/// Cumulative **size**-distribution slope of the fragment population.
///
/// `collisions::frag_masses` samples `m ∝ (1 − u·(1 − 1/hi))^(−1/β)` with
/// `β = FRAG_SLOPE/3`: β is the cumulative *mass* exponent, and since `m ∝ D³`
/// the cumulative *size* exponent is `3β = FRAG_SLOPE`. 2.85 is the classical
/// collisional-cascade value (Dohnanyi 1969 gives 2.5; observed families span
/// 2.5–3), which is why the sampler divides by 3 rather than using the
/// constant directly.
pub const FRAG_SLOPE: f64 = 2.85;

/// Dynamic range (largest / smallest fragment mass) produced by one collision.
pub const FRAG_DYN_RANGE: f64 = 100.0;

/// Baseline fragment count, and the scaling of that count with impact energy.
pub const FRAG_COUNT_BASE: f64 = 3.0;

pub const FRAG_COUNT_SCALE: f64 = 6.0;

pub const FRAG_COUNT_EXP: f64 = 0.5;

/// Extra fragment count multiplier when the impact feeds a disk.
pub const FRAG_COUNT_DISK_GAIN: f64 = 1.5;

/// Hard cap on fragments produced by one collision.
pub const FRAG_COUNT_MAX: usize = 64;

/// Fraction of a disrupted body's mass that goes into the coalescence disk.
pub const DISK_MASS_FRAC: f64 = 0.3;

/// Disk-mass share of the impactor for a planet-scale giant impact: the
/// canonical 45 deg, ~1 v_esc Earth-Theia impact makes 2-3 M_Moon (Canup 2004).
pub const DISK_MASS_FRAC_PLANET: f64 = 0.35;
pub const DISK_PLANET_HOST_MIN: f64 = 0.3;
/// Mass of one resolved disk fragment. The Moon is assembled by the disk's own
/// coagulation (plus unresolved pebble accretion), not placed as an embryo, so
/// the disk is resolved finely enough that the largest initial fragment is only
/// a modest seed rather than most of the Moon.
pub const DISK_FRAGMENT_MASS: f64 = 5e-5;

/// Physical clump mass the resolved disk tracers represent. The production
/// fragment mass is at this scale; finer tracers are sub-clump samples and
/// must keep the clump collision and drag radii, not their own. See
/// `collisions::collision_radius` and `disk_drag`.
pub const MOON_CLUMP_MASS: f64 = 5e-5;

/// Radius of a [`MOON_CLUMP_MASS`] clump at the mantle density.
pub(super) fn moon_clump_radius() -> f64 {
    static R: OnceLock<f64> = OnceLock::new();
    *R.get_or_init(|| radius_from_density(MOON_CLUMP_MASS, MANTLE_DENSITY_GCC))
}
/// Cap on the number of resolved disk fragments per host is
/// `FRAG_COUNT_MAX_PLANET`; the disk is always resolved from the impact's own
/// mass and the free slot budget (`collisions::room`), never gated on the
/// total population.
pub const DISK_FRAGMENT_MIN_COUNT: usize = 240;
/// Per-event cap on planet-scale disk fragments. Sized so a canonical 2 M_Moon
/// disk is resolved into several hundred bodies (still inside the O(n²)
/// collision broad phase, `BH_THRESHOLD` is 600).
pub const FRAG_COUNT_MAX_PLANET: usize = 512;

/// Test-only overrides for [`DISK_FRAGMENT_MASS`] and
/// [`FRAG_COUNT_MAX_PLANET`] (0 = use the constant). The Moon calibration
/// harness sets them through `tests::shared::DiskResolution` for its
/// fragment-resolution study; production never writes them.
pub(crate) static DISK_FRAGMENT_MASS_OVERRIDE: AtomicU64 = AtomicU64::new(0);
pub(crate) static FRAG_COUNT_MAX_PLANET_OVERRIDE: AtomicU64 = AtomicU64::new(0);

/// Resolved-disk fragment mass, honouring the test-only override.
#[inline]
pub(crate) fn disk_fragment_mass() -> f64 {
    let bits = DISK_FRAGMENT_MASS_OVERRIDE.load(AtomicOrdering::Relaxed);
    if bits == 0 {
        DISK_FRAGMENT_MASS
    } else {
        f64::from_bits(bits)
    }
}

/// Per-event planet-fragment cap, honouring the test-only override.
#[inline]
pub(crate) fn frag_count_max_planet() -> usize {
    let n = FRAG_COUNT_MAX_PLANET_OVERRIDE.load(AtomicOrdering::Relaxed);
    if n == 0 {
        FRAG_COUNT_MAX_PLANET
    } else {
        n as usize
    }
}
/// Minimum post-impact disk-accretion window before the live Moon completion:
/// the staged `MoonDiskTiming::PHYSICAL` accretion budget (8 000 steps ≈ 2.3 yr).
/// The resolved fragments stay visible and evolve for this window; completing
/// at the isolation mass alone fires in the impact step and erases the disk
/// almost instantly.
pub const DISK_ACCRETION_WINDOW: f64 = 8_000.0 * DT;

/// Base lifetime anchor of a circumplanetary impact-disk gas, in years. The
/// actual lifetime scales with the disk mass and post-shock vapour fraction
/// through `disk_gas_years`. The anchor is the short end of the published
/// range: Charnoz & Michaut (2015, Icarus 260, 440) condense the protolunar
/// vapour in ~10 yr, while Salmon & Canup (2012, ApJ 760, 83) and Pahlevan &
/// Stevenson (2007, EPSL 262, 438) give ~10^2 yr (up to 10^3 yr) for the
/// vapour to cool or deplete. The gas drives the disk drag and the pebble
/// headwind, and `Bodies::disk_gas_until` is the deadline it sets.
pub const DISK_GAS_YEARS: f64 = 10.0;
pub const DISK_GAS_MIN_MASS: f64 = 0.005;
/// Gravitational-mass scale for pebble-fluid tracers.
pub const RUBBLE_GRAV_FRAC: f64 = 1e-3;

/// Innermost and outermost disk orbital radii, in host radii, and the surface
/// density slope Σ ∝ r^-n. The canonical protolunar disk is strongly
/// inner-concentrated (n ~ 2-3); the live and staged disks draw mass-weighted
/// radii from this profile by inverse CDF. The **resolved live** fragments stop
/// at 6 R⊕: beyond that only a few weakly bound perturbers remain, and their
/// close encounters eject the growing Moon (measured at 5.7 and 5.1 R⊕). The
/// staged tracer disk keeps the 8 R⊕ tail — those are unresolved dust, not
/// scattering oligarchs.
pub const DISK_R_MIN: f64 = 3.2;
pub const DISK_R_MAX: f64 = 6.0;
pub const DISK_SIGMA_SLOPE: f64 = 2.5;

/// A Moon nucleus must be on a disk-like orbit about its host: a bound,
/// low-eccentricity body inside the disk's neighbourhood. The impact also
/// leaves bound *ejecta* (e up to ~0.9, out to tens of R⊕) with the same
/// `ImpactDebris` origin; those are not disk material and must not be grown
/// into the Moon.
pub const MOON_DISK_MAX_ECC: f64 = 0.30;
pub const MOON_DISK_MAX_A_RE: f64 = 8.0;
pub const MOON_DISK_MIN_A_RE: f64 = 1.5;

/// Draw a disk radius from Σ(r) ∝ r^-n between `r_in` and `r_out`, by inverse
/// CDF of the enclosed mass `M(<r) ∝ r^(2-n)`. Exactly one random draw, so
/// existing call sites keep their draw ordering.
pub(super) fn sample_disk_radius(rng: &mut rng::XorShift, r_in: f64, r_out: f64, n: f64) -> f64 {
    let u = rng.next_f64();
    let a = 2.0 - n;
    if a.abs() < 1e-9 {
        // Σ ∝ r^-2: the enclosed mass is logarithmic.
        r_in * (r_out / r_in).powf(u)
    } else {
        ((1.0 - u) * r_in.powf(a) + u * r_out.powf(a)).powf(1.0 / a)
    }
}

/// Threshold below which a body counts as "small" for the mass-radius law.
pub const SMALL_BODY_M: f64 = 0.1;

/// Upper end of the rocky regime in `radius_earth`, in Earth masses. Above
/// it the Neptunian/gas-giant branch takes over.
pub const ROCKY_R_M_MAX: f64 = 2.04;

/// Jupiter radius in Earth radii (69 911 / 6 371).
pub const JUPITER_R_EARTH: f64 = 10.97;

/// Cold gas-giant mass–radius anchors: `(M⊕, R⊕)`.
///
/// A cold giant's radius saturates near 1 R♃ between roughly 1 and 10 M♃
/// (Fortney et al. 2007) and turns over slowly above that, which no single
/// power law reproduces — hence a table. The anchors are the measured
/// volumetric mean radii (Neptune 17.1 M⊕ / 3.88 R⊕, Saturn 95.2 / 9.14,
/// Jupiter 318 / 10.97) plus
/// the model turnover points 1 000 / 11.4 and 3 180 / 11.2. The first anchor
/// continues the rocky law at `ROCKY_R_M_MAX`, so the mass–radius law stays
/// continuous (and monotone) across the join.
pub const GIANT_R_TABLE: [(f64, f64); 6] = [
    (ROCKY_R_M_MAX, 1.221), // (2.04)^0.279 — rocky branch endpoint
    (17.1, 3.88),           // Neptune
    (95.2, 9.14),           // Saturn, 58 232 km mean (not 60 268 equatorial)
    (318.0, 10.97),         // Jupiter
    (1000.0, 11.4),         // ~3 M♃ turnover
    (3180.0, 11.2),         // ~10 M♃
];

/// Spread of debris kick velocities, relative to escape velocity.
pub const DEBRIS_VEL_RANGE: f64 = 2.5;

/// Maximum fraction of the parent's mass that can end up as debris.
pub const DEBRIS_MAX_FRAC: f64 = 0.95;

/// Smallest mass (M⊕) that a debris fragment will carry.
pub const DEBRIS_MIN_MASS: f64 = 0.002;

/// Debris count: DEBRIS_COUNT_BASE + DEBRIS_COUNT_SPAN · (impact-energy ^ 0.5).
pub const DEBRIS_COUNT_BASE: f64 = 3.0;

pub const DEBRIS_COUNT_SPAN: f64 = 7.0;

pub const DEBRIS_POWER_LAW: f64 = 1.5;

/// Minimum mass weight when drawing fragment masses from the power law.
pub const DEBRIS_WEIGHT_MIN: f64 = 0.3;

/// Kick velocity floor and spread, relative to escape velocity.
pub const DEBRIS_KICK_MIN: f64 = 0.3;

pub const DEBRIS_KICK_SPAN: f64 = 0.7;

/// Random scatter in debris ejection angle, in radians.
pub const DEBRIS_ANGLE_JIT: f64 = 0.4;

/// Angular gap (fraction of 2π) between adjacent debris fragments.
pub const DEBRIS_GAP_FRAC: f64 = 0.1;

/// Time (simulation units) a newborn fragment is immune to further *swept*
/// collisions. An immune body that is already overlapping another is in real
/// contact and is still resolved: without that, a newborn disk fragment can
/// pass through a planet's softened core, be slingshot to an unphysical speed,
/// and later cancel the planet's orbital velocity when it merges.
/// Resolved planet-scale pairs are not immune: the contact-time resolution
/// leaves them separating, and `collide` ignores a separating overlap. Rubble
/// bounces use the shorter `RUBBLE_BOUNCE_IMMUNITY`.
pub const IMMUNITY_TIME: f64 = 0.4;

// Rubble coalescence: debris-rubble bodies (small, `is_rubble` origin) merge
// when their relative speed is below `RUBBLE_COALESCE_VRATIO` × escape; they
// bounce elastically below `RUBBLE_BOUNCE_VRATIO` × escape and merge into a
// real body once their combined mass exceeds `RUBBLE_PROMOTE_MASS`.

pub const RUBBLE_COALESCE_VRATIO: f64 = 1.0;

pub const RUBBLE_BOUNCE_VRATIO: f64 = 3.0;

pub const RUBBLE_BOUNCE_E: f64 = 0.35;

/// Gas-phase sticking. Inside a live circumplanetary gas disk, a rubble–rubble
/// contact whose relative speed is below this fraction of the **local
/// Keplerian speed** sticks with probability [`RUBBLE_STICK_PROB`] instead of
/// bouncing. The mutual-escape test alone is wrong for a gas disk: a 300 km
/// tracer represents an unresolved pebble/clump population, and the mutual
/// escape of two such tracers is far below the disk's orbital shear, so every
/// contact would bounce and nothing could ever assemble. The threshold is a
/// fraction of `v_k` (a shear-scale speed), with the resolved bodies' own
/// escape-speed merge retained as the low-speed limit.
pub const RUBBLE_STICK_VK_FRAC: f64 = 0.30;

/// Probability that a gas-phase rubble contact below the sticking threshold
/// merges. Sticking is not perfectly efficient; a bounce is cooled by the gas
/// and retried rather than destroying the clump.
pub const RUBBLE_STICK_PROB: f64 = 0.9;

/// A rubble-pile bounce re-arms the pair after this many time units. This is a
/// sub-grid regularisation for a resolved disk, not a planet-scale immunity:
/// a rubble pair that bounces is left at contact by the contact-time
/// resolution, but the disk's orbital shear brings it back within a fraction
/// of an orbit, and resolving every such re-contact turns the disk into a
/// perfectly inelastic sink. Planet-scale collisions carry no immunity.
pub const RUBBLE_BOUNCE_IMMUNITY: f64 = 0.05;

pub const RUBBLE_PROMOTE_MASS: f64 = 0.05;

/// Fraction of a debris body's Hill radius within which capture can occur.
pub const DEBRIS_CAPTURE_HILL_FRAC: f64 = 0.3;

/// Capture search runs for this many steps before giving up.
pub const DEBRIS_CAPTURE_STEPS: u32 = 200;

/// Gas-phase capture is deliberately more permissive: a gas-rich protolunar
/// disk has to coagulate its clumps within its ~10–100 yr lifetime, and the
/// drag keeps their relative velocities low. The cold (post-gas) rules stay
/// strict so a passive debris field cannot chain-merge on a flyby.
pub const DEBRIS_CAPTURE_STEPS_GAS: u32 = 50;
pub const DEBRIS_CAPTURE_HILL_FRAC_GAS: f64 = 0.45;
pub const DEBRIS_CAPTURE_VEL_RATIO_GAS: f64 = 1.0;

/// Capture succeeds below this fraction of the Hill velocity.
pub const DEBRIS_CAPTURE_VEL_RATIO: f64 = 0.5;

/// Maximum mass of a rubble body that is lost to its host inside the Roche
/// limit. A small clump cannot survive there (the fluid Roche limit is inside
/// the rigid one), so it rains onto the planet; a lunar-size solid body is
/// exempt, because it can survive a temporary dip inside the fluid limit and
/// removing it would destroy the Moon mid-assembly.
pub const ROCHE_INFALL_MAX_MASS: f64 = 1e-3;

/// Maximum mass a coalescing debris clump can reach before promotion.
pub const DEBRIS_COALESCE_MAX_MASS: f64 = 0.05;

/// Neighbour search radius, in debris radii.
pub const DEBRIS_SEARCH_RADII: f64 = 30.0;

// ---- Tidal disruption ------------------------------------------------------

/// Below this mass, bodies are not tidally disrupted (they hit or bounce).
pub const TIDAL_MIN_MASS: f64 = 0.05;

/// Body density must exceed the host's by this factor before Roche applies.
pub const TIDAL_MASS_RATIO: f64 = 20.0;

/// Mass threshold for "giant" classification.
pub const GIANT_MASS: f64 = 50.0;

/// Minimum mass for an ejected body to be promoted to a rogue planet
/// (rather than culled at `CULL_DIST` like escaped debris). Equal to
/// `GIANT_MASS` — microlensing surveys detect free-floating planets in the
/// gas-giant mass range, not smaller.
pub const ROGUE_MIN_MASS: f64 = GIANT_MASS;

/// Radial velocity kick of a fragment relative to the disruption point.
pub const DISRUPT_KICK: f64 = 0.2;

/// Fragment separation (in parent radii) along the disruption stream.
pub const DISRUPT_STEP: f64 = 2.6;

/// Random positional jitter of a fragment, in parent radii.
pub const DISRUPT_JITTER: f64 = 0.5;

/// Fragment count: DISRUPT_FRAG_BASE + DISRUPT_FRAG_LOG · log10(M_parent / M_min).
pub const DISRUPT_FRAG_BASE: f64 = 4.0;

pub const DISRUPT_FRAG_LOG: f64 = 2.0;

// ---- Roche limits ----------------------------------------------------------
//
// A rigid body disrupts at ROCHE_RIGID · R_host; a fluid body at
// ROCHE_FLUID · R_host. The fluid case depends on the density ratio; the
// rigid case is density-independent.

pub const ROCHE_RIGID: f64 = 1.26;

pub const ROCHE_FLUID: f64 = 2.44;

pub const ROCHE_RHO_FLUID: f64 = 1.5;

pub const ROCHE_RHO_RIGID: f64 = 4.0;

/// Earth's bulk density in g/cm³, used as the fallback for non-planets and as
/// the ratio reference for `q_star_rd`.
pub const EARTH_RHO_GCC: f64 = 5.51;

/// Bulk density of a differentiated planet's silicate mantle, in g/cm³.
///
/// Giant-impact ejecta is mantle material: the impactor's core merges with the
/// target's while the disk and the Moon are iron-poor. The resolved disk and
/// its fragments therefore carry this density instead of the survivor's
/// mass-weighted bulk value (which includes both cores).
pub const MANTLE_DENSITY_GCC: f64 = 3.34;

/// Iron mass fraction of giant-impact ejecta. A Moon-like disk is ~2 % iron by
/// mass; the rest of both cores stays in the survivor. See `MANTLE_DENSITY_GCC`.
pub const DISK_IRON_FRAC: f64 = 0.02;

/// Moon-forming impacts produce debris inside this fraction of the Hill radius.
/// This is also the **classification** threshold: `find_parent` only calls a
/// body a moon when it lies within `MOON_HILL_FRAC` of its planet's Hill
/// radius.
pub const MOON_HILL_FRAC: f64 = 0.5;

/// Outermost orbit the spawner gives a moon, as a fraction of the Hill radius:
/// half the classification threshold, so the early-evolution migration (which
/// shrinks the Hill radius as the planet moves inward) cannot push a moon
/// outside `MOON_HILL_FRAC` and re-parent it to the star — where it would be
/// drawn, counted and integrated as a planet. Real regular satellites sit at
/// ≲0.05 r_Hill (Callisto), so this is still generous.
pub const MOON_SPAWN_HILL_FRAC: f64 = 0.25;

// ---- Dust ------------------------------------------------------------------
//
// Dust is a statistical field per system, tracked in `DustField` rather than
// as bodies. It does not participate in gravity, energy bookkeeping or the
// collision sweep, so it never changes body mass or momentum.

/// Dust added by a collision, as a fraction of its debris mass. Bonus
/// population: the dust is not taken from the debris, so body bookkeeping is
/// unchanged.
pub const DUST_YIELD_FRAC: f64 = 0.02;

/// Boost on the Poynting–Robertson drag speed. With β folded in, a grain
/// drifts from 1 AU in about 10 yr at 100.
pub const PR_DRAG_BOOST: f64 = 100.0;

/// When true, the demo speed-ups use their physical values: PR drag and
/// tides run with boost 1, and belt grinding is off (belt bodies still
/// collide through the collision code). Default: true.
static PHYSICAL_MODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_physical_mode(on: bool) {
    PHYSICAL_MODE.store(on, AtomicOrdering::Relaxed);
}

pub fn physical_mode() -> bool {
    PHYSICAL_MODE.load(AtomicOrdering::Relaxed)
}

/// Poynting–Robertson boost in use: 1.0 in physical mode.
pub fn pr_drag_boost() -> f64 {
    if physical_mode() { 1.0 } else { PR_DRAG_BOOST }
}

/// Tidal boost in use: 1.0 in physical mode.
pub fn tidal_boost() -> f64 {
    if physical_mode() { 1.0 } else { TIDAL_BOOST }
}

/// Belt grinding rate in use: 0.0 in physical mode.
pub fn belt_grind_per_orbit() -> f64 {
    if physical_mode() {
        0.0
    } else {
        BELT_GRIND_PER_ORBIT
    }
}

/// Initial dust mass injected per belt source body, as a fraction of the
/// body's own mass. The physical steady-state zodiacal cloud is roughly
/// belt mass × (PR-drag lifetime / collision timescale) ≈ 10⁻⁸ M⊕/M⊕;
pub const DUST_TO_BELT_MASS: f64 = 1e-7;

/// Advance the dust field every N steps (dust is slower than the bodies).
pub const DUST_STEP_INTERVAL: u64 = 2;

// ---- Comets -----------------------------------------------------------------

/// Sublimation rate coefficient: mass loss scales with stellar flux.
pub const COMET_SUBLIMATE_FLUX_COEFF: f64 = 1e-3;

/// Cap on the fraction of a comet's mass that can sublimate in one step, so
/// a comet near the star does not disappear in a single tick.
pub const COMET_MAX_FRAC_PER_STEP: f64 = 1e-4;

/// A comet below this mass (M⊕) is treated as exhausted and removed.
pub const COMET_DEAD_MASS: f64 = 1e-13;

/// Maximum comet-trail dust grains one comet may emit over its lifetime.
pub const COMET_GRAIN_CAP: usize = 5_000;

// ---- Miscellaneous ---------------------------------------------------------

/// Body count above which spatial hashing is used for the collision sweep.
pub const HASH_THRESHOLD: usize = 64;

/// Above this body count, energy bookkeeping is skipped (O(n²) exact energy).
pub const ENERGY_MAX_N: usize = 1500;

/// Maximum events retained in the ring buffer.
pub const EVENT_LOG_MAX: usize = 200;

// Mass class boundaries (Earth masses) used by naming and colour.

pub const CLASS_ROCKY_MAX: f64 = 5.0;

pub const CLASS_SE_MAX: f64 = 10.0;

pub const CLASS_ICE_MAX: f64 = 50.0;

pub const CLASS_GAS_MAX: f64 = 318.0;

// Stellar class boundaries (solar masses).

pub const CLASS_STAR_M_MAX: f64 = 0.45;

pub const CLASS_STAR_K_MAX: f64 = 0.8;

pub const CLASS_STAR_G_MAX: f64 = 1.2;

pub const CLASS_STAR_F_MAX: f64 = 1.5;

pub const CLASS_STAR_A_MAX: f64 = 2.5;

/// Boundary between B and O stars. Real O stars run from about 15 to 90 M☉;
/// the B0/O9 divide sits near 16 M☉, and everything above it is O.
pub const CLASS_STAR_B_MAX: f64 = 16.0;

// Thermal descriptor boundaries (equilibrium temperature, K) used by
// `naming::planet_thermal_class`. Ascending, so the constant named `_MAX`
// bounds the band *below* it: a world under `CLASS_THERMAL_WARM_MAX` is
// frozen, under `CLASS_THERMAL_HOT_MAX` temperate, under
// `CLASS_THERMAL_ULTRA_HOT_MAX` hot, and anything hotter is ultra-hot. The
// estimate is `climate::planet_equilibrium_temp` — Bond albedo 0.3, not a
// surface temperature — so the bands are keyed to the same number the colour
// ramp uses.

pub const CLASS_THERMAL_WARM_MAX: f64 = 250.0;

pub const CLASS_THERMAL_HOT_MAX: f64 = 900.0;

pub const CLASS_THERMAL_ULTRA_HOT_MAX: f64 = 2000.0;

/// Seconds per simulation time unit, derived from `G`, `LEN_KM` and `MASS_KG`.
pub fn time_unit_s() -> f64 {
    (G * (LEN_KM * 1000.0).powi(3) / (G_SI * MASS_KG)).sqrt()
}

/// Specific heat of rock/iron melt, J kg⁻¹ K⁻¹. A single bulk value: the
/// temperature is a diagnostic and the gas-lifetime input, not a full
/// thermodynamic state.
pub const SPECIFIC_HEAT_ROCKY: f64 = 1000.0;

/// Convert a specific energy in simulation units (Gm/TU)² to J/kg.
pub fn specific_energy_j_per_kg() -> f64 {
    let s = 1e9 / time_unit_s();
    s * s
}

/// Post-shock bulk temperature: `e_heat` (simulation energy) is shared over
/// the colliding mass `m_tot` (Earth masses) and converted with the rocky
/// specific heat. This is the temperature that sets the disk's vapour fraction
/// and hence its gas lifetime.
/// Photosphere temperature of a molten silicate body. A magma surface is
/// wrapped in silicate vapour that condenses near this temperature, so
/// however hot the shocked interior is, it radiates as a ~2300 K body (the
/// protolunar disk's photosphere is ~2000 K: Thompson & Stevenson 1988).
pub const MELT_PHOTOSPHERE_K: f64 = 2300.0;

/// Impact heat is gone once a body has cooled to this; below it `temp_k` is
/// left alone (0 stays "unknown/ambient").
pub const COOL_FLOOR_K: f64 = 300.0;

/// Radiative cooling of impact-heated planets, moons and rubble.
///
/// A lumped body of radius `R`, density `ρ` and specific heat `c_p` loses heat
/// from its surface: `dT/dt = −3 σ T_rad⁴ / (ρ c_p R)`, with `T_rad` the
/// temperature it radiates at — the photosphere (`MELT_PHOTOSPHERE_K`) while
/// it is hotter than that, then its own. A 300 km disk clump fades from 2000
/// to 1000 K in ~50 years, the Moon in ~300, Earth's magma surface in
/// centuries. The temperature is a diagnostic and a colour (the renderer
/// draws hot rock incandescent); the only dynamics it feeds is the starting
/// temperature of a later impact on the same body.
pub(super) fn radiative_cooling(b: &mut Bodies, dt: f64) {
    if !(dt > 0.0) {
        return;
    }
    const SIGMA_SB: f64 = 5.670_374e-8;
    let secs = dt * time_unit_s();
    let t_ph = MELT_PHOTOSPHERE_K;
    for i in 0..b.len() {
        let t0 = b.temp_k[i];
        if !(t0 > COOL_FLOOR_K)
            || b.dead[i]
            || !matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet)
        {
            continue;
        }
        let r_m = b.r[i] * LEN_KM * 1000.0;
        let rho = b.bulk_density[i] * 1000.0;
        if !(r_m > 0.0) || !(rho > 0.0) {
            continue;
        }
        let k = 3.0 * SIGMA_SB / (rho * SPECIFIC_HEAT_ROCKY * r_m);
        let (mut t, mut s) = (t0, secs);
        if t > t_ph {
            // Photosphere-limited: a constant loss rate down to `t_ph`.
            let rate = k * t_ph.powi(4);
            let need = (t - t_ph) / rate;
            if need >= s {
                t -= rate * s;
                s = 0.0;
            } else {
                t = t_ph;
                s -= need;
            }
        }
        if s > 0.0 {
            // Exact solution of dT/dt = −k T⁴.
            t = (t.powi(-3) + 3.0 * k * s).powf(-1.0 / 3.0);
        }
        b.temp_k[i] = t.max(COOL_FLOOR_K);
    }
}

pub(super) fn shock_temperature(e_heat: f64, m_tot: f64, t0: f64) -> f64 {
    let dt = e_heat.max(0.0) / m_tot.max(1e-30) * specific_energy_j_per_kg() / SPECIFIC_HEAT_ROCKY;
    // `t0` can already be at (or a float step above) the 20 000 K cap from a
    // previous shock, so clamp against `min(t0, cap)`: a plain
    // `clamp(t0, 20_000.0)` panics when float drift leaves t0 slightly above
    // the cap (the giant-instability scattering scenario hit it).
    let lo = t0.min(20_000.0);
    (t0 + dt).clamp(lo, 20_000.0)
}

/// Gas lifetime of a disk in years. The base is the ~10 yr protolunar-disk
/// anchor (`DISK_GAS_YEARS`); the lifetime grows with the disk mass (a bigger
/// disk holds its vapour longer) and with the vapour fraction, which is
/// estimated from the post-shock temperature (silicate vaporisation starts
/// ~1 500 K and is complete by ~4 000 K). Clamped to 5–40 yr. The 40 yr cap
/// is a model stability limit, not a physical one: the published lifetimes
/// reach 10^2–10^3 yr, but a longer gas phase keeps the headwind draining the
/// resolved disk and drags the assembled Moon into Earth (see the disk-drag
/// notes in `src/physics/AGENTS.md`).
pub(super) fn disk_gas_years(m_disk: f64, t_disk: f64) -> f64 {
    let mass = (m_disk / DISK_GAS_MIN_MASS).clamp(0.5, 2.0).sqrt();
    let vapor = ((t_disk - 1500.0) / 2500.0).clamp(0.0, 1.0);
    (DISK_GAS_YEARS * mass * (1.0 + vapor)).clamp(5.0, 40.0)
}

/// Seconds in one Julian gigayear. The UI's star-aging multiplier is turned
/// into `Bodies::evolution_rate` through this constant.
pub const SECONDS_PER_GYR: f64 = 3.15576e16;

/// Evolution rate in Gyr per simulation time unit for a star-aging multiplier.
///
/// A multiplier of 1 means a simulation time unit ages a star by the real time
/// it represents, so stars do not visibly change during a session. The value
/// is clamped to the sensible domain here so every caller (the UI slider, a
/// scenario's `ScenarioSettings`, and save/restore) agrees on what an invalid
/// multiplier means.
pub fn evolution_rate_for_aging(aging_mult: f64) -> f64 {
    let mult = if aging_mult.is_finite() {
        aging_mult.max(1.0)
    } else {
        1.0
    };
    time_unit_s() / SECONDS_PER_GYR * mult
}

// ---- Enums -----------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyKind {
    Star,
    BrownDwarf,
    WhiteDwarf,
    NeutronStar,
    BlackHole,
    Planet,
    DwarfPlanet,
}

/// Where a body came from. Belt and debris origins decide its label, its
/// colour, and how it collides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyOrigin {
    Spawned,
    AsteroidBelt,
    KuiperCold,
    KuiperHot,
    KuiperResonant,
    KuiperScattered,
    Trojan,
    Hilda,
    ImpactDebris,
    TidalDebris,
    BackgroundDebris,
    /// A comet on a bound orbit (Halley, 67P, ...). Sublimates ice when inside
    /// its host's snow line, feeding the dust field.
    Comet,
    /// An unbound body passing through the system. Spawned by the user at the
    /// cull radius inbound; `cull_escaped` removes it on the way out and logs
    /// "left the system" rather than "escaped".
    Interstellar,
    /// A planet-mass unbound body. Either authored into a preset, or promoted
    /// from a heavy (`m >= ROGUE_MIN_MASS`) ejected planet. Exempt from the
    /// `CULL_DIST` cull so it stays visible through the outer system; culled
    /// at `HARD_CULL_DIST` like everything else.
    RoguePlanet,
    /// An escaped Kuiper-belt object on a wide, eccentric, icy orbit between
    /// Jupiter and Neptune (a = 5–30 AU). Source population of both the comets
    /// and the near-Earth objects; unstable on Gyr timescales, so a system has
    /// one or two rather than a belt's worth.
    Centaur,
    /// A rocky fragment whose orbit was dragged inside 1.3 AU — the classical
    /// near-Earth object population, and the one Yarkovsky drift acts on.
    NearEarth,
    /// A dark, icy asteroid on a Halley-type (retrograde, high-eccentricity)
    /// orbit. The extinct-comet population; preset-authored rather than drawn
    /// by the procedural spawner.
    Damocloid,
    /// A main-belt asteroid with a comet-like dust tail (133P/Elst-Pizarro,
    /// 238P/Read). Small-body origin, but it feeds the coma/tail path.
    ActiveAsteroid,
    /// An interstellar object with a visible coma (2I/Borisov), as opposed to
    /// the dormant 1I/ʻOumuamua-like `Interstellar` population.
    InterstellarComet,
    /// A captured moon on a retrograde or otherwise irregular orbit (Triton,
    /// Phoebe, ...). Distinguished from an ordinary spawned moon by origin so
    /// the label and statistics can call it irregular without changing the
    /// planet/moon hierarchy.
    IrregularMoon,
    /// A protolunar body in the circumplanetary disk of a giant impact. It is
    /// rubble for coalescence (so the disk can accrete onto it), but a moon for
    /// labelling and statistics once it is parented to a planet.
    MoonEmbryo,
}

impl BodyOrigin {
    /// Canonical save/preset name. Exhaustive, so a new variant cannot be
    /// forgotten here (the save format depends on it).
    #[inline]
    pub fn name(self) -> &'static str {
        match self {
            BodyOrigin::Spawned => "spawned",
            BodyOrigin::AsteroidBelt => "asteroid_belt",
            BodyOrigin::KuiperCold => "kuiper_cold",
            BodyOrigin::KuiperHot => "kuiper_hot",
            BodyOrigin::KuiperResonant => "kuiper_resonant",
            BodyOrigin::KuiperScattered => "kuiper_scattered",
            BodyOrigin::Trojan => "trojan",
            BodyOrigin::Hilda => "hilda",
            BodyOrigin::ImpactDebris => "impact_debris",
            BodyOrigin::TidalDebris => "tidal_debris",
            BodyOrigin::BackgroundDebris => "background_debris",
            BodyOrigin::Comet => "comet",
            BodyOrigin::Interstellar => "interstellar",
            BodyOrigin::RoguePlanet => "rogue_planet",
            BodyOrigin::Centaur => "centaur",
            BodyOrigin::NearEarth => "near_earth",
            BodyOrigin::Damocloid => "damocloid",
            BodyOrigin::ActiveAsteroid => "active_asteroid",
            BodyOrigin::InterstellarComet => "interstellar_comet",
            BodyOrigin::IrregularMoon => "irregular_moon",
            BodyOrigin::MoonEmbryo => "moon_embryo",
        }
    }

    /// Parse a canonical name. Preset aliases (`rogue`, `neo`) are handled by
    /// the preset parser, which has to keep old files working; saves use only
    /// the canonical spelling.
    #[inline]
    pub fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "spawned" => BodyOrigin::Spawned,
            "asteroid_belt" => BodyOrigin::AsteroidBelt,
            "kuiper_cold" => BodyOrigin::KuiperCold,
            "kuiper_hot" => BodyOrigin::KuiperHot,
            "kuiper_resonant" => BodyOrigin::KuiperResonant,
            "kuiper_scattered" => BodyOrigin::KuiperScattered,
            "trojan" => BodyOrigin::Trojan,
            "hilda" => BodyOrigin::Hilda,
            "impact_debris" => BodyOrigin::ImpactDebris,
            "tidal_debris" => BodyOrigin::TidalDebris,
            "background_debris" => BodyOrigin::BackgroundDebris,
            "comet" => BodyOrigin::Comet,
            "interstellar" => BodyOrigin::Interstellar,
            "rogue_planet" => BodyOrigin::RoguePlanet,
            "centaur" => BodyOrigin::Centaur,
            "near_earth" => BodyOrigin::NearEarth,
            "damocloid" => BodyOrigin::Damocloid,
            "active_asteroid" => BodyOrigin::ActiveAsteroid,
            "interstellar_comet" => BodyOrigin::InterstellarComet,
            "irregular_moon" => BodyOrigin::IrregularMoon,
            "moon_embryo" => BodyOrigin::MoonEmbryo,
            _ => return None,
        })
    }

    #[inline]
    pub fn is_belt(self) -> bool {
        matches!(
            self,
            BodyOrigin::AsteroidBelt
                | BodyOrigin::KuiperCold
                | BodyOrigin::KuiperHot
                | BodyOrigin::KuiperResonant
                | BodyOrigin::KuiperScattered
                | BodyOrigin::Trojan
                | BodyOrigin::Hilda
        )
    }
    #[inline]
    pub fn is_rubble(self) -> bool {
        matches!(
            self,
            BodyOrigin::ImpactDebris
                | BodyOrigin::TidalDebris
                | BodyOrigin::BackgroundDebris
                | BodyOrigin::MoonEmbryo
        )
    }
    #[inline]
    pub fn is_comet(self) -> bool {
        self == BodyOrigin::Comet
    }
    /// Populations that can carry a coma and a dust/ion tail. A comet is the
    /// obvious case; an active asteroid and an icy interstellar visitor use the
    /// same sublimation and ribbon path. The exact `is_comet` stays distinct so
    /// collision grouping and legacy labels do not silently change.
    #[inline]
    pub fn has_coma(self) -> bool {
        matches!(
            self,
            BodyOrigin::Comet | BodyOrigin::ActiveAsteroid | BodyOrigin::InterstellarComet
        )
    }
    /// Belt, rubble, Centaur, near-Earth object, Damocloid or active asteroid —
    /// the populations that render, track and toggle as debris rather than as
    /// planets, and that carry no parent of their own. Comets are deliberately
    /// excluded: they have their own colour ramp and their orbit ring is drawn
    /// undecimated (`orbit_lines`). An irregular moon is a moon, not a small
    /// body; an interstellar comet is a visitor, not a belt member.
    #[inline]
    pub fn is_small_body(self) -> bool {
        // A MoonEmbryo is rubble for coalescence but a moon for statistics.
        self.is_belt()
            || (self.is_rubble() && self != BodyOrigin::MoonEmbryo)
            || matches!(
                self,
                BodyOrigin::Centaur
                    | BodyOrigin::NearEarth
                    | BodyOrigin::Damocloid
                    | BodyOrigin::ActiveAsteroid
            )
    }
}

/// Taxonomic class of a small body. Drives colour in `render.rs` and the bulk
/// density at spawn time. Stars and remnants ignore it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyClass {
    /// Carbonaceous — dark, ~75 % of asteroids.
    C,
    /// Silicaceous — stony, ~17 % of asteroids.
    S,
    /// Metallic — iron-nickel.
    M,
    /// Basaltic / volcanic — Vesta family.
    V,
    /// Water-ice dominated (Kuiper, Trojan, icy moons).
    Icy,
    /// Silicate rock (inner planets, Moon, Ceres).
    Rocky,
}

// ---- Gravity helpers -------------------------------------------------------

/// Is this kind a body that other bodies can orbit (star or remnant)?
#[inline]
pub fn is_host_kind(k: BodyKind) -> bool {
    matches!(
        k,
        BodyKind::Star
            | BodyKind::BrownDwarf
            | BodyKind::WhiteDwarf
            | BodyKind::NeutronStar
            | BodyKind::BlackHole
    )
}

/// Interpolate a monotone law given as `(x, y)` anchors at `x`, linearly in
/// log–log space — a power law between neighbouring anchors, which is how
/// every mass–radius law behaves. Values outside the table clamp to the
/// nearest anchor. Returns 0 for an empty table and for a non-positive `x`.
pub fn interp_log(tab: &[(f64, f64)], x: f64) -> f64 {
    let Some(&(x0, y0)) = tab.first() else {
        return 0.0;
    };
    if tab.len() < 2 || !(x > 0.0) || x <= x0 {
        return y0;
    }
    let (xn, yn) = tab[tab.len() - 1];
    if x >= xn {
        return yn;
    }
    let k = tab
        .windows(2)
        .position(|w| x < w[1].0)
        .unwrap_or(tab.len() - 2);
    let ((xa, ya), (xb, yb)) = (tab[k], tab[k + 1]);
    let f = (x / xa).ln() / (xb / xa).ln();
    if !(ya > 0.0 && yb > 0.0) {
        return ya + f * (yb - ya);
    }
    (ya.ln() + f * (yb.ln() - ya.ln())).exp()
}

/// Main-sequence radius in R☉ for a star of mass `m` (Earth masses).
///
/// Log–log interpolation over `STAR_R_TABLE`; masses outside 0.08–100 M☉
/// clamp to the end anchors (a 0.01 M☉ "star" is not physical, and the edit
/// UI clamps to `STAR_M_MIN` anyway). A non-positive mass has no radius.
pub fn star_radius_sun(m: f64) -> f64 {
    if !(m > 0.0) {
        return 0.0;
    }
    interp_log(&STAR_R_TABLE, m / M_SUN_ME)
}

/// White dwarf radius in Gm for a remnant of mass `m` (Earth masses).
pub fn wd_radius_gm(m: f64) -> f64 {
    R_EARTH_GM * interp_log(&WD_R_TABLE, m / M_SUN_ME)
}

/// Neutron-star radius in Gm for a remnant of mass `m` (Earth masses).
///
/// A mild power law, not a constant: the radius *decreases* with mass
/// (13.0 km at 1.4 M☉ → 12.2 km at `NS_M_MAX`), which is the direction the
/// NICER measurements and every viable equation of state agree on. The clamps
/// keep unphysical edit values finite.
pub fn ns_radius_gm(m: f64) -> f64 {
    let x = (m / NS_R_M_REF).max(1e-6);
    (NS_R_GM * x.powf(NS_R_EXP)).clamp(NS_R_MIN_GM, NS_R_MAX_GM)
}

/// Cold gas-giant radius in Earth radii for a planet of mass `m` (M⊕).
pub fn giant_radius_earth(m: f64) -> f64 {
    interp_log(&GIANT_R_TABLE, m)
}

/// Piecewise planet mass–radius law, in Earth radii.
///
/// * `m < SMALL_BODY_M`: constant-density extrapolation from the
///   `SMALL_BODY_M` threshold, R ∝ m^(1/3).
/// * `m < ROCKY_R_M_MAX`: rocky regime, R ∝ m^0.279 (Chen & Kipping 2017),
///   anchored on Earth, Venus and Mars.
/// * `m ≥ ROCKY_R_M_MAX`: `GIANT_R_TABLE`, interpolated in log–log space: the
///   Neptunian slope continues out of the rocky branch, flattens through
///   Saturn and Saturn-to-Jupiter, and turns over above ~3 M♃, where a more
///   massive giant is slightly *smaller*.
fn radius_earth(m: f64) -> f64 {
    if m < SMALL_BODY_M {
        radius_earth(SMALL_BODY_M) * (m / SMALL_BODY_M).cbrt()
    } else if m < ROCKY_R_M_MAX {
        m.powf(0.279)
    } else {
        giant_radius_earth(m)
    }
}

/// True radius of a planet of mass `m` (Earth masses), in Gm.
pub fn planet_true_r(m: f64) -> f64 {
    R_EARTH_GM * radius_earth(m)
}

/// Bulk density in g/cm³ that makes `radius_from_density` reproduce
/// `planet_true_r` for a planet. Non-planets fall back to Earth's density.
pub fn default_bulk_density(kind: BodyKind, m: f64) -> f64 {
    if matches!(kind, BodyKind::Planet | BodyKind::DwarfPlanet) {
        let r = planet_true_r(m);
        if r > 0.0 {
            3.0 * m * MASS_KG
                / (4.0 * std::f64::consts::PI * (r * LEN_KM * 1000.0).powi(3))
                / 1000.0 // kg/m³ -> g/cm³
        } else {
            3.0
        }
    } else {
        EARTH_RHO_GCC
    }
}

/// Approximate iron mass fraction of a differentiated planet.
///
/// A compositional reservoir for collisions, not a thermodynamic interior
/// model: it decides how much iron the ejecta may carry and is preserved (mass
/// weighted) through merges. Anchored on the terrestrial planets: Earth at
/// 5.51 g/cm³ is 0.32, Mars-like densities fall lower, ice and gas have almost
/// none. The stored `Bodies::core_frac` column overrides this once a body has
/// been through a merger.
pub fn default_core_frac(kind: BodyKind, class: BodyClass, m: f64, rho_gcc: f64) -> f64 {
    if !matches!(kind, BodyKind::Planet | BodyKind::DwarfPlanet) {
        return 0.0;
    }
    if m >= 50.0 {
        // Gas/ice giants: the envelope dominates, the core is a small fraction.
        return 0.0;
    }
    if class == BodyClass::Icy {
        return 0.05;
    }
    if !(rho_gcc > 0.0) || !rho_gcc.is_finite() {
        return 0.0;
    }
    (0.09 * (rho_gcc - 1.9)).clamp(0.0, 0.35)
}

/// Radius in Gm of a body of mass `m` (Earth masses) with uniform bulk density
/// `rho_gcc` (g/cm³).
pub fn radius_from_density(m: f64, rho_gcc: f64) -> f64 {
    const K: f64 = 3.0 * MASS_KG / (4.0 * std::f64::consts::PI);
    const INV_GM_PER_M: f64 = 1.0 / (LEN_KM * 1000.0);
    let rho_kg_m3 = (rho_gcc * 1000.0).max(1e-6);
    (K * m / rho_kg_m3).cbrt() * INV_GM_PER_M
}

/// Spin angular momentum at the strengthless rotational-breakup limit for a
/// body of mass `m`, radius `r` and bulk density `rho` (g/cm³).
///
/// This is the cap every collision must respect: matter cannot stay bound to a
/// body rotating faster than `Ω_break = sqrt(4πGρ/3)`, so a merge or a grazing
/// impact that would exceed it has to shed the excess angular momentum into an
/// equatorial debris ring instead of leaving an impossible spin behind.
pub fn breakup_spin(m: f64, r: f64, rho: f64) -> f64 {
    if !(m > 0.0) || !(r > 0.0) || !(rho > 0.0) {
        return 0.0;
    }
    let rho_si = rho * 1000.0;
    let omega_si = (4.0 * std::f64::consts::PI * G_SI * rho_si / 3.0).sqrt();
    let omega_sim = omega_si * time_unit_s();
    // Uniform-sphere I = 0.3 m r² (the same factor `spin_for_period` uses).
    0.3 * m * r * r * omega_sim
}

/// True radius in Gm. For a black hole this is the Schwarzschild radius, for
/// a neutron star `ns_radius_gm` (a mild decreasing mass–radius relation, not
/// a constant), for a white dwarf `wd_radius_gm` (the measured mass–radius
/// table), and for a planet `planet_true_r`. Used for collisions and Roche
/// geometry.
pub fn physical_radius(kind: BodyKind, m: f64) -> f64 {
    match kind {
        BodyKind::Star => R_SUN_GM * star_radius_sun(m),
        BodyKind::BrownDwarf => R_EARTH_GM * BD_R_EARTH * (m / JUPITER_MASS).powf(BD_R_EXP),
        BodyKind::WhiteDwarf => wd_radius_gm(m),
        BodyKind::NeutronStar => ns_radius_gm(m),
        BodyKind::BlackHole => m * SCHWARZSCHILD_GM_PER_ME,
        BodyKind::Planet | BodyKind::DwarfPlanet => planet_true_r(m),
    }
}

// ---- Event / stats records -------------------------------------------------

/// Classification of a discrete event, used by the UI to colour log lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventKind {
    Merge,
    Impact,
    Tidal,
    Escape,
    User,
    Evolve,
    /// A comet was born, exhausted its volatiles, or was otherwise destroyed
    /// by sublimation.
    Comet,
    /// An interstellar object entered or left the system. Kept distinct from
    /// `Escape` so the log can colour the (rare, dramatic) events differently
    /// from routine planet ejections.
    Interstellar,
    /// A heavy planet crossed `CULL_DIST` outbound and was promoted to a
    /// rogue. The body is not removed yet — it remains visible until
    /// `HARD_CULL_DIST`. Logged separately from `Escape` so the user can find
    /// the ejection event even after the body is gone.
    Eject,
}

/// A single discrete event, kept in a bounded ring buffer (`EVENT_LOG_MAX`).
/// `x` / `y` are the position *at the moment the event happened*, so a body
/// that moves after a merger still has its merge location highlighted.
#[derive(Clone)]
pub struct Event {
    pub time: f64,
    pub kind: EventKind,
    pub text: String,
    pub x: f64,
    pub y: f64,
}

/// Cumulative counters and diagnostics, all `u64` because they only go up.
/// `last_nsub` and `max_rung` are last-step snapshots; `energy0` and
/// `energy_offset` track the energy bookkeeping.
#[derive(Clone, Debug)]
pub struct Stats {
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
    /// Mass (M⊕) thrown off as resolved impact fragments, cumulatively.
    pub ejected_mass: f64,
    /// Part of `ejected_mass` that went into a circumplanetary disk.
    pub disk_mass: f64,
    /// Hit-and-run impacts, counted separately from `impacts` so the matrix
    /// can tell a stripping pass from a disruptive impact.
    pub hit_runs: u64,
}

/// One body waiting to be appended by a spawn routine. Bundled because a
/// debris or collision handler often builds a batch of them and pushes them
/// together; the `class` field is set explicitly rather than derived so
/// fragments inherit their parent's class.
struct Spawn {
    x: f64,
    y: f64,
    z: f64,
    vx: f64,
    vy: f64,
    vz: f64,
    m: f64,
    kind: BodyKind,
    origin: BodyOrigin,
    /// Taxonomic class of the new body. Fresh spawns (`spawn_belt_body`) pick
    /// it via `class_for`; debris fragments inherit the parent's class so an
    /// icy moon sheds ice and a rocky planet sheds rock.
    class: BodyClass,
    /// Bulk density (g/cm³) of the fragment, inherited (or blended) from its
    /// parent. `Bodies::push` seeds the generic mass–radius law, which is the
    /// wrong material for an icy or metallic fragment.
    bulk_density: f64,
    /// Iron mass fraction of the fragment. Giant-impact ejecta is mantle
    /// material and carries almost no iron (see `DISK_IRON_FRAC`).
    core_frac: f64,
    /// Post-shock bulk temperature (K); 0 until the collision model fills it.
    temp_k: f64,
    name: Option<&'static str>,
}

// ---- The simulation container ----------------------------------------------

/// The complete simulation state: SoA body storage, dust fields, event log,
/// RNG and all per-step bookkeeping.
///
/// Every per-body field is a `Vec` of the same length (`self.len()`); this
/// invariant is maintained by `push`, `compact` and any code that writes to
/// slices of them. Bodies marked `dead` remain in the vectors until `compact`
/// rewrites the storage.
/// One visually drawn ring group around a planet. The ring particles remain
/// normal bodies (for gravity and collisions); this record only says where to
/// paint the annulus and at what opacity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ring {
    /// Body index of the planet.
    pub primary: usize,
    /// Inner and outer edge, in Gm.
    pub r_in: f64,
    pub r_out: f64,
    /// Unit normal of the ring plane in world coordinates.
    pub normal: [f64; 3],
    /// Peak alpha of the annulus, `0..1`.
    pub opacity: f32,
    /// Linear RGB colour.
    pub color: [f32; 3],
}

#[derive(Clone)]
pub struct Bodies {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub vx: Vec<f64>,
    pub vy: Vec<f64>,
    /// Out-of-plane position and velocity, completing the 3D state. Every
    /// force, collision, tide and orbit helper reads them; planar spawns leave
    /// both at zero.
    pub z: Vec<f64>,
    pub vz: Vec<f64>,
    pub ax: Vec<f64>,
    pub ay: Vec<f64>,
    pub az: Vec<f64>,
    /// Previous-step positions for the leapfrog's velocity update.
    pub _px: Vec<f64>,
    pub _py: Vec<f64>,
    pub _pz: Vec<f64>,
    /// Velocity at the `_p` snapshot, for the cubic-Hermite contact
    /// reconstruction. Scratch (never saved), like `_px`.
    pub _pvx: Vec<f64>,
    pub _pvy: Vec<f64>,
    pub _pvz: Vec<f64>,
    pub m: Vec<f64>,
    pub r: Vec<f64>,
    pub kind: Vec<BodyKind>,
    pub dead: Vec<bool>,
    pub id: Vec<u64>,
    /// Human-readable name from the preset JSON, if any. `None` for
    /// procedurally generated bodies (procedural planets, debris, fragments).
    pub name: Vec<Option<String>>,
    /// Per-body collision-immunity timer: simulation time left during which
    /// collisions with this body are ignored. Used so a freshly spawned
    /// fragment does not instantly re-collide with its parent.
    pub imm: Vec<f64>,
    pub origin: Vec<BodyOrigin>,
    /// Bulk density in g/cm³ (planets and dwarf planets only).
    pub bulk_density: Vec<f64>,
    /// Iron mass fraction (0..1) of a differentiated planet. Zero means "not
    /// set": `core_frac_of` then derives it from the class and bulk density.
    /// Merges mass-weight it; giant-impact ejecta is mantle (near zero iron).
    pub core_frac: Vec<f64>,
    /// Post-impact bulk temperature (K). 0 means unknown (pre-impact bodies and
    /// old saves); the collision model fills it from the shock energy.
    pub temp_k: Vec<f64>,
    /// Taxonomic class. Drives colour in `render.rs` and the bulk density at
    /// spawn time. Meaningless for stars and remnants.
    pub class: Vec<BodyClass>,
    pub rung: Vec<u8>,
    pub dtl: Vec<f64>,
    /// z component of the spin angular momentum. Kept as a scalar for
    /// compatibility with the planar tide/collision code; `spin_x`/`spin_y`
    /// complete the vector.
    pub spin: Vec<f64>,
    /// x and y components of the spin angular momentum. Zero for planar
    /// systems and for every body until a 3D torque or frame rotation acts.
    pub spin_x: Vec<f64>,
    pub spin_y: Vec<f64>,
    /// Optional spin pole in world coordinates, as a unit vector. Planets draw
    /// one at spawn; presets may declare it with `obliquity_deg`. `None` means
    /// "not set" (stars, debris, old saves), and satellite/ring placement falls
    /// back to the mean regular-satellite plane, then the orbital plane.
    pub pole: Vec<Option<[f64; 3]>>,
    pub disrupting: Vec<bool>,
    pub coalesce_counter: Vec<u32>,
    pub parent_cache: Vec<Option<usize>>,
    pub parent_cache_step: u64,
    pub parent_cache_valid: bool,
    /// X-order cache for `forces::add_pn_corrections`: live bodies sorted by
    /// (x, index) with the x positions frozen at the last build. Reused across
    /// calls so the per-call O(n log n) sort is paid only after bodies have
    /// drifted more than `PN_SORT_DELTA_FRAC` of the tightest host's coupling
    /// radius; in between, the slab window is widened by the measured drift,
    /// which keeps the candidate set exact. Invalid when `pn_len != len()` or
    /// when a fresh build is wanted (`pn_valid = false`). Bodies that died
    /// since the last build stay in `pn_order` until the next rebuild and are
    /// skipped when the slab is walked.
    pub pn_order: Vec<u32>,
    /// Frozen x per body index at the last `pn_order` build (`x0[k]` is body
    /// `k`'s x then). Length `n` whenever `pn_valid && pn_len == n`.
    pub pn_x0: Vec<f64>,
    pub pn_len: usize,
    pub pn_valid: bool,
    /// Reused scratch for `add_pn_corrections` (host list, active-body
    /// bit-mask), so the hot path allocates nothing per call.
    pub pn_hosts: Vec<usize>,
    pub pn_mask: Vec<bool>,
    /// Scratch for `forces::add_pn_corrections_predicted`: the velocities it
    /// overwrites with their predicted end-of-kick values and restores
    /// bit-exactly afterwards. Pure scratch, like the `fx_*` buffers.
    pub pn_vsave: Vec<f64>,
    /// Reused scratch for the force evaluator: the identity active list
    /// (`compute_accel`), the per-call result buffer (`eval_forces_with`) and
    /// the direct kernel's running step-limiter maxima. Pure scratch — every
    /// call clears and refills it from the current state, so a snapshot never
    /// needs a copy of it and no result depends on what was in it before.
    pub fx_all: Vec<u32>,
    pub fx_out: Vec<(f64, f64, f64, f64)>,
    pub fx_s_max: Vec<f64>,
    pub fx_w_max: Vec<f64>,
    /// Reused allocations for the rung-block stepper (tree, rung lists, hot /
    /// active sets, collision scratch). Taken by `BlockJob::begin` and returned
    /// when the block completes; empty while a job is in flight. Pure scratch —
    /// `copy_from` and `Clone` drop it.
    pub blk: BlockScratch,
    /// Reused scratch for `yarkovsky`: the per-host luminosity and the host
    /// list, so the per-step pass does not allocate two population-sized
    /// buffers. Pure scratch; cleared by `copy_from` and never saved.
    pub yk_lum: Vec<Option<f64>>,
    pub yk_hosts: Vec<usize>,
    /// Statistical dust fields, one per system. They are not bodies.
    pub dust_fields: Vec<DustField>,
    /// Visual annuli for planetary rings, independent of the ring particles.
    pub rings: Vec<Ring>,
    /// Transient, scenario-only staging of the Moon-forming disk. While set,
    /// `moon_condense` releases the disk's tracer population over consecutive
    /// base steps. It is not part of the save layout (the app finishes the
    /// staging before a save) but `copy_from` carries it so replay snapshots
    /// and the live path see the same sequence.
    pub moon_seed: Option<MoonSeed>,
    /// Unit direction of the last giant impact's pair-relative angular
    /// momentum. Transient (not saved): the Moon-forming scenario uses it to
    /// put the disk in the impact's equatorial plane without subtracting
    /// heliocentric terms. Zero until an impact sets it.
    pub last_impact_l_dir: [f64; 3],
    /// Encounter geometry and mass/angular-momentum budget of the most recent
    /// resolved impact. Transient (not saved); diagnostics and the Moon
    /// scenario's calibration tests read it.
    pub last_impact: Option<collisions::ImpactRecord>,
    /// Simulation time at which the circumplanetary gas dissipates, so the
    /// sub-Keplerian headwind in `disk_drag` stops. Transient (not saved
    /// before version 14; now carried by `SimSave::disk_gas_until`). A
    /// real protolunar disk loses its gas within ~10 years; the drag models the
    /// gas, so letting it act forever would keep draining the disk and drag the
    /// assembled Moon into Earth through dynamical friction over decades.
    /// `f64::INFINITY` (the default) means no cut-off.
    ///
    /// One clock per world, not per host: a giant impact in one system of a
    /// multi-system scene applies the same gas window to every rubble body,
    /// including an unrelated ring. A per-host clock is the natural refinement;
    /// `disk_gas_host` already scopes the Roche infall to the disk's host.
    pub disk_gas_until: f64,
    /// Id of the planet whose impact disk set `disk_gas_until`, if known.
    /// `debris::roche_infall` only drains rubble bound to this host, so a giant
    /// impact on one planet does not rain another planet's ring onto it. `None`
    /// with a finite gas clock (a v14 save taken mid-disk) means every host,
    /// the pre-v15 behaviour. Saved since version 15.
    pub disk_gas_host: Option<u64>,
    /// The Roche-interior fluid disk of the last giant impact, if one is
    /// still spreading (`inner_disk`). Its mass is part of the host's `m`.
    /// Saved since version 16.
    pub inner_disk: Option<inner_disk::InnerDisk>,
    /// Gravitational source mass for the force kernels (pebble tracers are
    /// scaled). Transient.
    pub grav_mass: Vec<f64>,
    pub time: f64,
    pub next_id: u64,
    pub stats: Stats,
    pub events: VecDeque<Event>,
    pub rng: XorShift,
    pub metallicity: f64,
    e_pre: Option<f64>,
    pub age_gyr: Vec<f64>,
    pub m_init: Vec<f64>,
    pub sn_kicks: bool,
    pub mass_transfer: bool,
    pub evolution_rate: f64,
    pub rlof: Vec<bool>,
    pub comet_grains: Vec<u32>,
}
impl Bodies {
    /// Allocate SoA storage for `n` bodies up front. Growing individually
    /// reallocates each of the ~25 parallel vectors once per capacity bump, so
    /// a good estimate matters when spawning large systems.
    pub fn with_capacity(n: usize) -> Self {
        Self {
            x: Vec::with_capacity(n),
            y: Vec::with_capacity(n),
            vx: Vec::with_capacity(n),
            vy: Vec::with_capacity(n),
            z: Vec::with_capacity(n),
            vz: Vec::with_capacity(n),
            ax: Vec::with_capacity(n),
            ay: Vec::with_capacity(n),
            az: Vec::with_capacity(n),
            _px: Vec::with_capacity(n),
            _py: Vec::with_capacity(n),
            _pz: Vec::with_capacity(n),
            _pvx: Vec::with_capacity(n),
            _pvy: Vec::with_capacity(n),
            _pvz: Vec::with_capacity(n),
            m: Vec::with_capacity(n),
            grav_mass: Vec::with_capacity(n),
            r: Vec::with_capacity(n),
            kind: Vec::with_capacity(n),
            dead: Vec::with_capacity(n),
            id: Vec::with_capacity(n),
            name: Vec::with_capacity(n),
            imm: Vec::with_capacity(n),
            origin: Vec::with_capacity(n),
            bulk_density: Vec::with_capacity(n),
            core_frac: Vec::with_capacity(n),
            temp_k: Vec::with_capacity(n),
            class: Vec::with_capacity(n),
            rung: Vec::with_capacity(n),
            dtl: Vec::with_capacity(n),
            spin: Vec::with_capacity(n),
            spin_x: Vec::with_capacity(n),
            spin_y: Vec::with_capacity(n),
            pole: Vec::with_capacity(n),
            disrupting: Vec::with_capacity(n),
            coalesce_counter: Vec::with_capacity(n),
            parent_cache: Vec::with_capacity(n),
            parent_cache_step: 0,
            parent_cache_valid: false,
            pn_order: Vec::with_capacity(n),
            pn_x0: Vec::with_capacity(n),
            pn_len: 0,
            pn_valid: false,
            pn_hosts: Vec::with_capacity(n),
            pn_mask: Vec::new(),
            pn_vsave: Vec::new(),
            fx_all: Vec::new(),
            fx_out: Vec::new(),
            fx_s_max: Vec::new(),
            fx_w_max: Vec::new(),
            blk: BlockScratch::default(),
            yk_lum: Vec::new(),
            yk_hosts: Vec::new(),
            dust_fields: Vec::new(),
            rings: Vec::new(),
            moon_seed: None,
            last_impact_l_dir: [0.0; 3],
            last_impact: None,
            disk_gas_until: f64::INFINITY,
            disk_gas_host: None,
            inner_disk: None,
            time: 0.0,
            next_id: 1,
            stats: Stats {
                merges: 0,
                impacts: 0,
                tidal: 0,
                escaped: 0,
                steps: 0,
                last_nsub: 1,
                max_rung: 0,
                energy0: 0.0,
                energy_offset: 0.0,
                coalesces: 0,
                bounces: 0,
                ejected_mass: 0.0,
                disk_mass: 0.0,
                hit_runs: 0,
            },
            events: VecDeque::new(),
            rng: XorShift::new(1),
            metallicity: 0.0,
            e_pre: None,
            age_gyr: Vec::with_capacity(n),
            m_init: Vec::with_capacity(n),
            sn_kicks: true,
            mass_transfer: true,
            evolution_rate: 0.0,
            rlof: Vec::with_capacity(n),
            comet_grains: Vec::with_capacity(n),
        }
    }

    /// Refill `self` from `src`, reusing the existing `Vec` allocations.
    ///
    /// Copies exactly what `Clone` copies, but the per-body columns, the dust
    /// fields and the event log are refilled in place, so a steady-state copy
    /// does not reallocate the outer vectors. Used by the history ring and the
    /// replay cache, which recopy multi-megabyte snapshots as the run
    /// progresses and as the user scrubs the timeline.
    ///
    /// The derived-data caches (`parent_cache`, `pn_*`, `fx_*`) are cleared
    /// rather than copied: they are rebuilt on demand and would only bloat
    /// every snapshot.
    pub fn copy_from(&mut self, src: &Bodies) {
        self.x.clone_from(&src.x);
        self.y.clone_from(&src.y);
        self.vx.clone_from(&src.vx);
        self.vy.clone_from(&src.vy);
        self.z.clone_from(&src.z);
        self.vz.clone_from(&src.vz);
        self.ax.clone_from(&src.ax);
        self.ay.clone_from(&src.ay);
        self.az.clone_from(&src.az);
        self._px.clone_from(&src._px);
        self._py.clone_from(&src._py);
        self._pz.clone_from(&src._pz);
        self._pvx.clone_from(&src._pvx);
        self._pvy.clone_from(&src._pvy);
        self._pvz.clone_from(&src._pvz);
        self.m.clone_from(&src.m);
        self.grav_mass.clone_from(&src.grav_mass);
        self.r.clone_from(&src.r);
        self.kind.clone_from(&src.kind);
        self.dead.clone_from(&src.dead);
        self.id.clone_from(&src.id);
        self.name.clone_from(&src.name);
        self.imm.clone_from(&src.imm);
        self.origin.clone_from(&src.origin);
        self.bulk_density.clone_from(&src.bulk_density);
        self.core_frac.clone_from(&src.core_frac);
        self.temp_k.clone_from(&src.temp_k);
        self.class.clone_from(&src.class);
        self.rung.clone_from(&src.rung);
        self.dtl.clone_from(&src.dtl);
        self.spin.clone_from(&src.spin);
        self.spin_x.clone_from(&src.spin_x);
        self.spin_y.clone_from(&src.spin_y);
        self.pole.clone_from(&src.pole);
        self.disrupting.clone_from(&src.disrupting);
        self.coalesce_counter.clone_from(&src.coalesce_counter);
        self.dust_fields.clone_from(&src.dust_fields);
        self.rings.clone_from(&src.rings);
        self.moon_seed.clone_from(&src.moon_seed);
        self.last_impact_l_dir = src.last_impact_l_dir;
        self.last_impact = src.last_impact;
        self.disk_gas_until = src.disk_gas_until;
        self.disk_gas_host = src.disk_gas_host;
        self.inner_disk = src.inner_disk;
        self.time = src.time;
        self.next_id = src.next_id;
        self.stats.clone_from(&src.stats);
        self.events.clone_from(&src.events);
        self.rng.clone_from(&src.rng);
        self.metallicity = src.metallicity;
        self.e_pre = src.e_pre;
        self.age_gyr.clone_from(&src.age_gyr);
        self.m_init.clone_from(&src.m_init);
        self.sn_kicks = src.sn_kicks;
        self.mass_transfer = src.mass_transfer;
        self.evolution_rate = src.evolution_rate;
        self.rlof.clone_from(&src.rlof);
        self.comet_grains.clone_from(&src.comet_grains);

        // Derived-data caches: dropped, not copied.
        self.parent_cache.clear();
        self.parent_cache_step = 0;
        self.parent_cache_valid = false;
        self.pn_order.clear();
        self.pn_x0.clear();
        self.pn_len = 0;
        self.pn_valid = false;
        self.pn_hosts.clear();
        self.pn_mask.clear();
        self.pn_vsave.clear();
        self.fx_all.clear();
        self.fx_out.clear();
        self.fx_s_max.clear();
        self.fx_w_max.clear();
        self.blk = BlockScratch::default();
        self.yk_lum.clear();
        self.yk_hosts.clear();
        #[cfg(debug_assertions)]
        self.assert_columns_consistent();
    }

    /// Current body count. Includes bodies marked `dead` but not yet compacted.
    #[inline]
    pub fn len(&self) -> usize {
        self.x.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// Every per-body column has the same length.
    ///
    /// The state is 34 parallel vectors indexed by body, and all but one of
    /// them have to agree on `len()`. A forgotten `push` — or a `compact` that
    /// skips a column — does not fail where it happens: it surfaces later as a
    /// wrong mass, a missing name, or an index panic deep in the force loop,
    /// with nothing pointing back at the edit. Debug builds check it after
    /// every mutation of the body set.
    ///
    /// The exception is `parent_cache`, which is a cache rather than a column:
    /// `copy_from` drops it and `parent_cache_valid` says whether it may be
    /// read, so its only two legal lengths are 0 and `n`. Every reader either
    /// goes through `.get(i)` or checks `parent_cache_valid && len() == n`.
    ///
    /// This is not a `debug_assert!` inside `push` because it also has to run
    /// after `compact` and `copy_from`, and it is a public method so the test
    /// below can call it under `cargo test --release` too; the *call sites*
    /// are what `debug_assertions` gates.
    pub fn assert_columns_consistent(&self) {
        let n = self.x.len();
        let columns: [(&str, usize); 39] = [
            ("y", self.y.len()),
            ("vx", self.vx.len()),
            ("vy", self.vy.len()),
            ("z", self.z.len()),
            ("vz", self.vz.len()),
            ("ax", self.ax.len()),
            ("ay", self.ay.len()),
            ("az", self.az.len()),
            ("_px", self._px.len()),
            ("_py", self._py.len()),
            ("_pz", self._pz.len()),
            ("_pvx", self._pvx.len()),
            ("_pvy", self._pvy.len()),
            ("_pvz", self._pvz.len()),
            ("m", self.m.len()),
            ("grav_mass", self.grav_mass.len()),
            ("r", self.r.len()),
            ("kind", self.kind.len()),
            ("dead", self.dead.len()),
            ("id", self.id.len()),
            ("name", self.name.len()),
            ("imm", self.imm.len()),
            ("origin", self.origin.len()),
            ("bulk_density", self.bulk_density.len()),
            ("core_frac", self.core_frac.len()),
            ("temp_k", self.temp_k.len()),
            ("class", self.class.len()),
            ("rung", self.rung.len()),
            ("dtl", self.dtl.len()),
            ("spin", self.spin.len()),
            ("spin_x", self.spin_x.len()),
            ("spin_y", self.spin_y.len()),
            ("pole", self.pole.len()),
            ("disrupting", self.disrupting.len()),
            ("coalesce_counter", self.coalesce_counter.len()),
            ("age_gyr", self.age_gyr.len()),
            ("m_init", self.m_init.len()),
            ("rlof", self.rlof.len()),
            ("comet_grains", self.comet_grains.len()),
        ];
        for (name, len) in columns {
            assert_eq!(len, n, "Bodies::{name} has length {len} but x has {n}");
        }
        let cache = self.parent_cache.len();
        assert!(
            cache == 0 || cache == n,
            "Bodies::parent_cache has length {cache}, expected 0 or {n}"
        );
    }

    /// Append a body with defaults for every per-body field not passed in
    /// (`name = None`, `origin = Spawned`, `class = Rocky`, `m_init = m`,
    /// white dwarfs / brown dwarfs get `WD_DEFAULT_AGE_GYR` / `BD_DEFAULT_AGE_GYR`).
    /// Returns the new index.
    pub fn push(&mut self, x: f64, y: f64, vx: f64, vy: f64, m: f64, kind: BodyKind) -> usize {
        let i = self.x.len();
        self.x.push(x);
        self.y.push(y);
        self.vx.push(vx);
        self.vy.push(vy);
        self.z.push(0.0);
        self.vz.push(0.0);
        self.ax.push(0.0);
        self.ay.push(0.0);
        self.az.push(0.0);
        self._px.push(x);
        self._py.push(y);
        self._pz.push(0.0);
        self._pvx.push(vx);
        self._pvy.push(vy);
        self._pvz.push(0.0);
        self.m.push(m);
        self.grav_mass.push(m);
        let rho_default = default_bulk_density(kind, m);
        self.r.push(physical_radius(kind, m));
        self.kind.push(kind);
        self.dead.push(false);
        self.id.push(self.next_id);
        self.next_id += 1;
        self.name.push(None);
        self.imm.push(0.0);
        self.origin.push(BodyOrigin::Spawned);
        self.bulk_density.push(rho_default);
        self.core_frac.push(0.0);
        self.temp_k.push(0.0);
        self.class.push(BodyClass::Rocky);
        self.rung.push(MAX_RUNG);
        self.dtl.push(f64::INFINITY);
        self.spin.push(0.0);
        self.spin_x.push(0.0);
        self.spin_y.push(0.0);
        self.pole.push(None);
        self.disrupting.push(false);
        self.coalesce_counter.push(0);
        // `parent_cache` is a cache, not a column: its only legal lengths are
        // 0 (dropped by `copy_from`) and `len`. Appending to a dropped cache
        // would leave it at 1 while the body arrays grew, which
        // `assert_columns_consistent` rejects.
        if self.parent_cache.len() == i {
            self.parent_cache.push(None);
        }
        self.age_gyr.push(match kind {
            BodyKind::WhiteDwarf => WD_DEFAULT_AGE_GYR,
            BodyKind::BrownDwarf => BD_DEFAULT_AGE_GYR,
            _ => 0.0,
        });
        self.m_init.push(m);
        self.rlof.push(false);
        self.comet_grains.push(0);
        #[cfg(debug_assertions)]
        self.assert_columns_consistent();
        i
    }

    /// Linear scan for a body by stable ID. O(n); not on any hot path.
    pub fn index_of_id(&self, id: u64) -> Option<usize> {
        self.id.iter().position(|&v| v == id)
    }

    /// Spin angular momentum vector `[x, y, z]`.
    #[inline]
    pub fn spin_vec(&self, i: usize) -> [f64; 3] {
        [self.spin_x[i], self.spin_y[i], self.spin[i]]
    }

    /// Replace all three spin components.
    #[inline]
    pub fn set_spin_vec(&mut self, i: usize, v: [f64; 3]) {
        self.spin_x[i] = v[0];
        self.spin_y[i] = v[1];
        self.spin[i] = v[2];
    }

    /// Add a vector to a body's spin angular momentum.
    #[inline]
    pub fn add_spin_vec(&mut self, i: usize, d: [f64; 3]) {
        self.spin_x[i] += d[0];
        self.spin_y[i] += d[1];
        self.spin[i] += d[2];
    }

    /// Magnitude of the spin angular momentum.
    #[inline]
    pub fn spin_mag(&self, i: usize) -> f64 {
        self.spin_x[i].hypot(self.spin_y[i]).hypot(self.spin[i])
    }

    /// Update a body's mass and recompute its radius from the mass–radius law.
    pub fn set_mass(&mut self, i: usize, m: f64) {
        self.m[i] = m;
        self.r[i] = self.radius_now(i);
    }

    /// Current true radius of body `i`. Stars and brown dwarfs use their
    /// evolutionary state (age and initial mass); planets and dwarf planets
    /// use their bulk density; remnants use the fixed mass–radius relation.
    pub fn radius_now(&self, i: usize) -> f64 {
        match self.kind[i] {
            BodyKind::Star => star_state(self.m_init[i], self.m[i], self.age_gyr[i]).radius_gm,
            BodyKind::BrownDwarf => bd_state(self.m[i], self.age_gyr[i]).radius_gm,
            BodyKind::Planet | BodyKind::DwarfPlanet => {
                radius_from_density(self.m[i], self.bulk_density[i])
            }
            k => physical_radius(k, self.m[i]),
        }
    }

    /// Iron mass fraction of body `i`: the stored value when one has been set,
    /// otherwise the class/density default. A body that never went through a
    /// merger keeps the column at 0.0, so spawners do not have to initialise it.
    pub fn core_frac_of(&self, i: usize) -> f64 {
        let stored = self.core_frac[i];
        if stored > 0.0 && stored.is_finite() {
            return stored.clamp(0.0, 1.0);
        }
        let rho = if matches!(self.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet) {
            self.bulk_density[i]
        } else {
            0.0
        };
        default_core_frac(self.kind[i], self.class[i], self.m[i], rho)
    }

    /// Radius at which body `i` counts as colliding. Black holes are widened
    /// to `BH_CAPTURE_HORIZONS` Schwarzschild radii (with a `BH_MIN_CAPTURE` Gm
    /// floor) so a near-miss at the true horizon still triggers capture;
    /// every other kind uses its physical radius.
    #[inline]
    pub fn contact_r(&self, i: usize) -> f64 {
        if self.kind[i] == BodyKind::BlackHole {
            (BH_CAPTURE_HORIZONS * self.r[i]).max(BH_MIN_CAPTURE)
        } else {
            self.r[i]
        }
    }

    /// Record a discrete event. Drops the oldest entry when the log fills.
    pub fn log(&mut self, kind: EventKind, text: String, x: f64, y: f64) {
        self.events.push_back(Event {
            time: self.time,
            kind,
            text,
            x,
            y,
        });
        if self.events.len() > EVENT_LOG_MAX {
            self.events.pop_front();
        }
    }

    /// Rewrite the SoA storage without dead bodies.
    ///
    /// Every dead entry shifts the surviving bodies after it down by one, so
    /// this is a full O(n · fields) copy. `remap` records where each surviving
    /// body landed, so cached parent indices and dust-field primary indices
    /// can be rewritten to match. When nothing is dead the function returns
    /// immediately (the identity remap would be a no-op, and re-indexing the
    /// parent cache / dust fields is guaranteed to leave them unchanged).
    pub fn compact(&mut self) {
        if !self.any_dead() {
            return;
        }
        let old_n = self.len();
        // `parent_cache` is a cache, not a column: its legal lengths are 0 and
        // `old_n` (see `assert_columns_consistent`), and `copy_from` leaves it
        // empty. Normalise a partial cache to "dropped" *before* the copy loop
        // below indexes it, or a `Bodies` built by `copy_from` panics the first
        // time a body dies.
        let remap_cache = self.parent_cache.len() == old_n;
        if !remap_cache {
            self.parent_cache.clear();
            self.parent_cache_valid = false;
        }
        // old index -> new index (usize::MAX for removed bodies).
        let mut remap = vec![usize::MAX; old_n];
        let mut write = 0;
        for (read, remap_slot) in remap.iter_mut().enumerate() {
            if self.dead[read] {
                continue;
            }
            *remap_slot = write;
            if write != read {
                self.x[write] = self.x[read];
                self.y[write] = self.y[read];
                self.vx[write] = self.vx[read];
                self.vy[write] = self.vy[read];
                self.z[write] = self.z[read];
                self.vz[write] = self.vz[read];
                self.ax[write] = self.ax[read];
                self.ay[write] = self.ay[read];
                self.az[write] = self.az[read];
                self._px[write] = self._px[read];
                self._py[write] = self._py[read];
                self._pz[write] = self._pz[read];
                self._pvx[write] = self._pvx[read];
                self._pvy[write] = self._pvy[read];
                self._pvz[write] = self._pvz[read];
                self.m[write] = self.m[read];
                self.grav_mass[write] = self.grav_mass[read];
                self.r[write] = self.r[read];
                self.kind[write] = self.kind[read];
                self.id[write] = self.id[read];
                self.name[write] = std::mem::take(&mut self.name[read]);
                self.imm[write] = self.imm[read];
                self.origin[write] = self.origin[read];
                self.bulk_density[write] = self.bulk_density[read];
                self.core_frac[write] = self.core_frac[read];
                self.temp_k[write] = self.temp_k[read];
                self.class[write] = self.class[read];
                self.rung[write] = self.rung[read];
                self.dtl[write] = self.dtl[read];
                self.spin[write] = self.spin[read];
                self.spin_x[write] = self.spin_x[read];
                self.spin_y[write] = self.spin_y[read];
                self.pole[write] = self.pole[read];
                self.disrupting[write] = self.disrupting[read];
                self.coalesce_counter[write] = self.coalesce_counter[read];
                if remap_cache {
                    self.parent_cache[write] = self.parent_cache[read];
                }
                self.age_gyr[write] = self.age_gyr[read];
                self.m_init[write] = self.m_init[read];
                self.rlof[write] = self.rlof[read];
                self.comet_grains[write] = self.comet_grains[read];
                self.dead[write] = false;
            }
            write += 1;
        }
        self.x.truncate(write);
        self.y.truncate(write);
        self.vx.truncate(write);
        self.vy.truncate(write);
        self.z.truncate(write);
        self.vz.truncate(write);
        self.ax.truncate(write);
        self.ay.truncate(write);
        self.az.truncate(write);
        self._px.truncate(write);
        self._py.truncate(write);
        self._pz.truncate(write);
        self._pvx.truncate(write);
        self._pvy.truncate(write);
        self._pvz.truncate(write);
        self.m.truncate(write);
        self.grav_mass.truncate(write);
        self.r.truncate(write);
        self.kind.truncate(write);
        self.dead.truncate(write);
        self.id.truncate(write);
        self.name.truncate(write);
        self.imm.truncate(write);
        self.origin.truncate(write);
        self.bulk_density.truncate(write);
        self.core_frac.truncate(write);
        self.temp_k.truncate(write);
        self.class.truncate(write);
        self.rung.truncate(write);
        self.dtl.truncate(write);
        self.spin.truncate(write);
        self.spin_x.truncate(write);
        self.spin_y.truncate(write);
        self.pole.truncate(write);
        self.disrupting.truncate(write);
        self.coalesce_counter.truncate(write);
        if remap_cache {
            self.parent_cache.truncate(write);
        }
        self.age_gyr.truncate(write);
        self.m_init.truncate(write);
        self.rlof.truncate(write);
        self.comet_grains.truncate(write);
        // Ring groups follow their planet; a group whose planet died is dropped.
        let rings = std::mem::take(&mut self.rings);
        self.rings = rings
            .into_iter()
            .filter_map(|mut r| match remap.get(r.primary).copied() {
                Some(ni) if ni != usize::MAX => {
                    r.primary = ni;
                    Some(r)
                }
                _ => None,
            })
            .collect();
        // Dust fields follow their primary; a field whose primary died is dropped.
        let fields = std::mem::take(&mut self.dust_fields);
        self.dust_fields = fields
            .into_iter()
            .filter_map(|mut f| match remap.get(f.primary).copied() {
                Some(ni) if ni != usize::MAX => {
                    f.primary = ni;
                    Some(f)
                }
                _ => None,
            })
            .collect();
        // Parent indices must also follow their bodies.
        for p in self.parent_cache.iter_mut() {
            *p = p
                .and_then(|k| remap.get(k).copied())
                .filter(|&v| v != usize::MAX);
        }
        #[cfg(debug_assertions)]
        self.assert_columns_consistent();
    }

    fn any_dead(&self) -> bool {
        self.dead.iter().any(|&d| d)
    }

    /// Recompute `parent_cache` for every body.
    ///
    /// O(n·h + m·log m + n·log m), where `h` = hosts and `m`
    /// = moon-parent candidates: the host scan is linear in both, and the
    /// moon-parent scan is pruned to a local candidate set by a spatial
    /// index built once per refresh (see `MoonIndex`). Call it every ~100
    /// steps rather than every step. Any operation that can change parent
    /// relationships outside the normal step cadence (user edit, spawn)
    /// should call it directly.
    pub fn refresh_parent_cache(&mut self) {
        let n = self.len();
        let mut cache = std::mem::take(&mut self.parent_cache);
        cache.resize(n, None);
        let ctx = build_parent_context(self);
        {
            let bb: &Bodies = self;
            cache
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, p)| *p = find_parent_cached(bb, i, &ctx));
        }
        self.parent_cache = cache;
        self.parent_cache_step = self.stats.steps;
        self.parent_cache_valid = true;
    }
}

// ---- Free functions --------------------------------------------------------

/// Length of one astronomical unit in simulation units (Gm).
#[inline]
pub fn au_in_gm() -> f64 {
    AU_KM / LEN_KM
}

/// Kopparapu et al. (2013) habitable-zone flux limits `(inner, outer)` in S⊕
/// for a star of effective temperature `teff` (K): runaway greenhouse (inner)
/// and maximum greenhouse (outer). Cool stars shift light to the infrared
/// where it is absorbed better, so their limits are lower than a Sun-like
/// star's. Valid 2600–7200 K; `teff` is clamped to that range.
pub fn hz_flux_limits(teff: f64) -> (f64, f64) {
    let t = teff.clamp(2600.0, 7200.0) - 5780.0;
    let t2 = t * t;
    let t3 = t2 * t;
    let t4 = t2 * t2;
    let inner = 1.107 + 1.332e-4 * t + 1.580e-8 * t2 - 8.308e-12 * t3 - 1.931e-15 * t4;
    let outer = 0.356 + 6.171e-5 * t + 1.698e-9 * t2 - 3.198e-12 * t3 - 5.575e-16 * t4;
    (inner, outer)
}

/// Habitable zone of a host of `(kind, m)`, in AU, using the main-sequence
/// luminosity and temperature. Both are NaN if the host emits no light.
pub fn habitable_zone_au(kind: BodyKind, m: f64) -> (f64, f64) {
    let l = star_luminosity(kind, m);
    if l <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let (si, so) = hz_flux_limits(star_temperature(kind, m));
    ((l / si).sqrt(), (l / so).sqrt())
}

/// Sum the flux at `(x, y)` from every luminous body except `skip`.
///
/// The sample height is `skip`'s z (callers pass their own index, with
/// `x`, `y` equal to that body's position), so the sum is fully 3D.
///
/// Units: solar luminosities per (AU)². The distance is clamped at 1e-6 AU
/// (d² ≥ 1e-12 AU²) to keep a body sitting on a star finite; that distance
/// is far inside any real body, so the clamp never truncates a real value.
pub fn stellar_flux(b: &Bodies, x: f64, y: f64, skip: usize) -> f64 {
    let au = au_in_gm();
    let au2 = au * au;
    let n = b.len();
    let mut s = 0.0;
    // Callers pass their own index as `skip`, so its z is the sample height.
    let z = if skip < n { b.z[skip] } else { 0.0 };
    let lo_end = skip.min(n);
    let hi_start = (skip + 1).min(n);

    for k in 0..lo_end {
        let l = luminosity_of(b, k);
        if l <= 0.0 {
            continue;
        }
        let dx = b.x[k] - x;
        let dy = b.y[k] - y;
        let dz = b.z[k] - z;
        let d2 = (dx * dx + dy * dy + dz * dz) / au2;
        s += l / d2.max(1e-12);
    }
    for k in hi_start..n {
        let l = luminosity_of(b, k);
        if l <= 0.0 {
            continue;
        }
        let dx = b.x[k] - x;
        let dy = b.y[k] - y;
        let dz = b.z[k] - z;
        let d2 = (dx * dx + dy * dy + dz * dz) / au2;
        s += l / d2.max(1e-12);
    }
    s
}

/// Equilibrium temperature in K for a body with Bond albedo `a` receiving
/// flux `s` (L☉ / AU²): T = 278.6 K · (s (1 − a))^¼, no greenhouse.
#[inline]
pub fn equilibrium_temp_albedo(s: f64, albedo: f64) -> f64 {
    278.6 * (s * (1.0 - albedo).max(0.0)).powf(0.25)
}

/// Equilibrium temperature for an Earth-like Bond albedo (0.3): 255 K at
/// Earth's insolation. Use `equilibrium_temp_albedo` for other albedos.
#[inline]
pub fn equilibrium_temp(s: f64) -> f64 {
    equilibrium_temp_albedo(s, 0.3)
}

/// Luminosity-weighted effective temperature of the light reaching `(x, y)`
/// (used to choose the habitable-zone limits). 5780 K if nothing shines.
pub fn stellar_flux_teff(b: &Bodies, x: f64, y: f64, skip: usize) -> f64 {
    let au2 = au_in_gm() * au_in_gm();
    let z = if skip < b.len() { b.z[skip] } else { 0.0 };
    let (mut sw, mut st) = (0.0, 0.0);
    for k in 0..b.len() {
        if k == skip {
            continue;
        }
        let l = luminosity_of(b, k);
        if l <= 0.0 {
            continue;
        }
        let dx = b.x[k] - x;
        let dy = b.y[k] - y;
        let dz = b.z[k] - z;
        let f = l / ((dx * dx + dy * dy + dz * dz) / au2).max(1e-12);
        sw += f;
        st += f * temperature_of(b, k);
    }
    if sw > 0.0 { st / sw } else { 5780.0 }
}

/// How strongly black hole `i` is being fed, 0..1 (drives its accretion disk).
/// 1 while a bound donor overflows its Roche lobe onto it, 0.5 for a hole
/// orbited closely by a very luminous (wind-losing) star, otherwise 0 — an
/// isolated hole has no luminous disk.
pub fn accretion_level(b: &Bodies, i: usize) -> f64 {
    if i >= b.len() || b.kind[i] != BodyKind::BlackHole {
        return 0.0;
    }
    let au = au_in_gm();
    let mut level: f64 = 0.0;
    for k in 0..b.len() {
        if k == i || b.dead[k] || b.kind[k] != BodyKind::Star {
            continue;
        }
        let dx = b.x[k] - b.x[i];
        let dy = b.y[k] - b.y[i];
        let dz = b.z[k] - b.z[i];
        let d = (dx * dx + dy * dy + dz * dz).sqrt();
        if k < b.rlof.len() && b.rlof[k] && d < 1e4 * b.r[i].max(1e-12) + 50.0 * au {
            return 1.0;
        }
        if d < 100.0 * au && luminosity_of(b, k) > 1e4 {
            level = level.max(0.5);
        }
    }
    level
}

/// Direction of the total angular momentum of the matter around black hole
/// `i`, in world axes: the plane an accretion disk would settle into.
///
/// A disk forms from the gas that falls in, so its plane is perpendicular to
/// the summed `m (r - r_i) x (v - v_i)` of the surrounding matter. Mass
/// weighting makes it follow the orbiting stars and planets rather than the
/// (much lighter, far more numerous) belt tracers, and because the result is
/// a *world* vector the renderer can let the disk turn with the camera
/// instead of fixing it to the screen.
///
/// Only matter within `1000 AU` counts: the belt of a host half a light-day
/// away has no business deciding the orientation of a hole in the middle of
/// the system.
///
/// Returns `[0, 0, 1]` when there is nothing to average over (an isolated
/// hole) or when the sum is degenerate (purely radial infall, where the
/// angular momentum cancels exactly).
pub fn disk_normal(b: &Bodies, i: usize) -> [f64; 3] {
    let fallback = [0.0, 0.0, 1.0];
    if i >= b.len() {
        return fallback;
    }
    let r_max = 1000.0 * au_in_gm();
    let (mut lx, mut ly, mut lz) = (0.0, 0.0, 0.0);
    // Sum of the magnitudes, to notice when the vector sum cancels.
    let mut scale = 0.0;
    for k in 0..b.len() {
        if k == i || b.dead[k] || !(b.m[k] > 0.0) {
            continue;
        }
        let dx = b.x[k] - b.x[i];
        let dy = b.y[k] - b.y[i];
        let dz = b.z[k] - b.z[i];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 > r_max * r_max || !(d2 > 0.0) || !d2.is_finite() {
            continue;
        }
        let dvx = b.vx[k] - b.vx[i];
        let dvy = b.vy[k] - b.vy[i];
        let dvz = b.vz[k] - b.vz[i];
        let m = b.m[k];
        lx += m * (dy * dvz - dz * dvy);
        ly += m * (dz * dvx - dx * dvz);
        lz += m * (dx * dvy - dy * dvx);
        scale += m * d2.sqrt() * (dvx * dvx + dvy * dvy + dvz * dvz).sqrt();
    }
    let l = (lx * lx + ly * ly + lz * lz).sqrt();
    if !l.is_finite() || !(l > 1e-9 * scale) || !(l > 0.0) {
        return fallback;
    }
    [lx / l, ly / l, lz / l]
}

/// Hill radius of body `i` around host `h`, in simulation units.
#[inline]
pub fn hill_radius(b: &Bodies, i: usize, h: usize) -> f64 {
    let dx = b.x[i] - b.x[h];
    let dy = b.y[i] - b.y[h];
    let dz = b.z[i] - b.z[h];
    (dx * dx + dy * dy + dz * dz).sqrt() * (b.m[i] / (3.0 * b.m[h])).cbrt()
}

/// Shift every body so the centre of mass sits at the origin with zero total
/// momentum. `_px` / `_py` (the leapfrog's previous-position buffers) are also
/// reset so the next step does not see a spurious velocity kick from the
/// shift.
pub fn recenter_com(b: &mut Bodies) {
    let n = b.len();
    if n == 0 {
        return;
    }
    let (mut mt, mut cx, mut cy, mut cz, mut px, mut py, mut pz) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        mt += b.m[i];
        cx += b.m[i] * b.x[i];
        cy += b.m[i] * b.y[i];
        cz += b.m[i] * b.z[i];
        px += b.m[i] * b.vx[i];
        py += b.m[i] * b.vy[i];
        pz += b.m[i] * b.vz[i];
    }
    if mt <= 0.0 {
        return;
    }
    cx /= mt;
    cy /= mt;
    cz /= mt;
    px /= mt;
    py /= mt;
    pz /= mt;
    for i in 0..n {
        b.x[i] -= cx;
        b.y[i] -= cy;
        b.z[i] -= cz;
        b._px[i] = b.x[i];
        b._py[i] = b.y[i];
        b._pz[i] = b.z[i];
        b.vx[i] -= px;
        b.vy[i] -= py;
        b.vz[i] -= pz;
    }
}
