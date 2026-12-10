//! Unit tests for the equilibrium-tide module.
//!
//! Coverage map:
//!   * Physics:  decay + spin-up, mass scaling, cutoff, outward migration,
//!               synchronous lock, eccentricity damping, Hut 1981 rate,
//!               L conservation, integrator linearity, per-step clamp
//!               (positive and negative).
//!   * Guards:   n < 2, dead planet, non-Planet body, missing parent,
//!               out-of-bounds parent, dead host, non-host parent kind,
//!               zero/NaN host radius, inside host, sub-host a, unbound
//!               orbit, zero-mass planet.
//!   * Misc:     DwarfPlanet is *not* acted on (loop filters on Planet);
//!               two-planet independence; unrelated bodies untouched.

use super::shared::*;
use crate::physics::tides::{
    TIDAL_BOOST, TIDAL_K2_Q_ROCKY_PHYSICAL, TIDAL_K2_STAR, TIDAL_Q_STAR, corotation_spin,
    despin_time_gyr, lock_despun_planets, spin_for_period, tidal_dissipation,
};
use crate::physics::*;

// ─────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────

/// Sun + a planet on a circular orbit at `a_au`.
///
/// The planet's spin is set to the synchronous value, because a close-in
/// planet is tidally locked in practice. That matters for the tests: with
/// `Ω_planet > n` the tide the planet raises on the *star* would drive the
/// orbit **outward**, which would mask the host tide these tests are about.
/// Leaving the spin at the model's lazy default (a 10 h day for giants) makes
/// a hot Jupiter migrate outward until it synchronises. `fast_rotator_
/// migrates_outward` drives the *host* spin instead, and
/// `synchronous_orbit_unchanged` locks both bodies.
///
/// μ = G·(M_* + m_p) is used for the orbital velocity so the orbit is
/// truly circular: a_sma = r exactly, which makes the Hut-rate and
/// synchronous-lock tests well-posed.
fn setup_hot_jupiter(planet_mass: f64, a_au: f64) -> (Bodies, usize, usize) {
    let mut b = Bodies::with_capacity(2);
    let star = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.r[star] = R_SUN_GM;
    let a0 = a_au * au_in_gm();
    let v = (G * (b.m[star] + planet_mass) / a0).sqrt();
    let planet = b.push(a0, 0.0, 0.0, v, planet_mass, BodyKind::Planet);
    b.spin[planet] = synchronous_spin(&b, star, planet);
    b.parent_cache = vec![None, Some(star)];
    b.parent_cache_valid = true;
    (b, star, planet)
}

/// Spin angular momentum that puts `child` into corotation with its orbit
/// about `host` (Ω = n), in the same units as `Bodies::spin`.
///
/// Uses the *current* separation as the orbital radius, so it is exact only
/// for the circular fixtures here. On an eccentric orbit it must be given that
/// orbit's semi-major axis instead, or the planet tide comes out non-zero and
/// pushes the orbit (this is how `two_planets_decay_independently` used to
/// fail).
fn synchronous_spin(b: &Bodies, host: usize, child: usize) -> f64 {
    let dx = b.x[child] - b.x[host];
    let dy = b.y[child] - b.y[host];
    let a = dx.hypot(dy).max(1e-12);
    let n = (G * (b.m[host] + b.m[child]) / (a * a * a)).sqrt();
    let k = match b.kind[child] {
        BodyKind::Star => 0.1,
        BodyKind::BrownDwarf => 0.15,
        _ => 0.3,
    };
    k * b.m[child] * b.r[child] * b.r[child] * n
}

/// Generic host-of-arbitrary-kind with a planet on a circular orbit.
///
/// The planet starts at corotation, like `setup_hot_jupiter`, so only the
/// tide it raises on the host is active.
fn setup_host_planet(
    host_kind: BodyKind,
    host_mass: f64,
    host_r: f64,
    planet_mass: f64,
    a_au: f64,
) -> (Bodies, usize, usize) {
    let mut b = Bodies::with_capacity(2);
    let host = b.push(0.0, 0.0, 0.0, 0.0, host_mass, host_kind);
    b.r[host] = host_r;
    let a0 = a_au * au_in_gm();
    let v = (G * (host_mass + planet_mass) / a0).sqrt();
    let planet = b.push(a0, 0.0, 0.0, v, planet_mass, BodyKind::Planet);
    b.spin[planet] = synchronous_spin(&b, host, planet);
    b.parent_cache = vec![None, Some(host)];
    b.parent_cache_valid = true;
    (b, host, planet)
}

/// Specific-angular-momentum magnitude `|r × v|` from the host to `planet`,
/// weighted by reduced mass, plus *both* spins in code units.
///
/// Both are needed: `tidal_dissipation` runs a tide in each direction, so the
/// host's bulge takes L from the orbit into the host spin, and the planet's
/// bulge (when it is not synchronous) takes L into the planet's spin. Leaving
/// the planet term out shows up as a spurious ~1e-7 drift per 10⁴ steps.
fn total_angular_momentum(b: &Bodies, host: usize, planet: usize) -> f64 {
    let dx = b.x[planet] - b.x[host];
    let dy = b.y[planet] - b.y[host];
    let dvx = b.vx[planet] - b.vx[host];
    let dvy = b.vy[planet] - b.vy[host];
    let m_h = b.m[host];
    let m_p = b.m[planet];
    let mu_red = m_h * m_p / (m_h + m_p);
    let l_orb = mu_red * (dx * dvy - dy * dvx);
    l_orb + b.spin[host] + b.spin[planet]
}

/// Semi-major axis (in code units) from vis-viva, relative to `host`.
fn semimajor_axis(b: &Bodies, host: usize, planet: usize) -> f64 {
    let dx = b.x[planet] - b.x[host];
    let dy = b.y[planet] - b.y[host];
    let dvx = b.vx[planet] - b.vx[host];
    let dvy = b.vy[planet] - b.vy[host];
    let r = (dx * dx + dy * dy).sqrt();
    let v2 = dvx * dvx + dvy * dvy;
    let mu = G * (b.m[host] + b.m[planet]);
    -mu / (v2 - 2.0 * mu / r)
}

/// Eccentricity from the eccentricity vector.
fn eccentricity(b: &Bodies, host: usize, planet: usize) -> f64 {
    let dx = b.x[planet] - b.x[host];
    let dy = b.y[planet] - b.y[host];
    let dvx = b.vx[planet] - b.vx[host];
    let dvy = b.vy[planet] - b.vy[host];
    let r = (dx * dx + dy * dy).sqrt();
    let v2 = dvx * dvx + dvy * dvy;
    let mu = G * (b.m[host] + b.m[planet]);
    let energy = 0.5 * v2 - mu / r;
    let h = dx * dvy - dy * dvx;
    (1.0 + 2.0 * energy * h * h / (mu * mu)).max(0.0).sqrt()
}

/// Compact read of the phase-space state, used to assert "no change."
fn snapshot(b: &Bodies, i: usize) -> (f64, f64, f64, f64, f64) {
    (b.x[i], b.y[i], b.vx[i], b.vy[i], b.spin[i])
}

// ─────────────────────────────────────────────────────────────────────────
// Baseline physics
// ─────────────────────────────────────────────────────────────────────────

#[test]
fn hot_jupiter_decays_and_spins_up_host() {
    let _mode = accelerated();
    let (mut b, star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    let v0 = b.vx[planet].hypot(b.vy[planet]);
    let spin0 = b.spin[star];

    for _ in 0..20_000 {
        tidal_dissipation(&mut b, DT);
    }

    let v1 = b.vx[planet].hypot(b.vy[planet]);
    assert!(v1 < v0, "planet velocity should shrink: {v0} -> {v1}");
    assert!(b.spin[star] > spin0, "host should spin up");
}

#[test]
fn earth_mass_barely_feels_tides() {
    let _mode = accelerated();
    // Rate ∝ q = m_p/m_*, so 1 M⊕ vs 1 M_J is a ~10⁻³ suppression.
    let (mut b, _star, planet) = setup_hot_jupiter(1.0, 0.02);
    let v0 = b.vx[planet].hypot(b.vy[planet]);
    for _ in 0..20_000 {
        tidal_dissipation(&mut b, DT);
    }
    let v1 = b.vx[planet].hypot(b.vy[planet]);
    let rel = (v1 - v0).abs() / v0;
    assert!(rel < 1e-5, "Earth-mass planet should barely change: {rel}");
}

#[test]
fn distant_planet_unchanged() {
    let _mode = accelerated();
    // 1 AU is far outside 50 R∗; the squared-distance early-out fires.
    let (mut b, _star, planet) = setup_hot_jupiter(JUPITER_MASS, 1.0);
    let v0 = b.vy[planet];
    for _ in 0..1_000 {
        tidal_dissipation(&mut b, DT);
    }
    assert_eq!(b.vy[planet], v0, "distant planet must be untouched");
}

// ─────────────────────────────────────────────────────────────────────────
// Structural guards — every early-`continue`
// ─────────────────────────────────────────────────────────────────────────

#[test]
fn empty_and_single_body_do_nothing() {
    let mut b = Bodies::with_capacity(1);
    tidal_dissipation(&mut b, DT); // n = 0
    let s = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let v = b.vy[s];
    tidal_dissipation(&mut b, DT); // n = 1
    assert_eq!(b.vy[s], v);
}

#[test]
fn dead_planet_skipped() {
    let (mut b, _star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    b.dead[planet] = true;
    let v0 = b.vy[planet];
    tidal_dissipation(&mut b, DT);
    assert_eq!(b.vy[planet], v0);
}

#[test]
fn non_planet_body_skipped() {
    // A star with a parent cached to another star must be skipped: the
    // outer loop only iterates BodyKind::Planet.
    let mut b = Bodies::with_capacity(2);
    let s0 = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let s1 = b.push(au_in_gm(), 0.0, 0.0, 1.0, M_SUN_ME, BodyKind::Star);
    b.r[s0] = R_SUN_GM;
    b.r[s1] = R_SUN_GM;
    b.parent_cache = vec![None, Some(s0)];
    b.parent_cache_valid = true;
    let v0 = b.vy[s1];
    tidal_dissipation(&mut b, DT);
    assert_eq!(b.vy[s1], v0);
}

#[test]
fn dwarf_planet_not_acted_on() {
    // Loop filters on `BodyKind::Planet`; DwarfPlanet is intentionally
    // excluded (Pluto-class bodies raise negligible tides).
    let mut b = Bodies::with_capacity(2);
    let star = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.r[star] = R_SUN_GM;
    let a0 = 0.02 * au_in_gm();
    let v = (G * b.m[star] / a0).sqrt();
    let dp = b.push(a0, 0.0, 0.0, v, JUPITER_MASS, BodyKind::DwarfPlanet);
    b.parent_cache = vec![None, Some(star)];
    b.parent_cache_valid = true;
    let v0 = b.vy[dp];
    for _ in 0..100 {
        tidal_dissipation(&mut b, DT);
    }
    assert_eq!(b.vy[dp], v0, "DwarfPlanet must be skipped");
}

#[test]
fn missing_parent_skipped() {
    let (mut b, _star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    b.parent_cache[planet] = None;
    let v0 = b.vy[planet];
    tidal_dissipation(&mut b, DT);
    assert_eq!(b.vy[planet], v0);
}

#[test]
fn out_of_bounds_parent_skipped() {
    let (mut b, _star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    b.parent_cache[planet] = Some(9999);
    let v0 = b.vy[planet];
    tidal_dissipation(&mut b, DT);
    assert_eq!(b.vy[planet], v0);
}

#[test]
fn dead_host_skipped() {
    let (mut b, star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    b.dead[star] = true;
    let v0 = b.vy[planet];
    tidal_dissipation(&mut b, DT);
    assert_eq!(b.vy[planet], v0);
}

#[test]
fn non_host_kind_parent_skipped() {
    // A tidal host is a star, brown dwarf, white dwarf, neutron star, black
    // hole — or a planet (planet–moon tides). A dwarf planet is none of
    // those, so the pair must be left alone.
    let mut b = Bodies::with_capacity(2);
    let p0 = b.push(0.0, 0.0, 0.0, 0.0, JUPITER_MASS, BodyKind::DwarfPlanet);
    b.r[p0] = R_SUN_GM;
    let a0 = 0.02 * au_in_gm();
    let v = (G * b.m[p0] / a0).sqrt();
    let p1 = b.push(a0, 0.0, 0.0, v, JUPITER_MASS, BodyKind::Planet);
    b.parent_cache = vec![None, Some(p0)];
    b.parent_cache_valid = true;
    let v0 = b.vy[p1];
    tidal_dissipation(&mut b, DT);
    assert_eq!(b.vy[p1], v0);
}

#[test]
fn zero_host_radius_skipped() {
    let (mut b, star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    b.r[star] = 0.0;
    let v0 = b.vy[planet];
    tidal_dissipation(&mut b, DT);
    assert_eq!(b.vy[planet], v0);
}

#[test]
fn non_finite_host_radius_skipped() {
    let (mut b, star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    b.r[star] = f64::NAN;
    let v0 = b.vy[planet];
    tidal_dissipation(&mut b, DT);
    assert_eq!(b.vy[planet], v0);
}

#[test]
fn planet_inside_host_skipped() {
    // r ≤ r_host: collision logic owns this, tides must not run.
    let (mut b, star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    b.x[planet] = b.r[star];
    b.y[planet] = 0.0;
    let v0 = b.vy[planet];
    tidal_dissipation(&mut b, DT);
    assert_eq!(b.vy[planet], v0);
}

#[test]
fn sub_host_semimajor_axis_skipped() {
    // r > r_host but the bound orbit itself has a < r_host (plunging
    // orbit). The code must defer to collision handling.
    let (mut b, star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    b.x[planet] = 1.5 * b.r[star];
    b.y[planet] = 0.0;
    let v_circ = (G * b.m[star] / (1.5 * b.r[star])).sqrt();
    b.vx[planet] = 0.0;
    b.vy[planet] = 0.5 * v_circ;

    let a = semimajor_axis(&b, star, planet);
    assert!(
        a < b.r[star],
        "setup error: a = {a} should be < r_host = {}",
        b.r[star]
    );

    let v0 = b.vy[planet];
    tidal_dissipation(&mut b, DT);
    assert_eq!(b.vy[planet], v0, "orbit with a < r_host must be skipped");
}

#[test]
fn hyperbolic_orbit_skipped() {
    // Energy ≥ 0 → no bound orbit → no tide.
    let (mut b, star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    let r = b.x[planet].hypot(b.y[planet]);
    let v_esc = (2.0 * G * b.m[star] / r).sqrt();
    b.vx[planet] = 0.0;
    b.vy[planet] = 1.5 * v_esc;
    let v0 = b.vy[planet];
    tidal_dissipation(&mut b, DT);
    assert_eq!(b.vy[planet], v0);
}

#[test]
fn zero_mass_planet_skipped() {
    // q = 0 → rate = 0 → no update.
    let (mut b, _star, planet) = setup_hot_jupiter(0.0, 0.02);
    let v0 = b.vy[planet];
    tidal_dissipation(&mut b, DT);
    assert_eq!(b.vy[planet], v0);
}

// ─────────────────────────────────────────────────────────────────────────
// Sign flip: fast rotator, synchronous lock
// ─────────────────────────────────────────────────────────────────────────

#[test]
fn fast_rotator_migrates_outward() {
    let _mode = accelerated();
    // Ω = 4 n → decay factor = −3.  Planet gains v_t, host loses spin.
    let (mut b, star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    let inertia = 0.1 * b.m[star] * b.r[star] * b.r[star]; // k = 0.1 for a star
    let r = b.x[planet].hypot(b.y[planet]);
    let n = (G * (b.m[star] + b.m[planet]) / r.powi(3)).sqrt();
    b.spin[star] = inertia * 4.0 * n;

    let v0 = b.vx[planet].hypot(b.vy[planet]);
    let spin0 = b.spin[star];
    for _ in 0..5_000 {
        tidal_dissipation(&mut b, DT);
    }
    let v1 = b.vx[planet].hypot(b.vy[planet]);
    assert!(
        v1 > v0,
        "fast rotator must drive outward migration: {v0} -> {v1}"
    );
    assert!(
        b.spin[star] < spin0,
        "host spin must decrease to feed the orbit"
    );
}

#[test]
fn synchronous_orbit_unchanged() {
    let _mode = accelerated();
    // Both bodies tidally locked (Ω_host = Ω_planet = n) → neither bulge
    // lags → no evolution. The planet is already synchronous from the
    // fixture; the host spin is what this test sets.
    let (mut b, star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    let inertia = 0.1 * b.m[star] * b.r[star] * b.r[star];
    let r = b.x[planet].hypot(b.y[planet]);
    let n = (G * (b.m[star] + b.m[planet]) / r.powi(3)).sqrt();
    b.spin[star] = inertia * n;

    let v0 = b.vy[planet];
    let s0 = b.spin[star];
    let sp0 = b.spin[planet];
    for _ in 0..1_000 {
        tidal_dissipation(&mut b, DT);
    }
    let rel_v = (b.vy[planet] - v0).abs() / v0.abs();
    let rel_s = (b.spin[star] - s0).abs() / s0.abs();
    assert!(
        rel_v < 1e-12,
        "synchronous orbit must not evolve: rel_v = {rel_v}"
    );
    assert!(
        rel_s < 1e-12,
        "synchronous spin must not evolve: rel_s = {rel_s}"
    );
    assert!(
        (b.spin[planet] - sp0).abs() <= 1e-12 * sp0.abs(),
        "synchronous planet spin must not evolve: {} -> {}",
        sp0,
        b.spin[planet]
    );
}

// ─────────────────────────────────────────────────────────────────────────
// Conservation, Hut 1981 rate, clamp, linearity
// ─────────────────────────────────────────────────────────────────────────

#[test]
fn total_angular_momentum_conserved() {
    let _mode = accelerated();
    let (mut b, star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    let l0 = total_angular_momentum(&b, star, planet);
    for _ in 0..10_000 {
        tidal_dissipation(&mut b, DT);
    }
    let l1 = total_angular_momentum(&b, star, planet);
    let rel = (l1 - l0).abs() / l0.abs();
    // Per-step cancellation is exact; only fp rounding accumulates.
    assert!(rel < 1e-10, "L must be conserved to fp precision: {rel}");
}

/// An inclined orbit must exchange angular momentum along the orbit normal,
/// not +z. The vector total (orbit plus all spin components) stays conserved,
/// and the host's spin acquires x/y components.
#[test]
fn inclined_tide_conserves_vector_angular_momentum() {
    let _mode = accelerated();
    let mut b = Bodies::with_capacity(2);
    let star = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.r[star] = R_SUN_GM;
    let a = 0.02 * au_in_gm();
    let inc = 40f64.to_radians();
    let v = (G * (b.m[star] + JUPITER_MASS) / a).sqrt();
    let planet = b.push(a, 0.0, 0.0, v * inc.cos(), JUPITER_MASS, BodyKind::Planet);
    b.vz[planet] = v * inc.sin();
    b.parent_cache = vec![None, Some(star)];
    b.parent_cache_valid = true;

    // r = (a, 0, 0), v = (0, v cos i, v sin i).
    let h_hat = [0.0, -inc.sin(), inc.cos()];
    let spin_p = corotation_spin(&b, star, planet, a);
    b.set_spin_vec(
        planet,
        [spin_p * h_hat[0], spin_p * h_hat[1], spin_p * h_hat[2]],
    );
    b.pole[planet] = Some(h_hat);

    let l0 = total_angular_momentum_vec(&b);
    for _ in 0..20_000 {
        tidal_dissipation(&mut b, DT);
    }
    let l1 = total_angular_momentum_vec(&b);
    let diff = ((l1[0] - l0[0]).powi(2) + (l1[1] - l0[1]).powi(2) + (l1[2] - l0[2]).powi(2)).sqrt();
    let scale = (l0[0] * l0[0] + l0[1] * l0[1] + l0[2] * l0[2])
        .sqrt()
        .max(1.0);
    assert!(
        diff / scale < 1e-9,
        "vector L drifted by {:.3e} (relative {:.3e})",
        diff,
        diff / scale
    );
    assert!(
        b.spin_mag(star) > 0.0,
        "the host tide must spin the star up"
    );
    assert!(
        b.spin_x[star].abs() + b.spin_y[star].abs() > 0.0,
        "a tilted orbit must torque the host off the z axis"
    );
}

#[test]
fn one_step_matches_hut_rate() {
    let _mode = accelerated();
    let (mut b, star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);

    let dx = b.x[planet] - b.x[star];
    let dy = b.y[planet] - b.y[star];
    let r = (dx * dx + dy * dy).sqrt();
    let dvx = b.vx[planet] - b.vx[star];
    let dvy = b.vy[planet] - b.vy[star];
    let m_h = b.m[star];
    let m_p = b.m[planet];
    let mu = G * (m_h + m_p);
    let v2 = dvx * dvx + dvy * dvy;
    let energy = 0.5 * v2 - mu / r;
    let a_sma = -mu / (2.0 * energy);

    let k2q_45 = 4.5 * TIDAL_K2_STAR * TIDAL_BOOST / TIDAL_Q_STAR;
    let q = m_p / m_h;
    let ratio = b.r[star] / a_sma;
    let ratio5 = ratio * ratio * ratio * ratio * ratio;
    let n_mean = (mu / (a_sma * a_sma * a_sma)).sqrt();
    let inv_tf = k2q_45 * q * (1.0 + q) * ratio5 * n_mean;

    let frac = (inv_tf * DT).clamp(-0.05, 0.05);
    let v_t = dvy;
    let new_vt_pred = v_t * (1.0 - 0.5 * frac);

    tidal_dissipation(&mut b, DT);
    // The kick is applied to the *relative* velocity and shared between the
    // masses (`share_relative_kick`), so compare the relative tangential
    // component, not the planet's absolute velocity.
    let vt_obs = b.vy[planet] - b.vy[star];

    let rel_err = (vt_obs - new_vt_pred).abs() / new_vt_pred.abs();
    // 1e-9, not fp-exact: the planet's own tide is suppressed only to the
    // extent that its spin is synchronous (Ω_p/n differs from 1 in the last
    // bits), which leaks ~1e-11 into the tangential speed. The Hut
    // coefficient is still pinned to nine digits.
    assert!(
        rel_err < 1e-9,
        "single-step v_t mismatch: pred {new_vt_pred}, obs {vt_obs}, rel_err {rel_err:e}"
    );
}

#[test]
fn per_step_change_capped_for_huge_dt() {
    let _mode = accelerated();
    // Absurd dt must still respect the ±5% per-step clamp (TIDAL_MAX_FRAC).
    let (mut b, _star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    let v0 = b.vx[planet].hypot(b.vy[planet]);
    tidal_dissipation(&mut b, DT * 1e6);
    let v1 = b.vx[planet].hypot(b.vy[planet]);
    let rel = (v0 - v1) / v0;
    assert!(rel < 0.06, "positive clamp should cap change: rel = {rel}");
}

#[test]
fn negative_frac_clamped_for_huge_spin() {
    let _mode = accelerated();
    // Fast rotator with absurd spin + huge dt: the negative clamp must
    // fire, and the velocity must not blow up.
    let (mut b, star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    let inertia = 0.1 * b.m[star] * b.r[star] * b.r[star];
    let r = b.x[planet].hypot(b.y[planet]);
    let n = (G * (b.m[star] + b.m[planet]) / r.powi(3)).sqrt();
    b.spin[star] = inertia * 1e6 * n; // Ω = 10⁶ n

    let v0 = b.vx[planet].hypot(b.vy[planet]);
    tidal_dissipation(&mut b, DT * 1e6);
    let v1 = b.vx[planet].hypot(b.vy[planet]);
    let rel = (v1 - v0).abs() / v0;
    assert!(rel < 0.10, "negative clamp must cap change: rel = {rel}");
}

#[test]
fn accumulation_is_linear_in_steps() {
    let _mode = accelerated();
    // Two integrations with equal total step should agree to fp precision
    // (the per-step update is O(frac); a single vs. two half-steps differ
    // only at O(frac²), well below the tolerance).
    let (mut a, _sa, pa) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    let (mut b, _sb, pb) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    for _ in 0..1_000 {
        tidal_dissipation(&mut a, DT);
    }
    for _ in 0..2_000 {
        tidal_dissipation(&mut b, DT * 0.5);
    }
    let va = a.vx[pa].hypot(a.vy[pa]);
    let vb = b.vx[pb].hypot(b.vy[pb]);
    let rel = (va - vb).abs() / va;
    assert!(rel < 1e-6, "integrator should be ≈linear in dt: {rel}");
}

// ─────────────────────────────────────────────────────────────────────────
// Eccentricity damping
// ─────────────────────────────────────────────────────────────────────────

#[test]
fn eccentric_orbit_circularizes() {
    let _mode = accelerated();
    // Circular setup then boost v_t by 15% → e ≈ 0.32. Tides should reduce e.
    let (mut b, star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    // Circularisation needs the orbit to be *integrated*: damping the
    // velocity at a fixed position is not a circularisation. Give the planet
    // its own (fast) spin back — the bulge the star raises on the planet is
    // the channel that damps eccentricity — and run the full step loop.
    b.spin[planet] = 0.0;
    let v_circ = b.vy[planet];
    b.vy[planet] = 1.15 * v_circ;
    b.vx[planet] = 0.10 * v_circ;
    compute_accel(&mut b);

    let e0 = eccentricity(&b, star, planet);
    assert!(
        e0 > 0.2,
        "setup did not yield suitable eccentricity: e0 = {e0}"
    );

    for _ in 0..20_000 {
        advance(&mut b, DT);
    }
    let e1 = eccentricity(&b, star, planet);
    assert!(e1 < e0, "eccentricity must decrease: {e0} -> {e1}");
}

/// The young Earth–Moon pair: Earth spinning in 3.7 h, ~4× the Moon's mean
/// motion at 4.7 R⊕, and a synchronously rotating Moon at e = 0.1. Hut's
/// eccentricity tide circularises it: the Moon's own radial tide (still
/// active at Ω = n) outweighs the excitation by Earth's fast-spin tide,
/// which only acts above Ω/n = 18/11. Scaling the radial damping by the
/// orbit term `1 − Ω/n` instead switched the Moon's tide off and turned
/// Earth's into a pump, driving newborn Moons to e ≈ 0.6.
#[test]
fn fast_spinning_planet_does_not_pump_a_synchronous_moons_eccentricity() {
    let _mode = accelerated();
    let mut b = Bodies::with_capacity(2);
    let earth = b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.r[earth] = R_EARTH_GM;
    b.spin[earth] = spin_for_period(BodyKind::Planet, 1.0, R_EARTH_GM, 3.7 * 3600.0);
    let (a, e0) = (4.7 * R_EARTH_GM, 0.1);
    let m_moon = 0.0123;
    let mu = G * (1.0 + m_moon);
    let rp = a * (1.0 - e0);
    let vp = (mu * (1.0 + e0) / rp).sqrt();
    let moon = b.push(rp, 0.0, 0.0, vp, m_moon, BodyKind::Planet);
    b.r[moon] = 1.7374e-3;
    let period = std::f64::consts::TAU * (a * a * a / mu).sqrt() * time_unit_s();
    b.spin[moon] = spin_for_period(BodyKind::Planet, m_moon, b.r[moon], period);
    b.parent_cache = vec![None, Some(earth)];
    b.parent_cache_valid = true;
    compute_accel(&mut b);
    let start = eccentricity(&b, earth, moon);
    for _ in 0..20_000 {
        advance(&mut b, DT);
    }
    let end = eccentricity(&b, earth, moon);
    assert!(
        end < start,
        "the tide pumped the Moon's eccentricity: {start:.4} -> {end:.4}"
    );
}

// ─────────────────────────────────────────────────────────────────────────
// Host inertia, multiple planets, unrelated bodies
// ─────────────────────────────────────────────────────────────────────────

#[test]
fn host_inertia_affects_first_step_decay() {
    let _mode = accelerated();
    // Same L_spin on hosts of different k gives different Ω/n, hence a
    // different decay factor. For k_star = 0.1, k_bd = 0.15 and
    // L_spin = I_star · 0.5 n:
    //   Ω_star = 0.5 n   → decay = 0.5
    //   Ω_bd   = n / 3   → decay = 2/3
    // So Δv_star / Δv_bd = 0.75 on the first step.
    let (mut bs, ss, ps) =
        setup_host_planet(BodyKind::Star, M_SUN_ME, R_SUN_GM, JUPITER_MASS, 0.02);
    let (mut bb, sb, pb) =
        setup_host_planet(BodyKind::BrownDwarf, M_SUN_ME, R_SUN_GM, JUPITER_MASS, 0.02);

    let inertia_star = 0.1 * bs.m[ss] * bs.r[ss] * bs.r[ss];
    let r = bs.x[ps].hypot(bs.y[ps]);
    let n = (G * (bs.m[ss] + bs.m[ps]) / r.powi(3)).sqrt();
    let l_spin = inertia_star * 0.5 * n;
    bs.spin[ss] = l_spin;
    bb.spin[sb] = l_spin;

    let vs0 = bs.vy[ps];
    let vb0 = bb.vy[pb];
    tidal_dissipation(&mut bs, DT);
    tidal_dissipation(&mut bb, DT);
    let dv_s = vs0 - bs.vy[ps];
    let dv_b = vb0 - bb.vy[pb];

    let ratio = dv_s / dv_b;
    assert!(
        (ratio - 0.75).abs() < 0.02,
        "first-step decay ratio should be ≈ 0.75, got {ratio}"
    );
}

#[test]
fn two_planets_decay_independently() {
    let _mode = accelerated();
    let mut b = Bodies::with_capacity(3);
    let star = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.r[star] = R_SUN_GM;
    let a0 = 0.02 * au_in_gm();
    let v0 = (G * b.m[star] / a0).sqrt();
    // Two Jupiters at slightly different a, so their v_t differ slightly.
    let p1 = b.push(a0, 0.0, 0.0, v0, JUPITER_MASS, BodyKind::Planet);
    let v2 = (G * b.m[star] / (a0 * 1.1)).sqrt();
    let p2 = b.push(0.0, a0 * 1.1, -v2, 0.0, JUPITER_MASS, BodyKind::Planet);
    // Both tidally locked, so only the host tide acts on each orbit.
    b.spin[p1] = synchronous_spin(&b, star, p1);
    b.spin[p2] = synchronous_spin(&b, star, p2);
    b.parent_cache = vec![None, Some(star), Some(star)];
    b.parent_cache_valid = true;

    let rel = |b: &Bodies, i: usize| (b.vx[i] - b.vx[star]).hypot(b.vy[i] - b.vy[star]);
    let v1_0 = rel(&b, p1);
    let v2_0 = rel(&b, p2);
    let spin0 = b.spin[star];
    for _ in 0..1_000 {
        tidal_dissipation(&mut b, DT);
    }
    let v1_1 = rel(&b, p1);
    let v2_1 = rel(&b, p2);
    assert!(v1_1 < v1_0);
    assert!(v2_1 < v2_0);
    assert!(b.spin[star] > spin0, "both planets must feed the same spin");
}

/// The app's default mode is *physical*: every boost is 1. This test pins
/// that default and the size of the switch, because the realism of every
/// other tidal number depends on it. Physical mode must be exactly
/// `TIDAL_BOOST` times slower than the accelerated demo mode.
#[test]
fn physical_mode_is_the_default_and_much_slower() {
    let decay = |mode: SimMode| {
        let _mode = mode;
        let (mut b, _star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
        let v0 = b.vy[planet];
        for _ in 0..200 {
            tidal_dissipation(&mut b, DT);
        }
        (v0 - b.vy[planet]) / v0
    };
    // Read the mode with every flipping test quiesced, so a test that holds
    // the guard in another thread cannot be observed here.
    assert!(resting_mode(), "the app must start in physical mode");
    let phys = decay(physical());
    let boosted = decay(accelerated());
    assert!(phys > 0.0, "physical tides must still act: {phys}");
    assert!(boosted > 0.0, "accelerated tides must act: {boosted}");
    let ratio = boosted / phys;
    // 0.5 %, not exact: over 200 steps the *physical* decay is a relative
    // change of ~5e-12, close to the accumulated rounding of the velocity
    // itself, so the ratio is fp-limited (measured 999 237 vs 1 000 000).
    assert!(
        (ratio / TIDAL_BOOST - 1.0).abs() < 5e-3,
        "boost ratio {ratio} should be TIDAL_BOOST = {TIDAL_BOOST}"
    );
}

/// The physical rocky `k2/Q` is calibrated, not guessed: it must reproduce the
/// observed present-day lunar recession (3.8 cm/yr) through the model's own
/// Hut-rate formula. The model's live tide stops at 50 R⊕ (the present Moon is
/// at 60.3), so this is an analytic anchor for the constant, not a `tide_pair`
/// integration.
#[test]
fn physical_rocky_tide_matches_the_lunar_recession() {
    let a = 60.3 * R_EARTH_GM;
    let q = 0.0123; // Moon / Earth
    let mu = G * (1.0 + q);
    let n = (mu / (a * a * a)).sqrt();
    let omega = std::f64::consts::TAU / (86164.0 / time_unit_s());
    let rate = 4.5 * TIDAL_K2_Q_ROCKY_PHYSICAL * q * (1.0 + q) * (R_EARTH_GM / a).powi(5) * n;
    let da_dt = a * rate * (omega / n - 1.0); // Gm per time unit
    let cm_per_year = da_dt * 1e11 * 3.155_76e7 / time_unit_s();
    assert!(
        (3.0..=4.6).contains(&cm_per_year),
        "lunar recession {cm_per_year:.2} cm/yr"
    );
}

#[test]
fn unrelated_bodies_untouched() {
    let (mut b, _star, _planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
    let ast = b.push(10.0 * au_in_gm(), 0.0, 0.0, 0.0, 0.0, BodyKind::DwarfPlanet);
    b.parent_cache.push(None);
    let before = snapshot(&b, ast);
    for _ in 0..100 {
        tidal_dissipation(&mut b, DT);
    }
    assert_eq!(snapshot(&b, ast), before);
}

// ===========================================================================
// Spin at spawn: hot Jupiters are locked, not born spinning at 10 h
// ===========================================================================

/// The payoff, stated as a contrast. With the orbit locked, the host's tide
/// shrinks it. On the unlocked (pre-fix) state the planet's own tide drives it
/// **outward**, so it recedes until it locks and never inspirals during the
/// window you actually watch — the reason hot Jupiters looked wrong.
#[test]
fn locked_hot_jupiter_migrates_inward_an_unlocked_one_does_not() {
    let run = |locked: bool| {
        let _mode = accelerated();
        let (mut b, star, planet) = setup_hot_jupiter(JUPITER_MASS, 0.02);
        // `setup_hot_jupiter` starts the planet at corotation, which is what
        // `lock_despun_planets` now does for real systems. Setting spin to 0
        // puts it back on the 10 h birth day the old spawn path left it with.
        if !locked {
            b.spin[planet] = 0.0;
        }
        let before = orbit_info(&b, planet, star).semi_major;
        for _ in 0..4_000 {
            tidal_dissipation(&mut b, DT);
        }
        let after = orbit_info(&b, planet, star).semi_major;
        (before, after)
    };

    let (a_before, a_locked) = run(true);
    assert!(
        a_locked < a_before,
        "a locked hot Jupiter must inspiral: {a_before} -> {a_locked}"
    );

    let (a_free_before, a_free) = run(false);
    assert!(
        a_free > a_free_before,
        "an unlocked hot Jupiter recedes (the bug): {a_free_before} -> {a_free}"
    );
}

/// A solar-mass star and a planet on a circular orbit at `a_au`, with the
/// planet's **spin unset** (0.0), so `despin_time_gyr` uses the birth day the
/// tide model would give it (10 h giants, 24 h others).
fn unspent_planet(a_au: f64, m: f64) -> (Bodies, usize, usize) {
    let mut b = Bodies::with_capacity(2);
    let star = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.r[star] = R_SUN_GM;
    let a = a_au * au_in_gm();
    let v = (G * (b.m[star] + m) / a).sqrt();
    let planet = b.push(a, 0.0, 0.0, v, m, BodyKind::Planet);
    b.parent_cache = vec![None, Some(star)];
    b.parent_cache_valid = true;
    (b, star, planet)
}

/// `corotation_spin` really is synchronous: recovering Ω from `L = k m R² Ω`
/// must give `n` to floating point.
#[test]
fn corotation_spin_is_synchronous() {
    let (b, star, planet) = unspent_planet(0.02, JUPITER_MASS);
    let a = 0.02 * au_in_gm();
    let l = corotation_spin(&b, star, planet, a);
    // `inertia_factor` is 0.3 for planets.
    let omega = l / (0.3 * b.m[planet] * b.r[planet].powi(2));
    let n = (G * (b.m[star] + b.m[planet]) / (a * a * a)).sqrt();
    assert!(
        (omega / n - 1.0).abs() < 1e-12,
        "Ω/n = {} — corotation_spin is not synchronous",
        omega / n
    );
}

/// The despinning timescale has to separate the three cases the spawn rule
/// relies on: a hot Jupiter locks in ~3×10³ yr, Earth needs ~10¹¹ yr (so
/// solar tides alone never lock it), and Jupiter is effectively eternal. The
/// hot-Jupiter value was cross-checked against the SI form of the same torque
/// (τ = Ω k m a⁶ / 1.5(k₂/Q)GM²R³ = 3314 yr, vs 3350 yr in sim units) before
/// it was pinned here.
#[test]
fn despin_time_orders_planets_by_orbit() {
    let (b1, s1, p1) = unspent_planet(0.02, JUPITER_MASS);
    let hot = despin_time_gyr(&b1, s1, p1, 0.02 * au_in_gm());

    let (b2, s2, p2) = unspent_planet(1.0, 1.0);
    let earth = despin_time_gyr(&b2, s2, p2, au_in_gm());

    let (b3, s3, p3) = unspent_planet(5.2, JUPITER_MASS);
    let jupiter = despin_time_gyr(&b3, s3, p3, 5.2 * au_in_gm());

    assert!(
        (1e-7..1e-5).contains(&hot),
        "a hot Jupiter despins in ~10³ yr, got {} yr",
        hot * 1e9
    );
    assert!(
        (10.0..1e4).contains(&earth),
        "Earth's solar despinning time is ~10² Gyr, got {earth}"
    );
    assert!(
        jupiter > 1e6,
        "Jupiter must not despin within the age of the universe, got {jupiter} Gyr"
    );
    assert!(hot < earth && earth < jupiter, "timescales must order by a");
}

/// Spawning must not depend on the physical/accelerated switch, or the same
/// seed would produce different systems in the two modes.
#[test]
fn despin_time_ignores_the_simulation_mode() {
    let (b, star, planet) = unspent_planet(0.05, JUPITER_MASS);
    let a = 0.05 * au_in_gm();
    let in_physical = {
        let _mode = physical();
        despin_time_gyr(&b, star, planet, a)
    };
    let in_accelerated = {
        let _mode = accelerated();
        despin_time_gyr(&b, star, planet, a)
    };
    assert!(in_physical.is_finite());
    assert_eq!(
        in_physical, in_accelerated,
        "despinning must use the unboosted k2/Q"
    );
}

/// The hook itself: a solar-age star locks a hot Jupiter, leaves Earth (1 AU)
/// and Jupiter (5.2 AU) on their birth days, and never touches a spin that was
/// already set.
#[test]
fn lock_despun_planets_locks_close_orbits_only() {
    let mut b = Bodies::with_capacity(4);
    let star = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.r[star] = R_SUN_GM;
    b.age_gyr[star] = 4.6;
    let place = |b: &mut Bodies, a_au: f64, m: f64| {
        let a = a_au * au_in_gm();
        let v = (G * (b.m[star] + m) / a).sqrt();
        b.push(a, 0.0, 0.0, v, m, BodyKind::Planet)
    };
    let hot = place(&mut b, 0.02, JUPITER_MASS);
    let earth = place(&mut b, 1.0, 1.0);
    let jupiter = place(&mut b, 5.2, JUPITER_MASS);
    b.refresh_parent_cache();

    lock_despun_planets(&mut b);

    let want = corotation_spin(&b, star, hot, 0.02 * au_in_gm());
    assert!(
        want > 0.0 && (b.spin_mag(hot) / want - 1.0).abs() < 1e-9,
        "hot Jupiter must spawn at corotation, got {} vs {want}",
        b.spin_mag(hot)
    );
    assert_eq!(b.spin_mag(earth), 0.0, "Earth keeps its 24 h day");
    assert_eq!(b.spin_mag(jupiter), 0.0, "Jupiter keeps its 10 h day");
}

/// Tidal locking must align both the spin vector and the stored pole with the
/// orbit normal, not merely set the z component.
#[test]
fn lock_despun_aligns_the_spin_axis_with_the_orbit() {
    let mut b = Bodies::with_capacity(2);
    let star = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.r[star] = R_SUN_GM;
    b.age_gyr[star] = 4.6;
    let a = 0.02 * au_in_gm();
    let inc = 35f64.to_radians();
    let v = (G * (b.m[star] + JUPITER_MASS) / a).sqrt();
    let planet = b.push(a, 0.0, 0.0, v * inc.cos(), JUPITER_MASS, BodyKind::Planet);
    b.vz[planet] = v * inc.sin();
    b.pole[planet] = Some([0.0, 0.0, 1.0]);
    b.refresh_parent_cache();

    lock_despun_planets(&mut b);

    let h_hat = [0.0, -inc.sin(), inc.cos()];
    let want = corotation_spin(&b, star, planet, a);
    let spin = b.spin_vec(planet);
    for k in 0..3 {
        assert!(
            (spin[k] - want * h_hat[k]).abs() < 1e-12,
            "spin[{k}] = {} (want {})",
            spin[k],
            want * h_hat[k]
        );
    }
    let pole = b.pole[planet].expect("pole");
    for k in 0..3 {
        assert!(
            (pole[k] - h_hat[k]).abs() < 1e-12,
            "pole[{k}] = {} (want {})",
            pole[k],
            h_hat[k]
        );
    }
}

/// A spin that the spawner set deliberately (`spin != 0`, the "already
/// initialised" sentinel) must survive the hook untouched.
#[test]
fn lock_despun_planets_respects_an_existing_spin() {
    let mut b = Bodies::with_capacity(2);
    let star = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.r[star] = R_SUN_GM;
    b.age_gyr[star] = 4.6;
    let a = 0.02 * au_in_gm();
    let v = (G * (b.m[star] + JUPITER_MASS) / a).sqrt();
    let planet = b.push(a, 0.0, 0.0, v, JUPITER_MASS, BodyKind::Planet);
    b.spin[planet] = 12.0;
    b.refresh_parent_cache();

    lock_despun_planets(&mut b);

    assert_eq!(
        b.spin[planet], 12.0,
        "an explicit spin must not be overwritten"
    );
}
