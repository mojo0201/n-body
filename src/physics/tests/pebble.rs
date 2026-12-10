//! Tests: pebble accretion in a circumplanetary disk.
//!
//! `pebble_accretion` is gated on the process-wide disk-drag switch, so every
//! test here takes `DiskDragMode`.
//!
//! Regressions covered: the satellite's *position* update used the accreted
//! material's momentum sum (Σ take·v) instead of its position sum (Σ take·x),
//! so every accretion step displaced the Moon along the pebbles' velocity
//! direction — tens of km per step on the live Moon path. Then the satellite
//! took the accreted material's mean position and velocity: the feeding zone is
//! an annulus around the host, so that mean sits near the host and the Moon was
//! pulled in and slowed on every step (4.8 → 2.0 R⊕ over 60 years of gas). The
//! satellite now keeps its own state and the host takes the difference.

use super::shared::DiskDragMode;
use crate::physics::pebble::pebble_accretion;
use crate::physics::*;

/// Sun + 1 M⊕ planet at 1 AU + a small rubble satellite on a circular 3 R⊕
/// orbit, plus two *unbound* rubble tracers at `dx` with radial velocity `dvx`.
///
/// Two tracers, each equal to the satellite: the feeding annulus (`m_zone`,
/// which is exactly the isolation mass `m_iso`) is then twice the satellite's
/// mass, while no individual tracer outweighs it (a heavier tracer would become
/// the satellite's parent in `find_parent`). The tracers are unbound so they are
/// not Moon candidates themselves.
fn pebble_rig(dx: f64, dvx: f64) -> (Bodies, usize, usize) {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(5);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let v_earth = (G * b.m[sun] / au).sqrt();
    let planet = b.push(au, 0.0, 0.0, v_earth, 1.0, BodyKind::Planet);
    let a = 3.0 * R_EARTH_GM;
    let vc = (G * b.m[planet] / a).sqrt();
    let moon = b.push(au + a, 0.0, 0.0, v_earth + vc, 1e-5, BodyKind::Planet);
    b.origin[moon] = BodyOrigin::ImpactDebris;
    b.bulk_density[moon] = 3.3;
    b.r[moon] = radius_from_density(b.m[moon], 3.3);
    let tr = b.push(au + a + dx, 0.0, dvx, v_earth + vc, 1e-5, BodyKind::Planet);
    b.origin[tr] = BodyOrigin::ImpactDebris;
    b.bulk_density[tr] = 3.3;
    b.r[tr] = radius_from_density(b.m[tr], 3.3);
    let tr2 = b.push(au + a + dx, 0.0, dvx, v_earth + vc, 1e-5, BodyKind::Planet);
    b.origin[tr2] = BodyOrigin::ImpactDebris;
    b.bulk_density[tr2] = 3.3;
    b.r[tr2] = radius_from_density(b.m[tr2], 3.3);
    b.disk_gas_until = 1e9;
    b.refresh_parent_cache();
    (b, moon, tr)
}

/// A tracer sharing the satellite's position but moving fast must not move the
/// satellite: the accreted mass's centre of mass is where the satellite already
/// is. The pre-fix code added Σ take·v / M to the position (≈0.1 Gm here).
#[test]
fn pebble_accretion_does_not_add_velocity_to_position() {
    let _drag = DiskDragMode::set(true);
    let (mut b, moon, _tr) = pebble_rig(0.0, 30.0);
    let x0 = b.x[moon];
    let m0 = b.m[moon];
    pebble_accretion(&mut b, 1.0);
    assert!(
        b.m[moon] > m0,
        "the accretion did not run, so this test proves nothing"
    );
    let shifted = (b.x[moon] - x0).abs();
    assert!(
        shifted < 1e-12,
        "the satellite moved {shifted} Gm with the tracer at its own position: \
         the momentum sum was used as a position sum"
    );
}

/// Linear momentum and mass-weighted position of every live body.
fn momentum_and_centre(b: &Bodies) -> ([f64; 3], [f64; 3], f64) {
    let (mut p, mut c, mut m) = ([0.0; 3], [0.0; 3], 0.0);
    for i in 0..b.len() {
        if b.dead[i] {
            continue;
        }
        p[0] += b.m[i] * b.vx[i];
        p[1] += b.m[i] * b.vy[i];
        p[2] += b.m[i] * b.vz[i];
        c[0] += b.m[i] * b.x[i];
        c[1] += b.m[i] * b.y[i];
        c[2] += b.m[i] * b.z[i];
        m += b.m[i];
    }
    (p, c, m)
}

/// Move the rig's two tracers to the far side of the planet, on the
/// satellite's circular orbit: the feeding annulus then holds material whose
/// mean position and velocity are the planet's, not the satellite's.
fn far_side(b: &mut Bodies, tr: usize) {
    let au = au_in_gm();
    let a = 3.0 * R_EARTH_GM;
    let v_earth = (G * M_SUN_ME / au).sqrt();
    let vc = (G * 1.0 / a).sqrt();
    for i in [tr, tr + 1] {
        b.x[i] = au - a;
        b.vx[i] = 0.0;
        b.vy[i] = v_earth - vc;
    }
    b.refresh_parent_cache();
}

/// Accreting annulus material leaves the satellite's position and velocity
/// exactly where they were, and the host takes the momentum and centre-of-mass
/// difference, so both are conserved for the whole system.
#[test]
fn pebble_accretion_keeps_the_satellite_state_and_conserves_momentum() {
    let _drag = DiskDragMode::set(true);
    let (mut b, moon, tr) = pebble_rig(0.0, 0.0);
    far_side(&mut b, tr);
    let (state0, m0) = ((b.x[moon], b.y[moon], b.vx[moon], b.vy[moon]), b.m[moon]);
    let (p0, c0, mt0) = momentum_and_centre(&b);
    pebble_accretion(&mut b, 1.0);
    assert!(
        b.m[moon] > m0,
        "the accretion did not run, so this test proves nothing"
    );
    assert_eq!(
        (b.x[moon], b.y[moon], b.vx[moon], b.vy[moon]),
        state0,
        "the satellite's state changed on accretion"
    );
    let (p1, c1, mt1) = momentum_and_centre(&b);
    assert!((mt1 - mt0).abs() <= 1e-12 * mt0, "mass {mt0} -> {mt1}");
    for k in 0..3 {
        let ps = p0[k].abs().max(1.0);
        let cs = c0[k].abs().max(1.0);
        assert!(
            (p1[k] - p0[k]).abs() <= 1e-12 * ps,
            "momentum[{k}] {} -> {}",
            p0[k],
            p1[k]
        );
        assert!(
            (c1[k] - c0[k]).abs() <= 1e-12 * cs,
            "mass centre[{k}] {} -> {}",
            c0[k],
            c1[k]
        );
    }
}

/// The orbit-level consequence: accreting far-side annulus material must not
/// shrink the satellite's orbit. Averaging it into the satellite cut a by ~3×
/// the fractional mass gain.
#[test]
fn pebble_accretion_from_the_annulus_does_not_shrink_the_orbit() {
    let _drag = DiskDragMode::set(true);
    let (mut b, moon, tr) = pebble_rig(0.0, 0.0);
    far_side(&mut b, tr);
    let planet = 1;
    let a0 = orbit_info(&b, moon, planet).semi_major;
    let m0 = b.m[moon];
    pebble_accretion(&mut b, 1.0);
    let gain = b.m[moon] / m0 - 1.0;
    assert!(
        gain > 1e-4,
        "too little accreted ({gain}) to test the orbit"
    );
    let a1 = orbit_info(&b, moon, planet).semi_major;
    assert!(
        (a1 / a0 - 1.0).abs() < 0.1 * gain,
        "a {a0} -> {a1} for a {gain:.3} mass gain"
    );
}

/// Pebble accretion books its kinetic-energy change directly; it must not open
/// the exact O(n²) ledger on every step of a live disk.
#[test]
fn pebble_accretion_books_energy_without_the_ledger() {
    let _drag = DiskDragMode::set(true);
    let (mut b, _moon, _tr) = pebble_rig(0.0, 30.0);
    let before = b.stats.energy_offset;
    pebble_accretion(&mut b, 1.0);
    assert!(
        b.e_pre.is_none(),
        "pebble accretion opened the O(n^2) energy ledger"
    );
    assert!(
        b.stats.energy_offset != before,
        "the accretion booked no energy change"
    );
}
