//! Tests: pebble accretion in a circumplanetary disk.
//!
//! `pebble_accretion` is gated on the process-wide disk-drag switch, so every
//! test here takes `DiskDragMode`.
//!
//! Regression covered: the satellite's *position* update used the accreted
//! material's momentum sum (Σ take·v) instead of its position sum (Σ take·x),
//! so every accretion step displaced the Moon along the pebbles' velocity
//! direction — tens of km per step on the live Moon path.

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

/// A tracer offset by `dx` must pull the satellite toward it by
/// `(take/total)·dx` — orders of magnitude less than the velocity term the old
/// code added (~0.1 Gm).
#[test]
fn pebble_accretion_uses_the_mass_centre_for_position() {
    let _drag = DiskDragMode::set(true);
    let dx = 5e-4;
    let (mut b, moon, tr) = pebble_rig(dx, 30.0);
    let (x0, tx) = (b.x[moon], b.x[tr]);
    pebble_accretion(&mut b, 1.0);
    let moved = b.x[moon] - x0;
    assert!(
        moved > 0.0,
        "the satellite did not move toward the accreted mass: {moved} Gm"
    );
    assert!(
        moved < 1e-5,
        "the satellite moved {moved} Gm for a {dx} Gm offset: the momentum sum \
         was used as a position sum"
    );
    assert!(b.x[moon] < tx, "moved past the tracer");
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
