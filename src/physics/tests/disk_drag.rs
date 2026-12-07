//! Tests for the circumplanetary gas drag (`physics::disk_drag`).
//!
//! The drag is a process-wide switch, so every test here takes the
//! `DiskDragMode` guard; `physical()` keeps the tidal dissipation at its real
//! rate so only the drag circularises anything.

use super::super::*;
use super::shared::{DiskDragMode, momentum, physical};

/// A Sun, a 1 M⊕ planet at 1 AU, and one moonlet of mass 1e-4 on an orbit of
/// eccentricity `e` with semi-major axis `a_re` planet radii.
///
/// The orbit is 30 R⊕ out, not 4: a three-body system is integrated on the
/// uniform-step path, so an inner disk moon would be resolved by only ~4 steps
/// per orbit and its *osculating* eccentricity would wander on its own. Thirty
/// radii is still inside the drag's 40 R⊕ window and gives ~90 steps per orbit.
fn disk_system(e: f64, origin: BodyOrigin) -> Bodies {
    disk_system_at(30.0, e, origin)
}

/// [`disk_system`] with the moonlet's semi-major axis given in planet radii.
fn disk_system_at(a_re: f64, e: f64, origin: BodyOrigin) -> Bodies {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(8);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let v_earth = (G * b.m[sun] / au).sqrt();
    let p = b.push(au, 0.0, 0.0, v_earth, 1.0, BodyKind::Planet);
    b.name[p] = Some("Planet".to_string());
    // Start at apoapsis, where the speed is sqrt(mu (1 - e) / (a (1 + e))), so
    // the osculating eccentricity is exactly `e`.
    let a = a_re * R_EARTH_GM;
    let ra = a * (1.0 + e);
    let v_apo = (G * b.m[p] * (1.0 - e) / ra).sqrt();
    let i = b.push(au + ra, 0.0, 0.0, v_earth + v_apo, 1e-4, BodyKind::Planet);
    b.origin[i] = origin;
    b.bulk_density[i] = 3.3;
    b.r[i] = radius_from_density(b.m[i], 3.3);
    b.refresh_parent_cache();
    b
}

/// The drag damps the eccentricity the impact left behind, and for the
/// assembled Moon (`MoonEmbryo`, `DRAG_ETA = 0`) leaves the orbit's size where
/// it is.
#[test]
fn d_drag_circularises_a_disk() {
    let _mode = physical();
    let _drag = DiskDragMode::set(true);
    let mut b = disk_system(0.2, BodyOrigin::MoonEmbryo);
    let i = 2;
    let e0 = orbit_info(&b, i, 1);
    assert!((e0.ecc - 0.2).abs() < 1e-3, "setup e = {}", e0.ecc);

    for _ in 0..400 {
        advance(&mut b, DT);
    }
    let o = orbit_info(&b, i, 1);
    eprintln!(
        "e {:.3} -> {:.4}; a {:.2} -> {:.2} R⊕",
        e0.ecc,
        o.ecc,
        e0.semi_major / R_EARTH_GM,
        o.semi_major / R_EARTH_GM
    );
    assert!(o.ecc < 0.02, "the disk did not circularise: e = {}", o.ecc);
    assert!(
        (o.semi_major / e0.semi_major - 1.0).abs() < 0.1,
        "the drag moved the orbit: {:.2} R⊕ -> {:.2} R⊕",
        e0.semi_major / R_EARTH_GM,
        o.semi_major / R_EARTH_GM
    );
}

/// Disk rubble feels the sub-Keplerian headwind and drifts inward. This is what
/// drains the outer disk onto the embryo instead of leaving stranded moonlets.
#[test]
fn d_rubble_headwind_migrates_inward() {
    let _mode = physical();
    let _drag = DiskDragMode::set(true);
    let mut b = disk_system(0.2, BodyOrigin::ImpactDebris);
    let i = 2;
    let a0 = orbit_info(&b, i, 1).semi_major;
    // The physical headwind is ~1e-4 (a few thousand orbits to drain the
    // disk), so the drift is small per step and needs a long window.
    for _ in 0..4000 {
        advance(&mut b, DT);
    }
    let o = orbit_info(&b, i, 1);
    eprintln!(
        "rubble a {:.2} -> {:.2} R⊕, e {:.3}",
        a0 / R_EARTH_GM,
        o.semi_major / R_EARTH_GM,
        o.ecc
    );
    assert!(
        o.ecc < 0.02,
        "the rubble did not circularise: e = {}",
        o.ecc
    );
    assert!(
        o.semi_major < 0.99 * a0,
        "the rubble did not drift inward: {:.2} -> {:.2} R⊕",
        a0 / R_EARTH_GM,
        o.semi_major / R_EARTH_GM
    );
}

/// The assembled Moon is exempt from the headwind: it must not be dragged
/// inward while `tides` is trying to migrate it outward.
#[test]
fn d_moon_embryo_is_exempt_from_the_headwind() {
    let _mode = physical();
    let _drag = DiskDragMode::set(true);
    let mut b = disk_system(0.2, BodyOrigin::MoonEmbryo);
    let i = 2;
    let a0 = orbit_info(&b, i, 1).semi_major;
    for _ in 0..400 {
        advance(&mut b, DT);
    }
    let o = orbit_info(&b, i, 1);
    // Circularising an e=0.2 orbit at fixed angular momentum shrinks `a` by
    // (1-e²) ≈ 4%; the headwind would add a further inward drift.
    assert!(
        (o.semi_major / a0 - 1.0).abs() < 0.05,
        "the embryo was dragged: {:.2} -> {:.2} R⊕",
        a0 / R_EARTH_GM,
        o.semi_major / R_EARTH_GM
    );
}

/// The control: with the switch off, a Keplerian orbit keeps its eccentricity.
/// This is what makes the test above about the drag rather than the integrator.
#[test]
fn d_no_drag_leaves_the_orbit_alone() {
    let _mode = physical();
    let _drag = DiskDragMode::set(false);
    let mut b = disk_system(0.2, BodyOrigin::ImpactDebris);
    let e0 = orbit_info(&b, 2, 1).ecc;
    for _ in 0..400 {
        advance(&mut b, DT);
    }
    let e1 = orbit_info(&b, 2, 1).ecc;
    assert!(
        (e1 - e0).abs() < 0.01,
        "the undragged orbit changed: {e0:.3} -> {e1:.3}"
    );
}

/// Only circumplanetary rubble feels the disk: an ordinary spawned moon and a
/// body outside the disk's radial window are both left alone.
#[test]
fn d_drag_only_touches_circumplanetary_rubble() {
    let _mode = physical();
    let _drag = DiskDragMode::set(true);

    let mut spawned = disk_system(0.2, BodyOrigin::Spawned);
    for _ in 0..200 {
        advance(&mut spawned, DT);
    }
    let e = orbit_info(&spawned, 2, 1).ecc;
    assert!(
        (e - 0.2).abs() < 0.02,
        "an ordinary moon kept its orbit: e = {e}"
    );

    let mut far = disk_system_at(60.0, 0.2, BodyOrigin::ImpactDebris);
    for _ in 0..200 {
        advance(&mut far, DT);
    }
    let e = orbit_info(&far, 2, 1).ecc;
    assert!(
        (e - 0.2).abs() < 0.02,
        "a body outside the disk is not dragged: e = {e}"
    );
}

/// The gas is massless here, so the host has to take the opposite impulse or
/// the disk would rocket the system around.
#[test]
fn d_drag_keeps_linear_momentum() {
    let _mode = physical();
    let _drag = DiskDragMode::set(true);
    let mut b = disk_system(0.2, BodyOrigin::ImpactDebris);
    let p0 = momentum(&b);
    for _ in 0..50 {
        advance(&mut b, DT);
    }
    let p1 = momentum(&b);
    let scale = (p0.0.abs() + p0.1.abs()).max(1.0);
    assert!(
        (p1.0 - p0.0).abs() < 1e-9 * scale && (p1.1 - p0.1).abs() < 1e-9 * scale,
        "momentum {p0:?} -> {p1:?}"
    );
}

/// The energy the drag removes is dissipation, not integrator drift: it has to
/// land in `energy_offset`, or every dragged scenario would show a huge drift.
#[test]
fn d_drag_energy_is_booked_as_an_offset() {
    let _mode = physical();
    let _drag = DiskDragMode::set(true);
    let mut b = disk_system(0.2, BodyOrigin::ImpactDebris);
    rebase_energy(&mut b);
    for _ in 0..200 {
        advance(&mut b, DT);
    }
    let drift = energy_drift_pct(&b).expect("finite energy");
    eprintln!("drift {drift:.4} %, offset {:.3e}", b.stats.energy_offset);
    assert!(
        drift.abs() < 1.0,
        "drag shows up as integrator drift: {drift} %"
    );
    assert!(
        b.stats.energy_offset != 0.0,
        "the dissipation was not recorded in energy_offset"
    );
}
