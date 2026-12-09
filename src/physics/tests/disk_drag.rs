//! Tests for the circumplanetary gas drag (`physics::disk_drag`).
//!
//! The drag is a process-wide switch, so every test here takes the
//! `DiskDragMode` guard; `physical()` keeps the tidal dissipation at its real
//! rate so only the drag circularises anything.

use super::super::*;
use super::shared::{DiskDragMode, mass, momentum, physical};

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

/// The drag books its pair's ΔKE directly, in the source-mass convention, and
/// must not open the O(n²) ledger: `mark_energy` + `settle_energy` computed
/// `total_energy` twice per step just to record a few dozen flops.
#[test]
fn d_drag_books_energy_without_opening_the_ledger() {
    let _mode = physical();
    let _drag = DiskDragMode::set(true);
    let mut b = disk_system(0.2, BodyOrigin::ImpactDebris);
    let (i, h) = (2, 1);
    let ke0 = crate::physics::energy::kinetic_of(&b, i) + crate::physics::energy::kinetic_of(&b, h);
    disk_drag(&mut b, DT);
    assert!(
        b.e_pre.is_none(),
        "disk_drag opened the O(n^2) energy ledger"
    );
    let ke1 = crate::physics::energy::kinetic_of(&b, i) + crate::physics::energy::kinetic_of(&b, h);
    assert!(
        (b.stats.energy_offset - (ke1 - ke0)).abs() <= 1e-15 * (1.0 + ke1.abs()),
        "booked {} but the pair KE changed by {}",
        b.stats.energy_offset,
        ke1 - ke0
    );
}

/// The satellite torque only scales the disk members' tangential velocities and
/// kicks the Moon, so it books its ΔKE directly too; no O(n²) ledger.
#[test]
fn d_satellite_torque_books_energy_without_opening_the_ledger() {
    let _mode = physical();
    let _drag = DiskDragMode::set(true);
    let mut b = Bodies::with_capacity(4);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let au = au_in_gm();
    let v_earth = (G * b.m[0] / au).sqrt();
    let p = b.push(au, 0.0, 0.0, v_earth, 1.0, BodyKind::Planet);
    b.name[p] = Some("Planet".to_string());
    let moonlet = |b: &mut Bodies, p: usize, a_re: f64| {
        let a = a_re * R_EARTH_GM;
        let vc = (G * b.m[p] / a).sqrt();
        let i = b.push(au + a, 0.0, 0.0, v_earth + vc, 1e-5, BodyKind::Planet);
        b.origin[i] = BodyOrigin::ImpactDebris;
        b.bulk_density[i] = 3.3;
        b.r[i] = radius_from_density(b.m[i], 3.3);
        i
    };
    let moon = moonlet(&mut b, p, 3.0);
    b.name[moon] = Some("Moon".to_string());
    let tr = moonlet(&mut b, p, 4.0);
    b.disk_gas_until = 1e9;
    b.refresh_parent_cache();
    assert_eq!(b.parent_cache.get(moon).copied().flatten(), Some(p));
    assert_eq!(b.parent_cache.get(tr).copied().flatten(), Some(p));
    let (vx0, vy0) = (b.vx[moon], b.vy[moon]);
    let ke0 = crate::physics::energy::kinetic_of(&b, moon)
        + crate::physics::energy::kinetic_of(&b, tr)
        + crate::physics::energy::kinetic_of(&b, p);
    let (px0, py0): (f64, f64) = (0..b.len())
        .map(|k| (b.m[k] * b.vx[k], b.m[k] * b.vy[k]))
        .fold((0.0, 0.0), |a, c| (a.0 + c.0, a.1 + c.1));
    disk_satellite_torque(&mut b, DT);
    assert!(
        b.vx[moon] != vx0 || b.vy[moon] != vy0,
        "the torque did not run, so this test proves nothing"
    );
    assert!(
        b.e_pre.is_none(),
        "the torque opened the O(n^2) energy ledger"
    );
    let ke1 = crate::physics::energy::kinetic_of(&b, moon)
        + crate::physics::energy::kinetic_of(&b, tr)
        + crate::physics::energy::kinetic_of(&b, p);
    assert!(
        (b.stats.energy_offset - (ke1 - ke0)).abs() <= 1e-15 * (1.0 + ke1.abs()),
        "booked {} but the disk+host KE changed by {}",
        b.stats.energy_offset,
        ke1 - ke0
    );
    // The torque is internal to the planet-disk-satellite system: the host's
    // opposite impulse keeps linear momentum.
    let (px1, py1): (f64, f64) = (0..b.len())
        .map(|k| (b.m[k] * b.vx[k], b.m[k] * b.vy[k]))
        .fold((0.0, 0.0), |a, c| (a.0 + c.0, a.1 + c.1));
    assert!(
        (px1 - px0).abs() < 1e-14 * (1.0 + px0.abs())
            && (py1 - py0).abs() < 1e-14 * (1.0 + py0.abs()),
        "satellite torque changed the linear momentum: ({px0}, {py0}) -> ({px1}, {py1})"
    );
}

/// The live-path guard must re-place a Moon that has fallen inside the disk's
/// inner edge, keep linear momentum and the system COM, and lock the Moon into
/// synchronous rotation. This is the piece that stops the natural assembly from
/// stranding the Moon at 1.76 R⊕.
#[test]
fn live_moon_guard_raises_the_moon_to_the_disk_edge() {
    let _mode = physical();
    let _drag = DiskDragMode::set(true);
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(8);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let v_earth = (G * b.m[sun] / au).sqrt();
    let earth = b.push(au, 0.0, 0.0, v_earth, 0.95, BodyKind::Planet);
    b.name[earth] = Some("Earth".to_string());
    // A 0.01 M⊕ Moon at 1.9 R⊕ about Earth, circular, prograde.
    let a0 = 1.9 * R_EARTH_GM;
    let v_moon = (G * (b.m[earth] + 0.01) / a0).sqrt();
    let moon = b.push(au + a0, 0.0, 0.0, v_earth + v_moon, 0.01, BodyKind::Planet);
    b.name[moon] = Some("Moon".to_string());
    b.origin[moon] = BodyOrigin::ImpactDebris;
    b.bulk_density[moon] = 3.34;
    b.r[moon] = radius_from_density(b.m[moon], 3.34);
    b.disk_gas_until = 10.0;
    b.refresh_parent_cache();
    assert_eq!(b.parent_cache[moon], Some(earth));
    let o0 = orbit_info(&b, moon, earth);
    assert!(
        o0.semi_major < 3.0 * R_EARTH_GM,
        "test setup: Moon starts at {:.2} R_E",
        o0.semi_major / R_EARTH_GM
    );
    let (px0, py0) = momentum(&b);
    let com0 = (0..b.len()).map(|i| b.m[i] * b.x[i]).sum::<f64>() / mass(&b);
    super::super::disk_drag::live_moon_guard(&mut b);
    let o1 = orbit_info(&b, moon, earth);
    let a1 = o1.semi_major / R_EARTH_GM;
    assert!(
        o1.bound && (3.1..=3.3).contains(&a1),
        "the guard left the Moon at {a1:.2} R_E"
    );
    let (px1, py1) = momentum(&b);
    let scale = 1.0 + px0.abs() + py0.abs();
    assert!(
        (px1 - px0).abs() < 1e-12 * scale && (py1 - py0).abs() < 1e-12 * scale,
        "the guard changed linear momentum"
    );
    let com1 = (0..b.len()).map(|i| b.m[i] * b.x[i]).sum::<f64>() / mass(&b);
    assert!(
        (com1 - com0).abs() < 1e-12 * (1.0 + com0.abs()),
        "the guard changed the system COM"
    );
    let spin = spin_period_s(&b, moon);
    let orbit = o1.period * time_unit_s();
    assert!(
        (spin / orbit - 1.0).abs() < 0.01,
        "the live Moon is not synchronous: spin {spin:.0} s vs orbit {orbit:.0} s"
    );
}
