//! Tests: the Roche-interior fluid disk (`inner_disk`), the end of the disk
//! drag with the gas, and the radiative cooling of impact heat.

use super::shared::DiskDragMode;
use crate::physics::inner_disk::{
    INNER_DISK_T_PHOTOSPHERE, InnerDisk, absorb, evolve, fluid_roche,
};
use crate::physics::*;

const LUNAR: f64 = 0.0123;
const YEAR: f64 = SECONDS_PER_GYR / 1e9;

fn years(y: f64) -> f64 {
    y * YEAR / time_unit_s()
}

/// Sun + a 1 M⊕, Earth-density planet on a circular 1 AU orbit.
fn earth_rig() -> (Bodies, usize) {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(8);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let v = (G * M_SUN_ME / au).sqrt();
    let e = b.push(au, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    b.bulk_density[e] = 5.51;
    b.r[e] = b.radius_now(e);
    b.name[e] = Some("Earth".to_string());
    (b, e)
}

/// Give planet `e` an inner disk of `mass` whose outer edge is `x` planet
/// radii, in the xy plane. The mass joins the planet's, as `absorb` does.
fn give_disk(b: &mut Bodies, e: usize, mass: f64, x: f64) {
    let mp = b.m[e];
    let rr = b.r[e];
    let j = 0.8 * (x.powf(2.5) - 1.0) / (x * x - 1.0);
    let l = j * mass * (G * mp * rr).sqrt();
    b.set_mass(e, mp + mass);
    // Keep the radius the disk geometry was built for.
    b.r[e] = rr;
    b.inner_disk = Some(InnerDisk {
        host: b.id[e],
        mass,
        l: [0.0, 0.0, l],
        spawned: 0,
    });
}

/// A circular prograde rubble satellite of `e` at `a_re` Earth radii.
fn satellite(b: &mut Bodies, e: usize, a_re: f64, m: f64) -> usize {
    let a = a_re * R_EARTH_GM;
    let vc = (G * (b.m[e] + m) / a).sqrt();
    let i = b.push(
        b.x[e] + a,
        b.y[e],
        b.vx[e],
        b.vy[e] + vc,
        m,
        BodyKind::Planet,
    );
    b.origin[i] = BodyOrigin::ImpactDebris;
    b.bulk_density[i] = MANTLE_DENSITY_GCC;
    b.r[i] = b.radius_now(i);
    i
}

fn mass_momentum(b: &Bodies) -> (f64, [f64; 3]) {
    let (mut m, mut p) = (0.0, [0.0; 3]);
    for i in 0..b.len() {
        if b.dead[i] {
            continue;
        }
        m += b.m[i];
        p[0] += b.m[i] * b.vx[i];
        p[1] += b.m[i] * b.vy[i];
        p[2] += b.m[i] * b.vz[i];
    }
    (m, p)
}

/// Bodies' orbital + spin angular momentum plus the inner disk's (the total
/// includes the disk).
fn total_l(b: &Bodies) -> [f64; 3] {
    total_angular_momentum_vec(b)
}

fn assert_close3(a: [f64; 3], c: [f64; 3], rel: f64, what: &str) {
    let scale = c.iter().map(|v| v.abs()).fold(0.0, f64::max).max(1e-300);
    for k in 0..3 {
        assert!(
            (a[k] - c[k]).abs() <= rel * scale,
            "{what}[{k}]: {} -> {}",
            c[k],
            a[k]
        );
    }
}

/// Rubble that falls inside the fluid Roche limit joins the disk: the host
/// takes its mass and momentum as in any merge, and its orbital angular
/// momentum goes into the disk instead of the planet's spin.
#[test]
fn inner_disk_absorbs_roche_infall_and_conserves_mass_momentum_and_l() {
    let _drag = DiskDragMode::set(true);
    let (mut b, e) = earth_rig();
    let i = satellite(&mut b, e, 2.0, 2e-4);
    let (m0, p0) = mass_momentum(&b);
    let l0 = total_l(&b);
    let spin0 = b.spin_vec(e);
    assert!(absorb(&mut b, e, i));
    b.compact();
    let d = b.inner_disk.expect("the infall made no disk");
    assert!((d.mass - 2e-4).abs() < 1e-18, "disk mass {}", d.mass);
    assert!(d.l[2] > 0.0, "the disk has no prograde angular momentum");
    assert_eq!(b.spin_vec(e), spin0, "the infall spun up the planet");
    let (m1, p1) = mass_momentum(&b);
    assert!((m1 - m0).abs() <= 1e-14 * m0, "mass {m0} -> {m1}");
    assert_close3(p1, p0, 1e-12, "momentum");
    assert_close3(total_l(&b), l0, 1e-9, "angular momentum");
}

/// A spreading disk drains onto the planet at its inner edge and spawns
/// moonlets once its outer edge passes the fluid Roche limit. Mass, linear
/// momentum and angular momentum (orbits + spins + disk) are all kept, and
/// every moonlet starts on a near-circular orbit just outside the limit.
#[test]
fn inner_disk_spreads_spawns_moonlets_and_conserves_everything() {
    let _drag = DiskDragMode::set(true);
    let (mut b, e) = earth_rig();
    give_disk(&mut b, e, 1.5 * LUNAR, 2.6);
    b.refresh_parent_cache();
    let host = b.id[e];
    let (m0, p0) = mass_momentum(&b);
    let l0 = total_l(&b);
    let spin0 = b.spin_vec(e)[2];
    let a_r = fluid_roche(b.m[e]);
    let n0 = b.len();
    let mut first_spawn_yr = None;
    for step in 0..400 {
        let before = b.len();
        evolve(&mut b, years(0.5));
        if first_spawn_yr.is_none() && b.len() > n0 {
            first_spawn_yr = Some(0.5 * f64::from(step + 1));
        }
        // Check each moonlet as it is born: nothing here integrates the
        // orbits, so later half-year torque kicks on a frozen body would
        // mean nothing.
        let e = b.index_of_id(host).unwrap();
        for k in before..b.len() {
            let o = orbit_info(&b, k, e);
            assert!(o.bound && o.ecc < 0.02, "moonlet {k}: e {}", o.ecc);
            assert!(
                o.semi_major > 0.99 * a_r && o.semi_major < 1.3 * a_r,
                "moonlet {k} at {:.2} R⊕ (a_R {:.2})",
                o.semi_major / R_EARTH_GM,
                a_r / R_EARTH_GM
            );
            assert_eq!(b.temp_k[k], INNER_DISK_T_PHOTOSPHERE);
        }
        if b.inner_disk.is_none() {
            break;
        }
    }
    let e = b.index_of_id(host).unwrap();
    let spawned = b.len() - n0;
    assert!(spawned > 0, "the disk never spawned a moonlet");
    let first = first_spawn_yr.unwrap();
    // Salmon & Canup (eq. 6): a 1.5 M_Moon disk spreads on ~75 years, so an
    // edge starting 10 % inside the Roche limit reaches it in decades.
    assert!(
        (5.0..=60.0).contains(&first),
        "first moonlet after {first} yr"
    );
    // Down to ~0.2 M_Moon the vapour-regulated viscosity spreads the disk in
    // decades; below it the condensate (Ward & Cameron) viscosity, ∝ Σ², takes
    // over and the remnant lingers (Salmon & Canup §2.1.3, §4.2.1).
    let left = b.inner_disk.map_or(0.0, |d| d.mass);
    assert!(
        left < 0.3 * LUNAR,
        "{:.3} M_Moon still in the disk after 200 years",
        left / LUNAR
    );
    let moonlets: f64 = (n0..b.len()).map(|k| b.m[k]).sum();
    assert!(
        moonlets > 0.2 * LUNAR && moonlets < 1.5 * LUNAR,
        "{:.3} M_Moon of moonlets",
        moonlets / LUNAR
    );
    assert!(b.spin_vec(e)[2] > spin0, "nothing spread onto the planet");
    let (m1, p1) = mass_momentum(&b);
    assert!((m1 - m0).abs() <= 1e-12 * m0, "mass {m0} -> {m1}");
    assert_close3(p1, p0, 1e-10, "momentum");
    assert_close3(total_l(&b), l0, 1e-9, "angular momentum");
}

/// An exterior satellite whose 2:1 inner Lindblad resonance lies in the disk
/// is pushed outward, and the disk pays for it: total angular momentum is
/// kept. One beyond the disk's reach feels nothing.
#[test]
fn inner_disk_lindblad_torque_pushes_satellites_out_and_conserves_l() {
    let _drag = DiskDragMode::set(true);
    let (mut b, e) = earth_rig();
    give_disk(&mut b, e, LUNAR, 2.4);
    let near = satellite(&mut b, e, 3.3, LUNAR);
    // Eccentric: the torque must move the orbit at fixed e (a tangential kick
    // weighted toward pericentre pumped e to 0.6 over 400 years).
    b.vx[near] += 0.1 * (G * b.m[e] / (3.3 * R_EARTH_GM)).sqrt();
    let far = satellite(&mut b, e, 6.0, 1e-4);
    b.refresh_parent_cache();
    let a_near = orbit_info(&b, near, e).semi_major;
    let e_near = orbit_info(&b, near, e).ecc;
    assert!(e_near > 0.05, "the rig is not eccentric");
    let v_far = (b.vx[far], b.vy[far]);
    let l_disk0 = b.inner_disk.unwrap().l[2];
    let (_, p0) = mass_momentum(&b);
    let l0 = total_l(&b);
    evolve(&mut b, DT);
    assert!(
        orbit_info(&b, near, e).semi_major > a_near,
        "the resonant torque did not push the satellite out"
    );
    let e1 = orbit_info(&b, near, e).ecc;
    assert!(
        (e1 - e_near).abs() < 1e-9,
        "the torque changed e: {e_near} -> {e1}"
    );
    assert_eq!(
        (b.vx[far], b.vy[far]),
        v_far,
        "a satellite beyond 2:1 was torqued"
    );
    assert!(
        b.inner_disk.unwrap().l[2] < l_disk0,
        "the disk lost nothing"
    );
    let (_, p1) = mass_momentum(&b);
    assert_close3(p1, p0, 1e-12, "momentum");
    assert_close3(total_l(&b), l0, 1e-9, "angular momentum");
}

/// The Roche infall hands rubble to the gas host's inner disk while the gas
/// lasts; without disk physics it still falls on the planet.
#[test]
fn roche_infall_feeds_the_inner_disk_only_with_disk_physics() {
    for on in [true, false] {
        let _drag = DiskDragMode::set(on);
        let (mut b, e) = earth_rig();
        satellite(&mut b, e, 2.0, 2e-4);
        b.disk_gas_until = 1e9;
        b.disk_gas_host = Some(b.id[e]);
        b.refresh_parent_cache();
        crate::physics::debris::roche_infall(&mut b);
        assert_eq!(b.len(), 2, "the rubble did not fall in (disk physics {on})");
        assert_eq!(
            b.inner_disk.is_some(),
            on,
            "inner disk with disk physics {on}"
        );
    }
}

/// The disk drag is the gas: once the gas window closes it stops entirely,
/// eccentricity damping included.
#[test]
fn disk_drag_stops_when_the_gas_ends() {
    let _drag = DiskDragMode::set(true);
    for (until, moved) in [(1e9, true), (0.0, false)] {
        let (mut b, e) = earth_rig();
        let i = satellite(&mut b, e, 5.0, 1e-5);
        // Eccentric: a radial kick the drag would damp.
        b.vx[i] += 0.2 * (G * b.m[e] / (5.0 * R_EARTH_GM)).sqrt();
        b.disk_gas_until = until;
        b.refresh_parent_cache();
        let v0 = (b.vx[i], b.vy[i]);
        crate::physics::disk_drag::disk_drag(&mut b, DT);
        assert_eq!(
            (b.vx[i], b.vy[i]) != v0,
            moved,
            "gas until {until}: the drag {} the rubble",
            if moved { "missed" } else { "still damped" }
        );
    }
}

/// Impact heat radiates away: a 300 km clump fades from 2000 K to about
/// 1000 K in decades, a planet far more slowly, and no body cools below the
/// floor or is warmed from "unknown" (0 K).
#[test]
fn radiative_cooling_fades_impact_heat() {
    let (mut b, e) = earth_rig();
    let clump = satellite(&mut b, e, 10.0, MOON_CLUMP_MASS);
    let cold = satellite(&mut b, e, 12.0, MOON_CLUMP_MASS);
    b.temp_k[clump] = 2000.0;
    b.temp_k[e] = 5000.0;
    let mut prev = (2000.0, 5000.0);
    for _ in 0..50 {
        radiative_cooling(&mut b, years(1.0));
        assert!(b.temp_k[clump] < prev.0 && b.temp_k[e] < prev.1);
        prev = (b.temp_k[clump], b.temp_k[e]);
    }
    assert!(
        (700.0..1300.0).contains(&b.temp_k[clump]),
        "the clump is at {:.0} K after 50 yr",
        b.temp_k[clump]
    );
    assert!(b.temp_k[e] > 4000.0, "Earth cooled to {:.0} K", b.temp_k[e]);
    assert_eq!(b.temp_k[cold], 0.0, "an unheated body gained a temperature");
    radiative_cooling(&mut b, years(1e6));
    assert_eq!(b.temp_k[clump], COOL_FLOOR_K);
}
