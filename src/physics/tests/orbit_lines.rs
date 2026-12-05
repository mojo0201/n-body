//! Tests: orbit line rendering — `compute_orbit_segments`.

use super::super::*;

// ===========================================================================
// an — compute_orbit_segments: early returns
// ===========================================================================

#[test]
fn an_empty_returns_empty() {
    let b = Bodies::with_capacity(0);
    assert!(compute_orbit_segments(&b, 1.0, true, true).is_empty());
}

#[test]
fn an_single_body_returns_empty() {
    let mut b = Bodies::with_capacity(1);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    assert!(compute_orbit_segments(&b, 1.0, true, true).is_empty());
}

#[test]
fn an_no_flags_returns_empty() {
    let mut b = Bodies::with_capacity(3);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let v = (G * M_SUN_ME / 5.0).sqrt();
    b.push(5.0, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    let j = b.push(5.0, 0.1, 0.0, v, 1e-6, BodyKind::Planet);
    b.origin[j] = BodyOrigin::AsteroidBelt;
    assert!(compute_orbit_segments(&b, 1.0, false, false).is_empty());
}

// ===========================================================================
// an — gating (planets vs debris)
// ===========================================================================

fn planet_and_debris() -> Bodies {
    let mut b = Bodies::with_capacity(3);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let v = (G * M_SUN_ME / 5.0).sqrt();
    b.push(5.0, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    let j = b.push(5.0, 0.1, 0.0, v, 1e-6, BodyKind::Planet);
    b.origin[j] = BodyOrigin::AsteroidBelt;
    b
}

const DEBRIS_COLOR: [u8; 4] = [85, 85, 90, 110];

#[test]
fn an_planets_only_skips_debris() {
    let b = planet_and_debris();
    let segs = compute_orbit_segments(&b, 1.0, true, false);
    assert!(!segs.is_empty());
    for (_, _, c) in &segs {
        assert_ne!(*c, DEBRIS_COLOR, "debris color leaked through");
    }
}

#[test]
fn an_debris_only_skips_planets() {
    let b = planet_and_debris();
    let segs = compute_orbit_segments(&b, 1.0, false, true);
    assert!(!segs.is_empty());
    for (_, _, c) in &segs {
        assert_eq!(*c, DEBRIS_COLOR, "planet color leaked through");
    }
}

#[test]
fn an_planet_and_debris_combined() {
    let b = planet_and_debris();
    let segs = compute_orbit_segments(&b, 1.0, true, true);
    let n_debris = segs.iter().filter(|(_, _, c)| *c == DEBRIS_COLOR).count();
    let n_planet = segs.iter().filter(|(_, _, c)| *c != DEBRIS_COLOR).count();
    assert!(n_debris > 0);
    assert!(n_planet > 0);
}

// ===========================================================================
// an — orbit counts and segment closure
// ===========================================================================

#[test]
fn an_small_system_draws_all_orbits() {
    let mut b = Bodies::with_capacity(4);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    for k in 0..3 {
        let r = 5.0 + k as f64;
        let v = (G * M_SUN_ME / r).sqrt();
        b.push(r, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    }
    let segs = compute_orbit_segments(&b, 0.01, true, false);
    assert_eq!(segs.len(), 3 * 32);
}

#[test]
fn an_small_debris_system_draws_all_orbits() {
    let mut b = Bodies::with_capacity(4);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    for k in 0..3 {
        let r = 5.0 + k as f64;
        let v = (G * M_SUN_ME / r).sqrt();
        let j = b.push(r, 0.0, 0.0, v, 1e-6, BodyKind::Planet);
        b.origin[j] = BodyOrigin::AsteroidBelt;
    }
    let segs = compute_orbit_segments(&b, 0.01, false, true);
    assert_eq!(segs.len(), 3 * 32);
}

#[test]
fn an_segments_form_closed_loops() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let v = (G * M_SUN_ME / 5.0).sqrt();
    b.push(5.0, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    let segs = compute_orbit_segments(&b, 1.0, true, false);
    assert!(!segs.is_empty());
    for (p0, p1, _) in &segs {
        assert!(
            segs.iter().any(|(q0, _, _)| q0 == p1),
            "segment ({p0:?}, {p1:?}) has no successor",
        );
    }
    let first = segs[0].0;
    assert!(
        segs.iter().any(|(_, p1, _)| *p1 == first),
        "first point {first:?} is never reached — loop not closed",
    );
}

// ===========================================================================
// an — colour policy
// ===========================================================================

#[test]
fn an_debris_color_is_fixed() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let v = (G * M_SUN_ME / 5.0).sqrt();
    let j = b.push(5.0, 0.0, 0.0, v, 1e-6, BodyKind::Planet);
    b.origin[j] = BodyOrigin::AsteroidBelt;
    for (_, _, c) in compute_orbit_segments(&b, 1.0, false, true) {
        assert_eq!(c, DEBRIS_COLOR);
    }
}

#[test]
fn an_planet_color_varies_with_distance() {
    let mut b = Bodies::with_capacity(3);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    for r in [5.0, 400.0] {
        let v = (G * M_SUN_ME / r).sqrt();
        b.push(r, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    }
    let segs = compute_orbit_segments(&b, 1.0, true, false);
    let colors: std::collections::HashSet<[u8; 4]> = segs
        .iter()
        .filter(|(_, _, c)| *c != DEBRIS_COLOR)
        .map(|(_, _, c)| *c)
        .collect();
    assert!(colors.len() >= 2, "planet colours all identical");
}

#[test]
fn an_planet_color_saturates_at_far_distance() {
    let mut b = Bodies::with_capacity(3);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    for r in [1000.0, 2000.0] {
        let v = (G * M_SUN_ME / r).sqrt();
        b.push(r, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    }
    let segs = compute_orbit_segments(&b, 1.0, true, false);
    let colors: std::collections::HashSet<[u8; 4]> = segs
        .iter()
        .filter(|(_, _, c)| *c != DEBRIS_COLOR)
        .map(|(_, _, c)| *c)
        .collect();
    assert_eq!(colors.len(), 1);
    assert_eq!(colors.into_iter().next().unwrap(), [204, 140, 127, 30]);
}

#[test]
fn an_planet_color_near_endpoint() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let r = 1e-2;
    let v = (G * M_SUN_ME / r).sqrt();
    b.push(r, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    let segs = compute_orbit_segments(&b, 1.0, true, false);
    let c = segs[0].2;
    assert!((c[0] as i32 - 102).abs() <= 1, "r={}", c[0]);
    assert!((c[1] as i32 - 140).abs() <= 1, "g={}", c[1]);
    assert!((c[2] as i32 - 255).abs() <= 1, "b={}", c[2]);
    assert_eq!(c[3], 30);
}

// ===========================================================================
// an — stride policies
// ===========================================================================

#[test]
fn an_debris_stride_caps_at_256() {
    let build = |n_debris: usize| {
        let mut b = Bodies::with_capacity(n_debris + 1);
        b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        for k in 0..n_debris {
            let r = 10.0 + (k as f64) * 0.001;
            let v = (G * M_SUN_ME / r).sqrt();
            let j = b.push(r, 0.0, 0.0, v, 1e-6, BodyKind::Planet);
            b.origin[j] = BodyOrigin::AsteroidBelt;
        }
        compute_orbit_segments(&b, 0.01, false, true)
    };
    let segs_500 = build(500);
    let segs_600 = build(600);
    // At most 256 debris rings are drawn, so the stride is ceil(n / 256):
    // 500 debris → stride 2 → 250 rings, 600 → stride 3 → 200 rings. Every
    // ring is 32 segments at this zoom (the minimum point count).
    const SEG_PER_RING: usize = 32;
    assert_eq!(segs_500.len(), 250 * SEG_PER_RING, "500-debris rings");
    assert_eq!(segs_600.len(), 200 * SEG_PER_RING, "600-debris rings");
    let ratio = segs_600.len() as f64 / segs_500.len() as f64;
    assert!((ratio - 0.8).abs() < 1e-12, "expected 0.8, got {ratio:.3}");
}

#[test]
fn an_planet_stride_kicks_in_above_max() {
    let build = |n: usize| {
        let mut b = Bodies::with_capacity(n + 1);
        b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        for k in 0..n {
            let r = 5.0 + (k % 100) as f64 * 0.1;
            let v = (G * M_SUN_ME / r).sqrt();
            b.push(r, 0.0, 0.0, v, 1.0, BodyKind::Planet);
        }
        compute_orbit_segments(&b, 0.01, true, false)
    };
    let segs_4000 = build(ORBIT_MAX_BODIES);
    let segs_4001 = build(ORBIT_MAX_BODIES + 1);
    assert_eq!(segs_4000.len(), ORBIT_MAX_BODIES * 32);
    assert_eq!(segs_4001.len(), 2001 * 32);
}

// ===========================================================================
// an — habitable-zone shells (the 3D replacement for the old ring band)
// ===========================================================================

/// One shell per star, with the radii `habitable_zone_of` reports and the
/// star's exact world centre.
#[test]
fn an_hz_shells_match_the_star_zone() {
    let mut b = Bodies::with_capacity(2);
    let s = b.push(12.0, -3.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.z[s] = 4.0;
    b.push(200.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let shells = habitable_zone_shells(&b, 1.0);
    assert_eq!(shells.len(), 1);
    let (r0_au, r1_au) = habitable_zone_of(&b, s);
    let au = au_in_gm();
    assert!((shells[0].r_inner - r0_au * au).abs() < 1e-9);
    assert!((shells[0].r_outer - r1_au * au).abs() < 1e-9);
    assert!(shells[0].r_inner < shells[0].r_outer);
    assert_eq!(shells[0].center, [12.0, -3.0, 4.0]);
}

/// Every star gets its own shell: a binary is two bubbles, not one merged
/// annulus around the primary.
#[test]
fn an_hz_shells_are_per_star() {
    let mut b = Bodies::with_capacity(3);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.push(100.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.push(300.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let shells = habitable_zone_shells(&b, 1.0);
    assert_eq!(shells.len(), 2);
    assert_eq!(shells[0].center, [0.0; 3]);
    assert_eq!(shells[1].center, [100.0, 0.0, 0.0]);
}

/// Dead stars, non-stars and sub-pixel shells are skipped.
#[test]
fn an_hz_shells_skip_dead_and_sub_pixel_stars() {
    let mut b = Bodies::with_capacity(2);
    let s = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.push(1.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    assert_eq!(habitable_zone_shells(&b, 1.0).len(), 1);

    b.dead[s] = true;
    assert!(habitable_zone_shells(&b, 1.0).is_empty(), "dead star");

    b.dead[s] = false;
    assert!(
        habitable_zone_shells(&b, 0.001).is_empty(),
        "a shell smaller than a few pixels is skipped"
    );

    // A planet is not a star, and a lone non-star system has no shells.
    let mut p = Bodies::with_capacity(1);
    p.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    assert!(habitable_zone_shells(&p, 1.0).is_empty());
}

/// The old HZ line band is gone: turning the shell on must not add a single
/// orbit segment. The shell travels through `HzInstance`, not this buffer.
#[test]
fn an_hz_shell_is_not_an_orbit_segment() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let v = (G * M_SUN_ME / 5.0).sqrt();
    b.push(5.0, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    let before = compute_orbit_segments(&b, 1.0, true, false).len();
    set_hz_shell(true);
    let after = compute_orbit_segments(&b, 1.0, true, false).len();
    set_hz_shell(false);
    assert_eq!(before, after, "the HZ toggle changed the orbit buffer");
    assert!(before > 0);
}
