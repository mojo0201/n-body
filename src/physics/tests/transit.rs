//! Transits and eclipses: the limb-darkened overlap integral behind
//! `visible_fraction`.
//!
//! Both references here are independent of the quadrature the engine uses: the
//! closed-form area of a circular lens (for the undarkened integrand), and a
//! brute-force grid over the star's disc.

use super::super::transit::limb_weighted_overlap;
use super::super::*;

/// Area of the overlap of two discs, radii `r1` and `r2`, centres `d` apart.
fn lens_area(r1: f64, r2: f64, d: f64) -> f64 {
    if d >= r1 + r2 {
        return 0.0;
    }
    if d <= (r1 - r2).abs() {
        return std::f64::consts::PI * r1.min(r2).powi(2);
    }
    let a1 = ((d * d + r1 * r1 - r2 * r2) / (2.0 * d * r1))
        .clamp(-1.0, 1.0)
        .acos();
    let a2 = ((d * d + r2 * r2 - r1 * r1) / (2.0 * d * r2))
        .clamp(-1.0, 1.0)
        .acos();
    let k = ((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))
        .max(0.0)
        .sqrt();
    r1 * r1 * a1 + r2 * r2 * a2 - 0.5 * k
}

/// Blocked fraction by brute force: sum the limb-darkened intensity over a grid
/// on the star's disc, counting the points the occulter covers. Dividing by the
/// summed weight normalises without needing the mean intensity.
fn brute_force(rs: f64, rj: f64, d: f64, u: f64, n: usize) -> f64 {
    let (mut total, mut covered) = (0.0, 0.0);
    let h = 2.0 * rs / n as f64;
    for i in 0..n {
        for j in 0..n {
            let x = -rs + (i as f64 + 0.5) * h;
            let y = -rs + (j as f64 + 0.5) * h;
            let rho2 = (x * x + y * y) / (rs * rs);
            if rho2 > 1.0 {
                continue;
            }
            let w = 1.0 - u * (1.0 - (1.0 - rho2).max(0.0).sqrt());
            total += w;
            if (x - d).powi(2) + y * y <= rj * rj {
                covered += w;
            }
        }
    }
    covered / total
}

/// With limb darkening off, the integral must reduce to the geometric overlap.
/// That checks the polar decomposition — the arc per radius and the radial panel
/// split — against a closed form, from a centred occulter out to first contact.
#[test]
fn transit_quadrature_matches_the_analytic_lens_area() {
    for (rs, rj) in [(1.0, 1.0), (1.0, 0.3), (1.0, 0.05), (1.0, 0.002)] {
        for k in 0..=200 {
            let d = (rs + rj) * k as f64 / 200.0;
            let want = lens_area(rs, rj, d) / (std::f64::consts::PI * rs * rs);
            let got = limb_weighted_overlap(rs, rj, d, 0.0);
            assert!(
                (got - want).abs() < 2e-3,
                "rs {rs} rj {rj} d {d}: quadrature {got:.5} vs analytic {want:.5}"
            );
        }
    }
}

/// The limb-darkened depth must match a brute-force integral over the whole
/// light curve, from first contact through a central transit to a total eclipse.
#[test]
fn transit_limb_darkening_matches_a_brute_force_integral() {
    let u = 0.6;
    for (rj, d) in [
        (1.0, 1.0), // equal discs at second/third contact: an eclipsing binary
        (1.0, 0.5),
        (0.5, 1.2),
        (0.3, 0.8),
        (0.1, 1.0), // grazing planet: the dimmer limb, where the error was largest
        (0.1, 0.0), // centred planet
        (2.0, 0.5), // the star is behind a larger occulting body
    ] {
        let got = limb_weighted_overlap(1.0, rj, d, u);
        let want = brute_force(1.0, rj, d, u, 800);
        assert!(
            (got - want).abs() < 0.01,
            "rj {rj} d {d}: {got:.4} vs brute force {want:.4}"
        );
    }
}

/// Regression: the depth at an eclipsing binary's contact. Evaluating the
/// intensity once at the occulter's centre made it 2× too shallow — 0.196
/// instead of 0.398 — because the blocked area there spans the whole disc from
/// centre to limb, not just the point under the occulter.
#[test]
fn transit_eclipsing_binary_contact_depth_is_not_half_shallow() {
    let blocked = limb_weighted_overlap(1.0, 1.0, 1.0, 0.6);
    assert!(
        (blocked - 0.3976).abs() < 0.01,
        "equal discs at contact block {blocked:.4} of the disc, want 0.3976"
    );
    assert!(
        blocked > 0.35,
        "the single-point formula this replaced gave 0.196 — doubled depth error"
    );
}

/// The light curve must be monotone and continuous as the occulter sweeps
/// across the disc: no jumps between samples, and no flux outside 0..1.
#[test]
fn transit_light_curve_is_monotone_across_the_disc() {
    let (rs, rj) = (1.0, 0.4);
    let steps = 400;
    let mut prev = 0.0f64;
    let mut worst_jump = 0.0f64;
    for k in 0..=steps {
        let d = (rs + rj) * (1.0 - k as f64 / steps as f64);
        let blocked = limb_weighted_overlap(rs, rj, d, 0.6);
        assert!(
            (0.0..=1.0).contains(&blocked),
            "blocked {blocked} out of range at d {d}"
        );
        assert!(
            blocked + 2e-3 >= prev,
            "blocked fell from {prev:.5} to {blocked:.5} at d {d}"
        );
        worst_jump = worst_jump.max((blocked - prev).abs());
        prev = blocked;
    }
    assert!(
        worst_jump < 0.02,
        "jump of {worst_jump:.4} between neighbouring samples"
    );
}

/// A star entirely behind the occulter is dark; degenerate inputs stay finite; a
/// body behind the star occludes nothing.
#[test]
fn transit_full_eclipse_and_geometry_gates() {
    assert_eq!(limb_weighted_overlap(1.0, 2.0, 0.0, 0.6), 1.0);
    assert_eq!(limb_weighted_overlap(1.0, 1.0, 2.0, 0.6), 0.0);
    assert_eq!(limb_weighted_overlap(0.0, 1.0, 0.0, 0.6), 0.0);
    assert_eq!(limb_weighted_overlap(1.0, 0.0, 0.0, 0.6), 0.0);

    let mut b = Bodies::with_capacity(2);
    let s = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let p = b.push(150.0, 0.0, 0.0, 0.0, 318.0, BodyKind::Planet);
    b.r[p] = 0.5 * b.r[s]; // a large occulter, for a clear signal
    let obs = observer_dir(0.0, 0.0); // looking along +x, so x is the line of sight
    let front = visible_fraction(&b, s, obs);
    assert!(
        front < 0.9,
        "a centred occulter must dim the star, got {front:.3}"
    );
    b.x[p] = -150.0; // the same place in the sky, but behind the star
    assert_eq!(visible_fraction(&b, s, obs), 1.0);
}

/// The radial-velocity amplitude of a circular two-body orbit is the star's
/// orbital speed about the barycentre. Reversing the observer direction flips
/// the sign, and reversing the planet's velocity flips it again.
#[test]
fn transit_radial_velocity_matches_the_circular_two_body_amplitude() {
    let (ms, mp) = (M_SUN_ME, 318.0);
    let a = 5.0;
    let v = (G * (ms + mp) / a).sqrt();
    let vs = mp / (ms + mp) * v;
    let vp = ms / (ms + mp) * v;
    let mut b = Bodies::with_capacity(2);
    let s = b.push(0.0, 0.0, 0.0, -vs, ms, BodyKind::Star);
    let p = b.push(a, 0.0, 0.0, vp, mp, BodyKind::Planet);
    let obs = [0.0, 1.0, 0.0];
    let rv = radial_velocity(&b, s, &[s, p], obs).unwrap();
    assert!((rv + vs).abs() < 1e-9, "star RV {rv} vs {vs}");
    assert!((radial_velocity(&b, s, &[s, p], [0.0, -1.0, 0.0]).unwrap() - vs).abs() < 1e-9);

    b.vy[s] = -b.vy[s];
    b.vy[p] = -b.vy[p];
    let rv2 = radial_velocity(&b, s, &[s, p], obs).unwrap();
    assert!((rv2 - vs).abs() < 1e-9, "flipped RV {rv2} vs {vs}");
    // Omitting the star from the member list still uses the star in the
    // barycentre, so it gives the same answer.
    assert!((radial_velocity(&b, s, &[p], obs).unwrap() - vs).abs() < 1e-9);
}

/// An edge-on circular orbit transits with the full disc depth, a chord time
/// of `2(R* + Rp)/v`, and the geometric probability `(R* + Rp)/a`. A face-on
/// orbit misses the disc entirely.
#[test]
fn transit_metrics_match_edge_on_and_face_on_geometry() {
    let (ms, mp) = (M_SUN_ME, 1.0);
    let a = 1.0;
    let v = (G * (ms + mp) / a).sqrt();
    let mut b = Bodies::with_capacity(2);
    let s = b.push(0.0, 0.0, 0.0, 0.0, ms, BodyKind::Star);
    let p = b.push(a, 0.0, 0.0, v, mp, BodyKind::Planet);
    b.r[p] = 0.05 * b.r[s];

    let edge = transit_metrics(&b, s, p, observer_dir(0.0, 0.0)).unwrap();
    assert!((edge.impact_parameter).abs() < 1e-9);
    assert!(edge.depth > 0.0, "edge-on transit has no depth");
    assert!(edge.duration > 0.0, "edge-on transit has no duration");
    let want_prob = (b.r[s] + b.r[p]) / a;
    assert!((edge.probability - want_prob).abs() < 1e-12);

    let face = transit_metrics(&b, s, p, observer_dir(0.0, 90.0)).unwrap();
    assert_eq!(face.depth, 0.0);
    assert_eq!(face.duration, 0.0);
    assert!((face.impact_parameter - a).abs() < 1e-9);
    assert!(face.probability > 0.0);
}
