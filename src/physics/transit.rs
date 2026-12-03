//! Eclipses and transits: the fraction of a star's light that reaches an
//! observer, from other bodies passing in front of it.
//!
//! The observer is far away along the unit vector `obs` (from the system towards
//! the observer). Every other body that is nearer to the observer than the star
//! and whose projected disc overlaps the star's blocks light in proportion to the
//! limb-darkened integral over the part of the star's disc it covers. Overlaps
//! between occulters are not corrected for.

use super::*;

/// Linear limb-darkening coefficient.
const LIMB_U: f64 = 0.6;

/// Four-point Gauss–Legendre nodes and weights on `[-1, 1]`, for the radial part
/// of `limb_weighted_overlap`.
const QUAD_X: [f64; 4] = [
    -0.861_136_311_594_052_6,
    -0.339_981_043_584_856_3,
    0.339_981_043_584_856_3,
    0.861_136_311_594_052_6,
];
const QUAD_W: [f64; 4] = [
    0.347_854_845_137_453_8,
    0.652_145_154_862_546_1,
    0.652_145_154_862_546_1,
    0.347_854_845_137_453_8,
];

/// Observer direction from azimuth and elevation above the reference plane, in
/// degrees. Elevation 0 looks along the plane, where orbits are edge-on.
pub fn observer_dir(azimuth_deg: f64, elevation_deg: f64) -> [f64; 3] {
    let (az, el) = (azimuth_deg.to_radians(), elevation_deg.to_radians());
    [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
}

/// Intensity at `rho = r / rs` (1 at the centre, 1 − u at the limb) for linear
/// limb darkening with coefficient `u`.
fn intensity(rho: f64, u: f64) -> f64 {
    let mu = (1.0 - rho * rho).max(0.0).sqrt();
    1.0 - u * (1.0 - mu)
}

/// Fraction (0..1) of a star's light blocked by one occulter: the limb-darkened
/// integral over the part of the star's disc the occulter covers, divided by the
/// mean intensity of the whole disc.
///
/// Integrated in polar coordinates about the star's centre, which is exact in
/// angle: at radius `r` the occulter covers the arc `|φ| ≤ acos(c)`, with
/// `c = (r² + d² − rj²) / (2 r d)`. The radial part is 4-point Gauss–Legendre
/// per panel, split where the occulter's limb crosses the star's disc
/// (`rj − d`, and `d ± rj` by construction): that keeps each panel clear of the
/// kinks a transit puts in the integrand, so the whole light curve — first
/// contact to last — stays within ~0.001 of a brute-force area integral.
///
/// Evaluating the intensity once at the occulter's centre instead, as this used
/// to do, is exact for a small planet but 2× too shallow at the contact of an
/// eclipsing binary, where the blocked area spans the whole range from disc
/// centre to limb.
pub(super) fn limb_weighted_overlap(rs: f64, rj: f64, d: f64, u: f64) -> f64 {
    if !(rs > 0.0) || !(rj > 0.0) || d >= rs + rj {
        return 0.0;
    }
    if d + rs <= rj {
        return 1.0; // the star is entirely behind the occulter
    }
    // Radii of the star's disc the occulter covers at all: from the inward
    // tangent (or the centre, when the occulter's near limb passes beyond it)
    // out to the outward tangent, clipped to the limb.
    let (lo, hi) = ((d - rj).max(0.0), (d + rj).min(rs));
    // Inboard of `rj − d` the occulter covers the full circle, not an arc, so
    // the panel split keeps that region (when it exists) on its own.
    let split = rj - d;
    let panels: &[(f64, f64)] = if split > lo && split < hi {
        &[(lo, split), (split, hi)]
    } else {
        &[(lo, hi)]
    };
    let mut acc = 0.0;
    for &(a, b) in panels {
        // Work in rho = r / rs, so the disc is the unit interval.
        let (mid, half) = (0.5 * (a + b) / rs, 0.5 * (b - a) / rs);
        for (&xi, &wi) in QUAD_X.iter().zip(QUAD_W.iter()) {
            let rho = mid + half * xi;
            let r = rho * rs;
            let denom = 2.0 * r * d;
            let arc = if denom > 0.0 {
                let c = (r * r + d * d - rj * rj) / denom;
                if c <= -1.0 {
                    std::f64::consts::TAU
                } else if c >= 1.0 {
                    0.0
                } else {
                    2.0 * c.acos()
                }
            } else if d < rj {
                std::f64::consts::TAU // the star's centre lies under the occulter
            } else {
                0.0
            };
            acc += half * wi * rho * arc * intensity(rho, u);
        }
    }
    (acc / (std::f64::consts::PI * (1.0 - u / 3.0))).clamp(0.0, 1.0)
}

/// Fraction (0..1) of star `s`'s light visible along `obs`.
pub fn visible_fraction(b: &Bodies, s: usize, obs: [f64; 3]) -> f64 {
    let rs = b.r[s];
    if !(rs > 0.0) {
        return 1.0;
    }
    let mut blocked = 0.0;
    for j in 0..b.len() {
        if j == s || b.dead[j] || !(b.r[j] > 0.0) {
            continue;
        }
        let rel = [b.x[j] - b.x[s], b.y[j] - b.y[s], b.z[j] - b.z[s]];
        let along = rel[0] * obs[0] + rel[1] * obs[1] + rel[2] * obs[2];
        if along <= 0.0 {
            continue;
        }
        let d2 = (rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2] - along * along).max(0.0);
        let d = d2.sqrt();
        if d >= rs + b.r[j] {
            continue;
        }
        blocked += limb_weighted_overlap(rs, b.r[j], d, LIMB_U);
    }
    (1.0 - blocked).clamp(0.0, 1.0)
}
