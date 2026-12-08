//! A small, literature-anchored outcome map for planet-scale giant impacts.
//!
//! The analytic disk-mass formula in `collisions::impact_outcome` is
//! calibrated at one point (the Moon-forming impact) and has no memory of the
//! published dependence on impact parameter and velocity. This table replaces
//! it for the Moon-forming wedge. A row is
//! `(gamma, b_contact, v_contact/v_esc, m_disk / m_impactor)`.
//!
//! Anchors (rounded from the published suites; the interpolation is a model,
//! not a fit):
//!
//! * Canup (2004, Icarus 168, 433): a Mars-mass impactor (`gamma` ~ 0.1) at
//!   45 deg (`b` ~ 0.7) and `v` ~ 1.0-1.2 `v_esc` leaves a 1-3 lunar-mass
//!   disk, i.e. 0.12-0.30 of the impactor.
//! * Canup (2008, Icarus 196, 518): the disk peaks at grazing angles; a
//!   near-head-on impact leaves almost nothing.
//! * Reufer et al. (2012, Icarus 221, 296): a faster encounter leaves less
//!   bound material.
//! * Lock & Stewart (2017, JGR 122, 950): a high-energy, high-angular-momentum
//!   impact makes a synestia whose moon-forming reservoir is of the same
//!   order.
//!
//! The table deliberately covers only the Moon-forming wedge
//! (`0.02 <= gamma <= 0.2`); outside it the caller keeps the analytic
//! fallback. Inverse-distance weighting in `(log gamma, b, v)` keeps the small
//! table smooth, monotone between the anchors and deterministic; the
//! regularisation (`3e-2`) trades an exact hit at the anchor rows for a smooth
//! surface between them.

const ROWS: &[(f64, f64, f64, f64)] = &[
    // (gamma, b_contact, v/v_esc, m_disk/m_impactor)
    (0.05, 0.50, 1.0, 0.05),
    (0.05, 0.70, 1.0, 0.10),
    (0.05, 0.85, 1.0, 0.06),
    (0.107, 0.20, 1.0, 0.01),
    (0.107, 0.50, 1.0, 0.12),
    (0.107, 0.70, 1.0, 0.25),
    (0.107, 0.70, 1.3, 0.10),
    (0.107, 0.85, 1.0, 0.16),
    (0.15, 0.70, 1.0, 0.28),
];

/// Disk mass as a fraction of the impactor mass for a planet-scale giant
/// impact, or `None` outside the calibrated wedge.
///
/// `gamma` is the impactor-to-target mass ratio, `b` the dimensionless impact
/// parameter at contact, and `v_ratio` the contact speed in units of the pair's
/// escape speed. Both definitions match `collisions::ImpactRecord`.
pub(super) fn disk_mass_fraction(gamma: f64, b: f64, v_ratio: f64) -> Option<f64> {
    if !(0.02..=0.2).contains(&gamma)
        || !(0.05..=0.95).contains(&b)
        || !(0.8..=1.6).contains(&v_ratio)
    {
        return None;
    }
    let lg = gamma.ln();
    let mut wsum = 0.0;
    let mut fsum = 0.0;
    for &(g, bb, v, f) in ROWS {
        // Scales: a factor ~2 in gamma, 0.2 in b, 0.25 in v.
        let dg = (lg - g.ln()) / 0.7;
        let db = (b - bb) / 0.2;
        let dv = (v_ratio - v) / 0.25;
        let w = 1.0 / (dg * dg + db * db + dv * dv + 3e-2);
        wsum += w;
        fsum += w * f;
    }
    Some((fsum / wsum).clamp(0.0, 0.4))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The canonical Moon-forming point must land in the published 1-3 lunar
    /// disk range, and the trends (head-on, grazing, faster) must go the right
    /// way.
    #[test]
    fn impact_table_matches_the_published_anchors() {
        let f = disk_mass_fraction;
        let canon = f(0.107, 0.7, 1.0).expect("canonical point");
        assert!((0.20..=0.30).contains(&canon), "canonical fraction {canon}");

        let head_on = f(0.107, 0.2, 1.0).expect("head-on point");
        assert!(head_on < 0.04, "head-on fraction {head_on}");

        let fast = f(0.107, 0.7, 1.3).expect("fast point");
        assert!(fast < 0.6 * canon, "fast fraction {fast}");

        let grazing = f(0.107, 0.85, 1.0).expect("grazing point");
        assert!(grazing < canon, "grazing fraction {grazing}");

        // Half-Mars and the upper edge of the wedge.
        assert!(f(0.05, 0.7, 1.0).expect("half-Mars") > 0.0);
        assert!(f(0.15, 0.7, 1.0).expect("heavy impactor") > canon);

        // Outside the wedge the analytic fallback owns the outcome.
        assert!(f(0.5, 0.7, 1.0).is_none());
        assert!(f(0.107, 0.5, 0.5).is_none());
    }

    /// The disk grows with the impact parameter up to the grazing peak and
    /// falls again beyond it, smoothly enough that no branch inside the wedge
    /// sees a step.
    #[test]
    fn impact_table_rises_then_falls_with_the_impact_parameter() {
        let f = disk_mass_fraction;
        let mut prev = -1.0;
        for k in 0..=10 {
            let b = 0.2 + 0.5 * (k as f64 / 10.0);
            let v = f(0.107, b, 1.0).expect("inside the wedge");
            assert!(v >= prev - 1e-12, "disk fraction fell at b = {b}");
            prev = v;
        }
        let peak = f(0.107, 0.7, 1.0).unwrap();
        let grazing = f(0.107, 0.85, 1.0).unwrap();
        assert!(grazing < peak, "grazing {grazing} vs peak {peak}");
    }
}
