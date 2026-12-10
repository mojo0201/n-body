//! A small, literature-anchored outcome map for planet-scale giant impacts.
//!
//! The analytic disk-mass formula in `collisions::impact_outcome` is
//! calibrated at one point (the Moon-forming impact) and has no memory of the
//! published dependence on impact parameter and velocity. This table replaces
//! it for the Moon-forming wedge. A row is
//! `(gamma, b_contact, v_contact/v_esc, m_disk/m_impactor, L_disk/L_pair,
//! f_iron_disk)`.
//!
//! The mass column drives the resolved disk population. The angular-momentum
//! column is the published partition between the disk and the survivor's
//! spin and is recorded on `ImpactRecord` for calibration; the live disk's
//! measured share is an outcome of the fragment launch. The iron column is the
//! disk's iron mass fraction, used for the ejecta's core reservoir.
//!
//! Anchors (rounded from the published suites; the interpolation is a model,
//! not a fit):
//!
//! * Canup (2004, Icarus 168, 433): a Mars-mass impactor (`gamma` ~ 0.1) at
//!   45 deg (`b` ~ 0.7) and `v` ~ 1.0-1.2 `v_esc` leaves a 1-3 lunar-mass
//!   disk, i.e. 0.12-0.30 of the impactor, holding 0.30-0.37 `L_EM` of the
//!   ~1.2-1.3 `L_EM` the pair brings in: a disk share of ~0.24-0.30. The
//!   canonical row takes 0.25.
//! * Nakajima & Stevenson (2014, EPSL 403, 168): the standard case
//!   (`gamma` 0.13, `b` 0.75, `v` 1.0) leaves a 1.35 lunar-mass disk with
//!   `L_D` ~ 0.26, consistent with the canonical row.
//!
//! The angular-momentum column is the published canonical share, with the
//! other rows' shares scaled from it in proportion to their earlier relative
//! values (head-on lowest, grazing highest, faster lower); only the canonical
//! point is directly anchored.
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

const ROWS: &[(f64, f64, f64, f64, f64, f64)] = &[
    // (gamma, b_contact, v/v_esc, m_disk/m_impactor, L_disk/L_pair, f_iron_disk)
    (0.05, 0.50, 1.0, 0.05, 0.19, 0.020),
    (0.05, 0.70, 1.0, 0.10, 0.23, 0.020),
    (0.05, 0.85, 1.0, 0.06, 0.24, 0.010),
    (0.107, 0.20, 1.0, 0.01, 0.10, 0.040),
    (0.107, 0.50, 1.0, 0.12, 0.21, 0.030),
    (0.107, 0.70, 1.0, 0.25, 0.25, 0.020),
    (0.107, 0.70, 1.3, 0.10, 0.19, 0.030),
    (0.107, 0.85, 1.0, 0.16, 0.27, 0.010),
    (0.15, 0.70, 1.0, 0.28, 0.26, 0.020),
];

/// The interpolated giant-impact outcome inside the Moon-forming wedge.
///
/// `mass_fraction` is the disk mass per unit impactor mass, `l_fraction` the
/// disk's share of the pair-relative angular momentum, and `iron_fraction` the
/// disk's iron mass fraction. All three are inverse-distance interpolations of
/// the same anchor set; the iron column is deliberately coarse (the published
/// disks are nearly iron-free, 0-4 %).
#[derive(Clone, Copy, Debug)]
pub(super) struct DiskOutcome {
    pub mass_fraction: f64,
    pub l_fraction: f64,
    pub iron_fraction: f64,
}

/// Giant-impact outcome at `(gamma, b, v_ratio)`, or `None` outside the
/// calibrated Moon-forming wedge.
pub(super) fn disk_outcome(gamma: f64, b: f64, v_ratio: f64) -> Option<DiskOutcome> {
    if !(0.02..=0.2).contains(&gamma)
        || !(0.05..=0.95).contains(&b)
        || !(0.8..=1.6).contains(&v_ratio)
    {
        return None;
    }
    let lg = gamma.ln();
    let mut wsum = 0.0;
    let (mut m, mut l, mut fe) = (0.0, 0.0, 0.0);
    for &(g, bb, v, mm, ll, ff) in ROWS {
        // Scales: a factor ~2 in gamma, 0.2 in b, 0.25 in v.
        let dg = (lg - g.ln()) / 0.7;
        let db = (b - bb) / 0.2;
        let dv = (v_ratio - v) / 0.25;
        let w = 1.0 / (dg * dg + db * db + dv * dv + 3e-2);
        wsum += w;
        m += w * mm;
        l += w * ll;
        fe += w * ff;
    }
    Some(DiskOutcome {
        mass_fraction: (m / wsum).clamp(0.0, 0.4),
        l_fraction: (l / wsum).clamp(0.05, 0.95),
        iron_fraction: (fe / wsum).clamp(0.0, 0.06),
    })
}

/// Disk mass as a fraction of the impactor mass. Kept as the mass-only accessor
/// used by the calibration tests; the live path uses [`disk_outcome`].
pub(super) fn disk_mass_fraction(gamma: f64, b: f64, v_ratio: f64) -> Option<f64> {
    disk_outcome(gamma, b, v_ratio).map(|o| o.mass_fraction)
}

/// Hit-and-run parameters: `(gamma, v/v_esc, b_crit, strip_fraction,
/// restitution, x_crit)`.
///
/// The grazing-impact suites (Asphaug, Agnor & Williams 2006; Leinhardt &
/// Stewart 2012; Movshovitz et al. 2016) show that a grazing encounter
/// survives above a mass-ratio-dependent impact parameter, strips a small
/// fraction of the impacting mantle and stays close to elastic (e ~ 0.3-0.5).
/// Comparable-mass pairs have no hit-and-run window; the row at gamma = 1 sets
/// `b_crit = 1.0` and `x_crit = 0.0`, so the branch is never taken.
const HIT_RUN_ROWS: &[(f64, f64, f64, f64, f64, f64)] = &[
    (0.05, 1.2, 0.75, 0.15, 0.45, 0.45),
    (0.10, 1.2, 0.80, 0.20, 0.45, 0.45),
    (0.10, 1.6, 0.70, 0.10, 0.30, 0.40),
    (0.30, 1.2, 0.85, 0.25, 0.45, 0.40),
    (0.50, 1.2, 0.85, 0.15, 0.45, 0.40),
    (1.00, 1.2, 1.00, 0.00, 0.45, 0.00),
];

/// `(b_crit, strip_fraction, restitution, x_crit)` for a hit-and-run
/// candidate, or `None` outside the calibrated wedge (`gamma` 0.02-1,
/// `v/v_esc` 1.0-2.0). Inverse-distance weighting in `(log gamma, v)` keeps
/// the table smooth; the b/x comparison itself is done by `collide`.
pub(super) fn hit_run_params(gamma: f64, v_ratio: f64) -> Option<(f64, f64, f64, f64)> {
    if !(0.02..=1.0).contains(&gamma) || !(1.0..=2.0).contains(&v_ratio) {
        return None;
    }
    if gamma >= 0.8 {
        // A comparable-mass grazing impact is disruptive, not a hit-and-run:
        // `b_crit = 1` (no physical b exceeds it) and `x_crit = 0`.
        return Some((1.0, 0.0, 0.45, 0.0));
    }
    let lg = gamma.ln();
    let (mut ws, mut b, mut s, mut r, mut x) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &(g, v, bb, ss, rr, xx) in HIT_RUN_ROWS {
        let dg = (lg - g.ln()) / 1.0;
        let dv = (v_ratio - v) / 0.4;
        let w = 1.0 / (dg * dg + dv * dv + 3e-2);
        ws += w;
        b += w * bb;
        s += w * ss;
        r += w * rr;
        x += w * xx;
    }
    Some((b / ws, s / ws, r / ws, x / ws))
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

    /// The hit-and-run boundary rises with the mass ratio, the strip fraction
    /// falls as the impactor approaches the target mass, and a comparable-mass
    /// pair has no hit-and-run window.
    #[test]
    fn hit_run_table_matches_the_grazing_anchors() {
        let (b_small, s_small, _, x_small) = hit_run_params(0.1, 1.2).expect("small impactor");
        let (b_mid, s_mid, _, _) = hit_run_params(0.5, 1.2).expect("mid impactor");
        let (b_equal, s_equal, _, x_equal) = hit_run_params(1.0, 1.2).expect("equal masses");
        assert!(b_small < b_mid && b_mid <= b_equal);
        assert!(b_small > 0.7 && b_small < 0.9, "b_crit {b_small}");
        assert!(s_small >= s_mid && s_mid >= s_equal);
        assert!(s_equal < 1e-3, "equal-mass strip {s_equal}");
        assert!(x_small > 0.3 && x_equal < 1e-3);
        let (fast, _, _, _) = hit_run_params(0.1, 1.6).expect("fast");
        assert!(fast < b_small, "faster encounter must need a higher b");
        assert!(hit_run_params(0.5, 0.9).is_none());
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

    /// The canonical point's disk angular-momentum share and iron fraction are
    /// in the published ranges; a faster or more head-on impact carries away
    /// less angular momentum in the disk.
    #[test]
    fn impact_table_carries_l_and_iron_columns() {
        let canonical = disk_outcome(0.107, 0.70, 1.0).expect("canonical point");
        assert!(
            (0.22..=0.30).contains(&canonical.l_fraction),
            "canonical L share {}",
            canonical.l_fraction
        );
        assert!(
            (0.0..=0.04).contains(&canonical.iron_fraction),
            "canonical iron fraction {}",
            canonical.iron_fraction
        );
        let fast = disk_outcome(0.107, 0.70, 1.3).expect("fast point");
        assert!(
            fast.l_fraction < canonical.l_fraction,
            "faster impact kept more L: {} vs {}",
            fast.l_fraction,
            canonical.l_fraction
        );
        let head_on = disk_outcome(0.107, 0.20, 1.0).expect("head-on point");
        assert!(
            head_on.l_fraction < canonical.l_fraction,
            "head-on impact kept more L"
        );
        assert!(disk_outcome(0.5, 0.7, 1.0).is_none());
    }
}
