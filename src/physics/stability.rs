//! Orbital angles and a lightweight pair-stability census: the quantities a
//! user needs to see why two planets are (or are not) packed too tightly.
//!
//! This is deliberately a diagnostic, not a formation model: the spawned
//! architectures are already relaxed by the spawner's stability limits. The
//! window shows the osculating period ratio, the nearest low-order mean-motion
//! resonance, the mutual-Hill spacing and the resonant angle.

use super::*;

/// Node, argument of periapsis and mean anomaly of an osculating orbit, in
/// radians. Angle conventions follow the usual celestial-mechanics choice:
/// +z is the reference plane, `node` is measured from +x, and
/// `mean_longitude = node + arg_peri + mean_anomaly`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitAngles {
    pub node: f64,
    pub arg_peri: f64,
    pub mean_anomaly: f64,
    pub mean_longitude: f64,
}

/// Wrap `a` into `[0, 2π)`.
pub fn wrap_tau(a: f64) -> f64 {
    if !a.is_finite() {
        return 0.0;
    }
    a.rem_euclid(std::f64::consts::TAU)
}

/// Nearest low-order mean-motion resonance to `ratio`, up to order 6.
/// Returns `(p, q, |ratio − p/q|)`; ties are broken by the lower order.
pub fn nearest_resonance(ratio: f64) -> Option<(u32, u32, f64)> {
    if !(ratio > 0.0) || !ratio.is_finite() {
        return None;
    }
    let mut best: Option<(u32, u32, f64)> = None;
    for q in 1..=6u32 {
        for p in (q + 1)..=6u32 {
            let r = p as f64 / q as f64;
            let d = (ratio - r).abs();
            if best.is_none_or(|(bp, bq, bd)| {
                d < bd - 1e-12 || ((d - bd).abs() <= 1e-12 && p + q < bp + bq)
            }) {
                best = Some((p, q, d));
            }
        }
    }
    best
}

/// How comfortably a pair sits apart in mutual-Hill units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StabilityStatus {
    /// At least 8 mutual Hill radii apart (the spawner's conservative limit).
    Stable,
    /// 3–8 mutual Hill radii: close, but a resonant or quiet pair can survive.
    Tight,
    /// Less than 3 mutual Hill radii: the pair is likely to scatter.
    Unstable,
}

impl StabilityStatus {
    pub fn label(self) -> &'static str {
        match self {
            StabilityStatus::Stable => "stable",
            StabilityStatus::Tight => "tight",
            StabilityStatus::Unstable => "unstable",
        }
    }
}

/// One adjacent planet pair in a system.
#[derive(Clone, Debug)]
pub struct PairStability {
    pub inner: usize,
    pub outer: usize,
    pub period_ratio: f64,
    /// Nearest resonance as `(p, q)`; `None` for a non-positive/invalid ratio.
    pub resonance: Option<(u32, u32)>,
    /// `|period ratio − p/q|`; zero on an exact resonance.
    pub resonance_distance: f64,
    /// Separation in mutual Hill radii.
    pub hill_separation: f64,
    /// Resonant angle in radians, when the pair is close to `p:q` (within 5 %).
    pub resonant_angle: Option<f64>,
    pub status: StabilityStatus,
}

/// Mutual Hill radius of two planets around `star`.
fn mutual_hill(b: &Bodies, inner: usize, outer: usize, star: usize) -> f64 {
    let a_in = orbit_info(b, inner, star).semi_major;
    let a_out = orbit_info(b, outer, star).semi_major;
    if !(a_in > 0.0) || !(a_out > 0.0) || !(b.m[star] > 0.0) {
        return 0.0;
    }
    0.5 * (a_in + a_out) * (((b.m[inner] + b.m[outer]) / (3.0 * b.m[star])).max(0.0)).cbrt()
}

/// Pairwise stability census for the bound planets of `star` in `members`.
/// Only bodies whose parent is a host-like body (not a moon) are considered.
/// Pairs are ordered by semi-major axis, not by `members` order.
pub fn system_stability(b: &Bodies, star: usize, members: &[usize]) -> Vec<PairStability> {
    if star >= b.len() {
        return Vec::new();
    }
    let mut planets: Vec<(f64, usize)> = members
        .iter()
        .copied()
        .filter(|&i| {
            i != star
                && i < b.len()
                && !b.dead[i]
                && matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet)
                && find_parent(b, i).is_none_or(|p| is_host_kind(b.kind[p]))
        })
        .filter_map(|i| {
            let o = orbit_info(b, i, star);
            (o.bound && o.semi_major.is_finite() && o.semi_major > 0.0).then_some((o.semi_major, i))
        })
        .collect();
    planets.sort_by(|a, c| a.0.partial_cmp(&c.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = Vec::with_capacity(planets.len().saturating_sub(1));
    for pair in planets.windows(2) {
        let (a_in, inner) = pair[0];
        let (a_out, outer) = pair[1];
        let p_in = orbit_info(b, inner, star).period;
        let p_out = orbit_info(b, outer, star).period;
        let ratio = if p_in > 0.0 && p_in.is_finite() {
            p_out / p_in
        } else {
            f64::NAN
        };
        let res = nearest_resonance(ratio);
        let hill = mutual_hill(b, inner, outer, star);
        let hill_separation = if hill > 0.0 {
            (a_out - a_in) / hill
        } else {
            f64::INFINITY
        };
        let status = if hill_separation >= 8.0 {
            StabilityStatus::Stable
        } else if hill_separation >= 3.0 {
            StabilityStatus::Tight
        } else {
            StabilityStatus::Unstable
        };
        let resonant_angle = if let Some((p, q, d)) = res
            && ratio > 0.0
            && d <= 0.05 * ratio
            && let (Some(ai), Some(ao)) =
                (orbit_angles(b, inner, star), orbit_angles(b, outer, star))
        {
            let varpi = wrap_tau(ai.node + ai.arg_peri);
            Some(wrap_tau(
                p as f64 * ao.mean_longitude
                    - q as f64 * ai.mean_longitude
                    - (p as f64 - q as f64) * varpi,
            ))
        } else {
            None
        };
        out.push(PairStability {
            inner,
            outer,
            period_ratio: ratio,
            resonance: res.map(|(p, q, _)| (p, q)),
            resonance_distance: res.map_or(f64::NAN, |(_, _, d)| d),
            hill_separation,
            resonant_angle,
            status,
        });
    }
    out
}

/// Osculating angles of body `i` about `parent`. Returns `None` for a
/// degenerate state (zero radius or angular momentum) and for hyperbolic
/// orbits, whose mean anomaly is not defined.
pub fn orbit_angles(b: &Bodies, i: usize, parent: usize) -> Option<OrbitAngles> {
    let r = [
        b.x[i] - b.x[parent],
        b.y[i] - b.y[parent],
        b.z[i] - b.z[parent],
    ];
    let v = [
        b.vx[i] - b.vx[parent],
        b.vy[i] - b.vy[parent],
        b.vz[i] - b.vz[parent],
    ];
    let rn = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
    let h = [
        r[1] * v[2] - r[2] * v[1],
        r[2] * v[0] - r[0] * v[2],
        r[0] * v[1] - r[1] * v[0],
    ];
    let hn = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
    if !(rn > 0.0) || !(hn > 0.0) {
        return None;
    }
    let h_hat = [h[0] / hn, h[1] / hn, h[2] / hn];
    let mu = G * (b.m[i] + b.m[parent]);
    let e = [
        (v[1] * h[2] - v[2] * h[1]) / mu - r[0] / rn,
        (v[2] * h[0] - v[0] * h[2]) / mu - r[1] / rn,
        (v[0] * h[1] - v[1] * h[0]) / mu - r[2] / rn,
    ];
    let ecc = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt();
    if ecc >= 1.0 {
        return None;
    }
    // Ascending-node direction n = z × h = (−h_y, h_x, 0).
    let n = [-h[1], h[0], 0.0];
    let nn = (n[0] * n[0] + n[1] * n[1]).sqrt();
    let node = if nn > 0.0 {
        n[1].atan2(n[0]).rem_euclid(std::f64::consts::TAU)
    } else {
        0.0
    };
    let n_hat = if nn > 0.0 {
        [n[0] / nn, n[1] / nn, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let e_hat = if ecc > 1e-12 {
        [e[0] / ecc, e[1] / ecc, e[2] / ecc]
    } else {
        [1.0, 0.0, 0.0]
    };
    let arg_peri = if ecc > 1e-12 && nn > 0.0 {
        let cosw = n_hat[0] * e_hat[0] + n_hat[1] * e_hat[1] + n_hat[2] * e_hat[2];
        let cross = [
            n_hat[1] * e_hat[2] - n_hat[2] * e_hat[1],
            n_hat[2] * e_hat[0] - n_hat[0] * e_hat[2],
            n_hat[0] * e_hat[1] - n_hat[1] * e_hat[0],
        ];
        let sinw = h_hat[0] * cross[0] + h_hat[1] * cross[1] + h_hat[2] * cross[2];
        wrap_tau(sinw.atan2(cosw))
    } else {
        0.0
    };
    let r_hat = [r[0] / rn, r[1] / rn, r[2] / rn];
    let cosnu = e_hat[0] * r_hat[0] + e_hat[1] * r_hat[1] + e_hat[2] * r_hat[2];
    let cross = [
        e_hat[1] * r_hat[2] - e_hat[2] * r_hat[1],
        e_hat[2] * r_hat[0] - e_hat[0] * r_hat[2],
        e_hat[0] * r_hat[1] - e_hat[1] * r_hat[0],
    ];
    let sinnu = h_hat[0] * cross[0] + h_hat[1] * cross[1] + h_hat[2] * cross[2];
    // True anomaly. At e = 0 the eccentricity vector is undefined, so the
    // true longitude is measured from the node instead.
    let nu = if ecc > 1e-12 {
        sinnu.atan2(cosnu)
    } else {
        let cosl = n_hat[0] * r_hat[0] + n_hat[1] * r_hat[1] + n_hat[2] * r_hat[2];
        let cross = [
            n_hat[1] * r_hat[2] - n_hat[2] * r_hat[1],
            n_hat[2] * r_hat[0] - n_hat[0] * r_hat[2],
            n_hat[0] * r_hat[1] - n_hat[1] * r_hat[0],
        ];
        let sinl = h_hat[0] * cross[0] + h_hat[1] * cross[1] + h_hat[2] * cross[2];
        sinl.atan2(cosl)
    };
    let mean_anomaly = if ecc > 1e-12 {
        // tan(E/2) = sqrt((1 − e)/(1 + e)) tan(ν/2), then M = E − e sin E.
        let half = 0.5 * nu;
        let e_anom = 2.0 * ((1.0 - ecc).sqrt() * half.sin()).atan2((1.0 + ecc).sqrt() * half.cos());
        wrap_tau(e_anom - ecc * e_anom.sin())
    } else {
        wrap_tau(nu)
    };
    Some(OrbitAngles {
        node,
        arg_peri,
        mean_anomaly,
        mean_longitude: wrap_tau(node + arg_peri + mean_anomaly),
    })
}
