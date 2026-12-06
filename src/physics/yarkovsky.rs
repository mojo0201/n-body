//! Yarkovsky drift for small bodies.
//!
//! A rotating rock absorbs sunlight and re-emits the heat after a delay, so
//! the thermal recoil has a component along its orbital velocity. Prograde
//! rotators gain energy and drift outward; retrograde rotators drift inward.
//! The transverse acceleration is modelled as
//!
//! ```text
//! a_t = f · (π R² S / c) / m,   f = 0.1 / (1 + (R / 40 km)²)
//! ```
//!
//! with S the stellar flux at the body, giving ~10⁻⁴ AU/Myr for a 1 km
//! asteroid at 2.5 AU. `f` falls off for large bodies (their thermal skin is
//! thin compared with their size) and for rocks too small to hold a thermal
//! gradient is not modelled. A body with a spin vector uses the sign of
//! `spin · h_hat`; a small body with no spin falls back to a deterministic ±
//! drawn from the body id, so there is no RNG use. The physical rate is far
//! too slow to see, so `yarkovsky_boost` scales it up (1 in physical mode).

use super::*;

/// Boost on the Yarkovsky acceleration (1 in physical mode).
pub const YARKOVSKY_BOOST: f64 = 1e4;

pub fn yarkovsky_boost() -> f64 {
    if physical_mode() {
        1.0
    } else {
        YARKOVSKY_BOOST
    }
}

/// Largest radius (Gm) that is treated: 100 km.
const YARKOVSKY_R_MAX: f64 = 1e-4;
const L_SUN_W: f64 = 3.828e26;
const C_SI: f64 = 2.997_924_58e8;

#[inline]
fn spin_sign(id: u64) -> f64 {
    if (id.wrapping_mul(2_654_435_761) >> 13) & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

fn is_yarkovsky_origin(o: BodyOrigin) -> bool {
    matches!(
        o,
        BodyOrigin::AsteroidBelt
            | BodyOrigin::Hilda
            | BodyOrigin::Trojan
            | BodyOrigin::BackgroundDebris
            | BodyOrigin::ImpactDebris
            | BodyOrigin::TidalDebris
            // The NEO population is the one the effect is measured on. Centaurs
            // and the Kuiper families are left out with the rest of the icy
            // bodies: for them sublimation, not re-radiation, dominates, and
            // the model handles that through the comet/dust path instead.
            | BodyOrigin::NearEarth
            // Active asteroids are main-belt rocks; Yarkovsky still acts on
            // them even though their dust output is handled by the coma path.
            | BodyOrigin::ActiveAsteroid
    )
}

/// Apply the Yarkovsky transverse acceleration to every small rocky body
/// that has a luminous host. Non-conservative: the kinetic-energy change is
/// folded into `energy_offset`.
pub(super) fn yarkovsky(b: &mut Bodies, dt: f64) {
    let n = b.len();
    if n < 2 || !b.parent_cache_valid {
        return;
    }
    let boost = yarkovsky_boost();
    let tu = time_unit_s();
    let len_m = LEN_KM * 1e3;
    // Luminosity of each host, computed once per call.
    let mut lum: Vec<Option<f64>> = vec![None; n];
    // Belt-family bodies are unparented by design (the UI reports them
    // relative to the primary), so they fall back to the nearest host.
    let hosts: Vec<usize> = (0..n)
        .filter(|&k| !b.dead[k] && is_host_kind(b.kind[k]))
        .collect();

    for j in 0..n {
        if b.dead[j]
            || !is_yarkovsky_origin(b.origin[j])
            || !(b.r[j] > 0.0)
            || b.r[j] > YARKOVSKY_R_MAX
            || !(b.m[j] > 0.0)
        {
            continue;
        }
        let h = match b.parent_cache.get(j).copied().flatten() {
            Some(h) => h,
            None => match nearest_host(b, &hosts, j) {
                Some(h) => h,
                None => continue,
            },
        };
        if h >= n || !is_host_kind(b.kind[h]) {
            continue;
        }
        let l = *lum[h].get_or_insert_with(|| luminosity_of(b, h));
        if !(l > 0.0) {
            continue;
        }
        let dx = b.x[j] - b.x[h];
        let dy = b.y[j] - b.y[h];
        let dz = b.z[j] - b.z[h];
        let dvx = b.vx[j] - b.vx[h];
        let dvy = b.vy[j] - b.vy[h];
        let dvz = b.vz[j] - b.vz[h];
        let v = (dvx * dvx + dvy * dvy + dvz * dvz).sqrt();
        let d2 = dx * dx + dy * dy + dz * dz;
        if !(v > 0.0) || !(d2 > 0.0) {
            continue;
        }
        let d_m2 = d2 * len_m * len_m;
        let s_flux = L_SUN_W * l / (4.0 * std::f64::consts::PI * d_m2);
        let r_m = b.r[j] * len_m;
        let r_km = b.r[j] * LEN_KM;
        let f = 0.1 / (1.0 + (r_km / 40.0) * (r_km / 40.0));
        let force = f * std::f64::consts::PI * r_m * r_m * s_flux / C_SI;
        let a_si = force / (b.m[j] * MASS_KG);
        // A real spin vector wins; the id fallback keeps every existing
        // spin-less belt body bit-identical.
        let sign = if b.spin_mag(j) > 0.0 {
            let h = [
                dy * dvz - dz * dvy,
                dz * dvx - dx * dvz,
                dx * dvy - dy * dvx,
            ];
            let hm = h[0].hypot(h[1]).hypot(h[2]);
            if hm > 0.0 {
                let s = b.spin_vec(j);
                let dot = s[0] * h[0] + s[1] * h[1] + s[2] * h[2];
                if dot >= 0.0 { 1.0 } else { -1.0 }
            } else {
                spin_sign(b.id[j])
            }
        } else {
            spin_sign(b.id[j])
        };
        // SI → simulation units, with the sign of the spin.
        let a_sim = sign * a_si * boost * tu * tu / len_m;
        let dv = a_sim * dt;
        let ke0 = 0.5 * b.m[j] * (b.vx[j] * b.vx[j] + b.vy[j] * b.vy[j] + b.vz[j] * b.vz[j]);
        // Diurnal Yarkovsky: along the orbital velocity.
        b.vx[j] += dv * dvx / v;
        b.vy[j] += dv * dvy / v;
        b.vz[j] += dv * dvz / v;
        // Radiation pressure: β times the host's gravity, radially outward.
        // Negligible for planetesimals (β ~ 1e-10 at 100 km) and dominant for
        // the sub-micrometre grains that the dust model tracks separately.
        let beta = radiation_beta(b.r[j], b.bulk_density[j], l, b.m[h] / M_SUN_ME);
        if beta > 0.0 {
            let mu = G * (b.m[h] + b.m[j]);
            let dvr = beta * mu / (d2 * d2.sqrt()) * dt;
            b.vx[j] += dvr * dx;
            b.vy[j] += dvr * dy;
            b.vz[j] += dvr * dz;
        }
        if b.e_pre.is_none() {
            let ke1 = 0.5 * b.m[j] * (b.vx[j] * b.vx[j] + b.vy[j] * b.vy[j] + b.vz[j] * b.vz[j]);
            b.stats.energy_offset += ke1 - ke0;
        }
    }
}

/// Nearest live host to body `j`, used for small bodies that have no cached
/// parent (belt, Trojan and Hilda origins are unparented by design).
fn nearest_host(b: &Bodies, hosts: &[usize], j: usize) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for &h in hosts {
        if h == j {
            continue;
        }
        let dx = b.x[h] - b.x[j];
        let dy = b.y[h] - b.y[j];
        let dz = b.z[h] - b.z[j];
        let d2 = dx * dx + dy * dy + dz * dz;
        if best.is_none_or(|(_, bd)| d2 < bd) {
            best = Some((h, d2));
        }
    }
    best.map(|(h, _)| h)
}

/// Radiation-pressure ratio β = F_rad / F_grav (Q_pr = 1) for a body of radius
/// `radius_gm` and bulk density `rho_gcc` about a host of luminosity `l` (L☉)
/// and mass `m_host_sun` (M☉).
///
/// Vanishes for planetesimals — a 100 km rock is ≈1e-10 — and passes the 1/2
/// blow-out limit only for sub-micrometre grains, which is why the dust model
/// tracks those separately.
pub(super) fn radiation_beta(radius_gm: f64, rho_gcc: f64, l: f64, m_host_sun: f64) -> f64 {
    if !(radius_gm > 0.0) || !(rho_gcc > 0.0) || !(l > 0.0) || !(m_host_sun > 0.0) {
        return 0.0;
    }
    let s_um = radius_gm * 1e15; // 1 Gm = 1e15 µm
    (0.57 * (l / m_host_sun) / (rho_gcc * s_um)).max(0.0)
}
