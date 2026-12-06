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
/// YORP torque scale. Deliberately tiny: the effect is slow even with the
/// Yarkovsky boost, and the breakup cap in `breakup_spin` bounds it.
const YORP_RATE: f64 = 1e-6;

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

/// Give a small body a deterministic spin if it has none. The draw is private:
/// it is seeded from the body's id and mass, not from the main spawn stream, so
/// adding it cannot renumber any later generated body.
pub(super) fn ensure_small_body_spin(b: &mut Bodies, i: usize) {
    if i >= b.len() || b.dead[i] || b.spin_mag(i) > 0.0 || b.pole[i].is_some() {
        return;
    }
    if !is_yarkovsky_origin(b.origin[i])
        || !(b.r[i] > 0.0)
        || b.r[i] > YARKOVSKY_R_MAX
        || !(b.m[i] > 0.0)
    {
        return;
    }
    let mut rng = XorShift::new(
        (b.id[i] as u128) << 64 | (b.m[i].to_bits() as u128) | 0x5921_4B41_524B_4F56, // "YARKOV"
    );
    // Asteroid spin periods span roughly 2–20 h; the exact period is not
    // observable at this scale, but it gives the obliquity a real value.
    let period_h = 2.0 + 18.0 * rng.next_f64();
    let mag = spin_for_period(BodyKind::DwarfPlanet, b.m[i], b.r[i], period_h * 3600.0);
    let cos_i = (1.0 - 2.0 * rng.next_f64()).clamp(-1.0, 1.0);
    let node = std::f64::consts::TAU * rng.next_f64();
    let sin_i = (1.0 - cos_i * cos_i).max(0.0).sqrt();
    let axis = [sin_i * node.cos(), sin_i * node.sin(), cos_i];
    b.set_spin_vec(i, [mag * axis[0], mag * axis[1], mag * axis[2]]);
    b.pole[i] = Some(axis);
}

/// Spin angular momentum at the strengthless rotational-breakup limit for a
/// body of mass `m`, radius `r` and bulk density `rho` (g/cm³).
fn breakup_spin(m: f64, r: f64, rho: f64) -> f64 {
    if !(m > 0.0) || !(r > 0.0) || !(rho > 0.0) {
        return 0.0;
    }
    let rho_si = rho * 1000.0;
    let omega_si = (4.0 * std::f64::consts::PI * G_SI * rho_si / 3.0).sqrt();
    let omega_sim = omega_si * time_unit_s();
    // Uniform-sphere I = 0.3 m r² (the same factor `spin_for_period` uses).
    0.3 * m * r * r * omega_sim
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
        // Give an unspun small body a deterministic spin before reading its
        // obliquity. This is a private draw: it cannot affect the spawn stream.
        ensure_small_body_spin(b, j);
        let hvec = [
            dy * dvz - dz * dvy,
            dz * dvx - dx * dvz,
            dx * dvy - dy * dvx,
        ];
        let hm = hvec[0].hypot(hvec[1]).hypot(hvec[2]);
        let h_hat = if hm > 0.0 {
            [hvec[0] / hm, hvec[1] / hm, hvec[2] / hm]
        } else {
            [0.0, 0.0, 1.0]
        };
        // cos ε is the alignment of the spin axis with the orbital normal.
        // A real spin vector wins; the id fallback keeps every spin-less body
        // behaving like the pre-obliquity model (cos ε = ±1, no seasonal term).
        let spin = b.spin_vec(j);
        let spin_m = b.spin_mag(j);
        let cos_eps = if spin_m > 0.0 {
            (spin[0] * h_hat[0] + spin[1] * h_hat[1] + spin[2] * h_hat[2]) / spin_m
        } else {
            spin_sign(b.id[j])
        };
        let cos_eps = cos_eps.clamp(-1.0, 1.0);
        let sin_eps = (1.0 - cos_eps * cos_eps).max(0.0).sqrt();
        // SI → simulation units, including the boost.
        let a_sim = a_si * boost * tu * tu / len_m;
        // Diurnal Yarkovsky: along the orbital velocity, maximum for a pole
        // aligned or anti-aligned with the orbit, zero at 90°.
        let dv = cos_eps.abs() * a_sim * dt;
        let sign = if cos_eps >= 0.0 { 1.0 } else { -1.0 };
        let ke0 = 0.5 * b.m[j] * (b.vx[j] * b.vx[j] + b.vy[j] * b.vy[j] + b.vz[j] * b.vz[j]);
        b.vx[j] += sign * dv * dvx / v;
        b.vy[j] += sign * dv * dvy / v;
        b.vz[j] += sign * dv * dvz / v;
        // Seasonal Yarkovsky: a radial term proportional to sin ε that changes
        // sign as the body moves around its orbit. This is a deliberately
        // reduced model; it captures the obliquity dependence (and vanishes
        // for an aligned pole) without solving the full thermal diffusion.
        if sin_eps > 0.0 {
            let r_hat = [dx / d2.sqrt(), dy / d2.sqrt(), dz / d2.sqrt()];
            let vr = dvx * r_hat[0] + dvy * r_hat[1] + dvz * r_hat[2];
            let t = [
                dvx - vr * r_hat[0],
                dvy - vr * r_hat[1],
                dvz - vr * r_hat[2],
            ];
            let tm = t[0].hypot(t[1]).hypot(t[2]);
            if tm > 0.0 {
                let t_hat = [t[0] / tm, t[1] / tm, t[2] / tm];
                let cross = [
                    r_hat[1] * t_hat[2] - r_hat[2] * t_hat[1],
                    r_hat[2] * t_hat[0] - r_hat[0] * t_hat[2],
                    r_hat[0] * t_hat[1] - r_hat[1] * t_hat[0],
                ];
                let phase = h_hat[0] * cross[0] + h_hat[1] * cross[1] + h_hat[2] * cross[2];
                let dvr = sin_eps * phase * a_sim * dt;
                b.vx[j] += dvr * r_hat[0];
                b.vy[j] += dvr * r_hat[1];
                b.vz[j] += dvr * r_hat[2];
            }
        }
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
        // YORP: a small torque that spins the body up or down. It vanishes for
        // an aligned pole and changes sign across 45°; the strengthless
        // breakup limit caps the result so a boosted run cannot spin a rock
        // past disruption.
        let yorp =
            YORP_RATE * boost * s_flux * (r_m / (d_m2.sqrt())).powi(2) * (2.0 * sin_eps * cos_eps);
        if yorp != 0.0 && spin_m > 0.0 {
            let cap = breakup_spin(b.m[j], b.r[j], b.bulk_density[j].max(1.0));
            let scale = if cap > 0.0 {
                (1.0 + yorp * dt).min(cap / spin_m)
            } else {
                1.0 + yorp * dt
            };
            if scale != 1.0 && scale > 0.0 {
                b.set_spin_vec(j, [spin[0] * scale, spin[1] * scale, spin[2] * scale]);
            }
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
