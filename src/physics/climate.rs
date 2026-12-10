//! Surface temperature estimate: equilibrium temperature plus a greenhouse term.
//!
//! ```text
//! T_surf = T_eq(A) · (1 + ¾ τ)^¼        (grey atmosphere)
//! ```
//!
//! A rough one-zone model, not a climate model:
//! * Atmosphere: kept when the escape speed is high enough for the temperature,
//!   `v_esc² / (T_eq · S^¼)`. Escape is driven by the star's heating as well as
//!   by gravity, so the flux belongs in the test, but only weakly. Mars's
//!   `v_esc²/T_eq` is 0.12 against Titan's 0.085, yet Mars has only a thin
//!   atmosphere while Titan's is three times denser than Earth's — the Sun heats
//!   Mars 40× harder. Calibrated so Mercury and the Moon are airless, Mars and
//!   the Galilean moons thin, and Venus, Earth and Titan thick: S^¼ is the only
//!   exponent that separates all nine, since a gravity-only test cannot put
//!   Titan above Mars and √S puts Ganymede above Venus.
//! * Optical depth τ: 0.84 for an Earth-like atmosphere (gives 288 K at 1 S⊕),
//!   up to ×2.5 towards the cold edge of the habitable zone (the carbonate–
//!   silicate thermostat), and rising to ~47 beyond the moist-greenhouse limit
//!   (a runaway greenhouse; gives Venus's 735 K).
//! * Albedo: 0.12 bare rock, 0.30 with an atmosphere, 0.55 when frozen over
//!   (ice–albedo feedback), 0.35 cloud tops for gas and ice giants.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Atmosphere {
    /// Gas or ice giant: no surface, the temperature is that of the cloud tops.
    Giant,
    None,
    Thin,
    Full,
    /// Full atmosphere past the moist-greenhouse limit.
    Runaway,
}

#[derive(Clone, Copy, Debug)]
pub struct SurfaceClimate {
    pub atmosphere: Atmosphere,
    pub albedo: f64,
    pub t_surface: f64,
    pub frozen: bool,
}

const V_ESC_EARTH_KMS: f64 = 11.19;
const TAU_EARTH: f64 = 0.84;
/// Optical depth past the moist-greenhouse limit, calibrated to Venus: 735 K at
/// its 1.91 S⊕ (33 gave only 675 K, 62 K below the real planet).
const TAU_RUNAWAY: f64 = 47.0;

/// Escape speed in km/s.
fn escape_speed_kms(m: f64, r: f64) -> f64 {
    V_ESC_EARTH_KMS * (m / (r / R_EARTH_GM)).sqrt()
}

/// Solar constant in W/m²: the flux 1 AU from the Sun, i.e. one S⊕.
const SOLAR_CONSTANT_W_M2: f64 = 1361.0;

/// Extra flux in S⊕ equivalent to `heat_w` watts of internal heat on a body of
/// radius `radius_gm`. Measured over the cross-section (πR²) so it can be added
/// to a stellar flux and fed through `equilibrium_temp`, which already folds in
/// the 4πR² re-radiation. Io's ~10¹⁴ W comes to ~0.007 S⊕, about 80 K.
pub fn heating_flux_s(radius_gm: f64, heat_w: f64) -> f64 {
    let r_m = radius_gm * LEN_KM * 1e3;
    if !(r_m > 0.0) || !(heat_w > 0.0) {
        return 0.0;
    }
    heat_w / (std::f64::consts::PI * r_m * r_m * SOLAR_CONSTANT_W_M2)
}

/// Estimate the surface climate of planet `i` at stellar flux `s` (S⊕), with the
/// habitable-zone flux limits `(hz_in, hz_out)` of its star(s), plus `heat_w`
/// watts of internal (tidal) heating spread over its surface.
pub fn surface_climate(
    b: &Bodies,
    i: usize,
    s: f64,
    hz_in: f64,
    hz_out: f64,
    heat_w: f64,
) -> SurfaceClimate {
    let s = s + heating_flux_s(b.r[i], heat_w);
    let giant = b.m[i] > 10.0 && b.bulk_density[i] < 2.5;
    if giant {
        return SurfaceClimate {
            atmosphere: Atmosphere::Giant,
            albedo: 0.35,
            t_surface: equilibrium_temp_albedo(s, 0.35),
            frozen: false,
        };
    }
    let v = escape_speed_kms(b.m[i], b.r[i]);
    let t_bare = equilibrium_temp_albedo(s, 0.30);
    // Escape speed against thermal escape, v_esc² / T_eq, weighted by the fourth
    // root of the flux (see the module doc: it is the only exponent that puts
    // every Solar System body in the class it belongs to).
    let hold = v * v / (t_bare.max(20.0) * s.max(1e-6).powf(0.25));
    let mut atm = if hold < 0.05 {
        Atmosphere::None
    } else if hold < 0.20 {
        Atmosphere::Thin
    } else {
        Atmosphere::Full
    };
    let mut tau = match atm {
        Atmosphere::None => 0.0,
        Atmosphere::Thin => 0.05,
        _ => {
            let cold = if hz_out > 0.0 && s < 1.0 {
                ((1.0 - s) / (1.0 - hz_out).max(0.1)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = TAU_EARTH * (1.0 + 1.5 * cold);
            if s > hz_in {
                let x = ((s / hz_in - 1.0) / 0.7).clamp(0.0, 1.0);
                t = (TAU_EARTH.ln() + (TAU_RUNAWAY / TAU_EARTH).ln() * x).exp();
                if x >= 1.0 {
                    atm = Atmosphere::Runaway;
                }
            }
            t
        }
    };
    let mut albedo = if atm == Atmosphere::None { 0.12 } else { 0.30 };
    let mut t = equilibrium_temp_albedo(s, albedo) * (1.0 + 0.75 * tau).powf(0.25);
    let mut frozen = false;
    if matches!(atm, Atmosphere::Full) && t < 250.0 && b.class[i] != BodyClass::Icy {
        albedo = 0.55;
        frozen = true;
        tau = tau.min(TAU_EARTH * 2.5);
        t = equilibrium_temp_albedo(s, albedo) * (1.0 + 0.75 * tau).powf(0.25);
    }
    SurfaceClimate {
        atmosphere: atm,
        albedo,
        t_surface: t,
        frozen,
    }
}

/// The light and tide a planet receives from its hosts: `(luminous host,
/// stellar flux in S⊕, tidal heating in W, tide-raising host)`. O(1): one
/// parent-cache hop, plus one more for a moon.
///
/// `None` when there is nothing to judge by: a stale `parent_cache`, no bound
/// host, or a host with no photosphere (a black hole returns zero luminosity).
fn host_irradiation(b: &Bodies, i: usize) -> Option<(usize, f64, f64, usize)> {
    if !b.parent_cache_valid {
        return None;
    }
    let mut p = b.parent_cache.get(i).copied().flatten()?;
    // The tide on `i` is raised by its **immediate** parent: the planet for a
    // moon (Io is heated by Jupiter, not the Sun), the star for a planet. `p`
    // is then advanced to the luminous host so the flux is measured from the
    // star that actually lights the body.
    let tide_host = p;
    if p < b.len() && !is_host_kind(b.kind[p]) {
        p = b.parent_cache.get(p).copied().flatten()?;
    }
    if p >= b.len() || !is_host_kind(b.kind[p]) {
        return None;
    }
    let l = luminosity_of(b, p);
    if !(l > 0.0) {
        return None;
    }
    let d_au = ((b.x[i] - b.x[p])
        .hypot(b.y[i] - b.y[p])
        .hypot(b.z[i] - b.z[p])
        / au_in_gm())
    .max(1e-4);
    // Tidal heat adds to the stellar flux: a tidally worked moon (Io) is
    // warmer than sunlight alone makes it. The heating is raised by the
    // immediate parent, which is a planet for a moon.
    let heat = if tide_host < b.len() {
        tidal_heating_w(b, i, tide_host)
    } else {
        0.0
    };
    Some((p, l / (d_au * d_au), heat, tide_host))
}

/// Equilibrium temperature (K, Bond albedo 0.3) of body `i` from its host's
/// light, including its own tidal heating. O(1): one parent-cache hop, plus one
/// more for a moon.
///
/// `None` when there is nothing to judge by: a stale `parent_cache`, no bound
/// host, or a host with no photosphere (a black hole returns zero luminosity).
/// This is the single source of truth for the planet colour ramp
/// (`render::body_color`), the panel's climate estimate and the thermal label
/// (`naming::planet_thermal_class`), so all three always agree.
pub fn planet_equilibrium_temp(b: &Bodies, i: usize) -> Option<f64> {
    let (_, s, heat, _) = host_irradiation(b, i)?;
    Some(equilibrium_temp(s + heating_flux_s(b.r[i], heat)))
}

/// `surface_climate` of planet `i` lit by its own host only, plus what the
/// renderer needs to pick a surface: the stellar flux (S⊕) and the share of
/// the absorbed energy that is tidal heat (Io ~0.2, Europa ~0.02).
///
/// O(1) like `planet_equilibrium_temp`, which it agrees with. The inspector's
/// estimate sums the flux of every star instead (`stellar_flux`), which a
/// per-frame pass over every planet of a cluster cannot afford; the two differ
/// only for a planet that a second star lights appreciably.
#[derive(Clone, Copy, Debug)]
pub struct PlanetClimate {
    pub climate: SurfaceClimate,
    pub flux_s: f64,
    pub tidal_frac: f64,
    /// Age of the star that lights the body, Gyr (0 when unknown).
    pub host_age_gyr: f64,
    /// Effective temperature of that star, K.
    pub host_teff: f64,
    /// Inner (moist-greenhouse) habitable-zone flux limit of that star, S⊕.
    pub hz_in: f64,
    /// The body orbits that star directly and turns once per orbit, so one
    /// face is always lit (`is_star_locked`).
    pub locked: bool,
}

/// Spin periods within this factor of the orbital period count as locked: an
/// eccentric orbit settles a little off exact synchrony (pseudo-synchronous
/// rotation, Hut 1981).
const LOCK_TOLERANCE: f64 = 1.25;

/// Whether planet `i` keeps one face to `host`: it turns once per orbit,
/// with the orbit taken as circular at the current distance. The spin is
/// what `tides::lock_despun_planets` and the live tide set, so this follows
/// the tidal model rather than a separate estimate.
pub fn is_star_locked(b: &Bodies, i: usize, host: usize) -> bool {
    let spin = spin_period_s(b, i);
    if !spin.is_finite() || !(spin > 0.0) {
        return false;
    }
    let d = (b.x[i] - b.x[host])
        .hypot(b.y[i] - b.y[host])
        .hypot(b.z[i] - b.z[host]);
    let mu = G * (b.m[host] + b.m[i]);
    if !(d > 0.0) || !(mu > 0.0) {
        return false;
    }
    let orbit = std::f64::consts::TAU * (d * d * d / mu).sqrt() * time_unit_s();
    let ratio = spin / orbit;
    ratio > 1.0 / LOCK_TOLERANCE && ratio < LOCK_TOLERANCE
}

pub fn planet_climate(b: &Bodies, i: usize) -> Option<PlanetClimate> {
    let (host, s, heat, tide_host) = host_irradiation(b, i)?;
    let host_teff = temperature_of(b, host);
    let (hz_in, hz_out) = hz_flux_limits(host_teff);
    let climate = surface_climate(b, i, s, hz_in, hz_out, heat);
    let tide = heating_flux_s(b.r[i], heat);
    let tidal_frac = if s + tide > 0.0 {
        tide / (s + tide)
    } else {
        0.0
    };
    Some(PlanetClimate {
        climate,
        flux_s: s,
        tidal_frac,
        host_age_gyr: b.age_gyr.get(host).copied().unwrap_or(0.0),
        host_teff,
        hz_in,
        locked: tide_host == host && is_star_locked(b, i, host),
    })
}
