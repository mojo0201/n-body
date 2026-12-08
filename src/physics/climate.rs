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
    let s = l / (d_au * d_au) + heating_flux_s(b.r[i], heat);
    Some(equilibrium_temp(s))
}
