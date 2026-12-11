//! Random system spawn: samplers, Kepler helpers, primary and system entry points.
//!
//! Large parts live in the `binary`, `systems`, `cluster` and `belts`
//! sub-modules. Everything is re-exported from here.

use super::*;
use std::f64::consts::TAU;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

pub mod belts;
pub mod binary;
pub mod cluster;
pub mod history;
pub mod systems;

// Only `cluster` has public items; the rest are visible inside `physics`.
pub(super) use belts::*;
pub(super) use binary::*;
pub use cluster::*;
pub(super) use history::*;
pub(super) use systems::*;

/// Add a moon in a circular orbit around the planet at index `i`, near the
/// planet's equatorial plane.
pub fn spawn_moon(b: &mut Bodies, i: usize, rng: &mut XorShift) -> Option<usize> {
    if !matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet) {
        return None;
    }
    if b.len() + 1 > MAX_BODIES {
        return None;
    }
    let host = find_parent(b, i).or_else(|| primary_index(b))?;
    if host == i {
        return None;
    }
    let d_star = (b.x[i] - b.x[host])
        .hypot(b.y[i] - b.y[host])
        .hypot(b.z[i] - b.z[host]);
    let r_hill = d_star * (b.m[i] / (3.0 * b.m[host])).cbrt();
    let a_lo = 5.0 * b.r[i];
    let a_hi = MOON_SPAWN_HILL_FRAC * r_hill;
    if a_lo >= a_hi {
        return None;
    }
    let a = a_lo * (a_hi / a_lo).powf(rng.next_f64());
    let angle = rng.next_f64() * TAU;
    let m_moon = b.m[i] * 10f64.powf(-4.0 + rng.next_f64() * 2.0);
    // Moons orbit near the planet's equatorial plane: its stored pole when it
    // has one, otherwise the mean regular-satellite plane, then the orbit.
    let n = satellite_plane_normal(b, i);
    let tilt = tilt_rayleigh(tilt_key(&[angle, a]), 3.0);
    let moon = push_circular_about(b, i, n, tilt, a, angle, m_moon, BodyKind::Planet);
    // The moon inherits the parent planet's class: the Moon is Rocky,
    // Ganymede is Icy. Same rule everywhere moons are added.
    b.class[moon] = b.class[i];
    b.bulk_density[moon] = draw_density(rng, b.class[moon]);
    b.r[moon] = b.radius_now(moon);
    b.parent_cache_valid = false;
    let (x, y) = (b.x[moon], b.y[moon]);
    let text = format!("{} spawned as a moon of {}", tag(b, moon), tag(b, i));
    b.log(EventKind::User, text, x, y);
    Some(moon)
}

/// Common inbound trajectory shared by `spawn_interstellar_object` and
/// `spawn_rogue_planet`.
///
/// Draws from `b.rng`: position angle, periapsis, direction, then v∞.
struct Inbound {
    x: f64,
    y: f64,
    z: f64,
    vx: f64,
    vy: f64,
    vz: f64,
    b_impact_au: f64,
}

/// Set up an unbound inbound trajectory from `0.9 × CULL_DIST`, aimed
/// at a random impact parameter of 0.5–50 AU (log-uniform) from the
/// primary, arriving 10 % above escape velocity. Returns `None` if
/// there is no primary or `MAX_BODIES` is already reached.
fn setup_inbound(b: &mut Bodies) -> Option<Inbound> {
    let prim = primary_index(b)?;
    if b.len() + 1 > MAX_BODIES {
        return None;
    }
    let m_prim = b.m[prim];

    let r0 = 0.9 * CULL_DIST;
    let theta = b.rng.next_f64() * TAU;
    let (sx, sy) = (r0 * theta.cos(), r0 * theta.sin());

    // Periapsis, log-uniform 0.5-50 AU; direction of motion is random.
    let q_au = 0.5 * 10f64.powf(2.0 * b.rng.next_f64());
    let q = (q_au * au_in_gm()).min(0.5 * r0);
    let dir = if b.rng.next_f64() < 0.5 { 1.0 } else { -1.0 };

    // Hyperbolic excess speed (km/s -> Gm per code time unit).
    let v_inf = sample_normal(&mut b.rng, 26.0, 8.0).clamp(5.0, 60.0) * 1.0e-6 * time_unit_s();
    let mu = G * m_prim;
    // h² = q²·v_q² with v_q² = v∞² + 2μ/q  =>  periapsis is exactly q.
    let h = (q * q * v_inf * v_inf + 2.0 * mu * q).sqrt();
    let v_t = dir * h / r0;
    let v_r = -(v_inf * v_inf + 2.0 * mu / r0 - v_t * v_t).max(0.0).sqrt(); // inbound
    let (st, ct) = theta.sin_cos();
    let (vx, vy) = (v_r * ct - v_t * st, v_r * st + v_t * ct);

    // Interlopers arrive from any direction: spin the whole in-plane
    // trajectory about the x axis by a random angle (cos i uniform), which
    // keeps the periapsis and angular momentum magnitude exactly as drawn.
    let (beta, _) = tilt_isotropic(tilt_key(&[theta, q, v_inf]));
    let (sb, cb) = beta.sin_cos();
    let (sy, sz, vy, vz) = if beta == 0.0 {
        (sy, 0.0, vy, 0.0)
    } else {
        (sy * cb, sy * sb, vy * cb, vy * sb)
    };

    Some(Inbound {
        x: sx,
        y: sy,
        z: sz,
        vx,
        vy,
        vz,
        b_impact_au: q / au_in_gm(), // now the true periapsis
    })
}

/// Spawn an interstellar object inbound from `0.9 × CULL_DIST`.
///
/// The ISO is a small body (1e-9 to 1e-6 M⊕ ≈ 6 km to 65 km radius,
/// the range that includes 1I/ʻOumuamua and 2I/Borisov) aimed at an
/// impact parameter of 0.5–50 AU from the primary (log-uniform, so
/// wide passes are more common than deep sun-grazers). It is given a
/// hyperbolic excess speed drawn from `N(26, 8)` km/s (clamped to 5–60),
/// the observed ISO range, and `setup_inbound` solves the radial speed from
/// the vis-viva relation at the start radius, so the object is unbound and
/// its periapsis is exactly the drawn value. The start radius is ~600 AU, so
/// the approach takes of order a century of simulated time; raise the speed
/// to watch it arrive.
///
/// Logs `EventKind::Interstellar` "entered the system inbound" at the
/// spawn position; `cull_escaped` logs "left the system outbound" when
/// it eventually crosses `CULL_DIST` on the way out.
///
/// Returns `None` if `b` has no primary host (nothing to aim at) or
/// `MAX_BODIES` is reached.
///
/// User-triggered — from a UI button or the `I` hotkey — so it draws
/// from `b.rng` freely. Every subsequent user-triggered action sees a
/// shifted stream, but `advance` never calls this, so no automatic
/// test's RNG stream is affected.
pub fn spawn_interstellar_object(b: &mut Bodies) -> Option<usize> {
    let t = setup_inbound(b)?;

    // Mass: log-uniform 1e-9 to 1e-6 M⊕ (≈ 6 km to 65 km radius).
    let m = 1e-9 * 10f64.powf(3.0 * b.rng.next_f64());
    // Class: most ISOs are carbonaceous or silicaceous.
    let class = match b.rng.next_f64() {
        u if u < 0.50 => BodyClass::C,
        u if u < 0.85 => BodyClass::S,
        u if u < 0.95 => BodyClass::M,
        _ => BodyClass::Icy,
    };

    let i = push3(b, [t.x, t.y, t.z], [t.vx, t.vy, t.vz], m, BodyKind::Planet);
    // Icy ISOs are the ones that can show a coma (2I/Borisov); the rest are
    // dormant, 1I/ʻOumuamua-like objects. The class draw already happened, so
    // this choice consumes no additional RNG and leaves the stream unchanged.
    b.origin[i] = if class == BodyClass::Icy {
        BodyOrigin::InterstellarComet
    } else {
        BodyOrigin::Interstellar
    };
    b.class[i] = class;
    b.bulk_density[i] = draw_density(&mut b.rng, class);
    b.r[i] = b.radius_now(i);
    b.name[i] = Some(format!("ISO-{}", b.id[i]));

    let text = format!(
        "{} entered the system inbound ({:.1} AU closest approach)",
        tag(b, i),
        t.b_impact_au
    );
    b.log(EventKind::Interstellar, text, t.x, t.y);
    Some(i)
}

/// Inner edge of the edit panel's ring, in planet radii (1.4 R_p is just outside
/// the classical Roche limit for an icy body).
pub const RING_DEFAULT_R_INNER: f64 = 1.4;

/// Outer edge of the edit panel's ring, in planet radii.
pub const RING_DEFAULT_R_OUTER: f64 = 2.6;

/// Mass of the edit panel's ring as a fraction of the planet's mass.
/// Deliberately generous: Saturn's rings are ~2.6e-8 M_Saturn, which is
/// invisible at system zoom, so the panel defaults to a visible-but-unrealistic
/// 1e-4. A preset that wants the real thing declares its own `mass_frac`.
pub const RING_DEFAULT_MASS_FRAC: f64 = 1e-4;

/// Above this share of its planet's mass a ring is worth warning about: it would
/// torque the planet's moons harder than the moons can survive.
pub const RING_WARN_MASS_FRAC: f64 = 1e-3;

/// Add a ring of up to 30 particles between 1.4 and 2.6 planet radii, with the
/// edit panel's default mass, in the planet's equatorial plane. Logs the event,
/// since the panel path is a user action; `add_ring_with_equatorial` stays
/// silent for the preset path.
pub fn add_ring(b: &mut Bodies, i: usize, n: usize, rng: &mut XorShift) -> Vec<usize> {
    let out = add_ring_with_satellite_plane(
        b,
        i,
        n,
        RING_DEFAULT_MASS_FRAC,
        RING_DEFAULT_R_INNER,
        RING_DEFAULT_R_OUTER,
        rng,
    );
    if !out.is_empty() {
        let (x, y) = (b.x[i], b.y[i]);
        let text = format!("ring added around {} ({} particles)", tag(b, i), out.len());
        b.log(EventKind::User, text, x, y);
    }
    out
}

/// Add a ring of up to 30 particles of `mass_frac · m_planet` between `r_in` and
/// `r_out` planet radii, on circular orbits in the planet's equatorial plane.
///
/// This is the public equatorial counterpart to the legacy orbital-plane
/// `add_ring_with`. The radial band and mass are parameters because a preset
/// wants the measured numbers (Saturn: 1.24–2.33 R_Saturn, ~2.6e-8 of its mass)
/// while the edit panel wants something visible. Draws come from the caller's
/// stream; a preset passes a private one, since `place_preset_planet`'s draw
/// order is a reproducibility contract. Unlike `add_ring`, this does not log a
/// user event.
pub fn add_ring_with_equatorial(
    b: &mut Bodies,
    i: usize,
    n: usize,
    mass_frac: f64,
    r_in: f64,
    r_out: f64,
    rng: &mut XorShift,
) -> Vec<usize> {
    add_ring_with_satellite_plane(b, i, n, mass_frac, r_in, r_out, rng)
}

/// Add a ring of up to 30 particles of `mass_frac · m_planet` between `r_in` and
/// `r_out` planet radii, on circular orbits in the planet's orbital plane.
///
/// The radial band and mass are parameters because a *preset* wants the measured
/// numbers (Saturn: 1.24–2.33 R_Saturn, ~2.6e-8 of its mass) while the edit
/// panel wants something visible. Draws come from the caller's stream; a preset
/// passes a private one, since `place_preset_planet`'s draw order is a
/// reproducibility contract.
///
/// This is the legacy orbital-plane entry point. New callers that want the
/// planet's equator should use `add_ring_with_equatorial`; a preset that
/// explicitly overrides the plane uses the private `add_ring_with_tilt`.
pub fn add_ring_with(
    b: &mut Bodies,
    i: usize,
    n: usize,
    mass_frac: f64,
    r_in: f64,
    r_out: f64,
    rng: &mut XorShift,
) -> Vec<usize> {
    add_ring_with_tilt(b, i, n, mass_frac, r_in, r_out, (0.0, 0.0), rng)
}

/// Ring on an explicit plane relative to the planet's orbital plane. The
/// `tilt.1` node is measured from the planet's ascending node.
pub(super) fn add_ring_with_tilt(
    b: &mut Bodies,
    i: usize,
    n: usize,
    mass_frac: f64,
    r_in: f64,
    r_out: f64,
    tilt: (f64, f64),
    rng: &mut XorShift,
) -> Vec<usize> {
    if !tilt.0.is_finite() || !tilt.1.is_finite() {
        return Vec::new();
    }
    let ring_n = planet_orbital_normal(b, i);
    let node_ref = planet_orbital_node(b, i);
    let plane = tilted_normal_about(ring_n, node_ref, tilt);
    add_ring_about(b, i, n, mass_frac, r_in, r_out, plane, (0.0, 0.0), rng)
}

/// Ring in the planet's equatorial plane: its stored pole, then the mean
/// regular-satellite plane, then the orbital plane.
pub(super) fn add_ring_with_satellite_plane(
    b: &mut Bodies,
    i: usize,
    n: usize,
    mass_frac: f64,
    r_in: f64,
    r_out: f64,
    rng: &mut XorShift,
) -> Vec<usize> {
    let ring_n = satellite_plane_normal(b, i);
    add_ring_about(b, i, n, mass_frac, r_in, r_out, ring_n, (0.0, 0.0), rng)
}

#[allow(clippy::too_many_arguments)]
fn add_ring_about(
    b: &mut Bodies,
    i: usize,
    n: usize,
    mass_frac: f64,
    r_in: f64,
    r_out: f64,
    ring_n: [f64; 3],
    tilt: (f64, f64),
    rng: &mut XorShift,
) -> Vec<usize> {
    let mut out = Vec::new();
    if !matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet) {
        return out;
    }
    // A degenerate band or a non-positive mass is a preset typo; the caller
    // reports it, this just refuses to build nonsense.
    if !(r_in > 0.0)
        || !(r_out > r_in)
        || !(mass_frac > 0.0)
        || !mass_frac.is_finite()
        || !tilt.0.is_finite()
        || !tilt.1.is_finite()
    {
        return out;
    }
    let n = n.clamp(1, 30).min(MAX_BODIES.saturating_sub(b.len()));
    if n == 0 {
        return out;
    }
    let r0 = b.r[i];
    let m_total = mass_frac * b.m[i];
    let radii: Vec<f64> = (0..n)
        .map(|_| r0 * r_in * (r_out / r_in).powf(rng.next_f64()))
        .collect();
    // The `w = sqrt(r / r0)` weights are cheap to recompute; storing
    // them in a second `Vec` only bought an allocation.
    let wsum: f64 = radii.iter().map(|&r| (r / r0).sqrt()).sum();
    for &r in &radii {
        let w = (r / r0).sqrt();
        let m = m_total * w / wsum;
        let angle = rng.next_f64() * TAU;
        let k = push_circular_about(b, i, ring_n, tilt, r, angle, m, BodyKind::Planet);
        b.origin[k] = BodyOrigin::ImpactDebris;
        // Rings are icy — Saturn's is > 95 % water ice by mass.
        b.class[k] = BodyClass::Icy;
        b.bulk_density[k] = draw_density(rng, b.class[k]);
        b.r[k] = b.radius_now(k);
        out.push(k);
    }
    if !out.is_empty() {
        b.parent_cache_valid = false;
        let normal = ring_n;
        let len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        if len.is_finite() && len > 0.0 {
            b.rings.push(Ring {
                primary: i,
                r_in: r_in * r0,
                r_out: r_out * r0,
                normal: [normal[0] / len, normal[1] / len, normal[2] / len],
                opacity: ring_opacity(m_total, r_in * r0, r_out * r0),
                color: [0.82, 0.80, 0.72],
            });
        }
    }
    out
}

/// Radius of a typical ring particle for the optical depth, in metres.
/// Saturn's particles run from centimetres to metres; the small ones carry
/// the area, which puts the area-weighted size well under the ~1 m mass-
/// weighted one.
const RING_PARTICLE_RADIUS_M: f64 = 0.25;

/// Density of a ring particle (water ice), kg/m³.
const RING_PARTICLE_DENSITY: f64 = 900.0;

/// Face-on opacity of a ring of `m_total` Earth masses spread evenly between
/// `r_in` and `r_out` (Gm): `1 − exp(−τ)` with the optical depth of a
/// monolayer of equal spheres, `τ = 3Σ / (4ρa)`.
///
/// Saturn's ring (2.6e-8 of the planet) comes to τ ≈ 1.2, opacity ≈ 0.7; the
/// ~1e-12 dusty rings of Jupiter, Uranus and Neptune to τ ~ 1e-4, which is
/// why they are invisible except in forward scattering. Every ring used to be
/// drawn at a fixed 0.62, so those three looked as solid as Saturn's.
pub(crate) fn ring_opacity(m_total: f64, r_in: f64, r_out: f64) -> f32 {
    let area = std::f64::consts::PI * ((r_out * 1e9).powi(2) - (r_in * 1e9).powi(2));
    if !(area > 0.0) || !(m_total > 0.0) {
        return 0.0;
    }
    let sigma = m_total * MASS_KG / area;
    let tau = 3.0 * sigma / (4.0 * RING_PARTICLE_DENSITY * RING_PARTICLE_RADIUS_M);
    (1.0 - (-tau).exp()).clamp(0.0, 0.98) as f32
}

pub(super) fn sample_rayleigh(rng: &mut XorShift, sigma: f64) -> f64 {
    let u = rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
    sigma * (-2.0 * (1.0 - u).ln()).sqrt()
}

pub(super) fn sample_mass_power_law(rng: &mut XorShift, m_min: f64, m_max: f64, p: f64) -> f64 {
    let u = rng.next_f64();
    let inv = 1.0 - p;
    let a = m_min.powf(inv);
    let b = m_max.powf(inv);
    ((1.0 - u) * a + u * b).powf(1.0 / inv)
}

/// Draw `n` masses for one belt population. `n_dominant` of them are
/// "dominant" bodies (a single Pluto- or Ceres-mass body rather than a
/// tracer); the rest are tracers that together carry the remainder of
/// the population.
///
/// The number of dominant bodies is *deterministic* — it depends only on
/// the population mass — so this function consumes exactly the same
/// `next_f64()` draws as the pre-dominant version and the RNG stream is
/// unchanged. Each dominant is 30 % of the population's mass in total,
/// divided among 1–3 bodies in proportion to their power-law draws (so
/// their individual masses have a real spread, e.g. Pluto vs. a smaller
/// scattered KBO). Tracers share the other 70 %, capped as before.
///
/// `total` is preserved: the sum of the returned masses equals `total`
/// unless a tracer hits its cap (which is the same loss the pre-dominant
/// code had).
pub(super) fn draw_masses_to_total(
    rng: &mut XorShift,
    n: usize,
    m_min: f64,
    m_max: f64,
    plaw: f64,
    total: f64,
) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if total <= 0.0 {
        return vec![0.0; n];
    }

    // Deterministic dominant count, from the population's mass alone. No
    // `next_f64()` draw, so the RNG stream is preserved exactly.
    let n_dominant = ((total / BELT_REF_MASS).round() as usize)
        .clamp(1, 3)
        .min(n);

    // Same number of `next_f64()` draws as before, just split at the
    // dominant/tracer boundary below.
    let mut samples: Vec<f64> = (0..n)
        .map(|_| sample_mass_power_law(rng, m_min, m_max, plaw))
        .collect();

    // 30 % of the population's mass in the dominant bodies. 30 is a
    // compromise: massive enough that one body is visibly larger than
    // the tracers, small enough that a dominants-only belt doesn't
    // collapse the tracer population's total mass below the `got /
    // expected` tolerance of `spawn_outer_belt_mass_realistic`.
    const DOMINANT_BELT_FRAC: f64 = 0.30;
    let total_dom = total * DOMINANT_BELT_FRAC;
    let total_tr = total - total_dom;

    let (dom_slice, tr_slice) = samples.split_at_mut(n_dominant);

    let dom_sum: f64 = dom_slice.iter().sum();
    if dom_sum > 0.0 {
        let scale_d = total_dom / dom_sum;
        for m in dom_slice.iter_mut() {
            *m *= scale_d;
        }
    }

    let tr_sum: f64 = tr_slice.iter().sum();
    if tr_sum > 0.0 {
        let scale_t = total_tr / tr_sum;
        // Same per-tracer cap as before — dominants are exempt because
        // they are *supposed* to be individually significant.
        let cap = BELT_MAX_TRACER_MASS.min(total / 5.0);
        for m in tr_slice.iter_mut() {
            *m = (*m * scale_t).min(cap);
        }
    }

    samples
}

pub(super) fn spacing_range(
    n: usize,
    a_min: f64,
    a_max: f64,
    base_lo: f64,
    base_hi: f64,
) -> (f64, f64) {
    if n <= 1 {
        return (base_lo, base_hi);
    }
    let ratio_fit = (a_max / a_min).powf(1.0 / (n - 1) as f64);
    if ratio_fit >= base_hi {
        (base_lo, base_hi)
    } else {
        let scale = ratio_fit / base_hi;
        ((base_lo * scale).max(1.02), ratio_fit.max(1.02))
    }
}

/// Cartesian state of a body on a Kepler orbit about a fixed centre with
/// gravitational parameter `mu`, counter-clockwise, periapsis along `omega`.
pub(super) fn kepler_state(mu: f64, a: f64, e: f64, nu: f64, omega: f64) -> (f64, f64, f64, f64) {
    let (sn, cn) = nu.sin_cos();
    // `1 - e²` was computed twice; hoist it. The `a * one_minus_e2`
    // grouping matches the original `a * (1 - e*e)` exactly, so `r`
    // and `h` are bit-identical to the pre-refactor values.
    let one_minus_e2 = 1.0 - e * e;
    let r = a * one_minus_e2 / (1.0 + e * cn);
    let h = (mu * a * one_minus_e2).sqrt();
    let v_t = h / r;
    let v_r = mu / h * e * sn;
    let (x_orb, y_orb) = (r * cn, r * sn);
    let vx_orb = v_r * cn - v_t * sn;
    let vy_orb = v_r * sn + v_t * cn;
    let (sw, cw) = omega.sin_cos();
    (
        cw * x_orb - sw * y_orb,
        sw * x_orb + cw * y_orb,
        cw * vx_orb - sw * vy_orb,
        sw * vx_orb + cw * vy_orb,
    )
}

/// `kepler_state` for an inclined orbit: `omega` is the argument of periapsis
/// (from the ascending node), `inc` the inclination and `node` the longitude of
/// the ascending node. With `inc == 0 && node == 0` this is exactly the planar
/// state, so z = 0 systems are bit-identical.
pub(super) fn kepler_state_incl(
    mu: f64,
    a: f64,
    e: f64,
    nu: f64,
    omega: f64,
    inc: f64,
    node: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let (x, y, vx, vy) = kepler_state(mu, a, e, nu, omega);
    if inc == 0.0 && node == 0.0 {
        return (x, y, 0.0, vx, vy, 0.0);
    }
    // Tilt about the node line (x axis), then rotate the node to `node`.
    let (si, ci) = inc.sin_cos();
    let (sn, cn) = node.sin_cos();
    let (y1, z1) = (y * ci, y * si);
    let (vy1, vz1) = (vy * ci, vy * si);
    (
        cn * x - sn * y1,
        sn * x + cn * y1,
        z1,
        cn * vx - sn * vy1,
        sn * vx + cn * vy1,
        vz1,
    )
}

// ---------------------------------------------------------------------------
// Orbital inclination
// ---------------------------------------------------------------------------
//
// The reference plane (z = 0) is the system's mid-plane. Every tilt is drawn
// from a *private* RNG keyed on values the main stream already produced, so
// switching inclination on or off never shifts the main spawn stream, and a
// scale of 0 reproduces the old planar systems bit for bit.

/// Global multiplier on all random inclination spreads (1.0 = realistic,
/// 0.0 = every orbit coplanar). Stored as f64 bits.
static INCLINATION_SCALE: AtomicU64 = AtomicU64::new(0x3FF0_0000_0000_0000);

pub fn inclination_scale() -> f64 {
    f64::from_bits(INCLINATION_SCALE.load(Ordering::Relaxed))
}

pub fn set_inclination_scale(s: f64) {
    let s = if s.is_finite() { s.max(0.0) } else { 1.0 };
    INCLINATION_SCALE.store(s.to_bits(), Ordering::Relaxed);
}

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Hash a few already-drawn values into a key for the private tilt RNG.
pub(super) fn tilt_key(vals: &[f64]) -> u64 {
    vals.iter()
        .fold(0x1_C11A_B1E5, |h, v| splitmix(h ^ v.to_bits()))
}

fn tilt_rng(key: u64) -> XorShift {
    let mut r = XorShift::new(splitmix(key) as u128);
    r.next_f64();
    r
}

/// `(inclination, node)` in radians: Rayleigh-distributed inclination with
/// scale `sigma_deg` (times the global scale) and a uniform node. Exactly
/// `(0, 0)` when the scale is zero.
pub(super) fn tilt_rayleigh(key: u64, sigma_deg: f64) -> (f64, f64) {
    let scale = inclination_scale();
    if scale <= 0.0 || sigma_deg <= 0.0 {
        return (0.0, 0.0);
    }
    let mut r = tilt_rng(key);
    let inc =
        sample_rayleigh(&mut r, sigma_deg.to_radians() * scale).min(std::f64::consts::FRAC_PI_2);
    (inc, r.next_f64() * TAU)
}

/// Isotropic orientation (cos i uniform in [-1, 1], so retrograde orbits are
/// as common as prograde), scaled by the global inclination multiplier.
/// `(0, 0)` when the scale is zero; a scale of one is the original isotropic
/// draw, and intermediate scales shrink the angle toward the reference plane.
pub(super) fn tilt_isotropic(key: u64) -> (f64, f64) {
    tilt_isotropic_scaled(key, inclination_scale())
}

/// `tilt_isotropic` with an explicit scale. Split out so the scale law can be
/// tested without mutating the process-global setting.
pub(super) fn tilt_isotropic_scaled(key: u64, scale: f64) -> (f64, f64) {
    if !(scale > 0.0) || !scale.is_finite() {
        return (0.0, 0.0);
    }
    let mut r = tilt_rng(key);
    let inc = (1.0 - 2.0 * r.next_f64()).clamp(-1.0, 1.0).acos();
    let inc = (inc * scale).min(std::f64::consts::PI);
    (inc, r.next_f64() * TAU)
}

/// Planet-occurrence suppression for one component of an S-type pair.
///
/// A companion inside ~10 AU roughly halves the occurrence of hot and warm
/// Jupiters; by ~100 AU the companion is too far to affect the disc and the
/// rate matches that of single stars (Wang et al. 2014; the Kepler binary
/// samples). This replaces the old `(a/200).clamp(0.1, 1.0)` ramp, which made
/// a 20 AU companion 10× less likely to host planets than a single star.
pub fn s_type_occurrence_scale(a_b_au: f64) -> f64 {
    BIN_OCC_S + (1.0 - BIN_OCC_S) * ((a_b_au - 10.0) / 90.0).clamp(0.0, 1.0)
}

/// Disc tilt of one component of a binary relative to the pair's orbital plane.
///
/// The law is separation-dependent (see the `DISC_*` constants): aligned for
/// close pairs, a broad spread at intermediate separations, isotropic for the
/// widest ones. Each S-type component draws its own key, so the two discs are
/// independent. `tilt_rayleigh` / `tilt_isotropic` fold in the global
/// inclination scale, so a scale of zero still yields perfectly coplanar
/// systems.
pub(super) fn disc_tilt_for_binary(key: u64, a_b_au: f64) -> (f64, f64) {
    if a_b_au >= DISC_TILT_ISOTROPIC_AU {
        tilt_isotropic(key)
    } else if a_b_au >= DISC_TILT_MID_AU {
        tilt_rayleigh(key, DISC_SIGMA_MID_DEG)
    } else {
        tilt_rayleigh(key, DISC_SIGMA_CLOSE_DEG)
    }
}

/// Fraction of a frame's outer stability limit that survives a disc inclined
/// by `tilt.0` to the plane of the pair.
///
/// Kozai–Lidov can drive a low-eccentricity planet to `e_max ≈ sin i`, so its
/// apastron reaches `(1 + sin i)·a`. Shrinking the zone by `1/(1 + sin i)`
/// keeps every planet's *apastron* inside the original Holman–Wiegert limit
/// even at the top of a cycle. For a retrograde disc the factor is
/// conservative: Kozai is quenched above 90°.
pub(super) fn kozai_zone_factor(tilt: (f64, f64)) -> f64 {
    1.0 / (1.0 + tilt.0.sin().max(0.0))
}

/// Rotation matrix taking a system's own frame to a random orientation in
/// space (isotropic pole, uniform spin). `None` when inclinations are off, so
/// the system stays in the reference plane.
pub(super) fn random_orientation(key: u64) -> Option<[[f64; 3]; 3]> {
    if inclination_scale() <= 0.0 {
        return None;
    }
    let (inc, node) = tilt_isotropic(key);
    let spin = tilt_rng(key ^ 0x5B1D_0F5E).next_f64() * TAU;
    let rz = |a: f64| {
        let (s, c) = a.sin_cos();
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    };
    let (si, ci) = inc.sin_cos();
    let rx = [[1.0, 0.0, 0.0], [0.0, ci, -si], [0.0, si, ci]];
    let mul = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| {
        let mut o = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                o[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
            }
        }
        o
    };
    Some(mul(rz(node), mul(rx, rz(spin))))
}

/// Rotate a whole system (positions and velocities about the origin) into a
/// random orientation. No-op when inclinations are off.
pub(in crate::physics) fn orient_system(temp: &mut Bodies, key: u64) {
    let Some(r) = random_orientation(key) else {
        return;
    };
    let rot = |v: [f64; 3]| [0, 1, 2].map(|i| r[i][0] * v[0] + r[i][1] * v[1] + r[i][2] * v[2]);
    for i in 0..temp.len() {
        let p = rot([temp.x[i], temp.y[i], temp.z[i]]);
        let v = rot([temp.vx[i], temp.vy[i], temp.vz[i]]);
        (temp.x[i], temp.y[i], temp.z[i]) = (p[0], p[1], p[2]);
        (temp._px[i], temp._py[i], temp._pz[i]) = (p[0], p[1], p[2]);
        (temp.vx[i], temp.vy[i], temp.vz[i]) = (v[0], v[1], v[2]);
        if let Some(pole) = temp.pole[i] {
            temp.pole[i] = Some(rot(pole));
        }
        let spin = rot([temp.spin_x[i], temp.spin_y[i], temp.spin[i]]);
        temp.spin_x[i] = spin[0];
        temp.spin_y[i] = spin[1];
        temp.spin[i] = spin[2];
    }
    for ring in &mut temp.rings {
        ring.normal = rot(ring.normal);
    }
}

/// Push a body with a full 3D state.
pub(super) fn push3(b: &mut Bodies, p: [f64; 3], v: [f64; 3], m: f64, kind: BodyKind) -> usize {
    let i = b.push(p[0], p[1], v[0], v[1], m, kind);
    b.z[i] = p[2];
    b._pz[i] = p[2];
    b.vz[i] = v[2];
    i
}

/// Unit normal of body `i`'s orbit about a centre `c = [x, y, z, vx, vy, vz]`
/// (+z for a planar prograde orbit).
pub(super) fn orbit_normal(b: &Bodies, i: usize, c: [f64; 6]) -> [f64; 3] {
    let r = [b.x[i] - c[0], b.y[i] - c[1], b.z[i] - c[2]];
    let v = [b.vx[i] - c[3], b.vy[i] - c[4], b.vz[i] - c[5]];
    let h = [
        r[1] * v[2] - r[2] * v[1],
        r[2] * v[0] - r[0] * v[2],
        r[0] * v[1] - r[1] * v[0],
    ];
    let hm = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
    if hm > 0.0 {
        [h[0] / hm, h[1] / hm, h[2] / hm]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Unit direction of body `i`'s ascending node about `c`: `z × h`, normalized.
/// For a planar orbit (or a degenerate state) this falls back to +x.
pub(super) fn orbit_ascending_node(b: &Bodies, i: usize, c: [f64; 6]) -> [f64; 3] {
    let r = [b.x[i] - c[0], b.y[i] - c[1], b.z[i] - c[2]];
    let v = [b.vx[i] - c[3], b.vy[i] - c[4], b.vz[i] - c[5]];
    let h = [
        r[1] * v[2] - r[2] * v[1],
        r[2] * v[0] - r[0] * v[2],
        r[0] * v[1] - r[1] * v[0],
    ];
    unit3([-h[1], h[0], 0.0]).unwrap_or([1.0, 0.0, 0.0])
}

/// Normalise a vector, or `None` for a zero / non-finite one.
fn unit3(v: [f64; 3]) -> Option<[f64; 3]> {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len.is_finite() && len > 0.0 {
        Some([v[0] / len, v[1] / len, v[2] / len])
    } else {
        None
    }
}

/// State of the body a planet orbits, or the planet's own state when there is
/// no host. A circumbinary planet uses the pair's barycentre, not the lead
/// star, so its orbital plane and ascending node are measured about the pair.
pub(super) fn planet_orbit_centre(b: &Bodies, planet: usize) -> [f64; 6] {
    let own = [
        b.x[planet],
        b.y[planet],
        b.z[planet],
        b.vx[planet],
        b.vy[planet],
        b.vz[planet],
    ];
    let Some(h) = find_parent(b, planet).or_else(|| primary_index(b)) else {
        return own;
    };
    if h == planet {
        return own;
    }
    let hosts = host_list(b);
    if let Some(bc) = circumbinary_frame(b, &hosts, h, planet) {
        [bc.x, bc.y, bc.z, bc.vx, bc.vy, bc.vz]
    } else {
        [b.x[h], b.y[h], b.z[h], b.vx[h], b.vy[h], b.vz[h]]
    }
}

/// Unit normal of a planet's orbit about its host (+z when no host exists).
pub fn planet_orbital_normal(b: &Bodies, planet: usize) -> [f64; 3] {
    orbit_normal(b, planet, planet_orbit_centre(b, planet))
}

/// Unit direction of the planet's ascending node about its host, or +x for a
/// planar/undefined orbit.
pub(super) fn planet_orbital_node(b: &Bodies, planet: usize) -> [f64; 3] {
    orbit_ascending_node(b, planet, planet_orbit_centre(b, planet))
}

/// Plane that a new regular satellite or ring should follow.
///
/// Priority: the planet's stored spin pole; the mass-weighted mean orbit normal
/// of its regular satellites and ring particles (for a v4 save, whose bodies
/// have no pole, this preserves the old result only when the planet has no
/// regular satellites); the planet's orbital plane.
pub(in crate::physics) fn satellite_plane_normal(b: &Bodies, planet: usize) -> [f64; 3] {
    if let Some(pole) = b.pole[planet]
        && let Some(n) = unit3(pole)
    {
        return n;
    }
    let c = [
        b.x[planet],
        b.y[planet],
        b.z[planet],
        b.vx[planet],
        b.vy[planet],
        b.vz[planet],
    ];
    let mut sum = [0.0; 3];
    let mut weight = 0.0;
    for k in 0..b.len() {
        if k == planet
            || b.dead[k]
            || b.origin[k] == BodyOrigin::IrregularMoon
            || !matches!(b.kind[k], BodyKind::Planet | BodyKind::DwarfPlanet)
            || find_parent(b, k) != Some(planet)
        {
            continue;
        }
        let n = orbit_normal(b, k, c);
        let w = b.m[k].max(0.0);
        for (s, n) in sum.iter_mut().zip(n) {
            *s += w * n;
        }
        weight += w;
    }
    if weight > 0.0
        && let Some(n) = unit3(sum)
    {
        return n;
    }
    planet_orbital_normal(b, planet)
}

/// Two unit vectors spanning the plane with unit normal `n`; for `n = +z`
/// they are exactly +x and +y.
pub(super) fn plane_basis_pub(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    plane_basis(n)
}

fn plane_basis(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let l = n[0].hypot(n[1]);
    let e1 = if l < 1e-12 {
        [1.0, 0.0, 0.0]
    } else {
        [-n[1] / l, n[0] / l, 0.0]
    };
    let e2 = [
        n[1] * e1[2] - n[2] * e1[1],
        n[2] * e1[0] - n[0] * e1[2],
        n[0] * e1[1] - n[1] * e1[0],
    ];
    (e1, e2)
}

/// `n` tilted by `inc` towards the direction at azimuth `node` about it.
pub(super) fn tilted_normal(n: [f64; 3], tilt: (f64, f64)) -> [f64; 3] {
    let (u, _) = plane_basis(n);
    tilted_normal_about(n, u, tilt)
}

/// `n` tilted by `inc` towards the reference direction `reference`, projected
/// into the plane normal to `n`. A zero `inc` returns `n` unchanged.
pub(super) fn tilted_normal_about(n: [f64; 3], reference: [f64; 3], tilt: (f64, f64)) -> [f64; 3] {
    let (inc, node) = tilt;
    if inc == 0.0 {
        return n;
    }
    let dot = reference[0] * n[0] + reference[1] * n[1] + reference[2] * n[2];
    let projected = [
        reference[0] - dot * n[0],
        reference[1] - dot * n[1],
        reference[2] - dot * n[2],
    ];
    let (u, w) = match unit3(projected) {
        Some(u) => {
            let w = [
                n[1] * u[2] - n[2] * u[1],
                n[2] * u[0] - n[0] * u[2],
                n[0] * u[1] - n[1] * u[0],
            ];
            (u, w)
        }
        None => plane_basis(n),
    };
    let (si, ci) = inc.sin_cos();
    let (sn, cn) = node.sin_cos();
    [
        ci * n[0] + si * (cn * u[0] + sn * w[0]),
        ci * n[1] + si * (cn * u[1] + sn * w[1]),
        ci * n[2] + si * (cn * u[2] + sn * w[2]),
    ]
}

/// Offset and velocity (relative to the host) of a circular orbit of radius
/// `a` and speed `v` at phase `phi`, in the plane normal to `n` tilted by
/// `tilt`. For `n = +z` and no tilt this is the old planar formula exactly.
pub(super) fn circular_state(
    n: [f64; 3],
    tilt: (f64, f64),
    a: f64,
    v: f64,
    phi: f64,
) -> ([f64; 3], [f64; 3]) {
    let (sp, cp) = phi.sin_cos();
    if tilt.0 == 0.0 && n[0] == 0.0 && n[1] == 0.0 && n[2] == 1.0 {
        return ([a * cp, a * sp, 0.0], [-v * sp, v * cp, 0.0]);
    }
    let (e1, e2) = plane_basis(tilted_normal(n, tilt));
    let pos = [0, 1, 2].map(|k| a * (cp * e1[k] + sp * e2[k]));
    let vel = [0, 1, 2].map(|k| v * (cp * e2[k] - sp * e1[k]));
    (pos, vel)
}

/// Push a body on a circular orbit about `host` (moons, ring particles).
#[allow(clippy::too_many_arguments)]
pub(super) fn push_circular_about(
    b: &mut Bodies,
    host: usize,
    n: [f64; 3],
    tilt: (f64, f64),
    a: f64,
    phi: f64,
    m: f64,
    kind: BodyKind,
) -> usize {
    let v = (G * b.m[host] / a).sqrt();
    let (o, w) = circular_state(n, tilt, a, v, phi);
    let p = [b.x[host] + o[0], b.y[host] + o[1], b.z[host] + o[2]];
    let vel = [b.vx[host] + w[0], b.vy[host] + w[1], b.vz[host] + w[2]];
    push3(b, p, vel, m, kind)
}

/// Re-embed a frame that `spawn_ms_frame` built in the global `z = 0` plane
/// around a host that is not in that plane.
///
/// `Frame::centre` carries only x, y, vx, vy and a mass, so a system built
/// about an outer star (which can sit at `z != 0`, `vz != 0`) comes out in the
/// reference plane, displaced from its host by `-z`. This adds the host's `z`
/// and `vz` to every body in `start..end`, leaving x, y, vx and vy untouched.
/// Call it **before** `rotate_frame_to_normal`, which then rotates a frame
/// whose local `z` offsets are zero. For a host at `z = vz = 0` it adds
/// exactly zero, so planar systems are bit-identical.
pub(super) fn embed_frame_at_host(b: &mut Bodies, host: usize, start: usize, end: usize) {
    let (dz, dvz) = (b.z[host], b.vz[host]);
    if dz == 0.0 && dvz == 0.0 {
        return;
    }
    for i in start..end {
        if b.dead[i] {
            continue;
        }
        b.z[i] += dz;
        b._pz[i] = b.z[i];
        b.vz[i] += dvz;
    }
}

/// Rotate the bodies `start..end` of a frame about `host` so that the frame's
/// local `+z` maps onto `tilted_normal(normal, tilt)`.
///
/// `spawn_ms_frame` builds a planetary system in the local `z = 0` plane about
/// `fr.centre`; this turns that plane into the disc plane of a component of a
/// multiple after the fact. Relative positions *and* velocities are rotated
/// together, so every orbit's shape about the host — semi-major axis,
/// eccentricity, boundness — is preserved exactly. The global inclination
/// scale is folded into `tilt` by the caller.
///
/// Exactly a no-op for `normal = +z` and `tilt = (0, 0)`: `plane_basis(+z)` is
/// `(+x, +y)`, so the rotation below would only round-trip every coordinate
/// through a dot product and a sum. Planar systems therefore stay
/// bit-identical.
pub(super) fn rotate_frame_to_normal(
    b: &mut Bodies,
    host: usize,
    start: usize,
    end: usize,
    normal: [f64; 3],
    tilt: (f64, f64),
) {
    let n = tilted_normal(normal, tilt);
    if n == [0.0, 0.0, 1.0] {
        return;
    }
    let (e1, e2) = plane_basis(n);
    let (hx, hy, hz) = (b.x[host], b.y[host], b.z[host]);
    let (hvx, hvy, hvz) = (b.vx[host], b.vy[host], b.vz[host]);
    let rot = |w: [f64; 3]| {
        [
            w[0] * e1[0] + w[1] * e2[0] + w[2] * n[0],
            w[0] * e1[1] + w[1] * e2[1] + w[2] * n[1],
            w[0] * e1[2] + w[1] * e2[2] + w[2] * n[2],
        ]
    };
    for i in start..end {
        if b.dead[i] {
            continue;
        }
        let p = rot([b.x[i] - hx, b.y[i] - hy, b.z[i] - hz]);
        let v = rot([b.vx[i] - hvx, b.vy[i] - hvy, b.vz[i] - hvz]);
        b.x[i] = hx + p[0];
        b.y[i] = hy + p[1];
        b.z[i] = hz + p[2];
        b._px[i] = b.x[i];
        b._py[i] = b.y[i];
        b._pz[i] = b.z[i];
        b.vx[i] = hvx + v[0];
        b.vy[i] = hvy + v[1];
        b.vz[i] = hvz + v[2];
        if let Some(pole) = b.pole[i] {
            b.pole[i] = Some(rot(pole));
        }
        let spin = rot([b.spin_x[i], b.spin_y[i], b.spin[i]]);
        b.spin_x[i] = spin[0];
        b.spin_y[i] = spin[1];
        b.spin[i] = spin[2];
    }
    for ring in &mut b.rings {
        if (start..end).contains(&ring.primary) {
            ring.normal = rot(ring.normal);
        }
    }
}

/// Typical inclination spread (degrees, Rayleigh scale) of a small-body
/// population about the mid-plane. `None` means isotropic (Oort-cloud comets).
pub(super) fn population_sigma_deg(origin: BodyOrigin, a_au: f64) -> Option<f64> {
    Some(match origin {
        BodyOrigin::AsteroidBelt => 7.0,
        BodyOrigin::Hilda => 8.0,
        BodyOrigin::Trojan => 12.0,
        BodyOrigin::KuiperCold => 2.0,
        BodyOrigin::KuiperHot => 12.0,
        BodyOrigin::KuiperResonant => 10.0,
        BodyOrigin::KuiperScattered => 15.0,
        // Centaurs are escaped KBOs still close to their source inclinations;
        // NEOs have been Kozai-cycled and scattered, so a little wider.
        BodyOrigin::Centaur => 11.0,
        BodyOrigin::NearEarth => 8.0,
        // Damocloids are retrograde Halley-type orbits: their inclination
        // distribution is effectively isotropic, not a belt's mid-plane.
        BodyOrigin::Damocloid => return None,
        // Active asteroids are main-belt members: the same 7° mid-plane spread.
        BodyOrigin::ActiveAsteroid => 7.0,
        // Interstellar comets arrive from any direction.
        BodyOrigin::InterstellarComet => return None,
        BodyOrigin::Comet if a_au > 200.0 => return None,
        // Jupiter-family comets are a low-inclination population; the
        // long-period cloud keeps the wider 12° spread.
        BodyOrigin::Comet if a_au < 10.0 => 8.0,
        BodyOrigin::Comet => 12.0,
        _ => 5.0,
    })
}

/// Solve Kepler's equation M = E - e sin E.
pub(super) fn solve_kepler(mean_anom: f64, e: f64) -> f64 {
    let mut ea = if e < 0.8 {
        mean_anom
    } else {
        std::f64::consts::PI
    };
    for _ in 0..60 {
        let d = (ea - e * ea.sin() - mean_anom) / (1.0 - e * ea.cos());
        ea -= d;
        if d.abs() < 1e-13 {
            break;
        }
    }
    ea
}

pub(super) fn true_anomaly(ecc_anom: f64, e: f64) -> f64 {
    // `ecc_anom * 0.5` was computed twice; hoist it.
    let half = ecc_anom * 0.5;
    2.0 * ((1.0 + e).sqrt() * half.sin()).atan2((1.0 - e).sqrt() * half.cos())
}

/// Push a test body on a Kepler orbit about an arbitrary centre (position,
/// velocity, central mass). Phase is uniform in mean anomaly (time).
pub(super) fn push_kepler_about(
    b: &mut Bodies,
    centre: (f64, f64, f64, f64, f64),
    a: f64,
    e: f64,
    m: f64,
    rng: &mut XorShift,
    kind: BodyKind,
) -> usize {
    let (cx, cy, cvx, cvy, mc) = centre;
    let omega = rng.next_f64() * TAU;
    let mean_anom = rng.next_f64() * TAU;
    let nu = true_anomaly(solve_kepler(mean_anom, e), e);
    // Planetary systems are nearly coplanar, but how flat varies from star to
    // star. This is the provisional spread, keyed on the central mass; once a
    // main-sequence frame knows how many planets it holds,
    // `rescale_frame_inclinations` rescales every tilt to the spread for that
    // multiplicity (a Rayleigh variate scales exactly with its σ).
    let sigma = provisional_inc_sigma_deg(mc);
    let (inc, node) = tilt_rayleigh(tilt_key(&[omega, mean_anom, a]), sigma);
    let (x, y, z, vx, vy, vz) = kepler_state_incl(G * (mc + m), a, e, nu, omega, inc, node);
    push3(b, [cx + x, cy + y, z], [cvx + vx, cvy + vy, vz], m, kind)
}

/// Per-system uniform draw behind the inclination spread of a frame whose
/// central mass is `mc`: private, keyed on the mass alone, so the whole frame
/// shares it and no main-stream draw is taken.
pub(super) fn frame_tilt_u(mc: f64) -> f64 {
    tilt_rng(tilt_key(&[mc])).next_f64()
}

/// Inclination spread (Rayleigh σ, degrees) that `push_kepler_about` draws
/// with: log-uniform 0.7–4.2°, from `frame_tilt_u`.
pub(super) fn provisional_inc_sigma_deg(mc: f64) -> f64 {
    0.7 * 6f64.powf(frame_tilt_u(mc))
}

/// Rotate `v` by `angle` radians about the unit axis `k` (Rodrigues).
pub(super) fn rotate_about(v: [f64; 3], k: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let kxv = [
        k[1] * v[2] - k[2] * v[1],
        k[2] * v[0] - k[0] * v[2],
        k[0] * v[1] - k[1] * v[0],
    ];
    let kdv = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
    [
        v[0] * c + kxv[0] * s + k[0] * kdv * (1.0 - c),
        v[1] * c + kxv[1] * s + k[1] * kdv * (1.0 - c),
        v[2] * c + kxv[2] * s + k[2] * kdv * (1.0 - c),
    ]
}

/// Push a planet and give it a bulk density: rocky inside the snow line,
/// icy outside, light for giants. The radius follows the density.
#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_planet(
    b: &mut Bodies,
    centre: (f64, f64, f64, f64, f64),
    a_gm: f64,
    e: f64,
    m: f64,
    kind: BodyKind,
    snow_line_au: f64,
    rng: &mut XorShift,
) -> usize {
    let i = push_kepler_about(b, centre, a_gm, e, m, rng, kind);
    if m >= GIANT_DENSITY_M_MIN {
        // Gas giants are Icy for colour purposes; `render.rs` checks
        // mass and origin to give them the tan gas-giant look.
        b.class[i] = BodyClass::Icy;
        b.bulk_density[i] = giant_density(m, rng);
        // Hot-Jupiter radius inflation (Demory & Seager 2011): above
        // ~150 S⊕ the radius grows by up to ~25 %. Uses the snow-line scaling
        // for flux (flux at the snow line ≈ 0.137 S⊕), so it needs no RNG.
        let flux = flux_from_snow_line(a_gm / au_in_gm(), snow_line_au);
        let infl = 1.0 + 0.25 * ((flux / 150.0).max(1.0).log10() / 1.5).min(1.0);
        b.bulk_density[i] /= infl * infl * infl;
    } else {
        let a_au = a_gm / au_in_gm();
        b.class[i] = class_for(BodyOrigin::Spawned, a_au, snow_line_au);
        let flux = flux_from_snow_line(a_au, snow_line_au);
        b.bulk_density[i] = draw_planet_density(rng, b.class[i], m, flux);
    }
    b.r[i] = b.radius_now(i);
    draw_planet_pole(b, i, centre);
    i
}

/// Give a newly spawned planet a spin pole drawn from a private, id-seeded
/// stream, so the main spawn sequence is untouched.
///
/// The distribution is a broad stand-in for the observed spin–orbit angles:
/// most planets are near-aligned, a substantial tail is strongly tilted, and a
/// small isotropic component covers retrograde poles. Rocky planets are the
/// most ordered (the Solar System's terrestrial tilts are 0–25°), gas giants
/// have the widest tail (Uranus is the local 98° example), and ice giants sit
/// between them. `tilt_rayleigh` / `tilt_isotropic` fold in the global
/// inclination scale, so a scale of 0 leaves every pole along its orbit normal.
fn draw_planet_pole(b: &mut Bodies, i: usize, centre: (f64, f64, f64, f64, f64)) {
    let n = orbit_normal(b, i, [centre.0, centre.1, 0.0, centre.2, centre.3, 0.0]);
    let key = tilt_key(&[b.id[i] as f64, b.m_init[i]]);
    let u = tilt_rng(key ^ 0x504F_4C45).next_f64();
    let tilt = if b.m_init[i] >= 50.0 {
        // Gas giants: a 30 % broad tail, with a small isotropic component.
        if u < 0.55 {
            tilt_rayleigh(key ^ 0xA1, 10.0)
        } else if u < 0.85 {
            tilt_rayleigh(key ^ 0xA2, 30.0)
        } else {
            tilt_isotropic(key ^ 0xA3)
        }
    } else if b.m_init[i] >= 10.0 {
        // Ice giants / sub-Neptunes.
        if u < 0.50 {
            tilt_rayleigh(key ^ 0xB1, 10.0)
        } else if u < 0.80 {
            tilt_rayleigh(key ^ 0xB2, 25.0)
        } else {
            tilt_isotropic(key ^ 0xB3)
        }
    } else {
        // Rocky planets.
        if u < 0.75 {
            tilt_rayleigh(key ^ 0xC1, 8.0)
        } else if u < 0.95 {
            tilt_rayleigh(key ^ 0xC2, 25.0)
        } else {
            tilt_isotropic(key ^ 0xC3)
        }
    };
    b.pole[i] = Some(tilted_normal(n, tilt));
}

/// Approximate stellar flux in S⊕ at `a_au`, inferred from the snow-line
/// distance (which scales as √L): flux ≈ 0.137 (snow / a)².
fn flux_from_snow_line(a_au: f64, snow_line_au: f64) -> f64 {
    if !(a_au > 0.0 && snow_line_au.is_finite() && snow_line_au > 0.0) {
        return 1.0;
    }
    0.137 * (snow_line_au / a_au) * (snow_line_au / a_au)
}

/// Bulk density (g/cm³) for a spawned planet of mass `m` (M⊕) and flux `flux`
/// (S⊕), with the same single RNG draw as `draw_density`.
///
/// Rocky planets get Earth-like compositions whose density rises with mass
/// through compression (∝ M^0.19). Above ~2 M⊕ a fraction of them keep a
/// volatile envelope (sub-Neptunes, ρ ≈ 1.5–3 g/cm³); that fraction rises with
/// mass and is stripped by photoevaporation at high flux. That reproduces the
/// radius valley: few planets between ~1.7 and ~2 R⊕ at high flux.
/// Icy planets keep the plain draw.
fn draw_planet_density(rng: &mut XorShift, class: BodyClass, m: f64, flux: f64) -> f64 {
    if class != BodyClass::Rocky {
        return draw_density(rng, class);
    }
    let u = rng.next_f64();
    let p_env = ((m - 2.0) / 8.0).clamp(0.0, 0.9) / (1.0 + flux / (30.0 * m.max(1.0)));
    if u < p_env {
        // Envelope-bearing sub-Neptune: R ≈ 2.5 R⊕ (m/6)^0.55.
        let r = 2.5 * (m / 6.0).powf(0.55);
        5.514 * m / (r * r * r)
    } else {
        let f = (u - p_env) / (1.0 - p_env).max(1e-9);
        (4.4 + 1.4 * f) * m.clamp(1.0, 20.0).powf(0.19)
    }
}

/// Cold-giant bulk density from the shared `GIANT_R_TABLE` (anchored on
/// Neptune, Saturn and Jupiter; radii saturate near 1 R_J from ~1 to 10 M_J,
/// Fortney 2007). Uses exactly one RNG draw, like the code it replaces.
fn giant_density(m: f64, rng: &mut XorShift) -> f64 {
    let r = giant_radius_earth(m);
    5.514 * m / (r * r * r) * (0.85 + 0.30 * rng.next_f64())
}

/// Planets at or above this mass (Earth masses) get gas-giant densities.
pub(super) const GIANT_DENSITY_M_MIN: f64 = 50.0;

/// Pick a taxonomic class for a new body. Deterministic — takes no RNG,
/// so the RNG stream (and therefore every belt-body position, velocity
/// and the whole simulation) is unchanged from before this feature.
///
/// Real asteroid belts show S-type in the inner main belt and C-type in
/// the outer; Kuiper and Trojan bodies are ice-dominated. Using the
/// body's own orbital distance is more physically faithful than a random
/// draw anyway.
pub(in crate::physics) fn class_for(origin: BodyOrigin, a_au: f64, snow_line_au: f64) -> BodyClass {
    match origin {
        BodyOrigin::AsteroidBelt => {
            if a_au < 2.5 {
                BodyClass::S
            } else {
                BodyClass::C
            }
        }
        BodyOrigin::KuiperCold
        | BodyOrigin::KuiperHot
        | BodyOrigin::KuiperResonant
        | BodyOrigin::KuiperScattered
        | BodyOrigin::Trojan
        | BodyOrigin::Comet
        | BodyOrigin::Centaur => BodyClass::Icy,
        // A near-Earth object is a stripped rocky fragment, whatever its
        // distance from the snow line: that is what makes it a NEO.
        BodyOrigin::NearEarth => BodyClass::Rocky,
        // Damocloids are the dark, extinct nuclei of Halley-type comets; a
        // carbonaceous surface is the closest taxonomic match in this model.
        BodyOrigin::Damocloid => BodyClass::C,
        // Active asteroids are main-belt objects with exposed ice; the dark
        // carbonaceous class matches the measured albedos (133P, 238P).
        BodyOrigin::ActiveAsteroid => BodyClass::C,
        // An icy interstellar visitor like 2I/Borisov.
        BodyOrigin::InterstellarComet => BodyClass::Icy,
        // An irregular moon inherits its parent planet's class at placement;
        // this arm is only the fallback for a body constructed without one.
        BodyOrigin::IrregularMoon => BodyClass::Icy,
        BodyOrigin::Hilda => BodyClass::C,
        BodyOrigin::ImpactDebris
        | BodyOrigin::TidalDebris
        | BodyOrigin::BackgroundDebris
        | BodyOrigin::MoonEmbryo
        | BodyOrigin::Spawned => {
            if a_au < snow_line_au {
                BodyClass::Rocky
            } else {
                BodyClass::Icy
            }
        }
        // Not reached in practice — `spawn_interstellar_object` and
        // `spawn_rogue_planet` draw a class directly so different
        // visitors can be different compositions. Listed here only so
        // this match stays exhaustive.
        BodyOrigin::Interstellar => BodyClass::Rocky,
        BodyOrigin::RoguePlanet => BodyClass::Icy,
    }
}

/// Bulk density in g/cm³ for a body of the given class.
pub(super) fn draw_density(rng: &mut XorShift, class: BodyClass) -> f64 {
    match class {
        BodyClass::C => 1.2 + 0.8 * rng.next_f64(),
        BodyClass::S => 2.4 + 1.0 * rng.next_f64(),
        BodyClass::M => 5.0 + 3.0 * rng.next_f64(),
        BodyClass::V => 2.9 + 0.5 * rng.next_f64(),
        BodyClass::Icy => 0.5 + 2.0 * rng.next_f64(),
        BodyClass::Rocky => 2.5 + 3.0 * rng.next_f64(),
    }
}

/// Push a test body on a Kepler orbit about body `primary`.
pub(super) fn push_kepler(
    b: &mut Bodies,
    primary: usize,
    a: f64,
    e: f64,
    m: f64,
    rng: &mut XorShift,
    kind: BodyKind,
) -> usize {
    let centre = (
        b.x[primary],
        b.y[primary],
        b.vx[primary],
        b.vy[primary],
        b.m[primary],
    );
    push_kepler_about(b, centre, a, e, m, rng, kind)
}

/// Kroupa (2001) IMF, two-piece: dN/dm ∝ m^-1.3 below 0.5 M☉, m^-2.3 above.
///
/// The branch weight is the ratio of the two normalised integrals over
/// `[IMF_M_LO_SUN, IMF_M_BREAK_SUN]` and `[IMF_M_BREAK_SUN, IMF_M_HI_SUN]`, so
/// it is derived from the same endpoints as the pieces: change an endpoint and
/// the split follows. With [0.08, 50] the low-mass piece carries 61.4 % of the
/// draws and the median drawn mass is 0.33 M☉.
pub(super) fn sample_imf_mass(rng: &mut XorShift) -> f64 {
    // Endpoint powers and the branch weight, hoisted out of the per-call path.
    static IMF: OnceLock<(f64, f64, f64, f64, f64)> = OnceLock::new();
    let &(a1, c1, a2, c2, u_split) = IMF.get_or_init(|| {
        let (m_lo, m_br, m_hi) = (IMF_M_LO_SUN, IMF_M_BREAK_SUN, IMF_M_HI_SUN);
        let a1 = m_lo.powf(-0.3);
        let c1 = m_br.powf(-0.3);
        let a2 = m_br.powf(-1.3);
        let c2 = m_hi.powf(-1.3);
        // ∫ m^-α dm over [m1, m2] = (m1^(1-α) - m2^(1-α)) / (1-α), so the
        // pieces carry (a1 - c1)/0.3 and (a2 - c2)/1.3 of the total.
        let i_lo = (a1 - c1) / 0.3;
        let i_hi = (a2 - c2) / 1.3;
        (a1, c1, a2, c2, i_lo / (i_lo + i_hi))
    });

    let u = rng.next_f64();
    if u < u_split {
        let u2 = u / u_split;
        (a1 + u2 * (c1 - a1)).powf(1.0 / -0.3)
    } else {
        let u2 = (u - u_split) / (1.0 - u_split);
        (a2 + u2 * (c2 - a2)).powf(1.0 / -1.3)
    }
}

/// Draw a brown-dwarf mass in Earth masses.
///
/// Substellar mass function dN/dm ∝ m^-0.3 (Kroupa 2001), sampled by
/// inverting its CDF; one draw. It is flatter than the old log-uniform
/// (dN/dm ∝ m^-1), so more brown dwarfs sit near the hydrogen-burning limit.
fn sample_brown_dwarf_mass(rng: &mut XorShift) -> f64 {
    let (lo, hi) = (BD_M_MIN.powf(0.7), BD_M_MAX.powf(0.7));
    (lo + (hi - lo) * rng.next_f64()).powf(1.0 / 0.7)
}

/// Draw the primary of a random system.
///
/// The 85 / 15 split between stellar-mass and brown-dwarf primaries is a
/// coarse population-synthesis approximation, not a direct IMF integral:
/// Kroupa (2001) over [0.08, 50] gives ~86 % stars / 14 % brown dwarfs, close
/// enough that the constant is retained for clarity. If `IMF_M_LO_SUN` ever
/// changes, both the split above *and* this branch weight must be recomputed —
/// `sample_imf_mass` derives its own split automatically, this one is literal.
///
/// Remnants (WD/NS/BH) are not drawn here. `spawn_aged_primary` converts
/// stars that outlive their lifetime into remnants. Drawing them here too
/// would double-count the field remnant fraction.
pub(super) fn sample_primary(rng: &mut XorShift) -> (f64, BodyKind) {
    if rng.next_f64() < 0.85 {
        (sample_imf_mass(rng) * M_SUN_ME, BodyKind::Star)
    } else {
        (sample_brown_dwarf_mass(rng), BodyKind::BrownDwarf)
    }
}

/// Rejection-sampling budget for a conditioned primary. The constraints are
/// broad enough that ordinary draws succeed almost immediately; the cap only
/// keeps a pathological request from spinning forever.
const CONDITIONED_PRIMARY_TRIES: usize = 4096;

/// Draw a primary that is still on the main sequence at `age`.
///
/// The test is the main-sequence lifetime, not `star_total_life_gyr`: the
/// total includes the giant branch, and a `SingleStar` / `Binary` request is
/// for a main-sequence host. Accepting the total let ~1 % of draws arrive as
/// red giants up to ~1.5 AU across, engulfing their own inner planets.
///
/// `binary` asks for enough mass to leave room for a companion above the
/// hydrogen-burning limit; the companion itself is still drawn from the
/// normal mass-ratio distribution.
fn sample_star_for_age(rng: &mut XorShift, fixed_age: Option<f64>, binary: bool) -> (f64, f64) {
    let mass_floor = if binary {
        // A 0.08 M_sun primary has no room for a stellar companion. 0.10 is
        // the smallest ordinary M dwarf that can still have one.
        0.10 * M_SUN_ME
    } else {
        STAR_M_MIN
    };
    for _ in 0..CONDITIONED_PRIMARY_TRIES {
        let m = sample_imf_mass(rng) * M_SUN_ME;
        if m < mass_floor {
            continue;
        }
        let age = fixed_age.unwrap_or_else(|| sample_system_age(rng));
        if age <= star_lifetime_gyr(BodyKind::Star, m) {
            return (m, age);
        }
    }
    // The UI clamps ages, so this is only a safety net for a direct caller.
    // The lowest-mass star is also the longest-lived, making it the best
    // chance of satisfying a very old requested age.
    let m = mass_floor;
    let age = fixed_age
        .unwrap_or(EARLY_MAX_AGE_GYR)
        .min(star_lifetime_gyr(BodyKind::Star, m));
    (m, age)
}

/// Draw a progenitor whose remnant is `target`, at an age old enough for it
/// to have died.
fn sample_remnant_for_age(
    rng: &mut XorShift,
    target: PrimaryClass,
    fixed_age: Option<f64>,
) -> (f64, f64) {
    let target_kind = match target {
        PrimaryClass::WhiteDwarf => BodyKind::WhiteDwarf,
        PrimaryClass::NeutronStar => BodyKind::NeutronStar,
        PrimaryClass::BlackHole => BodyKind::BlackHole,
        _ => unreachable!("sample_remnant_for_age called for a non-remnant class"),
    };
    for _ in 0..CONDITIONED_PRIMARY_TRIES {
        let m = sample_imf_mass(rng) * M_SUN_ME;
        if m < STAR_M_MIN || remnant_of(m).0 != target_kind {
            continue;
        }
        let age = fixed_age.unwrap_or_else(|| sample_system_age(rng));
        if age > star_total_life_gyr(m) {
            return (m, age);
        }
    }
    // Safety net for a direct caller with an age below the class minimum:
    // use a representative progenitor and push the age past its lifetime.
    // The UI never reaches this path because `min_age_gyr` clamps the slider.
    let m = match target {
        PrimaryClass::WhiteDwarf => EVO_MASSIVE_M * 0.999,
        PrimaryClass::NeutronStar => 10.0 * M_SUN_ME,
        PrimaryClass::BlackHole => 50.0 * M_SUN_ME,
        _ => unreachable!(),
    };
    let age = fixed_age
        .unwrap_or_else(|| min_age_gyr(target) + 1.0e-3)
        .max(star_total_life_gyr(m) + 1.0e-6);
    (m, age)
}

/// Draw a primary satisfying `options`, returning `(m_init, kind0, age)`.
///
/// `Any` leaves the mass distribution untouched and only fixes the age when
/// requested. The explicit classes reject draws that cannot satisfy the
/// request, so the result is always a real member of that class rather than a
/// clamped or relabelled body.
fn sample_conditioned_primary(rng: &mut XorShift, options: SpawnOptions) -> (f64, BodyKind, f64) {
    let fixed_age = options.age_gyr;
    match options.primary {
        PrimaryClass::Any => {
            let (m, kind) = sample_primary(rng);
            let age = fixed_age.unwrap_or_else(|| sample_system_age(rng));
            (m, kind, age)
        }
        PrimaryClass::SingleStar | PrimaryClass::Binary => {
            let (m, age) =
                sample_star_for_age(rng, fixed_age, options.primary == PrimaryClass::Binary);
            (m, BodyKind::Star, age)
        }
        PrimaryClass::BrownDwarf => {
            let m = sample_brown_dwarf_mass(rng);
            // The field draw keeps the same 50 Myr floor as
            // `spawn_aged_primary`; an explicit age is honoured because a
            // 10 Myr brown dwarf is a real object, not an inconsistency.
            let age = match fixed_age {
                Some(age) => age,
                None => sample_system_age(rng).max(0.05),
            };
            (m, BodyKind::BrownDwarf, age)
        }
        PrimaryClass::WhiteDwarf | PrimaryClass::NeutronStar | PrimaryClass::BlackHole => {
            let (m, age) = sample_remnant_for_age(rng, options.primary, fixed_age);
            // `spawn_aged_primary_at` converts a star older than its lifetime
            // into the remnant `remnant_of` selects.
            (m, BodyKind::Star, age)
        }
    }
}

pub(super) fn sample_normal(rng: &mut XorShift, mu: f64, sigma: f64) -> f64 {
    let u1 = rng.next_f64().max(1e-12);
    let u2 = rng.next_f64();
    mu + sigma * (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
}

pub(super) fn poisson(rng: &mut XorShift, mean: f64) -> usize {
    if mean > 30.0 {
        return (mean + mean.sqrt() * sample_normal(rng, 0.0, 1.0)).max(0.0) as usize;
    }
    let l = (-mean).exp();
    let mut k = 0usize;
    let mut p = 1.0f64;
    loop {
        k += 1;
        p *= rng.next_f64();
        if p <= l {
            break;
        }
    }
    k - 1
}

/// Planetary architecture of a generated binary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryArch {
    /// Planets orbit the primary, inside the Holman-Wiegert limit.
    STypePrimary,
    /// Planets orbit the companion, inside the Holman-Wiegert limit.
    STypeSecondary,
    /// Circumbinary: planets orbit the barycentre, outside the limit.
    PType,
}

#[derive(Clone, Copy, Debug)]
pub struct BinaryInfo {
    /// Body index of the companion (the primary is the heavier star, index 0).
    pub companion: usize,
    pub period_days: f64,
    /// Semi-major axis of the relative orbit, AU.
    pub a_au: f64,
    pub ecc: f64,
    /// m2 / m1, at most 1.
    pub mass_ratio: f64,
    pub arch: BinaryArch,
    /// Holman-Wiegert critical semi-major axis in AU: the outer edge of the
    /// stable zone for S-type (about the host star), the inner edge for P-type
    /// (about the barycentre). The planets respect it with `HW_MARGIN_S` /
    /// `HW_MARGIN_P`.
    pub a_crit_au: f64,
}

/// What `spawn_system` generated.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemInfo {
    pub binary: Option<BinaryInfo>,
    /// Expected IR-excess detection probability of the system's debris belts
    /// (sum over every stellar component's outer belt): a survey-yield proxy,
    /// `0` when no belt was spawned.
    pub belt_ir_expected: f64,
}

/// The kind of primary a single generated system should have.
///
/// These are *constraints on the realistic sampler*, not free choices: the
/// spawner still draws from the IMF, star-formation history and remnant
/// relations, and rejects draws that cannot satisfy the request. A black
/// hole is therefore a massive progenitor that has had time to die, never a
/// one-solar-mass hole placed by hand.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrimaryClass {
    /// The current field mixture (the exact pre-options spawn path).
    #[default]
    Any,
    /// A main-sequence primary with no stellar companion.
    SingleStar,
    /// A main-sequence primary forced to have a realistic companion.
    Binary,
    /// A substellar primary.
    BrownDwarf,
    /// A white-dwarf remnant with its realistic progenitor.
    WhiteDwarf,
    /// A neutron-star remnant with its realistic progenitor.
    NeutronStar,
    /// A black-hole remnant with its realistic progenitor.
    BlackHole,
}

impl PrimaryClass {
    /// Whether this class is a stellar remnant rather than a star or brown
    /// dwarf. Remnants do not run the young-star early-evolution pass.
    pub fn is_remnant(self) -> bool {
        matches!(
            self,
            PrimaryClass::WhiteDwarf | PrimaryClass::NeutronStar | PrimaryClass::BlackHole
        )
    }
}

/// Per-generation constraints for a single random system.
///
/// `Default` is `Any` at any age, which is the exact pre-options path. A
/// multi-system population ignores these options: forcing every system in a
/// cluster to the same type or age would be an artificial population, so the
/// cluster path uses the realistic field mixture instead.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpawnOptions {
    pub primary: PrimaryClass,
    /// Total system age in Gyr. `None` samples the star-formation history.
    pub age_gyr: Option<f64>,
}

impl SpawnOptions {
    /// Clamp a requested age to the representable range. A non-finite age is
    /// treated as "no fixed age" rather than being propagated into the spawn.
    pub fn validated(self) -> Self {
        Self {
            primary: self.primary,
            age_gyr: self
                .age_gyr
                .filter(|a| a.is_finite())
                .map(|a| a.clamp(0.0, AGE_UNIVERSE_GYR)),
        }
    }

    /// Options actually used for a population of `n_systems`.
    pub fn for_system_count(self, n_systems: usize) -> Self {
        if n_systems > 1 {
            Self::default()
        } else {
            self.validated()
        }
    }

    /// Whether early evolution can apply to this single-system request.
    ///
    /// Remnants have no young star to evolve. A fixed age at or above
    /// `EARLY_MAX_AGE_GYR` is already settled; `None` can still draw a young
    /// system from the field distribution.
    pub fn allows_early_evolution(self) -> bool {
        !self.primary.is_remnant() && self.age_gyr.is_none_or(|a| a < EARLY_MAX_AGE_GYR)
    }
}

/// Minimum total age at which a primary of `class` can exist.
///
/// A remnant needs a progenitor massive enough to have died within the
/// requested age. The UI uses this to clamp its age slider and explain why a
/// very young white dwarf or black hole is not offered; the spawner uses the
/// same bound when a caller bypasses the UI.
pub fn min_age_gyr(class: PrimaryClass) -> f64 {
    match class {
        // Use the most massive progenitor that still makes each remnant:
        // lifetime falls with mass, so just below the threshold is the
        // shortest wait before the first such remnant can exist.
        PrimaryClass::WhiteDwarf => star_total_life_gyr(EVO_MASSIVE_M * 0.999),
        PrimaryClass::NeutronStar => star_total_life_gyr(EVO_BH_PROGENITOR_M * 0.999),
        PrimaryClass::BlackHole => star_total_life_gyr(50.0 * M_SUN_ME),
        PrimaryClass::Any
        | PrimaryClass::SingleStar
        | PrimaryClass::Binary
        | PrimaryClass::BrownDwarf => 0.0,
    }
}

/// Probability that a main-sequence star of mass `m_sun` (solar masses) has a
/// stellar companion (Raghavan 2010, Duchene & Kraus 2013), piecewise.
pub fn binary_fraction(m_sun: f64) -> f64 {
    if m_sun < 0.5 {
        0.30
    } else if m_sun < 0.8 {
        0.40
    } else if m_sun < 1.2 {
        0.46
    } else if m_sun < 1.5 {
        0.50
    } else if m_sun < 2.5 {
        0.65
    } else {
        0.80
    }
}

/// Remove the planets the early-evolution pass scattered out of the binary's
/// stable zone, with their moons and rings.
///
/// The spawner places every planet of the 0–companion pair inside the
/// Holman–Wiegert zone with `HW_MARGIN_S` / `HW_MARGIN_P`, but the early pass
/// integrates the young system and can scatter one onto a companion-crossing
/// orbit (seed 793 left an S-type planet at a = 61 AU against a 3.85 AU limit).
/// Such a planet is ejected or destroyed within a few hundred binary periods,
/// so the pass's job — handing the live simulation a relaxed system — is not
/// done while it remains: it is counted as ejected here, with the same margins
/// it was placed with. Planets of a third star are not this pair's and are
/// left alone. No random draw is taken, so the system stream is unchanged.
pub(super) fn prune_binary_unstable_planets(b: &mut Bodies, bi: &BinaryInfo) {
    let (h0, h1) = (0usize, bi.companion);
    if h1 >= b.len() || h0 == h1 {
        return;
    }
    let au = AU_KM / LEN_KM;
    let state = |b: &Bodies, i: usize| (b.x[i], b.y[i], b.z[i], b.vx[i], b.vy[i], b.vz[i], b.m[i]);
    let osc_a = |b: &Bodies, i: usize, c: (f64, f64, f64, f64, f64, f64, f64)| {
        let (dx, dy, dz) = (b.x[i] - c.0, b.y[i] - c.1, b.z[i] - c.2);
        let (dvx, dvy, dvz) = (b.vx[i] - c.3, b.vy[i] - c.4, b.vz[i] - c.5);
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        let v2 = dvx * dvx + dvy * dvy + dvz * dvz;
        1.0 / (2.0 / r - v2 / (G * c.6))
    };
    let dist = |b: &Bodies, i: usize, j: usize| {
        ((b.x[i] - b.x[j]).powi(2) + (b.y[i] - b.y[j]).powi(2) + (b.z[i] - b.z[j]).powi(2)).sqrt()
    };
    let mt = b.m[h0] + b.m[h1];
    let mut unstable: Vec<usize> = Vec::new();
    for i in 0..b.len() {
        if b.dead[i]
            || i == h0
            || i == h1
            || b.origin[i] != BodyOrigin::Spawned
            || !matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet)
        {
            continue;
        }
        if !matches!(find_parent(b, i), Some(p) if p == h0 || p == h1) {
            continue;
        }
        let ok = match bi.arch {
            BinaryArch::PType => {
                let bary = (
                    (b.m[h0] * b.x[h0] + b.m[h1] * b.x[h1]) / mt,
                    (b.m[h0] * b.y[h0] + b.m[h1] * b.y[h1]) / mt,
                    (b.m[h0] * b.z[h0] + b.m[h1] * b.z[h1]) / mt,
                    (b.m[h0] * b.vx[h0] + b.m[h1] * b.vx[h1]) / mt,
                    (b.m[h0] * b.vy[h0] + b.m[h1] * b.vy[h1]) / mt,
                    (b.m[h0] * b.vz[h0] + b.m[h1] * b.vz[h1]) / mt,
                    mt,
                );
                osc_a(b, i, bary) >= HW_MARGIN_P * bi.a_crit_au * au
            }
            BinaryArch::STypePrimary | BinaryArch::STypeSecondary => {
                // The nearer star is the one the planet orbits; each side has
                // its own limit, with the other star as the perturber.
                let (host, other) = if dist(b, i, h1) < dist(b, i, h0) {
                    (h1, h0)
                } else {
                    (h0, h1)
                };
                let lim = HW_MARGIN_S * hw_critical_s(bi.a_au, bi.ecc, b.m[other] / mt) * au;
                let a = osc_a(b, i, state(b, host));
                a > 0.0 && a <= lim
            }
        };
        if !ok {
            unstable.push(i);
        }
    }
    if unstable.is_empty() {
        return;
    }
    // Moons and ring particles ride with their planet, and a moon's own
    // satellites with the moon. The parent can sit later in the arrays than
    // its child, so one index-order pass misses part of the tree: resolve
    // each parent once, then propagate until nothing changes.
    let n = b.len();
    let mut kill = vec![false; n];
    for &p in &unstable {
        kill[p] = true;
    }
    let parents: Vec<Option<usize>> = (0..n)
        .map(|i| if b.dead[i] { None } else { find_parent(b, i) })
        .collect();
    loop {
        let mut changed = false;
        for i in 0..n {
            if !kill[i] && matches!(parents[i], Some(p) if kill[p]) {
                kill[i] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for (i, k) in kill.into_iter().enumerate() {
        if k {
            b.dead[i] = true;
        }
    }
    b.parent_cache_valid = false;
    b.compact();
}

/// Holman & Wiegert (1999) critical semi-major axis for a planet orbiting one
/// star of a binary (S-type). `mu` is the perturber's mass fraction
/// m_pert / (m_host + m_pert). Result in the units of `a_b`.
pub fn hw_critical_s(a_b: f64, e: f64, mu: f64) -> f64 {
    let f = 0.464 - 0.380 * mu - 0.631 * e + 0.586 * mu * e + 0.150 * e * e - 0.198 * mu * e * e;
    (a_b * f).max(0.01 * a_b)
}

/// Holman & Wiegert (1999) critical semi-major axis for a circumbinary
/// planet (P-type). `mu` is m2 / (m1 + m2).
pub fn hw_critical_p(a_b: f64, e: f64, mu: f64) -> f64 {
    a_b * (1.60 + 5.10 * e - 2.22 * e * e + 4.12 * mu - 4.27 * e * mu - 5.09 * mu * mu
        + 4.61 * e * e * mu * mu)
}

pub(super) fn orbital_period_days(a_gm: f64, m_tot: f64) -> f64 {
    // Explicit cube: LLVM lowers `powi(3)` to exactly this association,
    // but writing it out makes the cost obvious.
    TAU * ((a_gm * a_gm * a_gm) / (G * m_tot)).sqrt() * time_unit_s() / 86_400.0
}

pub fn spawn_system(b: &mut Bodies, body_count: usize, seed: u128) {
    spawn_system_with_info(b, body_count, seed);
}

/// Like `spawn_system`, but also reports what was generated (binary
/// parameters and architecture).
pub fn spawn_system_with_info(b: &mut Bodies, body_count: usize, seed: u128) -> SystemInfo {
    spawn_system_opts(
        b,
        body_count,
        seed,
        if early_evolution() { 1.0 } else { 0.0 },
    )
}

/// Spawn one system with realistic type/age constraints.
///
/// `options` only apply to a single system; use
/// `spawn_random_systems_with_options` for a population. The default options
/// are bit-identical to `spawn_system_with_info`.
pub fn spawn_system_with_options(
    b: &mut Bodies,
    body_count: usize,
    seed: u128,
    options: SpawnOptions,
) -> SystemInfo {
    spawn_system_opts_with(
        b,
        body_count,
        seed,
        if early_evolution() { 1.0 } else { 0.0 },
        options.for_system_count(1),
    )
}

/// `spawn_system_with_info` with the early-evolution relaxation scaled by
/// `relax_frac` (`0` skips the step; multi-system spawns shorten it).
pub(in crate::physics) fn spawn_system_opts(
    b: &mut Bodies,
    body_count: usize,
    seed: u128,
    relax_frac: f64,
) -> SystemInfo {
    spawn_system_opts_with(b, body_count, seed, relax_frac, SpawnOptions::default())
}

/// `spawn_system_opts` with per-system constraints.
///
/// The `SpawnOptions::default()` branch deliberately calls the original
/// `sample_primary` / `spawn_aged_primary` pair, so existing seeds and tests
/// remain bit-identical. Options only change the primary draw when set.
pub(in crate::physics) fn spawn_system_opts_with(
    b: &mut Bodies,
    body_count: usize,
    seed: u128,
    relax_frac: f64,
    options: SpawnOptions,
) -> SystemInfo {
    let options = options.validated();
    *b = Bodies::with_capacity(body_count);
    b.rng = XorShift::new(seed ^ 0xA5A5_5A5A);
    let mut rng = XorShift::new(seed);

    // Host metallicity [Fe/H] in dex (log-normal in Z): mean 0, sigma 0.20.
    b.metallicity = sample_normal(&mut rng, 0.0, 0.20);
    let (m_init, prim) = if options == SpawnOptions::default() {
        let (m_init, kind0) = sample_primary(&mut rng);
        let prim = spawn_aged_primary(b, m_init, kind0, &mut rng);
        (m_init, prim)
    } else {
        let (m_init, kind0, age) = sample_conditioned_primary(&mut rng, options);
        let prim = spawn_aged_primary_at(b, m_init, kind0, age);
        (m_init, prim)
    };
    let kind = b.kind[prim];
    // Older disc stars are on average more metal-poor. The local thin disc
    // flattens after ~8 Gyr, so keep the slope shallow (-0.02 dex/Gyr: -0.09
    // dex at 9 Gyr); the widened clamp lets the old tail reach thick-disc
    // metallicities instead of stopping at -0.25 dex. A conditioned system
    // uses its requested total age, not a remnant's cooling age.
    if kind == BodyKind::Star {
        let age_for_metallicity = options.age_gyr.unwrap_or(b.age_gyr[prim]);
        b.metallicity += (-0.02 * (age_for_metallicity - 4.0)).clamp(-0.35, 0.05);
    }

    let mut remaining = body_count.saturating_sub(1);
    // Main-sequence hosts get a stellar companion with `binary_fraction`;
    // brown-dwarf hosts get a brown-dwarf companion in ~20 % of cases.
    // Remnant hosts keep their single-body architectures. A conditioned
    // `SingleStar` suppresses the companion entirely; `Binary` forces one.
    // The field draw only adds a companion when `BIN_MIN_BODIES` leaves room
    // for its planets; an explicit `Binary` request is honoured whenever there
    // is a body to spare, so a low body count yields a bare pair rather than
    // a single star (and never a brown-dwarf stand-in from the channel below).
    let mut binary: Option<BinaryInfo> = None;
    let companion_min_bodies = if options.primary == PrimaryClass::Binary {
        1
    } else {
        BIN_MIN_BODIES
    };
    let wants_companion = match options.primary {
        PrimaryClass::SingleStar => false,
        PrimaryClass::Binary => kind == BodyKind::Star,
        _ => {
            if kind == BodyKind::Star {
                rng.next_f64() < binary_fraction(m_init / M_SUN_ME)
            } else if kind == BodyKind::BrownDwarf {
                rng.next_f64() < 0.20
            } else {
                false
            }
        }
    };
    if wants_companion && remaining >= companion_min_bodies {
        let prim_age = b.age_gyr[prim];
        binary = spawn_companion(b, prim, &mut rng, prim_age);
        if binary.is_some() {
            remaining -= 1;
        }
    }
    // A wide brown-dwarf companion is a separate channel from a stellar one:
    // the BD desert rules out close orbits, and the 1 % rate is an independent
    // population. Drawn from a private stream keyed on the seed, so a system
    // without the channel keeps its exact main-spawn sequence. `SingleStar`
    // means no companion at all, so that class skips the channel.
    if !matches!(
        options.primary,
        PrimaryClass::SingleStar | PrimaryClass::Binary
    ) && binary.is_none()
        && kind == BodyKind::Star
        && remaining >= BIN_MIN_BODIES
    {
        let m_sun = b.m[prim] / M_SUN_ME;
        let p_bd = if m_sun < 0.5 {
            P_BD_COMPANION * 0.2
        } else if m_sun <= 2.0 {
            P_BD_COMPANION
        } else {
            0.0
        };
        let mut bd_rng = XorShift::new(seed ^ 0x4244_434F_4D50);
        let prim_age = b.age_gyr[prim];
        if bd_rng.next_f64() < p_bd
            && let Some(bi) = spawn_substellar_companion(b, prim, prim_age, &mut bd_rng)
        {
            remaining -= 1;
            binary = Some(bi);
        }
    }
    // Hierarchical third (and fourth) star: planned now, so that its slot is
    // taken out of the budget and the planets stay inside its stability
    // limit; placed after the planets, around the whole inner system.
    let mut outer_stars: Vec<OuterStar> = Vec::new();
    if kind == BodyKind::Star
        && let Some(bi) = &binary
    {
        let m1 = b.m[prim];
        let mut m_in = b.m[prim] + b.m[bi.companion];
        let mut a_in = bi.a_au;
        while outer_stars.len() < 2 && remaining > BIN_MIN_BODIES {
            let p_next = if outer_stars.is_empty() {
                // Tertiaries are far commoner around tight binaries.
                let lp = bi.period_days.max(1.0).log10();
                (P_TRIPLE_GIVEN_BINARY * (1.0 + 1.5 * ((3.0 - lp) / 2.0).clamp(0.0, 1.0))).min(0.9)
            } else {
                P_QUAD_GIVEN_TRIPLE
            };
            if rng.next_f64() >= p_next {
                break;
            }
            let Some(s) = plan_outer_star(m1, m_in, a_in, &mut rng) else {
                break;
            };
            m_in += s.m;
            a_in = s.a_au;
            remaining -= 1;
            outer_stars.push(s);
        }
    }
    // Planets must stay well inside the nearest outer star's periapsis.
    let a_outer_limit_au = outer_stars
        .first()
        .map_or(f64::INFINITY, |s| s.a_au * (1.0 - s.ecc) / 3.5);
    // Every component of a multiple keeps its own proto-planetary material:
    // each outer star gets a planetary system inside its Hill sphere plus a
    // debris ring. Reserved here, before the inner architecture spends the
    // budget, and taken from the spare above `MAX_PLANETS` so the primary's
    // system keeps every planet slot it would have had. `OUTER_RING_MIN`
    // tracers are kept for the ring; the rest is the star's frame budget and
    // whatever the frame does not use flows back to the ring.
    let outer_budget = if outer_stars.is_empty() {
        0
    } else {
        let per = (remaining.saturating_sub(MAX_PLANETS) / (8 * outer_stars.len())).min(40);
        if per >= 2 { per } else { 0 }
    };
    remaining -= outer_budget * outer_stars.len();
    let mut belt_ir_expected = match binary.as_mut() {
        Some(bi) => spawn_binary_planets(b, prim, bi, remaining, a_outer_limit_au, &mut rng),
        None => spawn_architecture(b, prim, remaining, &mut rng),
    };
    let prim_age_now = b.age_gyr[prim];
    for s in &outer_stars {
        let (star, normal) = place_outer_star(b, s, prim_age_now, &mut rng);
        if outer_budget == 0 {
            continue;
        }
        // Measured now, before anything is attached to the star, so it is the
        // Hill radius about the inner system alone.
        let r_hill_gm = outer_star_hill(b, star);
        // An outer companion's own disc has no reason to share the inner
        // system's orientation: draw it isotropically about the star's orbital
        // plane. `tilt_isotropic` folds in the global scale, so a planar
        // setting still puts the disc in that plane.
        let disc_key = tilt_key(&[s.a_au, s.ecc, s.m]) ^ 0x4F53_5452;
        let disc_normal = tilted_normal(normal, tilt_isotropic(disc_key));
        // The frame and the ring draw from separate private streams: no main
        // spawn draw moves and the ring's layout cannot shift the frame's.
        let frame_budget = outer_budget.saturating_sub(OUTER_RING_MIN);
        let mut frame_rng = XorShift::new(disc_key as u128 ^ 0x4652_414D);
        let (used, outer_ir, frame_hi_au) = spawn_outer_star_system(
            b,
            star,
            s,
            r_hill_gm,
            disc_normal,
            frame_budget,
            &mut frame_rng,
        );
        belt_ir_expected += outer_ir;
        let ring_n = outer_budget.saturating_sub(used);
        if ring_n >= 2 {
            let mut ring_rng = XorShift::new(tilt_key(&[s.a_au, s.ecc, s.m]) as u128 ^ 0x5249_4E47);
            belt_ir_expected += spawn_outer_star_debris(
                b,
                star,
                disc_normal,
                r_hill_gm,
                frame_hi_au,
                ring_n,
                &mut ring_rng,
            );
        }
    }

    // ---- Scattered small bodies (Centaurs, near-Earth objects) ----
    // Two conditions keep this invisible to everything above: the draws come from
    // a private stream seeded from the system seed, and the bodies only fill body
    // budget the architecture left unused. So no existing draw moves, and no
    // system exceeds the requested body count. Single-star systems only: an orbit
    // at 5–30 AU about the primary is not stable beside a companion.
    if binary.is_none() && outer_stars.is_empty() {
        let slack = body_count.saturating_sub(b.len()).min(4);
        if slack > 0 {
            let mut small_rng = XorShift::new(seed ^ 0x534D_414C_4C42);
            let centre = (b.x[prim], b.y[prim], b.vx[prim], b.vy[prim], b.m[prim]);
            let snow = 2.7 * luminosity_of(b, prim).max(1e-6).sqrt();
            spawn_scattered_small(b, centre, b.r[prim], snow, slack, &mut small_rng);
        }
    }

    // Star spins follow their planets' plane, tilted by a drawn obliquity.
    orient_stellar_spins(b, binary.as_ref());

    debug_assert!(
        b.len() <= body_count.max(1),
        "spawn produced {} bodies for a budget of {body_count}",
        b.len()
    );
    recenter_com(b);
    // Leave a deterministic fraction of *young* systems unrelaxed so their
    // packed giant pairs scatter in the live simulation instead of being
    // sanded down at spawn. Only systems that qualify as early reach this
    // point anyway (`is_early_system`: age < 0.5 Gyr), so an old field system
    // is always relaxed. The choice is hashed from the seed, so it adds no
    // draw to the main stream.
    let mut live_rng = XorShift::new(seed ^ 0x4C49_5645_4C59);
    let live_scatter = live_rng.next_f64() < 0.12;
    // `is_early_system` refuses remnant hosts on every path (a cooling white
    // dwarf can be younger than 0.5 Gyr, but it has no gas disk or young
    // system left to evolve); the options add their own age gate.
    if relax_frac > 0.0 && options.allows_early_evolution() && is_early_system(b) && !live_scatter {
        evolve_early_scaled(b, relax_frac);
        if let Some(bi) = &binary {
            prune_binary_unstable_planets(b, bi);
        }
        recenter_com(b);
    }
    // Lock the planets and moons whose own tide has had time to despin them
    // (hot Jupiters, close moons). Without this a hot Jupiter starts at a 10 h
    // day and its own tide drives it *outward* before the host's tide can pull
    // it in. Done after the early-evolution pass, so it sees the final orbits.
    lock_despun_planets(b);
    compute_accel(b);
    rebase_energy(b);
    dust::init_fields(b, None);
    // Names come last and draw from their own stream, so nothing else changes.
    names::name_system(b, seed);
    SystemInfo {
        binary,
        belt_ir_expected,
    }
}

/// Spawn a rogue planet inbound from `0.9 × CULL_DIST`.
///
/// Like `spawn_interstellar_object`, but at gas-giant mass (0.1 to 10
/// M_Jup) — the range of free-floating planets detected by microlensing
/// surveys. Same trajectory setup: starts inbound at `0.9 × CULL_DIST`,
/// arrives 10 % above escape velocity, and passes the primary at an
/// impact parameter of 0.5–50 AU (log-uniform).
///
/// Logs `EventKind::Interstellar` "entered the system inbound" (the
/// arrival is the same event kind as an ISO arrival). The departure
/// eventually logs `EventKind::Escape` at `HARD_CULL_DIST` (10× farther
/// than an ISO — rogues are tracked longer because they're heavy enough
/// to matter to outer-system dynamics).
///
/// Returns `None` if `b` has no primary host, or `MAX_BODIES` is reached.
///
/// User-triggered — from a UI button or hotkey — so it draws from
/// `b.rng` freely. Not called from `advance`.
pub fn spawn_rogue_planet(b: &mut Bodies) -> Option<usize> {
    let t = setup_inbound(b)?;

    // Mass: 0.1 to 10 M_Jup (log-uniform). Matches the free-floating
    // planet mass range from microlensing (Sumi 2011, Mróz 2017).
    let m = 0.1 * JUPITER_MASS * 100f64.powf(b.rng.next_f64());
    // Rogue planets are overwhelmingly gas giants — almost always
    // Icy class. Slight chance of a stripped super-Earth (Rocky).
    let class = match b.rng.next_f64() {
        u if u < 0.90 => BodyClass::Icy,
        _ => BodyClass::Rocky,
    };

    let i = push3(b, [t.x, t.y, t.z], [t.vx, t.vy, t.vz], m, BodyKind::Planet);
    b.origin[i] = BodyOrigin::RoguePlanet;
    b.class[i] = class;
    b.bulk_density[i] = 0.6 + 1.1 * b.rng.next_f64();
    b.r[i] = b.radius_now(i);
    b.name[i] = Some(format!("Rogue-{}", b.id[i]));

    let text = format!(
        "{} entered the system inbound ({:.1} AU closest approach)",
        tag(b, i),
        t.b_impact_au
    );
    b.log(EventKind::Interstellar, text, t.x, t.y);
    Some(i)
}
