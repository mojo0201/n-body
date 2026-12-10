//! Gas drag on a circumplanetary disk.
//!
//! A giant-impact disk is made of vapour, melt and solid debris, and the gas
//! and the small solids are strongly coupled: a solid is dragged toward the
//! local circular velocity, which damps the eccentricity and inclination the
//! impact left behind within a few orbits. That damping is what lets a resolved
//! particle disk *accrete* rather than heat itself through elastic rubble
//! bounces and rain onto the planet, so it is the piece of physics behind the
//! Moon-forming scenario's embryo (see `scenarios::seed_after_impact`).
//!
//! The model is the standard headwind form: the gas orbits at `(1 - DRAG_ETA)`
//! times the Keplerian speed, and a body of radius `r` feels
//! `a = -(v - v_gas) / t_s` with `t_s ∝ r` (Stokes coupling, so the big bodies
//! are barely touched). It is applied once per base step as an exact
//! exponential rather than inside the kick loop: the stopping time is tens of
//! steps, far longer than one sub-tick, so operator splitting is accurate and
//! costs a single pass over the disk.
//!
//! Non-conservative by construction. The lost energy is folded into
//! `stats.energy_offset` (so the drift plot still measures the integrator), and
//! the host takes the opposite impulse so linear momentum is kept — the same
//! convention `gas_disk_migration` uses.

use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

static DISK_DRAG: AtomicBool = AtomicBool::new(false);

/// Test-only per-pass switches for the calibration probe: bit 0 disables
/// `disk_drag`, bit 1 `disk_satellite_torque`, bit 2 the pebble pass.
#[cfg(test)]
pub(crate) static PASS_OFF: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
pub(crate) fn pass_off(bit: u8) -> bool {
    PASS_OFF.load(Ordering::Relaxed) & bit != 0
}

/// Turn the protolunar-disk drag on or off. A process-wide physics switch like
/// the gas disk and the physical/accelerated mode, saved in `AppSave`.
pub fn set_disk_drag(on: bool) {
    DISK_DRAG.store(on, Ordering::Relaxed);
}

pub fn disk_drag_enabled() -> bool {
    DISK_DRAG.load(Ordering::Relaxed)
}

/// Headwind factor for the assembled Moon: the gas orbits at `(1 - ETA)`
/// times the Keplerian speed. Only the epicyclic motion is damped
/// (`DRAG_ETA = 0`): the azimuthal speed is kept, so the angular momentum is
/// untouched and the Moon circularises without being tapped inward. The
/// `tides` module migrates the Moon *outward*, so the assembled Moon must not
/// feel the headwind.
const DRAG_ETA: f64 = 0.0;

/// Headwind factor for the disk rubble (`ImpactDebris`/`TidalDebris`). The gas
/// orbits at `(1 - ETA)` times the Keplerian speed, so a solid drifts inward on
/// ~1/(2·ETA) orbits. At 1e-4 that is a few thousand orbits — years for the
/// inner disk, ~10 yr for the outer edge — which is the physical
/// protolunar-disk drainage time. It must not be much larger: the resolved
/// tracers are twice the embryo's mass, so a fast drain drags the assembled
/// Moon inward through dynamical friction and destroys it. The assembled
/// `MoonEmbryo` is exempt (see `DRAG_ETA`).
const DRAG_ETA_RUBBLE: f64 = 1e-4;

/// Stopping time of a reference body, in base steps (10 × DT ≈ 1 day), and the
/// radius it is quoted at (300 km: about one disk tracer). The stopping time
/// scales with the body's radius, so a 300 km tracer is dragged ~5× harder than
/// the 1500 km embryo and the assembled Moon is barely touched.
const DRAG_TAU_STEPS: f64 = 10.0;
const DRAG_REF_R: f64 = 3.0e-4;

/// Radial window inside which a body feels the disk, in parent radii: outside
/// the surface (never drag something into its own host) and inside the disk's
/// own extent.
const DRAG_R_MIN_RE: f64 = 1.5;
const DRAG_R_MAX_RE: f64 = 40.0;

/// Per-step cap on `|Δv| / v`, so a pathological state cannot be teleported.
const DRAG_MAX_FRAC: f64 = 0.05;

/// Timescale on which the draining disk's angular momentum is handed to the
/// satellite. It is deliberately long compared with the disk lifetime: the
/// Moon must stay in the disk's feeding zone while it assembles, and the
/// canonical large-scale recession happens later under Earth's tide. A shorter
/// value (the old 100 yr) pushed the small seed past the outer disk edge
/// within a few years, where it could no longer accrete.
const DISK_TORQUE_YEARS: f64 = 1_000.0;
const DISK_TORQUE_MAX_FRAC: f64 = 0.01;

/// The draining disk hands its angular momentum to the satellite, which
/// recedes while the disk spirals in (calibrated to Salmon & Canup 2012).
pub(super) fn disk_satellite_torque(b: &mut Bodies, dt: f64) {
    #[cfg(test)]
    if pass_off(2) {
        return;
    }
    if !disk_drag_enabled() || !(dt > 0.0) || !(b.time < b.disk_gas_until) {
        return;
    }
    let n = b.len();
    if n < 3 || !b.parent_cache_valid {
        return;
    }
    let Some(sat) = (0..n)
        .find(|&i| !b.dead[i] && b.name[i].as_deref() == Some("Moon") && b.origin[i].is_rubble())
    else {
        return;
    };
    let Some(host) = b.parent_cache.get(sat).copied().flatten() else {
        return;
    };
    if host >= n || b.dead[host] || !is_disk_host(b, host) {
        return;
    }
    let (sx, sy, sz) = (
        b.x[sat] - b.x[host],
        b.y[sat] - b.y[host],
        b.z[sat] - b.z[host],
    );
    let rs = (sx * sx + sy * sy + sz * sz).sqrt();
    if !(rs > 0.0) {
        return;
    }
    let mut l_disk = 0.0;
    let mut members: Vec<usize> = Vec::new();
    for i in 0..n {
        if i == sat || b.dead[i] || !b.origin[i].is_rubble() {
            continue;
        }
        if b.parent_cache.get(i).copied().flatten() != Some(host) {
            continue;
        }
        let (dx, dy, dz) = (b.x[i] - b.x[host], b.y[i] - b.y[host], b.z[i] - b.z[host]);
        let (dvx, dvy, dvz) = (
            b.vx[i] - b.vx[host],
            b.vy[i] - b.vy[host],
            b.vz[i] - b.vz[host],
        );
        let hx = dy * dvz - dz * dvy;
        let hy = dz * dvx - dx * dvz;
        let hz = dx * dvy - dy * dvx;
        l_disk += b.m[i] * hx.hypot(hy).hypot(hz);
        members.push(i);
    }
    if members.is_empty() || !(l_disk > 0.0) {
        return;
    }
    let (dvx, dvy, dvz) = (
        b.vx[sat] - b.vx[host],
        b.vy[sat] - b.vy[host],
        b.vz[sat] - b.vz[host],
    );
    let hx = sy * dvz - sz * dvy;
    let hy = sz * dvx - sx * dvz;
    let hz = sx * dvy - sy * dvx;
    if !(hx.hypot(hy).hypot(hz) > 0.0) {
        return;
    }
    let years = SECONDS_PER_GYR / 1e9;
    let per_step =
        (dt / (DISK_TORQUE_YEARS * years / time_unit_s())).clamp(0.0, DISK_TORQUE_MAX_FRAC);
    let dl = l_disk * per_step;
    if !(dl > 0.0) {
        return;
    }
    // The torque only edits velocities, so its dissipation can be booked
    // directly in the source-mass convention instead of opening the O(n²)
    // ledger for a handful of members.
    let ke0 = kinetic_of(b, sat)
        + kinetic_of(b, host)
        + members.iter().map(|&i| kinetic_of(b, i)).sum::<f64>();
    let keep = 1.0 - dl / l_disk;
    // Total linear impulse applied to the satellite and the disk members. The
    // torque is internal to the planet-disk-satellite system, so the host has
    // to take the opposite impulse (the module's conservation contract).
    let (mut ipx, mut ipy, mut ipz) = (0.0, 0.0, 0.0);
    for &i in &members {
        let (dx, dy, dz) = (b.x[i] - b.x[host], b.y[i] - b.y[host], b.z[i] - b.z[host]);
        let rr = (dx * dx + dy * dy + dz * dz).sqrt();
        if !(rr > 0.0) {
            continue;
        }
        let (dvx, dvy, dvz) = (
            b.vx[i] - b.vx[host],
            b.vy[i] - b.vy[host],
            b.vz[i] - b.vz[host],
        );
        let hx = dy * dvz - dz * dvy;
        let hy = dz * dvx - dx * dvz;
        let hz = dx * dvy - dy * dvx;
        let hn = hx.hypot(hy).hypot(hz);
        if !(hn > 0.0) {
            continue;
        }
        let (rx, ry, rz) = (dx / rr, dy / rr, dz / rr);
        let (cx, cy, cz) = (
            (hy * rz - hz * ry) / hn,
            (hz * rx - hx * rz) / hn,
            (hx * ry - hy * rx) / hn,
        );
        let vt = dvx * cx + dvy * cy + dvz * cz;
        let dvt = vt * (keep - 1.0);
        let (ax, ay, az) = (dvt * cx, dvt * cy, dvt * cz);
        b.vx[i] += ax;
        b.vy[i] += ay;
        b.vz[i] += az;
        ipx += b.m[i] * ax;
        ipy += b.m[i] * ay;
        ipz += b.m[i] * az;
    }
    let sn = hx.hypot(hy).hypot(hz);
    let (rx, ry, rz) = (sx / rs, sy / rs, sz / rs);
    let (cx, cy, cz) = (
        (hy * rz - hz * ry) / sn,
        (hz * rx - hx * rz) / sn,
        (hx * ry - hy * rx) / sn,
    );
    let dvt = dl / (b.m[sat] * rs);
    let (ax, ay, az) = (dvt * cx, dvt * cy, dvt * cz);
    b.vx[sat] += ax;
    b.vy[sat] += ay;
    b.vz[sat] += az;
    ipx += b.m[sat] * ax;
    ipy += b.m[sat] * ay;
    ipz += b.m[sat] * az;
    let mh = b.m[host].max(1e-30);
    b.vx[host] -= ipx / mh;
    b.vy[host] -= ipy / mh;
    b.vz[host] -= ipz / mh;
    if b.e_pre.is_none() {
        let ke1 = kinetic_of(b, sat)
            + kinetic_of(b, host)
            + members.iter().map(|&i| kinetic_of(b, i)).sum::<f64>();
        b.stats.energy_offset += ke1 - ke0;
    }
}

/// Keep the live (non-staged) Moon outside the circumplanetary disk's inner
/// edge and in synchronous rotation while the gas lasts.
///
/// The live impact names its nucleus inside the resolved disk, but a later
/// merger can drop the assembled Moon inside the disk's inner edge (measured:
/// 3.9 → 1.9 R⊕), where the disk can no longer feed it and the parent's tide on
/// a sub-synchronous body drags it further in. The staged path handles both
/// with its `moon_r0` restore and `set_synchronous_spin`; this is the
/// live-path equivalent. It is sub-grid and only runs while the circumplanetary
/// gas exists.
pub(super) fn live_moon_guard(b: &mut Bodies) {
    if !disk_drag_enabled()
        || b.moon_seed.is_some()
        || b.origin.contains(&BodyOrigin::MoonEmbryo)
        || !(b.time < b.disk_gas_until)
    {
        return;
    }
    let Some(moon) = (0..b.len())
        .find(|&i| !b.dead[i] && b.name[i].as_deref() == Some("Moon") && b.origin[i].is_rubble())
    else {
        return;
    };
    let Some(host) = b.parent_cache.get(moon).copied().flatten() else {
        return;
    };
    if host >= b.len() || b.dead[host] || !is_planet_kind(b.kind[host]) {
        return;
    }
    let o = orbit_info(b, moon, host);
    if !o.bound || !o.semi_major.is_finite() || o.semi_major <= 0.0 {
        return;
    }
    let target = super::scenarios::MOON_DISK_R_MIN_RE * R_EARTH_GM;
    if o.semi_major < target {
        // The disk's inner edge — just outside the fluid Roche limit — is the
        // floor the gas drag and the disk torque deliver the Moon to. Re-place
        // it there rather than let a merger's momentum leave it inside, where
        // the disk cannot feed it and the tide taps it in.
        mark_energy(b);
        let moved = super::tides::circularise_about(b, host, moon, Some(target));
        settle_energy(b);
        if moved {
            // Count every re-placement. The first version of this counter sat
            // inside the event-log condition below and reported zero while the
            // guard was in fact holding the Moon at the edge.
            b.stats.moon_guard_moves += 1;
        }
        if moved && o.dist < 0.99 * target {
            let (x, y) = (b.x[host], b.y[host]);
            b.log(
                EventKind::Evolve,
                format!(
                    "Moon re-placed at the disk's inner edge ({:.1} R_E)",
                    target / R_EARTH_GM
                ),
                x,
                y,
            );
        }
    } else if b.spin_mag(moon) < 0.9 * super::tides::corotation_spin(b, host, moon, o.semi_major) {
        // A merger leaves the Moon spinning; a body assembled in the disk is
        // synchronous. A sub-synchronous Moon is dragged inward by the parent's
        // tide, so lock it while the gas is still present.
        super::tides::set_synchronous_spin(b, moon, host);
    }
}

/// Drag every rubble body inside a planet's Hill sphere toward the circular
/// velocity about its host.
///
/// Rubble (`ImpactDebris`, `TidalDebris`, `MoonEmbryo`, …) bound to a planet is
/// what a circumplanetary disk is made of; an ordinary spawned moon, a belt
/// body or interplanetary debris is left alone.
pub(super) fn disk_drag(b: &mut Bodies, dt: f64) {
    #[cfg(test)]
    if pass_off(1) {
        return;
    }
    if !disk_drag_enabled() || !(dt > 0.0) {
        return;
    }
    let n = b.len();
    if n < 2 || !b.parent_cache_valid {
        return;
    }
    for i in 0..n {
        if b.dead[i] || !is_planet_kind(b.kind[i]) || !b.origin[i].is_rubble() {
            continue;
        }
        let Some(h) = b.parent_cache.get(i).copied().flatten() else {
            continue;
        };
        if h >= n || b.dead[h] || !is_disk_host(b, h) {
            continue;
        }
        let (dx, dy, dz) = (b.x[i] - b.x[h], b.y[i] - b.y[h], b.z[i] - b.z[h]);
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        let rp = b.r[h];
        if !(r > 0.0) || r < DRAG_R_MIN_RE * rp || r > DRAG_R_MAX_RE * rp {
            continue;
        }
        let (dvx, dvy, dvz) = (b.vx[i] - b.vx[h], b.vy[i] - b.vy[h], b.vz[i] - b.vz[h]);
        let v2 = dvx * dvx + dvy * dvy + dvz * dvz;
        if !(v2 > 0.0) {
            continue;
        }
        // Only a body bound to its host is in that host's disk. The parent
        // cache is rebuilt every 100 steps, so between rebuilds it can still
        // name a host that a body has already left; dragging such a body
        // toward a circular orbit about that host is a strong unphysical
        // impulse on both.
        if !(0.5 * v2 < G * (b.m[h] + b.m[i]) / r) {
            continue;
        }
        // Prograde circular direction in the body's own orbital plane:
        // ĥ = r̂ × v̂, then v̂_circ = ĥ × r̂.
        let (hx, hy, hz) = (
            dy * dvz - dz * dvy,
            dz * dvx - dx * dvz,
            dx * dvy - dy * dvx,
        );
        let hn = (hx * hx + hy * hy + hz * hz).sqrt();
        if !(hn > 0.0) {
            continue;
        }
        let (uhx, uhy, uhz) = (hx / hn, hy / hn, hz / hn);
        let (rx, ry, rz) = (dx / r, dy / r, dz / r);
        let (cx, cy, cz) = (
            uhy * rz - uhz * ry,
            uhz * rx - uhx * rz,
            uhx * ry - uhy * rx,
        );
        let cn = (cx * cx + cy * cy + cz * cz).sqrt();
        if !(cn > 0.0) {
            continue;
        }
        // Damp the radial and out-of-plane epicyclic motion and keep the
        // azimuthal speed: that is the drag a solid feels in a gas disk, and it
        // leaves the angular momentum untouched, so the orbit circularises
        // without being pushed outward (`DRAG_ETA` adds the headwind that makes
        // the gas sub-Keplerian and taps the disk inward).
        let vk = (G * (b.m[h] + b.m[i]) / r).sqrt();
        let vaz = dvx * cx / cn + dvy * cy / cn + dvz * cz / cn;
        // The assembled Moon is exempt from the headwind; disk rubble feels it
        // and drifts inward, which lets the outer disk reach the embryo. Both
        // Moon paths must be exempt: the staged path names a `MoonEmbryo`, while
        // the live impact names the largest disk fragment (an `ImpactDebris`)
        // "Moon" and the pebble pass re-designates the winner. Missing the
        // live-path name gave the assembled Moon the rubble headwind, tapping it
        // inward while the disk drained.
        let is_moon = b.name[i].as_deref() == Some("Moon") && b.origin[i].is_rubble();
        let eta =
            if b.origin[i] == BodyOrigin::MoonEmbryo || is_moon || !(b.time < b.disk_gas_until) {
                DRAG_ETA
            } else {
                DRAG_ETA_RUBBLE
            };
        let vaz_target = vaz - eta * vk;
        let (ex, ey, ez) = (
            dvx - vaz * cx / cn,
            dvy - vaz * cy / cn,
            dvz - vaz * cz / cn,
        );
        // Exact exponential decay of the offset from the gas velocity. The
        // gas-phase rubble is dragged as clumps of at least `MOON_CLUMP_MASS`;
        // using the sub-clump tracer radius would give finer resolutions a
        // stronger drag (τ ∝ r) and change the disk's migration. At the
        // production fragment mass the two radii are equal.
        let drag_r = if b.moon_seed.is_some() {
            b.r[i]
        } else {
            b.r[i].max(super::moon_clump_radius())
        };
        let tau = (DRAG_TAU_STEPS * DT * (drag_r / DRAG_REF_R)).max(1e-9);
        let f = (-dt / tau).exp();
        let daz = (vaz_target - vaz) * (1.0 - f);
        let mut kx = ex * (f - 1.0) + daz * cx / cn;
        let mut ky = ey * (f - 1.0) + daz * cy / cn;
        let mut kz = ez * (f - 1.0) + daz * cz / cn;
        let dv = (kx * kx + ky * ky + kz * kz).sqrt();
        let v = v2.sqrt();
        if dv > DRAG_MAX_FRAC * v {
            let s = DRAG_MAX_FRAC * v / dv;
            kx *= s;
            ky *= s;
            kz *= s;
        }
        // The energy this removes is dissipation, not integrator drift. Book
        // the pair's kinetic-energy change directly (source masses, the same
        // convention as `total_energy`) instead of opening the O(n²) ledger
        // that `mark_energy`/`settle_energy` would compute twice per step.
        let ke0 = kinetic_of(b, i) + kinetic_of(b, h);
        b.vx[i] += kx;
        b.vy[i] += ky;
        b.vz[i] += kz;
        // The gas is massless here, so the host carries the opposite impulse.
        let ratio = b.m[i] / b.m[h];
        b.vx[h] -= kx * ratio;
        b.vy[h] -= ky * ratio;
        b.vz[h] -= kz * ratio;
        if b.e_pre.is_none() {
            b.stats.energy_offset += kinetic_of(b, i) + kinetic_of(b, h) - ke0;
        }
    }
}

/// A body that can carry a circumplanetary gas disk: a planet-class body that
/// is not itself rubble. Disk clumps are created as `BodyKind::Planet`, and
/// the parent cache names one as the host of anything that passes close to
/// it; a clump has no gas disk, and treating it as one let the drag
/// circularise a passing clump about the Moon, whose reaction kick drained
/// the Moon's orbit (5–25 % per encounter).
#[inline]
pub(super) fn is_disk_host(b: &Bodies, h: usize) -> bool {
    is_planet_kind(b.kind[h]) && !b.origin[h].is_rubble()
}

/// Planet-class test, kept local so this module does not depend on the
/// collision model's own predicate.
#[inline]
pub(super) fn is_planet_kind(k: BodyKind) -> bool {
    matches!(k, BodyKind::Planet | BodyKind::DwarfPlanet)
}
