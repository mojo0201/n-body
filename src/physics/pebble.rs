//! Pebble accretion onto the Moon from a circumplanetary disk.
//!
//! `Mdot = 2 R_acc Sigma v_rel`, `R_acc = R_H (St/0.1)^(1/3)`,
//! `v_rel = 2 St eta v_k / (1 + St^2)`. The tracers are the pebble reservoir.
//!
//! This is the unresolved-solids channel of the natural Moon formation path:
//! it grows the dominant bound clump while the gas lives, alongside the
//! resolved disk's own gas-phase coagulation (`debris::coalesce_debris` and
//! the gas-sticking rubble branch in `collisions::collide`). Neither channel
//! triggers a completion; the Moon's final mass and orbit are outcomes.

use super::*;

/// Stokes number of the disk pebbles. The old `3e-4` was a decimal slip: it
/// left the relative drift ~1e-6 and the rate ~700× short. At `0.04` the natural
/// path's Moon grows ~1 % over 5 000 steps; the 10-year gas lifetime then ends
/// with the sub-grid completion, which supplies the lunar end state.
const PEBBLE_STOKES: f64 = 0.04;

/// Test-only override for [`PEBBLE_STOKES`] (0 = default). The Moon
/// calibration harness sweeps it through `tests::shared::PebbleStokes`.
pub(crate) static PEBBLE_STOKES_OVERRIDE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Pebble Stokes number, honouring the test-only override.
#[inline]
pub(crate) fn pebble_stokes() -> f64 {
    let bits = PEBBLE_STOKES_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    if bits == 0 {
        PEBBLE_STOKES
    } else {
        f64::from_bits(bits)
    }
}
const PEBBLE_ETA: f64 = 1e-4;
const PEBBLE_FEED_HILL: f64 = 3.0;
const PEBBLE_TRACER_FLOOR: f64 = 1e-7;

pub(super) fn pebble_accretion(b: &mut Bodies, dt: f64) {
    #[cfg(test)]
    if super::disk_drag::pass_off(4) {
        return;
    }
    if !disk_drag_enabled() || !(dt > 0.0) {
        return;
    }
    // The staged path has its own completion. The live impact path is the one
    // pebble accretion exists for; a staged world can also contain the live
    // impact's old named fragment, which must not be grown here.
    if b.origin.contains(&BodyOrigin::MoonEmbryo) {
        return;
    }
    if !(b.time < b.disk_gas_until) {
        // The circumplanetary gas has ended. The disk's solids are on their
        // own now: whatever the natural coagulation and the disk's own drag
        // delivered is the outcome. There is no scripted top-up or forced
        // circularisation — the Moon's mass and orbit are results of the
        // resolved disk, not inputs.
        return;
    }
    let n = b.len();
    if n < 3 || !b.parent_cache_valid {
        return;
    }
    // Follow the winner: the Moon is the largest bound rubble satellite of a
    // planet. The impact-time name is only a starting designation; if another
    // clump has clearly overtaken it (or the named body is gone or unbound),
    // the name moves so the pebble pass, the disk torque and the drag
    // exemption all track the body that is actually assembling.
    let named = (0..n)
        .find(|&i| !b.dead[i] && b.name[i].as_deref() == Some("Moon") && b.origin[i].is_rubble());
    let mut best: Option<(f64, usize)> = None;
    let mut named_in_set = false;
    for i in 0..n {
        if b.dead[i] || !b.origin[i].is_rubble() {
            continue;
        }
        let Some(host) = b.parent_cache.get(i).copied().flatten() else {
            continue;
        };
        if host >= n || !is_disk_host(b, host) {
            continue;
        }
        // Only disk-like orbits can be the Moon's nucleus. The impact also
        // leaves bound *ejecta* (high-e fragments out to tens of R⊕) with the
        // same `ImpactDebris` origin; they are escaping debris, not part of the
        // circumplanetary disk, and must not be grown into a Moon.
        let o = orbit_info(b, i, host);
        if !o.bound
            || o.ecc > MOON_DISK_MAX_ECC
            || o.semi_major > MOON_DISK_MAX_A_RE * R_EARTH_GM
            || o.semi_major < MOON_DISK_MIN_A_RE * R_EARTH_GM
        {
            continue;
        }
        if Some(i) == named {
            named_in_set = true;
        }
        if best.is_none_or(|(m, _)| b.m[i] > m) {
            best = Some((b.m[i], i));
        }
    }
    let Some((best_m, best_i)) = best else {
        return;
    };
    let sat = match named {
        Some(i) if named_in_set && b.m[i] * 1.1 >= best_m => i,
        _ => {
            if let Some(i) = named {
                b.name[i] = None;
            }
            b.name[best_i] = Some("Moon".to_string());
            best_i
        }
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
    let (m_host, m_sat) = (b.m[host], b.m[sat]);
    let r_hill = (m_sat / (3.0 * m_host)).cbrt() * rs;
    if !(r_hill > 0.0) {
        return;
    }
    let width = 2.0 * PEBBLE_FEED_HILL * r_hill;
    let mut members: Vec<usize> = Vec::new();
    let mut m_zone = 0.0;
    for i in 0..n {
        if i == sat || b.dead[i] || !b.origin[i].is_rubble() {
            continue;
        }
        if b.parent_cache.get(i).copied().flatten() != Some(host) {
            continue;
        }
        let (dx, dy, dz) = (b.x[i] - b.x[host], b.y[i] - b.y[host], b.z[i] - b.z[host]);
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        if r <= 0.0 || (r - rs).abs() > width {
            continue;
        }
        m_zone += b.m[i];
        members.push(i);
    }
    if members.is_empty() || !(m_zone > 0.0) {
        return;
    }
    let sigma = m_zone / (std::f64::consts::TAU * rs * width);
    let vk = (G * m_host / rs).sqrt();
    let st = pebble_stokes();
    let v_rel = 2.0 * st * PEBBLE_ETA * vk / (1.0 + st * st);
    if !(v_rel > 0.0) {
        return;
    }
    let r_acc = r_hill * (st / 0.1).cbrt();
    // Isolation scale for a satellite in a circumplanetary disk: the mass of
    // its own 3-Hill-radius feeding annulus, `2π r · 2·(3 r_H) · Σ`. This
    // grows with the satellite (unlike a planetary-disk isolation mass, which
    // is evaluated once at the target's orbit), and it is what lets a lunar
    // Moon assemble from a ~2 M_Moon disk instead of stalling near half a
    // lunar.
    let m_iso = 12.0 * std::f64::consts::PI * sigma * rs * rs * (m_sat / (3.0 * m_host)).cbrt();
    if m_sat >= m_iso {
        // The resolved oligarch has reached its isolation mass: the remaining
        // reservoir is no longer reachable by this body's feeding zone. No
        // completion runs; the bound leftovers either join the Moon through
        // the disk's own coagulation or stay as (real) minor debris.
        return;
    }
    let dm = (2.0 * r_acc * sigma * v_rel * dt).min(0.5 * m_zone);
    if !(dm > 0.0) {
        return;
    }
    let ke0 = kinetic_of(b, sat)
        + kinetic_of(b, host)
        + members.iter().map(|&i| kinetic_of(b, i)).sum::<f64>();
    // Momentum and position sums of the accreted material. The feeding zone is
    // an annulus around the host, so the material is drawn from all azimuths:
    // its mean velocity and position are close to the host's, not the
    // satellite's. A pebble that reaches the satellite is co-moving with it,
    // so the satellite keeps its own position and velocity, and the host takes
    // the difference (Σ take·v − gained·v_sat, and the matching centre-of-mass
    // offset), which conserves linear momentum and the centre of mass exactly.
    // Averaging the annulus into the satellite instead pulled it toward the
    // host and slowed it on every step: ~5 % of its orbit per 1 % of mass
    // gained, which dragged a growing Moon from 4.8 to 2.0 R⊕ in 60 years.
    let (mut px, mut py, mut pz, mut gained) = (0.0, 0.0, 0.0, 0.0);
    let (mut cx, mut cy, mut cz) = (0.0, 0.0, 0.0);
    for &i in &members {
        let take = dm * (b.m[i] / m_zone);
        if !(take > 0.0) {
            continue;
        }
        gained += take;
        px += take * b.vx[i];
        py += take * b.vy[i];
        pz += take * b.vz[i];
        cx += take * b.x[i];
        cy += take * b.y[i];
        cz += take * b.z[i];
        let left = b.m[i] - take;
        b.set_mass(i, left);
        if left < PEBBLE_TRACER_FLOOR {
            b.dead[i] = true;
        }
    }
    if !(gained > 0.0) {
        return;
    }
    let total = m_sat + gained;
    let mh = b.m[host];
    b.vx[host] += (px - gained * b.vx[sat]) / mh;
    b.vy[host] += (py - gained * b.vy[sat]) / mh;
    b.vz[host] += (pz - gained * b.vz[sat]) / mh;
    b.x[host] += (cx - gained * b.x[sat]) / mh;
    b.y[host] += (cy - gained * b.y[sat]) / mh;
    b.z[host] += (cz - gained * b.z[sat]) / mh;
    b._px[host] = b.x[host];
    b._py[host] = b.y[host];
    b._pz[host] = b.z[host];
    b.set_mass(sat, total);
    b.m_init[sat] = total;
    // Book the event's kinetic-energy change in the source-mass convention.
    // The potential-energy change is O(δm·Φ): δm is ~1e-4 of the satellite per
    // step and Φ is the host's potential, far below the drift diagnostic's
    // resolution. The old path opened the exact O(n²) ledger every step.
    if b.e_pre.is_none() {
        let ke1 = kinetic_of(b, sat)
            + kinetic_of(b, host)
            + members
                .iter()
                .filter(|&&i| !b.dead[i])
                .map(|&i| kinetic_of(b, i))
                .sum::<f64>();
        b.stats.energy_offset += ke1 - ke0;
    }
    if b.any_dead() {
        b.compact();
    }
}
