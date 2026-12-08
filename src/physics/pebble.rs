//! Pebble accretion onto the Moon from a circumplanetary disk.
//!
//! `Mdot = 2 R_acc Sigma v_rel`, `R_acc = R_H (St/0.1)^(1/3)`,
//! `v_rel = 2 St eta v_k / (1 + St^2)`. The tracers are the pebble reservoir.

use super::*;

/// Stokes number of the disk pebbles. The old `3e-4` was a decimal slip: it
/// left the relative drift ~1e-6 and the rate ~700× short. At `0.04` the natural
/// path's Moon grows ~1 % over 5 000 steps; the 10-year gas lifetime then ends
/// with the sub-grid completion, which supplies the lunar end state.
const PEBBLE_STOKES: f64 = 0.04;
const PEBBLE_ETA: f64 = 1e-4;
const PEBBLE_FEED_HILL: f64 = 3.0;
const PEBBLE_TRACER_FLOOR: f64 = 1e-7;

pub(super) fn pebble_accretion(b: &mut Bodies, dt: f64) {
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
        // The circumplanetary gas has ended. Finish the live impact path with
        // the staged sub-grid completion, exactly once: top the named Moon up
        // to 1 lunar from the bound leftovers, merge the rest into the host,
        // and circularise. A positive `disk_gas_until` marks a disk that was
        // alive; 0.0 marks the completion done (and stays finite for saves).
        if b.disk_gas_until > 0.0 {
            b.disk_gas_until = 0.0;
            super::scenarios::finish_natural_moon(b);
        }
        return;
    }
    let n = b.len();
    if n < 3 || !b.parent_cache_valid {
        return;
    }
    let Some(sat) = (0..n)
        .find(|&i| !b.dead[i] && b.name[i].as_deref() == Some("Moon") && b.origin[i].is_rubble())
    else {
        // Re-designate the largest bound disk oligarch as the Moon (display
        // convention): the named nucleus may have been absorbed by Earth or a
        // heavier fragment, and the scenario should follow the winner.
        let mut best: Option<(f64, usize)> = None;
        for i in 0..n {
            if b.dead[i] || !b.origin[i].is_rubble() {
                continue;
            }
            let Some(host) = b.parent_cache.get(i).copied().flatten() else {
                continue;
            };
            if host >= n || !orbit_info(b, i, host).bound {
                continue;
            }
            if best.is_none_or(|(m, _)| b.m[i] > m) {
                best = Some((b.m[i], i));
            }
        }
        if let Some((_, i)) = best {
            b.name[i] = Some("Moon".to_string());
        }
        return;
    };
    let Some(host) = b.parent_cache.get(sat).copied().flatten() else {
        return;
    };
    if host >= n || b.dead[host] || !is_planet_kind(b.kind[host]) {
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
    let v_rel = 2.0 * PEBBLE_STOKES * PEBBLE_ETA * vk / (1.0 + PEBBLE_STOKES * PEBBLE_STOKES);
    if !(v_rel > 0.0) {
        return;
    }
    let r_acc = r_hill * (PEBBLE_STOKES / 0.1).cbrt();
    let m_iso = (4.0 * std::f64::consts::PI * sigma * rs * rs).powf(1.5) / (3.0 * m_host).sqrt();
    if m_sat >= m_iso {
        // The resolved oligarch has reached its isolation mass; the rest of
        // the assembly is sub-grid. Complete after the disk has had its
        // accretion window (the disk stays visible and evolves), and **while**
        // the bound disk still exists: waiting for the physical gas end (tens
        // of years) drains the leftovers, leaving only the pebble Moon
        // (measured 0.28 lunar at 20 yr; the completion at ~2.3 yr has ~0.7
        // lunar to add). `disk_gas_until = 0` is the "completion done" marker.
        let complete_at = b
            .last_impact
            .as_ref()
            .map(|r| r.time + super::DISK_ACCRETION_WINDOW)
            .unwrap_or(b.time);
        if b.time >= complete_at {
            b.disk_gas_until = 0.0;
            super::scenarios::finish_natural_moon(b);
        }
        return;
    }
    let dm = (2.0 * r_acc * sigma * v_rel * dt).min(0.5 * m_zone);
    if !(dm > 0.0) {
        return;
    }
    mark_energy(b);
    let (mut px, mut py, mut pz, mut gained) = (0.0, 0.0, 0.0, 0.0);
    for &i in &members {
        let take = dm * (b.m[i] / m_zone);
        if !(take > 0.0) {
            continue;
        }
        gained += take;
        px += take * b.vx[i];
        py += take * b.vy[i];
        pz += take * b.vz[i];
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
    b.x[sat] = (m_sat * b.x[sat] + px) / total;
    b.y[sat] = (m_sat * b.y[sat] + py) / total;
    b.z[sat] = (m_sat * b.z[sat] + pz) / total;
    b._px[sat] = b.x[sat];
    b._py[sat] = b.y[sat];
    b._pz[sat] = b.z[sat];
    b.vx[sat] = (m_sat * b.vx[sat] + px) / total;
    b.vy[sat] = (m_sat * b.vy[sat] + py) / total;
    b.vz[sat] = (m_sat * b.vz[sat] + pz) / total;
    b.set_mass(sat, total);
    b.m_init[sat] = total;
    if b.any_dead() {
        b.compact();
    }
}
