//! Spawn: an orbit-averaged formation-history pass for old giant hosts.
//!
//! Old systems have no gas left (`disk_level` is zero at their age), so the
//! live early-evolution pass never runs on them. Their giants would keep the
//! radius they formed at, which is wrong: RV surveys find a large population
//! of warm and cold giants that migrated inward before the disk dispersed.
//! This pass shrinks each giant's orbit by `MIGRATION_HISTORY_TIME / τ_a`
//! (clamped to 10–30 %), using the same migration-time law as the live disk.
//! It scales the whole relative state (`r → f·r`, `v → v/√f`), so eccentricity
//! and orbital phase are preserved exactly — an orbit-averaged torque, not a
//! fixed-phase kick — and keeps the result only if the giant ordering and
//! spacing stay stable.
//!
//! It is an end-state proxy, not a formation simulation: no in-situ growth, no
//! gas capture, no N-body integration. Its draws are private, keyed on the
//! frame, so no main-spawn stream moves.

use super::*;

/// Run the history pass for one frame if it is old enough and wins its gate.
pub(in crate::physics) fn migrate_giant_history(
    b: &mut Bodies,
    placed: &mut [(usize, f64, f64)],
    age_gyr: f64,
    rng: &mut XorShift,
) {
    if age_gyr <= EARLY_MAX_AGE_GYR || rng.next_f64() >= P_MIGRATION_HISTORY {
        return;
    }
    apply_giant_migration_pass(b, placed);
}

/// Run the scattering end-state after the migration pass, if the host is old
/// enough and wins its gate. Both gates draw from the same private stream, so
/// no main-spawn draw moves.
pub(in crate::physics) fn scatter_giant_history(
    b: &mut Bodies,
    placed: &mut [(usize, f64, f64)],
    age_gyr: f64,
    rng: &mut XorShift,
) {
    if age_gyr <= EARLY_MAX_AGE_GYR || rng.next_f64() >= P_SCATTER_HISTORY {
        return;
    }
    apply_giant_scatter_pass(b, placed, rng);
}

/// The unconditional scattering pass; separated from the gate so unit tests
/// can drive it directly.
///
/// Each giant outside 0.1 AU gets a Rayleigh kick in eccentricity (added to
/// its current value, capped at 0.8) and in inclination (up to 40°, on a
/// fresh node), with the semi-major axis held. The new orbit is rebuilt about
/// the host in the frame's reference plane — the pass runs before the frame
/// is rotated onto its disc — and every moon is moved by its giant's Δ state,
/// so its relative orbit is unchanged. A layout whose orbits cross, or that
/// fails `giant_layout_is_stable`, is rolled back exactly.
pub(in crate::physics) fn apply_giant_scatter_pass(
    b: &mut Bodies,
    placed: &mut [(usize, f64, f64)],
    rng: &mut XorShift,
) {
    let mut giants: Vec<(usize, f64, f64)> = placed
        .iter()
        .filter(|&&(_, m, _)| m >= GIANT_MASS)
        .map(|&(i, m, a)| (i, m, a))
        .collect();
    if giants.is_empty() {
        return;
    }
    giants.sort_by(|a, b| a.2.total_cmp(&b.2));
    b.refresh_parent_cache();
    let mut hosts: Vec<usize> = Vec::with_capacity(giants.len());
    for &(i, _, _) in &giants {
        match b.parent_cache.get(i).copied().flatten() {
            Some(h) if h < b.len() && is_host_kind(b.kind[h]) => hosts.push(h),
            _ => return,
        }
    }
    let moons: Vec<Vec<usize>> = giants
        .iter()
        .map(|&(g, _, _)| {
            (0..b.len())
                .filter(|&i| b.parent_cache.get(i).copied().flatten() == Some(g))
                .collect()
        })
        .collect();
    let au = au_in_gm();
    let chain_a = placed
        .iter()
        .filter(|&&(_, m, _)| m < GIANT_MASS)
        .map(|&(_, _, a)| a)
        .fold(0.0f64, f64::max);
    let floor_au = giants
        .iter()
        .zip(&hosts)
        .map(|(_, &h)| 3.0 * b.r[h] / au)
        .fold(0.05f64, f64::max)
        .max(1.2 * chain_a);
    let mut shift: Vec<Option<([f64; 3], [f64; 3])>> = Vec::with_capacity(giants.len());
    let mut new_e: Vec<f64> = Vec::with_capacity(giants.len());
    for (k, &(i, _, _)) in giants.iter().enumerate() {
        let h = hosts[k];
        let o = orbit_info(b, i, h);
        let a_au = o.semi_major / au;
        // Hot Jupiters are tidally circularised; a scattering kick there would
        // undo the migration history's most robust result.
        if !o.bound || !(a_au > 0.1) {
            shift.push(None);
            new_e.push(o.ecc);
            continue;
        }
        let e = (o.ecc + sample_rayleigh(rng, 0.12)).min(0.8);
        let inc = sample_rayleigh(rng, 10f64.to_radians()).min(40f64.to_radians());
        let node = rng.next_f64() * std::f64::consts::TAU;
        let omega = rng.next_f64() * std::f64::consts::TAU;
        let mean_anom = rng.next_f64() * std::f64::consts::TAU;
        let nu = true_anomaly(solve_kepler(mean_anom, e), e);
        let (rx, ry, rz, rvx, rvy, rvz) =
            kepler_state_incl(G * (b.m[h] + b.m[i]), o.semi_major, e, nu, omega, inc, node);
        let old_p = [b.x[i], b.y[i], b.z[i]];
        let old_v = [b.vx[i], b.vy[i], b.vz[i]];
        let p = [b.x[h] + rx, b.y[h] + ry, b.z[h] + rz];
        let v = [b.vx[h] + rvx, b.vy[h] + rvy, b.vz[h] + rvz];
        (b.x[i], b.y[i], b.z[i]) = (p[0], p[1], p[2]);
        (b._px[i], b._py[i], b._pz[i]) = (p[0], p[1], p[2]);
        (b.vx[i], b.vy[i], b.vz[i]) = (v[0], v[1], v[2]);
        shift.push(Some((
            [p[0] - old_p[0], p[1] - old_p[1], p[2] - old_p[2]],
            [v[0] - old_v[0], v[1] - old_v[1], v[2] - old_v[2]],
        )));
        new_e.push(e);
    }
    // Validate: Hill-stable spacing *and* no two giant orbits crossing.
    let host_m = hosts.iter().map(|&h| b.m[h]).sum::<f64>() / hosts.len() as f64;
    let layout_ok = giant_layout_is_stable(&giants, host_m, floor_au)
        && !giants.windows(2).enumerate().any(|(k, _)| {
            let a1 = giants[k].2;
            let a2 = giants[k + 1].2;
            !(a1 * (1.0 + new_e[k]) < a2 * (1.0 - new_e[k + 1]))
        });
    if !layout_ok {
        for (k, &(i, _, _)) in giants.iter().enumerate() {
            if let Some((dp, dv)) = shift[k] {
                (b.x[i], b.y[i], b.z[i]) = (b.x[i] - dp[0], b.y[i] - dp[1], b.z[i] - dp[2]);
                (b._px[i], b._py[i], b._pz[i]) = (b.x[i], b.y[i], b.z[i]);
                (b.vx[i], b.vy[i], b.vz[i]) = (b.vx[i] - dv[0], b.vy[i] - dv[1], b.vz[i] - dv[2]);
            }
        }
        b.parent_cache_valid = false;
        return;
    }
    // Moons follow their giant rigidly; semi-major axes are unchanged, so
    // `placed` needs no update.
    for (k, &(_, _, _)) in giants.iter().enumerate() {
        if let Some((dp, dv)) = shift[k] {
            for &m in &moons[k] {
                b.x[m] += dp[0];
                b.y[m] += dp[1];
                b.z[m] += dp[2];
                b._px[m] = b.x[m];
                b._py[m] = b.y[m];
                b._pz[m] = b.z[m];
                b.vx[m] += dv[0];
                b.vy[m] += dv[1];
                b.vz[m] += dv[2];
            }
        }
    }
    b.parent_cache_valid = false;
}

/// The unconditional pass; separated from the gate so unit tests can drive it
/// directly.
pub(in crate::physics) fn apply_giant_migration_pass(
    b: &mut Bodies,
    placed: &mut [(usize, f64, f64)],
) {
    let mut giants: Vec<(usize, f64, f64)> = placed
        .iter()
        .filter(|&&(_, m, _)| m >= GIANT_MASS)
        .map(|&(i, m, a)| (i, m, a))
        .collect();
    if giants.is_empty() {
        return;
    }
    giants.sort_by(|a, b| a.2.total_cmp(&b.2));
    b.refresh_parent_cache();
    // Every giant must have a host body: the torque needs a centre.
    let mut hosts: Vec<usize> = Vec::with_capacity(giants.len());
    for &(i, _, _) in &giants {
        match b.parent_cache.get(i).copied().flatten() {
            Some(h) if h < b.len() && is_host_kind(b.kind[h]) => hosts.push(h),
            _ => return,
        }
    }
    let moons: Vec<Vec<usize>> = giants
        .iter()
        .map(|&(g, _, _)| {
            (0..b.len())
                .filter(|&i| b.parent_cache.get(i).copied().flatten() == Some(g))
                .collect()
        })
        .collect();
    let au = au_in_gm();
    // Nothing may migrate inside the outer chain planet or the host's floor.
    let chain_a = placed
        .iter()
        .filter(|&&(_, m, _)| m < GIANT_MASS)
        .map(|&(_, _, a)| a)
        .fold(0.0f64, f64::max);
    let floor_au = giants
        .iter()
        .zip(&hosts)
        .map(|(_, &h)| 3.0 * b.r[h] / au)
        .fold(0.05f64, f64::max)
        .max(1.2 * chain_a);
    // Shrink each giant's orbit by the disk migration time, capping the
    // fractional change at 10–30 %. Scaling the whole relative state
    // (r → f·r, v → v/√f) maps the orbit to a smaller semi-major axis with the
    // same eccentricity and orbital phase: an orbit-averaged torque, not a
    // fixed-phase kick. Moons follow their giant rigidly.
    let mut shift: Vec<Option<([f64; 3], [f64; 3])>> = Vec::with_capacity(giants.len());
    for (k, &(i, m, a)) in giants.iter().enumerate() {
        let h = hosts[k];
        let tau = migration_timescale(m, a.max(1e-3));
        if !(tau.is_finite() && tau > 0.0) {
            shift.push(None);
            continue;
        }
        let f = 1.0 - (MIGRATION_HISTORY_TIME / tau).clamp(0.10, 0.30);
        let rf = f.sqrt();
        let old_p = [b.x[i], b.y[i], b.z[i]];
        let old_v = [b.vx[i], b.vy[i], b.vz[i]];
        let p = [
            b.x[h] + (b.x[i] - b.x[h]) * f,
            b.y[h] + (b.y[i] - b.y[h]) * f,
            b.z[h] + (b.z[i] - b.z[h]) * f,
        ];
        let v = [
            b.vx[h] + (b.vx[i] - b.vx[h]) / rf,
            b.vy[h] + (b.vy[i] - b.vy[h]) / rf,
            b.vz[h] + (b.vz[i] - b.vz[h]) / rf,
        ];
        (b.x[i], b.y[i], b.z[i]) = (p[0], p[1], p[2]);
        (b._px[i], b._py[i], b._pz[i]) = (p[0], p[1], p[2]);
        (b.vx[i], b.vy[i], b.vz[i]) = (v[0], v[1], v[2]);
        shift.push(Some((
            [p[0] - old_p[0], p[1] - old_p[1], p[2] - old_p[2]],
            [v[0] - old_v[0], v[1] - old_v[1], v[2] - old_v[2]],
        )));
    }
    // Validate the end state before committing to it.
    let new: Vec<(usize, f64, f64)> = giants
        .iter()
        .zip(&hosts)
        .map(|(&(i, m, _), &h)| {
            let o = orbit_info(b, i, h);
            let a = if o.bound { o.semi_major / au } else { f64::NAN };
            (i, m, a)
        })
        .collect();
    let host_m = hosts.iter().map(|&h| b.m[h]).sum::<f64>() / hosts.len() as f64;
    if !giant_layout_is_stable(&new, host_m, floor_au) {
        for (k, &(i, _, _)) in giants.iter().enumerate() {
            if let Some((dp, dv)) = shift[k] {
                (b.x[i], b.y[i], b.z[i]) = (b.x[i] - dp[0], b.y[i] - dp[1], b.z[i] - dp[2]);
                (b._px[i], b._py[i], b._pz[i]) = (b.x[i], b.y[i], b.z[i]);
                (b.vx[i], b.vy[i], b.vz[i]) = (b.vx[i] - dv[0], b.vy[i] - dv[1], b.vz[i] - dv[2]);
            }
        }
        b.parent_cache_valid = false;
        return;
    }
    // Moons keep their offset and relative velocity from the giant.
    for (k, &(g, _, _)) in giants.iter().enumerate() {
        if let Some((dp, dv)) = shift[k] {
            for &m in &moons[k] {
                b.x[m] += dp[0];
                b.y[m] += dp[1];
                b.z[m] += dp[2];
                b._px[m] = b.x[m];
                b._py[m] = b.y[m];
                b._pz[m] = b.z[m];
                b.vx[m] += dv[0];
                b.vy[m] += dv[1];
                b.vz[m] += dv[2];
            }
        }
        if let Some(e) = placed.iter_mut().find(|e| e.0 == g) {
            e.2 = new[k].2;
        }
    }
    b.parent_cache_valid = false;
}

/// Whether a migrated giant layout is safe to keep: ascending semi-major axes,
/// every orbit outside `floor_au`, and every adjacent pair at least five mutual
/// Hill radii apart. `giants` is `(index, mass, a_au)` in pre-pass order.
pub(in crate::physics) fn giant_layout_is_stable(
    giants: &[(usize, f64, f64)],
    m_host: f64,
    floor_au: f64,
) -> bool {
    if !(m_host > 0.0) {
        return false;
    }
    for &(_, _, a) in giants {
        if !(a.is_finite() && a > floor_au) {
            return false;
        }
    }
    for w in giants.windows(2) {
        let (_, m1, a1) = w[0];
        let (_, m2, a2) = w[1];
        if !(a2 > a1) {
            return false;
        }
        let rh = 0.5 * (a1 + a2) * ((m1 + m2) / (3.0 * m_host)).cbrt();
        if !(a2 - a1 >= 5.0 * rh) {
            return false;
        }
    }
    true
}
