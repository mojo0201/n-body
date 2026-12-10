//! Collision detection and the impact model.
//!
//! Detection is a broad phase (uniform hash grid for larger populations,
//! plain pair loop for small ones) followed by a swept-sphere narrow phase,
//! so a fast pair cannot tunnel through each other within one `DT = 1/480`
//! step. Resolution routes every detected pair through `collide`, which
//! chooses merge / elastic bounce / hit-and-run / catastrophic fragmentation
//! from the dimensionless impact parameter `b` and the relative speed in
//! units of escape speed.

use super::*;

/// Below this many "hot" bodies the hash grid's fixed cost (bucket table,
/// counting sort, neighbour probe) exceeds a plain O(n²) pair scan, so
/// `find_collisions_hot` falls back to the loop.
pub(super) const HOT_GRID_MIN: usize = 24;

/// Impact parameter of the pair `(i, j)`: the perpendicular distance from
/// body `i` to the relative-velocity line through body `j`. Normalised by
/// the contact radius it becomes the dimensionless `b` in `[0, 1]` used to
/// distinguish head-on (`b → 0`) from grazing (`b → 1`) encounters.
///
/// Returns `0.0` for a stationary pair so a degenerate contact is treated
/// as head-on rather than NaN.
pub(super) fn impact_offset(b: &Bodies, i: usize, j: usize) -> f64 {
    let dx = b.x[j] - b.x[i];
    let dy = b.y[j] - b.y[i];
    let dz = b.z[j] - b.z[i];
    let vx = b.vx[j] - b.vx[i];
    let vy = b.vy[j] - b.vy[i];
    let vz = b.vz[j] - b.vz[i];
    let v = (vx * vx + vy * vy + vz * vz).sqrt();
    if v <= 0.0 {
        return 0.0;
    }
    let (cx, cy, cz) = (dy * vz - dz * vy, dz * vx - dx * vz, dx * vy - dy * vx);
    (cx * cx + cy * cy + cz * cz).sqrt() / v
}

/// Convenience wrapper that computes `rr = r_i + r_j` internally. Prefer
/// `pair_hit_rr` inside a broad-phase loop, where `rr` can be cached.
pub(super) fn pair_hit(b: &Bodies, i: usize, j: usize, sweep: bool) -> bool {
    let rr = collision_radius(b, i) + collision_radius(b, j);
    pair_hit_rr(b, i, j, rr, sweep)
}

/// Collision-detection radius for a body. In a live circumplanetary disk the
/// resolved rubble fragments are tracers of clumps of at least
/// `MOON_CLUMP_MASS`; their capture radius is the clump radius, not the
/// (possibly sub-clump) tracer radius. Outside the gas phase, for the staged
/// test path, or for bodies that are not disk rubble, this is the ordinary
/// contact radius. The production disk includes sub-clump debris, so the
/// floor also re-pins the production outcome (the 1× assembly moves from
/// 0.87 to 1.09 M_Moon); finer tracers keep the same clump-scale rate.
pub(super) fn collision_radius(b: &Bodies, i: usize) -> f64 {
    let r = b.contact_r(i);
    // The staged test path keeps its pre-clump collision rules: its escapees
    // are pinned by a conservation test, and the clump floor otherwise lets
    // the completion consume them.
    if b.moon_seed.is_some() {
        return r;
    }
    if !(b.disk_gas_until.is_finite() && b.time < b.disk_gas_until) || !b.origin[i].is_rubble() {
        return r;
    }
    let Some(h) = b.parent_cache.get(i).copied().flatten() else {
        return r;
    };
    if h >= b.len() || b.dead[h] || !matches!(b.kind[h], BodyKind::Planet | BodyKind::DwarfPlanet) {
        return r;
    }
    r.max(super::moon_clump_radius())
}

/// Swept-sphere overlap test for a supplied contact radius `rr = r_i + r_j`.
///
/// First checks the current overlap, then — if `sweep` — sweeps the segment
/// `x0 -> x` of relative displacement, parameterised by `t in (0, 1)`, and
/// tests the distance from the origin to that segment. This is what stops
/// a fast pair from passing through each other between two sampled steps.
#[inline]
pub(super) fn pair_hit_rr(b: &Bodies, i: usize, j: usize, rr: f64, sweep: bool) -> bool {
    let rr2 = rr * rr;
    let dx = b.x[j] - b.x[i];
    let dy = b.y[j] - b.y[i];
    let dz = b.z[j] - b.z[i];
    if dx * dx + dy * dy + dz * dz < rr2 {
        return true;
    }
    if !sweep {
        return false;
    }
    let x0 = b._px[j] - b._px[i];
    let y0 = b._py[j] - b._py[i];
    let z0 = b._pz[j] - b._pz[i];
    let ex = dx - x0;
    let ey = dy - y0;
    let ez = dz - z0;
    let e2 = ex * ex + ey * ey + ez * ez;
    if e2 <= 0.0 || e2.is_nan() {
        return false;
    }
    let t = -(x0 * ex + y0 * ey + z0 * ez) / e2;
    if t <= 0.0 || t >= 1.0 {
        return false;
    }
    let cx = x0 + t * ex;
    let cy = y0 + t * ey;
    let cz = z0 + t * ez;
    cx * cx + cy * cy + cz * cz < rr2
}

/// A pair involving a newborn (immune) body is resolved only when it is
/// already overlapping: that is a real contact, not the resolved bounce the
/// immunity exists to suppress.
///
/// Without this an immune disk fragment can pass through a planet, be flung by
/// the softened core (measured: an ~8,800 km/s fragment), and later merge with
/// enough momentum to cancel the planet's orbital velocity — the Earth then
/// free-falls into the Sun.
#[inline]
fn pair_hittable(b: &Bodies, i: usize, j: usize, rr: f64, sweep: bool, t_now: f64) -> bool {
    if t_now >= b.imm[i] && t_now >= b.imm[j] {
        return pair_hit_rr(b, i, j, rr, sweep);
    }
    // An immune body that is already overlapping is in real contact, whatever
    // the immunity was armed for. `RUBBLE_BOUNCE_IMMUNITY` still suppresses a
    // *swept* re-contact, and a resolved bounce leaves the pair separating
    // (which `collide` skips), so the sub-grid regularisation survives.
    pair_hit_rr(b, i, j, rr, false)
}

/// Entry time of the relative segment `_p -> x` of bodies `(i, j)` into the
/// contact sphere `rr = contact_r(i) + contact_r(j)`, as a fraction of the
/// sub-tick: `0.0` when the pair is already inside the sphere at the start of
/// the drift, clamped to `[0, 1]`.
///
/// This is the root the swept test already solves for and throws away; it is
/// what lets `collision_pass` resolve a fast pair at the instant of contact
/// instead of at the end of the step (where the pair can be tens of planet
/// radii apart, moving away from each other).
pub(super) fn contact_time(b: &Bodies, i: usize, j: usize, rr: f64) -> f64 {
    let x0 = b._px[j] - b._px[i];
    let y0 = b._py[j] - b._py[i];
    let z0 = b._pz[j] - b._pz[i];
    let c = x0 * x0 + y0 * y0 + z0 * z0 - rr * rr;
    if c <= 0.0 {
        return 0.0;
    }
    let (dx, dy, dz) = (b.x[j] - b.x[i], b.y[j] - b.y[i], b.z[j] - b.z[i]);
    let (ex, ey, ez) = (dx - x0, dy - y0, dz - z0);
    let a = ex * ex + ey * ey + ez * ez;
    if !(a > 0.0) || !a.is_finite() {
        return 0.0;
    }
    let half_b = x0 * ex + y0 * ey + z0 * ez;
    let disc = half_b * half_b - a * c;
    if !(disc >= 0.0) || !disc.is_finite() {
        return 0.0;
    }
    ((-half_b - disc.sqrt()) / a).clamp(0.0, 1.0)
}

/// Position and velocity of body `k` at fraction `t` of the `_p -> x` drift.
///
/// `chord` marks a single block drift: the linear interpolation and its drift
/// velocity are exact. The Yoshida path takes three sub-steps per `_p`
/// snapshot, so it uses a cubic Hermite over position and velocity at both
/// ends (`_pv` is the snapshot velocity; the end velocity is the current one).
/// Planet-scale pairs are additionally solved with `pair_contact_two_body` in
/// `collision_pass_scratch`; this function is the fallback for rubble and for
/// a degenerate solve.
pub(super) fn state_at(b: &Bodies, k: usize, t: f64, chord: bool, dt: f64) -> ([f64; 3], [f64; 3]) {
    if chord || !(dt > 0.0) {
        // The `_p -> x` segment is one drift: the linear interpolation is
        // exact and its velocity is the drift velocity.
        let px = b._px[k] + t * (b.x[k] - b._px[k]);
        let py = b._py[k] + t * (b.y[k] - b._py[k]);
        let pz = b._pz[k] + t * (b.z[k] - b._pz[k]);
        let v = if dt > 0.0 {
            [
                (b.x[k] - b._px[k]) / dt,
                (b.y[k] - b._py[k]) / dt,
                (b.z[k] - b._pz[k]) / dt,
            ]
        } else {
            [b.vx[k], b.vy[k], b.vz[k]]
        };
        return ([px, py, pz], v);
    }
    // The Yoshida segment spans three drift–kick sub-steps. A cubic Hermite
    // over position and velocity at both ends is the best reconstruction from
    // the stored state (the old code used the post-step velocity alone).
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    let d00 = 6.0 * t2 - 6.0 * t;
    let d10 = 3.0 * t2 - 4.0 * t + 1.0;
    let d01 = -6.0 * t2 + 6.0 * t;
    let d11 = 3.0 * t2 - 2.0 * t;
    let (px, py, pz) = (
        h00 * b._px[k] + h10 * dt * b._pvx[k] + h01 * b.x[k] + h11 * dt * b.vx[k],
        h00 * b._py[k] + h10 * dt * b._pvy[k] + h01 * b.y[k] + h11 * dt * b.vy[k],
        h00 * b._pz[k] + h10 * dt * b._pvz[k] + h01 * b.z[k] + h11 * dt * b.vz[k],
    );
    let (vx, vy, vz) = (
        (d00 * b._px[k] + d01 * b.x[k]) / dt + d10 * b._pvx[k] + d11 * b.vx[k],
        (d00 * b._py[k] + d01 * b.y[k]) / dt + d10 * b._pvy[k] + d11 * b.vy[k],
        (d00 * b._pz[k] + d01 * b.z[k]) / dt + d10 * b._pvz[k] + d11 * b.vz[k],
    );
    ([px, py, pz], [vx, vy, vz])
}

/// Stumpff functions `C(z)` and `S(z)` for universal-variable propagation.
#[inline]
fn stumpff(z: f64) -> (f64, f64) {
    if z > 1e-8 {
        let s = z.sqrt();
        ((1.0 - s.cos()) / z, (s - s.sin()) / (s * s * s))
    } else if z < -1e-8 {
        let s = (-z).sqrt();
        ((s.cosh() - 1.0) / (-z), (s.sinh() - s) / (s * s * s))
    } else {
        (
            1.0 / 2.0 - z / 24.0 + z * z / 720.0,
            1.0 / 6.0 - z / 120.0 + z * z / 5040.0,
        )
    }
}

/// Universal-variable two-body propagation: state `(r0, v0)` at `dt` later,
/// with the relative gravitational parameter `mu`. Handles elliptic,
/// parabolic and hyperbolic relative orbits and negative `dt`.
pub(super) fn kepler_propagate(
    r0: [f64; 3],
    v0: [f64; 3],
    mu: f64,
    dt: f64,
) -> ([f64; 3], [f64; 3]) {
    let r0n = (r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2]).sqrt();
    let v02 = v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2];
    let alpha = 2.0 / r0n - v02 / mu;
    let sqrt_mu = mu.sqrt();
    let rv = (r0[0] * v0[0] + r0[1] * v0[1] + r0[2] * v0[2]) / sqrt_mu;
    let mut chi = if alpha.abs() > 1e-12 {
        sqrt_mu * dt * alpha.abs().sqrt()
    } else {
        sqrt_mu * dt / r0n
    };
    for _ in 0..48 {
        let z = alpha * chi * chi;
        let (c, s) = stumpff(z);
        let chi2 = chi * chi;
        let f = rv * chi2 * c + (1.0 - alpha * r0n) * chi2 * chi * s + r0n * chi - sqrt_mu * dt;
        let df = rv * chi * (1.0 - z * s) + (1.0 - alpha * r0n) * chi2 * c + r0n;
        if !df.is_finite() || df.abs() < 1e-30 {
            break;
        }
        let step = f / df;
        chi -= step;
        if !chi.is_finite() || step.abs() < 1e-13 * (1.0 + chi.abs()) {
            break;
        }
    }
    let z = alpha * chi * chi;
    let (c, s) = stumpff(z);
    let chi2 = chi * chi;
    let f = 1.0 - chi2 / r0n * c;
    let g = dt - chi2 * chi / sqrt_mu * s;
    let r = [
        f * r0[0] + g * v0[0],
        f * r0[1] + g * v0[1],
        f * r0[2] + g * v0[2],
    ];
    let rn = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt().max(1e-30);
    let fdot = sqrt_mu / (rn * r0n) * chi * (z * s - 1.0);
    let gdot = 1.0 - chi2 / rn * c;
    let v = [
        fdot * r0[0] + gdot * v0[0],
        fdot * r0[1] + gdot * v0[1],
        fdot * r0[2] + gdot * v0[2],
    ];
    (r, v)
}

/// Exact contact state of a planet-scale pair from its two-body relative
/// solution, propagated backward from the sample to `|r| = rr`.
///
/// Returns `(t, pos_i, vel_i, pos_j, vel_j)` where `t` is the contact epoch
/// as a fraction of the sub-tick, or `None` when the pair is already
/// overlapping at the sample, the solver cannot bracket the crossing, or the
/// relative state is degenerate. The barycentre is drifted linearly over the
/// back-step; the external tidal acceleration is negligible at a planetary
/// contact (the Sun's differential field over one contact radius is ~1e-3 of
/// the pair's mutual field).
pub(super) fn pair_contact_two_body(
    b: &Bodies,
    i: usize,
    j: usize,
    rr: f64,
    dt: f64,
) -> Option<(f64, [f64; 3], [f64; 3], [f64; 3], [f64; 3])> {
    if !(dt > 0.0) || !(rr > 0.0) {
        return None;
    }
    let mu = G * (b.m[i] + b.m[j]);
    if !(mu > 0.0) {
        return None;
    }
    let r1 = [b.x[j] - b.x[i], b.y[j] - b.y[i], b.z[j] - b.z[i]];
    let v1 = [b.vx[j] - b.vx[i], b.vy[j] - b.vy[i], b.vz[j] - b.vz[i]];
    let norm = |r: [f64; 3]| (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
    let f = |tau: f64| norm(kepler_propagate(r1, v1, mu, -tau).0) - rr;
    if f(0.0) <= 0.0 || !f(0.0).is_finite() {
        return None; // the sample overlap is resolved at the sample state
    }
    let mut lo = 0.0;
    let mut hi = dt;
    let mut fhi = f(hi);
    if fhi > 0.0 {
        // The contact lies inside the step but both ends can be outside the
        // sphere (the pair crossed it and receded). Sample for the first sign
        // change, which is the most recent contact.
        let mut found = false;
        for k in 1..=8 {
            let t = dt * k as f64 / 8.0;
            let ft = f(t);
            if ft <= 0.0 {
                hi = t;
                fhi = ft;
                found = true;
                break;
            }
            lo = t;
        }
        if !found {
            return None;
        }
    }
    for _ in 0..52 {
        let mid = 0.5 * (lo + hi);
        let fm = f(mid);
        if fm > 0.0 {
            lo = mid;
        } else {
            hi = mid;
            fhi = fm;
        }
        if hi - lo <= 1e-13 * dt {
            break;
        }
    }
    let tau = hi;
    if !(tau > 0.0) || !(tau < dt) || !fhi.is_finite() {
        return None;
    }
    let (rc, vc) = kepler_propagate(r1, v1, mu, -tau);
    let t = 1.0 - tau / dt;
    let mtot = b.m[i] + b.m[j];
    let cm = [
        (b.m[i] * b.x[i] + b.m[j] * b.x[j]) / mtot,
        (b.m[i] * b.y[i] + b.m[j] * b.y[j]) / mtot,
        (b.m[i] * b.z[i] + b.m[j] * b.z[j]) / mtot,
    ];
    let cmv = [
        (b.m[i] * b.vx[i] + b.m[j] * b.vx[j]) / mtot,
        (b.m[i] * b.vy[i] + b.m[j] * b.vy[j]) / mtot,
        (b.m[i] * b.vz[i] + b.m[j] * b.vz[j]) / mtot,
    ];
    let cmc = [
        cm[0] - cmv[0] * tau,
        cm[1] - cmv[1] * tau,
        cm[2] - cmv[2] * tau,
    ];
    let wi = b.m[j] / mtot;
    let wj = b.m[i] / mtot;
    Some((
        t,
        [
            cmc[0] - wi * rc[0],
            cmc[1] - wi * rc[1],
            cmc[2] - wi * rc[2],
        ],
        [
            cmv[0] - wi * vc[0],
            cmv[1] - wi * vc[1],
            cmv[2] - wi * vc[2],
        ],
        [
            cmc[0] + wj * rc[0],
            cmc[1] + wj * rc[1],
            cmc[2] + wj * rc[2],
        ],
        [
            cmv[0] + wj * vc[0],
            cmv[1] + wj * vc[1],
            cmv[2] + wj * vc[2],
        ],
    ))
}

/// Private, pair-keyed RNG for a collision's random draws.
///
/// Collisions used to consume the system stream (`b.rng`), so adding or
/// removing a fragment draw renumbered every later generated system and every
/// seeded regression. Keying the stream on the two body ids and the event time
/// keeps an event's outcome reproducible on its own, independent of how many
/// unrelated draws happened before it.
pub(super) fn collision_rng(id_a: u64, id_b: u64, t: f64) -> XorShift {
    let key = id_a.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ id_b.wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ t.to_bits();
    let mut rng = XorShift::new(super::rng::mix64(key) as u128);
    rng.next_u32();
    rng
}

/// 64-bit hash of the integer grid cell `(cx, cy)`. Two independent
/// odd-multiplier mixers XORed together; good enough to scatter adjacent
/// cells in a sort-based spatial hash without an actual hash table.
#[inline]
pub(super) fn cell_key(cx: i64, cy: i64) -> u64 {
    (cx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (cy as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
}

/// Broad + narrow phase over every live body.
///
/// Below `HASH_THRESHOLD` the O(n²) pair loop dominates the grid's fixed
/// cost, so it wins. Above it, a uniform grid keyed by `cell_key` is built,
/// sorted once, and probed with the 3×3 neighbourhood of each body.
///
/// The grid edge is sized to hold both static overlap (`2 · max contact
/// radius`) and one step of relative motion (`2 · vmax · dt · 1.05`), so a
/// pair that could overlap this step is guaranteed to be within one cell
/// neighbourhood. Pairs come out sorted and deduplicated so the caller's
/// merge order is deterministic.
pub(super) fn find_collisions(b: &Bodies, sweep: bool, dt: f64) -> Vec<(usize, usize)> {
    let mut s = ColdScan::default();
    let mut out = Vec::new();
    find_collisions_into(b, sweep, dt, &mut s, &mut out);
    out
}

/// `find_collisions` filling a caller-owned buffer from `s`'s scratch, so the
/// block stepper's per-sub-tick sweep does not allocate the population-sized
/// radius/key buffers again.
pub(super) fn find_collisions_into(
    b: &Bodies,
    sweep: bool,
    dt: f64,
    s: &mut ColdScan,
    out: &mut Vec<(usize, usize)>,
) {
    let n = b.len();
    let t_now = b.time;
    out.clear();
    let radii = &mut s.radii;

    if n < HASH_THRESHOLD {
        radii.clear();
        radii.extend((0..n).map(|i| collision_radius(b, i)));
        for i in 0..n {
            if b.dead[i] {
                continue;
            }
            let ri = radii[i];
            for j in (i + 1)..n {
                if b.dead[j] {
                    continue;
                }
                if pair_hittable(b, i, j, ri + radii[j], sweep, t_now) {
                    out.push((i, j));
                }
            }
        }
        return;
    }

    radii.clear();
    radii.resize(n, 0.0);
    let mut max_cr: f64 = 0.0;
    let mut vmax2: f64 = 0.0;
    for i in 0..n {
        if b.dead[i] {
            continue;
        }
        let ri = collision_radius(b, i);
        radii[i] = ri;
        if ri > max_cr {
            max_cr = ri;
        }
        if sweep {
            let v2 = b.vx[i] * b.vx[i] + b.vy[i] * b.vy[i] + b.vz[i] * b.vz[i];
            if v2 > vmax2 {
                vmax2 = v2;
            }
        }
    }
    let motion = if sweep {
        2.0 * vmax2.sqrt() * dt * 1.05
    } else {
        0.0
    };
    let cell = (2.0 * max_cr + motion).max(1e-4);
    let inv_cell = 1.0 / cell;

    // Immune newborn bodies stay in the key list: `pair_hittable` lets them
    // collide only when they are already overlapping (a real contact).
    let keys = &mut s.keys;
    keys.clear();
    keys.reserve(n);
    for i in 0..n {
        if b.dead[i] {
            continue;
        }
        let cx = (b.x[i] * inv_cell).floor() as i64;
        let cy = (b.y[i] * inv_cell).floor() as i64;
        keys.push((cell_key(cx, cy), i as u32));
    }
    if keys.len() > 8192 {
        keys.par_sort_unstable();
    } else {
        keys.sort_unstable();
    }

    for i in 0..n {
        if b.dead[i] {
            continue;
        }
        let cx = (b.x[i] * inv_cell).floor() as i64;
        let cy = (b.y[i] * inv_cell).floor() as i64;
        let ri = radii[i];
        for ddx in -1..=1i64 {
            for ddy in -1..=1i64 {
                let key = cell_key(cx + ddx, cy + ddy);
                let start = keys.partition_point(|e| e.0 < key);
                for e in &keys[start..] {
                    if e.0 != key {
                        break;
                    }
                    let j = e.1 as usize;
                    if j <= i || b.dead[j] {
                        continue;
                    }
                    if pair_hittable(b, i, j, ri + radii[j], sweep, t_now) {
                        out.push((i, j));
                    }
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
}

/// Same contract as `find_collisions`, restricted to bodies in `hot`
/// (expected ascending — e.g. the set of bodies that moved this step).
///
/// Falls back to the full scan when `hot` is nearly the whole population,
/// because an almost-dense hot set is exactly what the O(n²) fallback is
/// best at. Pair order matches the brute-force loop (ascending i, then
/// ascending j).
pub(super) fn find_collisions_hot(
    b: &Bodies,
    hot: &[usize],
    sweep: bool,
    dt: f64,
) -> Vec<(usize, usize)> {
    let mut s = ColdScan::default();
    let mut out = Vec::new();
    find_collisions_hot_into(b, hot, sweep, dt, &mut s, &mut out);
    out
}

/// `find_collisions_hot` filling a caller-owned buffer from `s`'s scratch.
pub(super) fn find_collisions_hot_into(
    b: &Bodies,
    hot: &[usize],
    sweep: bool,
    dt: f64,
    s: &mut ColdScan,
    out: &mut Vec<(usize, usize)>,
) {
    let _ = dt;
    if hot.len().saturating_mul(hot.len()) > HOT_FULL_SCAN_MIN {
        return find_collisions_into(b, sweep, dt, s, out);
    }
    let t_now = b.time;
    out.clear();
    // Immune newborn bodies stay in the candidate set; `pair_hittable` lets
    // them collide only when they are already overlapping.
    let live = &mut s.live_hot;
    live.clear();
    live.extend(hot.iter().copied().filter(|&i| !b.dead[i]));
    let nl = live.len();
    let radii = &mut s.radii;

    // Too few hot bodies to amortise a hash table.
    if nl < HOT_GRID_MIN {
        radii.clear();
        radii.extend(live.iter().map(|&i| collision_radius(b, i)));
        for (a, &i) in live.iter().enumerate() {
            let ri = radii[a];
            for (k, &j) in live[a + 1..].iter().enumerate() {
                if pair_hittable(b, i, j, ri + radii[a + 1 + k], sweep, t_now) {
                    out.push((i, j));
                }
            }
        }
        return;
    }

    radii.clear();
    radii.resize(nl, 0.0);
    let mut max_cr = 0.0f64;
    let mut max_disp_sq = 0.0f64;
    for (a, &i) in live.iter().enumerate() {
        let ri = collision_radius(b, i);
        radii[a] = ri;
        if ri > max_cr {
            max_cr = ri;
        }
        if sweep {
            let ddx = b.x[i] - b._px[i];
            let ddy = b.y[i] - b._py[i];
            let ddz = b.z[i] - b._pz[i];
            let d2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if d2 > max_disp_sq {
                max_disp_sq = d2;
            }
        }
    }
    let max_disp = max_disp_sq.sqrt();
    let cell = ((2.0 * max_cr + 2.0 * max_disp) * 1.0001).max(1e-4);
    let inv = 1.0 / cell;

    // Counting-sort bucket table: `start[k]..start[k+1]` is the slice of
    // `items` whose `cell_key` truncated to `table` slots equals `k`. Hash
    // collisions simply cluster extra bodies into the same bucket, which
    // costs a few extra distance checks but never loses a pair.
    let table = (2 * nl).next_power_of_two().max(16);
    let shift = 64 - table.trailing_zeros();
    let bucket = |cx: i64, cy: i64| (cell_key(cx, cy) >> shift) as usize;

    let cells = &mut s.cells;
    cells.clear();
    cells.extend(
        live.iter()
            .map(|&i| ((b.x[i] * inv).floor() as i64, (b.y[i] * inv).floor() as i64)),
    );
    let start = &mut s.start;
    start.clear();
    start.resize(table + 1, 0);
    for &(cx, cy) in cells.iter() {
        start[bucket(cx, cy) + 1] += 1;
    }
    for k in 0..table {
        start[k + 1] += start[k];
    }
    let fill = &mut s.fill;
    fill.clear();
    fill.extend_from_slice(&start[..table]);
    let items = &mut s.items;
    items.clear();
    items.resize(nl, 0);
    for (p, &(cx, cy)) in cells.iter().enumerate() {
        let k = bucket(cx, cy);
        items[fill[k] as usize] = p as u32;
        fill[k] += 1;
    }

    for (p, &i) in live.iter().enumerate() {
        let (cx, cy) = cells[p];
        let ri = radii[p];
        // Multiple of the 9 neighbour cells can hash to the same bucket;
        // skip repeats so each bucket is scanned at most once per body.
        let mut seen = [usize::MAX; 9];
        let mut ns = 0;
        for ddx in -1..=1i64 {
            for ddy in -1..=1i64 {
                let k = bucket(cx + ddx, cy + ddy);
                if seen[..ns].contains(&k) {
                    continue;
                }
                seen[ns] = k;
                ns += 1;
                for &q in &items[start[k] as usize..start[k + 1] as usize] {
                    let q = q as usize;
                    if q <= p {
                        continue;
                    }
                    let j = live[q];
                    if pair_hittable(b, i, j, ri + radii[q], sweep, t_now) {
                        out.push((i, j));
                    }
                }
            }
        }
    }
    out.sort_unstable();
}

/// Hot bodies against cold ones. `find_collisions_hot` only pairs hot with
/// hot, but every body drifts each sub-tick, so hot-vs-cold hits must be
/// tested too.
/// Largest hot × cold product for which `hot_vs_cold` scans every pair.
const HOT_SCAN_MAX: usize = 40_000;

/// Largest hot × hot square (h²) below which `find_collisions_hot` pairs hot
/// with hot. At or above it the hot set is dense enough that the full sweep —
/// which also covers cold-vs-hot and cold-vs-cold — is cheaper, so
/// `collision_pass_scratch` delegates there and skips the complementing pass.
pub(super) const HOT_FULL_SCAN_MIN: usize = 4_000_000;

/// Reusable scratch for the hot-vs-cold sweep.
///
/// `hot_vs_cold` touches several population-sized buffers (the live sets,
/// the cold-by-x list, the counting-sort grid). One `ColdScan` lives inside
/// `BlockJob` and is threaded through every sub-tick, so the per-sub-tick
/// collision sweeps keep their capacity across the whole block instead of
/// paying ~n-sized allocation churn per call.
#[derive(Default)]
pub(super) struct ColdScan {
    in_hot: Vec<bool>,
    live_hot: Vec<usize>,
    cold: Vec<usize>,
    cells: Vec<(i64, i64)>,
    radii: Vec<f64>,
    start: Vec<u32>,
    fill: Vec<u32>,
    items: Vec<u32>,
    /// Sort keys for the full-scan hash grid (one per live body).
    keys: Vec<(u64, u32)>,
    /// Candidate pair list, reused across sub-ticks.
    pairs: Vec<(usize, usize)>,
    // ---- hoisted cold index (built once per block) ----
    //
    // The cold set is fixed for a block (`hot` changes only when the rung
    // lists are rebuilt) and a rung-0 body's velocity is constant until the
    // all-active tick, so the grid is built on the block's first collision
    // pass and reused. `idx_margin` bounds how far a cold body has drifted
    // since the build (summed per-tick maxima), and the query widens by that
    // many cells. Invalidated whenever the block rebuilds its rung lists or
    // the body set changes. These fields are deliberately separate from the
    // per-tick `cells`/`start`/`fill`/`items`/`radii` that the hot-vs-hot
    // pass also uses.
    idx_valid: bool,
    idx_small: bool,
    idx_cells: Vec<(i64, i64)>,
    idx_radii: Vec<f64>,
    idx_start: Vec<u32>,
    idx_fill: Vec<u32>,
    idx_items: Vec<u32>,
    idx_sorted: Vec<(f64, usize)>,
    idx_cell: f64,
    idx_inv: f64,
    idx_shift: u32,
    /// Largest cold contact radius and the accumulated drift bound.
    idx_max_r: f64,
    idx_margin: f64,
    /// Pass-level scratch: queued fragments, the `(contact time, i, j)` hit
    /// list and the touched-body bitmap. Reused across sub-ticks so a dense
    /// disk does not allocate a population-sized bitmap on every tick.
    spawns: Vec<Spawn>,
    hits: Vec<(f64, usize, usize)>,
    touched: Vec<bool>,
}

/// See `HOT_SCAN_MAX`. `s` supplies the population-sized scratch buffers.
pub(super) fn hot_vs_cold(b: &Bodies, hot: &[usize], s: &mut ColdScan) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    hot_vs_cold_into(b, hot, s, &mut out);
    out
}

/// Drop the hoisted cold index. Called when the block's body set or rung
/// lists change (a new block starts with a fresh scratch anyway).
pub(super) fn invalidate_cold_index(s: &mut ColdScan) {
    s.idx_valid = false;
    s.idx_margin = 0.0;
}

/// Build the cold index at the current positions.
///
/// `s.live_hot` must already be filled. The cell is sized from the largest
/// contact radius over **all** live bodies: a hot body's radius sets the reach
/// of every query against its cold neighbours, so a cold-only maximum would
/// under-size the cells around a star.
fn build_cold_index(b: &Bodies, s: &mut ColdScan, n: usize) {
    s.in_hot.clear();
    s.in_hot.resize(n, false);
    for &i in &s.live_hot {
        s.in_hot[i] = true;
    }
    s.cold.clear();
    for j in 0..n {
        if !s.in_hot[j] && !b.dead[j] {
            s.cold.push(j);
        }
    }

    let mut max_cr = 0.0f64;
    for i in 0..n {
        if !b.dead[i] {
            max_cr = max_cr.max(collision_radius(b, i));
        }
    }
    s.idx_cell = (2.0 * max_cr).max(1e-4);
    s.idx_inv = 1.0 / s.idx_cell;
    s.idx_margin = 0.0;
    s.idx_max_r = s
        .cold
        .iter()
        .map(|&j| collision_radius(b, j))
        .fold(0.0f64, f64::max);
    s.idx_small = s.live_hot.len().saturating_mul(s.cold.len()) <= HOT_SCAN_MAX;
    s.idx_valid = true;
    if s.cold.is_empty() {
        return;
    }

    if s.idx_small {
        s.idx_sorted.clear();
        s.idx_sorted.extend(
            s.cold
                .iter()
                .map(|&j| (b.x[j], j))
                .filter(|&(x, _)| x.is_finite()),
        );
        s.idx_sorted.sort_unstable_by(|a, c| a.0.total_cmp(&c.0));
        return;
    }

    let nc = s.cold.len();
    let table = (2 * nc).next_power_of_two().max(16);
    s.idx_shift = 64 - table.trailing_zeros();
    let shift = s.idx_shift;
    let inv = s.idx_inv;
    let bucket = |cx: i64, cy: i64| (cell_key(cx, cy) >> shift) as usize;

    let cells = &mut s.idx_cells;
    cells.clear();
    cells.extend(
        s.cold
            .iter()
            .map(|&j| ((b.x[j] * inv).floor() as i64, (b.y[j] * inv).floor() as i64)),
    );
    let radii = &mut s.idx_radii;
    radii.clear();
    radii.extend(s.cold.iter().map(|&j| collision_radius(b, j)));
    let start = &mut s.idx_start;
    start.clear();
    start.resize(table + 1, 0);
    for &(cx, cy) in cells.iter() {
        start[bucket(cx, cy) + 1] += 1;
    }
    for k in 0..table {
        start[k + 1] += start[k];
    }
    let fill = &mut s.idx_fill;
    fill.clear();
    fill.extend_from_slice(&start[..table]);
    let items = &mut s.idx_items;
    items.clear();
    items.resize(nc, 0);
    for (p, &(cx, cy)) in cells.iter().enumerate() {
        let k = bucket(cx, cy);
        items[fill[k] as usize] = p as u32;
        fill[k] += 1;
    }
}

/// `hot_vs_cold` filling a caller-owned buffer from `s`'s scratch.
///
/// Appends to `out` (it is the second half of the hot sweep, after
/// `find_collisions_hot_into`), so the caller's hot-vs-hot pairs survive.
pub(super) fn hot_vs_cold_into(
    b: &Bodies,
    hot: &[usize],
    s: &mut ColdScan,
    out: &mut Vec<(usize, usize)>,
) {
    let t_now = b.time;
    let n = b.len();
    s.live_hot.clear();
    s.live_hot
        .extend(hot.iter().copied().filter(|&i| i < n && !b.dead[i]));
    if s.live_hot.is_empty() {
        return;
    }

    if !s.idx_valid {
        // First collision pass of the block (or the body set changed): the
        // index is exact at the current positions and the margin starts at 0.
        build_cold_index(b, s, n);
    } else if !s.cold.is_empty() {
        // The index stores build-time positions. Sum this sub-tick's largest
        // cold drift into the margin: the query must widen by the total
        // displacement since the build. A rung-0 body's velocity is constant
        // through the block, so this is exact up to fp.
        let mut d2 = 0.0f64;
        for &j in &s.cold {
            let dx = b.x[j] - b._px[j];
            let dy = b.y[j] - b._py[j];
            let dz = b.z[j] - b._pz[j];
            d2 = d2.max(dx * dx + dy * dy + dz * dz);
        }
        s.idx_margin += d2.sqrt();
        // Past two cells a rebuild is cheaper than probing a wider ring for
        // every hot body, and it resets the margin to zero.
        if s.idx_margin > 2.0 * s.idx_cell {
            build_cold_index(b, s, n);
        }
    }
    if s.cold.is_empty() {
        return;
    }

    let cell = s.idx_cell;
    let margin = s.idx_margin;
    let inv = s.idx_inv;

    // Few hot × cold: a sorted-by-x scan. The x/y window is the cell (the
    // largest possible contact sum) plus the cold drift and this body's own
    // drift; `pair_hit_rr` still decides exactly.
    if s.idx_small {
        let sorted = &s.idx_sorted;
        for &i in &s.live_hot {
            let (xi, yi) = (b.x[i], b.y[i]);
            let ri = collision_radius(b, i);
            let dx = xi - b._px[i];
            let dy = yi - b._py[i];
            let dz = b.z[i] - b._pz[i];
            let reach = cell + margin + (dx * dx + dy * dy + dz * dz).sqrt();
            let lo = sorted.partition_point(|&(x, _)| x < xi - reach);
            for &(x, j) in &sorted[lo..] {
                if x - xi > reach {
                    break;
                }
                if (b.y[j] - yi).abs() > reach {
                    continue;
                }
                if pair_hittable(b, i, j, ri + b.contact_r(j), true, t_now) {
                    out.push((i.min(j), i.max(j)));
                }
            }
        }
        return;
    }

    let shift = s.idx_shift;
    let bucket = |cx: i64, cy: i64| (cell_key(cx, cy) >> shift) as usize;
    let start = &s.idx_start;
    let items = &s.idx_items;
    let idx_radii = &s.idx_radii;
    for &i in &s.live_hot {
        let ri = b.contact_r(i);
        let dx = b.x[i] - b._px[i];
        let dy = b.y[i] - b._py[i];
        let dz = b.z[i] - b._pz[i];
        let reach = ri + s.idx_max_r + margin + (dx * dx + dy * dy + dz * dz).sqrt();
        // A fresh fragment can cross several cells in one sub-tick; probing
        // that many rings costs more than the (few thousand) cold linear scan.
        if reach > 3.5 * cell {
            for &j in &s.cold {
                if pair_hittable(b, i, j, ri + b.contact_r(j), true, t_now) {
                    out.push((i.min(j), i.max(j)));
                }
            }
            continue;
        }
        let rings = (reach * inv).ceil() as i64;
        let cx = (b.x[i] * inv).floor() as i64;
        let cy = (b.y[i] * inv).floor() as i64;
        // Several of the probed cells can hash to one bucket: scan each bucket
        // once per body. rings <= 4 here, so at most 9x9 buckets.
        let mut seen = [usize::MAX; 81];
        let mut ns = 0usize;
        for ox in -rings..=rings {
            for oy in -rings..=rings {
                let k = bucket(cx + ox, cy + oy);
                if seen[..ns].contains(&k) {
                    continue;
                }
                if ns < seen.len() {
                    seen[ns] = k;
                    ns += 1;
                }
                for &q in &items[start[k] as usize..start[k + 1] as usize] {
                    let q = q as usize;
                    let j = s.cold[q];
                    if pair_hittable(b, i, j, ri + idx_radii[q], true, t_now) {
                        out.push((i.min(j), i.max(j)));
                    }
                }
            }
        }
    }
}

/// One detection pass and one resolution pass per call.
///
/// Each pair is resolved at its own time of contact (see [`contact_time`]),
/// not at the end of the sub-tick: the pair's state is reconstructed at `t*`,
/// written back, resolved, and the survivors and fresh fragments are then
/// drifted over the remaining `(1 - t*) · dt`. A body already involved in an
/// earlier pair this pass is resolved at the sample state instead, so an
/// earlier impulse is never undone.
///
/// Newborn fragments get `IMMUNITY_TIME`; resolved bodies do not. A
/// post-bounce or post-hit-and-run pair leaves the contact point separating, so
/// there is nothing to suppress (and `collide` ignores an overlap that is
/// separating). Only fragments — created inside another body's contact sphere —
/// need the birth-step grace period.
pub(super) fn collision_pass(b: &mut Bodies, dt: f64, hot: Option<&[usize]>) {
    collision_pass_scratch(b, dt, hot, &mut ColdScan::default(), false);
}

/// `collision_pass` with a caller-owned scratch buffer for the hot-vs-cold
/// sweep, so the block stepper reuses its buffers across sub-ticks.
///
/// `chord` says the `_p -> x` segment is one drift (the block stepper), so the
/// drift velocity is exact; the Yoshida path passes `false`.
pub(super) fn collision_pass_scratch(
    b: &mut Bodies,
    dt: f64,
    hot: Option<&[usize]>,
    scratch: &mut ColdScan,
    chord: bool,
) {
    if b.len() < 2 {
        return;
    }
    let mut pairs = std::mem::take(&mut scratch.pairs);
    pairs.clear();
    match hot {
        Some(h) => {
            // `find_collisions_hot` hands the whole population to
            // `find_collisions` once the hot set is dense enough
            // (h² > `HOT_FULL_SCAN_MIN`); that full sweep already covers
            // cold-vs-hot (and cold-vs-cold), so there is nothing to add.
            // Otherwise the hot-vs-hot pass must be complemented by
            // `hot_vs_cold` *unconditionally*: every body drifts each
            // sub-tick, and a fast body's swept path can cross the cold
            // majority even when the hot set is small. The old `h·n ≤ 2e6`
            // gate dropped those crossings entirely once the total count was
            // high enough — a belt impactor tunnelling straight through cold
            // matter.
            if h.len().saturating_mul(h.len()) > HOT_FULL_SCAN_MIN {
                find_collisions_into(b, true, dt, scratch, &mut pairs);
            } else {
                find_collisions_hot_into(b, h, true, dt, scratch, &mut pairs);
                hot_vs_cold_into(b, h, scratch, &mut pairs);
                pairs.sort_unstable();
                pairs.dedup();
            }
        }
        None => find_collisions_into(b, true, dt, scratch, &mut pairs),
    }
    if pairs.is_empty() {
        scratch.pairs = pairs;
        return;
    }
    // Reused scratch: a dense disk reaches this point on every sub-tick, and
    // a fresh population-sized bitmap (plus the spawn and hit vectors) per
    // tick was pure allocation churn. The buffers are handed back at the end.
    let mut spawns = std::mem::take(&mut scratch.spawns);
    spawns.clear();
    // One O(n) scan per pass instead of one per rubble contact: `collide` used
    // to search the whole origin column for a MoonEmbryo on every pair.
    let has_embryo = b.origin[..b.len()].contains(&BodyOrigin::MoonEmbryo);
    #[cfg(debug_assertions)]
    let before = b.kind[..b.len()]
        .iter()
        .all(|k| is_impact_body(*k))
        .then(|| (total_mass(b), momentum3(b)));
    let mut hits = std::mem::take(&mut scratch.hits);
    hits.clear();
    hits.extend(pairs.iter().map(|&(i, j)| {
        (
            contact_time(b, i, j, collision_radius(b, i) + collision_radius(b, j)),
            i,
            j,
        )
    }));
    hits.sort_by(|a, c| a.0.total_cmp(&c.0).then(a.1.cmp(&c.1)).then(a.2.cmp(&c.2)));
    let mut touched = std::mem::take(&mut scratch.touched);
    touched.clear();
    touched.resize(b.len(), false);
    let mut marked = false;
    for (mut t, i, j) in hits.drain(..) {
        if b.dead[i] || b.dead[j] {
            continue;
        }
        if t > 0.0 && t < 1.0 && (touched[i] || touched[j]) {
            t = 1.0;
        }
        let rr = collision_radius(b, i) + collision_radius(b, j);
        if !pair_hit_rr(b, i, j, rr, true) {
            continue;
        }
        // A pair that overlaps *at the sample* and is separating was already
        // resolved on an earlier pass (a bounce or a hit-and-run leaves the
        // pair at the contact point). Skipping it here — before opening the
        // energy ledger or moving the pair — keeps a resolved disk of bounces
        // from paying an O(n²) energy sum every sub-tick. A swept hit
        // (`t > 0`) is not skipped: at the sample it is past the contact point,
        // but at `t` it is still approaching.
        if t <= 0.0 && pair_hit_rr(b, i, j, rr, false) {
            let (rvx, rvy, rvz) = (b.vx[j] - b.vx[i], b.vy[j] - b.vy[i], b.vz[j] - b.vz[i]);
            let (nx, ny, nz) = contact_normal(
                b.x[j] - b.x[i],
                b.y[j] - b.y[i],
                b.z[j] - b.z[i],
                rvx,
                rvy,
                rvz,
                rr,
            );
            if rvx * nx + rvy * ny + rvz * nz > 0.0 {
                continue;
            }
        }
        touched[i] = true;
        touched[j] = true;
        if !marked {
            // Open the ledger before the first pair is moved to its contact
            // point, so the reconstruction is booked as an offset rather than
            // reported as integrator drift. `merge_impl` and friends call
            // `mark_energy` too; it is idempotent.
            mark_energy(b);
            marked = true;
        }
        if t >= 1.0 {
            collide(b, i, j, &mut spawns, has_embryo);
            continue;
        }
        // Planet-scale pairs are reconstructed from the exact two-body orbit:
        // the swept chord is a straight line, but the last approach is a
        // strongly curved hyperbolic arc. The Hermite/chord remains the
        // fallback for rubble and for a degenerate solve.
        let two_body = if t > 0.0 && is_impact_body(b.kind[i]) && is_impact_body(b.kind[j]) {
            pair_contact_two_body(b, i, j, rr, dt)
        } else {
            None
        };
        let (t, pi, vi, pj, vj) = match two_body {
            Some((t2, pi, vi, pj, vj)) => (t2, pi, vi, pj, vj),
            None => {
                let (pi, vi) = state_at(b, i, t, chord, dt);
                let (pj, vj) = state_at(b, j, t, chord, dt);
                (t, pi, vi, pj, vj)
            }
        };
        b.x[i] = pi[0];
        b.y[i] = pi[1];
        b.z[i] = pi[2];
        b.vx[i] = vi[0];
        b.vy[i] = vi[1];
        b.vz[i] = vi[2];
        b.x[j] = pj[0];
        b.y[j] = pj[1];
        b.z[j] = pj[2];
        b.vx[j] = vj[0];
        b.vy[j] = vj[1];
        b.vz[j] = vj[2];
        let s0 = spawns.len();
        collide(b, i, j, &mut spawns, has_embryo);
        // Drift the products over the remainder of the sub-tick.
        let rem = (1.0 - t) * dt;
        for k in [i, j] {
            if b.dead[k] {
                continue;
            }
            b.x[k] += b.vx[k] * rem;
            b.y[k] += b.vy[k] * rem;
            b.z[k] += b.vz[k] * rem;
            b._px[k] = b.x[k];
            b._py[k] = b.y[k];
            b._pz[k] = b.z[k];
        }
        for s in &mut spawns[s0..] {
            s.x += s.vx * rem;
            s.y += s.vy * rem;
            s.z += s.vz * rem;
        }
    }
    if b.any_dead() {
        b.compact();
    }
    let t_imm = b.time + IMMUNITY_TIME;
    for s in spawns.drain(..) {
        let k = b.push(s.x, s.y, s.vx, s.vy, s.m, s.kind);
        b.z[k] = s.z;
        b.vz[k] = s.vz;
        b._pz[k] = s.z;
        b.imm[k] = t_imm;
        b.origin[k] = s.origin;
        b.class[k] = s.class;
        b.bulk_density[k] = s.bulk_density.max(1e-6);
        b.core_frac[k] = s.core_frac.clamp(0.0, 1.0);
        b.temp_k[k] = s.temp_k.max(0.0);
        b.r[k] = b.radius_now(k);
        if let Some(name) = s.name
            && !b.name.iter().any(|n| n.as_deref() == Some(name))
        {
            b.name[k] = Some(name.to_string());
        }
    }
    #[cfg(debug_assertions)]
    if let Some((m0, p0)) = before {
        let (m1, p1) = (total_mass(b), momentum3(b));
        assert!(
            (m1 - m0).abs() <= 1e-12 * m0.max(1.0),
            "collision pass changed the total mass: {m0} -> {m1}"
        );
        for k in 0..3 {
            assert!(
                (p1[k] - p0[k]).abs() <= 1e-9 * (1.0 + p0[k].abs()),
                "collision pass changed momentum component {k}: {} -> {}",
                p0[k],
                p1[k]
            );
        }
    }
    // Hand the pass-level scratch back (capacity is preserved for the next
    // sub-tick).
    scratch.spawns = spawns;
    scratch.hits = hits;
    scratch.touched = touched;
    scratch.pairs = pairs;
}

/// Total live mass. Debug-only helper for the pass-level conservation check.
#[cfg(debug_assertions)]
fn total_mass(b: &Bodies) -> f64 {
    (0..b.len()).filter(|&i| !b.dead[i]).map(|i| b.m[i]).sum()
}

/// Total live linear momentum. Debug-only helper.
#[cfg(debug_assertions)]
fn momentum3(b: &Bodies) -> [f64; 3] {
    let mut p = [0.0; 3];
    for i in 0..b.len() {
        if b.dead[i] {
            continue;
        }
        p[0] += b.m[i] * b.vx[i];
        p[1] += b.m[i] * b.vy[i];
        p[2] += b.m[i] * b.vz[i];
    }
    p
}

/// Mechanical energy of the pair about its own barycentre:
/// `½ μ |v_rel|² − G m_i m_j / r` (softened, matching the force law).
///
/// This is the energy an impact dissipates. A difference of *heliocentric*
/// totals also books the ejecta's change of heliocentric orbit — the reason
/// `pair_rel_l_vec` exists alongside `pair_l_vec` — and at the canonical Moon
/// impact that nearly doubled `e_heat`, pushed `shock_temperature` across the
/// silicate vaporisation step and lengthened the disk's gas window by 12 %.
pub(super) fn pair_internal_energy(b: &Bodies, i: usize, j: usize) -> f64 {
    let mtot = b.m[i] + b.m[j];
    if !(mtot > 0.0) {
        return 0.0;
    }
    let mu = b.m[i] * b.m[j] / mtot;
    let dx = b.x[j] - b.x[i];
    let dy = b.y[j] - b.y[i];
    let dz = b.z[j] - b.z[i];
    let dvx = b.vx[j] - b.vx[i];
    let dvy = b.vy[j] - b.vy[i];
    let dvz = b.vz[j] - b.vz[i];
    let ke = 0.5 * mu * (dvx * dvx + dvy * dvy + dvz * dvz);
    let pe = -G * b.m[i] * b.m[j] / (dx * dx + dy * dy + dz * dz + SOFT2).sqrt();
    ke + pe
}

/// Specific orbital angular momentum of body `i` about the origin:
/// `m · (r × v)`, taking the z-component only.
#[inline]
pub(super) fn l_orb(b: &Bodies, i: usize) -> f64 {
    b.m[i] * (b.x[i] * b.vy[i] - b.y[i] * b.vx[i])
}

/// Full orbital angular momentum vector of body `i` about the origin.
#[inline]
pub(super) fn l_orb_vec(b: &Bodies, i: usize) -> [f64; 3] {
    let m = b.m[i];
    [
        m * (b.y[i] * b.vz[i] - b.z[i] * b.vy[i]),
        m * (b.z[i] * b.vx[i] - b.x[i] * b.vz[i]),
        m * (b.x[i] * b.vy[i] - b.y[i] * b.vx[i]),
    ]
}

/// Total angular momentum of a pair: both orbital terms plus both spin
/// terms. Callers snapshot this before an inelastic event and rebalance
/// the difference into spin afterward, so `L` is conserved to round-off
/// across merges, bounces, and hit-and-run stripping.
pub(super) fn pair_l(b: &Bodies, i: usize, j: usize) -> f64 {
    l_orb(b, i) + l_orb(b, j) + b.spin[i] + b.spin[j]
}

/// Full vector form of `pair_l`.
pub(super) fn pair_l_vec(b: &Bodies, i: usize, j: usize) -> [f64; 3] {
    let a = l_orb_vec(b, i);
    let c = l_orb_vec(b, j);
    let si = b.spin_vec(i);
    let sj = b.spin_vec(j);
    [
        a[0] + c[0] + si[0] + sj[0],
        a[1] + c[1] + si[1] + sj[1],
        a[2] + c[2] + si[2] + sj[2],
    ]
}

/// Pair angular momentum about the pair's barycentre: the relative orbital
/// term `μ (r_rel × v_rel)` plus both spins.
///
/// Unlike `pair_l_vec`, this does not subtract two ~10⁴-sized heliocentric
/// terms, so the post-impact spin direction is trustworthy. That is what the
/// Moon-forming scenario's disk plane needs (the AGENTS.md rule: derive the
/// plane from the impact only in a pair-relative frame).
pub(super) fn pair_rel_l_vec(b: &Bodies, i: usize, j: usize) -> [f64; 3] {
    let mtot = b.m[i] + b.m[j];
    let mu = b.m[i] * b.m[j] / mtot;
    let r = [b.x[j] - b.x[i], b.y[j] - b.y[i], b.z[j] - b.z[i]];
    let v = [b.vx[j] - b.vx[i], b.vy[j] - b.vy[i], b.vz[j] - b.vz[i]];
    let si = b.spin_vec(i);
    let sj = b.spin_vec(j);
    [
        mu * (r[1] * v[2] - r[2] * v[1]) + si[0] + sj[0],
        mu * (r[2] * v[0] - r[0] * v[2]) + si[1] + sj[1],
        mu * (r[0] * v[1] - r[1] * v[0]) + si[2] + sj[2],
    ]
}

/// Keep a planet's stored pole aligned with its spin after a collision.
fn align_pole(b: &mut Bodies, i: usize) {
    if b.pole[i].is_none() {
        return;
    }
    let v = b.spin_vec(i);
    let len = v[0].hypot(v[1]).hypot(v[2]);
    if len.is_finite() && len > 0.0 {
        b.pole[i] = Some([v[0] / len, v[1] / len, v[2] / len]);
    }
}

/// Cap a body's spin at the strengthless rotational-breakup limit, shedding the
/// excess as an equatorial debris pair.
///
/// A merge or a hit-and-run dumps the whole angular-momentum imbalance into the
/// survivor's spin, which can exceed what self-gravity can hold. The excess is
/// removed from the spin and given to two fragments at `±r e1` with opposite
/// tangential velocities: their relative orbital angular momentum is exactly the
/// excess and their linear momenta cancel, so mass, momentum and `L` are all
/// conserved.
///
/// The pair is only appended when two body slots are free. At the `MAX_BODIES`
/// cap the survivor is still clamped to the breakup limit, but the excess is
/// dropped rather than growing the storage past the documented hard cap.
pub(super) fn cap_spin(b: &mut Bodies, i: usize, spawns: &mut Vec<Spawn>) {
    let free = room(b, spawns.len());
    shed_excess_spin(b, i, spawns, free);
}

/// Body of `cap_spin` with the slot budget explicit, so the cap behaviour can
/// be tested without materialising `MAX_BODIES` bodies.
pub(super) fn shed_excess_spin(
    b: &mut Bodies,
    i: usize,
    spawns: &mut Vec<Spawn>,
    free_slots: usize,
) {
    if !is_impact_body(b.kind[i]) || !(b.m[i] > 0.0) || !(b.r[i] > 0.0) {
        return;
    }
    let density = density_gcc(b, i);
    let mf = (0.02 * b.m[i]).max(DEBRIS_MIN_MASS_FLOOR);
    if b.m[i] - 2.0 * mf <= 0.0 {
        return;
    }
    let m_final = b.m[i] - 2.0 * mf;
    let r_final = radius_from_density(m_final, density.max(1e-6));
    let s = b.spin_vec(i);
    let mag = s[0].hypot(s[1]).hypot(s[2]);
    // The cap is evaluated at the *post-shedding* mass: the remnant left behind
    // is slightly smaller, so a cap computed from the old radius would leave the
    // survivor a few percent above breakup.
    let cap = breakup_spin(m_final, r_final, density);
    if !(cap > 0.0) || !(mag > cap) || !mag.is_finite() {
        return;
    }
    let keep = cap / mag;
    b.set_spin_vec(i, [s[0] * keep, s[1] * keep, s[2] * keep]);
    // The hard body cap wins over shedding: the spin is clamped above, and the
    // excess is dropped rather than growing the storage past MAX_BODIES.
    if free_slots < 2 {
        return;
    }
    let excess = [
        s[0] * (1.0 - keep),
        s[1] * (1.0 - keep),
        s[2] * (1.0 - keep),
    ];
    let el = excess[0].hypot(excess[1]).hypot(excess[2]);
    if !(el > 0.0) || !el.is_finite() {
        return;
    }
    let n = [excess[0] / el, excess[1] / el, excess[2] / el];
    let a = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let mut e1 = [
        a[1] * n[2] - a[2] * n[1],
        a[2] * n[0] - a[0] * n[2],
        a[0] * n[1] - a[1] * n[0],
    ];
    let l = e1[0].hypot(e1[1]).hypot(e1[2]).max(1e-12);
    e1 = [e1[0] / l, e1[1] / l, e1[2] / l];
    let e2 = [
        n[1] * e1[2] - n[2] * e1[1],
        n[2] * e1[0] - n[0] * e1[2],
        n[0] * e1[1] - n[1] * e1[0],
    ];
    let r = 2.5 * r_final;
    let v = el / (2.0 * mf * r).max(1e-30);
    for sign in [1.0f64, -1.0] {
        spawns.push(Spawn {
            x: b.x[i] + sign * r * e1[0],
            y: b.y[i] + sign * r * e1[1],
            z: b.z[i] + sign * r * e1[2],
            vx: b.vx[i] + sign * v * e2[0],
            vy: b.vy[i] + sign * v * e2[1],
            vz: b.vz[i] + sign * v * e2[2],
            m: mf,
            kind: BodyKind::Planet,
            origin: BodyOrigin::ImpactDebris,
            class: b.class[i],
            bulk_density: density,
            core_frac: b.core_frac_of(i),
            temp_k: b.temp_k[i],
            name: None,
        });
    }
    b.set_mass(i, m_final);
    b.r[i] = r_final;
    b._px[i] = b.x[i];
    b._py[i] = b.y[i];
    b._pz[i] = b.z[i];
}

/// Density of a sphere with Earth's mass at Earth's radius, in simulation
/// units (M⊕/Gm³) — the reference used by `q_star_rd`.
///
/// `EARTH_RHO_GCC` is a g/cm³ *ratio* reference only: converting it to sim
/// units needs the MASS_KG/LEN_KM factors, which cancel exactly in
/// `1 / ((4/3)πR³)` because that sphere is one Earth mass by construction.
/// Using the raw g/cm³ number here instead evaluates `0.8πρGR²` at a 1 g/cm³
/// sphere of radius 1.77 R⊕, which understates every `Q*_D` by 1.77×.
pub(super) fn rho1_sim() -> f64 {
    1.0 / (4.0 / 3.0 * std::f64::consts::PI * R_EARTH_GM.powi(3))
}

/// Fraction of the smaller body's volume that overlaps the larger one at
/// impact parameter `bb`. `1.0` once the smaller sphere is fully engulfed
/// (`l ≥ 2·rp`), smoothly decaying to `0` at grazing (`bb → 1`). The
/// analytic form is the spherical-cap volume normalised to `1` at full
/// overlap; using it (rather than a step) is what makes oblique impacts
/// erode less than head-on ones.
pub(super) fn interact_frac(rt: f64, rp: f64, bb: f64) -> f64 {
    // `rp` must be the *smaller* sphere: the cap formula normalises by its
    // volume. A more massive body is not always the larger one (an icy
    // impactor can be bigger than a denser target), so sort by radius instead
    // of assuming the mass order implies it.
    let (rt, rp) = if rt >= rp { (rt, rp) } else { (rp, rt) };
    let l = (rt + rp) * (1.0 - bb);
    if l <= 0.0 {
        return 0.0;
    }
    if l >= 2.0 * rp {
        return 1.0;
    }
    (3.0 * rp * l * l - l * l * l) / (4.0 * rp * rp * rp)
}

/// Specific disruption energy `Q*_RD` for the gravity regime, following
/// Stewart & Leinhardt: the energy per unit mass needed to disperse half
/// the target. Scales with the target's surface gravity × radius
/// (`∝ rc1²`) and with the impactor-to-target mass ratio `γ` via
/// `(1 + γ)² / 4γ`.
///
/// This Earth-density form is kept as the pure reference used by the
/// regression tests. The live collision path uses [`q_star_d`], which
/// replaces the reference density and adds the strength regime.
pub(super) fn q_star_rd(m_tot: f64, gamma: f64) -> f64 {
    q_star_gravity(m_tot, EARTH_RHO_GCC, gamma)
}

/// Gravity-regime disruption energy for a target of mass `m_target` and bulk
/// density `rho_gcc`.
fn q_star_gravity(m_target: f64, rho_gcc: f64, gamma: f64) -> f64 {
    if !(m_target > 0.0) || !(rho_gcc > 0.0) || !(gamma > 0.0) {
        return 0.0;
    }
    let pi = std::f64::consts::PI;
    let rho1 = rho1_sim() * (rho_gcc / EARTH_RHO_GCC).max(1e-6);
    let rc1 = (3.0 * m_target / (4.0 * pi * rho1)).cbrt();
    q_star_gravity_at(rho1, rc1, gamma)
}

/// Same gravity term at an explicit target radius. The live path uses the
/// body's actual radius; the mass-derived form above is the pure reference.
fn q_star_gravity_at(rho_sim: f64, r_target: f64, gamma: f64) -> f64 {
    if !(rho_sim > 0.0) || !(r_target > 0.0) || !(gamma > 0.0) {
        return 0.0;
    }
    let pi = std::f64::consts::PI;
    let q11 = LS_C_STAR * 0.8 * pi * rho_sim * G * r_target * r_target;
    // Leinhardt & Stewart (2012): the mass-ratio factor has the exponent
    // 2/(3·μ̄) − 1, which is about 0.80 and not 1.
    let ratio_factor = (gamma + 1.0).powi(2) / (4.0 * gamma);
    q11 * ratio_factor.powf(2.0 / (3.0 * LS_MU_BAR) - 1.0)
}

/// Strength-regime disruption energy for target `i`, in simulation units.
///
/// The reference values are specific energies at a 1 km radius. Porosity
/// weakens a body and the `r^-0.5` size term makes small bodies stronger per
/// unit mass. Gas/ice giants are treated as strengthless.
fn q_star_strength(b: &Bodies, i: usize) -> f64 {
    let rho = b.bulk_density[i];
    if !(rho > 0.0) || !b.r[i].is_finite() || b.r[i] <= 0.0 {
        return 0.0;
    }
    if b.m[i] >= 10.0 && rho < 2.5 {
        return 0.0;
    }
    let (q_ref, rho_solid) = match b.class[i] {
        BodyClass::C => (Q_STRENGTH_CARBON_JKG, 1.8),
        BodyClass::S => (Q_STRENGTH_STONY_JKG, 3.0),
        BodyClass::M => (Q_STRENGTH_METAL_JKG, 7.5),
        BodyClass::V => (Q_STRENGTH_BASALT_JKG, 3.0),
        BodyClass::Icy => (Q_STRENGTH_ICE_JKG, 0.95),
        BodyClass::Rocky => (Q_STRENGTH_ROCKY_JKG, 3.3),
    };
    let porosity = (1.0 - rho / rho_solid).clamp(0.0, 0.8);
    let r_km = (b.r[i] * LEN_KM).max(1e-6);
    let j_per_kg =
        q_ref * r_km.powf(-Q_STRENGTH_SIZE_EXP) * (1.0 - STRENGTH_POROSITY_LOSS * porosity);
    let v_unit = LEN_KM * 1000.0 / time_unit_s();
    j_per_kg / (v_unit * v_unit)
}

/// Combined strength-plus-gravity disruption energy for the live collision
/// path. The target is the more massive body `big`, `small` the impactor.
pub(super) fn q_star_d(b: &Bodies, big: usize, small: usize) -> f64 {
    let gamma = b.m[small] / b.m[big];
    let rho = density_gcc(b, big);
    let rho_sim = rho1_sim() * (rho / EARTH_RHO_GCC).max(1e-6);
    q_star_gravity_at(rho_sim, b.r[big], gamma) + q_star_strength(b, big)
}

/// Draw `n` fragment masses from a collisional-cascade distribution spanning
/// `FRAG_DYN_RANGE` (largest / smallest mass), then rescale so the total is
/// exactly `md`. Inverse-CDF sampling; the single rescale means the masses sum
/// to `md` to round-off.
///
/// `beta` is the cumulative *mass* exponent. `FRAG_SLOPE` is the cumulative
/// *size* slope (see its docs), so with `m ∝ D³` the population has
/// `N(>m) ∝ m^-(FRAG_SLOPE/3)` and `dN/dm ∝ m^-(1 + FRAG_SLOPE/3)`. Because
/// `beta < 1` there is no finite mean per draw, which is why
/// `ad_frag_masses_sum_and_skew` measures the spread across many draws.
pub(super) fn frag_masses(rng: &mut XorShift, n: usize, md: f64) -> Vec<f64> {
    // Cumulative mass exponent: `FRAG_SLOPE` is the size slope and m ∝ D³.
    let beta = FRAG_SLOPE / 3.0;
    let hi = FRAG_DYN_RANGE.powf(-beta);
    let mut v: Vec<f64> = (0..n)
        .map(|_| (1.0 - rng.next_f64() * (1.0 - hi)).powf(-1.0 / beta))
        .collect();
    let sum: f64 = v.iter().sum();
    for m in v.iter_mut() {
        *m *= md / sum;
    }
    v
}

/// Unit contact normal of a grazing pair: from the relative position `d` and
/// relative velocity `v`, the point of closest approach lies at perpendicular
/// offset `h` from the velocity line, and the sphere of radius `rr` is touched
/// where the line enters it. Falls back to any perpendicular for a head-on hit.
pub(super) fn contact_normal(
    dx: f64,
    dy: f64,
    dz: f64,
    vx: f64,
    vy: f64,
    vz: f64,
    rr: f64,
) -> (f64, f64, f64) {
    let v = (vx * vx + vy * vy + vz * vz).sqrt().max(1e-12);
    let (ux, uy, uz) = (vx / v, vy / v, vz / v);
    let along = dx * ux + dy * uy + dz * uz;
    let (hx, hy, hz) = (dx - along * ux, dy - along * uy, dz - along * uz);
    let d = (hx * hx + hy * hy + hz * hz).sqrt();
    let (hux, huy, huz) = if d > 1e-12 {
        (hx / d, hy / d, hz / d)
    } else {
        let pn = (ux * ux + uy * uy).sqrt();
        if uz == 0.0 {
            (-uy, ux, 0.0)
        } else if pn > 1e-12 {
            (-uy / pn, ux / pn, 0.0)
        } else {
            (1.0, 0.0, 0.0)
        }
    };
    let s = (rr * rr - d * d).max(0.0).sqrt();
    (
        (d * hux - s * ux) / rr,
        (d * huy - s * uy) / rr,
        (d * huz - s * uz) / rr,
    )
}

/// Grazing, non-merging encounter: the small body keeps (most of) its mass
/// and continues roughly along its incoming direction, deflected by the
/// usual inelastic impulse. `bb` sets the stripped fraction through
/// `interact_frac`, and `(nn)` is the contact normal at closest approach.
///
/// Angular momentum is conserved by dumping the post-event imbalance into
/// the larger body's spin (capped at breakup by `cap_spin`). No immunity is
/// granted: the pair leaves the contact point separating, and `collide`
/// already ignores a separating overlap, so a later re-encounter is a real
/// second impact rather than a suppressed one.
pub(super) fn hit_and_run(
    b: &mut Bodies,
    big: usize,
    small: usize,
    rr: f64,
    bb: f64,
    ratio: f64,
    // From `impact_table::hit_run_params`; the fixed constants are the
    // out-of-wedge fallback selected by `collide`.
    loss_frac: f64,
    restitution_base: f64,
    // Bulk density of the material a hit-and-run strips. This is the
    // impactor's *surface* density: mantle for a rocky body, its own bulk for
    // an icy one. Using a fixed mantle density for every impactor drove an icy
    // remnant's density negative (clamped to 1e-6 g/cc, which inflated it to
    // tens of planet radii).
    small_surface: f64,
    spawns: &mut Vec<Spawn>,
) {
    mark_energy(b);
    let l_before = pair_l_vec(b, big, small);
    let (dx, dy, dz) = (
        b.x[small] - b.x[big],
        b.y[small] - b.y[big],
        b.z[small] - b.z[big],
    );
    let (vx, vy, vz) = (
        b.vx[small] - b.vx[big],
        b.vy[small] - b.vy[big],
        b.vz[small] - b.vz[big],
    );
    let (nx, ny, nz) = contact_normal(dx, dy, dz, vx, vy, vz, rr);
    let vn = vx * nx + vy * ny + vz * nz;
    let (mb, ms) = (b.m[big], b.m[small]);
    let mtot = mb + ms;
    if vn < 0.0 {
        // The grazing-impact suites this branch is calibrated on quote a
        // restitution of 0.3-0.5, and `hit_run_params` carries that value.
        // The speed-dependent `restitution` used for rubble bounces would
        // collapse it to ~0.1 here: the branch only fires above
        // `HIT_RUN_VEL_RATIO` (1.2 v_esc), where its `1/(1+x²)` damping is at
        // its strongest. Use the calibrated value; a dissipative bounce would
        // leave the pair barely separating and invite an immediate re-merge.
        let e = restitution_base.clamp(0.0, 1.0);
        let dv = -(1.0 + e) * vn;
        b.vx[small] += mb / mtot * dv * nx;
        b.vy[small] += mb / mtot * dv * ny;
        b.vz[small] += mb / mtot * dv * nz;
        b.vx[big] -= ms / mtot * dv * nx;
        b.vy[big] -= ms / mtot * dv * ny;
        b.vz[big] -= ms / mtot * dv * nz;
    }
    let alpha = interact_frac(b.contact_r(big), b.contact_r(small), bb);
    let mut mt = (loss_frac * alpha * ms).min(0.5 * ms);
    if ms - mt < DEBRIS_MIN_MASS_FLOOR {
        mt = (ms - DEBRIS_MIN_MASS_FLOOR).max(0.0);
    }
    if mt > 0.0 {
        // Strip `mt` of the small body's mass and hand it to the big one,
        // shifting the pair's centre of mass so the surviving positions
        // stay consistent with the new mass ratio.
        let nb = mb + mt;
        let (fc_b, fc_s) = (b.core_frac_of(big), b.core_frac_of(small));
        let cx0 = (mb * b.x[big] + ms * b.x[small]) / mtot;
        let cy0 = (mb * b.y[big] + ms * b.y[small]) / mtot;
        let cx1 = (nb * b.x[big] + (ms - mt) * b.x[small]) / mtot;
        let cy1 = (nb * b.y[big] + (ms - mt) * b.y[small]) / mtot;
        let cz0 = (mb * b.z[big] + ms * b.z[small]) / mtot;
        let cz1 = (nb * b.z[big] + (ms - mt) * b.z[small]) / mtot;
        for k in [big, small] {
            b.x[k] += cx0 - cx1;
            b.y[k] += cy0 - cy1;
            b.z[k] += cz0 - cz1;
            b._px[k] = b.x[k];
            b._py[k] = b.y[k];
            b._pz[k] = b.z[k];
        }
        b.vx[big] = (mb * b.vx[big] + mt * b.vx[small]) / nb;
        b.vy[big] = (mb * b.vy[big] + mt * b.vy[small]) / nb;
        b.vz[big] = (mb * b.vz[big] + mt * b.vz[small]) / nb;
        b.set_mass(big, nb);
        b.set_mass(small, ms - mt);
        // The stripped material is the impactor's surface layer. The big body
        // is diluted by it, the remnant is enriched in its remaining core.
        if b.kind[big] == BodyKind::Planet {
            b.core_frac[big] = (mb * fc_b / nb).clamp(0.0, 1.0);
            let rho = (mb * b.bulk_density[big] + mt * small_surface) / nb;
            b.bulk_density[big] = rho.max(1e-6);
            b.r[big] = b.radius_now(big);
        }
        if b.kind[small] == BodyKind::Planet && ms - mt > 0.0 {
            b.core_frac[small] = (ms * fc_s / (ms - mt)).clamp(0.0, 1.0);
            // Removing the body's own surface material leaves the remainder
            // denser (rock) or unchanged (ice); it can never be negative.
            let old = b.bulk_density[small].max(1e-3);
            let rho = (ms * old - mt * small_surface) / (ms - mt);
            b.bulk_density[small] = rho.clamp(1e-3, 2.0 * old);
            b.r[small] = b.radius_now(small);
        }
    }
    let l_after = pair_l_vec(b, big, small);
    b.add_spin_vec(
        big,
        [
            l_before[0] - l_after[0],
            l_before[1] - l_after[1],
            l_before[2] - l_after[2],
        ],
    );
    align_pole(b, big);
    cap_spin(b, big, spawns);
    promote_founder_name(b, big, ms);
    let (cx, cy) = (
        b.x[big] + nx * b.contact_r(big),
        b.y[big] + ny * b.contact_r(big),
    );
    b.stats.impacts += 1;
    b.stats.hit_runs += 1;
    let text = format!(
        "hit-and-run #{} × #{} at {:.1}× escape speed, b = {:.2}: {} moved to the heavy body",
        b.id[big],
        b.id[small],
        ratio,
        bb,
        mass_str(mt)
    );
    b.log(EventKind::Impact, text, cx, cy);
}

/// Inelastic restitution: the low-speed limit `base`, falling as the normal
/// impact speed rises. Porous/rubble bodies damp quickly; planets keep some
/// elasticity out to a few tenths of `v_esc`.
pub(super) fn restitution(vn: f64, v_esc: f64, base: f64) -> f64 {
    let x = vn.abs() / (RESTITUTION_V_REF * v_esc.max(1e-12));
    base / (1.0 + x * x)
}

/// Inelastic bounce between two rubble-pile bodies at moderate relative
/// speed. Same contact geometry as `hit_and_run`, but no mass exchange —
/// both bodies get equal-and-opposite impulses scaled by mass, and the
/// resulting angular-momentum discrepancy is split into spin so `L` is
/// preserved. Brief immunity so the pair cannot ping-pong every step.
pub(super) fn rubble_bounce(b: &mut Bodies, i: usize, j: usize, rr: f64) {
    let dx = b.x[j] - b.x[i];
    let dy = b.y[j] - b.y[i];
    let dz = b.z[j] - b.z[i];
    let dvx = b.vx[j] - b.vx[i];
    let dvy = b.vy[j] - b.vy[i];
    let dvz = b.vz[j] - b.vz[i];
    let (nx, ny, nz) = contact_normal(dx, dy, dz, dvx, dvy, dvz, rr);
    let vn = dvx * nx + dvy * ny + dvz * nz;
    if vn >= 0.0 {
        return;
    }

    mark_energy(b);
    let l_before = pair_l_vec(b, i, j);
    let (mi, mj) = (b.m[i], b.m[j]);
    let mtot = mi + mj;
    let v_esc = (2.0 * G * mtot / rr.max(1e-6)).sqrt();
    let dvn = -(1.0 + restitution(vn, v_esc, RUBBLE_BOUNCE_E)) * vn;
    b.vx[i] -= mj / mtot * dvn * nx;
    b.vy[i] -= mj / mtot * dvn * ny;
    b.vz[i] -= mj / mtot * dvn * nz;
    b.vx[j] += mi / mtot * dvn * nx;
    b.vy[j] += mi / mtot * dvn * ny;
    b.vz[j] += mi / mtot * dvn * nz;

    let after = pair_l_vec(b, i, j);
    let dl = [
        l_before[0] - after[0],
        l_before[1] - after[1],
        l_before[2] - after[2],
    ];
    b.add_spin_vec(i, [dl[0] * mi / mtot, dl[1] * mi / mtot, dl[2] * mi / mtot]);
    b.add_spin_vec(j, [dl[0] * mj / mtot, dl[1] * mj / mtot, dl[2] * mj / mtot]);
    align_pole(b, i);
    align_pole(b, j);

    let t_imm = b.time + RUBBLE_BOUNCE_IMMUNITY;
    b.imm[i] = t_imm;
    b.imm[j] = t_imm;

    b.stats.bounces += 1;
}

/// Which of `(i, j)` survives a merge. Higher-ranked kinds always win — a
/// black hole never becomes a planet — and ties are broken by mass, so
/// identity (and evolution history) sticks to the more massive / more
/// evolved body.
///
/// The one exception is a satellite and its own primary: a moon is a
/// `BodyKind::Planet` with a parent, so the kind ladder alone would let a
/// 2 km moon keep the identity of the dwarf planet it orbits, 10⁷ times its
/// mass. Pluto's moons do find their way back in — the block integrator does
/// not resolve the Pluto-Charon hierarchy well enough to hold a 20-day lunar
/// orbit for long (measured: `a` and `e` drift ~2 % per step in both the old
/// and the new spawner) — and losing Pluto to Styx is the wrong outcome.
/// Parent of body `k` from the parent cache when it is usable, otherwise the
/// uncached scan. `inside_common_roche` already reads the cache, so this keeps
/// one rule for the collision model; the cache is refreshed at most every 100
/// steps and a moon's parent only changes when it crosses a Hill sphere.
#[inline]
fn parent_of(b: &Bodies, k: usize) -> Option<usize> {
    if b.parent_cache_valid && b.parent_cache.len() == b.len() {
        b.parent_cache[k]
    } else {
        find_parent(b, k)
    }
}

pub(super) fn pick_survivor(b: &Bodies, i: usize, j: usize) -> (usize, usize) {
    // The protolunar embryo is the coalescence nucleus of the Moon-forming
    // disk. It is deliberately released small and grows by absorbing tracers
    // that are individually heavier, so the mass rule below would hand the
    // identity to a tracer and the assembled Moon would lose its name and
    // origin. Worse, `find_parent` reads the tracer in contact as the embryo's
    // "host" (it is heavier and touching), so the parent rule would fire too.
    // The nucleus wins against anything smaller than planet scale; a real
    // planet still absorbs it, because a Moon that falls into Earth must not
    // survive.
    let emb_i = b.origin[i] == BodyOrigin::MoonEmbryo;
    let emb_j = b.origin[j] == BodyOrigin::MoonEmbryo;
    if emb_i != emb_j {
        let (emb, other) = if emb_i { (i, j) } else { (j, i) };
        if b.m[other] < MOON_NUCLEUS_MAX_MASS {
            return (emb, other);
        }
    }
    if parent_of(b, i) == Some(j) {
        return (j, i);
    }
    if parent_of(b, j) == Some(i) {
        return (i, j);
    }
    // Every resolved fragment is created as `BodyKind::Planet` regardless of
    // its mass, so the kind ladder below would let a pebble-sized tracer keep
    // the identity of a dwarf planet it hits. For two impact bodies the more
    // massive one wins; the ladder only orders stars/remnants against planets.
    // (The parent rule above already protects the Moon embryo's nucleus.)
    if is_impact_body(b.kind[i]) && is_impact_body(b.kind[j]) {
        return if b.m[i] >= b.m[j] { (i, j) } else { (j, i) };
    }
    let rank = |k: usize| match b.kind[k] {
        BodyKind::BlackHole => 6,
        BodyKind::NeutronStar => 5,
        BodyKind::WhiteDwarf => 4,
        BodyKind::Star => 3,
        BodyKind::BrownDwarf => 2,
        BodyKind::Planet => 1,
        BodyKind::DwarfPlanet => 0,
    };
    let (ri, rj) = (rank(i), rank(j));
    if ri != rj {
        return if ri > rj { (i, j) } else { (j, i) };
    }
    if b.m[i] >= b.m[j] { (i, j) } else { (j, i) }
}

/// Spawn capacity left under `cap`, counting pending spawns but not bodies
/// already marked dead in this pass.
///
/// `b.len()` still includes the dead until `compact`, so a full scene would
/// under-report its free slots by exactly the number of bodies merged earlier
/// in the same pass. The live-count scan is only paid when the scene is close
/// enough to the cap for it to matter.
pub(super) fn room_with_cap(b: &Bodies, pending: usize, cap: usize) -> usize {
    let len = b.len();
    if len + pending < cap {
        return cap - len - pending;
    }
    let live = len - b.dead.iter().take(len).filter(|&&d| d).count();
    cap.saturating_sub(live + pending)
}

/// Remaining spawn capacity under the hard body cap.
pub(super) fn room(b: &Bodies, pending: usize) -> usize {
    room_with_cap(b, pending, MAX_BODIES)
}

/// A body below this mass (M⊕) is disk rubble, not a planet: the protolunar
/// embryo keeps its identity when it absorbs one (see `pick_survivor`). It is
/// `RUBBLE_PROMOTE_MASS` — planet scale — because a disk oligarch can grow to
/// several lunar masses before it hits the embryo, and the completion's top-up
/// deliberately feeds such clumps to the Moon. A real planet (Earth, 0.95 M⊕)
/// is far above it and still absorbs the Moon.
pub(super) const MOON_NUCLEUS_MAX_MASS: f64 = RUBBLE_PROMOTE_MASS;

/// Origin tag of a merged body. Two debris stay debris, two belt bodies
/// stay in the belt, two comets stay a comet, and likewise within the
/// Centaur or NEO population — so debris discs, belts and the scattered
/// populations keep their classification across gentle merges. Mixed
/// origins promote to `Spawned`, i.e. a regular body.
pub(super) fn combine_origin(keep: BodyOrigin, kill: BodyOrigin) -> BodyOrigin {
    // The protolunar embryo keeps its identity when it absorbs disk rubble or
    // anything else: it is the nucleus the Moon grows from (see
    // `pick_survivor`), and losing the tag would break the scenario's
    // completion pass.
    if keep == BodyOrigin::MoonEmbryo || kill == BodyOrigin::MoonEmbryo {
        return BodyOrigin::MoonEmbryo;
    }
    if (keep.is_rubble() && kill.is_rubble())
        || (keep.is_belt() && kill.is_belt())
        || (keep.is_comet() && kill.is_comet())
        || (keep == BodyOrigin::Centaur && kill == BodyOrigin::Centaur)
        || (keep == BodyOrigin::NearEarth && kill == BodyOrigin::NearEarth)
        || (keep == BodyOrigin::Damocloid && kill == BodyOrigin::Damocloid)
        || (keep == BodyOrigin::IrregularMoon && kill == BodyOrigin::IrregularMoon)
    {
        keep
    } else {
        BodyOrigin::Spawned
    }
}

/// Merge `kill` into `keep`, conserving mass, momentum, and angular
/// momentum. Walks the full stellar-evolution ladder (star ↔ brown dwarf
/// ↔ planet ↔ white dwarf ↔ neutron star) and preserves a mass-weighted
/// fraction of the survivor's main-sequence age across the merge.
///
/// Returns the (pre-compaction) index of the survivor; the killed body is
/// marked dead but left in place for the next `compact`. `silent` suppresses
/// the log entry for intermediate merges inside a fragmentation
/// event — `collide` pops the spurious entry and re-emits its own.
pub(super) fn merge_impl(b: &mut Bodies, i: usize, j: usize, silent: bool) -> usize {
    mark_energy(b);
    let (keep, kill) = pick_survivor(b, i, j);
    let total = b.m[keep] + b.m[kill];
    let (cx, cy, _cz) = merge_motion(b, keep, kill, total);

    let verb = if b.kind[keep] != BodyKind::Planet && b.kind[kill] == BodyKind::Planet {
        "fell into"
    } else {
        "merged into"
    };
    let text = format!("{} {} {}", tag(b, kill), verb, tag(b, keep));

    let keep_was_star = b.kind[keep] == BodyKind::Star;
    let keep_kind_before = b.kind[keep];
    let kill_kind = b.kind[kill];
    blend_age_and_density(b, keep, kill, total);
    // The post-shock temperature is a mass-weighted blend; the impact's shock
    // heating is applied by `collide` after the event has been resolved.
    b.temp_k[keep] = (b.m[keep] * b.temp_k[keep] + b.m[kill] * b.temp_k[kill]) / total.max(1e-30);
    b.set_mass(keep, total);
    b.origin[keep] = combine_origin(b.origin[keep], b.origin[kill]);
    if b.name[kill].as_deref() == Some("Moon") && b.origin[keep].is_rubble() {
        b.name[keep] = b.name[kill].take();
    }
    promote_by_mass(b, keep, cx, cy);
    climb_stellar_ladder(b, keep, cx, cy);
    if !matches!(b.kind[keep], BodyKind::Planet | BodyKind::DwarfPlanet) {
        b.pole[keep] = None;
    }
    reset_clocks_after_merge(b, keep, keep_was_star, keep_kind_before, kill_kind);
    b.r[keep] = b.radius_now(keep);

    b.dead[kill] = true;
    b.coalesce_counter[keep] = 0;

    b.stats.merges += 1;
    if !silent {
        b.log(EventKind::Merge, text, cx, cy);
    }
    keep
}

/// Move `keep` to the pair's centre of mass and momentum, and add the relative
/// orbital angular momentum about it to the survivor's spin. Returns the centre.
fn merge_motion(b: &mut Bodies, keep: usize, kill: usize, total: f64) -> (f64, f64, f64) {
    let cx = (b.m[keep] * b.x[keep] + b.m[kill] * b.x[kill]) / total;
    let cy = (b.m[keep] * b.y[keep] + b.m[kill] * b.y[kill]) / total;
    let cz = (b.m[keep] * b.z[keep] + b.m[kill] * b.z[kill]) / total;
    let cvx = (b.m[keep] * b.vx[keep] + b.m[kill] * b.vx[kill]) / total;
    let cvy = (b.m[keep] * b.vy[keep] + b.m[kill] * b.vy[kill]) / total;
    let cvz = (b.m[keep] * b.vz[keep] + b.m[kill] * b.vz[kill]) / total;

    // Reduce to the two-body problem: relative L about the centre of mass
    // becomes the survivor's spin contribution.
    let mu = b.m[keep] * b.m[kill] / total;
    let r = [
        b.x[kill] - b.x[keep],
        b.y[kill] - b.y[keep],
        b.z[kill] - b.z[keep],
    ];
    let v = [
        b.vx[kill] - b.vx[keep],
        b.vy[kill] - b.vy[keep],
        b.vz[kill] - b.vz[keep],
    ];
    let l_rel = [
        mu * (r[1] * v[2] - r[2] * v[1]),
        mu * (r[2] * v[0] - r[0] * v[2]),
        mu * (r[0] * v[1] - r[1] * v[0]),
    ];
    let rl = r[0] * v[1] - r[1] * v[0];
    // Keep the z arithmetic exactly as it was; add the new x/y components.
    let z = b.spin[keep] + (b.spin[kill] + mu * rl);
    b.set_spin_vec(
        keep,
        [
            b.spin_x[keep] + b.spin_x[kill] + l_rel[0],
            b.spin_y[keep] + b.spin_y[kill] + l_rel[1],
            z,
        ],
    );
    align_pole(b, keep);

    b.x[keep] = cx;
    b.y[keep] = cy;
    b.vx[keep] = cvx;
    b.vy[keep] = cvy;
    b.z[keep] = cz;
    b.vz[keep] = cvz;
    b._px[keep] = cx;
    b._py[keep] = cy;
    b._pz[keep] = cz;
    (cx, cy, cz)
}

/// Mass-weight the main-sequence age fraction and the bulk density.
///
/// The age fraction is clamped just below 1 so a nearly-departed star does not
/// immediately leave the MS after a merge. For dwarfs the same ratio is a valid
/// "fraction cooled" proxy; `reset_clocks_after_merge` overwrites it once the
/// survivor's final kind is known.
fn blend_age_and_density(b: &mut Bodies, keep: usize, kill: usize, total: f64) {
    let frac_age = |b: &Bodies, k: usize| -> f64 {
        let t = star_lifetime_gyr(BodyKind::Star, b.m_init[k]);
        if t.is_finite() && t > 0.0 {
            (b.age_gyr[k] / t).clamp(0.0, 0.99)
        } else {
            0.0
        }
    };
    let f = (frac_age(b, keep) * b.m[keep] + frac_age(b, kill) * b.m[kill]) / total;
    b.m_init[keep] += b.m_init[kill];
    // A star swallowing a planet, a brown dwarf or a compact remnant keeps its
    // evolutionary clock. The victim's age is not a main-sequence age and its
    // mass is negligible. The mass-weighted blend below clamps the survivor to
    // 0.99 of its MS lifetime, which would roll a post-MS star back to the
    // base of the giant branch (an AGB Sun swallowing a planet lost its whole
    // post-MS phase and re-ran it).
    if !(b.kind[keep] == BodyKind::Star && b.kind[kill] != BodyKind::Star) {
        b.age_gyr[keep] = f * star_lifetime_gyr(BodyKind::Star, b.m_init[keep]);
    }
    if matches!(b.kind[keep], BodyKind::Planet | BodyKind::DwarfPlanet) {
        // Compute the iron reservoir *before* the density blend: an unset
        // `core_frac` is derived from the body's current density, and blending
        // the density first would re-derive the survivor's core from the mixed
        // value (measured: a 4 % iron loss on the first merge).
        let fc = (b.m[keep] * b.core_frac_of(keep) + b.m[kill] * b.core_frac_of(kill)) / total;
        let rho = (b.m[keep] * b.bulk_density[keep] + b.m[kill] * b.bulk_density[kill]) / total;
        b.bulk_density[keep] = rho;
        b.core_frac[keep] = fc.clamp(0.0, 1.0);
    }
}

/// Mass-driven promotions of small bodies: rubble to planet, belt body to dwarf planet.
fn promote_by_mass(b: &mut Bodies, keep: usize, cx: f64, cy: f64) {
    if b.origin[keep].is_rubble() && b.m[keep] >= RUBBLE_PROMOTE_MASS {
        b.origin[keep] = BodyOrigin::Spawned;
        let text = format!("{} grew to planet mass", tag(b, keep));
        b.log(EventKind::Merge, text, cx, cy);
    }
    // The threshold is the same one `spawn` uses, so the two paths agree.
    if b.origin[keep].is_belt()
        && b.kind[keep] == BodyKind::Planet
        && classify_small_body(b.m[keep]) == BodyKind::DwarfPlanet
    {
        b.kind[keep] = BodyKind::DwarfPlanet;
    }
}

/// Stellar-evolution ladder. Each transition is followed by a `set_mass`
/// so the radius, density, and radius caching are recomputed against the
/// new kind; leaving a body just above a threshold on the wrong side of
/// the boundary would break later classification.
fn climb_stellar_ladder(b: &mut Bodies, keep: usize, cx: f64, cy: f64) {
    if b.kind[keep] == BodyKind::WhiteDwarf && b.m[keep] > WD_M_MAX {
        b.kind[keep] = BodyKind::NeutronStar;
        // Never more than the merged mass: a collapse does not create matter.
        b.set_mass(keep, b.m[keep].min(NS_M_MIN * 1.07));
        let text = format!("{} collapsed to neutron star", tag(b, keep));
        b.log(EventKind::Merge, text, cx, cy);
    }
    if b.kind[keep] == BodyKind::Star && b.m[keep] < STAR_M_MIN {
        b.kind[keep] = BodyKind::BrownDwarf;
        b.set_mass(keep, b.m[keep].max(BD_M_MIN));
    }
    if b.kind[keep] == BodyKind::BrownDwarf && b.m[keep] < BD_M_MIN {
        b.kind[keep] = BodyKind::Planet;
        b.bulk_density[keep] = default_bulk_density(BodyKind::Planet, b.m[keep]);
    }
    if b.kind[keep] == BodyKind::BrownDwarf && b.m[keep] >= STAR_M_MIN {
        b.kind[keep] = BodyKind::Star;
        let text = format!("{} ignited as a star", tag(b, keep));
        b.log(EventKind::Merge, text, cx, cy);
    }
}

/// Set the survivor's initial mass and age once its final kind is known.
fn reset_clocks_after_merge(
    b: &mut Bodies,
    keep: usize,
    keep_was_star: bool,
    keep_kind_before: BodyKind,
    kill_kind: BodyKind,
) {
    let kind_after = b.kind[keep];
    if kind_after == BodyKind::Star {
        if !keep_was_star {
            // A brown dwarf that just ignited is a brand-new zero-age star.
            b.m_init[keep] = b.m[keep];
            b.age_gyr[keep] = 0.0;
        }
        return;
    }
    b.m_init[keep] = b.m[keep];
    let same_kind = keep_kind_before == kind_after;
    // A dwarf that swallows a planet or a star keeps its cooling clock.
    // Two dwarfs merging, or a kind transition, restarts it.
    let swallowed_other = same_kind
        && kill_kind != kind_after
        && matches!(kind_after, BodyKind::WhiteDwarf | BodyKind::BrownDwarf);
    if !swallowed_other {
        b.age_gyr[keep] = if same_kind {
            0.0
        } else {
            default_age_gyr(kind_after)
        };
    }
}

/// Logged merge: emits an event. See `merge_impl`.
pub(super) fn merge(b: &mut Bodies, i: usize, j: usize) -> usize {
    merge_impl(b, i, j, false)
}

/// Resolve one detected pair. The branching order matters:
///
/// 1. Stars, brown dwarfs and compact remnants always merge; they do not
///    fragment or bounce in this model.
/// 2. Planet-class bodies (planets and dwarf planets) use the impact model:
///    rubble-pile pairs coalesce, bounce, or pass through depending on
///    relative speed.
/// 3. Fast, oblique impacts hit-and-run instead of merging.
/// 4. Slow, near-head-on impacts merge.
/// 5. Anything faster than the merge threshold falls through to the
///    Q*_RD-based disruption model, spawning fragments plus (optionally)
///    a circumplanetary disk.
/// Both bodies orbit the same planet-class parent inside their Roche limit,
/// where tides tear apart anything that sticks: collisions there bounce rather
/// than accrete, which is what lets a ring persist.
///
/// `has_embryo` is the pass-wide "a `MoonEmbryo` exists" flag. The staged Moon
/// path must not gas-stick its tracers, so the rubble branch needs it; hoisting
/// it out of this function turns an O(n) origin scan per pair into one scan per
/// collision pass.
///
/// Relative speed, in pair escape speeds, below which Roche-zone rubble bounces.
const ROCHE_BOUNCE_VRATIO: f64 = 200.0;

pub(super) fn inside_common_roche(b: &Bodies, i: usize, j: usize) -> bool {
    let (Some(Some(p)), Some(Some(q))) = (
        b.parent_cache.get(i).copied(),
        b.parent_cache.get(j).copied(),
    ) else {
        return false;
    };
    if p != q || p >= b.len() || is_host_kind(b.kind[p]) {
        return false;
    }
    let (dx, dy, dz) = (b.x[i] - b.x[p], b.y[i] - b.y[p], b.z[i] - b.z[p]);
    let d = (dx * dx + dy * dy + dz * dz).sqrt();
    d < disk_roche_limit(b, i, p).max(disk_roche_limit(b, j, p))
}

/// Planet-class bodies that participate in the impact model. Dwarf planets
/// are not star-like: a high-speed collision between two of them must be able
/// to fragment or bounce instead of always merging.
#[inline]
pub(super) fn is_impact_body(kind: BodyKind) -> bool {
    matches!(kind, BodyKind::Planet | BodyKind::DwarfPlanet)
}

/// The Moon-forming scenario's founder is named `Proto-Earth` while it
/// approaches; the giant impact is what makes it `Earth`.
///
/// The rename lives in `collide` because that is the only place that knows the
/// impact resolved and which body survived every branch (accretion disk, slow
/// merge, hit-and-run). The rule is inert for every other system: no spawner or
/// preset names a body `Proto-Earth`, and an impactor below
/// [`PROTO_EARTH_IMPACT_MIN`] is ignored so a stray asteroid cannot rename the
/// founder before Theia arrives.
fn promote_founder_name(b: &mut Bodies, survivor: usize, impactor_mass: f64) {
    if b.dead[survivor] || b.name[survivor].as_deref() != Some("Proto-Earth") {
        return;
    }
    if !(impactor_mass >= PROTO_EARTH_IMPACT_MIN) {
        return;
    }
    // Do not create a duplicate name (a reloaded save, or a user rename).
    if b.name.iter().any(|n| n.as_deref() == Some("Earth")) {
        return;
    }
    b.name[survivor] = Some("Earth".to_string());
}

pub(super) fn collide(
    b: &mut Bodies,
    i: usize,
    j: usize,
    spawns: &mut Vec<Spawn>,
    has_embryo: bool,
) {
    if !is_impact_body(b.kind[i]) || !is_impact_body(b.kind[j]) {
        merge(b, i, j);
        return;
    }
    // A rubble clump hitting a full planet merges. Letting the impact model
    // fragment the clump turns every disk-planet impact into an artificial
    // debris cascade; rubble-rubble pairs keep the merge/bounce rules below.
    if b.origin[i].is_rubble() != b.origin[j].is_rubble() {
        merge(b, i, j);
        return;
    }
    let (rvx, rvy, rvz) = (b.vx[j] - b.vx[i], b.vy[j] - b.vy[i], b.vz[j] - b.vz[i]);
    let vrel = (rvx * rvx + rvy * rvy + rvz * rvz).sqrt();
    let rr = (collision_radius(b, i) + collision_radius(b, j)).max(1e-6);
    let mtot = b.m[i] + b.m[j];
    let ratio = vrel / (2.0 * G * mtot / rr).sqrt();
    let bb = (impact_offset(b, i, j) / rr).clamp(0.0, 1.0);
    let (big, small) = if b.m[i] >= b.m[j] { (i, j) } else { (j, i) };
    // The rename checks the pre-collision impactor mass (the branch below may
    // strip it). This is the Moon-forming scenario's Proto-Earth → Earth rule.
    let m_impactor = b.m[small];
    // Iron reservoirs: the survivor keeps both cores minus the small share the
    // giant-impact ejecta carries. `merge` mass-weights them first.
    let total_core = b.core_frac_of(big) * b.m[big] + b.core_frac_of(small) * b.m[small];
    // The ejecta comes from the outer layers, so each parent contributes its
    // surface material: silicate mantle for a rocky planet, its own bulk for an
    // icy body.
    let big_surface = if b.class[big] == BodyClass::Rocky {
        MANTLE_DENSITY_GCC
    } else {
        b.bulk_density[big]
    };
    let small_surface = if b.class[small] == BodyClass::Rocky {
        MANTLE_DENSITY_GCC
    } else {
        b.bulk_density[small]
    };

    // A pair already in contact and moving apart was just resolved (a bounce
    // or a hit-and-run leaves it at the contact point). Re-resolving it would
    // strip or merge a pair that is separating.
    let (nx, ny, nz) = contact_normal(
        b.x[j] - b.x[i],
        b.y[j] - b.y[i],
        b.z[j] - b.z[i],
        rvx,
        rvy,
        rvz,
        rr,
    );
    if rvx * nx + rvy * ny + rvz * nz > 0.0 {
        return;
    }

    if b.origin[i].is_rubble() && b.origin[j].is_rubble() {
        // A pair of rubble-pile bodies never fragments. Their mutual escape
        // speed is set by their tiny masses, so the impact model's
        // "relative speed × escape speed" test reads ordinary disk shear as a
        // catastrophic collision: a circumplanetary disk would turn itself
        // into a fragment cascade, and nothing here damps it (there is no gas
        // and no strength model). Rubble merges when it is slow and bounces
        // when it is fast; the unresolved part of a real cascade is what the
        // `dust` field models. Inside a planet's Roche limit nothing sticks at
        // all — the ejection speeds are low enough that accretion there would
        // be an artefact.
        let host = b.parent_cache.get(i).copied().flatten();
        let shared_host = host.filter(|&h| b.parent_cache.get(j).copied().flatten() == Some(h));
        let gas_disk = b.disk_gas_until.is_finite()
            && b.time < b.disk_gas_until
            && b.moon_seed.is_none()
            && !has_embryo
            && shared_host.is_some();
        if ratio < ROCHE_BOUNCE_VRATIO && inside_common_roche(b, i, j) {
            rubble_bounce(b, i, j, rr);
            return;
        }
        if gas_disk {
            // Gas-assisted capture. The mutual-escape test alone would bounce
            // every contact in a resolved disk: a tracer stands for an
            // unresolved pebble/clump population and its own escape speed is
            // far below the local orbital shear. A contact below a shear-scale
            // speed sticks with a probability; the gas cools the bounces, so
            // the disk coagulates into the Moon instead of grinding itself up.
            let h = shared_host.unwrap();
            let dx = b.x[i] - b.x[h];
            let dy = b.y[i] - b.y[h];
            let dz = b.z[i] - b.z[h];
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            let vk = if r > 0.0 {
                (G * b.m[h] / r).sqrt()
            } else {
                0.0
            };
            let slow = vk > 0.0 && vrel < RUBBLE_STICK_VK_FRAC * vk;
            let mut rng = collision_rng(b.id[i], b.id[j], b.time);
            if (ratio < RUBBLE_COALESCE_VRATIO || slow) && rng.next_f64() < RUBBLE_STICK_PROB {
                merge(b, i, j);
                b.stats.coalesces += 1;
            } else {
                rubble_bounce(b, i, j, rr);
            }
            return;
        }
        if ratio < RUBBLE_COALESCE_VRATIO {
            merge(b, i, j);
            b.stats.coalesces += 1;
        } else {
            rubble_bounce(b, i, j, rr);
        }
        return;
    }

    // Accretion→erosion ramp: below the merge boundary the outcome is a clean
    // merge; across the next `MERGE_BLEND` fraction of it, the resolved ejecta
    // ramps from zero to the full modelled value. That removes the cliff at
    // `MERGE_VEL_RATIO` without moving where a slow impact merges.
    let boundary = MERGE_VEL_RATIO * (1.0 - MERGE_B_WEIGHT * bb * bb);
    let w = if !(boundary > 0.0) || ratio <= boundary {
        0.0
    } else {
        let u = ((ratio - boundary) / (boundary * MERGE_BLEND)).clamp(0.0, 1.0);
        u * u * (3.0 - 2.0 * u)
    };
    // Impact-energy budget, computed once from the more fragile body: the
    // outcome is a function of `(x, b)`, not of a hard speed threshold.
    let d = impact_outcome(b, big, small, bb, vrel, mtot, ratio, spawns.len(), w);
    // Encounter telemetry. Both bodies are still alive here; `l_pair` is the
    // pair-relative angular momentum the scenario's disk plane is derived from.
    let v_esc = (2.0 * G * mtot / rr).sqrt();
    let v_inf = (vrel * vrel - v_esc * v_esc).max(0.0).sqrt();
    let mut record = ImpactRecord {
        time: b.time,
        id_a: b.id[i],
        id_b: b.id[j],
        m_a: b.m[i],
        m_b: b.m[j],
        b_contact: bb,
        b_inf: (v_inf > 0.0).then(|| bb * vrel / v_inf),
        v_contact: vrel,
        v_inf,
        v_esc,
        ratio,
        q: d.q,
        q_star_big: d.q_big,
        q_star_small: d.q_small,
        x_big: d.x_big,
        x_small: d.x_small,
        branch: ImpactBranch::Merge,
        m_disk: d.m_disk + d.m_inner,
        m_eroded: d.m_erode,
        m_ejected: d.m_ejected + d.m_inner,
        e_heat: 0.0,
        l_pair: pair_rel_l_vec(b, big, small),
        l_disk: [0.0; 3],
        l_spin: [0.0; 3],
        l_disk_frac_target: d.l_disk_frac,
    };
    fn finish_record(b: &mut Bodies, rec: &ImpactRecord, survivor: usize) {
        let mut out = *rec;
        out.l_spin = b.spin_vec(survivor);
        b.last_impact = Some(out);
    }
    if b.m[small] < 4.0 * DEBRIS_MIN_MASS_FLOOR {
        let rem = merge(b, i, j);
        cap_spin(b, rem, spawns);
        finish_record(b, &record, rem);
        return;
    }
    // Grazing-wedge criterion from the published hit-and-run suites; the
    // fixed constants are the fallback outside the calibrated wedge.
    let (b_crit, strip_frac, rest_base, x_crit) = impact_table::hit_run_params(
        b.m[small] / b.m[big],
        ratio,
    )
    .unwrap_or((HIT_RUN_B, HIT_RUN_LOSS, HIT_RUN_RESTITUTION, X_HIT_RUN_MAX));
    if bb > b_crit && ratio > HIT_RUN_VEL_RATIO && d.x < x_crit {
        hit_and_run(
            b,
            big,
            small,
            rr,
            bb,
            ratio,
            strip_frac,
            rest_base,
            small_surface,
            spawns,
        );
        record.branch = ImpactBranch::HitAndRun;
        record.m_disk = 0.0;
        finish_record(b, &record, big);
        return;
    }
    if w <= 0.0 {
        let rem = merge(b, i, j);
        cap_spin(b, rem, spawns);
        promote_founder_name(b, rem, m_impactor);
        finish_record(b, &record, rem);
        return;
    }
    if d.n_fragments < 2 || d.m_ejected < DEBRIS_MIN_MASS_FLOOR {
        let rem = merge(b, i, j);
        cap_spin(b, rem, spawns);
        promote_founder_name(b, rem, m_impactor);
        finish_record(b, &record, rem);
        return;
    }

    // The spin bookkeeping stays heliocentric so the collision's total L is
    // conserved to round-off. The pair-relative direction is recorded
    // separately: it is the trustworthy post-impact pole for the Moon-forming
    // scenario's disk plane (the heliocentric difference is not).
    // The impact's dissipated energy is a *pair-frame* quantity. `e_pre` is the
    // pair's own mechanical energy and the products are measured in the pair's
    // barycentric frame below, so the ledger does not book the ejecta's change
    // of heliocentric orbit as heat (see `pair_internal_energy`).
    let e_pre = pair_internal_energy(b, i, j);
    let mtot0 = b.m[i] + b.m[j];
    let cmv = [
        (b.m[i] * b.vx[i] + b.m[j] * b.vx[j]) / mtot0.max(1e-30),
        (b.m[i] * b.vy[i] + b.m[j] * b.vy[j]) / mtot0.max(1e-30),
        (b.m[i] * b.vz[i] + b.m[j] * b.vz[j]) / mtot0.max(1e-30),
    ];
    let l_before = pair_l_vec(b, i, j);
    let l_dir = pair_rel_l_vec(b, i, j);
    let ln = l_dir[0].hypot(l_dir[1]).hypot(l_dir[2]);
    if ln.is_finite() && ln > 0.0 {
        b.last_impact_l_dir = [l_dir[0] / ln, l_dir[1] / ln, l_dir[2] / ln];
    }
    let rel_pos = (b.x[j] - b.x[i], b.y[j] - b.y[i], b.z[j] - b.z[i]);
    let plane = impact_plane(rel_pos, (rvx, rvy, rvz));
    // Where the impactor struck, seen from the larger body: the inner disk's
    // formation arc starts here.
    let side = if big == i { 1.0 } else { -1.0 };
    let impact_site = [side * rel_pos.0, side * rel_pos.1, side * rel_pos.2];
    let idg = (b.id[i], b.id[j]);
    // The impactor's class still exists before the merge; the fragments split
    // their material between the two parents by mass fraction (the density is
    // the mass-weighted blend the merge already stored on the survivor).
    let small_frac = b.m[small] / mtot;
    let small_class = b.class[small];
    let big_class = b.class[big];
    // Perform the merge to get a single survivor, then immediately strip
    // it back to the residual mass. The spurious merge event and its
    // statistic are removed; this impact will log its own line. Truncating to
    // the pre-merge lengths (rather than popping one event and decrementing by
    // one) is robust to any promotion or stellar-ladder line `merge_impl` may
    // add now or later.
    let events_before = b.events.len();
    let merges_before = b.stats.merges;
    let rem = merge(b, i, j);
    b.events.truncate(events_before);
    b.stats.merges = merges_before;
    let m_rem = mtot - d.m_ejected;
    b.set_mass(rem, m_rem);
    b.origin[rem] = BodyOrigin::Spawned;
    promote_founder_name(b, rem, m_impactor);
    // The ejecta is iron-poor mantle; the cores stay in the survivor. The
    // fraction comes from the published outcome map inside the Moon-forming
    // wedge, with the fixed disk value as the fallback.
    let ejecta_iron = d.iron_frac.unwrap_or(DISK_IRON_FRAC);
    let ejected_iron = (ejecta_iron * d.m_ejected).min(total_core);
    b.core_frac[rem] = ((total_core - ejected_iron) / m_rem).clamp(0.0, 1.0);
    let planet_ejecta = b.kind[rem] == BodyKind::Planet && b.m[rem] >= DISK_PLANET_HOST_MIN;
    // Fallback for a non-planet impact: the fragments inherit the survivor's
    // material. A planet-scale impact uses the per-parent surface densities in
    // `eject_debris` instead.
    let (frag_density, frag_core) = (density_gcc(b, rem), b.core_frac_of(rem));
    if planet_ejecta {
        // The survivor keeps both cores while the ejecta is mantle, so removing
        // the ejecta raises its bulk density and shrinks its radius.
        let rho = ((mtot * b.bulk_density[rem] - d.m_ejected * big_surface) / m_rem).max(1e-6);
        b.bulk_density[rem] = rho;
        b.r[rem] = b.radius_now(rem);
    }
    b.stats.ejected_mass += d.m_ejected + d.m_inner;
    b.stats.disk_mass += d.m_disk + d.m_inner;

    let (rx, ry) = (b.x[rem], b.y[rem]); // event position: before the recoil
    let s0 = spawns.len();
    let recoil = eject_debris(
        b,
        rem,
        &d,
        m_rem,
        &plane,
        spawns,
        idg,
        small_class,
        big_class,
        small_frac,
        planet_ejecta,
        big_surface,
        small_surface,
        frag_density,
        frag_core,
    );
    record.branch = if d.m_disk + d.m_inner > 0.0 {
        ImpactBranch::Disk
    } else {
        ImpactBranch::Erode
    };
    // Disk share of the pair-relative L, measured about the survivor before
    // the recoil moves it. `cap_spin` may add unrelated fragments later, so
    // this is captured from the ejecta slice only.
    for s in &spawns[s0..] {
        let (dx, dy, dz) = (s.x - b.x[rem], s.y - b.y[rem], s.z - b.z[rem]);
        let (dvx, dvy, dvz) = (s.vx - b.vx[rem], s.vy - b.vy[rem], s.vz - b.vz[rem]);
        record.l_disk[0] += s.m * (dy * dvz - dz * dvy);
        record.l_disk[1] += s.m * (dz * dvx - dx * dvz);
        record.l_disk[2] += s.m * (dx * dvy - dy * dvx);
    }
    apply_recoil(b, rem, m_rem, &recoil);

    // Spin absorbs whatever L the fragment population could not carry.
    let mut l_after = l_orb_vec(b, rem);
    for s in &spawns[s0..] {
        l_after[0] += s.m * (s.y * s.vz - s.z * s.vy);
        l_after[1] += s.m * (s.z * s.vx - s.x * s.vz);
        l_after[2] += s.m * (s.x * s.vy - s.y * s.vx);
    }
    b.set_spin_vec(
        rem,
        [
            l_before[0] - l_after[0],
            l_before[1] - l_after[1],
            l_before[2] - l_after[2],
        ],
    );
    // The Roche-interior part of the disk is the analytic inner disk. Its
    // angular momentum comes out of the spin the fragments left behind, and it
    // counts toward the recorded disk share.
    if d.m_inner > 0.0 {
        let ld = b.last_impact_l_dir;
        let normal = if ld[0].hypot(ld[1]).hypot(ld[2]) > 0.5 {
            ld
        } else {
            b.spin_vec(rem)
        };
        let fresh = b.inner_disk.is_none();
        let l_in = super::inner_disk::seed(b, rem, d.m_inner, normal);
        if fresh && b.inner_disk.is_some() {
            b.inner_disk_birth = Some(super::inner_disk::DiskBirth {
                time: b.time,
                site: impact_site,
            });
        }
        for k in 0..3 {
            record.l_disk[k] += l_in[k];
        }
    }
    align_pole(b, rem);
    cap_spin(b, rem, spawns);
    // Mechanical-energy ledger: the pre-impact pair against its products, in the
    // same barycentric frame. The fragments are still queued in `spawns` here —
    // they are pushed onto `b` only at the end of the pass — so `b`'s own energy
    // would book the vanished ejecta mass as heat. Momentum is conserved across
    // the event, so the frame velocity cancels out of the internal energy; the
    // rest of the system is deliberately excluded (its tidal contribution is
    // second-order over one contact radius, and it is what made a heliocentric
    // difference frame-dependent).
    let mut prod: Vec<(f64, [f64; 3], [f64; 3])> = Vec::with_capacity(1 + spawns.len() - s0);
    prod.push((
        b.m[rem],
        [b.vx[rem] - cmv[0], b.vy[rem] - cmv[1], b.vz[rem] - cmv[2]],
        [b.x[rem], b.y[rem], b.z[rem]],
    ));
    for s in &spawns[s0..] {
        prod.push((
            s.m,
            [s.vx - cmv[0], s.vy - cmv[1], s.vz - cmv[2]],
            [s.x, s.y, s.z],
        ));
    }
    let mut e_after = 0.0;
    for (m, v, _) in &prod {
        e_after += 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }
    for a in 0..prod.len() {
        for c in (a + 1)..prod.len() {
            let dx = prod[a].2[0] - prod[c].2[0];
            let dy = prod[a].2[1] - prod[c].2[1];
            let dz = prod[a].2[2] - prod[c].2[2];
            e_after -= G * prod[a].0 * prod[c].0 / (dx * dx + dy * dy + dz * dz + SOFT2).sqrt();
        }
    }
    record.e_heat = (e_pre - e_after).max(0.0);
    // Shock heating, shared over the colliding mass. The survivor and the
    // freshly ejected disk carry the same bulk temperature (the ejecta is the
    // shocked mantle); it sets the vapour fraction and the gas lifetime.
    let t0 = if b.temp_k[rem] > 0.0 {
        b.temp_k[rem]
    } else {
        300.0
    };
    let t_shock = shock_temperature(record.e_heat, mtot, t0);
    b.temp_k[rem] = t_shock;
    for s in &mut spawns[s0..] {
        s.temp_k = t_shock;
    }
    if d.m_disk + d.m_inner >= DISK_GAS_MIN_MASS {
        let years = disk_gas_years(d.m_disk + d.m_inner, t_shock);
        b.disk_gas_until = b.time + years * SECONDS_PER_GYR / 1e9 / time_unit_s();
        b.disk_gas_host = Some(b.id[rem]);
    }
    finish_record(b, &record, rem);

    b.stats.impacts += 1;
    let binfo = match record.b_inf {
        Some(v) => format!(", b_inf = {v:.2}"),
        None => String::new(),
    };
    let text = format!(
        "impact #{} × #{} at {:.1}× escape speed, b = {:.2}{}: {} fragments, {} ejected{}",
        idg.0,
        idg.1,
        ratio,
        bb,
        binfo,
        d.n_fragments,
        mass_str(d.m_ejected),
        if d.m_disk + d.m_inner > d.m_erode {
            " (disk)"
        } else {
            ""
        }
    );
    b.log(EventKind::Impact, text, rx, ry);
}

/// Which branch of the impact model resolved the pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImpactBranch {
    /// The pair merged, either slowly or with too little ejecta to resolve.
    Merge,
    /// The pair produced a resolved fragment population (the giant-impact
    /// branch, with or without a circumplanetary disk).
    Disk,
    /// The pair fragmented without forming a disk: the ejecta is erosive
    /// debris only. Distinguished from `Disk` so `last_impact` consumers can
    /// tell a Moon-forming hit from an erosive one without re-checking
    /// `m_disk`.
    Erode,
    /// A grazing, fast encounter stripped the impactor and left both bodies.
    HitAndRun,
}

/// Encounter geometry and mass/angular-momentum budget of one resolved
/// impact.
///
/// Stored in [`Bodies::last_impact`] for diagnostics and for the Moon-forming
/// scenario's calibration tests. Transient: it is not part of the save layout.
/// The published SPH outcome maps quote the asymptotic impact parameter, so
/// [`b_inf`](Self::b_inf) is recorded alongside the contact value.
#[derive(Clone, Copy, Debug)]
pub struct ImpactRecord {
    pub time: f64,
    pub id_a: u64,
    pub id_b: u64,
    /// Pre-impact masses, in Earth masses.
    pub m_a: f64,
    pub m_b: f64,
    /// Impact parameter measured at contact, normalised by the contact radius.
    pub b_contact: f64,
    /// Asymptotic impact parameter `b_contact · v_contact / v_inf` for an
    /// unbound encounter; `None` when the pair is bound.
    pub b_inf: Option<f64>,
    pub v_contact: f64,
    pub v_inf: f64,
    pub v_esc: f64,
    /// `v_contact / v_esc`.
    pub ratio: f64,
    /// Specific impact energy per unit colliding mass.
    pub q: f64,
    pub q_star_big: f64,
    pub q_star_small: f64,
    pub x_big: f64,
    pub x_small: f64,
    pub branch: ImpactBranch,
    pub m_disk: f64,
    pub m_eroded: f64,
    pub m_ejected: f64,
    /// Mechanical energy removed by the impact (shock heating, vaporisation
    /// and the energy carried by escaping ejecta), in simulation units. This
    /// is the ledger's loss for the event; it sets the post-shock temperature
    /// (`shock_temperature`) and the disk gas lifetime (`disk_gas_years`).
    /// Measured in the pair's barycentric frame (`pair_internal_energy`), not
    /// as a difference of heliocentric totals, which also books the ejecta's
    /// change of heliocentric orbit.
    pub e_heat: f64,
    /// Pair-relative angular momentum at contact, and the shares carried away
    /// by the resolved disk and retained as the survivor's spin.
    pub l_pair: [f64; 3],
    pub l_disk: [f64; 3],
    pub l_spin: [f64; 3],
    /// Interpolated target for the disk's share of the pair L, when the impact
    /// is inside the calibrated Moon-forming wedge. `l_disk` is the measured
    /// share; the two are compared by the calibration tests.
    pub l_disk_frac_target: Option<f64>,
}

/// How much mass an impact throws off and into how many fragments.
struct Disruption {
    /// Impact energy in units of `Q*_D`, from the more fragile collider.
    x: f64,
    /// The two one-sided energy ratios (see `impact_outcome`).
    x_big: f64,
    x_small: f64,
    /// The two disruption thresholds the ratios are measured against.
    q_big: f64,
    q_small: f64,
    /// Specific impact energy per unit colliding mass.
    q: f64,
    /// Mass stripped from the colliders, erosion plus disk material, capped.
    m_ejected: f64,
    /// Part of `m_ejected` due to erosion alone (before the cap).
    m_erode: f64,
    /// Mass put into the resolved circumplanetary disk (outside the Roche
    /// limit).
    m_disk: f64,
    /// Disk mass that starts inside the fluid Roche limit, as the analytic
    /// `inner_disk` reservoir. It stays in the survivor's mass and is not
    /// part of `m_ejected`; the whole disk is `m_disk + m_inner`.
    m_inner: f64,
    n_fragments: usize,
    /// Interpolated disk share of the pair-relative angular momentum and the
    /// disk's iron mass fraction, when the outcome is inside the calibrated
    /// Moon-forming wedge.
    l_disk_frac: Option<f64>,
    iron_frac: Option<f64>,
}

/// Size the disruption of an impact. `collide` decides whether it is worth
/// resolving; this function always returns the full budget.
///
/// `alpha` and `m_int` define the *interacting* part of the smaller body;
/// `mu_a` is the reduced mass of that sub-collision. `x_big`/`x_small` are the
/// impact energy in units of each collider's own strength-plus-gravity
/// `Q*_D`; `x = min` is the conservative threshold used by the erosion
/// fallback. A planet-scale giant impact's disk mass comes from
/// [`impact_table`], which carries the published two-sided dependence on the
/// mass ratio, impact parameter and velocity. `lr` is the surviving
/// (largest-remnant) mass fraction.
fn impact_outcome(
    b: &Bodies,
    big: usize,
    small: usize,
    bb: f64,
    vrel: f64,
    mtot: f64,
    ratio: f64,
    pending_spawns: usize,
    blend: f64,
) -> Disruption {
    let alpha = interact_frac(b.contact_r(big), b.contact_r(small), bb).max(1e-3);
    let m_int = alpha * b.m[small];
    let mu_a = b.m[big] * m_int / (b.m[big] + m_int);
    let q_big = q_star_d(b, big, small);
    let q_small = q_star_d(b, small, big);
    // Q is a specific energy: the energy of the interacting part divided by
    // the mass that actually collides (`m_big + m_int`), not by the whole pair
    // (which would dilute a grazing impact by the un-contacted impactor mass).
    let colliding = b.m[big] + m_int;
    let energy = 0.5 * mu_a * vrel * vrel / colliding;
    let q = energy;
    let x_big = if q_big > 0.0 {
        energy / q_big
    } else {
        f64::INFINITY
    };
    let x_small = if q_small > 0.0 {
        energy / q_small
    } else {
        f64::INFINITY
    };
    let x = x_big.min(x_small);
    let lr = if x <= 1.8 {
        1.0 - 0.5 * x
    } else {
        0.1 * (x / 1.8).powf(-1.5)
    };
    // `blend` resolves the accretion→erosion ramp: the unresolved part of the
    // erosion stays in the survivor, only the resolved tail is ejected.
    let m_erode = mtot * (1.0 - lr) * blend;
    let planet_disk = b.kind[big] == BodyKind::Planet && b.m[big] >= DISK_PLANET_HOST_MIN;
    let table = if planet_disk {
        impact_table::disk_outcome(b.m[small] / b.m[big], bb, ratio)
    } else {
        None
    };
    // A slow graze cannot loft a disk: the impact energy falls with `ratio²`.
    // Below the canonical ~0.7 v_esc the disk fraction ramps down, which is what
    // keeps a gentle encounter accreting instead of forming a permanent ring.
    let low_speed = (ratio / 0.7).clamp(0.0, 1.0).powi(2);
    // The disk mass is a property of the impact, not of the body budget: the
    // slot budget decides how finely the disk is resolved, never whether it
    // forms. The old `b.len() <= DISK_MAX_N` gate did the latter, so the same
    // Earth–Theia impact produced a disk (and a Moon) in a small scene and
    // nothing once the scene held more than 1500 unrelated bodies.
    let m_disk = if planet_disk {
        // Planet-scale disk mass: the published SPH maps are the two-sided
        // outcome (target erosion and impactor disruption are separate),
        // and they carry the real dependence on b and v. The analytic
        // formula below is only the fallback outside the calibrated wedge.
        table
            .map(|o| o.mass_fraction * b.m[small])
            .unwrap_or_else(|| {
                let speed = low_speed / (1.0 + 5.0 * (ratio - 1.0).max(0.0).powi(2));
                DISK_MASS_FRAC_PLANET * b.m[small] * 4.0 * bb * bb * (1.0 - bb * bb) * speed * blend
            })
    } else {
        DISK_MASS_FRAC * m_int * 4.0 * bb * bb * (1.0 - bb * bb) * low_speed * blend
    };
    let cap = (DEBRIS_MAX_FRAC_HEADON + (DEBRIS_MAX_FRAC - DEBRIS_MAX_FRAC_HEADON) * bb) * mtot;
    let m_ejected = (m_erode + m_disk).min(cap);
    // The disk is part of the ejected mass, never more than it. When the cap
    // binds, the disk has to be scaled down with the rest; otherwise the
    // record, `stats.disk_mass` and `disk_gas_years` would describe a disk the
    // event did not make, and `n_disk` would ask for fragments the budget
    // cannot pay for.
    let m_disk = m_disk.min(m_ejected);
    // Most of a giant-impact disk starts inside the Roche limit, where it is a
    // melt/vapour disk rather than fragments: split that part off into the
    // analytic inner disk (`inner_disk::roche_interior_fraction`). Only the
    // remainder is resolved, so it leaves the ejecta budget too.
    let m_inner = if planet_disk {
        let m_survivor = (mtot - m_ejected).max(b.m[big]);
        let l_target = table.map(|o| {
            let l = pair_rel_l_vec(b, big, small);
            o.l_fraction * l[0].hypot(l[1]).hypot(l[2])
        });
        m_disk * super::inner_disk::roche_interior_fraction(m_disk, l_target, m_survivor, b.r[big])
    } else {
        0.0
    };
    let m_disk = m_disk - m_inner;
    let m_ejected = m_ejected - m_inner;
    // Resolve small bodies more finely than planets: a 1 km asteroid should
    // not need to merge just because it is below the planet-scale fragment
    // floor. The absolute floor still prevents zero/denormal bodies.
    let min_frag = DEBRIS_MIN_MASS
        .min(DEBRIS_MIN_MASS_REL * b.m[small].max(0.0))
        .max(DEBRIS_MIN_MASS_FLOOR);
    let n_raw = FRAG_COUNT_BASE
        + FRAG_COUNT_SCALE * x.min(1e6).powf(FRAG_COUNT_EXP)
        + FRAG_COUNT_DISK_GAIN * (m_disk / min_frag).ln_1p();
    // Clamp fragment count to: model, per-event maximum, what the ejected
    // mass can actually pay for, and remaining body-slot budget (+1 for
    // the survivor).
    let n_disk = if planet_disk {
        let frag_mass = disk_fragment_mass();
        ((m_disk / frag_mass).round() as usize)
            .clamp(DISK_FRAGMENT_MIN_COUNT, frag_count_max_planet())
            .min((m_ejected / frag_mass) as usize)
    } else {
        0
    };
    let n_fragments = if n_disk >= 2 {
        n_disk.min(room(b, pending_spawns) + 1)
    } else {
        (n_raw.round() as usize)
            .min(FRAG_COUNT_MAX)
            .min((m_ejected / min_frag) as usize)
            .min(room(b, pending_spawns) + 1)
    };
    Disruption {
        x,
        x_big,
        x_small,
        q_big,
        q_small,
        q,
        m_ejected,
        m_erode,
        m_disk,
        m_inner,
        n_fragments,
        l_disk_frac: table.map(|o| o.l_fraction),
        iron_frac: table.map(|o| o.iron_fraction),
    }
}

/// Orthonormal frame of the impact plane.
struct ImpactPlane {
    e1: (f64, f64, f64),
    e2: (f64, f64, f64),
}

/// The impact plane is spanned by the relative position and velocity. Planar
/// pairs use the xy axes; otherwise the frame is right-handed about the orbit
/// normal. The ejecta curtain is spread over a full circle, so the sense of
/// rotation carries no information and is not stored.
fn impact_plane(rel_pos: (f64, f64, f64), rel_vel: (f64, f64, f64)) -> ImpactPlane {
    let (px0, py0, pz0) = rel_pos;
    let (rvx, rvy, rvz) = rel_vel;
    let (hxv, hyv, hzv) = (
        py0 * rvz - pz0 * rvy,
        pz0 * rvx - px0 * rvz,
        px0 * rvy - py0 * rvx,
    );
    if hxv == 0.0 && hyv == 0.0 {
        return ImpactPlane {
            e1: (1.0, 0.0, 0.0),
            e2: (0.0, 1.0, 0.0),
        };
    }
    let hn = (hxv * hxv + hyv * hyv + hzv * hzv).sqrt();
    let (nhx, nhy, nhz) = (hxv / hn, hyv / hn, hzv / hn);
    let ln = (nhx * nhx + nhy * nhy).sqrt();
    let e1 = (-nhy / ln, nhx / ln, 0.0);
    let e2 = (
        nhy * e1.2 - nhz * e1.1,
        nhz * e1.0 - nhx * e1.2,
        nhx * e1.1 - nhy * e1.0,
    );
    ImpactPlane { e1, e2 }
}

/// Total fragment momentum and mass-weighted offset, so the survivor can be
/// pushed the opposite way afterwards.
struct Recoil {
    px: f64,
    py: f64,
    pz: f64,
    sx: f64,
    sy: f64,
    sz: f64,
}

/// Throw the ejected mass off the survivor `rem` as fragments (pushed onto
/// `spawns`) plus a dust deposit.
///
/// The draw order from the private pair-keyed stream is part of the model's
/// determinism: fragment masses, the base angle, then per fragment the disk
/// flag, angle jitter, radial draw and kick. Using a pair-keyed stream instead
/// of `b.rng` keeps a collision's outcome independent of the rest of the system.
fn eject_debris(
    b: &mut Bodies,
    rem: usize,
    d: &Disruption,
    m_rem: f64,
    plane: &ImpactPlane,
    spawns: &mut Vec<Spawn>,
    ids: (u64, u64),
    small_class: BodyClass,
    big_class: BodyClass,
    small_frac: f64,
    // A planet-scale impact's ejecta is surface material, not the bulk mixture:
    // the fragments carry their parent's mantle/surface density.
    planet_ejecta: bool,
    big_surface: f64,
    small_surface: f64,
    // Fallback density/core fraction for a non-planet impact.
    frag_density: f64,
    frag_core: f64,
) -> Recoil {
    let (e1, e2) = (plane.e1, plane.e2);
    let (n, md, m_disk) = (d.n_fragments, d.m_ejected, d.m_disk);
    let mut rng = collision_rng(ids.0, ids.1, b.time);
    let ms = frag_masses(&mut rng, n, md);
    let max_mass = ms.iter().copied().fold(0.0f64, f64::max).max(1e-30);
    // Dust source term. The yield rises with the impact energy: a gentle merge
    // vaporises almost nothing, a catastrophic disruption makes a debris cloud.
    // The field is a statistical overlay, not part of the body mass budget.
    let dust_frac = (DUST_YIELD_FRAC * (0.5 + d.x.clamp(0.0, 3.0))).min(0.2);
    let (dust_x, dust_y, dust_z) = (b.x[rem], b.y[rem], b.z[rem]);
    let (dust_vx, dust_vy, dust_vz) = (b.vx[rem], b.vy[rem], b.vz[rem]);
    dust::deposit(
        b,
        dust_x,
        dust_y,
        dust_z,
        dust_vx,
        dust_vy,
        dust_vz,
        md * dust_frac,
        None,
        1.0,
    );
    let r_rem = b.contact_r(rem);
    let v_esc = (2.0 * G * m_rem / r_rem.max(1e-6)).sqrt();
    let disk_share = (m_disk / md).clamp(0.0, 1.0);
    let base = rng.next_f64() * std::f64::consts::TAU;
    let ldir = b.last_impact_l_dir;
    let nl = ldir[0].hypot(ldir[1]).hypot(ldir[2]);
    let (dn, d1, d2) = if nl > 0.5 {
        let dn = [ldir[0] / nl, ldir[1] / nl, ldir[2] / nl];
        let a = if dn[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let mut d1 = [
            a[1] * dn[2] - a[2] * dn[1],
            a[2] * dn[0] - a[0] * dn[2],
            a[0] * dn[1] - a[1] * dn[0],
        ];
        let l = d1[0].hypot(d1[1]).hypot(d1[2]).max(1e-12);
        d1 = [d1[0] / l, d1[1] / l, d1[2] / l];
        let d2 = [
            dn[1] * d1[2] - dn[2] * d1[1],
            dn[2] * d1[0] - dn[0] * d1[2],
            dn[0] * d1[1] - dn[1] * d1[0],
        ];
        (dn, d1, d2)
    } else {
        let a1 = [e1.0, e1.1, e1.2];
        let a2 = [e2.0, e2.1, e2.2];
        let dn = [
            a1[1] * a2[2] - a1[2] * a2[1],
            a1[2] * a2[0] - a1[0] * a2[2],
            a1[0] * a2[1] - a1[1] * a2[0],
        ];
        (dn, a1, a2)
    };
    let (rx, ry, rz) = (b.x[rem], b.y[rem], b.z[rem]);
    let (rvx0, rvy0, rvz0) = (b.vx[rem], b.vy[rem], b.vz[rem]);
    let mut recoil = Recoil {
        px: 0.0,
        py: 0.0,
        pz: 0.0,
        sx: 0.0,
        sy: 0.0,
        sz: 0.0,
    };
    let mut largest_disk: Option<(usize, f64)> = None;
    // The Moon nucleus is seeded in the inner, deep disk (≤5 R⊕). A nucleus at
    // the outer edge is only weakly bound and a close encounter with a
    // comparable resolved fragment can eject it (measured at 5.7 and 5.1 R⊕);
    // the live path has no frozen claim to fall back on.
    let mut largest_inner: Option<(usize, f64)> = None;
    for (k, &mk) in ms.iter().enumerate() {
        let is_disk = rng.next_f64() < disk_share;
        let ang = base
            + (k as f64) * std::f64::consts::TAU / n as f64
            + (rng.next_f64() - 0.5) * DEBRIS_ANGLE_JIT;
        let (cs, sn) = (ang.cos(), ang.sin());
        let class = if small_frac >= 0.02 && (k as f64) + 0.5 < n as f64 * small_frac {
            small_class
        } else {
            big_class
        };
        let (frag_rho, frag_fc) = if planet_ejecta {
            let rho = if class == big_class {
                big_surface
            } else {
                small_surface
            };
            let fc = if class == BodyClass::Rocky {
                d.iron_frac.unwrap_or(DISK_IRON_FRAC)
            } else {
                0.0
            };
            (rho, fc)
        } else {
            (frag_density, frag_core)
        };
        let (dist, px, py, pz, wx, wy, wz);
        if is_disk {
            dist = r_rem * sample_disk_radius(&mut rng, DISK_R_MIN, DISK_R_MAX, DISK_SIGMA_SLOPE)
                + planet_true_r(mk);
            let vc = (G * m_rem / dist).sqrt() * (0.97 + 0.06 * rng.next_f64());
            let dz = (rng.next_f64() - 0.5) * 0.035 * dist;
            let (ux, uy, uz) = (
                cs * d1[0] + sn * d2[0],
                cs * d1[1] + sn * d2[1],
                cs * d1[2] + sn * d2[2],
            );
            let (tx, ty, tz) = (
                -sn * d1[0] + cs * d2[0],
                -sn * d1[1] + cs * d2[1],
                -sn * d1[2] + cs * d2[2],
            );
            let vn = vc * dz / dist;
            px = rx + ux * dist + dn[0] * dz;
            py = ry + uy * dist + dn[1] * dz;
            pz = rz + uz * dist + dn[2] * dz;
            wx = tx * vc + dn[0] * vn;
            wy = ty * vc + dn[1] * vn;
            wz = tz * vc + dn[2] * vn;
            if largest_disk.is_none_or(|(_, m)| mk > m) {
                largest_disk = Some((spawns.len(), mk));
            }
            if dist <= 5.0 * r_rem + planet_true_r(mk) && largest_inner.is_none_or(|(_, m)| mk > m)
            {
                largest_inner = Some((spawns.len(), mk));
            }
        } else {
            dist = (r_rem + planet_true_r(mk)) * (1.0 + DEBRIS_GAP_FRAC);
            // Mass–velocity correlation: the largest fragment comes off
            // slowest, as in an ejecta curtain.
            let rank = (mk / max_mass).clamp(0.0, 1.0);
            let kick = v_esc * (DEBRIS_KICK_MIN + DEBRIS_KICK_SPAN * (1.0 - rank) * rng.next_f64());
            let (ux, uy, uz) = (
                cs * e1.0 + sn * e2.0,
                cs * e1.1 + sn * e2.1,
                cs * e1.2 + sn * e2.2,
            );
            px = rx + ux * dist;
            py = ry + uy * dist;
            pz = rz + uz * dist;
            wx = ux * kick;
            wy = uy * kick;
            wz = uz * kick;
        }
        recoil.px += mk * wx;
        recoil.py += mk * wy;
        recoil.pz += mk * wz;
        recoil.sx += mk * (px - rx);
        recoil.sy += mk * (py - ry);
        recoil.sz += mk * (pz - rz);
        spawns.push(Spawn {
            x: px,
            y: py,
            z: pz,
            vx: rvx0 + wx,
            vy: rvy0 + wy,
            vz: rvz0 + wz,
            m: mk,
            kind: BodyKind::Planet,
            origin: BodyOrigin::ImpactDebris,
            // A deterministic mass-fraction split of the two parents'
            // materials. A trace impactor (under 2 %) leaves the fragments
            // wholly of the target. The density follows the material, not the
            // merged body's bulk mix.
            class,
            bulk_density: frag_rho,
            core_frac: frag_fc,
            // Filled by `collide` once the event's shock heating is known.
            temp_k: 0.0,
            name: None,
        });
    }
    if let Some((idx, _)) = largest_inner.or(largest_disk)
        && m_disk >= DISK_GAS_MIN_MASS
    {
        spawns[idx].name = Some("Moon");
    }
    recoil
}

/// Momentum- and centre-of-mass-conserving recoil of the survivor.
fn apply_recoil(b: &mut Bodies, rem: usize, m_rem: f64, r: &Recoil) {
    b.x[rem] -= r.sx / m_rem;
    b.y[rem] -= r.sy / m_rem;
    b.z[rem] -= r.sz / m_rem;
    b._px[rem] = b.x[rem];
    b._py[rem] = b.y[rem];
    b._pz[rem] = b.z[rem];
    b.vx[rem] -= r.px / m_rem;
    b.vy[rem] -= r.py / m_rem;
    b.vz[rem] -= r.pz / m_rem;
}
