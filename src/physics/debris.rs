//! Debris-disk coalescence, Roche limit, tidal break-up, escape culling.

use super::*;

/// Merge rubble fragments that are gravitationally bound to each other
/// and share the same parent host.
///
/// Each fragment must survive `DEBRIS_CAPTURE_STEPS` consecutive steps
/// inside its pair partner's Hill sphere with sub-escape relative
/// velocity before the pair is merged. Fragments are spatially binned
/// with a grid whose cell size is `DEBRIS_SEARCH_RADII × max(contact_radius)`,
/// so only the 3×3 neighbourhood of each cell needs scanning.
pub(super) fn coalesce_debris(b: &mut Bodies) {
    let n = b.len();
    if n < 2 {
        return;
    }
    // Quick pass to decide whether the expensive path is worth taking.
    // Simulations with no rubble, or exactly one fragment, exit here.
    // The staged Moon path disables gas-phase coalescence while its embryo
    // exists; hoisting that scan out of `can_coalesce` keeps this pass O(n)
    // instead of O(n²).
    let has_embryo = b.origin.contains(&BodyOrigin::MoonEmbryo);
    let n_eligible = (0..n).filter(|&i| can_coalesce(b, i, has_embryo)).count();
    if n_eligible < 2 {
        // No pair can form, so no counters can advance — but stale
        // counters from a previous step must still be cleared so a
        // fragment that leaves the neighbourhood resets its streak.
        reset_rubble_counters(b, |_| true);
        return;
    }

    let hosts = host_list(b);
    let cands = Candidates::collect(b, has_embryo);

    // Rubble bodies that were not selected still need their counter
    // cleared, so a fragment that temporarily leaves the size window
    // doesn't resume a stale capture streak when it re-enters.
    reset_rubble_counters(b, |i| cands.position(i).is_none());

    let (mut pairs, in_capture) = find_capture_pairs(b, &hosts, &cands, capture_limits(b));
    pairs.retain(|&(i, j)| !inside_common_roche(b, i, j));
    advance_capture_streaks(b, &cands.eligible, &in_capture);
    if pairs.is_empty() {
        return;
    }
    if merge_captured_pairs(b, pairs, capture_limits(b).steps) {
        b.compact();
    }
}

/// Rain small rubble inside its host's Roche limit onto the host, while that
/// host's impact disk still holds gas.
///
/// A clump that drifts inside the fluid Roche limit cannot survive there in a
/// gas-rich disk; leaving it in place lets it scatter the assembling Moon into
/// a decaying orbit. A body large enough to be rigid (the Moon itself) is
/// exempt and can survive a temporary dip.
///
/// Being inside the Roche limit stops material from clumping, not from
/// orbiting: a planetary ring sits there indefinitely. The fall-in is the gas
/// disk's drag and viscous spreading, so the pass runs only during the gas
/// window (`disk_gas_until`) and only around the planet whose impact made the
/// disk (`disk_gas_host`). Without that, every preset ring and every
/// tidal-disruption ring was merged into its planet on the first step.
pub(super) fn roche_infall(b: &mut Bodies) {
    // The staged test path releases tracers on a fixed schedule; leave it
    // untouched so its pinned outcome stays reproducible.
    if b.moon_seed.is_some() || b.origin.contains(&BodyOrigin::MoonEmbryo) {
        return;
    }
    if !(b.disk_gas_until.is_finite() && b.time < b.disk_gas_until) {
        return;
    }
    let disk_host = b.disk_gas_host;
    let n = b.len();
    if n < 3 {
        return;
    }
    let mut victims: Vec<(u64, u64)> = Vec::new();
    for i in 0..n {
        if b.dead[i] || !b.origin[i].is_rubble() || b.m[i] >= ROCHE_INFALL_MAX_MASS {
            continue;
        }
        let Some(h) = b.parent_cache.get(i).copied().flatten() else {
            continue;
        };
        if h >= n || b.dead[h] || !matches!(b.kind[h], BodyKind::Planet | BodyKind::DwarfPlanet) {
            continue;
        }
        if disk_host.is_some_and(|id| b.id[h] != id) {
            continue;
        }
        let (dx, dy, dz) = (b.x[i] - b.x[h], b.y[i] - b.y[h], b.z[i] - b.z[h]);
        let d = (dx * dx + dy * dy + dz * dz).sqrt();
        if d > 0.0 && d < disk_roche_limit(b, i, h) {
            victims.push((b.id[h], b.id[i]));
        }
    }
    if victims.is_empty() {
        return;
    }
    let mut merged = false;
    for (hid, iid) in victims {
        let (Some(h), Some(i)) = (b.index_of_id(hid), b.index_of_id(iid)) else {
            continue;
        };
        if b.dead[i] || b.dead[h] || i == h {
            continue;
        }
        // Inside the fluid Roche limit the melt joins the Roche-interior
        // fluid disk, which spreads back out and spawns moonlets at the
        // limit (`inner_disk`). Without disk physics it falls on the host.
        let to_disk =
            disk_drag_enabled() && disk_host == Some(hid) && super::inner_disk::absorb(b, h, i);
        if !to_disk {
            super::collisions::merge_impl(b, h, i, /*silent=*/ true);
        }
        merged = true;
    }
    if merged {
        b.compact();
    }
}

/// A live rubble fragment small enough and old enough to coalesce.
fn can_coalesce(b: &Bodies, i: usize, has_embryo: bool) -> bool {
    // Gas-phase coalescence is the primary Moon-building path: a gas-rich
    // protolunar disk grows its clumps by mutual accretion while the drag
    // damps their eccentricity. This used to be disabled while the disk gas
    // lived (only pebble accretion could grow the Moon), which is why the
    // scenario needed a seeded embryo and a scripted completion to reach
    // lunar mass. Belt, Kuiper and interstellar rubble is unaffected: the
    // pass only pairs fragments that share a parent host and a mutual Hill
    // sphere.
    //
    // The staged test path keeps its old behaviour: its embryo/tracers are
    // released on a fixed schedule and the staged outcome is pinned by tests,
    // so it must not extra-coalesce while its gas marker is live.
    if b.disk_gas_until.is_finite()
        && b.time < b.disk_gas_until
        && (b.moon_seed.is_some() || has_embryo)
    {
        return false;
    }
    !b.dead[i] && b.origin[i].is_rubble() && b.m[i] < DEBRIS_COALESCE_MAX_MASS && b.time >= b.imm[i]
}

/// Zero the capture streak of every live rubble body for which `select`
/// returns true.
fn reset_rubble_counters(b: &mut Bodies, select: impl Fn(usize) -> bool) {
    for i in 0..b.len() {
        if !b.dead[i] && b.origin[i].is_rubble() && select(i) {
            b.coalesce_counter[i] = 0;
        }
    }
}

const NOT_ELIGIBLE: u32 = u32::MAX;

/// The fragments that may coalesce this step, collected once so every later
/// pass iterates a compact list instead of scanning all bodies.
struct Candidates {
    /// Body indices of the eligible fragments.
    eligible: Vec<usize>,
    /// Reverse map: body index → position in `eligible`, or `NOT_ELIGIBLE`.
    body_to_eligible: Vec<u32>,
    /// Cached parent host of each eligible fragment.
    parents: Vec<Option<usize>>,
    /// Distance from each eligible fragment to its parent, computed once
    /// and reused by every pair evaluation the fragment takes part in.
    d_to_parent: Vec<f64>,
}

impl Candidates {
    fn collect(b: &Bodies, has_embryo: bool) -> Self {
        let n = b.len();
        debug_assert!(n <= u32::MAX as usize);
        let eligible: Vec<usize> = (0..n).filter(|&i| can_coalesce(b, i, has_embryo)).collect();
        let mut body_to_eligible: Vec<u32> = vec![NOT_ELIGIBLE; n];
        for (pos, &i) in eligible.iter().enumerate() {
            body_to_eligible[i] = pos as u32;
        }
        let parents: Vec<Option<usize>> = eligible
            .iter()
            .map(|&i| b.parent_cache.get(i).copied().flatten())
            .collect();
        let d_to_parent: Vec<f64> = eligible
            .iter()
            .zip(&parents)
            .map(|(&i, parent)| match parent {
                Some(pi) => {
                    let pi = *pi;
                    let dx = b.x[i] - b.x[pi];
                    let dy = b.y[i] - b.y[pi];
                    let dz = b.z[i] - b.z[pi];
                    (dx * dx + dy * dy + dz * dz).sqrt()
                }
                None => 0.0,
            })
            .collect();
        Self {
            eligible,
            body_to_eligible,
            parents,
            d_to_parent,
        }
    }

    /// Position of body `i` in `eligible`, if it is a candidate.
    fn position(&self, i: usize) -> Option<usize> {
        match self.body_to_eligible[i] {
            NOT_ELIGIBLE => None,
            pos => Some(pos as usize),
        }
    }
}

/// Capture thresholds for the current epoch. A live circumplanetary disk uses
/// a shorter persistence and a wider Hill/velocity window; the cold rules are
/// the conservative debris-field defaults.
#[derive(Clone, Copy)]
struct CaptureLimits {
    hill_frac: f64,
    vel_ratio: f64,
    steps: u32,
}

fn capture_limits(b: &Bodies) -> CaptureLimits {
    if b.disk_gas_until.is_finite() && b.time < b.disk_gas_until {
        CaptureLimits {
            hill_frac: DEBRIS_CAPTURE_HILL_FRAC_GAS,
            vel_ratio: DEBRIS_CAPTURE_VEL_RATIO_GAS,
            steps: DEBRIS_CAPTURE_STEPS_GAS,
        }
    } else {
        CaptureLimits {
            hill_frac: DEBRIS_CAPTURE_HILL_FRAC,
            vel_ratio: DEBRIS_CAPTURE_VEL_RATIO,
            steps: DEBRIS_CAPTURE_STEPS,
        }
    }
}

/// Find fragment pairs that are bound to each other right now. Returns the
/// pairs and, per body, whether it is in at least one.
///
/// Fragments are binned in a grid whose cell is sized to the largest
/// fragment's interaction radius, so the 3×3 neighbourhood of a cell always
/// covers the capture range. Fragments without a parent cannot be captured
/// and are left out.
fn find_capture_pairs(
    b: &Bodies,
    hosts: &[usize],
    cands: &Candidates,
    limits: CaptureLimits,
) -> (Vec<(usize, usize)>, Vec<bool>) {
    let eligible = &cands.eligible;
    let max_cr = eligible
        .iter()
        .map(|&i| b.contact_r(i))
        .fold(0.0f64, f64::max);
    // The pair test is Hill-based, so the grid must cover the largest capture
    // reach, not just the contact radius: a wide, bound pair around a low-mass
    // host can sit far outside a 30-contact-radius cell. `max_m` makes the
    // pair-mass term an upper bound for every possible partner.
    let max_m = eligible.iter().map(|&i| b.m[i]).fold(0.0f64, f64::max);
    let mut capture_reach = 0.0f64;
    for (pos, &i) in eligible.iter().enumerate() {
        let Some(pi) = cands.parents[pos] else {
            continue;
        };
        let m_p = effective_host_mass(b, hosts, i, pi);
        if !(m_p > 0.0) || !cands.d_to_parent[pos].is_finite() {
            continue;
        }
        let r_hill = ((b.m[i] + max_m) / (3.0 * m_p)).cbrt() * cands.d_to_parent[pos];
        capture_reach = capture_reach.max(limits.hill_frac * r_hill);
    }
    let cell = (DEBRIS_SEARCH_RADII * max_cr).max(capture_reach).max(1e-4);

    let mut keys: Vec<(u64, u32)> = Vec::with_capacity(eligible.len());
    for (pos, &i) in eligible.iter().enumerate() {
        if cands.parents[pos].is_none() {
            continue;
        }
        let cx = (b.x[i] / cell).floor() as i64;
        let cy = (b.y[i] / cell).floor() as i64;
        keys.push((cell_key(cx, cy), i as u32));
    }
    keys.par_sort_unstable();

    let mut in_capture = vec![false; b.len()];
    let mut pairs: Vec<(usize, usize)> = Vec::new();

    for (pos_i, &i) in eligible.iter().enumerate() {
        let Some(pi) = cands.parents[pos_i] else {
            continue;
        };

        // Quantities shared by every candidate partner j for this i.
        let m_p = effective_host_mass(b, hosts, i, pi);
        let d_i = cands.d_to_parent[pos_i];
        let cx = (b.x[i] / cell).floor() as i64;
        let cy = (b.y[i] / cell).floor() as i64;

        for ddx in -1..=1i64 {
            for ddy in -1..=1i64 {
                let key = cell_key(cx + ddx, cy + ddy);
                let start = keys.partition_point(|e| e.0 < key);
                for e in keys[start..].iter().take_while(|e| e.0 == key) {
                    let j = e.1 as usize;
                    // Each unordered pair is visited once.
                    if j <= i {
                        continue;
                    }
                    let Some(pos_j) = cands.position(j) else {
                        continue;
                    };
                    let Some(pj) = cands.parents[pos_j] else {
                        continue;
                    };
                    // Coalescence only occurs between siblings: fragments
                    // must share a parent host.
                    if pi != pj {
                        continue;
                    }
                    let d_j = cands.d_to_parent[pos_j];
                    if is_bound_pair(b, i, j, m_p, (d_i + d_j) * 0.5, limits) {
                        in_capture[i] = true;
                        in_capture[j] = true;
                        pairs.push((i, j));
                    }
                }
            }
        }
    }
    (pairs, in_capture)
}

/// Whether fragments `i` and `j` are close and slow enough to stay bound
/// around a host of mass `m_p` at mean orbital distance `d_mean`.
fn is_bound_pair(
    b: &Bodies,
    i: usize,
    j: usize,
    m_p: f64,
    d_mean: f64,
    limits: CaptureLimits,
) -> bool {
    let dx = b.x[j] - b.x[i];
    let dy = b.y[j] - b.y[i];
    let dz = b.z[j] - b.z[i];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();

    // Mutual Hill radius of the pair around the host, evaluated at the mean
    // orbital distance. The separation must lie well inside it for the pair
    // to remain bound long enough to merge.
    let m_ij = b.m[i] + b.m[j];
    let r_hill = (m_ij / (3.0 * m_p)).cbrt() * d_mean;
    if dist >= limits.hill_frac * r_hill {
        return false;
    }

    // Relative speed must fall below the escape speed of the pair,
    // otherwise the encounter is unbound.
    let dvx = b.vx[j] - b.vx[i];
    let dvy = b.vy[j] - b.vy[i];
    let dvz = b.vz[j] - b.vz[i];
    let vrel = (dvx * dvx + dvy * dvy + dvz * dvz).sqrt();
    let v_esc = (2.0 * G * m_ij / dist.max(1e-12)).sqrt();
    vrel < limits.vel_ratio * v_esc
}

/// Advance the capture streak for fragments currently in capture and reset
/// the rest. Saturating add guards against overflow in very long runs.
fn advance_capture_streaks(b: &mut Bodies, eligible: &[usize], in_capture: &[bool]) {
    for &i in eligible {
        b.coalesce_counter[i] = if in_capture[i] {
            b.coalesce_counter[i].saturating_add(1)
        } else {
            0
        };
    }
}

/// Merge the pairs whose members have both been bound for long enough.
/// Returns whether anything merged (the caller then compacts the arrays).
fn merge_captured_pairs(b: &mut Bodies, mut pairs: Vec<(usize, usize)>, steps: u32) -> bool {
    let persisted = |b: &Bodies, i: usize| b.coalesce_counter[i] >= steps;
    pairs.retain(|&(i, j)| persisted(b, i) && persisted(b, j));

    let mut merged_any = false;
    for (i, j) in pairs {
        // A body may appear in several pairs; earlier merges in this pass
        // can invalidate later ones, so re-check membership and streak.
        if b.dead[i] || b.dead[j] || !persisted(b, i) || !persisted(b, j) {
            continue;
        }
        merge_impl(b, i, j, /*silent=*/ true);
        b.stats.coalesces += 1;
        merged_any = true;
    }
    merged_any
}

pub fn density_gcc(b: &Bodies, i: usize) -> f64 {
    if matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet) {
        b.bulk_density[i]
    } else {
        EARTH_RHO_GCC * b.m[i] * (R_EARTH_GM / b.r[i].max(1e-12)).powi(3)
    }
}

/// Interpolate between fluid (w = 0) and rigid (w = 1) Roche behaviour
/// based on the body's bulk density.
pub fn rigidity(rho_gcc: f64) -> f64 {
    ((rho_gcc - ROCHE_RHO_FLUID) / (ROCHE_RHO_RIGID - ROCHE_RHO_FLUID)).clamp(0.0, 1.0)
}

pub fn roche_limit(b: &Bodies, i: usize, p: usize) -> f64 {
    let w = rigidity(density_gcc(b, i));
    let coeff = ROCHE_FLUID * (1.0 - w) + ROCHE_RIGID * w;
    coeff * b.r[i] * (b.m[p] / b.m[i]).cbrt()
}

/// The Roche limit that governs accretion in a circumplanetary impact disk.
///
/// While the disk holds gas its material is molten and vapour-rich, so it is
/// fluid whatever its bulk density: the protolunar disk's Roche limit is the
/// fluid value, ~2.9 R⊕ (Kokubo et al. 2000; Salmon & Canup 2012). The
/// density-blended `roche_limit` reads a 3.34 g/cm³ clump as 74 % rigid and
/// put the limit at ~1.85 R⊕, so clumps accreted freely in the fluid zone and
/// the Moon could assemble inside it. Outside the gas window, around another
/// host, or for anything but impact debris, this is `roche_limit`.
pub(super) fn disk_roche_limit(b: &Bodies, i: usize, p: usize) -> f64 {
    let molten = b.origin[i] == BodyOrigin::ImpactDebris
        && b.disk_gas_until.is_finite()
        && b.time < b.disk_gas_until
        && b.disk_gas_host.is_some_and(|id| b.id[p] == id);
    if molten {
        ROCHE_FLUID * b.r[i] * (b.m[p] / b.m[i]).cbrt()
    } else {
        roche_limit(b, i, p)
    }
}

/// Break up planet-class bodies that enter the Roche limit of a
/// sufficiently massive primary.
pub(super) fn tidal_breakup(b: &mut Bodies) {
    let n = b.len();

    // Candidate primaries: stars, plus any planet or dwarf planet
    // heavy enough to dismember a smaller companion.
    let prims: Vec<usize> = (0..n)
        .filter(|&p| {
            is_host_kind(b.kind[p])
                || (matches!(b.kind[p], BodyKind::Planet | BodyKind::DwarfPlanet)
                    && b.m[p] >= GIANT_MASS)
        })
        .collect();
    if prims.is_empty() {
        b.disrupting.iter_mut().for_each(|f| *f = false);
        return;
    }
    let t_now = b.time;

    // Iterate in reverse so a disruption that appends fragments to
    // `b` doesn't shift indices we still need to visit.
    for i in (0..n).rev() {
        if b.dead[i]
            || !matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet)
            || b.origin[i].is_rubble()
            || b.m[i] < TIDAL_MIN_MASS
            || t_now < b.imm[i]
        {
            continue;
        }

        let tb = b.r[i];

        // Pre-filter: skip primaries whose Hill-scaled Roche condition
        // cannot be met within the currently searched distance. k6 is
        // the cube of the fluid Roche coefficient times r_i, which
        // bounds the geometric part of the criterion.
        let kf = ROCHE_FLUID * tb;
        let k2 = kf * kf;
        let k6 = k2 * k2 * k2;

        // Rigidity-weighted coefficient for this body. Only depends
        // on `i`, so compute once before looping over primaries.
        let w = rigidity(density_gcc(b, i));
        let coeff = ROCHE_FLUID * (1.0 - w) + ROCHE_RIGID * w;
        let k_self = coeff * tb; // coeff * b.r[i]
        let mi = b.m[i];

        let mut inside = false;
        for &p in &prims {
            // Skip self, dead primaries, and primaries too light to
            // meaningfully perturb body i.
            if p == i || b.dead[p] || b.m[p] < TIDAL_MASS_RATIO * mi {
                continue;
            }
            let dx = b.x[i] - b.x[p];
            let dy = b.y[i] - b.y[p];
            let dz = b.z[i] - b.z[p];
            let d2 = dx * dx + dy * dy + dz * dz;
            let q = b.m[p] / mi;

            // Cheap early-out: d^6 vs. the Roche denominator.
            if d2 * d2 * d2 >= k6 * q * q {
                continue;
            }

            // Full Roche radius for this (i, p) pair.
            let roche = k_self * q.cbrt();
            if d2 < roche * roche {
                inside = true;
                b.disrupting[i] = true;

                // Only dismember on the outward leg of the orbit
                // (rdot >= 0); on the inbound leg the body is still
                // approaching and disruption is deferred.
                let rdot =
                    dx * (b.vx[i] - b.vx[p]) + dy * (b.vy[i] - b.vy[p]) + dz * (b.vz[i] - b.vz[p]);
                if rdot >= 0.0 {
                    let _ = disrupt(b, i, p);
                }
                break;
            }
        }

        // Clear the flag for bodies that have moved back out of the
        // Roche limit (unless they were disrupted this step).
        if !inside && !b.dead[i] {
            b.disrupting[i] = false;
        }
    }

    if b.any_dead() {
        b.compact();
    }
}

/// Dismember body `i` under the tide of primary `p`, producing
/// 4–12 fragments strung along the primary-facing axis with a
/// linear velocity kick.
pub(super) fn disrupt(b: &mut Bodies, i: usize, p: usize) -> bool {
    let mi = b.m[i];

    // Fragment count scales logarithmically with mass, clamped so
    // every disruption yields a visible debris string.
    let n = ((DISRUPT_FRAG_BASE + DISRUPT_FRAG_LOG * (mi + 1.0).log10()).round() as usize)
        .clamp(4, 12)
        .min(room(b, 0) + 1);
    if n < 3 {
        return false;
    }

    mark_energy(b);
    let l_orb_i = l_orb_vec(b, i);
    let spin_i = b.spin_vec(i);
    let l_before = [
        l_orb_i[0] + spin_i[0],
        l_orb_i[1] + spin_i[1],
        l_orb_i[2] + spin_i[2],
    ];
    let text = format!("{} torn apart by {}", tag(b, i), tag(b, p));

    // A planet-class primary also keeps part of the debris as a ring (below).
    let ring_frac = if is_host_kind(b.kind[p]) {
        0.0
    } else {
        RING_MASS_FRAC
    };
    let n_ring = if ring_frac > 0.0 {
        RING_PARTICLES.min(room(b, n))
    } else {
        0
    };
    let ring_frac = if n_ring > 0 { ring_frac } else { 0.0 };

    let axes = tidal_axes(b, i, p);
    // Every draw this event makes comes from a private, pair-keyed stream.
    // `b.rng` is the system/spawn stream; consuming it here renumbered every
    // later draw (user spawns, SN kicks, comet/dust emission) and made the
    // disruption's masses depend on unrelated RNG history.
    let mut rng = super::collisions::collision_rng(b.id[i], b.id[p], b.time);
    // Draw fragment mass weights first so the geometry (fragment
    // spacing, radii) can be sized to the largest fragment.
    let (ms, rmax) = fragment_masses(mi * (1.0 - ring_frac), n, &mut rng);
    let origin = (b.x[i], b.y[i], b.z[i]);
    let bvel = (b.vx[i], b.vy[i], b.vz[i]);

    let pieces = build_fragments(b, i, p, &axes, &ms, rmax, &mut rng);
    let ring = if n_ring > 0 {
        Some(plan_ring(b, i, p, mi * ring_frac, n_ring, &mut rng))
    } else {
        None
    };
    let mut l_ring = [0.0f64; 3];
    if let Some(r) = &ring {
        for s in r {
            l_ring[0] += s.m * (s.y * s.vz - s.z * s.vy);
            l_ring[1] += s.m * (s.z * s.vx - s.x * s.vz);
            l_ring[2] += s.m * (s.x * s.vy - s.y * s.vx);
        }
    }
    b.dead[i] = true;
    spawn_fragments(
        b,
        pieces,
        bvel,
        [
            l_before[0] - l_ring[0],
            l_before[1] - l_ring[1],
            l_before[2] - l_ring[2],
        ],
    );
    if let Some(ring) = ring {
        add_ring_particles(b, p, ring, bvel);
        let t = format!("ring formed around {}", tag(b, p));
        b.log(EventKind::Tidal, t, origin.0, origin.1);
    }

    b.stats.tidal += 1;
    b.log(EventKind::Tidal, text, origin.0, origin.1);
    true
}

/// Share of a body's mass that a planet's tide spreads into a ring, and the
/// number of ring particles that carry it.
const RING_MASS_FRAC: f64 = 0.6;
const RING_PARTICLES: usize = 24;

/// Ring particles for a body `i` disrupted by planet `p`: on circular orbits
/// about `p`, in the plane of the body's orbit about `p`, at 70–100 % of the
/// distance at which it broke up (about the Roche limit). Draws 3 numbers per
/// particle.
fn plan_ring(
    b: &mut Bodies,
    i: usize,
    p: usize,
    m_ring: f64,
    n: usize,
    rng: &mut XorShift,
) -> Vec<Spawn> {
    let rel = [b.x[i] - b.x[p], b.y[i] - b.y[p], b.z[i] - b.z[p]];
    let v = [b.vx[i] - b.vx[p], b.vy[i] - b.vy[p], b.vz[i] - b.vz[p]];
    let d = (rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]).sqrt();
    let mut nrm = [
        rel[1] * v[2] - rel[2] * v[1],
        rel[2] * v[0] - rel[0] * v[2],
        rel[0] * v[1] - rel[1] * v[0],
    ];
    let nl = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt();
    if nl > 1e-12 {
        nrm = [nrm[0] / nl, nrm[1] / nl, nrm[2] / nl];
    } else {
        nrm = [0.0, 0.0, 1.0];
    }
    let r_min = 1.05 * b.contact_r(p);
    let class = b.class[i];
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let a = (d * (0.7 + 0.3 * rng.next_f64())).max(r_min);
        let phi = rng.next_f64() * std::f64::consts::TAU;
        let jitter = 0.5 + rng.next_f64();
        let vc = (G * b.m[p] / a).sqrt();
        let (o, w) = circular_state(nrm, (0.0, 0.0), a, vc, phi);
        out.push(Spawn {
            x: b.x[p] + o[0],
            y: b.y[p] + o[1],
            z: b.z[p] + o[2],
            vx: b.vx[p] + w[0],
            vy: b.vy[p] + w[1],
            vz: b.vz[p] + w[2],
            m: m_ring / n as f64 * jitter,
            kind: BodyKind::Planet,
            origin: BodyOrigin::TidalDebris,
            class,
            bulk_density: density_gcc(b, i),
            core_frac: b.core_frac_of(i),
            // The ring is made of the disrupted body's material, so it
            // inherits that body's post-shock temperature (not the primary's).
            temp_k: b.temp_k[i],
            name: None,
        });
    }
    // Normalise the jittered masses back to the ring total.
    let tot: f64 = out.iter().map(|s| s.m).sum();
    for s in out.iter_mut() {
        s.m *= m_ring / tot;
    }
    out
}

/// Add ring particles, and give the planet the opposite momentum and first
/// moment so the disruption conserves linear momentum and the centre of mass.
/// The particles keep the material properties `plan_ring` planned (density,
/// iron fraction, temperature); they are the disrupted body's material, not a
/// fresh random draw.
fn add_ring_particles(b: &mut Bodies, p: usize, ring: Vec<Spawn>, bvel: (f64, f64, f64)) {
    let t_imm = b.time + IMMUNITY_TIME;
    let (mut dpx, mut dpy, mut dpz) = (0.0, 0.0, 0.0);
    let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
    for s in ring {
        dpx += s.m * (s.vx - bvel.0);
        dpy += s.m * (s.vy - bvel.1);
        dpz += s.m * (s.vz - bvel.2);
        sx += s.m * (s.x - b.x[p]);
        sy += s.m * (s.y - b.y[p]);
        sz += s.m * (s.z - b.z[p]);
        let k = b.push(s.x, s.y, s.vx, s.vy, s.m, s.kind);
        b.z[k] = s.z;
        b.vz[k] = s.vz;
        b._pz[k] = s.z;
        b.imm[k] = t_imm;
        b.origin[k] = BodyOrigin::TidalDebris;
        b.class[k] = s.class;
        b.bulk_density[k] = s.bulk_density.max(1e-6);
        b.core_frac[k] = s.core_frac.clamp(0.0, 1.0);
        b.temp_k[k] = s.temp_k.max(0.0);
        b.r[k] = b.radius_now(k);
    }
    // The planet takes the ring's opposite first moment (dividing by its own
    // mass keeps the planet+ring centre of mass where it was) and its opposite
    // momentum, so the event conserves both.
    let m_p = b.m[p].max(1e-30);
    b.x[p] -= sx / m_p;
    b.y[p] -= sy / m_p;
    b.z[p] -= sz / m_p;
    b._px[p] = b.x[p];
    b._py[p] = b.y[p];
    b._pz[p] = b.z[p];
    b.vx[p] -= dpx / m_p;
    b.vy[p] -= dpy / m_p;
    b.vz[p] -= dpz / m_p;
    // Collisions look the parent up in the cache; new particles need it now.
    b.refresh_parent_cache();
}

/// Unit vector from primary to body, and a unit tangent to it.
struct TidalAxes {
    u: (f64, f64, f64),
    t: (f64, f64, f64),
}

/// Tangent: in-plane (-uy, ux) for a planar pair, otherwise the part of the
/// relative velocity perpendicular to the tidal axis.
fn tidal_axes(b: &Bodies, i: usize, p: usize) -> TidalAxes {
    let d = ((b.x[i] - b.x[p]).powi(2) + (b.y[i] - b.y[p]).powi(2) + (b.z[i] - b.z[p]).powi(2))
        .sqrt()
        .max(1e-12);
    let (ux, uy, uz) = (
        (b.x[i] - b.x[p]) / d,
        (b.y[i] - b.y[p]) / d,
        (b.z[i] - b.z[p]) / d,
    );
    let (rvx, rvy, rvz) = (b.vx[i] - b.vx[p], b.vy[i] - b.vy[p], b.vz[i] - b.vz[p]);
    let t = if uz == 0.0 && rvz == 0.0 {
        (-uy, ux, 0.0)
    } else {
        let vr = rvx * ux + rvy * uy + rvz * uz;
        let (qx, qy, qz) = (rvx - vr * ux, rvy - vr * uy, rvz - vr * uz);
        let qn = (qx * qx + qy * qy + qz * qz).sqrt();
        if qn > 1e-12 {
            (qx / qn, qy / qn, qz / qn)
        } else {
            let pn = (ux * ux + uy * uy).sqrt().max(1e-12);
            (-uy / pn, ux / pn, 0.0)
        }
    };
    TidalAxes { u: (ux, uy, uz), t }
}

/// Random fragment masses summing to `mi`, and the largest fragment radius.
/// Uses the disruption's private stream, never `b.rng`.
fn fragment_masses(mi: f64, n: usize, rng: &mut XorShift) -> (Vec<f64>, f64) {
    let mut ms: Vec<f64> = (0..n).map(|_| DEBRIS_WEIGHT_MIN + rng.next_f64()).collect();
    let wsum: f64 = ms.iter().sum();
    let mut rmax: f64 = 0.0;
    for m in ms.iter_mut() {
        *m = mi * *m / wsum;
        rmax = rmax.max(planet_true_r(*m));
    }
    (ms, rmax)
}

/// Fragments strung along the tidal axis. Positions and kicks are symmetric
/// about the original body's centre. Draws two jitter numbers per fragment.
fn build_fragments(
    b: &mut Bodies,
    i: usize,
    p: usize,
    axes: &TidalAxes,
    ms: &[f64],
    rmax: f64,
    rng: &mut XorShift,
) -> Vec<Spawn> {
    let n = ms.len();
    let (ux, uy, uz) = axes.u;
    let (tx, ty, tz) = axes.t;
    let step = DISRUPT_STEP * rmax;
    let half = (((n - 1) as f64) / 2.0 * step).max(1e-6);
    let vk = DISRUPT_KICK * (G * b.m[i] / b.r[i].max(1e-6)).sqrt();
    let (bx, by, bz, bvx, bvy, bvz) = (b.x[i], b.y[i], b.z[i], b.vx[i], b.vy[i], b.vz[i]);
    let prim_r = b.contact_r(p);
    let prim = (b.x[p], b.y[p], b.z[p]);

    let mut pieces: Vec<Spawn> = Vec::with_capacity(n);
    for (k, &mk) in ms.iter().enumerate() {
        let s = (k as f64 - (n - 1) as f64 / 2.0) * step;
        let kick = vk * s / half;

        // Start position: offset along the tidal axis plus a small perpendicular jitter.
        let jx = rng.next_f64() - DISRUPT_JITTER;
        let jy = rng.next_f64() - DISRUPT_JITTER;
        let pos = (
            bx + ux * s + tx * jx * rmax,
            by + uy * s + ty * jy * rmax,
            bz + uz * s + tz * jy * rmax,
        );
        let (fx, fy, fz) =
            keep_outside_primary(pos, prim, prim_r + 1.5 * planet_true_r(mk), axes.u);

        pieces.push(Spawn {
            x: fx,
            y: fy,
            z: fz,
            vx: bvx + ux * kick,
            vy: bvy + uy * kick,
            vz: bvz + uz * kick,
            m: mk,
            kind: BodyKind::Planet,
            origin: BodyOrigin::TidalDebris,
            // Fragments inherit the composition of the body they came from.
            class: b.class[i],
            bulk_density: density_gcc(b, i),
            core_frac: b.core_frac_of(i),
            temp_k: b.temp_k[i],
            name: None,
        });
    }
    pieces
}

/// Push a fragment that would spawn inside the primary back out to `qmin`.
fn keep_outside_primary(
    pos: (f64, f64, f64),
    prim: (f64, f64, f64),
    qmin: f64,
    axis: (f64, f64, f64),
) -> (f64, f64, f64) {
    let (mut qx, mut qy, mut qz) = (pos.0 - prim.0, pos.1 - prim.1, pos.2 - prim.2);
    let mut qd = (qx * qx + qy * qy + qz * qz).sqrt();
    if qd >= qmin {
        return pos;
    }
    if qd < 1e-9 {
        (qx, qy, qz) = axis;
        qd = 1.0;
    }
    (
        prim.0 + qx / qd * qmin,
        prim.1 + qy / qd * qmin,
        prim.2 + qz / qd * qmin,
    )
}

/// Add the fragments, correcting each velocity so the cloud's centre of mass
/// moves with the original body (`bvel`). The orbital angular momentum the
/// fragments lost goes into their spin.
fn spawn_fragments(b: &mut Bodies, pieces: Vec<Spawn>, bvel: (f64, f64, f64), l_before: [f64; 3]) {
    // Momentum kick of the cloud relative to the original body.
    let (mut pvx, mut pvy, mut pvz, mut mt) = (0.0, 0.0, 0.0, 0.0);
    for s in &pieces {
        pvx += s.m * (s.vx - bvel.0);
        pvy += s.m * (s.vy - bvel.1);
        pvz += s.m * (s.vz - bvel.2);
        mt += s.m;
    }
    let t_imm = b.time + IMMUNITY_TIME;
    let first = b.len();
    let mut l_after = [0.0f64; 3];
    for s in pieces {
        let (vx, vy, vz) = (s.vx - pvx / mt, s.vy - pvy / mt, s.vz - pvz / mt);
        let k = b.push(s.x, s.y, vx, vy, s.m, s.kind);
        b.z[k] = s.z;
        b.vz[k] = vz;
        b._pz[k] = s.z;
        b.imm[k] = t_imm;
        b.origin[k] = BodyOrigin::TidalDebris;
        b.class[k] = s.class;
        b.bulk_density[k] = s.bulk_density.max(1e-6);
        b.r[k] = b.radius_now(k);
        l_after[0] += s.m * (s.y * vz - s.z * vy);
        l_after[1] += s.m * (s.z * vx - s.x * vz);
        l_after[2] += s.m * (s.x * vy - s.y * vx);
    }
    let dl = [
        l_before[0] - l_after[0],
        l_before[1] - l_after[1],
        l_before[2] - l_after[2],
    ];
    for k in first..b.len() {
        let f = b.m[k] / mt;
        b.set_spin_vec(k, [dl[0] * f, dl[1] * f, dl[2] * f]);
    }
}

/// Sublimate ice from comet-like bodies near their host star.
///
/// A body with `BodyOrigin::has_coma` is active only when it is inside its
/// host's snow line AND has `BodyClass::Icy` — an icy body outside the
/// snow line is dormant, and a rocky body is inert regardless of distance.
/// Active asteroids are the exception: their exposed ice is why they are
/// active even though the model classifies their surface as carbonaceous.
/// Near perihelion the body loses mass to sublimation; that mass goes to the
/// nearest dust field. Below `COMET_DEAD_MASS` the body is removed — it has
/// exhausted its volatiles.
///
/// Rate model: `dm = rate × m × dt` with `rate ∝ flux = L / r²`. At
/// 1 AU from a Sun-like star the loss is `COMET_SUBLIMATE_FLUX_COEFF`
/// per time unit, capped at `COMET_MAX_FRAC_PER_STEP × m` per step.
///
/// No RNG is drawn, so the RNG stream is unchanged from before this
/// feature and every downstream test that hashes on belt-body
/// positions is unaffected.
pub(super) fn comet_sublimate(b: &mut Bodies, dt: f64) {
    // Fast path — most steps have no comet-like bodies at all.
    if !b.origin.iter().any(|o| o.has_coma()) {
        return;
    }
    let n = b.len();
    let hosts = host_list(b);
    if hosts.is_empty() {
        return;
    }
    let t_now = b.time;

    // Host luminosity depends only on the host, so evaluate it once
    // per host rather than once per comet.
    let host_lum: Vec<f64> = hosts
        .iter()
        .map(|&h| luminosity_of(b, h).max(0.0))
        .collect();

    // Deferred operations, so the borrow checker stays happy across
    // the `dust::deposit` calls below.
    let mut mass_updates: Vec<(usize, f64)> = Vec::new();
    let mut to_deposit: Vec<(usize, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64)> = Vec::new();
    let mut to_kill: Vec<usize> = Vec::new();
    let mut to_split: Vec<usize> = Vec::new();
    let split_p_unit = COMET_SPLIT_RATE_PER_YR * time_unit_s() / SECONDS_PER_YEAR;

    for i in 0..n {
        if b.dead[i] || !b.origin[i].has_coma() {
            continue;
        }
        if b.class[i] != BodyClass::Icy && b.origin[i] != BodyOrigin::ActiveAsteroid {
            continue;
        }
        if t_now < b.imm[i] {
            continue;
        }

        // Nearest host determines both the snow-line test and the
        // sublimation flux.
        let mut r_min = f64::INFINITY;
        let mut h_idx = 0usize;
        for (k, &hk) in hosts.iter().enumerate() {
            let d = (b.x[i] - b.x[hk])
                .hypot(b.y[i] - b.y[hk])
                .hypot(b.z[i] - b.z[hk]);
            if d < r_min {
                r_min = d;
                h_idx = k;
            }
        }
        let h = hosts[h_idx];
        let lum = host_lum[h_idx];
        if lum <= 0.0 {
            continue;
        }

        let r_au = r_min / au_in_gm();
        let snow_line_au = 2.7 * lum.sqrt();
        if r_au >= snow_line_au {
            continue;
        }

        let flux = lum / (r_au * r_au).max(1e-9);
        let rate = COMET_SUBLIMATE_FLUX_COEFF * flux;
        let dm = (rate * b.m[i] * dt).min(COMET_MAX_FRAC_PER_STEP * b.m[i]);
        if dm <= 0.0 {
            continue;
        }

        // Anti-sunward unit vector for the dust's initial momentum.
        let (x, y, z, vx, vy, vz) = (b.x[i], b.y[i], b.z[i], b.vx[i], b.vy[i], b.vz[i]);
        let dx = b.x[i] - b.x[h];
        let dy = b.y[i] - b.y[h];
        let dz = b.z[i] - b.z[h];
        let r = dx.hypot(dy).hypot(dz).max(1e-9);
        let (ux, uy, uz) = (dx / r, dy / r, dz / r);

        to_deposit.push((i, x, y, z, vx, vy, vz, dm, ux, uy, uz));
        let new_m = b.m[i] - dm;
        if new_m < COMET_DEAD_MASS {
            to_kill.push(i);
        } else {
            mass_updates.push((i, new_m));
            // Strong heating cracks nuclei apart now and then (hash of id and
            // step, so no RNG stream is consumed).
            let p = split_p_unit * flux.sqrt() * dt;
            if new_m > 8.0 * COMET_DEAD_MASS && unit_hash(b.id[i], b.stats.steps) < p {
                to_split.push(i);
            }
        }
    }

    if !mass_updates.is_empty() || !to_kill.is_empty() {
        mark_energy(b);
    }
    for (i, m) in mass_updates {
        b.set_mass(i, m);
    }
    for (i, x, y, z, vx, vy, vz, dm, ux, uy, uz) in to_deposit {
        if b.comet_grains[i] as usize >= COMET_GRAIN_CAP {
            continue;
        }
        let added = dust::deposit(b, x, y, z, vx, vy, vz, dm, Some((ux, uy, uz)), 0.005);
        b.comet_grains[i] = b.comet_grains[i].saturating_add(added as u32);
    }

    for i in to_split {
        if !b.dead[i] && room(b, 0) > 0 {
            split_comet(b, i);
        }
    }

    let any_killed = !to_kill.is_empty();
    for i in to_kill {
        let text = format!("{} exhausted its volatiles", tag(b, i));
        let (x, y) = (b.x[i], b.y[i]);
        b.dead[i] = true;
        b.log(EventKind::Comet, text, x, y);
    }
    if any_killed {
        b.compact();
    }
}

/// Splitting rate of an active comet at 1 S⊕, per year (grows as √flux). A
/// Halley-type comet, active for ~2 yr per orbit, then splits in a few percent of
/// its returns, in line with the observed few percent per perihelion.
pub const COMET_SPLIT_RATE_PER_YR: f64 = 0.01;
const SECONDS_PER_YEAR: f64 = 3.15576e7;

/// Deterministic pseudo-random number in [0, 1) from two integers (splitmix64).
fn unit_hash(a: u64, b: u64) -> f64 {
    let mut z = a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_add(0xD1B5_4A32_D192_ED03);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// Split comet `i` into two nuclei of 20–50 % / the rest of its mass, drifting
/// apart at a few times the nucleus escape speed. Momentum is conserved. The
/// fragment inherits composition, and its name gains a letter suffix.
fn split_comet(b: &mut Bodies, i: usize) {
    let m = b.m[i];
    let u1 = unit_hash(b.id[i], b.stats.steps ^ 0xA1);
    let u2 = unit_hash(b.id[i], b.stats.steps ^ 0xB2);
    let u3 = unit_hash(b.id[i], b.stats.steps ^ 0xC3);
    let f = 0.2 + 0.3 * u1;
    let (mc, mp) = (m * f, m * (1.0 - f));
    // Random direction on the sphere.
    let (cz, ph) = (2.0 * u2 - 1.0, std::f64::consts::TAU * u3);
    let sz = (1.0 - cz * cz).sqrt();
    let dir = (sz * ph.cos(), sz * ph.sin(), cz);
    let v_esc = (2.0 * G * m / b.r[i].max(1e-12)).sqrt();
    let kick = 3.0 * v_esc;
    mark_energy(b);
    let sep = 2.0 * b.r[i];
    let parent_name = b.name[i].clone();
    let (x, y, z) = (b.x[i], b.y[i], b.z[i]);
    let (vx, vy, vz) = (b.vx[i], b.vy[i], b.vz[i]);
    let class = b.class[i];
    let rho = b.bulk_density[i];
    b.set_mass(i, mp);
    b.vx[i] -= dir.0 * kick * mc / m;
    b.vy[i] -= dir.1 * kick * mc / m;
    b.vz[i] -= dir.2 * kick * mc / m;
    let k = b.push(
        x + dir.0 * sep,
        y + dir.1 * sep,
        vx + dir.0 * kick * mp / m,
        vy + dir.1 * kick * mp / m,
        mc,
        BodyKind::Planet,
    );
    b.z[k] = z + dir.2 * sep;
    b._pz[k] = b.z[k];
    b.vz[k] = vz + dir.2 * kick * mp / m;
    b.origin[k] = b.origin[i];
    b.class[k] = class;
    b.bulk_density[k] = rho;
    b.r[k] = b.radius_now(k);
    b.imm[k] = b.time + IMMUNITY_TIME;
    b.imm[i] = b.time + IMMUNITY_TIME;
    b.name[k] = parent_name.map(|n| format!("{}-B", n.trim_end_matches("-A")));
    b.parent_cache_valid = false;
    let text = format!(
        "{} split in two ({} and {})",
        tag(b, i),
        mass_str(mp),
        mass_str(mc)
    );
    let (ex, ey) = (b.x[i], b.y[i]);
    b.log(EventKind::Comet, text, ex, ey);
}

/// Remove bodies that have escaped the system, promoting heavy ejectees
/// to rogues along the way.
pub(super) fn cull_escaped(b: &mut Bodies) {
    let n = b.len();
    if n == 0 {
        return;
    }

    // Total mass of every non-planetary body — the barycentre that
    // determines whether a body beyond CULL_DIST is unbound.
    let mut prim_m = 0.0;
    for i in 0..n {
        // Dead bodies keep their last mass until `compact`; counting one here
        // would double-book the mass a merge has already moved into the
        // survivor (the same rule `total_momentum` follows).
        if b.dead[i] {
            continue;
        }
        if !matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet) {
            prim_m += b.m[i];
        }
    }
    let cd2 = CULL_DIST * CULL_DIST;
    let hcd2 = HARD_CULL_DIST * HARD_CULL_DIST;
    let v_esc_sq = 2.0 * G * prim_m;
    let hosts: Vec<usize> = (0..n)
        .filter(|&i| !b.dead[i] && is_host_kind(b.kind[i]))
        .collect();

    let mut gone: Vec<usize> = Vec::new();
    let mut promoted: Vec<usize> = Vec::new();
    for i in 0..n {
        if b.dead[i] || !matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet) {
            continue;
        }
        let d2 = b.x[i] * b.x[i] + b.y[i] * b.y[i] + b.z[i] * b.z[i];
        if d2 < cd2 {
            continue;
        }
        // A planet near any host star is not an escapee, even if that
        // star is far from the origin (wide companions, e.g. Proxima).
        let near_host = hosts.iter().any(|&h| {
            let dx = b.x[i] - b.x[h];
            let dy = b.y[i] - b.y[h];
            let dz = b.z[i] - b.z[h];
            dx * dx + dy * dy + dz * dz < cd2
        });
        if near_host {
            continue;
        }
        let v2 = b.vx[i] * b.vx[i] + b.vy[i] * b.vy[i] + b.vz[i] * b.vz[i];

        // Hard-cull everything past the outer boundary. This applies
        // regardless of origin, motion, or mass — it's the final
        // safety net against unbounded accumulation.
        if d2 > hcd2 {
            gone.push(i);
            continue;
        }

        // Past CULL_DIST but inside HARD_CULL_DIST: cull unbound
        // outbound bodies unless they are rogues (which we track the
        // full distance), or heavy enough to *become* rogues.
        let d = d2.sqrt();
        let unbound_out =
            v2 > v_esc_sq / d && b.x[i] * b.vx[i] + b.y[i] * b.vy[i] + b.z[i] * b.vz[i] > 0.0;
        if !unbound_out {
            continue;
        }

        match b.origin[i] {
            BodyOrigin::RoguePlanet => {
                // A rogue is tracked all the way to HARD_CULL_DIST
                // so the user can watch it cross the outer system.
            }
            BodyOrigin::Interstellar | BodyOrigin::InterstellarComet => {
                // ISOs cull at CULL_DIST — same threshold as the
                // interstellar-object feature established. A real
                // ISO is unobservable within a few tens of AU;
                // tracking it to 6,680 AU would show nothing new.
                gone.push(i);
            }
            _ => {
                if b.m[i] >= ROGUE_MIN_MASS {
                    // Heavy ejectee → promote to rogue, keep tracking.
                    promoted.push(i);
                } else {
                    // Small ejectee → cull as before.
                    gone.push(i);
                }
            }
        }
    }

    if gone.is_empty() && promoted.is_empty() {
        return;
    }
    mark_energy(b);

    // Promotion comes first so its log entry precedes any subsequent
    // cull (a body can't be both promoted and culled in one pass —
    // promoted bodies are inside HARD_CULL_DIST).
    for i in promoted {
        b.origin[i] = BodyOrigin::RoguePlanet;
        let (x, y) = (b.x[i], b.y[i]);
        let text = format!("{} ejected into interstellar space", tag(b, i));
        b.log(EventKind::Eject, text, x, y);
    }

    for i in gone {
        let (kind, text) = match b.origin[i] {
            BodyOrigin::Interstellar | BodyOrigin::InterstellarComet => (
                EventKind::Interstellar,
                format!("{} left the system outbound", tag(b, i)),
            ),
            BodyOrigin::RoguePlanet => {
                (EventKind::Escape, format!("{} left the system", tag(b, i)))
            }
            _ => (
                EventKind::Escape,
                format!("{} escaped the system", tag(b, i)),
            ),
        };
        let (x, y) = (b.x[i], b.y[i]);
        b.dead[i] = true;
        b.stats.escaped += 1;
        b.log(kind, text, x, y);
    }
    b.compact();
}
