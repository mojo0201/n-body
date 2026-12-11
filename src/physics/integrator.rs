//! Leapfrog and Yoshida steps, rung-adaptive block stepping, and the
//! top-level `advance` entry point.
//!
//! Two integrators live here:
//!
//!   * `leapfrog_step` — one kick-drift-kick velocity-Verlet step over every
//!     body, used as the building block of both schemes below.
//!   * `yoshida_step`  — a 3-stage symmetric composition of leapfrog with
//!     weights `Y_W1, Y_W0, Y_W1`, which cancels the leading third-order
//!     error and leaves 4th-order accuracy. Used when the whole population
//!     can share one step size.
//!
//! For larger or stiffer populations `step_block` runs `2^kmax` sub-ticks of
//! the same leapfrog, where each body takes a step of `dt / 2^rung` and the
//! rung may change between sub-ticks when the body's `dtl` (largest safe step)
//! shifts. One Barnes-Hut tree is built per block, on its final sub-tick:
//! that is the only tick the cold bodies that walk it are active on.

use super::*;

/// One kick-drift-kick leapfrog (velocity-Verlet) step of size `dt`.
///
/// The half-kicks at the ends compose with the half-kick from the next call,
/// so each body effectively uses the average of the accelerations at the
/// start and end of its drift — that is what makes the integrator symplectic
/// and time-reversible. `compute_accel` is the expensive part; the three
/// velocity/position loops are memory-bandwidth bound on their own.
#[inline]
pub(super) fn leapfrog_step(b: &mut Bodies, dt: f64, limiter: bool) {
    // Destructured columns (not `b.x[i]`) so the elementwise loops can
    // vectorise; the arithmetic is unchanged, see `drift_and_snapshot`.
    {
        let Bodies {
            x,
            y,
            z,
            vx,
            vy,
            vz,
            ax,
            ay,
            az,
            ..
        } = b;
        let n = x.len();
        for i in 0..n {
            vx[i] += 0.5 * ax[i] * dt;
            vy[i] += 0.5 * ay[i] * dt;
            vz[i] += 0.5 * az[i] * dt;
            x[i] += vx[i] * dt;
            y[i] += vy[i] * dt;
            z[i] += vz[i] * dt;
        }
    }
    // The half-kick below (and the next sub-step's opening one) reads this
    // acceleration, so its velocity-dependent PN part is evaluated at the
    // velocity that half-kick produces.
    compute_accel_kick(b, limiter, 0.5 * dt);
    let Bodies {
        vx,
        vy,
        vz,
        ax,
        ay,
        az,
        ..
    } = b;
    let n = vx.len();
    for i in 0..n {
        vx[i] += 0.5 * ax[i] * dt;
        vy[i] += 0.5 * ay[i] * dt;
        vz[i] += 0.5 * az[i] * dt;
    }
}

/// Smallest `k in 0..=MAX_RUNG` such that `2^k >= dt / lim`, or `0` if `lim`
/// is not finite or already at least `dt` (meaning the body can take the
/// full block step unhalved).
///
/// Extracted from `log2(x).ceil()` so the result is exact at power-of-two
/// boundaries: `log2(4.0)` can return `2.0000004` on some platforms, which
/// would round up to rung 3 for what is genuinely rung 2. The bit path is
/// also libm-free, which matters because this is called once per body per
/// sub-tick from the rung-promotion loop in `step_block`.
#[inline]
pub(super) fn rung_for(lim: f64, dt: f64) -> u8 {
    // An unknown (NaN) limit takes the tightest step rather than the coarsest:
    // it must never be interpreted as "take the whole block step". This is
    // defence in depth: the force kernels' running maxima drop NaN terms, so a
    // NaN *state* reports ∞ here while its acceleration is NaN, and once a body
    // with mass is NaN every acceleration is NaN within a step anyway.
    if lim.is_nan() {
        return MAX_RUNG;
    }
    if lim.is_finite() && lim < dt {
        let x = dt / lim;
        let bits = x.to_bits();
        let exp = (((bits >> 52) & 0x7FF) as i32) - 1023;
        let mantissa = bits & ((1u64 << 52) - 1);
        // x is an exact power of two iff the mantissa is zero; otherwise
        // the smallest k with 2^k >= x is exp + 1.
        let k = if mantissa == 0 { exp } else { exp + 1 };
        k.clamp(0, MAX_RUNG as i32) as u8
    } else {
        0
    }
}

/// Assign every body a rung from its current `dtl`, and return the maximum
/// rung used — the log2 of the number of sub-ticks `step_block` will take.
///
/// Called once per `advance`, before the block is entered. Within the block,
/// individual bodies may still change rungs if their `dtl` shifts; that path
/// goes through the `move_rung` bookkeeping in `step_block`, not through here.
pub(super) fn assign_rungs(b: &mut Bodies, dt: f64) -> u8 {
    let mut kmax = 0;
    for i in 0..b.len() {
        let k = rung_for(b.dtl[i], dt);
        b.rung[i] = k;
        kmax = kmax.max(k);
    }
    kmax
}

/// Save each body's current position into `_px / _py`.
///
/// The swept-sphere collision test treats the segment `_p -> x` as the body's
/// motion since the last snapshot, so this must be called before every drift
/// — both here (once per `yoshida_step`, before the three sub-steps) and once
/// per sub-tick inside `step_block`.
pub(super) fn snapshot_positions(b: &mut Bodies) {
    // Destructured columns rather than `b._px[i] = b.x[i]`: borrowing each
    // `Vec` separately gives LLVM the noalias facts it cannot derive from a
    // single `&mut Bodies`. The values are unchanged either way; the split
    // just lets the copies below become memcpys instead of scalar loops.
    let Bodies {
        x,
        y,
        z,
        vx,
        vy,
        vz,
        _px,
        _py,
        _pz,
        _pvx,
        _pvy,
        _pvz,
        ..
    } = b;
    let n = x.len();
    // Six pure copies: `copy_from_slice` lowers to one memcpy each instead of
    // a scalar copy loop (and is trivially bit-identical).
    _px[..n].copy_from_slice(&x[..n]);
    _py[..n].copy_from_slice(&y[..n]);
    _pz[..n].copy_from_slice(&z[..n]);
    _pvx[..n].copy_from_slice(&vx[..n]);
    _pvy[..n].copy_from_slice(&vy[..n]);
    _pvz[..n].copy_from_slice(&vz[..n]);
}

/// Snapshot every body and drift it by one block sub-tick.
///
/// `_p` is the swept-collision test's start point, so it must be refreshed in
/// the same pass as the drift: the segment `_p -> x` is exactly one sub-tick
/// of motion (`collision_pass_scratch` is called with `chord = true`, which
/// treats it as a single linear drift).
///
/// The columns are destructured so the six stores and three
/// multiply-then-add updates become vectorisable. `b.x[i] += b.vx[i] * dtf`
/// through a single `&mut Bodies` gives the optimiser no proof that the
/// columns are disjoint, and the loop came out scalar
/// (`vmovsd`/`vmulsd`/`vaddsd`) in the profile. `x[i] = x[i] + vx[i] * dtf`
/// is the same multiply-then-add — the value is read once, so nothing is
/// re-rounded, and FP contraction is off, so no FMA can appear.
/// `n_drift_and_snapshot_is_elementwise_exact` pins the operation bit-for-bit.
///
/// Dead bodies are drifted too. They stay in the arrays until the next
/// `compact`, and a collision pass earlier in the prelude may already have
/// written to them.
pub(super) fn drift_and_snapshot(b: &mut Bodies, dtf: f64) {
    drift_and_snapshot_pv::<true>(b, dtf);
}

/// `drift_and_snapshot`, optionally *without* refreshing `_pv` (the velocity
/// half of the snapshot).
///
/// `_pv` exists for `collisions::state_at`'s cubic Hermite, which is only
/// reached with `chord = false` — the Yoshida path. The block stepper always
/// calls `collision_pass_scratch(..., chord = true)`, whose `state_at` takes
/// the exact-linear branch and never reads `_pv`, so refreshing it per
/// sub-tick is three column writes out of twelve that nothing consumes.
///
/// **Coupling:** the block stepper may only pass `PV = false` while it keeps
/// `chord = true`. `m_block_path_never_reads_the_velocity_snapshot` poisons
/// `_pv` and fails if that ever stops holding.
pub(super) fn drift_and_snapshot_pv<const PV: bool>(b: &mut Bodies, dtf: f64) {
    let Bodies {
        x,
        y,
        z,
        vx,
        vy,
        vz,
        _px,
        _py,
        _pz,
        _pvx,
        _pvy,
        _pvz,
        ..
    } = b;
    let n = x.len();
    for i in 0..n {
        let (xi, yi, zi) = (x[i], y[i], z[i]);
        let (vxi, vyi, vzi) = (vx[i], vy[i], vz[i]);
        _px[i] = xi;
        _py[i] = yi;
        _pz[i] = zi;
        if PV {
            _pvx[i] = vxi;
            _pvy[i] = vyi;
            _pvz[i] = vzi;
        }
        x[i] = xi + vxi * dtf;
        y[i] = yi + vyi * dtf;
        z[i] = zi + vzi * dtf;
    }
}

/// Cheap fingerprint of "did a collision pass change anything": body count
/// plus every collision counter.
fn collision_signature(b: &Bodies) -> (usize, [u64; 5]) {
    (
        b.len(),
        [
            b.stats.merges,
            b.stats.impacts,
            b.stats.tidal,
            b.stats.coalesces,
            b.stats.bounces,
        ],
    )
}

/// One fourth-order Yoshida step of size `dt` over the whole population.
///
/// Composes three leapfrog sub-steps with weights `Y_W1, Y_W0, Y_W1` — a
/// symmetric sequence that cancels the base scheme's third-order error and
/// leaves it 4th-order accurate. Used when the population is small and quiet
/// enough that every body can share the same step size (the `kmax == 0` path
/// in `advance`); otherwise the block stepper wins.
///
/// `last` marks the final sub-step of an `advance`: only the force evaluation
/// that ends it needs to refresh the step-size limiter, since the next
/// `advance` reads `dtl` from there and every earlier evaluation is overwritten.
pub(super) fn yoshida_step(b: &mut Bodies, dt: f64, last: bool) {
    snapshot_positions(b);
    leapfrog_step(b, Y_W1 * dt, false);
    leapfrog_step(b, Y_W0 * dt, false);
    leapfrog_step(b, Y_W1 * dt, last);
    let sig = collision_signature(b);
    collision_pass(b, dt, None);
    // A collision changes the body set (merged bodies, fragments, compacted
    // indices), so the accelerations left by the last force evaluation are
    // stale for those bodies. The next step's opening half-kick would use
    // them and break momentum conservation; refresh them now.
    if collision_signature(b) != sig {
        compute_accel(b);
    }
    settle_energy(b);
    b.time += dt;
}

// ---------------------------------------------------------------------------
// Per-rung index lists
// ---------------------------------------------------------------------------

/// Recompute `by_rung`, `bucket_pos`, and `hot` from the current `b.rung`.
///
/// `by_rung[r]` is the index list of bodies on rung `r`; `bucket_pos[i]` is
/// body `i`'s slot inside its bucket, so `move_rung` can swap-remove in O(1);
/// and `hot` is the union of rungs `>= 1`, kept sorted so `collision_pass`
/// gets an ascending index list (which is what `find_collisions_hot`'s fast
/// pair-ordering contract expects).
///
/// Called only when the *set* of bodies changes — a compact, or a collision
/// that spawned or killed bodies. Rung changes within a block go through
/// `move_rung`, which does not rebuild.
pub(super) fn rebuild_rung_lists(
    b: &Bodies,
    kmax: u8,
    by_rung: &mut [Vec<u32>],
    bucket_pos: &mut Vec<u32>,
    hot: &mut Vec<usize>,
) {
    debug_assert_eq!(by_rung.len(), kmax as usize + 1);
    for v in by_rung.iter_mut() {
        v.clear();
    }
    if bucket_pos.len() != b.len() {
        bucket_pos.resize(b.len(), 0);
    }
    for (i, pos) in bucket_pos.iter_mut().enumerate() {
        let r = b.rung[i].min(kmax) as usize;
        *pos = by_rung[r].len() as u32;
        by_rung[r].push(i as u32);
    }
    hot.clear();
    for list in by_rung.iter().take(kmax as usize + 1).skip(1) {
        hot.extend(list.iter().map(|&x| x as usize));
    }
    hot.sort_unstable();
}

/// Move body `i` from `by_rung[old_r]` to `by_rung[new_r]` in O(1).
///
/// Removes by swapping with the last element of the old bucket, updating the
/// swapped element's `bucket_pos` entry, then pushes onto the new bucket. The
/// caller is responsible for keeping the `hot` list in sync when either the
/// old or new rung is 0 (see the rung-change branch in `step_block`).
#[inline]
pub(super) fn move_rung(
    i: u32,
    old_r: usize,
    new_r: usize,
    by_rung: &mut [Vec<u32>],
    bucket_pos: &mut [u32],
) {
    let pos = bucket_pos[i as usize] as usize;
    let last = by_rung[old_r].pop().unwrap();
    if pos < by_rung[old_r].len() {
        by_rung[old_r][pos] = last;
        bucket_pos[last as usize] = pos as u32;
    }
    bucket_pos[i as usize] = by_rung[new_r].len() as u32;
    by_rung[new_r].push(i);
}

// ---------------------------------------------------------------------------
// Block stepper
// ---------------------------------------------------------------------------

/// The rung a body takes after a sub-tick: at most one step finer per
/// sub-tick (so the half-kicks on either side stay consistent), and never
/// finer than the sub-tick grid allows at this position in the block.
fn next_rung(dtl: f64, dt: f64, current: u8, kmax: u8, trailing_zeros: usize) -> u8 {
    let mut k = rung_for(dtl, dt).min(kmax);
    while k < current && trailing_zeros < (kmax - k) as usize {
        k += 1;
    }
    k
}

/// Keep `hot` (the sorted set of bodies with rung > 0) in sync when a body
/// crosses the rung-0 boundary.
fn track_hot(hot: &mut Vec<usize>, body: usize, old_rung: usize, new_rung: usize) {
    match (old_rung == 0, new_rung == 0) {
        (true, false) => {
            if let Err(pos) = hot.binary_search(&body) {
                hot.insert(pos, body);
            }
        }
        (false, true) => {
            if let Ok(pos) = hot.binary_search(&body) {
                hot.remove(pos);
            }
        }
        _ => {}
    }
}

/// Advance by `dt` using `2^kmax` sub-ticks of the leapfrog, with per-body
/// step sizes `dt / 2^rung`.
///
/// Sub-tick bookkeeping. Each body is active on sub-tick `tick` iff
/// `trailing_zeros(tick) >= kmax - rung`, which is equivalent to
/// `tick % 2^(kmax - rung) == 0`. Bodies on rung `r = kmax` therefore move
/// every sub-tick, bodies on `r = kmax - 1` every other sub-tick, and so on.
/// This is the standard "power-of-two block time step" scheduling: every
/// body drifts at exactly one sub-tick rate throughout the block, and the
/// active-set union over rungs `>= r_min` is what `active` holds each tick.
///
/// Tree timing. Only cold (rung-0) bodies walk the Barnes-Hut tree, and they
/// are active on the final sub-tick alone (a rung-0 body needs
/// `trailing_zeros(tick) >= kmax`, and rungs are not updated on that tick), so
/// the tree is built there, after the final drift, from the positions the
/// forces are evaluated at. A tree built at block start was a whole `dt`
/// stale by then: every internal node's centre of mass sat one step behind
/// its bodies, so a cold close pair accepted its own cell and was pulled back
/// towards where it had been (`l_block_tree_is_fresh_for_cold_pairs`). The
/// arena is pooled across blocks; when `compact()` remaps the body indices
/// mid-block only the rung lists are rebuilt.
///
/// Half-kick ordering. Each body's sub-step is: half-kick with its *old* rung
/// size `h`, re-evaluate its `dtl`, half-kick with its *new* rung size `h2`.
/// Using different half-kicks across a rung change is what keeps the
/// symplectic structure across the transition — both halves correspond to the
/// same kick-drift-kick interval, just at different resolutions.
/// Reusable allocations for the rung-block stepper.
///
/// The app takes one base step after another, so allocating the rung lists, the
/// collision scratch and the tree on every step was pure churn (tens of MB/s at
/// large n). The scratch travels with `Bodies`: `BlockJob::begin` takes it,
/// `run` returns it on completion, and a paused job keeps it. `Clone` and
/// `copy_from` drop it, because those are the snapshot paths.
#[derive(Default)]
pub struct BlockScratch {
    pub(super) tree: Option<Tree>,
    pub(super) cold: ColdScan,
    pub(super) by_rung: Vec<Vec<u32>>,
    pub(super) bucket_pos: Vec<u32>,
    pub(super) hot: Vec<usize>,
    pub(super) active: Vec<u32>,
    pub(super) rung_dt: Vec<f64>,
}

impl Clone for BlockScratch {
    fn clone(&self) -> Self {
        // Scratch is never carried by a clone (a snapshot needs none of it),
        // and the contained types are not themselves `Clone`.
        Self::default()
    }
}

/// A rung block in progress. `begin` does the block prelude, `run` executes
/// sub-ticks (optionally pausing between them so the physics thread can
/// release the shared lock), and the last `run` does the block epilogue.
/// Running it to completion in one call is arithmetically identical to the
/// old single-function `step_block`.
pub(super) struct BlockJob {
    dt: f64,
    kmax: u8,
    ticks: u32,
    dtf: f64,
    tick: u32,
    p0: (f64, f64, f64),
    rung_dt: Vec<f64>,
    tree: Option<Tree>,
    tree_len: usize,
    by_rung: Vec<Vec<u32>>,
    bucket_pos: Vec<u32>,
    hot: Vec<usize>,
    active: Vec<u32>,
    /// Per-sub-tick collision sweep scratch (hot-vs-cold buffers).
    cold_scan: ColdScan,
    stale_accel: bool,
}

/// (Re)build the block's Barnes-Hut tree into `slot`, reusing the arena.
///
/// Below `BH_THRESHOLD` the direct path is used and the slot is dropped (as
/// before). Above it, a rebuild refills the existing node arena instead of
/// allocating two body-sized buffers, which matters because a block rebuilds
/// once at the start and again after every collision that changes the set.
fn build_tree(slot: &mut Option<Tree>, b: &Bodies) {
    if b.len() < BH_THRESHOLD {
        *slot = None;
        return;
    }
    match slot {
        Some(t) => t.rebuild(b),
        None => *slot = Some(Tree::build(b)),
    }
}

impl BlockJob {
    pub(super) fn begin(b: &mut Bodies, dt: f64, kmax: u8) -> BlockJob {
        let ticks = 1u32 << kmax;
        let dtf = dt / ticks as f64;
        // Momentum at the start of the block. The full-force path removes the
        // net acceleration (see `compute_accel`). A block updates only some
        // bodies per sub-tick, so the same fix is done once at the block end.
        let (p0x, p0y, p0z, _) = total_momentum(&*b);
        // Reuse the previous block's allocations. Precomputed sub-tick sizes:
        // rung_dt[r] = dt / 2^r.
        let mut scratch = std::mem::take(&mut b.blk);
        let mut rung_dt = std::mem::take(&mut scratch.rung_dt);
        rung_dt.clear();
        rung_dt.extend((0..=(kmax as usize)).map(|r| dt / (1u64 << r) as f64));

        // First half-kick of the block, at each body's assigned rung size.
        let n0 = b.len();
        for i in 0..n0 {
            let h = rung_dt[b.rung[i].min(kmax) as usize];
            b.vx[i] += 0.5 * b.ax[i] * h;
            b.vy[i] += 0.5 * b.ay[i] * h;
            b.vz[i] += 0.5 * b.az[i] * h;
        }

        // Build the BH tree once for the whole block. See the doc comment above
        // for why reuse is safe and when it gets rebuilt. The tree stores
        // gravitational source masses, so the column must be current before the
        // build (the first block after a load only has the `push` defaults).
        fill_grav_mass(b);
        // The tree is only read by cold (rung-0) bodies, which are active on
        // the block's final sub-tick alone, so `run` builds it there, from the
        // positions the forces are evaluated at. This only takes the pooled
        // arena.
        let tree = scratch.tree.take();
        let tree_len = b.len();

        // Per-rung index lists and the sorted `hot` set (rung >= 1). Both are
        // rebuilt whenever the body set changes.
        let mut by_rung = std::mem::take(&mut scratch.by_rung);
        by_rung.truncate(kmax as usize + 1);
        while by_rung.len() < kmax as usize + 1 {
            by_rung.push(Vec::new());
        }
        let mut bucket_pos = std::mem::take(&mut scratch.bucket_pos);
        bucket_pos.clear();
        bucket_pos.reserve(b.len().saturating_sub(bucket_pos.capacity()));
        let mut hot = std::mem::take(&mut scratch.hot);
        hot.clear();
        rebuild_rung_lists(&*b, kmax, &mut by_rung, &mut bucket_pos, &mut hot);

        // Sized for the worst case: every body active, plus up to
        // FRAG_COUNT_MAX spawned during this block. Reallocs if a bigger
        // disruption lands, but a quiet block never grows.
        let mut active = std::mem::take(&mut scratch.active);
        active.clear();
        active.reserve((b.len() + FRAG_COUNT_MAX).saturating_sub(active.capacity()));
        // A block rebuilds its rung lists (and so its hot/cold split) here, so
        // the cold spatial index carried over from the previous block is stale.
        let mut cold_scan = std::mem::take(&mut scratch.cold);
        invalidate_cold_index(&mut cold_scan);
        // Set when the final sub-tick's collision pass changed the body set: the
        // accelerations from that tick's force evaluation are then stale.

        BlockJob {
            dt,
            kmax,
            ticks,
            dtf,
            tick: 0,
            p0: (p0x, p0y, p0z),
            rung_dt,
            tree,
            tree_len,
            by_rung,
            bucket_pos,
            hot,
            active,
            cold_scan,
            stale_accel: false,
        }
    }

    /// Run sub-ticks until the block is done (returns true) or `keep_going`
    /// returns false after a tick (returns false; call again to resume).
    pub(super) fn run(&mut self, b: &mut Bodies, mut keep_going: impl FnMut() -> bool) -> bool {
        let (dt, kmax, ticks, dtf) = (self.dt, self.kmax, self.ticks, self.dtf);
        let rung_dt = std::mem::take(&mut self.rung_dt);
        let mut tree = self.tree.take();
        let mut tree_len = self.tree_len;
        let mut by_rung = std::mem::take(&mut self.by_rung);
        let mut bucket_pos = std::mem::take(&mut self.bucket_pos);
        let mut hot = std::mem::take(&mut self.hot);
        let mut active = std::mem::take(&mut self.active);
        let mut cold_scan = std::mem::take(&mut self.cold_scan);
        let mut stale_accel = self.stale_accel;
        for tick in (self.tick + 1)..=ticks {
            // Drift everyone by the sub-tick dtf, snapshotting the old position
            // for the swept collision test in the same pass. One call rather
            // than an inline loop so the operation is testable on its own and
            // the columns can be borrowed disjointly (see the helper).
            //
            // `_pv` is deliberately not refreshed: this loop always resolves
            // collisions with `chord = true`, whose `state_at` never reads it
            // (`drift_and_snapshot_pv` documents the coupling).
            drift_and_snapshot_pv::<false>(b, dtf);

            // The body count changes when a previous sub-tick's `collision_pass`
            // compacted `b`, or when the user edited the system while this step was
            // paused. Either remaps every index, so rebuild the tree and the rung
            // lists before the active set is taken from them.
            if b.len() != tree_len {
                // Newborn bodies (fragments) only have the `push` default in
                // `grav_mass`, so refresh the column before the rebuild.
                fill_grav_mass(b);
                tree_len = b.len();
                rebuild_rung_lists(&*b, kmax, &mut by_rung, &mut bucket_pos, &mut hot);
                super::collisions::invalidate_cold_index(&mut cold_scan);
            }

            // Active set for this sub-tick: bodies whose rung r has
            // `trailing_zeros(tick) >= kmax - r`, i.e. the union of the cached
            // buckets for rungs r >= r_min.
            let tz = tick.trailing_zeros() as usize;
            let r_min = (kmax as usize).saturating_sub(tz);
            active.clear();
            for list in by_rung.iter().take(kmax as usize + 1).skip(r_min) {
                active.extend_from_slice(list);
            }

            // Force evaluation for the active subset only. Cold bodies walk
            // the tree, and they are active only when `r_min == 0` (the final
            // sub-tick), so the tree is built here, after this tick's drift:
            // a tree built at block start is a whole `dt` stale by then. Hot
            // bodies never read it, so the other ticks pass none.
            let tree_now = if r_min == 0 && !by_rung[0].is_empty() {
                build_tree(&mut tree, &*b);
                tree.as_ref()
            } else {
                None
            };
            eval_forces_with(b, &active, tree_now);
            if needs_pn(b) {
                // Each active body's PN terms at the velocity its own
                // second half-kick (rung step `h`) will leave it with.
                add_pn_corrections_predicted(b, Some(&active), |b, i| {
                    0.5 * rung_dt[b.rung[i].min(kmax) as usize]
                });
            }

            // Second half-kick (with old rung), re-evaluate this body's dtl,
            // promote its rung if it now needs a finer step, then apply the
            // second half-kick with the (possibly different) new rung.
            for &iu in &active {
                let i = iu as usize;
                let r = b.rung[i].min(kmax);
                let h = rung_dt[r as usize];
                b.vx[i] += 0.5 * b.ax[i] * h;
                b.vy[i] += 0.5 * b.ay[i] * h;
                b.vz[i] += 0.5 * b.az[i] * h;

                if tick < ticks {
                    let k = next_rung(b.dtl[i], dt, r, kmax, tz);
                    let (old_r, new_r) = (r as usize, k as usize);
                    if new_r != old_r {
                        move_rung(iu, old_r, new_r, &mut by_rung, &mut bucket_pos);
                        track_hot(&mut hot, i, old_r, new_r);
                    }
                    b.rung[i] = k;
                    let h2 = rung_dt[k as usize];
                    b.vx[i] += 0.5 * b.ax[i] * h2;
                    b.vy[i] += 0.5 * b.ay[i] * h2;
                    b.vz[i] += 0.5 * b.az[i] * h2;
                }
            }

            // Collision resolution and energy bookkeeping. Any change to the
            // body set (length or any collision statistic) means the cached tree
            // and rung lists must be rebuilt on the next sub-tick. When `hot`
            // is empty the collision pass is skipped entirely, so the stats
            // cannot change — that is why the snapshot lives inside the guard.
            let mut needs_rebuild = b.len() != tree_len;
            if !hot.is_empty() {
                let stats_before = (
                    b.stats.merges,
                    b.stats.impacts,
                    b.stats.tidal,
                    b.stats.coalesces,
                    b.stats.bounces,
                );
                collision_pass_scratch(b, dtf, Some(&hot), &mut cold_scan, true);
                let stats_after = (
                    b.stats.merges,
                    b.stats.impacts,
                    b.stats.tidal,
                    b.stats.coalesces,
                    b.stats.bounces,
                );
                needs_rebuild = needs_rebuild || stats_before != stats_after;
            }
            stale_accel = needs_rebuild;
            if needs_rebuild {
                // Same reason as above: a collision may have spawned rubble.
                fill_grav_mass(b);
                tree_len = b.len();
                rebuild_rung_lists(&*b, kmax, &mut by_rung, &mut bucket_pos, &mut hot);
                super::collisions::invalidate_cold_index(&mut cold_scan);
            }

            b.time += dtf;
            self.tick = tick;
            if tick < ticks && !keep_going() {
                self.rung_dt = rung_dt;
                self.tree = tree;
                self.tree_len = tree_len;
                self.by_rung = by_rung;
                self.bucket_pos = bucket_pos;
                self.hot = hot;
                self.active = active;
                self.cold_scan = cold_scan;
                self.stale_accel = stale_accel;
                return false;
            }
        }
        // Close the energy ledger once per block. `collision_pass_scratch`
        // opens it before the first pair is moved; closing it after every
        // sub-tick paid two O(n²) energy sums per sub-tick, and a resolved
        // disk can have a moved contact on all 256 sub-ticks of a base step.
        // The total booked over the block is the same (the integrator's own
        // drift over one step is a tiny part of it), and the diagnostic is
        // still settled before the block's momentum correction.
        settle_energy(b);
        // Refresh accelerations for the next block's opening half-kick if the last
        // collision pass reshuffled the bodies.
        if stale_accel {
            compute_accel(b);
        }
        remove_momentum_drift(b, self.p0);

        // Hand the pooled allocations back to the bodies; the next base step
        // reuses them instead of allocating a tree, three index lists and the
        // collision scratch again.
        b.blk = BlockScratch {
            tree,
            cold: cold_scan,
            by_rung,
            bucket_pos,
            hot,
            active,
            rung_dt,
        };
        true
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Advance the whole system by `dt`.
///
/// Dispatches to `yoshida_step` (uniform 4th-order, cheap) for small quiet
/// populations, or `step_block` (rung-adaptive leapfrog with a `2^kmax`
/// sub-tick block) otherwise. After integration, runs the once-per-step
/// housekeeping: stellar evolution, dust, debris coalescence, tidal break-up,
/// comet sublimation, escape culling, and the final energy snapshot.
///
/// The parent cache is refreshed at most once every 100 steps: each refresh
/// is O(n²) per body for `find_parent`, but parent relationships only change
/// when a body crosses into a different Hill sphere, so amortising over 100
/// steps is more than fast enough even at n = 1000.
pub fn advance(b: &mut Bodies, dt: f64) {
    if let Some(mut job) = advance_begin(b, dt) {
        advance_run(&mut job, b, || true);
    }
}

/// An `advance` in progress; see `advance_begin` / `advance_run`.
pub struct AdvanceJob {
    dt: f64,
    block: Option<BlockJob>,
    /// Yoshida path: sub-steps still to take, each of size `yh`.
    yoshida_left: usize,
    yh: f64,
    /// Set once integration is done; the dust pass may still be pending.
    integrated: bool,
    dust: Option<dust::DustPass>,
}

/// Start an advance of `dt`. Small quiet systems (Yoshida path) integrate
/// right here; larger ones only prepare a rung block that `advance_run`
/// executes. `None` when there is nothing to do.
pub fn advance_begin(b: &mut Bodies, dt: f64) -> Option<AdvanceJob> {
    let n = b.len();
    if n == 0 {
        return None;
    }
    if !b.parent_cache_valid || b.stats.steps.saturating_sub(b.parent_cache_step) >= 100 {
        b.refresh_parent_cache();
    }
    let kmax = assign_rungs(b, dt);
    b.stats.max_rung = kmax;
    let substeps = 1usize << kmax;
    let work = n.saturating_mul(n).saturating_mul(3 * substeps);
    if n < YOSHIDA_MAX_N && work <= YOSHIDA_WORK_MAX {
        let h = dt / substeps as f64;
        b.stats.last_nsub = substeps as u32;
        Some(AdvanceJob {
            dt,
            block: None,
            yoshida_left: substeps,
            yh: h,
            integrated: false,
            dust: None,
        })
    } else {
        b.stats.last_nsub = 1u32 << kmax;
        Some(AdvanceJob {
            dt,
            block: Some(BlockJob::begin(b, dt, kmax)),
            yoshida_left: 0,
            yh: 0.0,
            integrated: false,
            dust: None,
        })
    }
}

/// Continue an advance. `keep_going` is polled after each sub-tick; when it
/// returns false the call returns `false` and can be resumed later (the
/// caller may release and retake the lock in between). Returns `true` once
/// the whole step, including the housekeeping, has finished.
pub fn advance_run(
    job: &mut AdvanceJob,
    b: &mut Bodies,
    mut keep_going: impl FnMut() -> bool,
) -> bool {
    let dt = job.dt;
    if !job.integrated {
        while job.yoshida_left > 0 {
            let sig_before = collision_signature(b);
            yoshida_step(b, job.yh, job.yoshida_left == 1);
            job.yoshida_left -= 1;
            // A collision can multiply the population (the Moon-forming impact
            // turns 3 bodies into hundreds). The remaining sub-steps were sized
            // for the pre-impact system, and the Yoshida path uses one shared
            // step for every body, so a newborn circumplanetary disk would be
            // integrated with a heliocentric step. Stop the step here; the next
            // advance re-plans the rungs and uses the block stepper.
            if collision_signature(b) != sig_before {
                job.yoshida_left = 0;
            }
            if job.yoshida_left > 0 && !keep_going() {
                return false;
            }
        }
        if let Some(block) = job.block.as_mut()
            && !block.run(b, &mut keep_going)
        {
            return false;
        }
        job.integrated = true;
        account_gw_loss(b, dt);
        tidal_dissipation(b, dt);
        yarkovsky(b, dt);
        super::migration::live_gas_disk_migration(b, dt);
        disk_drag(b, dt);
        disk_satellite_torque(b, dt);
        pebble::pebble_accretion(b, dt);
        evolve_stars(b, dt);
        job.dust = dust::evolve_begin(b, dt);
    }
    if let Some(pass) = job.dust.as_mut() {
        if !dust::evolve_run(b, pass, &mut keep_going) {
            return false;
        }
        job.dust = None;
    }
    // A staged Moon-forming disk releases one slice per base step, before the
    // coalescence/Roche passes see the new tracers.
    moon_condense(b);
    coalesce_debris(b);
    debris::roche_infall(b);
    inner_disk::evolve(b, dt);
    radiative_cooling(b, dt);
    tidal_breakup(b);
    comet_sublimate(b, dt);
    cull_escaped(b);
    settle_energy(b);
    b.stats.steps += 1;
    true
}
