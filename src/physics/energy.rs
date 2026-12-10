//! Energy and angular-momentum bookkeeping.
//!
//! These routines are diagnostics, not physics: they read the current
//! `Bodies` state and never mutate it.  They are called from the
//! simulation loop's statistics hooks, so their cost lands on the hot
//! path and the potential-energy sum in particular is worth making
//! cache- and thread-friendly.

use super::*;

/// Cut-over below which we skip rayon.  For small `n` the per-task
/// dispatch cost (work-stealing, channel ops) exceeds the work itself;
/// around 128 bodies the parallel path reliably wins on 4+ cores.
const PE_PAR_THRESHOLD: usize = 128;

/// Gravitational source mass of body `k`: rubble tracers are scaled by
/// `RUBBLE_GRAV_FRAC` (the Moon embryo is a real satellite nucleus and keeps
/// its mass). Every conservation quantity uses this convention; the force
/// kernels build the same column in `fill_grav_mass`.
#[inline]
pub(super) fn source_mass_of(b: &Bodies, k: usize) -> f64 {
    let o = b.origin[k];
    if o.is_rubble() && o != BodyOrigin::MoonEmbryo {
        b.m[k] * RUBBLE_GRAV_FRAC
    } else {
        b.m[k]
    }
}

/// Kinetic energy of body `k` under the source-mass convention.
///
/// The dissipative passes book their ΔKE with this, not the inertial mass:
/// `total_energy` (and therefore `energy_drift_pct`) sees rubble tracers at
/// `RUBBLE_GRAV_FRAC`, so a pass that booked the inertial value reported 1000×
/// its real dissipation for a disk body.
#[inline]
pub(super) fn kinetic_of(b: &Bodies, k: usize) -> f64 {
    let (vx, vy, vz) = (b.vx[k], b.vy[k], b.vz[k]);
    0.5 * source_mass_of(b, k) * (vx * vx + vy * vy + vz * vz)
}

/// Source-mass column with dead bodies zeroed.
///
/// `total_energy` is called around collisions, when a killer is still in the
/// arrays; a dead body must contribute nothing. Zeroing its source mass gives
/// that behaviour without a `dead` branch inside the O(n²) pair loop (the
/// branch cost was measurable in collision-heavy scenes, where the ledger runs
/// on every block with a moved contact).
fn source_column(b: &Bodies) -> Vec<f64> {
    (0..b.len())
        .map(|i| if b.dead[i] { 0.0 } else { source_mass_of(b, i) })
        .collect()
}

/// Total mechanical energy `KE + PE`.
///
/// Returns `None` for systems above `ENERGY_MAX_N` so a caller can
/// cheaply refuse to compute an O(n²) diagnostic on huge systems
/// instead of stalling the frame.  The same cap is enforced (silently)
/// by `energy_dissipated_pct`, so the two stay consistent.
///
/// Bodies marked `dead` are skipped, matching `total_momentum`. A killed body
/// keeps its last mass, position and velocity until `compact`, and counting it
/// books its mass twice once a merge has moved that mass into the survivor.
/// `collide` measures its shock energy on either side of a merge, so a dead
/// body in the sum biases `ImpactRecord::e_heat` — and with it the post-shock
/// temperature and the disk gas lifetime (`disk_gas_years`).
///
/// Both terms use the **gravitational source mass** (`source_masses`, the same
/// rule `fill_grav_mass` applies to the force kernels), not the inertial mass.
/// The force on a body depends only on the *other* body's source mass, so the
/// dynamics are exactly a Hamiltonian system with masses `src`; this is the
/// quantity the integrator conserves. Using the full inertial mass in the
/// potential (the old behaviour) made `energy_drift_pct` report the
/// tracer-scaling mismatch as integrator drift in every rubble scene.
pub fn total_energy(b: &Bodies) -> Option<f64> {
    total_energy_upto(b, ENERGY_MAX_N)
}

/// `total_energy` with an explicit body-count cap.
///
/// `ENERGY_MAX_N` is a *frame* budget: above it the O(n²) potential dominates a
/// render frame, so the public entry point refuses. It is not a physical limit,
/// and a test that must measure the scene *as shipped* passes a larger cap and
/// pays the cost knowingly. Both Solar drift tests need this: the preset is
/// 1 533 bodies, above the cap, so `rebase_energy` stored a zero baseline,
/// `energy_drift_pct` returned `None` at every step, and the `if let Some(d)`
/// in the loop left the asserted maximum at 0.0 — the tests passed without
/// measuring anything from the day the belts pushed the preset past 1 500.
pub(crate) fn total_energy_upto(b: &Bodies, cap: usize) -> Option<f64> {
    let n = b.len();
    if n > cap {
        return None;
    }
    let src = source_column(b);

    // Kinetic energy: independent per-body, so sum in index order for a
    // deterministic result.  Loading velocity into locals lets the
    // compiler keep them in registers across the square. A dead body's source
    // mass is 0, so it contributes nothing without a branch.
    let ke: f64 = (0..n)
        .map(|i| {
            let vx = b.vx[i];
            let vy = b.vy[i];
            let vz = b.vz[i];
            0.5 * src[i] * (vx * vx + vy * vy + vz * vz)
        })
        .sum();

    Some(ke + potential_energy(b, n, &src))
}

/// Contribution of every pair `(i, m)` with `m > i` — i.e. the upper
/// triangle of the symmetric pair matrix.
///
/// `G*src[i]` is hoisted out of the loop: it's invariant per row and
/// turns "one multiply for G, one for m[i], one for m[m]" into a single
/// multiply of the pre-scaled mass.  Rounding is unchanged because
/// `(-G*src[i]) * src[m]` and `-(G*src[i]*src[m])` differ only by sign-bit
/// placement, and `-x + y == y - x` in IEEE 754.
#[inline]
fn row_pe(b: &Bodies, i: usize, n: usize, src: &[f64]) -> f64 {
    // A dead body is not part of the system any more (see `total_energy`).
    if b.dead[i] {
        return 0.0;
    }
    let xi = b.x[i];
    let yi = b.y[i];
    let zi = b.z[i];
    let gmi = -G * src[i];
    let mut s = 0.0;
    for m in (i + 1)..n {
        let dx = b.x[m] - xi;
        let dy = b.y[m] - yi;
        let dz = b.z[m] - zi;
        let r2 = dx * dx + dy * dy + dz * dz + SOFT2;
        // Softened Newtonian potential: -G m_i m_j / sqrt(r² + ε²), with the
        // source masses the force kernels use. `SOFT2` matches the softened
        // force, so this PE is the conserved quantity of the simulated
        // system, not the idealized point-mass one. A dead partner has
        // src[m] = 0 and contributes exactly zero.
        s += gmi * src[m] / r2.sqrt();
    }
    s
}

/// Sum of `row_pe(i, n, src)` for `i = 0..n`.
///
/// Naïve parallelization over `(0..n)` makes row 0 do `n-1` pair
/// evaluations and row `n-1` do zero.  Rayon work-stealing smooths this
/// out but cannot remove the tail: with `T` threads, the last ~`n/2`
/// rows still idle at the end.  We instead pair row `k` with row
/// `n-1-k` so **every** task evaluates exactly `n-1` pairs, giving
/// near-perfect load balance regardless of thread count.  For odd `n`
/// the middle row has no partner and is added serially.
fn potential_energy(b: &Bodies, n: usize, src: &[f64]) -> f64 {
    if n < 2 {
        return 0.0;
    }
    let mid = n / 2;

    let mut pe: f64 = if n >= PE_PAR_THRESHOLD {
        let parts: Vec<f64> = (0..mid)
            .into_par_iter()
            .map(|k| {
                let i = k;
                let j = n - 1 - k;
                let mut s = row_pe(b, i, n, src);
                // `j == i` only when n is odd *and* k == mid, which cannot
                // happen inside 0..mid — but keep the guard for clarity.
                if j != i {
                    s += row_pe(b, j, n, src);
                }
                s
            })
            .collect();
        parts.iter().sum::<f64>()
    } else {
        // Serial path for small n: same pairing, no rayon overhead.
        let mut s = 0.0;
        for k in 0..mid {
            let i = k;
            let j = n - 1 - k;
            s += row_pe(b, i, n, src);
            if j != i {
                s += row_pe(b, j, n, src);
            }
        }
        s
    };

    // Odd n leaves the middle row unmatched by the loop above.
    if n % 2 == 1 {
        pe += row_pe(b, mid, n, src);
    }
    pe
}

/// Total angular momentum, z component, about the center of mass, including
/// intrinsic spin (spin is a scalar about +z).  `L_z = Σ m_i [(r_i - R) × (v_i - V)]_z + Σ spin_i`.
/// This is the quantity collisions and tides exchange with spin. See
/// `total_angular_momentum_vec` for the full vector.
///
/// Two passes on purpose.  The algebraically equivalent one-pass form
/// `L = Σ m_i r_i × v_i − M · R × V` suffers catastrophic cancellation
/// when the CoM is far from the origin (common early in a run, e.g.
/// a cluster collapsing from a wide initial spread), losing most of the
/// significant digits of a quantity we want to conserve to ~1e-12.
/// Subtracting the CoM *before* multiplying keeps every term O(r−R),
/// which is the scale that actually carries the physics.
pub fn total_angular_momentum(b: &Bodies) -> f64 {
    let n = b.len();
    if n == 0 {
        return 0.0;
    }

    // Pass 1: mass-weighted sums → CoM position and velocity.
    let (mut mt, mut mx, mut my, mut mvx, mut mvy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        // Dead bodies are not part of the system (matching `total_energy`).
        if b.dead[i] {
            continue;
        }
        let mi = b.m[i];
        mt += mi;
        mx += mi * b.x[i];
        my += mi * b.y[i];
        mvx += mi * b.vx[i];
        mvy += mi * b.vy[i];
    }
    if mt <= 0.0 {
        // Degenerate system; angular momentum is undefined.
        return 0.0;
    }
    // Divide rather than multiply by `1/mt`: bit-identical to the
    // straightforward form, which makes regression diffs against the
    // previous implementation exact.
    let cx = mx / mt;
    let cy = my / mt;
    let vx = mvx / mt;
    let vy = mvy / mt;

    // Pass 2: cross products about the CoM.  The hoisted differences let
    // LLVM CSE the repeated loads and keep `dx,dy,dvx,dvy` in registers.
    let mut l = 0.0;
    for i in 0..n {
        if b.dead[i] {
            continue;
        }
        let mi = b.m[i];
        let dx = b.x[i] - cx;
        let dy = b.y[i] - cy;
        let dvx = b.vx[i] - vx;
        let dvy = b.vy[i] - vy;
        l += mi * (dx * dvy - dy * dvx) + b.spin[i];
    }
    // The Roche-interior disk's angular momentum about its host (its mass
    // already moves with the host, so its orbital part is counted above).
    l + b.inner_disk.map_or(0.0, |d| d.l[2])
}

/// Snapshot the current energy as the "before" reference for a step.
/// Idempotent: if a snapshot is already pending (e.g. a step was
/// aborted and retried), the earlier one wins so drift accumulates
/// over the whole logical step rather than being reset mid-way.
pub(super) fn mark_energy(b: &mut Bodies) {
    if b.e_pre.is_none() {
        b.e_pre = total_energy(b);
    }
}

/// Compare against the snapshot taken by `mark_energy` and fold the
/// delta into `stats.energy_offset`.  `energy_offset` is a cumulative
/// record of energy injected/removed by non-conservative operations
/// (rebase, merger, resampling); it is subtracted from the raw drift
/// in `energy_drift_pct` so the reported drift reflects only the
/// integrator, not deliberate bookkeeping adjustments.
pub(super) fn settle_energy(b: &mut Bodies) {
    if let Some(e0) = b.e_pre.take()
        && let Some(e1) = total_energy(b)
    {
        b.stats.energy_offset += e1 - e0;
    }
}

/// Re-baseline the energy tracker: the current energy becomes the new
/// "expected" value and the accumulated offset is cleared.  Call this
/// after any operation that intentionally changes the system's energy
/// (adding/removing bodies, resizing the domain) so subsequent drift
/// measurements are meaningful again.
pub fn rebase_energy(b: &mut Bodies) {
    rebase_energy_upto(b, ENERGY_MAX_N);
}

/// `rebase_energy` with an explicit cap; see `total_energy_upto` for why a
/// test measuring a scene above `ENERGY_MAX_N` needs one.
pub(crate) fn rebase_energy_upto(b: &mut Bodies, cap: usize) {
    b.stats.energy0 = total_energy_upto(b, cap).unwrap_or(0.0);
    b.stats.energy_offset = 0.0;
    b.e_pre = None;
}

/// Integrator drift in percent of the baseline energy, *excluding*
/// changes already accounted for by `energy_offset`.
///
/// Uses `|e0|` in the denominator so the sign of the drift is meaningful
/// even for bound (negative-energy) systems.  Returns `None` if the
/// baseline is zero (undefined ratio) or the system exceeds the
/// `ENERGY_MAX_N` cap enforced by `total_energy`.
pub fn energy_drift_pct(b: &Bodies) -> Option<f64> {
    energy_drift_pct_upto(b, ENERGY_MAX_N)
}

/// `energy_drift_pct` with an explicit cap; see `total_energy_upto`.
pub(crate) fn energy_drift_pct_upto(b: &Bodies, cap: usize) -> Option<f64> {
    let e = total_energy_upto(b, cap)?;
    let e0 = b.stats.energy0;
    if e0 == 0.0 {
        return None;
    }
    Some(((e - b.stats.energy_offset - e0) / e0.abs()) * 100.0)
}

/// Fraction of the baseline energy that has been removed or injected by
/// non-conservative operations, in percent.  Complementary to
/// `energy_drift_pct`: drift + dissipated ≈ total change from `energy0`.
pub fn energy_dissipated_pct(b: &Bodies) -> Option<f64> {
    let e0 = b.stats.energy0;
    if e0 == 0.0 || b.len() > ENERGY_MAX_N {
        return None;
    }
    Some(b.stats.energy_offset / e0.abs() * 100.0)
}

/// Full angular-momentum vector about the centre of mass: the orbital
/// `Σ m_i (r_i - R) × (v_i - V)`, plus every body's full spin vector and the
/// Roche-interior disk's (`Bodies::inner_disk`). Magnitude
/// is the number to watch for conservation when orbits are inclined.
pub fn total_angular_momentum_vec(b: &Bodies) -> [f64; 3] {
    let n = b.len();
    let mt: f64 = (0..n).filter(|&i| !b.dead[i]).map(|i| b.m[i]).sum();
    if n == 0 || mt <= 0.0 {
        return [0.0; 3];
    }
    let (mut mx, mut my, mut mz, mut mvx, mut mvy, mut mvz) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        if b.dead[i] {
            continue;
        }
        let mi = b.m[i];
        mx += mi * b.x[i];
        my += mi * b.y[i];
        mz += mi * b.z[i];
        mvx += mi * b.vx[i];
        mvy += mi * b.vy[i];
        mvz += mi * b.vz[i];
    }
    let (cx, cy, cz, vx, vy, vz) = (mx / mt, my / mt, mz / mt, mvx / mt, mvy / mt, mvz / mt);
    let mut l = [0.0f64; 3];
    for i in 0..n {
        if b.dead[i] {
            continue;
        }
        let mi = b.m[i];
        let (dx, dy, dz) = (b.x[i] - cx, b.y[i] - cy, b.z[i] - cz);
        let (dvx, dvy, dvz) = (b.vx[i] - vx, b.vy[i] - vy, b.vz[i] - vz);
        l[0] += mi * (dy * dvz - dz * dvy) + b.spin_x[i];
        l[1] += mi * (dz * dvx - dx * dvz) + b.spin_y[i];
        l[2] += mi * (dx * dvy - dy * dvx) + b.spin[i];
    }
    if let Some(d) = b.inner_disk {
        for k in 0..3 {
            l[k] += d.l[k];
        }
    }
    l
}
