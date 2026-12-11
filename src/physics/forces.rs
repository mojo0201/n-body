//! Gravity evaluation: direct sums, tree walks, and dispatch between them.
//!
//! Every path in this module is written so that the floating-point
//! summation order depends only on body indices — not on thread count,
//! chunk scheduling, or which dispatch branch was taken. That invariant
//! is the reason `DIRECT_CHUNK` is a constant and the parallel reducer
//! is a plain ordered fold rather than `rayon::reduce`.

use super::*;

/// Fixed chunk size for `force_direct_on_parallel`.
///
/// **Do not tune at runtime.** Every parallel j-loop is partitioned into
/// chunks of exactly `DIRECT_CHUNK` bodies starting from a fixed origin
/// (index 0 for the head, `i + 1` for the tail). Because the boundaries
/// are index-derived rather than thread-derived, the ordered fold over
/// chunk partial sums is bit-identical to the serial sum regardless of
/// how many threads ran. Roughly 10 µs of work per chunk on current
/// hardware, which is about the cost of one rayon dispatch.
pub(super) const DIRECT_CHUNK: usize = 2048;

/// PN corrections run when some body moves faster than this fraction of
/// `c`. 1e-5 is about 3 km/s — far below Mercury's 47 km/s, so GR is active
/// for ordinary planetary systems, while a quiet system costs one O(n) scan.
pub(super) const PN_V_OVER_C_MIN: f64 = 1e-5;

/// The 2.5PN drag runs for a pair when `(v_rel / c)^2` is above this value
/// (v_rel above about 300 km/s). `add_pn_corrections` and `account_gw_loss`
/// both use it. Keep them in sync.
pub(super) const GW_REL_V2_MIN: f64 = 1e-6;

/// Serial direct-sum acceleration on body `i`.
///
/// Computes, over all `j != i`:
///   - `sx`, `sy`: the gravitational acceleration on `i`,
///   - `s_max`:  max over j of `(m_i + m_j) / d^3`   (softening strength),
///   - `w_max`:  max over j of `|Δv|^2 / d^3`       (velocity shear),
///
/// then collapses `(s_max, w_max)` through `dt_limit` to a timestep.
///
/// The j-loop is split into `[0, i)` and `(i, n)` rather than carrying a
/// `j == i` branch through the hot loop. This is the canonical serial
/// path: its fp order defines what the parallel variants must reproduce.
pub(super) fn force_direct_on(b: &Bodies, i: usize) -> (f64, f64, f64, f64) {
    force_direct_on_lim::<true>(b, i)
}

/// `force_direct_on` with the step-size limiter optional at compile time.
///
/// `LIMITER = false` removes the per-pair `s_max`/`w_max` work (about a dozen
/// flops per pair) and the `sqrt`-based `dt_limit` entirely. The accelerations
/// are bit-identical either way: the limiter only reads values the force term
/// already computes, and it never feeds back into the sum.
///
/// The returned `dtl` is `f64::INFINITY` when `LIMITER = false` — a sentinel,
/// not a step limit. Callers that ask for no limiter must not store it:
/// `eval_forces_with_lim` skips the `dtl` scatter, which is safe because the
/// only consumers (`assign_rungs` and the block stepper's `next_rung`) are
/// always preceded by a `LIMITER = true` evaluation (see the note on
/// `compute_accel_opt`).
pub(super) fn force_direct_on_lim<const LIMITER: bool>(
    b: &Bodies,
    i: usize,
) -> (f64, f64, f64, f64) {
    let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
    let (mut s_max, mut w_max) = (0.0f64, 0.0f64);
    for (lo, hi) in direct_bounds(i, b.len()) {
        let c = force_direct_range_lim::<LIMITER>(b, i, lo..hi);
        sx += c.0;
        sy += c.1;
        sz += c.2;
        if LIMITER {
            s_max = s_max.max(c.3);
            w_max = w_max.max(c.4);
        }
    }
    let dt = if LIMITER {
        dt_limit(s_max, w_max)
    } else {
        f64::INFINITY
    };
    (sx, sy, sz, dt)
}

/// Chunk bounds over `[0, n) \ {i}` in ascending order. The serial and
/// parallel paths both use this, so both add partial sums in the same order.
fn direct_bounds(i: usize, n: usize) -> impl Iterator<Item = (usize, usize)> {
    let head = (0..i)
        .step_by(DIRECT_CHUNK)
        .map(move |lo| (lo, (lo + DIRECT_CHUNK).min(i)));
    let tail = ((i + 1)..n)
        .step_by(DIRECT_CHUNK)
        .map(move |lo| (lo, (lo + DIRECT_CHUNK).min(n)));
    head.chain(tail)
}

/// One contiguous slab of the j-loop, for `force_direct_on_parallel`.
///
/// Returns the raw `(sx, sy, sz, s_max, w_max)` rather than a finished dt,
/// so the caller can fold several slabs' partial maxima before applying
/// `dt_limit` once.
///
/// Two kernels implement this: a 4-wide AVX2 one (selected at runtime on
/// x86-64) and the scalar reference. They compute **bit-identical per-pair
/// values** — same expression tree for `d²`, `1/(d²·d)` and `(Δv²·inv)·d`,
/// and Rust does not enable fp-contraction, so neither path fuses to FMA —
/// hence `s_max`, `w_max` and `dtl` are the same whichever runs. Only the
/// summation of `sx/sy/sz` differs: the vector kernel adds four interleaved
/// lanes and reduces them pairwise at the end, an association that still
/// depends only on body indices. That is the same contract the scalar
/// ascending-order sum has (thread-count independent), just a different
/// canonical order.
#[inline]
pub(super) fn force_direct_range(
    b: &Bodies,
    i: usize,
    range: std::ops::Range<usize>,
) -> (f64, f64, f64, f64, f64) {
    force_direct_range_lim::<true>(b, i, range)
}

/// `force_direct_range` with the step-size limiter optional at compile time;
/// see `force_direct_on_lim` for the contract. Both kernels take the flag as
/// a `const` parameter so the unused `s`/`w` lanes and the `vx`/`vy`/`vz`
/// loads feeding them disappear from the generated code.
#[inline]
pub(super) fn force_direct_range_lim<const LIMITER: bool>(
    b: &Bodies,
    i: usize,
    range: std::ops::Range<usize>,
) -> (f64, f64, f64, f64, f64) {
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        // SAFETY: `avx2_available()` confirms the CPU implements AVX2.
        return unsafe { force_direct_range_avx2::<LIMITER>(b, i, range) };
    }
    force_direct_range_scalar_lim::<LIMITER>(b, i, range)
}

/// Scalar reference kernel for one contiguous slab of the j-loop.
///
/// Its arithmetic is line-for-line identical to `force_direct_on`'s loop
/// body, which is what makes the chunked result match the serial one, and
/// it is the definition the AVX2 kernel must reproduce value-for-value.
#[inline]
pub(super) fn force_direct_range_scalar(
    b: &Bodies,
    i: usize,
    range: std::ops::Range<usize>,
) -> (f64, f64, f64, f64, f64) {
    force_direct_range_scalar_lim::<true>(b, i, range)
}

#[inline]
pub(super) fn force_direct_range_scalar_lim<const LIMITER: bool>(
    b: &Bodies,
    i: usize,
    range: std::ops::Range<usize>,
) -> (f64, f64, f64, f64, f64) {
    let (xi, yi, zi, mi) = (b.x[i], b.y[i], b.z[i], b.grav_mass[i]);
    let (vxi, vyi, vzi) = (b.vx[i], b.vy[i], b.vz[i]);
    // Pre-slice every column to the range so the loop has no bounds checks.
    // The summation order is unchanged, so results stay bit-identical.
    let xs = &b.x[range.clone()];
    let ys = &b.y[range.clone()];
    let zs = &b.z[range.clone()];
    let ms = &b.grav_mass[range.clone()];
    let vxs = &b.vx[range.clone()];
    let vys = &b.vy[range.clone()];
    let vzs = &b.vz[range];
    let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
    let mut s_max = 0.0f64;
    let mut w_max = 0.0f64;
    // All seven columns are body-parallel, so each covers `range`; the length
    // of any one of them is the loop bound. (This used to be a 7-way `.min()`
    // chain recomputing a constant; it is the `&(*slice)[self]` 2.5 % bucket in
    // the callgrind profile of a Solar System step.)
    let len = xs.len();
    debug_assert!(
        [ys, zs, ms, vxs, vys, vzs].iter().all(|c| c.len() >= len),
        "force_direct_range: body columns have different lengths"
    );
    for k in 0..len {
        let mj = ms[k];
        let dx = xs[k] - xi;
        let dy = ys[k] - yi;
        let dz = zs[k] - zi;
        let d2 = dx * dx + dy * dy + dz * dz + SOFT2;
        let d = d2.sqrt();
        let inv = 1.0 / (d2 * d);
        let f = G * mj * inv;
        sx += f * dx;
        sy += f * dy;
        sz += f * dz;
        if LIMITER {
            let s = (mi + mj) * inv;
            let dvx = vxs[k] - vxi;
            let dvy = vys[k] - vyi;
            let dvz = vzs[k] - vzi;
            let w = (dvx * dvx + dvy * dvy + dvz * dvz) * inv * d;
            s_max = s_max.max(s);
            w_max = w_max.max(w);
        }
    }
    (sx, sy, sz, s_max, w_max)
}

/// True when the CPU implements AVX2. Cached: the probe reads CPUID, and the
/// dispatcher consults it once per slab (about 30 000 times per Solar System
/// step, far below one CPUID's cost).
#[cfg(target_arch = "x86_64")]
#[inline]
fn avx2_available() -> bool {
    use std::sync::OnceLock;
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// `true` when `force_direct_range` dispatches to the vector kernel on this
/// machine. Used by `am_vector_kernel_is_dispatched`.
pub(super) fn direct_kernel_is_vectorised() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        avx2_available()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// How many times the AVX2 kernel has run. Dispatch tests only.
#[cfg(all(test, target_arch = "x86_64"))]
pub(super) static AVX2_KERNEL_CALLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Sum the four lanes of `v` as `(v0 + v2) + (v1 + v3)`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn hsum4(v: std::arch::x86_64::__m256d) -> f64 {
    use std::arch::x86_64::*;
    let lo = _mm256_castpd256_pd128(v);
    let hi = _mm256_extractf128_pd(v, 1);
    let pair = _mm_add_pd(lo, hi);
    let top = _mm_unpackhi_pd(pair, pair);
    _mm_cvtsd_f64(_mm_add_sd(pair, top))
}

/// Largest of the four lanes of `v` (all finite).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn hmax4(v: std::arch::x86_64::__m256d) -> f64 {
    use std::arch::x86_64::*;
    let lo = _mm256_castpd256_pd128(v);
    let hi = _mm256_extractf128_pd(v, 1);
    let pair = _mm_max_pd(lo, hi);
    let top = _mm_unpackhi_pd(pair, pair);
    _mm_cvtsd_f64(_mm_max_sd(pair, top))
}

/// Four-lane AVX2 version of `force_direct_range_scalar`.
///
/// Per pair it evaluates exactly the scalar expression tree, so `s` and `w` —
/// and therefore `s_max`, `w_max` and `dtl` — are bit-identical to the scalar
/// kernel's. Only the `sx/sy/sz` accumulation is restructured: four interleaved
/// lanes, reduced pairwise at the end, plus the `< 4`-element tail in ascending
/// order. Four independent pairs are in flight, which is what hides the
/// `sqrt`/`div` latency that makes the scalar loop the profile's top cost.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn force_direct_range_avx2<const LIMITER: bool>(
    b: &Bodies,
    i: usize,
    range: std::ops::Range<usize>,
) -> (f64, f64, f64, f64, f64) {
    use std::arch::x86_64::*;
    #[cfg(test)]
    AVX2_KERNEL_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    let (xi, yi, zi, mi) = (b.x[i], b.y[i], b.z[i], b.grav_mass[i]);
    let (vxi, vyi, vzi) = (b.vx[i], b.vy[i], b.vz[i]);
    let xs = &b.x[range.clone()];
    let ys = &b.y[range.clone()];
    let zs = &b.z[range.clone()];
    let ms = &b.grav_mass[range.clone()];
    let vxs = &b.vx[range.clone()];
    let vys = &b.vy[range.clone()];
    let vzs = &b.vz[range];
    let len = xs.len();
    debug_assert!(
        [ys, zs, ms, vxs, vys, vzs].iter().all(|c| c.len() >= len),
        "force_direct_range_avx2: body columns have different lengths"
    );

    unsafe {
        let zero = _mm256_setzero_pd();
        let (mut sx, mut sy, mut sz) = (zero, zero, zero);
        let mut s_max = zero;
        let mut w_max = zero;

        let xi_v = _mm256_set1_pd(xi);
        let yi_v = _mm256_set1_pd(yi);
        let zi_v = _mm256_set1_pd(zi);
        let mi_v = _mm256_set1_pd(mi);
        let vxi_v = _mm256_set1_pd(vxi);
        let vyi_v = _mm256_set1_pd(vyi);
        let vzi_v = _mm256_set1_pd(vzi);
        let soft2_v = _mm256_set1_pd(SOFT2);
        let g_v = _mm256_set1_pd(G);
        let one_v = _mm256_set1_pd(1.0);

        let mut k = 0usize;
        while k + 4 <= len {
            let px = _mm256_loadu_pd(xs.as_ptr().add(k));
            let py = _mm256_loadu_pd(ys.as_ptr().add(k));
            let pz = _mm256_loadu_pd(zs.as_ptr().add(k));
            let m = _mm256_loadu_pd(ms.as_ptr().add(k));
            let vx = _mm256_loadu_pd(vxs.as_ptr().add(k));
            let vy = _mm256_loadu_pd(vys.as_ptr().add(k));
            let vz = _mm256_loadu_pd(vzs.as_ptr().add(k));

            let dx = _mm256_sub_pd(px, xi_v);
            let dy = _mm256_sub_pd(py, yi_v);
            let dz = _mm256_sub_pd(pz, zi_v);
            // ((dx² + dy²) + dz²) + SOFT2 — the scalar association verbatim.
            let d2 = _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                    _mm256_mul_pd(dz, dz),
                ),
                soft2_v,
            );
            let d = _mm256_sqrt_pd(d2);
            let inv = _mm256_div_pd(one_v, _mm256_mul_pd(d2, d));
            let f = _mm256_mul_pd(_mm256_mul_pd(g_v, m), inv);
            sx = _mm256_add_pd(sx, _mm256_mul_pd(f, dx));
            sy = _mm256_add_pd(sy, _mm256_mul_pd(f, dy));
            sz = _mm256_add_pd(sz, _mm256_mul_pd(f, dz));

            if LIMITER {
                let s = _mm256_mul_pd(_mm256_add_pd(mi_v, m), inv);
                let dvx = _mm256_sub_pd(vx, vxi_v);
                let dvy = _mm256_sub_pd(vy, vyi_v);
                let dvz = _mm256_sub_pd(vz, vzi_v);
                // ((dvx² + dvy²) + dvz²) · inv · d
                let dv2 = _mm256_add_pd(
                    _mm256_add_pd(_mm256_mul_pd(dvx, dvx), _mm256_mul_pd(dvy, dvy)),
                    _mm256_mul_pd(dvz, dvz),
                );
                let w = _mm256_mul_pd(_mm256_mul_pd(dv2, inv), d);
                // Every operand is finite (d² >= SOFT2), so these are exact maxima.
                s_max = _mm256_max_pd(s_max, s);
                w_max = _mm256_max_pd(w_max, w);
            }
            k += 4;
        }

        let mut sx_t = hsum4(sx);
        let mut sy_t = hsum4(sy);
        let mut sz_t = hsum4(sz);
        let mut s_max_t = hmax4(s_max);
        let mut w_max_t = hmax4(w_max);

        while k < len {
            let mj = *ms.get_unchecked(k);
            let dx = *xs.get_unchecked(k) - xi;
            let dy = *ys.get_unchecked(k) - yi;
            let dz = *zs.get_unchecked(k) - zi;
            let d2 = dx * dx + dy * dy + dz * dz + SOFT2;
            let d = d2.sqrt();
            let inv = 1.0 / (d2 * d);
            let f = G * mj * inv;
            sx_t += f * dx;
            sy_t += f * dy;
            sz_t += f * dz;
            if LIMITER {
                let s = (mi + mj) * inv;
                let dvx = *vxs.get_unchecked(k) - vxi;
                let dvy = *vys.get_unchecked(k) - vyi;
                let dvz = *vzs.get_unchecked(k) - vzi;
                let w = (dvx * dvx + dvy * dvy + dvz * dvz) * inv * d;
                s_max_t = s_max_t.max(s);
                w_max_t = w_max_t.max(w);
            }
            k += 1;
        }
        (sx_t, sy_t, sz_t, s_max_t, w_max_t)
    }
}

/// Parallel-within-body variant of `force_direct_on`.
///
/// Used when the active set is smaller than the thread pool but each
/// body's j-loop is long enough that intra-body parallelism pays. The
/// j-range `[0, n) \ {i}` is cut into `DIRECT_CHUNK`-sized slabs from
/// fixed origins, each slab is evaluated by `force_direct_range`, and
/// the partials are folded **in the order the slabs were emitted** —
/// not in completion order. That ordered fold is what keeps the sum
/// bit-identical to the serial path across every thread count.
pub(super) fn force_direct_on_parallel(b: &Bodies, i: usize) -> (f64, f64, f64, f64) {
    force_direct_on_parallel_lim::<true>(b, i)
}

/// `force_direct_on_parallel` with the step-size limiter optional at compile
/// time; see `force_direct_on_lim`. The chunk boundaries (and therefore the
/// summation order) are the same either way, so the accelerations are
/// bit-identical to the `LIMITER = true` path.
pub(super) fn force_direct_on_parallel_lim<const LIMITER: bool>(
    b: &Bodies,
    i: usize,
) -> (f64, f64, f64, f64) {
    let n = b.len();

    // Enumerate the same chunk bounds `direct_bounds` yields, but from the
    // chunk index (`0..count`) so the parallel iterator owns no bounds Vec.
    // The order is index-derived, so the fold below is still bit-identical to
    // the serial path.
    let head = i.div_ceil(DIRECT_CHUNK);
    let tail = (n - (i + 1)).div_ceil(DIRECT_CHUNK);
    let chunks: Vec<(f64, f64, f64, f64, f64)> = (0..head + tail)
        .into_par_iter()
        .map(|k| {
            let (lo, hi) = if k < head {
                (k * DIRECT_CHUNK, (k * DIRECT_CHUNK + DIRECT_CHUNK).min(i))
            } else {
                let lo = i + 1 + (k - head) * DIRECT_CHUNK;
                (lo, (lo + DIRECT_CHUNK).min(n))
            };
            force_direct_range_lim::<LIMITER>(b, i, lo..hi)
        })
        .collect();

    // Fold in emission order. rayon::reduce would give a different
    // reduction tree and a different last-ULP result.
    let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
    let (mut s_max, mut w_max) = (0.0f64, 0.0f64);
    for c in chunks {
        sx += c.0;
        sy += c.1;
        sz += c.2;
        if LIMITER {
            s_max = s_max.max(c.3);
            w_max = w_max.max(c.4);
        }
    }
    let dt = if LIMITER {
        dt_limit(s_max, w_max)
    } else {
        f64::INFINITY
    };
    (sx, sy, sz, dt)
}

/// Serial pairwise (symmetric) direct sum, used below `PAR_DIRECT_MIN`.
///
/// Exploits Newton's third law: each pair `(i, j)` with `j > i` is
/// visited once and its impulse is applied to both bodies with
/// opposite signs. That halves the work relative to `force_direct_on`
/// but necessarily changes the fp order (body `j` accumulates its `-fj`
/// contributions in ascending `i` order here, versus ascending `j`
/// order in `force_direct_on`). This path is therefore used *only*
/// when no cross-check against the parallel path is possible — i.e.
/// small, fully serial runs.
///
/// Layout notes:
///   - `Bodies` is destructured so each `Vec` is a separate `&mut`,
///     giving LLVM `noalias` facts it cannot derive from indexed access
///     through a single `&mut Bodies`.
///   - `split_at_mut(i + 1)` proves to LLVM that the head write
///     (`ax[i] += axi`) and the tail updates (`ax[j] -= ...`) do not
///     alias, removing a runtime alias check per iteration.
///   - `s_max[i]` and `w_max[i]` are final at the end of iteration
///     `i`, so `dt_limit` is called in place and the separate `dtl`
///     pass is skipped.
pub(super) fn fill_grav_mass(b: &mut Bodies) {
    let n = b.len();
    b.grav_mass.clear();
    b.grav_mass.reserve(n);
    for i in 0..n {
        let o = b.origin[i];
        let g = if o.is_rubble() && o != BodyOrigin::MoonEmbryo {
            b.m[i] * RUBBLE_GRAV_FRAC
        } else {
            b.m[i]
        };
        b.grav_mass.push(g);
    }
}

pub(super) fn compute_accel_direct_sym(b: &mut Bodies) {
    compute_accel_direct_sym_impl::<true>(b);
}

/// `LIMITER = false` skips the per-pair step-size limiter (`dtl` is left as it
/// was); the accelerations are bit-identical either way.
pub(super) fn compute_accel_direct_sym_impl<const LIMITER: bool>(b: &mut Bodies) {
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
        dtl,
        fx_s_max,
        fx_w_max,
        grav_mass,
        ..
    } = b;
    let n = x.len();

    ax[..n].fill(0.0);
    ay[..n].fill(0.0);
    az[..n].fill(0.0);

    // Per-body running maxima; index j is updated by every i < j and
    // finalised once the outer loop reaches j. Reused scratch buffers, so the
    // kernel allocates nothing per call: every element is rewritten before it
    // is read (`resize` fills with 0.0, and each j-slot is finalised by the
    // time the outer loop reaches it).
    fx_s_max.clear();
    fx_w_max.clear();
    if LIMITER {
        fx_s_max.resize(n, 0.0);
        fx_w_max.resize(n, 0.0);
    }
    let s_max: &mut [f64] = &mut fx_s_max[..];
    let w_max: &mut [f64] = &mut fx_w_max[..];

    let xs = &x[..n];
    let ys = &y[..n];
    let zs = &z[..n];
    let ms = &grav_mass[..n];
    let vxs = &vx[..n];
    let vys = &vy[..n];
    let vzs = &vz[..n];
    let axs = &mut ax[..n];
    let ays = &mut ay[..n];
    let azs = &mut az[..n];
    let dtls = &mut dtl[..n];

    for i in 0..n {
        let xi = xs[i];
        let yi = ys[i];
        let zi = zs[i];
        let mi = ms[i];
        let vxi = vxs[i];
        let vyi = vys[i];
        let vzi = vzs[i];
        let mut axi = 0.0;
        let mut ayi = 0.0;
        let mut azi = 0.0;

        // Head/tail split: ax_hi[i] is the accumulator we add to here,
        // ax_rest covers j > i. No fp-order change — j still runs
        // i+1..n in order.
        let (ax_hi, ax_rest) = axs.split_at_mut(i + 1);
        let (ay_hi, ay_rest) = ays.split_at_mut(i + 1);
        let (az_hi, az_rest) = azs.split_at_mut(i + 1);
        let (sm_hi, sm_rest) = s_max.split_at_mut(if LIMITER { i + 1 } else { 0 });
        let (wm_hi, wm_rest) = w_max.split_at_mut(if LIMITER { i + 1 } else { 0 });
        let mut si = if LIMITER { sm_hi[i] } else { 0.0 };
        let mut wi = if LIMITER { wm_hi[i] } else { 0.0 };

        for k in 0..(n - i - 1) {
            let j = k + i + 1;
            let mj = ms[j];
            let dx = xs[j] - xi;
            let dy = ys[j] - yi;
            let dz = zs[j] - zi;
            let d2 = dx * dx + dy * dy + dz * dz + SOFT2;
            let d = d2.sqrt();
            let inv = 1.0 / (d2 * d);

            // Pairwise: i gets +f_i * Δ, j gets -f_j * Δ. Physically
            // these are equal and opposite impulses; numerically they
            // are independent accumulations and hence need the split.
            let fi = G * mj * inv;
            let fj = G * mi * inv;
            axi += fi * dx;
            ayi += fi * dy;
            azi += fi * dz;
            ax_rest[k] -= fj * dx;
            ay_rest[k] -= fj * dy;
            az_rest[k] -= fj * dz;

            if LIMITER {
                let s = (mi + mj) * inv;
                let dvx = vxs[j] - vxi;
                let dvy = vys[j] - vyi;
                let dvz = vzs[j] - vzi;
                let w = (dvx * dvx + dvy * dvy + dvz * dvz) * inv * d;

                // `f64::max` == `if a > b` for non-NaN operands; d2 >= SOFT2
                // guarantees both s and w here are finite, so the branchless
                // form is safe and avoids a cmov / branch per element.
                si = si.max(s);
                sm_rest[k] = sm_rest[k].max(s);
                wi = wi.max(w);
                wm_rest[k] = wm_rest[k].max(w);
            }
        }

        ax_hi[i] += axi;
        ay_hi[i] += ayi;
        az_hi[i] += azi;
        if LIMITER {
            sm_hi[i] = si;
            wm_hi[i] = wi;
        }
        // s_max[i], w_max[i] are final for body i: nothing will ever
        // update them again (all j > i pairs have already been folded
        // into sm_rest/wm_rest above). Emit dtl[i] now and skip the
        // post-loop pass.
        if LIMITER {
            dtls[i] = dt_limit(si, wi);
        }
    }
}

/// Recompute forces on the given active set, building a tree if needed.
pub(super) fn eval_forces(b: &mut Bodies, active: &[u32]) {
    eval_forces_lim::<true>(b, active);
}

/// `eval_forces` with the step-size limiter optional at compile time; see
/// `eval_forces_with_lim`.
pub(super) fn eval_forces_lim<const LIMITER: bool>(b: &mut Bodies, active: &[u32]) {
    eval_forces_with_lim::<LIMITER>(b, active, None);
}

/// Core force evaluator. Chooses between tree and direct paths and, for
/// direct, between serial / intra-body parallel / across-active
/// parallel based on problem shape.
///
/// `tree` may be supplied by callers (e.g. `step_block`) that hold a
/// built tree across multiple ticks; if `None`, a tree is built only
/// when the dispatch actually selects the tree path.
///
/// The caller must have filled `grav_mass` for the current body set
/// (`compute_accel_opt` and `BlockJob::begin`/rebuild do).
///
/// Dispatch priority (first match wins):
///   1. **mixed tree/direct**  n >= BH_THRESHOLD
///                    — cold bodies (rung 0) walk the tree, hot bodies
///                      (rung >= 1) are summed directly. The split is by rung
///                      so each body sees one evaluator for the whole block;
///                      see the comment at the dispatch for why.
///   2. **serial**    active · n < PAR_WORK_MIN
///                    — the whole job costs less than a rayon dispatch;
///                      parallel overhead would dominate.
///   3. **intra-body parallel**  active < threads && n >= 2·DIRECT_CHUNK
///                    — too few active bodies to split across, but each
///                      j-loop is long enough to justify chunking.
///   4. **across-active parallel**  (everything else)
///                    — plenty of active bodies; split the outer loop.
pub(super) fn eval_forces_with(b: &mut Bodies, active: &[u32], tree: Option<&Tree>) {
    eval_forces_with_lim::<true>(b, active, tree);
}

/// `eval_forces_with` with the step-size limiter optional at compile time.
///
/// `LIMITER = false` does not write `b.dtl` (the kernels return an infinity
/// sentinel instead of a limit). That is only legal for callers whose step
/// size is not read before the next `LIMITER = true` evaluation: the Yoshida
/// path, where the final sub-step of every `advance` refreshes `dtl` before
/// `assign_rungs` reads it. The block stepper must keep `LIMITER = true` —
/// `next_rung` consumes `dtl` on every sub-tick.
pub(super) fn eval_forces_with_lim<const LIMITER: bool>(
    b: &mut Bodies,
    active: &[u32],
    tree: Option<&Tree>,
) {
    let n = b.len();
    if active.is_empty() {
        return;
    }
    // `grav_mass` is the caller's responsibility: `compute_accel_opt` fills it
    // once per call, and the block stepper fills it in `BlockJob::begin` and
    // after every rebuild. Filling it here too cost a full O(n) pass on every
    // sub-tick for a column that only changes when the body set or a mass
    // does.
    debug_assert!(
        b.grav_mass.len() >= n,
        "eval_forces_with: grav_mass was not filled for this body set"
    );
    // A body's force must come from the same evaluator at *every* sub-tick. The
    // all-active tick (`tick == 2^kmax`) has `active.len() == n`, while the finer
    // ticks carry only the hot bodies (rung >= 1); routing on `active.len()`
    // alone therefore gave every hot body a tree force once per block and a
    // direct-sum force on all the other ticks. That discontinuity is not a
    // small perturbation — it pumps whatever tight system sits in the block.
    // Measured on the Solar System preset (1133 bodies, 256 sub-ticks): Styx's
    // barycentric e went 0.000 -> 0.31 within 30 d, then unbound, while the
    // same system with the belts removed (132 bodies, no tree at all) held
    // e = 0.02 for the whole run (`tmp_pump` diagnostic).
    //
    // So the split is by rung, not by set size: cold bodies (rung 0, active
    // only on the all-active tick) always go through the tree, hot bodies
    // (active on every tick from their own rung upward) always by direct sum.
    // Both groups are then consistent across the whole block.
    let use_tree = n >= BH_THRESHOLD;
    let threads = rayon::current_num_threads();
    // Reused result buffer, taken out of `Bodies` so the closures below can
    // borrow `b` while we fill it. `clear` + `collect_into_vec` / `extend`
    // refill the existing allocation, so a steady-state call allocates
    // nothing. The fill order is unchanged (same active order, same per-body
    // values), so results are bit-identical to the old `collect()`.
    let mut out = std::mem::take(&mut b.fx_out);
    out.clear();
    if use_tree && (tree.is_some() || active.iter().any(|&i| b.rung[i as usize] == 0)) {
        // Build only if the caller didn't hand us one, and only when a cold
        // (rung-0) body will actually walk it: an all-hot active set is summed
        // directly and never reads the tree.
        let owned;
        let tree_ref = if let Some(t) = tree {
            t
        } else {
            owned = Tree::build(b);
            &owned
        };
        let bb: &Bodies = b;
        if active.len().saturating_mul(n) < PAR_WORK_MIN {
            // Few active bodies: each tree walk is only tens of node visits, so
            // a rayon dispatch costs more than the work. The block stepper can
            // reach this on up to 256 sub-ticks per base step.
            out.extend(active.iter().map(|&i| {
                let i = i as usize;
                if b.rung[i] > 0 {
                    force_direct_on_lim::<LIMITER>(bb, i)
                } else {
                    tree_ref.accel_for_lim::<LIMITER>(bb, i)
                }
            }));
        } else {
            active
                .par_iter()
                .map(|&i| {
                    let i = i as usize;
                    if b.rung[i] > 0 {
                        force_direct_on_lim::<LIMITER>(bb, i)
                    } else {
                        tree_ref.accel_for_lim::<LIMITER>(bb, i)
                    }
                })
                .collect_into_vec(&mut out);
        }
    } else if active.len() * n < PAR_WORK_MIN {
        // Tiny: dispatch would cost more than the work.
        out.extend(
            active
                .iter()
                .map(|&i| force_direct_on_lim::<LIMITER>(b, i as usize)),
        );
    } else if active.len() < threads && n >= 2 * DIRECT_CHUNK {
        // Few active bodies, long j-loops: split each body's loop.
        let bb: &Bodies = b;
        out.extend(
            active
                .iter()
                .map(|&i| force_direct_on_parallel_lim::<LIMITER>(bb, i as usize)),
        );
    } else {
        // Plenty of active bodies: split over active.
        let bb: &Bodies = b;
        active
            .par_iter()
            .map(|&i| force_direct_on_lim::<LIMITER>(bb, i as usize))
            .collect_into_vec(&mut out);
    }

    // Scatter results back to the bodies they belong to. `dtl` is only
    // meaningful when the limiter actually ran (see the fn docs).
    for (k, &i) in active.iter().enumerate() {
        let i = i as usize;
        b.ax[i] = out[k].0;
        b.ay[i] = out[k].1;
        b.az[i] = out[k].2;
        if LIMITER {
            b.dtl[i] = out[k].3;
        }
    }
    // Hand the buffer back so the next call reuses its allocation.
    b.fx_out = out;
}

/// Recompute forces on every body and remove net COM acceleration.
///
/// After evaluating accelerations, the mass-weighted mean acceleration
/// is subtracted from every body so the system's center of mass is
/// (numerically) inertial. This suppresses the slow drift that
/// accumulated roundoff would otherwise introduce into free-floating
/// configurations. Only the linear term is corrected; angular and
/// tidal components are left in the field.
pub fn compute_accel(b: &mut Bodies) {
    compute_accel_opt(b, true);
}

/// `compute_accel`, optionally without refreshing the step-size limiter `dtl`.
///
/// Accelerations are bit-identical either way; only `dtl` is affected. With
/// `limiter = false` the column is not written at all (the kernels return an
/// infinity sentinel instead of a limit), so such a call is only legal when
/// the next reader is preceded by a `limiter = true` evaluation. That holds
/// for the Yoshida path: its last sub-step of every `advance` refreshes `dtl`
/// before `assign_rungs` reads it. The block stepper never takes this path —
/// `next_rung` consumes `dtl` on every sub-tick — and always passes `true`
/// through `eval_forces_with`.
pub(super) fn compute_accel_opt(b: &mut Bodies, limiter: bool) {
    compute_accel_kick(b, limiter, 0.0);
}

/// `compute_accel_opt` for a force evaluation that a half-kick of length
/// `half_dt` follows (and, in a leapfrog composition, the next sub-step's
/// opening half-kick also reads). The velocity-dependent post-Newtonian terms
/// are evaluated at the velocity the bodies will have after that half-kick —
/// the full-step velocity the acceleration belongs to — rather than at the
/// half-kicked velocity the drift left behind; see
/// `add_pn_corrections_predicted`. `half_dt = 0` is the plain evaluation,
/// right for any caller whose velocities are already at a full step.
pub(super) fn compute_accel_kick(b: &mut Bodies, limiter: bool, half_dt: f64) {
    let n = b.len();
    if n == 0 {
        return;
    }
    fill_grav_mass(b);
    if n < PAR_DIRECT_MIN {
        if limiter {
            compute_accel_direct_sym_impl::<true>(b);
        } else {
            compute_accel_direct_sym_impl::<false>(b);
        }
    } else {
        // Reused identity active list; taken out so `eval_forces` can borrow
        // `b` mutably while the list is a local, then handed back.
        let mut all = std::mem::take(&mut b.fx_all);
        all.clear();
        all.extend(0..n as u32);
        if limiter {
            eval_forces_lim::<true>(b, &all);
        } else {
            eval_forces_lim::<false>(b, &all);
        }
        b.fx_all = all;
    }

    // Post-Newtonian corrections. 1PN is the leading GR correction
    // (perihelion precession); 2.5PN is the leading gravitational-wave
    // radiation reaction (orbital decay). Only run when at least one
    // body is moving at v/c > 1e-5 (about 3 km/s). Only pairs that
    // include a host body are corrected, so the cost is O(hosts · n);
    // the sorted-x slab cache inside `add_pn_corrections` keeps both the
    // sort and the pair scans off the per-tick hot path.
    if n >= 2 && needs_pn(b) {
        if half_dt == 0.0 {
            add_pn_corrections(b, None);
        } else {
            add_pn_corrections_predicted(b, None, |_, _| half_dt);
        }
    }

    // Mass-weighted mean acceleration → subtract to zero the COM drift.
    let Bodies { m, ax, ay, az, .. } = b;
    let mut mt = 0.0;
    let mut px = 0.0;
    let mut py = 0.0;
    let mut pz = 0.0;
    for i in 0..n {
        let mi = m[i];
        mt += mi;
        px += mi * ax[i];
        py += mi * ay[i];
        pz += mi * az[i];
    }
    if mt > 0.0 {
        let cx = px / mt;
        let cy = py / mt;
        let cz = pz / mt;
        for i in 0..n {
            ax[i] -= cx;
            ay[i] -= cy;
            az[i] -= cz;
        }
    }
}

/// True if any live body has `v/c > PN_V_OVER_C_MIN` (1e-5, about 3 km/s).
/// Below this speed the post-Newtonian terms are smaller than the
/// integrator error. O(n).
pub(super) fn needs_pn(b: &Bodies) -> bool {
    let c = c_sim();
    let thresh = PN_V_OVER_C_MIN * PN_V_OVER_C_MIN * c * c;
    for i in 0..b.len() {
        if b.dead[i] {
            continue;
        }
        let v2 = b.vx[i] * b.vx[i] + b.vy[i] * b.vy[i] + b.vz[i] * b.vz[i];
        if v2 > thresh {
            return true;
        }
    }
    false
}

/// Total mass-weighted momentum `(px, py, pz, M)` of the live bodies.
pub(super) fn total_momentum(b: &Bodies) -> (f64, f64, f64, f64) {
    let (mut px, mut py, mut pz, mut mt) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..b.len() {
        if b.dead[i] {
            continue;
        }
        px += b.m[i] * b.vx[i];
        py += b.m[i] * b.vy[i];
        pz += b.m[i] * b.vz[i];
        mt += b.m[i];
    }
    (px, py, pz, mt)
}

/// Remove the momentum that the numerical scheme added since `p0` was
/// measured. Every body gets the same velocity shift, so the centre of
/// mass stays inertial. The block stepper uses this at the end of a
/// block, in place of the acceleration fix in `compute_accel`.
pub(super) fn remove_momentum_drift(b: &mut Bodies, p0: (f64, f64, f64)) {
    let (px, py, pz, mt) = total_momentum(b);
    if mt <= 0.0 {
        return;
    }
    let dvx = (px - p0.0) / mt;
    let dvy = (py - p0.1) / mt;
    let dvz = (pz - p0.2) / mt;
    for i in 0..b.len() {
        b.vx[i] -= dvx;
        b.vy[i] -= dvy;
        b.vz[i] -= dvz;
    }
}

/// Add the energy that the 2.5PN drag removed during a step of length `dt`
/// to `stats.energy_offset`, so `energy_drift_pct` does not show it as
/// integrator error. For one pair the power is `K · |v_rel|²` with
/// `K = (32/5) G³ m_i² m_j² / (c⁵ r⁴)`. Call it once per step, after the
/// integration and before `settle_energy`.
///
/// The sum runs over the same slab-walked pair set as `add_pn_corrections`
/// (one host per pair, same `PN_COUPLING_MIN` and `GW_REL_V2_MIN` cutoffs), so
/// the energy booked here is the energy the drag actually removed. The walk is
/// ordered (host order, then slab order), so the total is independent of the
/// thread count.
pub(super) fn account_gw_loss(b: &mut Bodies, dt: f64) {
    let n = b.len();
    if n < 2 || !needs_pn(b) {
        return;
    }
    let c = c_sim();
    let inv_c2 = 1.0 / (c * c);
    let inv_c5 = inv_c2 * inv_c2 / c;
    let mut power = 0.0;
    walk_pn_pairs(b, None, |bb, i, j, _, _| {
        let rvx = bb.vx[i] - bb.vx[j];
        let rvy = bb.vy[i] - bb.vy[j];
        let rvz = bb.vz[i] - bb.vz[j];
        let rel_v_sq = rvx * rvx + rvy * rvy + rvz * rvz;
        if rel_v_sq * inv_c2 <= GW_REL_V2_MIN {
            return;
        }
        let dx = bb.x[i] - bb.x[j];
        let dy = bb.y[i] - bb.y[j];
        let dz = bb.z[i] - bb.z[j];
        let r2 = dx * dx + dy * dy + dz * dz + SOFT2;
        let mi = bb.grav_mass[i];
        let mj = bb.m[j];
        let cut = G * (mi + mj) * inv_c2 * (1.0 / PN_COUPLING_MIN);
        if r2 > cut * cut {
            return;
        }
        let k = (32.0 / 5.0) * G * G * G * mi * mi * mj * mj * inv_c5 / (r2 * r2);
        power += k * rel_v_sq;
    });
    b.stats.energy_offset -= power * dt;
}

/// Add 1PN (Einstein–Infeld–Hoffmann) and 2.5PN (Peters-drag) corrections
/// to `b.ax` / `b.ay`. Called from `compute_accel` after the Newtonian
/// pass, and only when `needs_pn` is true.
///
/// The host–body pair walk uses a sorted-x slab cache on `Bodies` (`pn_order`
/// / `pn_x0`) that is rebuilt only when bodies have drifted appreciably (see
/// `PN_SORT_DELTA_FRAC`), so quiet ticks avoid the O(n log n) sort entirely;
/// buffers are all reused, so the function allocates nothing per call.
///
/// **1PN** produces the same perihelion precession as the full EIH
/// equations. Verified against the Mercury limit: for a test particle on
/// a circular orbit (m_i ≪ m_j, v_j ≈ 0), the bracket reduces to
/// `(v² − 4Gm_j/r) = −3Gm_j/r`, giving the standard
/// `−3 (Gm_j)² / (c² r³)` correction. Signs and mass terms follow
/// Will (1993) §6.2.
///
/// **2.5PN** uses the *Peters circular approximation*: a drag on the
/// relative velocity `v_i − v_j` with coefficient
/// `−(32/5) G³ m_i m_j² / (c⁵ r⁴)`. For circular binaries this exactly
/// reproduces the Peters (1964) energy-loss rate
/// `−(32/5) G⁴ m₁² m₂² (m₁+m₂) / (c⁵ r⁵)`. For eccentric orbits it
/// captures the enhanced periapsis loss (the `r⁴` denominator
/// dominates), and the drag is momentum-conserving per pair:
/// `m_i a_i + m_j a_j = 0`. It is not the full 2.5PN EIH form — the
/// radial-velocity terms that distinguish prograde from retrograde are
/// omitted — but for a top-down visual sim the difference is below
/// renderable resolution.
/// Pairs with G(m_i+m_j)/(c² r) below this get no post-Newtonian terms. About
/// 100 AU from a Sun-mass star; Mercury's coupling is ~2.5e-8, Neptune's ~3e-10.
pub(super) const PN_COUPLING_MIN: f64 = 1.0e-10;

/// Post-Newtonian terms for the pair (host `i`, body `j`), applied to whichever
/// of the two is in `on_i` / `on_j`. Far pairs, and pairs whose relative speed is
/// far below `c`, add nothing.
fn pn_pair(b: &mut Bodies, i: usize, j: usize, on_i: bool, on_j: bool, inv_c2: f64, inv_c5: f64) {
    let (mi, xi, yi, zi) = (b.grav_mass[i], b.x[i], b.y[i], b.z[i]);
    let (vxi, vyi, vzi) = (b.vx[i], b.vy[i], b.vz[i]);
    let vi_sq = vxi * vxi + vyi * vyi + vzi * vzi;
    let mj = b.m[j];
    let dx = xi - b.x[j];
    let dy = yi - b.y[j];
    let dz = zi - b.z[j];
    let r2 = dx * dx + dy * dy + dz * dz + SOFT2;
    // Far pairs: the PN terms scale as G(mi+mj)/(c² r) relative to the
    // Newtonian force, so beyond a cutoff they sit below integrator
    // error. This also drops every cross-system pair in a cluster.
    let cut = G * (mi + mj) * inv_c2 * (1.0 / PN_COUPLING_MIN);
    if r2 > cut * cut {
        return;
    }
    let r = r2.sqrt();
    let r_inv = 1.0 / r;
    let nxi = dx * r_inv;
    let nyi = dy * r_inv;
    let nzi = dz * r_inv;

    let vxj = b.vx[j];
    let vyj = b.vy[j];
    let vzj = b.vz[j];
    let vj_sq = vxj * vxj + vyj * vyj + vzj * vzj;
    let v_dot = vxi * vxj + vyi * vyj + vzi * vzj;
    let n_dot_vi = nxi * vxi + nyi * vyi + nzi * vzi;
    let n_dot_vj = nxi * vxj + nyi * vyj + nzi * vzj;

    // ---- 1PN (EIH), evaluated separately for each body ----
    // n points from j to i. For body j the roles swap and n -> -n.
    let coeff_i = G * mj * inv_c2 * r_inv * r_inv;
    let bracket_i = -(vi_sq + 2.0 * vj_sq - 4.0 * v_dot - 1.5 * n_dot_vj * n_dot_vj)
        + 5.0 * G * mi * r_inv
        + 4.0 * G * mj * r_inv;
    let vcoef_i = 4.0 * n_dot_vi - 3.0 * n_dot_vj;
    if on_i {
        b.ax[i] += coeff_i * (bracket_i * nxi + vcoef_i * (vxi - vxj));
        b.ay[i] += coeff_i * (bracket_i * nyi + vcoef_i * (vyi - vyj));
        b.az[i] += coeff_i * (bracket_i * nzi + vcoef_i * (vzi - vzj));
    }

    let coeff_j = G * mi * inv_c2 * r_inv * r_inv;
    let bracket_j = -(vj_sq + 2.0 * vi_sq - 4.0 * v_dot - 1.5 * n_dot_vi * n_dot_vi)
        + 5.0 * G * mj * r_inv
        + 4.0 * G * mi * r_inv;
    let vcoef_j = -4.0 * n_dot_vj + 3.0 * n_dot_vi;
    if on_j {
        b.ax[j] += coeff_j * (bracket_j * (-nxi) + vcoef_j * (vxj - vxi));
        b.ay[j] += coeff_j * (bracket_j * (-nyi) + vcoef_j * (vyj - vyi));
        b.az[j] += coeff_j * (bracket_j * (-nzi) + vcoef_j * (vzj - vzi));
    }

    // ---- 2.5PN (Peters drag) ----
    // Skips the arithmetic for pairs where v_rel << c. The
    // threshold is (v_rel/c)² > GW_REL_V2_MIN (1e-6), that is
    // v_rel above about 300 km/s. Below that the drag is
    // far smaller than the integrator error.
    let rvx = vxi - vxj;
    let rvy = vyi - vyj;
    let rvz = vzi - vzj;
    let rel_v_sq = rvx * rvx + rvy * rvy + rvz * rvz;
    if rel_v_sq * inv_c2 > GW_REL_V2_MIN {
        let r4 = r2 * r2;
        let coeff_i = -(32.0 / 5.0) * G * G * G * mi * mj * mj * inv_c5 / r4;
        let coeff_j = (32.0 / 5.0) * G * G * G * mi * mi * mj * inv_c5 / r4;
        if on_i {
            b.ax[i] += coeff_i * rvx;
            b.ay[i] += coeff_i * rvy;
            b.az[i] += coeff_i * rvz;
        }
        if on_j {
            b.ax[j] += coeff_j * rvx;
            b.ay[j] += coeff_j * rvy;
            b.az[j] += coeff_j * rvz;
        }
    }
}

/// Fraction of the tightest host's PN coupling distance at which the sorted
/// x-order cache in `add_pn_corrections` is rebuilt. Between rebuilds the
/// slab window is widened by the measured drift, so correctness never depends
/// on this value — it only trades re-sort cost against window width.
const PN_SORT_DELTA_FRAC: f64 = 0.25;

/// (Re)build the x-order cache for `add_pn_corrections`: `order` receives the
/// live body indices sorted by (x, index) at the *current* positions, and
/// `x0` receives a per-body copy of those x values (`x0[k]` is body `k`'s x
/// at this build). The index tie-break makes the order a total order, so the
/// cache (and the slabs the binary searches below produce) is independent of
/// when the last build ran. Bodies that die afterwards stay in the order
/// until the next build; the slab walk skips them.
fn pn_rebuild_order(b: &Bodies, order: &mut Vec<u32>, x0: &mut Vec<f64>, n: usize) {
    order.clear();
    for k in 0..n {
        if !b.dead[k] {
            order.push(k as u32);
        }
    }
    let x = &b.x;
    order.sort_unstable_by(|&p, &q| {
        x[p as usize]
            .total_cmp(&x[q as usize])
            .then_with(|| p.cmp(&q))
    });
    x0.clear();
    x0.resize(n, 0.0);
    for &k in order.iter() {
        x0[k as usize] = x[k as usize];
    }
}

/// First index `m` in `order` such that `x0[order[m]] >= target`. `order`
/// must be sorted by these keys (see `pn_rebuild_order`). Analogous to
/// `slice::partition_point` applied through the permutation.
fn pn_partition_lo(order: &[u32], x0: &[f64], target: f64) -> usize {
    let mut lo = 0;
    let mut hi = order.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        if x0[order[mid] as usize] < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// First index `m` in `order` such that `x0[order[m]] > target`.
fn pn_partition_hi(order: &[u32], x0: &[f64], target: f64) -> usize {
    let mut lo = 0;
    let mut hi = order.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        if x0[order[mid] as usize] <= target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Visit every pair that receives post-Newtonian terms, once.
///
/// The pair set is exactly "pairs containing at least one host body": a
/// host–host pair is visited once (at the lower host index), a host–planet pair
/// once, and planet–planet pairs never. `visit` receives `(i, j, on_i, on_j)`
/// so the caller decides which of the two bodies to update.
///
/// The walk reuses the sorted-x slab cache (`pn_order`/`pn_x0`) described
/// below, so a quiet tick pays no sort and each active host only scans the
/// neighbourhood within its coupling cutoff. Both `add_pn_corrections` and
/// `account_gw_loss` go through here, which is what keeps their pair sets in
/// sync (the rule `physics/AGENTS.md` requires).
fn walk_pn_pairs(
    b: &mut Bodies,
    active: Option<&[u32]>,
    mut visit: impl FnMut(&mut Bodies, usize, usize, bool, bool),
) {
    let n = b.len();
    if n < 2 {
        return;
    }
    let c = c_sim();
    let inv_c2 = 1.0 / (c * c);

    // When called from the block stepper, only update active bodies so
    // inactive bodies don't get PN added twice. `mask` is a reused scratch
    // buffer (`Vec<bool>` is a bit-vector), so a call allocates nothing.
    let uses_mask = active.is_some();
    let mut mask = std::mem::take(&mut b.pn_mask);
    if let Some(act) = active {
        mask.clear();
        mask.resize(n, false);
        for &k in act {
            mask[k as usize] = true;
        }
    }
    let on = |k: usize| !uses_mask || mask[k];

    // Scratch out of the way so `pn_pair` below can borrow `b` mutably; the
    // buffers themselves (and their capacity) are kept across calls.
    let mut order = std::mem::take(&mut b.pn_order);
    let mut x0 = std::mem::take(&mut b.pn_x0);
    let mut hosts = std::mem::take(&mut b.pn_hosts);
    // The x-order cache holds when the body set has not changed (`len` is
    // bumped by every push / compaction) and a build happened at some point.
    let cached = b.pn_valid && b.pn_len == n;

    // Every pair that gets PN terms contains a host body. The outer loop
    // visits hosts only. The `j` loop below skips a host `j` with `j < i`,
    // so a host-host pair is done once, and a host-planet pair is done
    // once. Planet-planet pairs get no PN terms (they are negligible).
    //
    // Host list, `m_max` and — when the cache is usable — the largest
    // displacement since the last build are collected in one pass.
    hosts.clear();
    let mut m_max = 0.0f64;
    let mut m_host_min = f64::INFINITY;
    let mut delta_max = 0.0f64;
    for k in 0..n {
        if b.dead[k] {
            continue;
        }
        if is_host_kind(b.kind[k]) {
            hosts.push(k);
            let mk = b.m[k];
            if mk < m_host_min {
                m_host_min = mk;
            }
        }
        let mk = b.m[k];
        if mk > m_max {
            m_max = mk;
        }
        if cached {
            let d = (b.x[k] - x0[k]).abs();
            if d > delta_max {
                delta_max = d;
            }
        }
    }
    // A host that is not active this tick only needs its pairs with active
    // bodies; those are the common case in a block step (a few fast bodies).
    // Each body still receives its terms from the hosts in the same order, so
    // the result is identical to visiting every pair.
    let any_active_host = hosts.iter().any(|&h| on(h));

    // Bodies sorted by (x, index), with x frozen at the build, so each active
    // host only scans the slab within its coupling cutoff instead of the whole
    // population (matters with many systems, where almost every pair is far
    // beyond the cutoff). The sort is the O(n log n) part and is *not* run
    // every call: it is rebuilt when missing, or when the bodies have drifted
    // a noticeable fraction of the tightest host's coupling radius. In
    // between, the slab window widens by `delta_max`, which keeps the
    // candidate set exact — a body within `cut` of a host today was within
    // `cut + delta_max` of it at the last build, so nothing is missed, and
    // `pn_pair` (which re-checks the current distance against the per-pair
    // cutoff) drops the few extra margin bodies.
    let margin = if any_active_host {
        if !cached {
            pn_rebuild_order(&*b, &mut order, &mut x0, n);
            b.pn_valid = true;
            b.pn_len = n;
            0.0
        } else {
            let cut_min = G * (m_host_min + m_max) * inv_c2 * (1.0 / PN_COUPLING_MIN);
            if delta_max > PN_SORT_DELTA_FRAC * cut_min {
                pn_rebuild_order(&*b, &mut order, &mut x0, n);
                0.0
            } else {
                delta_max
            }
        }
    } else {
        0.0
    };

    for &i in &hosts {
        if on(i) {
            let xi = b.x[i];
            let cut_max = G * (b.m[i] + m_max) * inv_c2 * (1.0 / PN_COUPLING_MIN);
            let span = cut_max + margin;
            let lo = pn_partition_lo(&order, &x0, xi - span);
            let hi = pn_partition_hi(&order, &x0, xi + span);
            for &ju in &order[lo..hi] {
                let j = ju as usize;
                if b.dead[j] || j == i || (is_host_kind(b.kind[j]) && j < i) {
                    continue;
                }
                visit(b, i, j, true, on(j));
            }
        } else if let Some(act) = active {
            for &ju in act {
                let j = ju as usize;
                if b.dead[j] || j == i || (is_host_kind(b.kind[j]) && j < i) {
                    continue;
                }
                visit(b, i, j, false, true);
            }
        }
    }

    // Put the scratch buffers back (capacity is preserved for the next call).
    b.pn_order = order;
    b.pn_x0 = x0;
    b.pn_hosts = hosts;
    b.pn_mask = mask;
}

/// Add the post-Newtonian corrections to `b.ax` / `b.ay`.
///
/// 1PN is the leading GR correction (perihelion precession); 2.5PN is the
/// leading gravitational-wave radiation reaction (orbital decay). Both are
/// applied pair-by-pair over the slab walk in `walk_pn_pairs`, which is also
/// what `account_gw_loss` uses to book the energy the drag removes.
pub(super) fn add_pn_corrections(b: &mut Bodies, active: Option<&[u32]>) {
    let c = c_sim();
    let inv_c2 = 1.0 / (c * c);
    let inv_c5 = inv_c2 * inv_c2 / c;
    walk_pn_pairs(b, active, |b, i, j, on_i, on_j| {
        pn_pair(b, i, j, on_i, on_j, inv_c2, inv_c5)
    });
}

/// `add_pn_corrections` evaluated at each body's predicted end-of-kick
/// velocity `v + half_dt(i) · a`, where `a` is the Newtonian acceleration the
/// caller has just written.
///
/// The 1PN (EIH) and 2.5PN terms depend on velocity. A kick-drift-kick step
/// evaluates the force after the drift, when the velocities are still
/// half-kicked, yet that acceleration closes this step and opens the next one
/// — both of which belong to the full-step velocity. Using the half-kicked
/// value makes the velocity-dependent kick inconsistent at first order in the
/// step, which showed up as a secular growth of the orbit: Sun–Mercury gained
/// ~5e-6 in `a` and angular momentum per century at `DT`, halving with the
/// step. In a tight neutron-star binary (v/c = 0.035) the same inconsistency
/// pumped energy in: +6.6 % of the binding energy per 200 orbits at the
/// default step, so a binary that should inspiral spiralled out. One predictor
/// evaluation is the first fixed-point iteration of the implicit
/// (time-symmetric) velocity kick; it brings both cases to a drift that
/// converges to zero with the step (`post_newtonian_*` tests in `tests/kepler.rs`). The PN
/// acceleration is ≤ 1e-3 of the Newtonian one even there, so further
/// iterations change nothing measurable.
///
/// Only the bodies the corrections are written to are predicted (`active`,
/// or every body); their velocities are restored bit-exactly afterwards, so
/// the integrator state is untouched. A non-active partner keeps its current
/// velocity.
pub(super) fn add_pn_corrections_predicted(
    b: &mut Bodies,
    active: Option<&[u32]>,
    half_dt: impl Fn(&Bodies, usize) -> f64,
) {
    let mut save = std::mem::take(&mut b.pn_vsave);
    save.clear();
    let predict = |b: &mut Bodies, i: usize, save: &mut Vec<f64>| {
        let h = half_dt(b, i);
        save.extend_from_slice(&[b.vx[i], b.vy[i], b.vz[i]]);
        b.vx[i] += h * b.ax[i];
        b.vy[i] += h * b.ay[i];
        b.vz[i] += h * b.az[i];
    };
    match active {
        Some(list) => {
            for &iu in list {
                predict(b, iu as usize, &mut save);
            }
        }
        None => {
            for i in 0..b.len() {
                predict(b, i, &mut save);
            }
        }
    }
    add_pn_corrections(b, active);
    let restore = |b: &mut Bodies, i: usize, k: usize| {
        b.vx[i] = save[3 * k];
        b.vy[i] = save[3 * k + 1];
        b.vz[i] = save[3 * k + 2];
    };
    match active {
        Some(list) => {
            for (k, &iu) in list.iter().enumerate() {
                restore(b, iu as usize, k);
            }
        }
        None => {
            for i in 0..b.len() {
                restore(b, i, i);
            }
        }
    }
    b.pn_vsave = save;
}
