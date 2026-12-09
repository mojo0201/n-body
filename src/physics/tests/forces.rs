//! Tests: force evaluation paths.
//!
//! Every path in `physics::forces` computes the same physical quantities
//! (per-body acceleration and timestep) via different algorithms and
//! summation orders. `kepler.rs`'s `l_*` and `ai_*` groups already pin the
//! Barnes-Hut tree against the direct sum. The tests below close the gaps
//! on the direct-sum side:
//!
//!   - `force_direct_on` vs closed-form Newton (2-body, 3-body, boundaries).
//!   - `compute_accel_direct_sym` vs `force_direct_on` (same answer, different
//!     summation order; `dtl` must be bit-identical because it is a max).
//!   - `force_direct_range` partition vs `force_direct_on`.
//!   - `force_direct_on_parallel` vs serial, plus bit-identical output across
//!     thread counts (the entire reason `DIRECT_CHUNK` is a constant).
//!   - `eval_forces_with` dispatch: subset `active`, empty `active`, and
//!     caller-supplied `Some(&tree)`.
//!   - `compute_accel` COM correction and end-to-end consistency.

use super::super::*;

// ===========================================================================
// Fixtures
// ===========================================================================

/// Central star plus `n - 1` planets on circular orbits at 5–505 Gm. That
/// is well outside `SOFT2.sqrt()`, so the softening term has negligible
/// effect and closed-form Newton comparisons are valid.
fn solar_disc(n: usize, seed: u128) -> Bodies {
    let mut b = Bodies::with_capacity(n);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mut rng = XorShift::new(seed);
    for _ in 1..n {
        let r = 5.0 + 500.0 * rng.next_f64();
        let th = rng.next_f64() * std::f64::consts::TAU;
        let vc = (G * M_SUN_ME / r).sqrt();
        b.push(
            r * th.cos(),
            r * th.sin(),
            -vc * th.sin(),
            vc * th.cos(),
            1.0 + 100.0 * rng.next_f64(),
            BodyKind::Planet,
        );
    }
    b
}

fn assert_close(a: f64, b: f64, rel_tol: f64, ctx: &str) {
    let denom = a.abs().max(b.abs()).max(1e-300);
    assert!(
        (a - b).abs() <= rel_tol * denom,
        "{ctx}: {a:.18e} vs {b:.18e} (rel {:.3e} > {rel_tol:.0e})",
        (a - b).abs() / denom,
    );
}

// ===========================================================================
// am — force_direct_on: closed-form correctness
// ===========================================================================

/// The only test in the whole suite that pins `force_direct_on`'s
/// **magnitude** to an independent formula. Every BH-vs-direct check in
/// `kepler.rs` uses `force_direct_on` as its own reference, so a bug in the
/// direct sum would pass all of them silently.
///
/// The expected value is computed by mirroring the source's operation
/// order exactly (`f = G·m·inv`, then `f·dx`), so the comparison is
/// bit-identical, not merely approximate.
#[test]
fn am_force_direct_on_matches_newton_2body() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let (rx, ry) = (5.0, -3.0);
    b.push(rx, ry, 0.0, 0.0, 1.0, BodyKind::Planet);

    // Mirror force_direct_on's inner loop for body 1 exactly.
    let dx = 0.0 - rx;
    let dy = 0.0 - ry;
    let d2 = dx * dx + dy * dy + SOFT2;
    let d = d2.sqrt();
    let inv = 1.0 / (d2 * d);
    let f = G * M_SUN_ME * inv;
    let (ax_expected, ay_expected) = (f * dx, f * dy);

    let (ax, ay, _, _) = force_direct_on(&b, 1);
    assert_eq!(ax.to_bits(), ax_expected.to_bits(), "planet ax");
    assert_eq!(ay.to_bits(), ay_expected.to_bits(), "planet ay");

    // Newton's third law on the star side.
    let (sx, sy, _, _) = force_direct_on(&b, 0);
    assert_close(sx, -ax / M_SUN_ME, 1e-14, "star ax");
    assert_close(sy, -ay / M_SUN_ME, 1e-14, "star ay");
}

/// Three-body non-collinear configuration: `force_direct_on` equals the
/// closed-form pairwise sum. The reference accumulates in ascending `j`
/// order with `i` skipped, matching the chained iterator in the source.
#[test]
fn am_force_direct_on_matches_newton_3body() {
    let masses = [M_SUN_ME, 1.0, 2.0];
    let pos = [(0.0, 0.0), (5.0, 0.0), (0.0, 7.0)];
    let mut b = Bodies::with_capacity(3);
    for k in 0..3 {
        b.push(pos[k].0, pos[k].1, 0.0, 0.0, masses[k], BodyKind::Planet);
    }
    for i in 0..3 {
        let (mut ax, mut ay) = (0.0, 0.0);
        for j in 0..3 {
            if i == j {
                continue;
            }
            let dx = pos[j].0 - pos[i].0;
            let dy = pos[j].1 - pos[i].1;
            let d2 = dx * dx + dy * dy + SOFT2;
            let d = d2.sqrt();
            let inv = 1.0 / (d2 * d);
            let f = G * masses[j] * inv;
            ax += f * dx;
            ay += f * dy;
        }
        let (got_x, got_y, _, _) = force_direct_on(&b, i);
        assert_close(got_x, ax, 1e-14, &format!("body {i} ax"));
        assert_close(got_y, ay, 1e-14, &format!("body {i} ay"));
    }
}

/// Single body: no `j != i` term contributes, so acceleration is exactly
/// zero and `dt_limit(0, 0) = +∞`.
#[test]
fn am_force_direct_on_single_body_is_zero() {
    let mut b = Bodies::with_capacity(1);
    b.push(3.0, -4.0, 1.0, 2.0, 1.0, BodyKind::Planet);
    let (ax, ay, _, dt) = force_direct_on(&b, 0);
    assert_eq!((ax, ay), (0.0, 0.0));
    assert!(dt.is_infinite());
}

/// Boundary indices `i = 0` (empty head) and `i = n − 1` (empty tail) must
/// traverse the correct sub-range. Matched against an inline reference.
#[test]
fn am_force_direct_on_boundary_indices() {
    let b = solar_disc(5, 7);
    let n = b.len();
    for &i in &[0usize, n / 2, n - 1] {
        let (got_x, got_y, _, _) = force_direct_on(&b, i);
        let (mut ax, mut ay) = (0.0, 0.0);
        for j in 0..n {
            if j == i {
                continue;
            }
            let dx = b.x[j] - b.x[i];
            let dy = b.y[j] - b.y[i];
            let d2 = dx * dx + dy * dy + SOFT2;
            let d = d2.sqrt();
            let inv = 1.0 / (d2 * d);
            let f = G * b.m[j] * inv;
            ax += f * dx;
            ay += f * dy;
        }
        assert_close(got_x, ax, 1e-13, &format!("i={i} ax"));
        assert_close(got_y, ay, 1e-13, &format!("i={i} ay"));
    }
}

/// Coincident bodies: `dx = dy = 0` so every pair term is exactly zero,
/// and softening keeps `s_max` finite. This is the only softening test on
/// the direct-sum side; the corresponding tree test lives in `kepler.rs`.
#[test]
fn am_force_direct_on_softens_coincident() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let (ax, ay, _, dt) = force_direct_on(&b, 0);
    assert_eq!((ax, ay), (0.0, 0.0), "coincident → no preferred direction");
    assert!(dt.is_finite() && dt > 0.0);
}

/// Close-range force must match the softened closed form and stay bounded.
/// If someone dropped `+ SOFT2` from `d2` this test would catch it via the
/// magnitude check even though coincident bodies still give zero.
#[test]
fn am_force_direct_on_close_range_bounded() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let r = 0.5 * SOFT2.sqrt();
    b.push(r, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let (ax, _, _, _) = force_direct_on(&b, 1);
    let dx = 0.0 - r;
    let d2 = dx * dx + SOFT2;
    let d = d2.sqrt();
    let inv = 1.0 / (d2 * d);
    let f = G * M_SUN_ME * inv;
    let expected = f * dx;
    assert_close(ax, expected, 1e-14, "close range");
    // As r → 0 the softened force magnitude → 0 (rather than diverging).
    assert!(
        ax.abs() < G * M_SUN_ME / SOFT2,
        "softened force {} exceeds G·M/SOFT2 = {}",
        ax.abs(),
        G * M_SUN_ME / SOFT2,
    );
}

// ===========================================================================
// am — force_direct_range: partition
// ===========================================================================

/// Empty range: identity for the accumulators, so all four values are 0.
#[test]
fn am_range_empty_is_zero() {
    let b = solar_disc(5, 1);
    let (sx, sy, sz, sm, wm) = force_direct_range(&b, 0, 0..0);
    assert_eq!((sx, sy, sz, sm, wm), (0.0, 0.0, 0.0, 0.0, 0.0));
}

/// The two ranges `[0, i)` and `(i, n)` must together reproduce
/// `force_direct_on`. The `sx`/`sy` sums differ by fp roundoff (each range
/// accumulates independently), but `s_max`/`w_max` are maxes, hence
/// order-independent, so `dt_limit` is bit-identical.
#[test]
fn am_range_partition_matches_direct() {
    for seed in 0..3u128 {
        let b = solar_disc(15, seed);
        let n = b.len();
        for i in 0..n {
            let (ref_x, ref_y, _, ref_dt) = force_direct_on(&b, i);
            let (hx, hy, _, hs, hw) = force_direct_range(&b, i, 0..i);
            let (tx, ty, _, ts, tw) = force_direct_range(&b, i, (i + 1)..n);
            assert_close(hx + tx, ref_x, 1e-13, &format!("seed {seed} i {i} x"));
            assert_close(hy + ty, ref_y, 1e-13, &format!("seed {seed} i {i} y"));
            let dt = dt_limit(hs.max(ts), hw.max(tw));
            assert_eq!(dt.to_bits(), ref_dt.to_bits(), "seed {seed} i {i} dt");
        }
    }
}

// ===========================================================================
// am — force_direct_range: scalar reference vs AVX2 kernel
// ===========================================================================

/// The vector kernel must produce the same physics as the scalar one.
///
/// Per-pair `s`/`w` use the identical expression tree in both kernels, so
/// `s_max`, `w_max` and therefore `dt_limit` are **bit-identical**; only the
/// `sx/sy/sz` summation order differs (lane-partial vs strict ascending). The
/// bound below is rigorous: two summation orders of the same terms differ by
/// at most ~n·ε·Σ|term|, and Σ|term| is recomputed here per slab.
#[test]
fn am_vector_kernel_matches_scalar_kernel() {
    let b = solar_disc(300, 17);
    let n = b.len();
    let i = 149usize;
    // Whole population (empty head), mid-slab (both sides non-empty), and
    // lengths straddling the 4-lane boundary and its scalar tail.
    let ranges = [
        0..0usize,
        0..1,
        0..3,
        0..4,
        0..5,
        0..7,
        0..n,
        150..n,
        296..n,
    ];
    for r in ranges {
        let v = force_direct_range(&b, i, r.clone());
        let s = force_direct_range_scalar(&b, i, r.clone());
        let (mut ax, mut ay, mut az) = (0.0, 0.0, 0.0);
        for k in r.clone() {
            let dx = b.x[k] - b.x[i];
            let dy = b.y[k] - b.y[i];
            let dz = b.z[k] - b.z[i];
            let d2 = dx * dx + dy * dy + dz * dz + SOFT2;
            let d = d2.sqrt();
            let f = G * b.m[k] * (1.0 / (d2 * d));
            ax += (f * dx).abs();
            ay += (f * dy).abs();
            az += (f * dz).abs();
        }
        let slack = 1e-14 * (1.0 + r.len() as f64);
        for (got, want, scale, name) in [
            (v.0, s.0, ax, "sx"),
            (v.1, s.1, ay, "sy"),
            (v.2, s.2, az, "sz"),
        ] {
            assert!(
                (got - want).abs() <= slack * scale,
                "{r:?} {name}: {got:.18e} vs {want:.18e} (scale {scale:.3e})"
            );
        }
        assert_eq!(v.3.to_bits(), s.3.to_bits(), "{r:?}: s_max must be exact");
        assert_eq!(v.4.to_bits(), s.4.to_bits(), "{r:?}: w_max must be exact");
        assert_eq!(
            dt_limit(v.3, v.4).to_bits(),
            dt_limit(s.3, s.4).to_bits(),
            "{r:?}: dtl must be bit-identical"
        );
    }
}

/// The dispatcher must actually *select* the vector kernel when the CPU has
/// AVX2. A results-only test would also pass on a machine stuck in the scalar
/// fallback, which is exactly the regression this guards against.
#[cfg(target_arch = "x86_64")]
#[test]
fn am_vector_kernel_is_dispatched() {
    use std::sync::atomic::Ordering;
    let b = solar_disc(64, 5);
    let before = AVX2_KERNEL_CALLS.load(Ordering::Relaxed);
    let _ = force_direct_range(&b, 10, 0..64);
    let after = AVX2_KERNEL_CALLS.load(Ordering::Relaxed);
    if direct_kernel_is_vectorised() {
        // Other tests bump the counter concurrently, so only the direction is
        // asserted: this call must have gone through the vector kernel.
        assert!(
            after > before,
            "AVX2 is available but the vector kernel did not run"
        );
    } else {
        assert_eq!(after, before, "scalar fallback touched the AVX2 kernel");
    }
}

// ===========================================================================
// am — compute_accel_direct_sym: cross-check
// ===========================================================================

/// The symmetric pairwise path computes the same physical acceleration as
/// `force_direct_on`, but with a different fp summation order (it defers
/// the `j > i` partial and adds it at the end). So the accelerations agree
/// to ~machine precision, not bit-exactly. `dtl` comes from `max()`, which
/// is order-independent, so it must match bit-for-bit.
#[test]
fn am_sym_matches_direct() {
    for seed in 0..5u128 {
        let mut b = solar_disc(20, seed);
        let n = b.len();
        let ref_acc: Vec<(f64, f64, f64, f64)> = (0..n).map(|i| force_direct_on(&b, i)).collect();
        compute_accel_direct_sym(&mut b);
        for i in 0..n {
            assert_close(
                b.ax[i],
                ref_acc[i].0,
                1e-12,
                &format!("seed {seed} i {i} ax"),
            );
            assert_close(
                b.ay[i],
                ref_acc[i].1,
                1e-12,
                &format!("seed {seed} i {i} ay"),
            );
            assert_eq!(
                b.dtl[i].to_bits(),
                ref_acc[i].3.to_bits(),
                "seed {seed} i {i} dtl should be bit-identical",
            );
        }
    }
}

/// Newton's third law in accumulated form: `Σ m·a = 0`. Fails if the pair
/// weights `fi` and `fj` in `compute_accel_direct_sym` are asymmetric.
#[test]
fn am_sym_conserves_momentum() {
    let mut b = solar_disc(30, 42);
    compute_accel_direct_sym(&mut b);
    let (mut px, mut py) = (0.0, 0.0);
    let scale: f64 = (0..b.len()).map(|i| b.m[i] * b.ax[i].hypot(b.ay[i])).sum();
    for i in 0..b.len() {
        px += b.m[i] * b.ax[i];
        py += b.m[i] * b.ay[i];
    }
    assert!(px.abs() < 1e-10 * scale, "Σm·ax = {px} vs scale {scale}");
    assert!(py.abs() < 1e-10 * scale, "Σm·ay = {py} vs scale {scale}");
}

/// Zero- and one-body systems exercise the loop's zero-iteration path.
#[test]
fn am_sym_empty_and_single() {
    let mut b0 = Bodies::with_capacity(0);
    compute_accel_direct_sym(&mut b0); // must not panic
    let mut b1 = Bodies::with_capacity(1);
    b1.push(1.0, 2.0, 3.0, 4.0, 1.0, BodyKind::Planet);
    compute_accel_direct_sym(&mut b1);
    assert_eq!((b1.ax[0], b1.ay[0]), (0.0, 0.0));
    assert!(b1.dtl[0].is_infinite());
}

/// Coincident pair through the symmetric path: forces are exactly zero,
/// `dtl` is finite (softening bound at `SOFT2`).
#[test]
fn am_sym_handles_coincident() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    compute_accel_direct_sym(&mut b);
    for i in 0..2 {
        assert_eq!((b.ax[i], b.ay[i]), (0.0, 0.0));
        assert!(b.dtl[i].is_finite() && b.dtl[i] > 0.0);
    }
}

// ===========================================================================
// am — force_direct_on_parallel: correctness and determinism
// ===========================================================================

/// The chunked parallel path must agree with the serial path to fp
/// precision (chunk partial sums change the summation tree). The tested
/// bodies straddle chunk boundaries at `DIRECT_CHUNK` so that both
/// sub-ranges of the j-loop are exercised.
#[test]
fn am_parallel_matches_serial() {
    let n = 2 * DIRECT_CHUNK + 300;
    let b = solar_disc(n, 1);
    let probes = [
        0usize,
        1,
        DIRECT_CHUNK - 1,
        DIRECT_CHUNK,
        DIRECT_CHUNK + 1,
        n / 2,
        n - 2,
        n - 1,
    ];
    for &i in &probes {
        let (ref_x, ref_y, _, ref_dt) = force_direct_on(&b, i);
        let (par_x, par_y, _, par_dt) = force_direct_on_parallel(&b, i);
        assert_close(par_x, ref_x, 1e-11, &format!("i {i} x"));
        assert_close(par_y, ref_y, 1e-11, &format!("i {i} y"));
        // dt is a max → order-independent → bit-identical.
        assert_eq!(par_dt.to_bits(), ref_dt.to_bits(), "i {i} dt");
    }
}

/// The chunked path must be **bit-identical** across thread counts. This is
/// the contract that `DIRECT_CHUNK`'s constant-ness exists to guarantee; a
/// change that made chunk boundaries depend on `rayon::current_num_threads`
/// would fail here even though the result stayed approximately correct.
#[test]
fn am_parallel_is_deterministic_across_threads() {
    let n = 2 * DIRECT_CHUNK + 300;
    let b = solar_disc(n, 42);
    let i = n / 2;
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| force_direct_on_parallel(&b, i))
    };
    let one = run(1);
    let many = run(8);
    assert_eq!(one.0.to_bits(), many.0.to_bits(), "sx across thread counts");
    assert_eq!(one.1.to_bits(), many.1.to_bits(), "sy across thread counts");
    assert_eq!(one.2.to_bits(), many.2.to_bits(), "sz across thread counts");
    assert_eq!(one.3.to_bits(), many.3.to_bits(), "dt across thread counts");
}

/// Boundary `i` values must still partition the j-loop correctly in the
/// chunk emitter (head empty for `i = 0`, tail empty for `i = n − 1`).
#[test]
fn am_parallel_boundary_indices() {
    let n = 2 * DIRECT_CHUNK + 300;
    let b = solar_disc(n, 3);
    for &i in &[0usize, n - 1] {
        let (par_x, par_y, _, par_dt) = force_direct_on_parallel(&b, i);
        let (ref_x, ref_y, _, ref_dt) = force_direct_on(&b, i);
        assert_close(par_x, ref_x, 1e-11, &format!("i {i} x"));
        assert_close(par_y, ref_y, 1e-11, &format!("i {i} y"));
        assert_eq!(par_dt.to_bits(), ref_dt.to_bits(), "i {i} dt");
    }
}

// ===========================================================================
// am — limiter-free force evaluation
// ===========================================================================

/// Skipping the step limiter must change nothing but `dtl`.
///
/// The Yoshida path evaluates forces three times per sub-step but consumes
/// `dtl` only from the last one, so the first two can run the `LIMITER = false`
/// kernels (the per-pair `s_max`/`w_max` work is roughly a third of the direct
/// sum's arithmetic). This pins that contract in three parts:
///
///   1. the accelerations are **bit-identical** to the full evaluation;
///   2. `dtl` is not written at all — a poisoned column survives untouched,
///      which is what proves the skip is real and not just an equivalent write;
///   3. a subsequent `LIMITER = true` call restores exactly the reference
///      limits, so the next `assign_rungs` sees the same rungs.
///
/// `n = 200` takes the parallel direct sum (≥ `PAR_DIRECT_MIN`), `n = 700`
/// takes the Barnes–Hut tree (≥ `BH_THRESHOLD`); both have bodies fast enough
/// for `needs_pn`, so the post-Newtonian pass is inside the comparison too.
#[test]
fn am_skipping_the_limiter_changes_nothing_but_dtl() {
    const POISON: f64 = -123.0;
    for &n in &[200usize, 700] {
        let mut full = solar_disc(n, 11);
        compute_accel(&mut full);
        let (ax, ay, az) = (full.ax.clone(), full.ay.clone(), full.az.clone());
        let dtl = full.dtl.clone();

        let mut fast = solar_disc(n, 11);
        fast.dtl.iter_mut().for_each(|d| *d = POISON);
        compute_accel_opt(&mut fast, false);

        for i in 0..n {
            assert_eq!(fast.ax[i].to_bits(), ax[i].to_bits(), "n={n} body {i} ax");
            assert_eq!(fast.ay[i].to_bits(), ay[i].to_bits(), "n={n} body {i} ay");
            assert_eq!(fast.az[i].to_bits(), az[i].to_bits(), "n={n} body {i} az");
            assert_eq!(
                fast.dtl[i].to_bits(),
                POISON.to_bits(),
                "n={n} body {i}: limiter=false must not write dtl"
            );
        }

        compute_accel_opt(&mut fast, true);
        for i in 0..n {
            assert_eq!(
                fast.dtl[i].to_bits(),
                dtl[i].to_bits(),
                "n={n} body {i}: the limiter-on pass must reproduce the reference dtl"
            );
        }
    }
}

// ===========================================================================
// am — eval_forces_with: dispatch and subset semantics
// ===========================================================================

/// Empty `active` must return without touching `ax`, `ay`, or `dtl` on
/// any body. Poisoned sentinels catch even a write of a computed value.
#[test]
fn am_eval_forces_empty_active_is_noop() {
    let mut b = solar_disc(10, 1);
    for i in 0..b.len() {
        b.ax[i] = 999.0;
        b.ay[i] = -999.0;
        b.dtl[i] = -1.0;
    }
    eval_forces(&mut b, &[]);
    for i in 0..b.len() {
        assert_eq!(
            (b.ax[i], b.ay[i], b.dtl[i]),
            (999.0, -999.0, -1.0),
            "body {i}"
        );
    }
}

/// Only bodies listed in `active` are updated. `step_block` depends on
/// this to keep non-active accelerations from the previous tick.
#[test]
fn am_eval_forces_only_updates_active() {
    let mut b = solar_disc(15, 3);
    let sentinel: Vec<(f64, f64, f64)> = (0..b.len())
        .map(|i| {
            let s = (500.0 + i as f64, 600.0 + i as f64, -1.0 - i as f64);
            b.ax[i] = s.0;
            b.ay[i] = s.1;
            b.dtl[i] = s.2;
            s
        })
        .collect();
    let active = [1u32, 5, 10];
    eval_forces(&mut b, &active);
    for i in 0..b.len() {
        if active.contains(&(i as u32)) {
            assert_ne!(b.ax[i], sentinel[i].0, "active body {i} not written");
        } else {
            assert_eq!(
                (b.ax[i], b.ay[i], b.dtl[i]),
                sentinel[i],
                "inactive body {i} touched"
            );
        }
    }
}

/// Single-body `eval_forces` goes through the serial path and yields zero
/// acceleration and infinite `dtl` (no pair term exists).
#[test]
fn am_eval_forces_single_body() {
    let mut b = Bodies::with_capacity(1);
    b.push(1.0, 2.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    eval_forces(&mut b, &[0]);
    assert_eq!((b.ax[0], b.ay[0]), (0.0, 0.0));
    assert!(b.dtl[0].is_infinite());
}

/// When the caller passes `Some(&tree)`, a **cold** body (rung 0) is evaluated
/// with that tree verbatim — not rebuilt. A stale tree (built before bodies
/// moved) yields `accel_for` on the stale tree, which differs from a fresh
/// build.
#[test]
fn am_eval_forces_uses_provided_tree() {
    // One body past the threshold, so the tree path is selected: a change to
    // `BH_THRESHOLD` moves this test with it instead of switching it off.
    let n = BH_THRESHOLD + 1;
    assert!(n >= BH_THRESHOLD, "the tree path needs n >= BH_THRESHOLD");
    let mut b = solar_disc(n, 4);
    // rung 0 = cold = tree path (see `eval_forces_with`).
    b.rung.iter_mut().for_each(|r| *r = 0);
    let tree = Tree::build(&b);
    // Advance positions so the tree is stale.
    for i in 0..b.len() {
        b.x[i] += 1e-3;
    }
    let active: Vec<u32> = (0..n as u32).collect();
    fill_grav_mass(&mut b);
    eval_forces_with(&mut b, &active, Some(&tree));
    let stale_first = b.ax[0];
    // Must exactly match `accel_for` on the *stale* tree.
    let (exact_x, _, _, _) = tree.accel_for(&b, 0);
    assert_eq!(
        stale_first.to_bits(),
        exact_x.to_bits(),
        "stale tree not used"
    );
    // Fresh build should differ.
    let (fresh_x, _, _, _) = Tree::build(&b).accel_for(&b, 0);
    assert_ne!(
        stale_first.to_bits(),
        fresh_x.to_bits(),
        "stale and fresh trees must differ on shifted input",
    );
}

/// The evaluator a body uses is fixed by its **rung**, not by how big the
/// active set is: a cold body (rung 0) walks the tree, a hot one (rung >= 1) is
/// summed directly, and the answer does not change when the active set grows
/// from the one body to all of them.
///
/// This is what keeps a rung block self-consistent. Keying the dispatch on
/// `active.len()` instead gave every hot body a tree force on the all-active
/// sub-tick and a direct-sum force on the others; that once-per-block
/// discontinuity pumped the Solar System's Pluto-Charon system until Styx went
/// unbound in about 40 d (1133 bodies, 256 sub-ticks). The same preset with its
/// belts removed (132 bodies, so no tree) held Styx at e = 0.02 indefinitely,
/// which is what pinned the cause to the tree/direct switch and not to the
/// spawner or to tidal dissipation.
#[test]
fn am_eval_forces_splits_by_rung_not_by_active_set_size() {
    // One body past the threshold: a threshold change moves the test with it
    // rather than turning it into a silent no-op.
    let n = BH_THRESHOLD + 1;
    assert!(n >= BH_THRESHOLD, "the tree path needs n >= BH_THRESHOLD");
    let mut b = solar_disc(n, 6);
    b.rung.iter_mut().for_each(|r| *r = 0);
    b.rung[0] = 3; // body 0 hot, the rest cold
    let tree = Tree::build(&b);
    let (hot_x, hot_y, _, _) = force_direct_on(&b, 0);
    let (cold_x, cold_y, _, _) = tree.accel_for(&b, 1);
    // The all-active sub-tick: both bodies are in `active`.
    let all: Vec<u32> = (0..n as u32).collect();
    fill_grav_mass(&mut b);
    eval_forces_with(&mut b, &all, Some(&tree));
    assert_eq!(
        (b.ax[0].to_bits(), b.ay[0].to_bits()),
        (hot_x.to_bits(), hot_y.to_bits()),
        "a hot body must be summed directly even when every body is active"
    );
    assert_eq!(
        (b.ax[1].to_bits(), b.ay[1].to_bits()),
        (cold_x.to_bits(), cold_y.to_bits()),
        "a cold body must use the tree"
    );
    // A fine sub-tick, with only the hot body active: same force.
    eval_forces_with(&mut b, &[0u32], Some(&tree));
    assert_eq!(
        (b.ax[0].to_bits(), b.ay[0].to_bits()),
        (hot_x.to_bits(), hot_y.to_bits()),
        "a hot body's force must not depend on the size of the active set"
    );
}

/// A system below `BH_THRESHOLD` never uses a tree, whatever the active set is:
/// there is nothing to stay consistent with, and building one for a few hundred
/// bodies costs more than the exact sum. A supplied tree is ignored.
#[test]
fn am_eval_forces_below_threshold_never_uses_a_tree() {
    // One body below the threshold, so the direct path is selected: the test
    // follows `BH_THRESHOLD` instead of silently returning if it moves.
    let n = BH_THRESHOLD - 1;
    assert!(n < BH_THRESHOLD, "this test needs n below BH_THRESHOLD");
    let mut b = solar_disc(n, 5);
    b.rung.iter_mut().for_each(|r| *r = 0);
    let tree = Tree::build(&b);
    let all: Vec<u32> = (0..n as u32).collect();
    fill_grav_mass(&mut b);
    eval_forces_with(&mut b, &all, Some(&tree));
    let (ref_x, ref_y, _, _) = force_direct_on(&b, 0);
    assert_eq!(b.ax[0].to_bits(), ref_x.to_bits(), "serial ax");
    assert_eq!(b.ay[0].to_bits(), ref_y.to_bits(), "serial ay");
}

// ===========================================================================
// am — compute_accel: end-to-end
// ===========================================================================

/// Empty system: no-op.
#[test]
fn am_compute_accel_empty_is_noop() {
    let mut b = Bodies::with_capacity(0);
    compute_accel(&mut b);
    assert_eq!(b.len(), 0);
}

/// Single body: force is zero, COM correction is zero, `dtl` is +∞.
#[test]
fn am_compute_accel_single_body() {
    let mut b = Bodies::with_capacity(1);
    b.push(3.0, -4.0, 5.0, 6.0, 1.0, BodyKind::Planet);
    compute_accel(&mut b);
    assert_eq!((b.ax[0], b.ay[0]), (0.0, 0.0));
    assert!(b.dtl[0].is_infinite());
}

/// `compute_accel` subtracts the mass-weighted mean acceleration, so
/// `Σ m·a = 0` after the call. Tested across both internal paths: `n = 5`
/// stays on `compute_accel_direct_sym`, `n = 500` goes through
/// `eval_forces`.
#[test]
fn am_compute_accel_zeroes_com_accel() {
    for n in [5usize, 500] {
        let mut b = solar_disc(n, n as u128);
        compute_accel(&mut b);
        let mt: f64 = b.m.iter().sum();
        let (mut px, mut py) = (0.0, 0.0);
        for i in 0..n {
            px += b.m[i] * b.ax[i];
            py += b.m[i] * b.ay[i];
        }
        let scale = (0..n).map(|i| b.m[i] * b.ax[i].hypot(b.ay[i])).sum::<f64>() / mt;
        let cx = px / mt;
        let cy = py / mt;
        assert!(cx.abs() < 1e-12 * scale, "n {n}: cx {cx} vs scale {scale}");
        assert!(cy.abs() < 1e-12 * scale, "n {n}: cy {cy} vs scale {scale}");
    }
}

/// `compute_accel` output equals `force_direct_on`'s per-body acceleration
/// plus a single constant offset (the COM correction). Removing that offset
/// (weighted mean) recovers the raw acceleration to fp precision on both
/// the small-`n` symmetric path and the medium-`n` dispatch path.
#[test]
fn am_compute_accel_matches_force_direct_on() {
    for n in [5usize, 200] {
        let mut b = solar_disc(n, n as u128);
        // Park the disc: `compute_accel` adds the 1PN/2.5PN terms whenever a
        // body moves faster than ~3 km/s (`PN_V_OVER_C_MIN`), and those are a
        // relative O(v²/c²) ≈ 1e-8 correction that `force_direct_on` — the
        // Newtonian reference — does not contain. With zero velocities the
        // comparison is purely Newtonian and the 1e-10 tolerance is meaningful.
        b.vx.iter_mut().for_each(|v| *v = 0.0);
        b.vy.iter_mut().for_each(|v| *v = 0.0);
        b.vz.iter_mut().for_each(|v| *v = 0.0);
        let ref_acc: Vec<(f64, f64, f64, f64)> = (0..n).map(|i| force_direct_on(&b, i)).collect();
        compute_accel(&mut b);
        let mt: f64 = b.m.iter().sum();
        let (mut cx, mut cy) = (0.0, 0.0);
        for i in 0..n {
            cx += b.m[i] * (ref_acc[i].0 - b.ax[i]);
            cy += b.m[i] * (ref_acc[i].1 - b.ay[i]);
        }
        cx /= mt;
        cy /= mt;
        for i in 0..n {
            assert_close(
                b.ax[i] + cx,
                ref_acc[i].0,
                1e-10,
                &format!("n {n} i {i} ax"),
            );
            assert_close(
                b.ay[i] + cy,
                ref_acc[i].1,
                1e-10,
                &format!("n {n} i {i} ay"),
            );
        }
    }
}

/// Every force path produces finite `ax`, `ay`, `dtl` on well-separated
/// bodies. Closes the "no NaN reaches state vectors" invariant at the
/// force-evaluation boundary rather than after integration.
#[test]
fn am_compute_accel_finite_across_sizes() {
    for n in [2usize, 3, 10, 50, 200] {
        let mut b = solar_disc(n, n as u128);
        compute_accel(&mut b);
        for i in 0..n {
            assert!(b.ax[i].is_finite(), "n {n} body {i} ax");
            assert!(b.ay[i].is_finite(), "n {n} body {i} ay");
            assert!(b.dtl[i] > 0.0, "n {n} body {i} dtl");
            assert!(!b.dtl[i].is_nan(), "n {n} body {i} dtl NaN");
        }
    }
}

// ===========================================================================
// am — add_pn_corrections: sorted-x slab cache reuse
// ===========================================================================
//
// The cache (`pn_order` / `pn_x0`) replaces the per-call O(n log n) sort.
// Its contract:
//   * a warm call with zero drift is **bit-identical** to the call that
//     built the cache (same slab, same order, margin 0);
//   * after a drift the cached path must find exactly the pairs the fresh
//     path finds (the margin widens the slab on frozen positions; `pn_pair`
//     re-verifies current distances). Only the host-side summation order
//     freezes between sorts, a last-ULP effect in an O(v²/c²) ≈ 1e-8 term;
//   * any change to the body count invalidates the cache.

/// Warm cache, nothing moved: the reused slab must reproduce the freshly
/// built call bit-for-bit.
#[test]
fn am_pn_cache_warm_reuse_is_bit_identical() {
    let mut b = solar_disc(1200, 7);
    compute_accel(&mut b);
    let first: Vec<f64> = b.ax.clone();
    compute_accel(&mut b); // warm cache, delta == 0, margin == 0
    for i in 0..b.len() {
        assert_eq!(
            b.ax[i].to_bits(),
            first[i].to_bits(),
            "body {i}: warm cache changed the result"
        );
    }
}

/// After positions have drifted a little, the cached path (widened slab, no
/// re-sort) must find the same pairs as a forced fresh build. Dropped pairs
/// would show up as ~1e-8 relative errors; the tolerance is set to 1e-9, far
/// above the ULP-level ordering difference we do allow.
#[test]
fn am_pn_cache_after_drift_matches_fresh() {
    let mut b = solar_disc(500, 99);
    compute_accel(&mut b); // build the cache
    for i in 0..b.len() {
        b.x[i] += 1e-4 * (i as f64); // small vs the ~1e4 Gm coupling cutoff
    }
    compute_accel(&mut b); // cached: margin = delta_max, no re-sort
    let cached: Vec<f64> = b.ax.clone();
    b.pn_valid = false; // force the fresh-build path next call
    compute_accel(&mut b);
    for i in 0..b.len() {
        let denom = cached[i].abs().max(b.ax[i].abs()).max(1e-300);
        let rel = (b.ax[i] - cached[i]).abs() / denom;
        assert!(
            rel < 1e-9,
            "body {i}: cached {:.15e} vs fresh {:.15e} (rel {rel:.1e})",
            cached[i],
            b.ax[i]
        );
    }
}

/// The same property through the block-stepper entry point: a warm cache with
/// an explicit `active` subset must agree with a forced fresh build.
///
/// `add_pn_corrections` accumulates onto the existing `ax` (the block stepper
/// runs it after the Newtonian pass), so the acceleration columns are zeroed
/// before each run to make the comparison one call deep.
#[test]
fn am_pn_active_subset_cached_matches_fresh() {
    let mut b = solar_disc(120, 8);
    // Every body active: the whole population is the active set.
    let active: Vec<u32> = (0..b.len() as u32).collect();
    add_pn_corrections(&mut b, Some(&active)); // build the cache
    for i in 0..b.len() {
        b.x[i] += 1e-4 * (i as f64);
    }
    for a in [&mut b.ax, &mut b.ay, &mut b.az] {
        a.fill(0.0);
    }
    add_pn_corrections(&mut b, Some(&active)); // cached path
    let cached: Vec<f64> = b.ax.clone();
    b.ax.fill(0.0);
    b.ay.fill(0.0);
    b.az.fill(0.0);
    b.pn_valid = false;
    add_pn_corrections(&mut b, Some(&active)); // fresh path, same positions
    for i in 0..b.len() {
        let denom = cached[i].abs().max(b.ax[i].abs()).max(1e-300);
        let rel = (b.ax[i] - cached[i]).abs() / denom;
        assert!(
            rel < 1e-9,
            "body {i}: cached {:.15e} vs fresh {:.15e}",
            cached[i],
            b.ax[i]
        );
    }
}

/// A `push` changes `len`, which must invalidate the cache rather than index
/// stale arrays.
#[test]
fn am_pn_cache_invalidated_by_push() {
    let mut b = solar_disc(20, 4);
    compute_accel(&mut b);
    b.push(300.0, 0.0, 0.0, 30.0, 5.0, BodyKind::Planet);
    compute_accel(&mut b); // must rebuild, not panic or mis-index
    for i in 0..b.len() {
        assert!(b.ax[i].is_finite(), "body {i}");
    }
}

/// Bodies that died since the last sort stay in the cached order but must be
/// skipped when the slab is walked — exactly as the fresh path (which leaves
/// them out of `order` entirely).
#[test]
fn am_pn_cache_skips_bodies_that_died() {
    let mut b = solar_disc(150, 11);
    compute_accel(&mut b);
    b.dead[3] = true; // no compact: len unchanged, cache stays valid
    compute_accel(&mut b); // cached path, dead body skipped
    let cached: Vec<f64> = b.ax.clone();
    b.pn_valid = false;
    compute_accel(&mut b); // fresh path also has body 3 dead
    for i in 0..b.len() {
        assert_eq!(
            b.ax[i].to_bits(),
            cached[i].to_bits(),
            "body {i}: dead-body handling differs between the paths"
        );
    }
}

// ===========================================================================
// am — force-evaluator scratch reuse (`fx_*`)
// ===========================================================================
//
// The evaluator's per-call buffers (`fx_all`, `fx_out`, `fx_s_max`, `fx_w_max`)
// live on `Bodies` and are cleared/refilled on every call. The contract:
//   * reuse must be **bit-identical** to a cold call — the buffers are only
//     storage, never inputs;
//   * a steady-state call must reuse the same allocation (no realloc), which
//     is the whole point of keeping them on `Bodies`.

/// Reusing the scratch buffers must reproduce a cold run bit-for-bit, on both
/// sides of the dispatch split at `PAR_DIRECT_MIN`: the symmetric direct kernel
/// below it (`fx_s_max` / `fx_w_max`) and the `eval_forces` path above it
/// (`fx_all` / `fx_out`).
#[test]
fn am_fx_scratch_reuse_is_bit_identical() {
    for n in [40usize, 400] {
        let mut cold = solar_disc(n, 21);
        compute_accel(&mut cold);
        let cold_ax: Vec<f64> = cold.ax.clone();
        let cold_ay: Vec<f64> = cold.ay.clone();
        let cold_dtl: Vec<f64> = cold.dtl.clone();

        // Identical system, but the scratch buffers are already warm and
        // non-empty from the first call.
        let mut warm = solar_disc(n, 21);
        compute_accel(&mut warm);
        compute_accel(&mut warm);
        for i in 0..warm.len() {
            assert_eq!(
                warm.ax[i].to_bits(),
                cold_ax[i].to_bits(),
                "n {n} body {i}: warm ax differs from cold"
            );
            assert_eq!(
                warm.ay[i].to_bits(),
                cold_ay[i].to_bits(),
                "n {n} body {i}: warm ay differs from cold"
            );
            assert_eq!(
                warm.dtl[i].to_bits(),
                cold_dtl[i].to_bits(),
                "n {n} body {i}: warm dtl differs from cold"
            );
        }
    }
}

/// A second call must reuse the same allocations: pointer and capacity of every
/// scratch vector stay put instead of being reallocated.
#[test]
fn am_fx_scratch_buffers_are_reused() {
    // Above PAR_DIRECT_MIN: exercises `fx_all` + `fx_out`.
    let mut b = solar_disc(400, 5);
    compute_accel(&mut b);
    let (out_ptr, out_cap) = (b.fx_out.as_ptr(), b.fx_out.capacity());
    let (all_ptr, all_cap) = (b.fx_all.as_ptr(), b.fx_all.capacity());
    assert_eq!(
        b.fx_out.len(),
        b.len(),
        "result buffer should cover the population"
    );
    assert_eq!(
        b.fx_all.len(),
        b.len(),
        "identity list should cover the population"
    );
    compute_accel(&mut b);
    assert_eq!(b.fx_out.as_ptr(), out_ptr, "result buffer reallocated");
    assert_eq!(
        b.fx_out.capacity(),
        out_cap,
        "result buffer capacity changed"
    );
    assert_eq!(b.fx_all.as_ptr(), all_ptr, "identity list reallocated");
    assert_eq!(
        b.fx_all.capacity(),
        all_cap,
        "identity list capacity changed"
    );

    // Below PAR_DIRECT_MIN: exercises `fx_s_max` / `fx_w_max`.
    let mut s = solar_disc(40, 5);
    compute_accel(&mut s);
    let (sm_ptr, sm_cap) = (s.fx_s_max.as_ptr(), s.fx_s_max.capacity());
    let (wm_ptr, wm_cap) = (s.fx_w_max.as_ptr(), s.fx_w_max.capacity());
    assert_eq!(
        s.fx_s_max.len(),
        s.len(),
        "limiter maxima should cover the population"
    );
    compute_accel(&mut s);
    assert_eq!(s.fx_s_max.as_ptr(), sm_ptr, "limiter maxima reallocated");
    assert_eq!(
        s.fx_s_max.capacity(),
        sm_cap,
        "limiter maxima capacity changed"
    );
    assert_eq!(s.fx_w_max.as_ptr(), wm_ptr, "shear maxima reallocated");
    assert_eq!(
        s.fx_w_max.capacity(),
        wm_cap,
        "shear maxima capacity changed"
    );
}

/// `Bodies::copy_from` (used by the history ring and the replay cache) must
/// reproduce the physics state column-for-column while dropping the derived
/// caches. Distinct per-column patterns make a swapped assignment (e.g. `y`
/// into `z`) fail loudly.
#[test]
fn am_copy_from_matches_clone() {
    let mut src = solar_disc(24, 3);
    for i in 0..src.len() {
        let f = i as f64;
        src.x[i] = 1.0 + f;
        src.y[i] = 2.0 + f;
        src.z[i] = 3.0 + f;
        src.vx[i] = 4.0 + f;
        src.vy[i] = 5.0 + f;
        src.vz[i] = 6.0 + f;
        src.ax[i] = 7.0 + f;
        src.ay[i] = 8.0 + f;
        src.az[i] = 9.0 + f;
        src.dtl[i] = 10.0 + f;
        src.rung[i] = (i % 7) as u8;
        src.spin[i] = 11.0 + f;
        src.spin_x[i] = 12.0 + f;
        src.spin_y[i] = 13.0 + f;
        src.pole[i] = Some([0.6, 0.0, 0.8]);
        src.dead[i] = i % 3 == 0;
    }
    src.time = 12.5;
    src.next_id = 999;
    src.pn_valid = true;
    src.parent_cache_valid = true;
    src.parent_cache.push(Some(0));

    let mut dst = Bodies::with_capacity(4);
    dst.copy_from(&src);

    assert_eq!(dst.len(), src.len());
    for i in 0..src.len() {
        assert_eq!(dst.x[i], src.x[i], "x {i}");
        assert_eq!(dst.y[i], src.y[i], "y {i}");
        assert_eq!(dst.z[i], src.z[i], "z {i}");
        assert_eq!(dst.vx[i], src.vx[i], "vx {i}");
        assert_eq!(dst.vy[i], src.vy[i], "vy {i}");
        assert_eq!(dst.vz[i], src.vz[i], "vz {i}");
        assert_eq!(dst.ax[i], src.ax[i], "ax {i}");
        assert_eq!(dst.ay[i], src.ay[i], "ay {i}");
        assert_eq!(dst.az[i], src.az[i], "az {i}");
        assert_eq!(dst.dtl[i], src.dtl[i], "dtl {i}");
        assert_eq!(dst.rung[i], src.rung[i], "rung {i}");
        assert_eq!(dst.spin[i], src.spin[i], "spin {i}");
        assert_eq!(dst.spin_x[i], src.spin_x[i], "spin_x {i}");
        assert_eq!(dst.spin_y[i], src.spin_y[i], "spin_y {i}");
        assert_eq!(dst.pole[i], src.pole[i], "pole {i}");
        assert_eq!(dst.dead[i], src.dead[i], "dead {i}");
        assert_eq!(dst.m[i], src.m[i], "m {i}");
        assert_eq!(dst.r[i], src.r[i], "r {i}");
        assert_eq!(dst.id[i], src.id[i], "id {i}");
    }
    assert_eq!(dst.time, src.time);
    assert_eq!(dst.next_id, src.next_id);
    assert_eq!(dst.dust_fields.len(), src.dust_fields.len());
    assert_eq!(dst.events.len(), src.events.len());

    // Derived caches are dropped: the copy starts cold and rebuilds on demand.
    assert!(!dst.pn_valid, "PN order cache must not be inherited");
    assert!(dst.pn_order.is_empty(), "PN order cache must be empty");
    assert!(
        !dst.parent_cache_valid,
        "parent cache must not be inherited"
    );
    assert!(dst.parent_cache.is_empty(), "parent cache must be empty");
    assert!(dst.fx_all.is_empty(), "identity scratch must be empty");
    assert!(dst.fx_out.is_empty(), "result scratch must be empty");
}

/// The three spin components must follow a body through compaction and the
/// cluster append path, not just through `copy_from`.
#[test]
fn spin_vector_columns_survive_compact_and_append() {
    let mut a = Bodies::with_capacity(3);
    let i0 = a.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let i1 = a.push(1.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let i2 = a.push(2.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    a.set_spin_vec(i0, [1.0, 2.0, 3.0]);
    a.set_spin_vec(i1, [4.0, 5.0, 6.0]);
    a.set_spin_vec(i2, [7.0, 8.0, 9.0]);
    a.dead[i1] = true;
    a.compact();
    assert_eq!(a.len(), 2);
    assert_eq!(a.spin_vec(0), [1.0, 2.0, 3.0]);
    assert_eq!(a.spin_vec(1), [7.0, 8.0, 9.0]);

    let mut dst = Bodies::with_capacity(1);
    let (start, end) = append_system(&mut dst, &a, 10.0, 20.0);
    assert_eq!((start, end), (0, 2));
    assert_eq!(dst.spin_vec(0), [1.0, 2.0, 3.0]);
    assert_eq!(dst.spin_vec(1), [7.0, 8.0, 9.0]);
}

#[test]
fn account_gw_loss_matches_full_scan() {
    let mut b = Bodies::with_capacity(4000);
    spawn_random_systems(&mut b, 60, 11, 4);
    for _ in 0..20 {
        advance(&mut b, DT);
    }
    let n = b.len();
    let c = c_sim();
    let (inv_c2, inv_c5) = (1.0 / (c * c), 1.0 / (c * c) / (c * c) / c);
    let mut brute = 0.0;
    for i in 0..n {
        if b.dead[i] || !is_host_kind(b.kind[i]) {
            continue;
        }
        for j in 0..n {
            if j == i || b.dead[j] || (is_host_kind(b.kind[j]) && j < i) {
                continue;
            }
            let (rvx, rvy, rvz) = (b.vx[i] - b.vx[j], b.vy[i] - b.vy[j], b.vz[i] - b.vz[j]);
            let v2 = rvx * rvx + rvy * rvy + rvz * rvz;
            if v2 * inv_c2 <= GW_REL_V2_MIN {
                continue;
            }
            let (dx, dy, dz) = (b.x[i] - b.x[j], b.y[i] - b.y[j], b.z[i] - b.z[j]);
            let r2 = dx * dx + dy * dy + dz * dz + SOFT2;
            let (mi, mj) = (b.m[i], b.m[j]);
            let cut = G * (mi + mj) * inv_c2 * (1.0 / PN_COUPLING_MIN);
            if r2 > cut * cut {
                continue;
            }
            brute += (32.0 / 5.0) * G * G * G * mi * mi * mj * mj * inv_c5 / (r2 * r2) * v2;
        }
    }
    let before = b.stats.energy_offset;
    account_gw_loss(&mut b, 1.0);
    let got = before - b.stats.energy_offset;
    assert!(
        (got - brute).abs() <= 1e-9 * brute.abs().max(1e-300),
        "got {got}, brute {brute}"
    );
}

/// `total_energy` must ignore bodies that are marked dead but not yet
/// compacted away.
///
/// A killed body keeps its last mass, position and velocity until `compact`,
/// and `collide` measures the shock energy on either side of a merge — after
/// `merge_impl` has marked the killer dead. Counting the dead body double-books
/// the mass the survivor just absorbed, which biased `e_heat`, the post-shock
/// temperature and the disk gas lifetime.
#[test]
fn energy_ignores_dead_bodies() {
    let mut b = Bodies::with_capacity(4);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(1.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let live = total_energy(&b).expect("finite energy");
    // The pair energy is the only contribution: -G m1 m2 / r (softened).
    let expected = -G / (1.0f64 + SOFT2).sqrt();
    assert!((live - expected).abs() < 1e-12, "live {live} vs {expected}");

    b.dead[1] = true;
    let with_dead = total_energy(&b).expect("finite energy");
    assert!(
        with_dead.abs() < 1e-12,
        "total_energy still counts a dead body: {with_dead}"
    );
}

/// The energy diagnostic must use the same source masses as the force
/// kernels: a rubble tracer's gravitational mass is `RUBBLE_GRAV_FRAC` of its
/// inertial mass, so a physical-mass PE is not the conserved quantity (it made
/// `energy_drift_pct` report the tracer scaling as integrator drift).
#[test]
fn q_energy_uses_source_mass_for_rubble() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let r = b.push(1.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.origin[r] = BodyOrigin::ImpactDebris;
    let e = total_energy(&b).expect("finite energy");
    let expected = -G * RUBBLE_GRAV_FRAC / (1.0f64 + SOFT2).sqrt();
    assert!((e - expected).abs() < 1e-12, "rubble e {e} vs {expected}");
    // A Moon embryo is a real satellite nucleus and keeps its full mass.
    b.origin[r] = BodyOrigin::MoonEmbryo;
    let e = total_energy(&b).expect("finite energy");
    let expected = -G / (1.0f64 + SOFT2).sqrt();
    assert!((e - expected).abs() < 1e-12, "embryo e {e} vs {expected}");
}

/// Angular momentum is a live-body diagnostic, like `total_energy`: a dead
/// body's mass and spin already live in the survivor, so counting it again
/// would double-book them.
#[test]
fn q_angular_momentum_ignores_dead_bodies() {
    let mut b = Bodies::with_capacity(2);
    // Two equal masses on opposite sides moving in opposite directions:
    // L_z = 1·(1·1 − 0·0) + 1·((−1)·(−1) − 0·0) = 2.
    b.push(1.0, 0.0, 0.0, 1.0, 1.0, BodyKind::Planet);
    b.push(-1.0, 0.0, 0.0, -1.0, 1.0, BodyKind::Planet);
    assert!((total_angular_momentum(&b) - 2.0).abs() < 1e-15);
    b.dead[1] = true;
    // With one body left the CoM is that body, so the orbital term vanishes.
    assert!(total_angular_momentum(&b).abs() < 1e-15);
    assert!(
        total_angular_momentum_vec(&b)
            .iter()
            .all(|v| v.abs() < 1e-15)
    );
}
