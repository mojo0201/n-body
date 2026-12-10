//! Tests: collisions — hit-and-run, debris, grazing, hot path, rubble,
//! fragmentation, silent merge, and detection coverage.
//!
//! Notation: `b` (italic `b`) is the dimensionless impact parameter
//! (`impact_offset / rr`) in `[0, 1]`; ratios of `√(2GM/rr)` are used as
//! "fraction of escape speed". Both are computed inside `collide` from the
//! supplied `pair(...)` fixture.

use super::super::*;
use super::shared::*;

// ===========================================================================
// b — hit-and-run
// ===========================================================================
/// A grazing, fast encounter must deflect and strip mass instead of
/// merging: `bb > HIT_RUN_B` and `ratio > HIT_RUN_VEL_RATIO`. The
/// second clause of the test confirms that the *same* encounter at
/// `bb = 0.1` (nearly head-on) does not hit-and-run — it merges or
/// fragments, so the `bb` gate is genuinely selecting the branch.
#[test]
fn b_hit_and_run_at_high_b() {
    let mut b = pair(1.0, 0.5, 1.5, 0.9);
    shift(&mut b, 10.0, -4.0, 0.5, 0.3);
    let (mb0, ms0) = (b.m[0], b.m[1]);
    let v0 = (b.vx[1] - b.vx[0], b.vy[1] - b.vy[0]);
    let s0 = snapshot(&b);
    collision_pass(&mut b, DT, None);
    assert_eq!(b.len(), 2, "both bodies must survive");
    assert_eq!(b.stats.merges, 0);
    assert_eq!(b.stats.impacts, 1);
    assert!(
        b.m[0] > mb0 && b.m[1] < ms0,
        "light body loses mass to the heavy body"
    );
    // Deflection: relative-velocity direction must change and speed must
    // drop (inelastic, `HIT_RUN_RESTITUTION < 1`).
    let v1 = (b.vx[1] - b.vx[0], b.vy[1] - b.vy[0]);
    let (n0, n1) = (v0.0.hypot(v0.1), v1.0.hypot(v1.1));
    let cos = (v0.0 * v1.0 + v0.1 * v1.1) / (n0 * n1);
    assert!(cos < 0.9999, "path must be deflected");
    assert!(n1 < n0, "bounce is inelastic");
    assert_conserved(s0, &b);

    // Negative control: same speed, nearly head-on ⇒ not a hit-and-run.
    let mut h = pair(1.0, 0.5, 1.5, 0.1);
    collision_pass(&mut h, DT, None);
    assert_ne!(h.len(), 2, "head-on impact must not be a hit-and-run");
}

/// The scenario's founder is renamed only by the Moon-forming collision: a
/// minor impactor (below `PROTO_EARTH_IMPACT_MIN`) must leave the name alone.
#[test]
fn b_minor_impact_does_not_rename_the_proto_earth() {
    let mut b = pair(0.95, 0.001, 0.5, 0.2);
    b.name[0] = Some("Proto-Earth".to_string());
    collision_pass(&mut b, DT, None);
    assert!(
        b.name.iter().any(|n| n.as_deref() == Some("Proto-Earth")),
        "a minor impact renamed the founder"
    );
    assert!(!b.name.iter().any(|n| n.as_deref() == Some("Earth")));
}

// ===========================================================================
// c — moon-forming impacts
// ===========================================================================
/// A canonical Moon-forming impact: a Mars-mass impactor strikes a
/// 1 M⊕ target at ~0.7–1.0 × escape speed with `b = 0.7`. The result
/// must be a surviving target, a bound prograde fragment population,
/// and an ejected mass in the lunar range — i.e. the disk-forming
/// branch of `collide`, not a merge or a hit-and-run.
#[test]
fn c_moon_forming_impact_makes_a_disk() {
    for &ratio in &[0.7, 0.85, 1.0] {
        let mut b = pair(1.0, 0.107, ratio, 0.7);
        let sense = -1.0;
        collision_pass(&mut b, DT, None);
        assert_eq!(b.stats.impacts, 1, "ratio {}", ratio);
        // The Roche-interior part of the disk is the analytic inner disk,
        // whose mass is carried in the remnant's.
        let inner = b.inner_disk.map_or(0.0, |d| d.mass);
        let ejected = mass(&b) - b.m[0] + inner;
        let bound = bound_prograde(&b, sense);
        eprintln!(
            "ratio {:.2}: bodies {} ejected {:.4} M_E ({:.2} lunar) bound prograde {} spin {:.4}",
            ratio,
            b.len(),
            ejected,
            ejected / 0.0123,
            bound,
            b.spin[0]
        );
        // At least the remnant + a handful of fragments (n >= FRAG_COUNT_BASE).
        assert!(b.len() >= 4);
        // Ejecta mass must be lunar-ish, not zero and not the whole impactor.
        assert!(ejected > 0.005 && ejected < 0.1, "ejected {}", ejected);
        // Remnant must keep (indeed exceed) the target mass — it also
        // absorbs some impactor material.
        assert!(b.m[0] - inner > 1.0, "remnant keeps the target mass");
        // Most of the ejected mass must be disk: bound, prograde fragments on
        // near-circular orbits in the impact sense, plus the Roche-interior
        // disk. By mass, not count: the resolved disk is now only its
        // Roche-exterior part, so the erosion fragments can outnumber it.
        assert!(bound > 0, "no bound prograde fragments");
        let bound_mass: f64 = (1..b.len())
            .filter(|&k| {
                let (dx, dy) = (b.x[k] - b.x[0], b.y[k] - b.y[0]);
                let (dvx, dvy) = (b.vx[k] - b.vx[0], b.vy[k] - b.vy[0]);
                let e = 0.5 * (dvx * dvx + dvy * dvy) - G * b.m[0] / dx.hypot(dy);
                e < 0.0 && sense * (dx * dvy - dy * dvx) > 0.0
            })
            .map(|k| b.m[k])
            .sum();
        assert!(
            (bound_mass + inner) * 2.0 >= ejected,
            "most of the ejected mass must be bound prograde disk: \
             {bound_mass} + {inner} of {ejected}"
        );
    }
}

// ===========================================================================
// d — grazing vs head-on
// ===========================================================================
/// The same impact energy delivered obliquely must produce much more
/// spin on the survivor and put more material into orbit than a head-on
/// delivery — the physical reason the Moon-forming impact works at all.
#[test]
fn d_grazing_differs_from_head_on() {
    let sense = -1.0;
    let mut head = pair(1.0, 0.107, 1.2, 0.0);
    let mut graze = pair(1.0, 0.107, 1.2, 0.7);
    collision_pass(&mut head, DT, None);
    collision_pass(&mut graze, DT, None);
    let (bh, bg) = (bound_prograde(&head, sense), bound_prograde(&graze, sense));
    eprintln!(
        "head-on: bodies {} spin {:.4} bound-prograde {} | grazing: bodies {} spin {:.4} bound-prograde {}",
        head.len(),
        head.spin[0],
        bh,
        graze.len(),
        graze.spin[0],
        bg
    );
    // `L` handed to the remnant scales roughly linearly with `b`, so a
    // 5× margin is generous but still catches a missing `b` dependence.
    assert!(
        graze.spin[0].abs() > 5.0 * head.spin[0].abs() + 1e-12,
        "grazing spin must be larger"
    );
    assert!(bg > bh, "grazing impact must put more fragments into orbit");
}

// ===========================================================================
// m — collision detection
// ===========================================================================
/// Small population ⇒ brute-force path (`n < HASH_THRESHOLD`). Two
/// overlapping bodies must be reported as a pair.
#[test]
fn m_find_collisions_detects_overlap() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let r = b.contact_r(0);
    b.push(r - 0.001, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let pairs = find_collisions(&b, false, DT);
    assert_eq!(pairs, vec![(0, 1)]);
}

/// Large population ⇒ hash-grid path. The grid must find *exactly* the
/// same pairs as an O(n²) scan of the same configuration, in the same
/// order after sorting. This is the ground-truth test for the broad
/// phase's correctness — it would catch a missing 3×3 neighbour probe,
/// a wrong cell size, or a hash-key mix-up.
#[test]
fn m_find_collisions_hash_matches_bruteforce() {
    // 80 bodies on a 0.01-spaced line. Each has r ≈ 0.0064 (1 M_earth),
    // so adjacent pairs overlap (sep 0.01 < sum 0.0127) and pairs two
    // or more steps apart do not.
    let mut b = Bodies::with_capacity(80);
    for k in 0..80 {
        b.push(k as f64 * 0.01, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    }
    assert!(b.len() >= HASH_THRESHOLD, "hash path is what we're testing");

    let mut reference: Vec<(usize, usize)> = Vec::new();
    for i in 0..b.len() {
        for j in (i + 1)..b.len() {
            if pair_hit(&b, i, j, false) {
                reference.push((i, j));
            }
        }
    }
    reference.sort_unstable();

    let pairs = find_collisions(&b, false, DT);
    assert_eq!(pairs, reference);
    assert!(!pairs.is_empty(), "test should produce collisions");
}

/// Immunity suppresses only *swept, non-overlapping* re-encounters. An immune
/// newborn body that is already overlapping is in real contact and must be
/// resolved; otherwise it can pass through a planet, be flung by the softened
/// core, and later cancel the planet's orbital velocity when it merges.
#[test]
fn m_find_collisions_respects_immunity() {
    // Overlapping immune pair: still returned (a real contact).
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let r = b.contact_r(0);
    b.push(r - 0.001, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    assert_eq!(find_collisions(&b, false, DT), vec![(0, 1)]);
    b.imm[0] = 10.0;
    assert_eq!(
        find_collisions(&b, false, DT),
        vec![(0, 1)],
        "an overlap is a real contact even when immune"
    );
    b.imm[0] = 0.0;
    b.imm[1] = 10.0;
    assert_eq!(
        find_collisions(&b, false, DT),
        vec![(0, 1)],
        "immunity on either side must not hide an overlap"
    );

    // Swept, non-overlapping pair: immunity suppresses the re-encounter.
    let mut s = Bodies::with_capacity(2);
    s.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let r = s.contact_r(0);
    // The current separation 3r is outside the 2r contact sum, but the
    // `_p -> x` segment starts at -2r and crosses the sphere.
    let i = s.push(3.0 * r, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    s._px[i] = -2.0 * r;
    assert_eq!(
        find_collisions(&s, true, DT),
        vec![(0, 1)],
        "sanity: the swept segment must hit"
    );
    s.imm[i] = 10.0;
    assert!(
        find_collisions(&s, true, DT).is_empty(),
        "immunity must suppress a swept non-overlap"
    );
    s.imm[i] = 0.0;
    s.imm[0] = 10.0;
    assert!(
        find_collisions(&s, true, DT).is_empty(),
        "immunity on the planet side must suppress it too"
    );
}

/// Regression for the Earth-into-Sun bug: a newborn rubble fragment that is
/// overlapping a planet must merge immediately, not tunnel through the
/// softened core and return with an unphysical velocity.
#[test]
fn m_immune_rubble_overlapping_a_planet_is_merged() {
    let mut b = Bodies::with_capacity(3);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let a = au_in_gm();
    let v = (G * (M_SUN_ME + 1.0) / a).sqrt();
    let planet_idx = b.push(a, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    let planet_id = b.id[planet_idx];
    let r = b.contact_r(planet_idx);
    let frag = b.push(a + 0.5 * r, 0.0, 0.0, v - 5.0, 1e-4, BodyKind::Planet);
    b.origin[frag] = BodyOrigin::ImpactDebris;
    b.bulk_density[frag] = MANTLE_DENSITY_GCC;
    b.core_frac[frag] = DISK_IRON_FRAC;
    b.r[frag] = b.radius_now(frag);
    b.parent_cache = vec![None, Some(sun), Some(planet_idx)];
    b.imm[planet_idx] = 10.0;
    b.imm[frag] = 10.0;
    collision_pass(&mut b, DT, None);
    assert_eq!(
        b.len(),
        2,
        "the immune fragment must merge, not pass through"
    );
    let rem = b.index_of_id(planet_id).expect("the planet survives");
    assert!((b.m[rem] - 1.0001).abs() < 1e-9, "mass {}", b.m[rem]);
}

// ===========================================================================
// ab — fast (hot) collision path
// ===========================================================================
/// Two-hot-body case: `find_collisions_hot` falls through to its O(n²)
/// fallback (below `HOT_GRID_MIN`). Must agree with the full search.
#[test]
fn ab_hot_small_list_matches_full() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let r = b.contact_r(0);
    b.push(r - 0.001, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let hot = vec![0usize, 1usize];
    assert_eq!(find_collisions_hot(&b, &hot, false, DT), vec![(0, 1)]);
}

/// Thirty-hot-body case: crosses `HOT_GRID_MIN`, so the counting-sort
/// hash-grid branch of `find_collisions_hot` runs. Its output must match
/// `find_collisions` exactly — this is the ground-truth test for the
/// hot-path broad phase.
#[test]
fn ab_hot_grid_matches_full_path() {
    // 30 hot bodies on a 0.01 grid → exercises the grid branch.
    let mut b = Bodies::with_capacity(30);
    for k in 0..30 {
        b.push(k as f64 * 0.01, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    }
    const { assert!(30 >= HOT_GRID_MIN) };
    let hot: Vec<usize> = (0..30).collect();
    let mut full = find_collisions(&b, false, DT);
    let mut fast = find_collisions_hot(&b, &hot, false, DT);
    full.sort_unstable();
    fast.sort_unstable();
    assert_eq!(full, fast);
    assert!(!full.is_empty());
}

// ===========================================================================
// ab (extension) — hot-vs-cold complement
// ===========================================================================
/// A fast belt impactor must be caught even when the hot set is small and
/// the total body count is high. `collision_pass` used to gate hot-vs-cold
/// on `h·n ≤ 2 000 000` and skip the sweep entirely above that, so these
/// projectiles tunnelled straight through the cold belt: their *only* pair
/// was hot-vs-cold, and the gate dropped it. The belt below is sized so
/// `1e2 · 3.7e4 > 2e6` (which trips the old gate) while h² = 1e4 stays
/// below `HOT_FULL_SCAN_MIN`, so the dense-population full sweep does not
/// rescue the case. Every projectile must merge with the belt body on its
/// own column.
#[test]
fn ab_hot_vs_cold_resolves_belt_impactors_at_high_n() {
    let mut b = Bodies::with_capacity(40_000);
    // Cold belt: a 220 x 170 sheet of touching bodies at z = 0. Spacing 2.0
    // with contact radius 0.99 leaves neighbours 2e-2 apart — close, but
    // never overlapping, so the only possible pairs are the ones we place.
    for k in 0..220usize {
        for l in 0..170usize {
            let i = b.push(
                k as f64 * 2.0,
                l as f64 * 2.0,
                0.0,
                0.0,
                1e-4,
                BodyKind::Planet,
            );
            b.r[i] = 0.99;
        }
    }
    // A hundred projectiles, each parked 0.9 units above its own belt column.
    let mut hot = Vec::new();
    for k in 0..100usize {
        let i = b.push(k as f64 * 4.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
        b.z[i] = 0.9;
        b.r[i] = 0.5;
        hot.push(i);
    }
    let n = b.len();
    assert!(
        hot.len().saturating_mul(n) > 2_000_000,
        "must trip the old h·n gate"
    );
    assert!(
        hot.len().saturating_mul(hot.len()) <= HOT_FULL_SCAN_MIN,
        "must not be the dense-population fallback"
    );

    collision_pass(&mut b, DT, Some(&hot));

    assert_eq!(
        b.stats.merges, 100,
        "every projectile must merge with its belt body"
    );
    assert_eq!(
        b.stats.impacts, 0,
        "parked impactors merge, they don't hit-and-run"
    );
    assert_eq!(
        b.len(),
        n - 100,
        "one belt body per projectile is compacted away"
    );
}

/// The swept narrow phase must catch a fast projectile whose whole crossing
/// happens inside one sub-tick — neither endpoint is near the belt body, so
/// only the segment test sees the hit. This pins the anti-tunnelling reach
/// of the hot-vs-cold path specifically (the hot-hot swept case is covered
/// by the `n_swept_*` tests).
#[test]
fn ab_hot_vs_cold_swept_catches_fast_impactor() {
    let mut b = Bodies::with_capacity(300);
    // A small cold belt ringed around the target column; the projectile's
    // path misses every other body.
    for k in 0..15usize {
        for l in 0..15usize {
            let i = b.push(
                k as f64 * 2.0,
                l as f64 * 2.0,
                0.0,
                0.0,
                1e-4,
                BodyKind::Planet,
            );
            b.r[i] = 0.99;
        }
    }
    // Projectile: starts 20 units above the belt and ends 20 below it within
    // one sub-tick. Endpoints are far outside contact range.
    let target = 0usize; // belt body at (0, 0, 0)
    let p = b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.r[p] = 0.5;
    b._pz[p] = 20.0;
    b.z[p] = -20.0;
    // The swept segment is a real motion: the velocity must match it, or the
    // Hermite reconstruction sees an inconsistent position/velocity pair.
    b.vz[p] = -40.0 / DT;
    b._pvz[p] = b.vz[p];
    assert!(!pair_hit(&b, p, target, false), "no endpoint overlap");
    collision_pass(&mut b, DT, Some(&[p]));
    assert_eq!(
        b.stats.merges, 1,
        "swept hot-vs-cold must merge the crossing"
    );
}

/// Ground truth for the always-on hot-vs-cold complement: for a static
/// population (no `_p -> x` motion, so the swept and static tests agree),
/// the union of `find_collisions_hot` and `hot_vs_cold` must equal the full
/// sweep restricted to pairs that touch the hot set. Both sizes run so each
/// branch is exercised: the small one takes the brute-force full path, the
/// hot O(n²) loop and the hot-vs-cold x-scan; the large one takes the hash
/// grids in all three.
#[test]
fn ab_hot_vs_cold_matches_full_sweep() {
    for &(n, hot_n, r) in &[(40usize, 20usize, 0.09), (520, 120, 0.05)] {
        let mut b = Bodies::with_capacity(n);
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (s >> 33) as f64 / (1u64 << 31) as f64
        };
        for _ in 0..n {
            let i = b.push(
                (rnd() - 0.5) * 0.4,
                (rnd() - 0.5) * 0.4,
                0.0,
                0.0,
                1.0,
                BodyKind::Planet,
            );
            b.r[i] = r;
        }
        let hot: Vec<usize> = (0..hot_n).collect();

        // `hot` is the index prefix, so "touches the hot set" == `i < hot_n`.
        let mut expected: Vec<(usize, usize)> = find_collisions(&b, false, DT)
            .into_iter()
            .filter(|&(i, j)| i < hot_n || j < hot_n)
            .collect();
        expected.sort_unstable();
        expected.dedup();
        assert!(!expected.is_empty(), "n={n}: scenario must produce pairs");

        let mut got = find_collisions_hot(&b, &hot, false, DT);
        got.extend(hot_vs_cold(&b, &hot, &mut ColdScan::default()));
        got.sort_unstable();
        got.dedup();

        assert_eq!(
            got, expected,
            "n={n}: hot ∪ hot-cold must equal the full sweep"
        );
    }
}

// ===========================================================================
// ac — rubble bounce
// ===========================================================================
/// `rubble_bounce`'s guard is `if vn >= 0.0 { return; }`. In the *graze*
/// limit the perpendicular offset `d ≥ rr`, so `s = sqrt(rr² − d²) = 0`
/// and `vn = (d·hux − s·ux)/rr · dvx + ...` reduces to `vn = 0`, which
/// hits the guard. The test constructs this limit directly to exercise
/// the no-op path; the *firing* path is covered by `r_*` below.
#[test]
fn ac_rubble_bounce_noop_on_graze() {
    // `rubble_bounce` returns early when `vn >= 0`. In a head-on
    // configuration `vn = -s·v/rr` is always < 0 (s = sqrt(rr² - d²), v > 0),
    // so head-on always fires regardless of approach vs separation sign.
    // The guard only fires for a *graze*: perpendicular offset d >= rr,
    // which makes s = 0 -> vn = 0.
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 0.001, BodyKind::Planet);
    b.push(0.0, 0.0, 1.0, 0.0, 0.001, BodyKind::Planet);
    b.origin[0] = BodyOrigin::ImpactDebris;
    b.origin[1] = BodyOrigin::ImpactDebris;
    let rr = b.contact_r(0) + b.contact_r(1);
    // Move body 1 perpendicular to its velocity by more than rr.
    b.y[1] = rr + 0.001;
    let v0x = b.vx[1];
    let v0y = b.vy[1];
    let (px0, py0) = momentum(&b);
    rubble_bounce(&mut b, 0, 1, rr);
    assert_eq!(b.vx[1], v0x);
    assert_eq!(b.vy[1], v0y);
    assert_eq!(b.stats.bounces, 0);
    let (px1, py1) = momentum(&b);
    assert_eq!(px1, px0);
    assert_eq!(py1, py0);
}

// ===========================================================================
// ad — fragmentation & disruption
// ===========================================================================
/// Fragments must (a) sum exactly to the requested total, (b) all be
/// positive, and (c) have a heavy-tailed size distribution — the Pareto
/// exponent is the cumulative *mass* slope `FRAG_SLOPE/3 = 0.95 < 1` (the
/// constant itself is the cumulative *size* slope), so the mean per draw is
/// infinite and the variance must be measured across many draws rather than
/// relied on within one.
#[test]
fn ad_frag_masses_sum_and_skew() {
    let mut rng = XorShift::new(11);
    let md = 0.1;

    // Per-draw invariants hold for every n.
    for n in [2, 5, 20] {
        for _ in 0..50 {
            let ms = frag_masses(&mut rng, n, md);
            assert_eq!(ms.len(), n);
            let sum: f64 = ms.iter().sum();
            assert!((sum - md).abs() < 1e-9, "n={} sum {} vs {}", n, sum, md);
            assert!(ms.iter().all(|&m| m > 0.0), "n={} non-positive mass", n);
        }
    }

    // The Pareto tail (cumulative mass exponent beta = FRAG_SLOPE/3 = 0.95 < 1)
    // has infinite mean, so a *single* draw's CV is not reliable. Average it.
    for n in [5, 20] {
        let draws = 100;
        let mut cv_sum = 0.0;
        for _ in 0..draws {
            let ms = frag_masses(&mut rng, n, md);
            let mean = md / n as f64;
            let var: f64 = ms.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n as f64;
            cv_sum += var.sqrt() / mean;
        }
        let cv_mean = cv_sum / draws as f64;
        assert!(
            cv_mean > 0.20,
            "n={} mean CV over {} draws = {:.3} (should be heavy-tailed)",
            n,
            draws,
            cv_mean
        );
    }
}

/// Physical constants: 1 M⊕ must come out at Earth's bulk density, and
/// `rigidity` must interpolate 0 → 1 across the fluid/rigid Roche range.
#[test]
fn ad_density_and_rigidity() {
    let mut b = Bodies::with_capacity(1);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let d = density_gcc(&b, 0);
    assert!((d - 5.51).abs() < 0.5, "Earth density {}", d);
    assert!((rigidity(6.0) - 1.0).abs() < 1e-9);
    assert!((rigidity(1.0) - 0.0).abs() < 1e-9);
    let mid = (ROCHE_RHO_FLUID + ROCHE_RHO_RIGID) * 0.5;
    assert!((rigidity(mid) - 0.5).abs() < 1e-9);
}

/// Tidal disruption: a planet inside the Roche limit of a star must be
/// shredded into a small number of fragments, with momentum and angular
/// momentum conserved to round-off.
#[test]
fn ad_disrupt_fragment_count_and_conservation() {
    let mut b = Bodies::with_capacity(20);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let p = b.push(1.0, 0.0, 0.0, 0.0, 10.0, BodyKind::Planet);
    let before = b.len();
    let l0 = total_angular_momentum(&b);
    let (px0, py0) = momentum(&b);
    assert!(disrupt(&mut b, p, 0));
    // compact() removes the dead planet; new_len = before - 1 + n_frag.
    b.compact();
    let fragments = b.len() - before + 1;
    assert!((4..=12).contains(&fragments), "fragments {}", fragments);
    let (px1, py1) = momentum(&b);
    assert!((px1 - px0).abs() < 1e-8 * (1.0 + px0.abs()));
    assert!((py1 - py0).abs() < 1e-8 * (1.0 + py0.abs()));
    assert!((total_angular_momentum(&b) - l0).abs() < 1e-8 * (1.0 + l0.abs()));
}

// ===========================================================================
// af — silent merge
// ===========================================================================
/// `silent = true` must suppress the event-log entry while still performing
/// the physical merge and updating `stats.merges`. This path is used by
/// `collide` to fold the pair before spawning fragments, so any spurious side
/// effect here would double-count.
#[test]
fn af_silent_merge_does_not_log() {
    let mut b = pair(1.0, 0.1, 0.3, 0.5);
    let l0 = total_angular_momentum(&b);
    let (px0, py0) = momentum(&b);
    let m0 = mass(&b);
    let ev0 = b.events.len();
    merge_impl(&mut b, 0, 1, /*silent=*/ true);
    // merge_impl marks the victim dead but leaves compaction to the caller.
    assert!(b.dead.iter().any(|&d| d), "victim should be dead");
    b.compact();
    assert_eq!(b.len(), 1);
    assert_eq!(b.events.len(), ev0);
    assert_eq!(b.stats.merges, 1);
    assert!((mass(&b) - m0).abs() < 1e-12);
    let (px1, py1) = momentum(&b);
    assert!((px1 - px0).abs() < 1e-9);
    assert!((py1 - py0).abs() < 1e-9);
    assert!((total_angular_momentum(&b) - l0).abs() < 1e-9);
}

/// A post-MS star swallowing a planet keeps its evolutionary clock. The old
/// mass-weighted blend clamped the survivor to 0.99 of its **main-sequence**
/// lifetime, so an AGB Sun that engulfed a planet at 11.2 Gyr was rolled back
/// to ~9.9 Gyr and re-ran its whole post-MS phase.
#[test]
fn post_ms_star_swallowing_a_planet_keeps_its_age() {
    let mut b = Bodies::with_capacity(2);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.m_init[sun] = M_SUN_ME;
    b.age_gyr[sun] = 11.2;
    // The model's wind mass at 11.2 Gyr, with the evolved radius it implies.
    b.set_mass(sun, 0.68 * M_SUN_ME);
    let p = b.push(b.r[sun] * 0.5, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.m_init[p] = 1.0;
    let age = b.age_gyr[sun];
    merge_impl(&mut b, sun, p, /*silent=*/ true);
    assert_eq!(
        b.age_gyr[sun], age,
        "the star's evolutionary clock was reset by the engulfment"
    );
}

/// A merge with out-of-plane motion and tilted spins must conserve the full
/// angular-momentum vector, not only its z component.
#[test]
fn merge_conserves_vector_angular_momentum() {
    let mut b = Bodies::with_capacity(2);
    let i = b.push(1.0, 2.0, 0.3, -0.2, 1.0, BodyKind::Planet);
    b.z[i] = 0.4;
    b.vz[i] = 0.7;
    b.set_spin_vec(i, [0.2, -0.1, 0.5]);
    let j = b.push(2.0, 1.0, -0.1, 0.4, 2.0, BodyKind::Planet);
    b.z[j] = -0.3;
    b.vz[j] = -0.5;
    b.set_spin_vec(j, [-0.2, 0.3, -0.4]);

    let l0 = pair_l_vec(&b, i, j);
    let keep = merge(&mut b, i, j);
    let l1 = {
        let a = l_orb_vec(&b, keep);
        let s = b.spin_vec(keep);
        [a[0] + s[0], a[1] + s[1], a[2] + s[2]]
    };
    for k in 0..3 {
        assert!(
            (l1[k] - l0[k]).abs() < 1e-12 * (1.0 + l0[k].abs()),
            "L[{k}] {} -> {}",
            l0[k],
            l1[k]
        );
    }
}

/// The `[BD_M_MAX, STAR_M_MIN)` mass gap must be reached *without* mass
/// creation: two brown dwarfs whose sum lands in the gap must stay a
/// brown dwarf (below `STAR_M_MIN`) with total mass preserved. Guards
/// against an ignition rule that rounds up across the gap.
#[test]
fn merge_never_creates_mass_across_bd_star_gap() {
    // Just above BD_M_MAX (25 440 M⊕), below STAR_M_MIN (26 636 M⊕):
    // midpoint ≈ 26 037; use 13 018 per body.
    let m_each = 13_018.0;
    assert!(2.0 * m_each > BD_M_MAX);
    assert!(2.0 * m_each < STAR_M_MIN);
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, m_each, BodyKind::BrownDwarf);
    b.push(0.001, 0.0, 0.0, 0.0, m_each, BodyKind::BrownDwarf);
    let m0: f64 = b.m.iter().sum();
    collision_pass(&mut b, DT, None);
    assert_eq!(b.len(), 1);
    assert_eq!(b.kind[0], BodyKind::BrownDwarf, "still below STAR_M_MIN");
    assert!(
        (b.m[0] - m0).abs() < 1e-9 * m0,
        "mass created: {} -> {}",
        m0,
        b.m[0]
    );
}

// ===========================================================================
// n — swept (anti-tunnelling) collision detection
// ===========================================================================
/// A pair moving fast enough to cross within one `DT` has no overlap at
/// either endpoint. Only `sweep = true` can catch it — this is the exact
/// case that motivated the swept segment test in `pair_hit_rr`.
#[test]
fn n_swept_detects_tunnel() {
    let mut b = Bodies::with_capacity(2);
    let m = 1.0;
    // Start 1 unit apart, closing at ±500. With DT = 1/480 a step moves
    // each by ~1.04 units, so they cross. Sum of contact radii is ~0.0127,
    // so neither endpoint overlaps.
    b.push(-0.5, 0.0, 500.0, 0.0, m, BodyKind::Planet);
    b.push(0.5, 0.0, -500.0, 0.0, m, BodyKind::Planet);
    // _p = start of the step; x = end of the step.
    b._px[0] = -0.5;
    b._py[0] = 0.0;
    b._px[1] = 0.5;
    b._py[1] = 0.0;
    b.x[0] = -0.5 + 500.0 * DT;
    b.x[1] = 0.5 - 500.0 * DT;

    assert!(
        find_collisions(&b, false, DT).is_empty(),
        "non-swept must miss the crossing"
    );
    assert_eq!(
        find_collisions(&b, true, DT),
        vec![(0, 1)],
        "swept must catch it"
    );
}

/// A pair that starts overlapping and moves *apart* must not be flagged —
/// the swept test's `t ≤ 0` guard is what makes this work. Without it a
/// resolved pair could be re-resolved on the very next step.
#[test]
fn n_swept_ignores_separating_pair() {
    let mut b = Bodies::with_capacity(2);
    let m = 1.0;
    b.push(0.0, 0.0, -500.0, 0.0, m, BodyKind::Planet);
    b.push(0.005, 0.0, 500.0, 0.0, m, BodyKind::Planet);
    b._px[0] = 0.0;
    b._py[0] = 0.0;
    b._px[1] = 0.005;
    b._py[1] = 0.0;
    // After one step they're >1 unit apart.
    b.x[0] = -1.0;
    b.x[1] = 1.0;
    assert!(!pair_hit(&b, 0, 1, true), "separating pair must not hit");
}

/// A currently-overlapping pair must be reported regardless of `sweep` —
/// the sweep is an *additional* test, not a replacement for the static
/// overlap check.
#[test]
fn n_sweep_still_fires_on_current_overlap() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let r = b.contact_r(0);
    b.push(r * 0.5, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    assert!(pair_hit(&b, 0, 1, false));
    assert!(pair_hit(&b, 0, 1, true));
}

// ===========================================================================
// o — collision_pass early return
// ===========================================================================
/// `collision_pass` bails when fewer than two bodies exist. Guarded so a
/// regression that changed the condition (e.g. `<= 2`) would show up as
/// a panic in the hot loop of the simulation, not here.
#[test]
fn o_collision_pass_noop_on_empty_and_single() {
    let mut b = Bodies::with_capacity(1);
    collision_pass(&mut b, DT, None);
    assert_eq!(b.len(), 0);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    collision_pass(&mut b, DT, None);
    assert_eq!(b.len(), 1);
    assert_eq!(b.stats.impacts, 0);
    assert_eq!(b.stats.merges, 0);
}

// ===========================================================================
// p — collision_pass with the `hot` set
// ===========================================================================
/// End-to-end run through the `hot = Some(...)` path. Both bodies are
/// hot, so the branch calls `find_collisions_hot`; the hit-and-run must
/// still fire exactly once and leave two bodies alive.
#[test]
fn p_collision_pass_hot_path() {
    let mut b = pair(1.0, 0.5, 1.5, 0.9);
    shift(&mut b, 10.0, -4.0, 0.5, 0.3);
    let hot = [0usize, 1usize];
    collision_pass(&mut b, DT, Some(&hot));
    assert_eq!(b.stats.impacts, 1, "hot path must resolve the hit-and-run");
    assert_eq!(b.len(), 2);
}

// ===========================================================================
// q — rubble coalesce branch
// ===========================================================================
/// Rubble pairs with `ratio < RUBBLE_COALESCE_VRATIO` must merge rather
/// than bounce. This is the `if ratio < RUBBLE_COALESCE_VRATIO` branch
/// inside `collide`; at `v = 0` the velocity ratio is exactly 0, so the
/// branch is guaranteed to fire. Also verifies that `collide` routes
/// coalesce through `merge` and bumps `stats.coalesces`.
#[test]
fn q_rubble_coalesces_at_zero_vrel() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 0.001, BodyKind::Planet);
    let r = b.contact_r(0);
    b.push(r * 0.5, 0.0, 0.0, 0.0, 0.001, BodyKind::Planet);
    b.origin[0] = BodyOrigin::ImpactDebris;
    b.origin[1] = BodyOrigin::ImpactDebris;
    let (px0, py0) = momentum(&b);
    let l0 = total_angular_momentum(&b);
    collision_pass(&mut b, DT, None);
    assert_eq!(b.len(), 1, "rubble coalesces at zero vrel");
    assert_eq!(b.stats.coalesces, 1);
    assert_eq!(b.stats.merges, 1); // coalesce routes through merge
    let (px1, py1) = momentum(&b);
    assert!((px1 - px0).abs() < 1e-12);
    assert!((py1 - py0).abs() < 1e-12);
    assert!((total_angular_momentum(&b) - l0).abs() < 1e-12 * (1.0 + l0.abs()));
}

// ===========================================================================
// r — rubble bounce (firing path)
// ===========================================================================
/// The *firing* half of `rubble_bounce`'s guard (the no-op half is `ac_*`).
/// Geometry must be a genuine overlap: separation `< rr` so `d = 0` gives
/// `s = rr`, and the velocity must be *approaching* so `vn < 0`. Since
/// `rubble_bounce` is called directly (bypassing `collide`), we have to
/// arrange the overlap by hand rather than relying on detection.
#[test]
fn r_rubble_bounce_fires_and_conserves() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 0.001, BodyKind::Planet);
    // Separation 0.9·rr ⇒ overlapping; velocity along −x ⇒ approaching.
    // d = 0, so s = rr and vn = −|dvx| < 0 — the impulse branch runs.
    let r0 = b.contact_r(0);
    b.push(r0 * 0.9, 0.0, -1.0, 0.0, 0.001, BodyKind::Planet);
    b.origin[0] = BodyOrigin::ImpactDebris;
    b.origin[1] = BodyOrigin::ImpactDebris;
    let rr = b.contact_r(0) + b.contact_r(1);

    let (px0, py0) = momentum(&b);
    let l0 = total_angular_momentum(&b);
    let t0 = b.time;

    rubble_bounce(&mut b, 0, 1, rr);

    assert_eq!(b.stats.bounces, 1, "bounce must fire");
    let (px1, py1) = momentum(&b);
    assert!((px1 - px0).abs() < 1e-15, "px not conserved");
    assert!((py1 - py0).abs() < 1e-15, "py not conserved");
    let dl = (total_angular_momentum(&b) - l0).abs();
    assert!(
        dl < 1e-12 * (1.0 + l0.abs()),
        "L not conserved: dL = {}",
        dl
    );
    // Approach reverses after the impulse.
    let rvx = b.vx[1] - b.vx[0];
    assert!(rvx > 0.0, "relative velocity must reverse, got {}", rvx);
    // A rubble bounce re-arms after the short sub-grid immunity, not the old
    // 20-day planet-scale window.
    assert!((b.imm[0] - t0 - RUBBLE_BOUNCE_IMMUNITY).abs() < 1e-15);
    assert!((b.imm[1] - t0 - RUBBLE_BOUNCE_IMMUNITY).abs() < 1e-15);
}

// ===========================================================================
// s — slow head-on merge (the merge branch of collide)
// ===========================================================================
/// Head-on at 0.3× escape speed is well below `MERGE_VEL_RATIO`, so the
/// merge branch (`ratio < MERGE_VEL_RATIO · (1 − MERGE_B_WEIGHT·b²)`)
/// must fire — not hit-and-run and not fragmentation. This pins the
/// branch ordering inside `collide`.
#[test]
fn s_headon_slow_impact_merges() {
    // Well below escape speed, dead-on: must merge, not hit-and-run or
    // fragment.
    let mut b = pair(1.0, 0.5, 0.3, 0.0);
    collision_pass(&mut b, DT, None);
    assert_eq!(b.len(), 1, "slow head-on must merge");
    assert_eq!(b.stats.merges, 1);
    assert_eq!(b.stats.impacts, 0);
}

// ===========================================================================
// t — merge-driven state transitions
// ===========================================================================
/// Two white dwarfs whose combined mass crosses `WD_M_MAX` must collapse
/// to a neutron star (Type Ia-like channel). `merge_impl` also resets
/// mass to the NS floor, which the second assertion pins down.
#[test]
fn t_white_dwarf_collapses_to_neutron_star() {
    let m_each = WD_M_MAX * 0.55; // sum = 1.10 * WD_M_MAX > WD_M_MAX
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, m_each, BodyKind::WhiteDwarf);
    b.push(0.01, 0.0, 0.0, 0.0, m_each, BodyKind::WhiteDwarf);
    collision_pass(&mut b, DT, None);
    assert_eq!(b.len(), 1);
    assert_eq!(b.kind[0], BodyKind::NeutronStar);
    // Collapse resets mass to the NS floor per merge_impl.
    assert!((b.m[0] - NS_M_MIN * 1.07).abs() < 1e-9);
}

/// Two brown dwarfs whose combined mass crosses `STAR_M_MIN` must ignite
/// as a zero-age main-sequence star (fresh `m_init`, `age_gyr = 0`).
#[test]
fn t_brown_dwarf_ignites_to_star() {
    // Two half-of-(STAR_M_MIN + BD_M_MAX) bodies sum just above STAR_M_MIN,
    // so the merge crosses the H-burning threshold.
    let m_each = (STAR_M_MIN + BD_M_MAX) * 0.5;
    assert!(2.0 * m_each > STAR_M_MIN);
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, m_each, BodyKind::BrownDwarf);
    b.push(0.01, 0.0, 0.0, 0.0, m_each, BodyKind::BrownDwarf);
    collision_pass(&mut b, DT, None);
    assert_eq!(b.len(), 1);
    assert_eq!(b.kind[0], BodyKind::Star, "must ignite");
    // Ignited bodies become zero-age stars.
    assert_eq!(b.age_gyr[0], 0.0);
    assert!((b.m_init[0] - b.m[0]).abs() < 1e-9);
}

// ===========================================================================
// u — pick_survivor
// ===========================================================================
/// The parent rule keeps a lower-ranked body when the other is its satellite:
/// a DwarfPlanet survives a lighter Planet moon, and the cached parent must
/// give the same answer as the uncached scan.
#[test]
fn u_pick_survivor_uses_the_parent_cache() {
    let mut b = Bodies::with_capacity(3);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let pluto = b.push(1.0, 0.0, 0.0, 0.0, 0.002, BodyKind::DwarfPlanet);
    let moon = b.push(1.0001, 0.0, 0.0, 0.0, 1e-4, BodyKind::Planet);
    b.refresh_parent_cache();
    assert_eq!(
        b.parent_cache[moon],
        Some(pluto),
        "the fixture's moon is not parented to the dwarf planet"
    );
    assert_eq!(pick_survivor(&b, pluto, moon), (pluto, moon));
    assert_eq!(pick_survivor(&b, moon, pluto), (pluto, moon));
    // An unusable cache falls back to the uncached scan.
    b.parent_cache.clear();
    b.parent_cache_valid = false;
    assert_eq!(pick_survivor(&b, moon, pluto), (pluto, moon));
}

/// Different kind ranks: higher-ranked body survives, regardless of
/// argument order.
#[test]
fn u_pick_survivor_rank_and_mass() {
    // Different kind ranks: higher-ranked body survives, regardless of
    // argument order.
    let mut b = Bodies::with_capacity(3);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Star);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::BlackHole);
    assert_eq!(pick_survivor(&b, 0, 1), (1, 0));
    assert_eq!(pick_survivor(&b, 1, 0), (1, 0));
    assert_eq!(pick_survivor(&b, 0, 2), (2, 0));
    assert_eq!(pick_survivor(&b, 2, 1), (2, 1));

    // Same rank: heavier wins.
    let mut c = Bodies::with_capacity(2);
    c.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    c.push(0.0, 0.0, 0.0, 0.0, 2.0, BodyKind::Planet);
    assert_eq!(pick_survivor(&c, 0, 1), (1, 0));
    assert_eq!(pick_survivor(&c, 1, 0), (1, 0));

    // Tie goes to `i`.
    let mut d = Bodies::with_capacity(2);
    d.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    d.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    assert_eq!(pick_survivor(&d, 0, 1), (0, 1));
    assert_eq!(pick_survivor(&d, 1, 0), (1, 0));
}

/// The protolunar embryo is the disk's coalescence nucleus: it survives a merge
/// with a disk tracer even when the tracer is heavier (it is released in small
/// slices), and a real planet still absorbs it. Without the first rule the
/// assembled Moon loses its name and `MoonEmbryo` origin to the first tracer it
/// touches, and the scenario's completion pass can no longer find it.
#[test]
fn u_pick_survivor_protects_the_moon_nucleus() {
    let mut b = Bodies::with_capacity(3);
    // The embryo: a small Planet-class body tagged as the Moon nucleus.
    b.push(0.0, 0.0, 0.0, 0.0, 1e-5, BodyKind::Planet);
    b.origin[0] = BodyOrigin::MoonEmbryo;
    // A heavier disk tracer (a real one is ~1e-4 M⊕), and a planet-scale body.
    b.push(1.0, 0.0, 0.0, 0.0, 1e-4, BodyKind::Planet);
    b.origin[1] = BodyOrigin::ImpactDebris;
    b.push(2.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    assert!(
        b.m[1] > b.m[0],
        "the fixture needs a heavier tracer to exercise the rule"
    );
    assert_eq!(pick_survivor(&b, 0, 1), (0, 1));
    assert_eq!(pick_survivor(&b, 1, 0), (0, 1));
    // A planet-scale body still wins: a Moon that falls into Earth must not
    // survive.
    assert_eq!(pick_survivor(&b, 0, 2), (2, 0));
    assert_eq!(pick_survivor(&b, 2, 0), (2, 0));
    // The origin survives a merge with the tracer either way round.
    assert_eq!(
        combine_origin(BodyOrigin::MoonEmbryo, BodyOrigin::ImpactDebris),
        BodyOrigin::MoonEmbryo
    );
    assert_eq!(
        combine_origin(BodyOrigin::ImpactDebris, BodyOrigin::MoonEmbryo),
        BodyOrigin::MoonEmbryo
    );
}

/// A satellite never outranks its own primary, even though `kind` cannot tell
/// a moon from a planet.
///
/// This is what keeps Pluto from being "merged into" its 2 km moon Styx: the
/// moon's `BodyKind::Planet` outranks the dwarf planet's `DwarfPlanet` in the
/// kind ladder, so without the parent check the survivor would be the body
/// 10⁷ times lighter — and the fuzz test would lose Pluto.
#[test]
fn u_pick_survivor_satellite_never_outranks_its_primary() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(3);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let dwarf = b.push(39.0 * au, 0.0, 0.0, 0.0, 0.002, BodyKind::DwarfPlanet);
    // A moon is a `Planet` of negligible mass, well inside the Hill sphere.
    let moon = b.push(
        39.0 * au + 0.0003 * au,
        0.0,
        0.0,
        0.0,
        1e-10,
        BodyKind::Planet,
    );
    assert_eq!(find_parent(&b, moon), Some(dwarf), "moon has no parent");
    // Both argument orders keep the dwarf: mass and kind rank must not decide.
    assert_eq!(pick_survivor(&b, dwarf, moon), (dwarf, moon));
    assert_eq!(pick_survivor(&b, moon, dwarf), (dwarf, moon));
}

// ===========================================================================
// v — combine_origin
// ===========================================================================
/// `combine_origin` preserves the classification when both sides are the
/// same kind (so debris discs and belts survive gentle merging intact)
/// and promotes to `Spawned` when kinds are mixed.
#[test]
fn v_combine_origin() {
    use BodyOrigin::*;
    // Same origin class: preserved.
    assert_eq!(combine_origin(ImpactDebris, ImpactDebris), ImpactDebris);
    // Mixed with a regular body: promoted to regular.
    assert_eq!(combine_origin(ImpactDebris, Spawned), Spawned);
    assert_eq!(combine_origin(Spawned, ImpactDebris), Spawned);
    assert_eq!(combine_origin(Spawned, Spawned), Spawned);
}

// ===========================================================================
// w — interact_frac
// ===========================================================================
/// `interact_frac` has two branches: the polynomial (partial overlap) and
/// the `1.0` clamp (full engulfment). This test pins the endpoints, the
/// boundary between the two branches (`l = 2·rp`), and the monotonicity
/// the physics relies on (a more grazing impact must erode less).
#[test]
fn w_interact_frac_edges_and_monotone() {
    let rt = 1.0;
    let rp = 0.1;
    // Head-on: full engulfment.
    assert!((interact_frac(rt, rp, 0.0) - 1.0).abs() < 1e-12);
    // Grazing: zero overlap.
    assert_eq!(interact_frac(rt, rp, 1.0), 0.0);
    // Boundary case where l = 2·rp → exact 1.0.
    let bb_edge = 1.0 - 2.0 * rp / (rt + rp);
    assert!((interact_frac(rt, rp, bb_edge) - 1.0).abs() < 1e-12);

    // Monotone decreasing in bb.
    let mut prev = 1.0;
    for &bb in &[0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0] {
        let cur = interact_frac(rt, rp, bb);
        assert!(cur <= prev + 1e-15, "not monotone at bb={}", bb);
        prev = cur;
    }
}

// ===========================================================================
// x — post-collision contact state
// ===========================================================================
/// A resolved pair must not be left under a long immunity: the contact-time
/// resolution leaves it separating, so a later re-encounter is a real second
/// impact. (Newborn *fragments* still get `IMMUNITY_TIME`, which is tested
/// through `m_find_collisions_respects_immunity`.)
#[test]
fn x_hit_and_run_leaves_the_pair_separating() {
    let mut b = pair(1.0, 0.5, 1.5, 0.9);
    shift(&mut b, 10.0, -4.0, 0.5, 0.3);
    let t0 = b.time;
    collision_pass(&mut b, DT, None);
    assert_eq!(b.stats.impacts, 1);
    assert!(!pair_hit(&b, 0, 1, false), "the pair must be separating");
    assert!(b.imm[0] <= t0, "a resolved pair must not stay immune");
    assert!(b.imm[1] <= t0, "a resolved pair must not stay immune");
}

// ===========================================================================
// y — impact_offset edge cases
// ===========================================================================
/// `impact_offset` is the perpendicular distance from body `i` to the
/// relative-velocity line through body `j`. It has a `v ≤ 0 → 0.0`
/// degenerate guard (a stationary pair is treated as head-on) and is
/// used by every `bb`-based branch in `collide`. A sign or axis error
/// here would silently mis-route every impact.
#[test]
fn y_impact_offset_handles_degenerate_cases() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(1.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);

    // Zero relative velocity → defined as 0 (head-on).
    assert_eq!(impact_offset(&b, 0, 1), 0.0);

    // On-axis relative velocity, on-axis offset → 0.
    b.vx[1] = 1.0;
    assert!((impact_offset(&b, 0, 1) - 0.0).abs() < 1e-15);

    // Off-axis offset → the perpendicular distance, exactly.
    b.y[1] = 2.0;
    assert!((impact_offset(&b, 0, 1) - 2.0).abs() < 1e-15);
}

// ===========================================================================
// m (extension) — dead-body skip in find_collisions
// ===========================================================================
/// A body flagged `dead[]` must be excluded from broad-phase output on
/// either side. Dead bodies persist between a `merge` and the following
/// `compact`, so the detection pass has to skip them explicitly.
#[test]
fn m_find_collisions_skips_dead() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let r = b.contact_r(0);
    b.push(r * 0.5, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    assert_eq!(find_collisions(&b, false, DT), vec![(0, 1)]);
    b.dead[0] = true;
    assert!(find_collisions(&b, false, DT).is_empty());
    b.dead[0] = false;
    b.dead[1] = true;
    assert!(find_collisions(&b, false, DT).is_empty());
}

// ===========================================================================
// i / d — disruption energy and contact geometry
// ===========================================================================

/// A high-speed collision between two dwarf planets must use the impact
/// model. Before the routing fix every `DwarfPlanet` pair was an instant
/// perfect merger, so the most common small-body collisions could never
/// fragment or bounce.
#[test]
fn z_dwarf_planet_high_speed_impact_fragments() {
    let mut b = pair(0.01, 0.005, 5.0, 0.2);
    b.kind[0] = BodyKind::DwarfPlanet;
    b.kind[1] = BodyKind::DwarfPlanet;
    let m0 = mass(&b);
    let s0 = snapshot(&b);
    collision_pass(&mut b, DT, None);
    assert_eq!(
        b.stats.impacts, 1,
        "a fast dwarf-planet hit must reach the impact branch"
    );
    assert!(
        b.len() > 2,
        "the impact should produce fragments, got {} bodies",
        b.len()
    );
    assert!(
        b.stats.merges == 0,
        "routed impact must not be a mute merge"
    );
    assert_conserved(s0, &b);
    assert!(
        (mass(&b) - m0).abs() < 1e-12 * m0,
        "fragment masses must sum to the original mass"
    );
}

/// The live disruption law must add the strength regime for small bodies and
/// prefer stronger materials at the same size.
#[test]
fn z_strength_regime_and_material_ordering() {
    let mut b = Bodies::with_capacity(2);
    let target = b.push(0.0, 0.0, 0.0, 0.0, 1e-12, BodyKind::DwarfPlanet);
    let impactor = b.push(0.0, 0.0, 0.0, 0.0, 1e-13, BodyKind::DwarfPlanet);
    b.r[target] = 1e-5; // 10 km
    b.bulk_density[target] = 3.0;
    b.class[target] = BodyClass::S;
    let stony = q_star_d(&b, target, impactor);
    let gravity = q_star_rd(b.m[target], b.m[impactor] / b.m[target]);
    assert!(stony > gravity, "strength must add to the gravity term");

    b.class[target] = BodyClass::Icy;
    let icy = q_star_d(&b, target, impactor);
    assert!(
        stony > icy,
        "stony target must be stronger than icy: {stony} vs {icy}"
    );
}

/// The gravity-only reference must evaluate `Q* = C · 0.6 · GM/R` at Earth's
/// actual radius. The old `rho1_sim` mixed g/cm³ with simulation units, so it
/// evaluated `0.8πρGR²` at a 1 g/cm³ sphere of radius 1.77 R⊕ and understated
/// every `Q*_D` by that factor.
#[test]
fn i_q_star_rd_uses_the_earth_radius_reference() {
    let q = q_star_rd(1.0, 1.0);
    let expected = LS_C_STAR * 0.6 * G / R_EARTH_GM;
    assert!(
        (q / expected - 1.0).abs() < 1e-10,
        "q_star_rd(1,1) = {q}, expected {expected}"
    );
}

/// The core-fraction default is a compositional reservoir anchored on the
/// terrestrial planets; ice and gas have (almost) none.
#[test]
fn i_default_core_fraction_matches_the_terrestrial_anchors() {
    let earth = default_core_frac(BodyKind::Planet, BodyClass::Rocky, 1.0, EARTH_RHO_GCC);
    assert!((earth - 0.32).abs() < 0.01, "Earth core fraction {earth}");
    let mars = default_core_frac(BodyKind::Planet, BodyClass::Rocky, 0.107, 3.79);
    assert!((0.15..0.25).contains(&mars), "Mars core fraction {mars}");
    assert_eq!(
        default_core_frac(BodyKind::Planet, BodyClass::Icy, 0.05, 1.0),
        0.05
    );
    assert_eq!(
        default_core_frac(BodyKind::Planet, BodyClass::Rocky, 318.0, 1.33),
        0.0
    );
}

/// A merge must conserve the iron reservoir (mass-weighted core fraction).
#[test]
fn c_merge_conserves_the_iron_reservoir() {
    let mut b = pair(1.0, 0.1, 0.2, 0.0);
    let before = b.core_frac_of(0) * b.m[0] + b.core_frac_of(1) * b.m[1];
    collision_pass(&mut b, DT, None);
    assert_eq!(b.len(), 1);
    let after = b.core_frac[0] * b.m[0];
    assert!(
        (after - before).abs() < 1e-12,
        "iron changed across the merge: {before} -> {after}"
    );
}

/// A planet-scale giant impact must put mantle material into the disk: the
/// fragments carry the mantle density and almost no iron, while the cores stay
/// in the survivor.
#[test]
fn c_giant_impact_disk_is_mantle_material() {
    let mut b = pair(1.0, 0.107, 1.0, 0.6);
    let pre_core = b.core_frac_of(0) * b.m[0] + b.core_frac_of(1) * b.m[1];
    collision_pass(&mut b, DT, None);
    let fragments: Vec<usize> = (0..b.len())
        .filter(|&i| b.origin[i] == BodyOrigin::ImpactDebris)
        .collect();
    assert!(!fragments.is_empty(), "the giant impact made no ejecta");
    let disk_iron = b.core_frac[fragments[0]];
    assert!(
        (0.0..=0.06).contains(&disk_iron),
        "fragment iron {disk_iron} is outside the published disk range"
    );
    for &i in &fragments {
        assert!(
            (b.bulk_density[i] - MANTLE_DENSITY_GCC).abs() < 1e-9,
            "fragment density {} is not the mantle value",
            b.bulk_density[i]
        );
        assert!(
            (b.core_frac[i] - disk_iron).abs() < 1e-12,
            "fragment iron {} differs within one event",
            b.core_frac[i]
        );
    }
    let rem = (0..b.len())
        .find(|&i| b.origin[i] != BodyOrigin::ImpactDebris)
        .expect("no survivor");
    assert!(
        b.core_frac[rem] > 0.25,
        "the survivor lost its cores: {}",
        b.core_frac[rem]
    );
    let post_core = b.core_frac[rem] * b.m[rem]
        + fragments
            .iter()
            .map(|&i| b.core_frac[i] * b.m[i])
            .sum::<f64>();
    assert!(
        (post_core / pre_core - 1.0).abs() < 1e-9,
        "iron not conserved: {pre_core} -> {post_core}"
    );
}

/// A planet-scale giant impact's disk mass now comes from the published table:
/// the canonical (gamma ~ 0.1, b ~ 0.58, v ~ 1.0) point is a 1-2 lunar disk,
/// not the old single-point 2.5-lunar calibration.
#[test]
fn c_giant_impact_disk_mass_matches_the_published_range() {
    let mut b = pair(0.95, 0.1, 1.0, 0.58);
    collision_pass(&mut b, DT, None);
    assert!(
        (0.010..=0.025).contains(&b.stats.disk_mass),
        "disk {:.4} M⊕",
        b.stats.disk_mass
    );
    let rec = b.last_impact.expect("impact record");
    assert!((rec.m_disk - b.stats.disk_mass).abs() < 1e-12);
    assert!(
        rec.e_heat > 0.0 && rec.e_heat.is_finite(),
        "impact heat {}",
        rec.e_heat
    );
}

/// The giant-impact record carries the published disk L share and the measured
/// share is the same order of magnitude. The share is an output, not a
/// prescribed value: the builder's circular fragment launch sets it, and this
/// test is the calibration probe that compares the two.
#[test]
fn c_giant_impact_records_the_published_disk_l_share() {
    let mut b = pair(0.95, 0.1, 1.14, 0.56);
    collision_pass(&mut b, DT, None);
    let rec = b.last_impact.expect("impact record");
    let mag = |v: [f64; 3]| v[0].hypot(v[1]).hypot(v[2]);
    let frac = mag(rec.l_disk) / mag(rec.l_pair).max(1e-30);
    let target = rec
        .l_disk_frac_target
        .expect("canonical impact must be inside the published wedge");
    eprintln!("disk L share measured {frac:.3}, published target {target:.3}");
    assert!(
        (0.05..=0.95).contains(&target),
        "published target {target} outside the table range"
    );
    assert!(
        frac.is_finite() && frac > 0.05,
        "the disk carries no angular momentum: {frac}"
    );
    assert!(
        (frac - target).abs() < 0.5,
        "measured disk L share {frac} is not the same order as the target {target}"
    );
}

/// A resolved disk impact must heat the survivor and the ejecta and set a
/// finite gas lifetime; the temperature is the shock energy shared over the
/// colliding mass, not a constant.
#[test]
fn disk_impact_heats_the_survivor_and_sets_the_gas_lifetime() {
    let mut b = pair(0.95, 0.1, 1.2, 0.6);
    collision_pass(&mut b, DT, None);
    assert_eq!(b.stats.impacts, 1);
    let host = (0..b.len())
        .filter(|&i| !b.dead[i])
        .max_by(|&x, &y| b.m[x].total_cmp(&b.m[y]))
        .expect("a survivor");
    let t = b.temp_k[host];
    assert!(t > 300.0, "the survivor must be shock-heated, got {t} K");
    assert!(t < 20_000.0, "the temperature must stay bounded, got {t} K");
    assert!(
        b.disk_gas_until.is_finite() && b.disk_gas_until > b.time,
        "a resolved disk must have a finite gas lifetime"
    );
    let disk: Vec<usize> = (0..b.len())
        .filter(|&i| !b.dead[i] && b.origin[i] == BodyOrigin::ImpactDebris)
        .collect();
    assert!(!disk.is_empty(), "the impact must eject disk debris");
    for i in disk {
        assert!(
            (b.temp_k[i] - t).abs() <= 1e-9 * t.max(1.0),
            "disk fragment {} is {} K, survivor {t} K",
            b.temp_k[i],
            i
        );
    }
}

/// The gas lifetime grows with the disk mass and with the vapour fraction and
/// stays inside the physical 5-40 yr window.
#[test]
fn disk_gas_lifetime_scales_with_mass_and_temperature() {
    let small = disk_gas_years(0.005, 300.0);
    let large = disk_gas_years(0.02, 300.0);
    let hot = disk_gas_years(0.02, 3_500.0);
    assert!((5.0..=40.0).contains(&small));
    assert!(large > small, "{large} vs {small}");
    assert!(hot > large, "{hot} vs {large}");
    assert!((5.0..=40.0).contains(&disk_gas_years(1e-6, 300.0)));
    assert!((5.0..=40.0).contains(&disk_gas_years(10.0, 9_000.0)));
}

/// The post-shock temperature must stay capped even when the incoming `t0` is
/// already at (or a float step above) the 20 000 K ceiling. A plain
/// `clamp(t0, 20_000.0)` panicked here when the giant-instability scattering
/// scenario produced a 20 000.000000000007 K survivor.
#[test]
fn shock_temperature_is_capped_at_the_twenty_thousand_kelvin_ceiling() {
    assert_eq!(shock_temperature(1.0e30, 1.0, 20_000.0), 20_000.0);
    let above = 20_000.0 + f64::EPSILON * 20_000.0;
    let capped = shock_temperature(1.0e-30, 1.0, above);
    assert!(
        capped.is_finite() && capped <= 20_000.0,
        "t0 above the cap produced {capped}"
    );
    assert_eq!(shock_temperature(0.0, 1.0, 300.0), 300.0);
}

/// The disk radius sampler must follow the mass-weighted inverse CDF of
/// Σ ∝ r^-n: the median sits at the mass-median radius and the sampled mean is
/// the analytic inner-concentrated mean, not the flat mid-span.
#[test]
fn disk_profile_inverse_cdf_is_mass_weighted() {
    let (ri, ro, n) = (DISK_R_MIN, DISK_R_MAX, DISK_SIGMA_SLOPE);
    let mut rng = XorShift::new(0x5eed_5eed);
    let mut xs: Vec<f64> = (0..20_000)
        .map(|_| sample_disk_radius(&mut rng, ri, ro, n))
        .collect();
    assert!(xs.iter().all(|&x| x >= ri && x <= ro));
    xs.sort_by(f64::total_cmp);
    let median = xs[xs.len() / 2];
    let a = 2.0 - n;
    let expected = ((ri.powf(a) + ro.powf(a)) / 2.0).powf(1.0 / a);
    assert!(
        (median - expected).abs() < 0.05,
        "mass median {median} vs {expected}"
    );
    // Mass-weighted mean: ∫r^-0.5 dr / ∫r^-1.5 dr = 4.37 for n = 2.5 between
    // 3.2 and 6.0 R⊕ (the resolved live-disk range).
    let mean = xs.iter().sum::<f64>() / xs.len() as f64;
    assert!(
        (mean - 4.37).abs() < 0.1,
        "sampled mean {mean} should be the mass-weighted 4.37"
    );
    assert!(mean < 0.99 * 0.5 * (ri + ro));
}

/// The Hermite contact reconstruction must hit both endpoints exactly: at
/// `t = 0` it returns the `_p` state and its stored velocity, at `t = 1` the
/// sample state and the current velocity.
#[test]
fn ar_state_at_hermite_hits_both_ends() {
    let mut b = Bodies::with_capacity(1);
    let i = b.push(1.0, 2.0, 0.1, 0.2, 1.0, BodyKind::Planet);
    b._px[i] = 0.5;
    b._py[i] = 0.25;
    b._pz[i] = -0.125;
    b._pvx[i] = 0.3;
    b._pvy[i] = -0.4;
    b._pvz[i] = 0.2;
    b.vx[i] = 0.6;
    b.vy[i] = 0.1;
    b.vz[i] = -0.3;
    let (p0, v0) = state_at(&b, i, 0.0, false, DT);
    assert_eq!((p0[0], p0[1], p0[2]), (0.5, 0.25, -0.125));
    assert_eq!((v0[0], v0[1], v0[2]), (0.3, -0.4, 0.2));
    let (p1, v1) = state_at(&b, i, 1.0, false, DT);
    assert_eq!((p1[0], p1[1], p1[2]), (1.0, 2.0, 0.0));
    assert_eq!((v1[0], v1[1], v1[2]), (0.6, 0.1, -0.3));
}

/// The two-body contact solve must return the exact sphere crossing and
/// preserve the relative two-body invariants. A hyperbolic pass is advanced
/// one step with the small body immune (so no collision is resolved), then the
/// solver recovers the contact epoch inside that step.
#[test]
fn ar_two_body_contact_solution_is_consistent() {
    let mut b = Bodies::with_capacity(2);
    let big = b.push(0.0, 0.0, 0.0, 0.0, 0.95, BodyKind::Planet);
    let small = b.push(0.0, 0.0, 0.0, 0.0, 0.1, BodyKind::Planet);
    let rr = b.contact_r(big) + b.contact_r(small);
    let mtot = 0.95 + 0.1;
    let v = 1.1 * (2.0 * G * mtot / rr).sqrt();
    b.x[small] = -3.0 * rr;
    b.y[small] = 0.6 * rr;
    b._px[small] = b.x[small];
    b._py[small] = b.y[small];
    b.vx[small] = v;
    b._pvx[small] = v;
    b.imm[small] = 10.0;
    advance(&mut b, DT);
    let sample = (
        b.x[small] - b.x[big],
        b.y[small] - b.y[big],
        b.vx[small] - b.vx[big],
        b.vy[small] - b.vy[big],
    );
    let rs = sample.0.hypot(sample.1);
    assert!(rs > rr, "the sample must be past the contact: {rs} vs {rr}");
    let (t, pi, vi, pj, vj) =
        super::super::collisions::pair_contact_two_body(&b, big, small, rr, DT)
            .expect("the solver must recover the contact");
    assert!((0.0..1.0).contains(&t), "contact fraction {t}");
    let dx = pj[0] - pi[0];
    let dy = pj[1] - pi[1];
    let dz = pj[2] - pi[2];
    assert!(
        (dx.hypot(dy).hypot(dz) / rr - 1.0).abs() < 1e-9,
        "contact separation {}",
        dx.hypot(dy).hypot(dz)
    );
    // Relative angular momentum and specific energy are the two-body
    // invariants; both must match the sample's values.
    let l_contact = dx * (vj[1] - vi[1]) - dy * (vj[0] - vi[0]);
    let l_sample = sample.0 * sample.3 - sample.1 * sample.2;
    assert!(
        (l_contact - l_sample).abs() <= 1e-8 * (1.0 + l_sample.abs()),
        "L {l_sample} -> {l_contact}"
    );
    let mu = G * mtot;
    let e = |vx: f64, vy: f64, r: f64| 0.5 * (vx * vx + vy * vy) - mu / r;
    let e_contact = e(vj[0] - vi[0], vj[1] - vi[1], rr);
    let e_sample = e(sample.2, sample.3, rs);
    assert!(
        (e_contact - e_sample).abs() <= 1e-9 * (1.0 + e_sample.abs()),
        "energy {e_sample} -> {e_contact}"
    );
}

/// The impact record must expose the encounter geometry the published maps
/// use: the contact impact parameter and the asymptotic one, with `None` for
/// a bound (non-hyperbolic) encounter.
#[test]
fn a_impact_record_reports_contact_and_asymptotic_geometry() {
    let mut b = pair(1.0, 0.107, 1.2, 0.6);
    assert!(b.last_impact.is_none());
    collision_pass(&mut b, DT, None);
    let rec = b.last_impact.expect("no impact record");
    assert!(
        (rec.b_contact - 0.6).abs() < 2e-3,
        "b_contact {}",
        rec.b_contact
    );
    assert!(rec.v_inf > 0.0);
    let b_inf = rec.b_inf.expect("an unbound encounter must have b_inf");
    let expected = 0.6 * 1.2 / (1.2f64 * 1.2 - 1.0).sqrt();
    assert!(
        (b_inf / expected - 1.0).abs() < 2e-2,
        "b_inf {b_inf} vs {expected}"
    );
    assert!((rec.ratio - 1.2).abs() < 2e-3, "ratio {}", rec.ratio);
    assert!(rec.q > 0.0 && rec.q_star_big > 0.0 && rec.q_star_small > 0.0);
    assert!(rec.id_a != rec.id_b);

    // A slow, bound encounter has no asymptotic impact parameter.
    let mut h = pair(1.0, 0.107, 0.8, 0.3);
    collision_pass(&mut h, DT, None);
    let rec = h.last_impact.expect("no impact record for the slow merge");
    assert!(rec.b_inf.is_none(), "a bound encounter reported b_inf");
}

/// `Q*_RD` must be positive, scale as `m^(2/3)` (the target's surface gravity
/// times its radius), and be symmetric in the mass ratio: swapping impactor
/// and target cannot change the energy needed to disperse half the mass.
#[test]
fn i_q_star_rd_scales_with_mass_and_is_symmetric_in_gamma() {
    let small = q_star_rd(1.0, 1.0);
    assert!(small > 0.0 && small.is_finite());
    let big = q_star_rd(8.0, 1.0);
    assert!(
        (big / small - 4.0).abs() < 1e-9,
        "Q* must scale as m^(2/3): {big} / {small}"
    );
    let a = q_star_rd(10.0, 0.2);
    let c = q_star_rd(10.0, 5.0);
    assert!(
        (a / c - 1.0).abs() < 1e-12,
        "gamma -> 1/gamma must be a symmetry: {a} vs {c}"
    );
}

/// The contact normal is a unit vector whenever the closest approach is
/// inside the contact radius (the caller's precondition), for head-on,
/// grazing and oblique geometries. A fully degenerate pair has no defined
/// normal, but it must stay finite rather than producing NaN.
#[test]
fn d_contact_normal_is_unit_within_the_contact_radius() {
    for (dx, dy, dz, vx, vy, vz) in [
        (0.2, 0.0, 0.0, 1.0, 0.0, 0.0),
        (0.3, 0.0, 0.0, 0.0, 1.0, 0.0),
        (0.1, 0.2, -0.3, 0.3, -0.4, 0.5),
    ] {
        let n = contact_normal(dx, dy, dz, vx, vy, vz, 0.5);
        let len = (n.0 * n.0 + n.1 * n.1 + n.2 * n.2).sqrt();
        assert!(
            (len - 1.0).abs() < 1e-12,
            "normal {n:?} is not unit for d = ({dx}, {dy}, {dz})"
        );
    }
    let n = contact_normal(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    assert!(
        n.0.is_finite() && n.1.is_finite() && n.2.is_finite(),
        "degenerate pair produced {n:?}"
    );
}

// ===========================================================================
// am — contact-time resolution (fix 1)
// ===========================================================================
/// The entry root of the swept segment: a body crossing from `-3r` to `+3r`
/// enters the contact sphere `2r` at one sixth of the step, and an overlap at
/// the start is time zero.
#[test]
fn n_contact_time_finds_the_entry_root() {
    let mut b = Bodies::with_capacity(2);
    let a = b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let c = b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let r = b.contact_r(a);
    let rr = 2.0 * r;
    b._px[c] = -3.0 * r;
    b.x[c] = 3.0 * r;
    let t = contact_time(&b, a, c, rr);
    assert!((t - 1.0 / 6.0).abs() < 1e-12, "entry root {t}");
    b._px[c] = 0.5 * r;
    b.x[c] = 0.6 * r;
    assert_eq!(contact_time(&b, a, c, rr), 0.0, "already in contact");
}

/// A fast swept hit must resolve at the contact point, not at the end of the
/// step: the event carries the contact epoch.
#[test]
fn n_fast_pair_resolves_at_the_contact_point() {
    let mut b = Bodies::with_capacity(2);
    let a = b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let c = b.push(0.0, 0.0, 0.0, 0.0, 0.1, BodyKind::Planet);
    let rr = b.contact_r(a) + b.contact_r(c);
    let v_esc = (2.0 * G * 1.1 / rr).sqrt();
    // c approaches a at 0.2 v_esc; contact falls at the middle of the drift.
    let travel = 0.2 * v_esc * DT;
    let r0 = rr + 0.5 * travel;
    b._px[c] = r0;
    b.x[c] = r0 - travel;
    b.vx[c] = -0.2 * v_esc;
    b._pvx[c] = b.vx[c];
    let t = contact_time(&b, a, c, rr);
    assert!(
        (t - 0.5).abs() < 1e-9,
        "expected a mid-step contact, got {t}"
    );
    collision_pass_scratch(&mut b, DT, None, &mut ColdScan::default(), true);
    assert_eq!(b.stats.merges, 1, "the pair must merge");
    let event = b.events.back().expect("merge logs an event");
    // The contact-time COM: c is at exactly rr, a at the origin.
    let contact_com = 0.1 * rr / 1.1;
    let ex = event.x;
    assert!(
        (ex - contact_com).abs() < 1e-9 * rr.max(1.0),
        "event at {} but the contact COM is {contact_com}",
        ex
    );
}

/// A pair on a collision course is promoted by the step-size limiter before
/// contact, which is what makes `step_block`'s hot-only collision sweep safe.
#[test]
fn n_collision_limiter_promotes_before_contact() {
    let mut b = Bodies::with_capacity(2);
    let a = b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let c = b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let rr = b.contact_r(a) + b.contact_r(c);
    b.x[c] = rr;
    b.vx[c] = 1.0;
    b._px[c] = rr;
    compute_accel(&mut b);
    assert!(b.dtl[a] < DT, "dtl[a] = {}", b.dtl[a]);
    assert!(b.dtl[c] < DT, "dtl[c] = {}", b.dtl[c]);
}

/// Restitution falls with the normal impact speed.
#[test]
fn b_restitution_falls_with_speed() {
    let slow = restitution(-0.01, 1.0, 0.5);
    let mid = restitution(-0.35, 1.0, 0.5);
    let fast = restitution(-1.0, 1.0, 0.5);
    assert!(slow > mid && mid > fast && fast > 0.0);
}

/// The spin cap sheds the excess as two equatorial fragments while conserving
/// mass, momentum and angular momentum.
#[test]
fn i_spin_cap_sheds_excess_and_conserves() {
    let mut b = Bodies::with_capacity(2);
    let i = b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.bulk_density[i] = 5.5;
    b.r[i] = b.radius_now(i);
    let cap = breakup_spin(b.m[i], b.r[i], 5.5);
    b.set_spin_vec(i, [4.0 * cap, 0.0, 0.0]);
    let m0 = b.m[i];
    let l0 = [4.0 * cap, 0.0, 0.0];
    let mut spawns = Vec::new();
    cap_spin(&mut b, i, &mut spawns);
    assert_eq!(spawns.len(), 2, "the excess is shed as a pair");
    assert!(
        b.spin_mag(i) <= breakup_spin(b.m[i], b.r[i], 5.5) * (1.0 + 1e-12),
        "spin {} still exceeds breakup",
        b.spin_mag(i)
    );
    let mf: f64 = spawns.iter().map(|s| s.m).sum();
    assert!((m0 - b.m[i] - mf).abs() < 1e-15, "mass not conserved");
    let px: f64 = spawns.iter().map(|s| s.m * s.vx).sum();
    assert!(px.abs() < 1e-15, "linear momentum not conserved");
    let mut l_after = b.spin_vec(i);
    for s in &spawns {
        l_after[0] += s.m * (s.y * s.vz - s.z * s.vy);
        l_after[1] += s.m * (s.z * s.vx - s.x * s.vz);
        l_after[2] += s.m * (s.x * s.vy - s.y * s.vx);
    }
    for k in 0..3 {
        assert!(
            (l_after[k] - l0[k]).abs() < 1e-12 * (1.0 + l0[k].abs()),
            "L[{k}] {} -> {}",
            l0[k],
            l_after[k]
        );
    }
}

/// Fragments inherit the parent's bulk density, not the generic mass–radius
/// density that `Bodies::push` seeds.
#[test]
fn ad_fragment_density_inherits_the_parent() {
    let mut b = pair(1.0, 0.107, 1.5, 0.5);
    for k in 0..b.len() {
        b.class[k] = BodyClass::Icy;
        b.bulk_density[k] = 1.0;
        b.r[k] = b.radius_now(k);
    }
    collision_pass(&mut b, DT, None);
    let frags: Vec<usize> = (0..b.len())
        .filter(|&k| b.origin[k] == BodyOrigin::ImpactDebris)
        .collect();
    assert!(!frags.is_empty(), "the fixture must fragment");
    for k in frags {
        assert!(
            (b.bulk_density[k] - 1.0).abs() < 1e-9,
            "fragment {k} density {}",
            b.bulk_density[k]
        );
    }
}

/// A comparable-mass impact's fragments carry both parents' material: a rocky
/// target plus an icy impactor yields rocky and icy fragments, and each
/// fragment keeps the surface density of the parent it came from.
#[test]
fn ad_fragments_carry_both_parent_classes() {
    let mut b = pair(1.0, 0.107, 1.5, 0.5);
    b.class[0] = BodyClass::Rocky;
    b.bulk_density[0] = 5.5;
    b.r[0] = b.radius_now(0);
    b.class[1] = BodyClass::Icy;
    b.bulk_density[1] = 1.0;
    b.r[1] = b.radius_now(1);
    collision_pass(&mut b, DT, None);
    let classes: Vec<BodyClass> = (0..b.len())
        .filter(|&k| b.origin[k] == BodyOrigin::ImpactDebris)
        .map(|k| b.class[k])
        .collect();
    assert!(
        classes.contains(&BodyClass::Rocky),
        "the target's material is missing: {classes:?}"
    );
    assert!(
        classes.contains(&BodyClass::Icy),
        "the impactor's material is missing: {classes:?}"
    );
    for k in 0..b.len() {
        if b.origin[k] == BodyOrigin::ImpactDebris {
            let expected = if b.class[k] == BodyClass::Rocky {
                MANTLE_DENSITY_GCC
            } else {
                1.0
            };
            assert!(
                (b.bulk_density[k] - expected).abs() < 1e-9,
                "fragment {k} density {} != material {expected}",
                b.bulk_density[k]
            );
        }
    }
}

/// The accretion→erosion transition must be continuous: adjacent samples across
/// the old `MERGE_VEL_RATIO` boundary may not differ by more than a couple of
/// percent of the pair's mass.
#[test]
fn s_merge_boundary_is_continuous() {
    let mut prev = 0.0f64;
    let mtot = 1.0 + 0.107;
    for k in 0..25 {
        let ratio = 0.86 + 0.005 * k as f64;
        let mut b = pair(1.0, 0.107, ratio, 0.0);
        collision_pass(&mut b, DT, None);
        let ej = b.stats.ejected_mass;
        if k > 0 {
            assert!(
                (ej - prev).abs() < 0.02 * mtot,
                "ejected mass jumped {prev} -> {ej} at ratio {ratio}"
            );
        }
        prev = ej;
    }
}

/// Every collision in a broad matrix of masses, speeds and impact parameters
/// must conserve mass, momentum and the full angular-momentum vector.
#[test]
fn ak_collision_matrix_conserves() {
    for &(mb, ms) in &[(1.0, 0.0123), (1.0, 0.107), (1.0, 1.0), (10.0, 1.0)] {
        for &ratio in &[0.3, 0.7, 1.1, 1.8] {
            for &bb in &[0.0, 0.4, 0.7, 0.95] {
                let mut b = pair(mb, ms, ratio, bb);
                let m0: f64 = b.m.iter().take(b.len()).sum();
                let (px0, py0) = momentum(&b);
                let l0 = total_angular_momentum_vec(&b);
                collision_pass(&mut b, DT, None);
                // The branch label must agree with the disk mass: a resolved
                // disk is `Disk`; fragmentation without one is `Erode`, not a
                // second `Disk` (the old label hid erosive hits).
                let rec = b
                    .last_impact
                    .expect("a colliding matrix pair must record an impact");
                if rec.branch == ImpactBranch::Disk {
                    assert!(rec.m_disk > 0.0, "Disk branch with m_disk = {}", rec.m_disk);
                }
                if rec.m_disk == 0.0
                    && !matches!(rec.branch, ImpactBranch::Merge | ImpactBranch::HitAndRun)
                {
                    assert_eq!(
                        rec.branch,
                        ImpactBranch::Erode,
                        "fragmentation without a disk is not labelled Erode"
                    );
                }
                let m1: f64 = b.m.iter().take(b.len()).sum();
                let (px1, py1) = momentum(&b);
                let l1 = total_angular_momentum_vec(&b);
                assert!((m1 - m0).abs() <= 1e-10 * m0, "mass {m0}->{m1}");
                assert!((px1 - px0).abs() <= 1e-9 * (1.0 + px0.abs()), "px");
                assert!((py1 - py0).abs() <= 1e-9 * (1.0 + py0.abs()), "py");
                for k in 0..3 {
                    assert!(
                        (l1[k] - l0[k]).abs() <= 1e-8 * (1.0 + l0[k].abs()),
                        "L[{k}] {} -> {}",
                        l0[k],
                        l1[k]
                    );
                }
            }
        }
    }
}

/// Deterministic fingerprint of the impact-outcome matrix. The value changes
/// only when the model changes; the diff is the audit trail for a calibration.
#[test]
fn z_collision_matrix_fingerprint() {
    let mut h: u64 = 1469598103934665603;
    let mut mix = |v: f64| {
        h = (h ^ v.to_bits()).wrapping_mul(1099511628211);
    };
    for &(mb, ms) in &[(1.0, 0.0123), (1.0, 0.107), (1.0, 1.0), (10.0, 1.0)] {
        for &ratio in &[0.3, 0.7, 1.1, 1.8] {
            for &bb in &[0.0, 0.4, 0.7, 0.95] {
                let mut b = pair(mb, ms, ratio, bb);
                collision_pass(&mut b, DT, None);
                for v in [
                    mb,
                    ms,
                    ratio,
                    bb,
                    b.len() as f64,
                    b.stats.merges as f64,
                    b.stats.impacts as f64,
                    b.stats.hit_runs as f64,
                    b.stats.bounces as f64,
                    b.stats.ejected_mass,
                    b.stats.disk_mass,
                    b.m[0],
                    b.spin_mag(0),
                ] {
                    mix(v);
                }
            }
        }
    }
    println!("collision matrix hash = {h:016x}");
    assert_eq!(
        h, 0x4009_8aa2_5410_0536,
        "the impact-outcome matrix changed; re-run examples/collision_matrix, \
         review the diff, and update this pin with the new model"
    );
}

/// A Galilean boost must not change the relative outcome.
#[test]
fn z_collision_outcomes_are_galilean_invariant() {
    let mut base = pair(1.0, 0.107, 1.1, 0.5);
    collision_pass(&mut base, DT, None);
    let mut boosted = pair(1.0, 0.107, 1.1, 0.5);
    shift(&mut boosted, 30.0, -12.0, 2.5, -1.5);
    collision_pass(&mut boosted, DT, None);
    assert_eq!(base.len(), boosted.len());
    assert_eq!(base.stats.merges, boosted.stats.merges);
    assert_eq!(base.stats.impacts, boosted.stats.impacts);
    assert_eq!(base.stats.hit_runs, boosted.stats.hit_runs);
    for k in 0..=1 {
        assert!(
            (base.m[k] - boosted.m[k]).abs() < 1e-12,
            "mass[{k}] {} vs {}",
            base.m[k],
            boosted.m[k]
        );
    }
}

/// For a head-on impact (no disk), the ejected mass must be non-decreasing in
/// the impact energy: a higher approach speed cannot accrete more material.
#[test]
fn z_collision_ejecta_is_monotone_in_impact_energy() {
    let mut prev = -1.0;
    for k in 0..20 {
        let ratio = 0.2 + 0.1 * k as f64;
        let mut b = pair(1.0, 0.107, ratio, 0.0);
        collision_pass(&mut b, DT, None);
        let ej = b.stats.ejected_mass;
        assert!(
            ej >= prev - 1e-12,
            "ejected mass fell at ratio {ratio}: {prev} -> {ej}"
        );
        prev = ej;
    }
}

/// At the `MAX_BODIES` cap the survivor must still be clamped to breakup, but
/// no pair may be appended: the hard body cap wins over shedding. The budget
/// is exercised directly so the test does not materialise 256 000 bodies.
#[test]
fn i_spin_cap_respects_the_body_budget() {
    let mut b = Bodies::with_capacity(2);
    let i = b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.bulk_density[i] = 5.5;
    b.r[i] = b.radius_now(i);
    let cap = breakup_spin(b.m[i], b.r[i], 5.5);
    let m0 = b.m[i];
    let mut spawns = Vec::new();
    b.set_spin_vec(i, [4.0 * cap, 0.0, 0.0]);
    shed_excess_spin(&mut b, i, &mut spawns, 0);
    assert!(spawns.is_empty(), "no free slots: the pair must not spawn");
    assert!(
        b.spin_mag(i) <= cap * (1.0 + 1e-12),
        "the spin must still be clamped at the cap"
    );
    assert_eq!(b.m[i], m0, "no shedding means no mass change");
    // The same state with two slots free sheds the pair.
    b.set_spin_vec(i, [4.0 * cap, 0.0, 0.0]);
    shed_excess_spin(&mut b, i, &mut spawns, 2);
    assert_eq!(spawns.len(), 2);
    assert!(
        b.spin_mag(i) <= breakup_spin(b.m[i], b.r[i], 5.5) * (1.0 + 1e-12),
        "the survivor must stay at or below breakup"
    );
}

/// `interact_frac` normalises by the *smaller* sphere whatever the radius
/// order: a head-on impact is a full overlap even when the impactor is larger
/// than the target (an icy body can be bigger than a denser one).
#[test]
fn v_interact_frac_handles_a_larger_impactor() {
    assert_eq!(interact_frac(1.0, 2.0, 0.0), 1.0);
    assert_eq!(interact_frac(2.0, 1.0, 0.0), 1.0);
    assert_eq!(interact_frac(1.0, 2.0, 1.0), 0.0);
    let a = interact_frac(1.0, 2.0, 0.5);
    let c = interact_frac(2.0, 1.0, 0.5);
    assert!((a - c).abs() < 1e-15, "{a} vs {c}");
}

/// Reusing the collision pass's scratch buffers must not change a single bit
/// of the outcome.
#[test]
fn m_collision_scratch_reuse_is_bit_identical() {
    let mut reused = pair(1.0, 0.107, 1.5, 0.5);
    let mut scratch = ColdScan::default();
    collision_pass_scratch(&mut reused, DT, None, &mut scratch, false);
    let mut fresh = pair(1.0, 0.107, 1.5, 0.5);
    collision_pass_scratch(&mut fresh, DT, None, &mut ColdScan::default(), false);
    assert_eq!(reused.len(), fresh.len());
    for i in 0..reused.len() {
        for (a, c, name) in [
            (reused.x[i], fresh.x[i], "x"),
            (reused.y[i], fresh.y[i], "y"),
            (reused.z[i], fresh.z[i], "z"),
            (reused.vx[i], fresh.vx[i], "vx"),
            (reused.vy[i], fresh.vy[i], "vy"),
            (reused.vz[i], fresh.vz[i], "vz"),
            (reused.m[i], fresh.m[i], "m"),
            (reused.spin[i], fresh.spin[i], "spin"),
        ] {
            assert_eq!(a.to_bits(), c.to_bits(), "body {i} {name}");
        }
        assert_eq!(reused.id[i], fresh.id[i], "body {i} id");
        assert_eq!(reused.origin[i], fresh.origin[i], "body {i} origin");
    }
    assert_eq!(reused.stats.merges, fresh.stats.merges);
    assert_eq!(reused.stats.impacts, fresh.stats.impacts);
}

/// The block stepper hoists the cold spatial index out of its sub-tick loop:
/// it is built once and then queried with a drift margin. The cached sweep
/// must return exactly the pair set a freshly built index returns — a missing
/// pair is a tunnelling collision that the exact test never gets to veto.
///
/// Cold bodies are drifted through a row of hot ones, so the hits only appear
/// after the cold index's cells have gone stale; the test covers both the
/// sorted-x scan and the hash grid, and straddles the margin-triggered
/// rebuild.
#[test]
fn m_cached_cold_index_matches_a_fresh_build() {
    for &(n_hot, n_cold) in &[(3usize, 30usize), (60usize, 900usize)] {
        let mut b = Bodies::with_capacity(n_hot + n_cold);
        for k in 0..n_hot + n_cold {
            b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
            b.r[k] = 0.5;
        }
        let hot: Vec<usize> = (0..n_hot).collect();
        for (k, &i) in hot.iter().enumerate() {
            b.x[i] = 4.0 * k as f64;
        }
        for k in 0..n_cold {
            let i = n_hot + k;
            b.x[i] = 10.0 + 0.37 * k as f64;
            b.y[i] = 0.25 * (k as f64 * 0.7).sin();
            b.vx[i] = -0.25;
        }

        let mut cached = ColdScan::default();
        let mut fresh = ColdScan::default();
        let mut got = Vec::new();
        let mut want = Vec::new();
        for tick in 0..40 {
            for i in 0..b.len() {
                b._px[i] = b.x[i];
                b._py[i] = b.y[i];
                b._pz[i] = b.z[i];
                b._pvx[i] = b.vx[i];
                b._pvy[i] = b.vy[i];
                b._pvz[i] = b.vz[i];
                b.x[i] += b.vx[i];
                b.y[i] += b.vy[i];
                b.z[i] += b.vz[i];
            }
            b.time += 1.0;

            got.clear();
            hot_vs_cold_into(&b, &hot, &mut cached, &mut got);
            // The reference is a rebuild every sub-tick, i.e. the old path.
            invalidate_cold_index(&mut fresh);
            want.clear();
            hot_vs_cold_into(&b, &hot, &mut fresh, &mut want);

            got.sort_unstable();
            want.sort_unstable();
            assert_eq!(got, want, "tick {tick}, {n_hot} hot x {n_cold} cold");
        }
    }
}

// ===========================================================================
// slot accounting and material bookkeeping
// ===========================================================================

/// `room` must count live bodies, not vector slots: a body merged earlier in
/// the same pass is still in the arrays until `compact`, and counting it would
/// under-report the free slots by exactly the number already killed.
#[test]
fn room_counts_live_bodies_only() {
    let mut b = Bodies::with_capacity(10);
    for k in 0..10 {
        b.push(k as f64, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    }
    assert_eq!(room_with_cap(&b, 0, 10), 0);
    b.dead[3] = true;
    assert_eq!(
        room_with_cap(&b, 0, 10),
        1,
        "a dead body still occupied a slot"
    );
    assert_eq!(room_with_cap(&b, 1, 10), 0, "pending spawns are counted");
    b.dead[7] = true;
    assert_eq!(room_with_cap(&b, 0, 10), 2);
    // A scene far from the cap takes the O(1) path: it may under-report by the
    // dead count (conservative), so 90 is the expected value, not 92.
    assert_eq!(room_with_cap(&b, 0, 100), 90);
}

/// The block stepper must never read the velocity snapshot `_pv`.
///
/// `_pv` exists only for `state_at`'s cubic-Hermite branch (`chord = false`,
/// which only the Yoshida path uses). The block stepper passes `chord = true`
/// and does not refresh `_pv` at all, because those three column writes per
/// sub-tick are pure overhead.
///
/// This test poisons every `_pv` cell with NaN and drives a resolved contact
/// through the block stepper. The Hermite weights multiply `_pv` even at
/// `t = 0` (`0 * NaN` is NaN), so if the chord flag ever flipped the
/// reconstructed positions would go NaN. The control run carries finite `_pv`
/// and must stay bit-identical.
#[test]
fn m_block_path_never_reads_the_velocity_snapshot() {
    fn scene() -> Bodies {
        let mut b = Bodies::with_capacity(2);
        // Overlapping and approaching at the sample: `pair_contact_two_body`
        // declines at f(0) < 0 and the pass falls back to `state_at`.
        b.push(-0.4, 0.0, 1.0, 0.0, 1.0, BodyKind::Planet);
        b.push(0.4, 0.0, -1.0, 0.0, 1.0, BodyKind::Planet);
        for k in 0..2 {
            b.r[k] = 0.5;
        }
        b
    }
    // A hot body (rung > 0) makes `hot` non-empty, so the collision pass runs
    // inside the sub-tick loop rather than being skipped.
    fn run(b: &mut Bodies) {
        b.rung[0] = 1;
        let mut job = BlockJob::begin(b, DT, 1);
        while !job.run(b, || true) {}
    }

    let mut control = scene();
    for k in 0..2 {
        control._pvx[k] = control.vx[k];
        control._pvy[k] = control.vy[k];
        control._pvz[k] = control.vz[k];
    }
    run(&mut control);

    let mut poisoned = scene();
    for v in [&mut poisoned._pvx, &mut poisoned._pvy, &mut poisoned._pvz] {
        v.iter_mut().for_each(|p| *p = f64::NAN);
    }
    run(&mut poisoned);

    assert_eq!(
        control.len(),
        poisoned.len(),
        "the poisoned snapshot changed the body set"
    );
    for i in 0..control.len() {
        for (a, c, name) in [
            (control.x[i], poisoned.x[i], "x"),
            (control.y[i], poisoned.y[i], "y"),
            (control.z[i], poisoned.z[i], "z"),
            (control.vx[i], poisoned.vx[i], "vx"),
            (control.vy[i], poisoned.vy[i], "vy"),
            (control.vz[i], poisoned.vz[i], "vz"),
            (control.m[i], poisoned.m[i], "m"),
            (control.spin[i], poisoned.spin[i], "spin"),
        ] {
            assert_eq!(
                a.to_bits(),
                c.to_bits(),
                "body {i} {name}: the block stepper read the stale _pv snapshot"
            );
        }
    }
}

/// A hit-and-run strips the impactor's *surface* material. For an icy body
/// that surface is its own bulk (1 g/cc), not a fixed 3.34 g/cc mantle:
/// subtracting mantle density from ice drove the remnant's density negative,
/// clamped it to 1e-6 g/cc and inflated a 0.25 M⊕ remnant to ~0.7 Gm
/// (~110 planet radii).
#[test]
fn hit_and_run_icy_remnant_keeps_its_density() {
    let mut b = pair(1.0, 0.5, 1.5, 0.9);
    b.class[1] = BodyClass::Icy;
    b.bulk_density[1] = 1.0;
    b.r[1] = radius_from_density(b.m[1], 1.0);
    // Re-place the pair at the same impact geometry for the new contact radius.
    let rr = b.contact_r(0) + b.contact_r(1);
    let d = 0.9 * rr;
    let s = (rr * rr - d * d).sqrt();
    b.x[1] = -s * 0.999;
    b.y[1] = d * 0.999;
    b._px[1] = b.x[1];
    b._py[1] = b.y[1];
    let v_esc = (2.0 * G * (b.m[0] + b.m[1]) / rr).sqrt();
    b.vx[1] = 1.5 * v_esc;
    b._pvx[1] = b.vx[1];
    let rho0 = b.bulk_density[1];
    collision_pass(&mut b, DT, None);
    assert_eq!(
        b.stats.hit_runs, 1,
        "the fixture must resolve as a hit-and-run"
    );
    let rho = b.bulk_density[1];
    assert!(
        (rho - rho0).abs() < 1e-9,
        "icy remnant density {rho0} -> {rho}: the strip used mantle material"
    );
    assert!(
        b.r[1] < 0.01,
        "icy remnant radius {} inflated by an unphysical density",
        b.r[1]
    );
}

/// The disk is sized by the impact and the slot budget, never by the total
/// population. The old `b.len() <= DISK_MAX_N` (1500) gate silently turned the
/// same Moon-forming impact into an erosion-only hit once the scene held 1501
/// unrelated bodies.
#[test]
fn giant_impact_forms_a_disk_above_the_old_body_gate() {
    let mut b = pair(1.0, 0.107, 0.9, 0.7);
    // 1600 distant bodies: enough to cross the old 1500-body gate without
    // touching the colliding pair.
    for k in 0..1600 {
        b.push(1.0e4 + k as f64, 0.0, 0.0, 0.0, 1e-9, BodyKind::DwarfPlanet);
    }
    let n0 = b.len();
    collision_pass(&mut b, DT, None);
    assert!(
        b.stats.disk_mass > 0.0,
        "the giant impact produced no disk in a >1500-body scene"
    );
    assert!(b.len() > n0, "no resolved disk fragments were spawned");
    let rec = b.last_impact.expect("the impact must be recorded");
    assert!(
        rec.branch == ImpactBranch::Disk,
        "branch {:?} instead of Disk",
        rec.branch
    );
}
// ===========================================================================
// z — realism fixes from the review
// ===========================================================================
/// The resolved disk is a part of the ejected mass, never more. When the
/// ejecta cap binds, `m_disk` must be scaled down with the rest; otherwise the
/// record, `stats.disk_mass` and the gas lifetime describe a disk the event
/// did not make.
#[test]
fn c_disk_mass_never_exceeds_the_ejected_mass() {
    for &(mb, ms) in &[(0.95, 0.1), (1.0, 0.3), (0.5, 0.5)] {
        for &ratio in &[0.6, 1.0, 1.3, 1.8] {
            for &bb in &[0.2, 0.5, 0.7, 0.9] {
                let mut b = pair(mb, ms, ratio, bb);
                collision_pass(&mut b, DT, None);
                if let Some(r) = b.last_impact {
                    assert!(
                        r.m_disk <= r.m_ejected + 1e-12,
                        "disk {} > ejected {} at ({mb}, {ms}, {ratio}, {bb})",
                        r.m_disk,
                        r.m_ejected
                    );
                    assert!(
                        (b.stats.disk_mass - r.m_disk).abs() < 1e-12,
                        "stats.disk_mass {} vs record {}",
                        b.stats.disk_mass,
                        r.m_disk
                    );
                }
            }
        }
    }
}

/// The hit-and-run branch must apply the published restitution (0.3-0.5), not
/// the low-speed `restitution()` damping: at the branch's 1.2+ v_esc the
/// latter collapses to ~0.1 and leaves the pair barely separating. Called
/// directly with the mass transfer disabled, so the normal bounce is exact.
#[test]
fn c_hit_and_run_leaves_the_published_restitution() {
    let mut b = Bodies::with_capacity(2);
    let big = b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let small = b.push(0.0, 0.0, 0.0, 0.0, 0.5, BodyKind::Planet);
    let rr = b.contact_r(big) + b.contact_r(small);
    let v_esc = (2.0 * G * 1.5 / rr).sqrt();
    b.x[small] = rr * 0.999;
    b.vx[small] = -0.6 * v_esc;
    let vn0 = b.vx[small] - b.vx[big];
    let mut spawns = Vec::new();
    hit_and_run(
        &mut b,
        big,
        small,
        rr,
        0.9,
        0.6,
        0.0,
        0.45,
        3.34,
        &mut spawns,
    );
    let vn1 = b.vx[small] - b.vx[big];
    // `vn1 = -e * vn0` for the normal bounce.
    let e = vn1 / (-vn0);
    assert!(
        (e - 0.45).abs() < 1e-12,
        "hit-and-run restitution {e}, expected the calibrated 0.45"
    );
}

/// Every resolved fragment is `BodyKind::Planet` regardless of size, so the
/// kind ladder alone let a pebble keep the identity of a dwarf planet. The
/// more massive body must survive a planet-class merge.
#[test]
fn c_survivor_keeps_the_more_massive_planet_class_body() {
    let mut b = Bodies::with_capacity(2);
    let big = b.push(0.0, 0.0, 0.0, 0.0, 1e-3, BodyKind::DwarfPlanet);
    let small = b.push(3e-4, 0.0, 0.0, 0.0, 1e-6, BodyKind::Planet);
    b.origin[big] = BodyOrigin::AsteroidBelt;
    b.origin[small] = BodyOrigin::ImpactDebris;
    let big_id = b.id[big];
    collision_pass(&mut b, DT, None);
    assert_eq!(b.len(), 1, "the pair must merge");
    assert_eq!(b.id[0], big_id, "the dwarf planet lost its identity");
    assert_eq!(b.kind[0], BodyKind::DwarfPlanet);
}

/// A canonical giant impact starts most of its disk inside the fluid Roche
/// limit (Salmon & Canup 2012 use 50–83 %), as a uniform disk out to that
/// limit, and the split is the one that gives the whole disk its published
/// angular-momentum share. The disk's L comes out of the survivor's spin, so
/// mass, momentum and angular momentum are all conserved.
#[test]
fn c_giant_impact_seeds_the_roche_interior_disk() {
    let mut b = pair(0.95, 0.1, 1.14, 0.56);
    let m0: f64 = (0..b.len()).map(|k| b.m[k]).sum();
    let l0 = total_angular_momentum_vec(&b);
    collision_pass(&mut b, DT, None);
    let rec = b.last_impact.expect("impact record");
    let d = b.inner_disk.expect("the impact made no inner disk");
    assert_eq!(d.host, b.id[0]);
    // The renderer draws the disk forming from the impact site, so the
    // impact records when and where it struck.
    let birth = b
        .inner_disk_birth
        .expect("no birth record for the new disk");
    assert!(
        birth.time <= b.time && birth.time >= b.time - DT,
        "birth at {}",
        birth.time
    );
    let site = birth.site[0].hypot(birth.site[1]).hypot(birth.site[2]);
    assert!(
        site > 0.5 * b.r[0] && site < 3.0 * b.r[0],
        "site {site} vs radius {}",
        b.r[0]
    );
    let frac = d.mass / rec.m_disk;
    assert!(
        (0.5..=0.9).contains(&frac),
        "{frac:.3} of the disk starts inside the Roche limit"
    );
    // Uniform disk to the fluid Roche limit: normalised specific L 1.4-1.5.
    let mag = |v: [f64; 3]| v[0].hypot(v[1]).hypot(v[2]);
    let unit = (G * (b.m[0] - d.mass) * b.r[0]).sqrt();
    let j = mag(d.l) / d.mass / unit;
    assert!((1.35..1.55).contains(&j), "inner disk j {j:.3}");
    // Inner disk plus the resolved disk (Σ ∝ r^-2.5 on 3.2-6 planet radii,
    // mean √s ≈ 2.08) carry the published share of the pair L.
    let resolved = (rec.m_disk - d.mass) * 2.08 * unit;
    let share = (mag(d.l) + resolved) / mag(rec.l_pair);
    let target = rec
        .l_disk_frac_target
        .expect("canonical point is in the wedge");
    assert!(
        (share - target).abs() < 0.03,
        "disk L share {share:.3} against the published {target:.3}"
    );
    let m1: f64 = (0..b.len()).filter(|&k| !b.dead[k]).map(|k| b.m[k]).sum();
    assert!((m1 - m0).abs() <= 1e-12 * m0, "mass {m0} -> {m1}");
    let l1 = total_angular_momentum_vec(&b);
    for k in 0..3 {
        assert!(
            (l1[k] - l0[k]).abs() <= 1e-8 * (1.0 + l0[k].abs()),
            "L[{k}] {} -> {}",
            l0[k],
            l1[k]
        );
    }
}
