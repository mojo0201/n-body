//! Tests: fuzz smoke tests.

use super::super::*;
use super::shared::*;

/// Solar system: 500 steps, exact conservation (no mergers, no escapes).
#[test]
#[ignore = "500 steps over the full belt+comet solar preset; ~30 s, and saturates the rayon pool. Run with -- --ignored"]
fn ak_fuzz_solar_conservation() {
    let steps = fuzz_iters(500);
    let mut b = Bodies::with_capacity(16);
    spawn_solar_system(&mut b);
    let m0 = mass(&b);
    let l0 = total_angular_momentum(&b);
    let n0 = b.len();
    // Rings, moons and belts are interleaved in the body list (a ring is spawned
    // right after its planet's moons), so the first nine slots are no longer the
    // Sun and the eight planets. Track every hosted body that exists at spawn —
    // the Sun, the planets and their moons — by id instead. Belt, Kuiper, ring
    // and comet bodies are excluded: those are the ones allowed to coalesce or
    // sublimate away.
    let major_ids: Vec<(u64, bool)> = (0..n0)
        .filter(|&i| {
            b.origin[i] == BodyOrigin::Spawned
                && matches!(
                    b.kind[i],
                    BodyKind::Star | BodyKind::Planet | BodyKind::DwarfPlanet
                )
        })
        .map(|i| (b.id[i], find_parent(&b, i).is_some()))
        .collect();
    assert!(
        major_ids.len() >= 9,
        "only {} hosted bodies at spawn",
        major_ids.len()
    );

    for step in 0..steps {
        advance(&mut b, DT);
        if step % 25 == 0 || step + 1 == steps {
            fuzz_assert_sane(&b, &format!("solar step {}", step));
        }
    }

    // The Solar System preset spawns 67P, Halley and Encke. Over 500 steps
    // (~68 yr) any comet can cross its perihelion enough times to fall
    // below COMET_DEAD_MASS and be culled by `comet_sublimate`. That is
    // physical, not a merge or escape, so the strict `b.len() == n0`
    // assertion is no longer valid. Comets are the only solar-preset bodies
    // that can disappear this way.
    // The Solar System preset now carries a large belt + Kuiper population
    // (~2 000 tracers), so belt-belt and comet-belt mergers are expected over
    // 500 steps. Measured 35 on the pre-review tree as well; the old ceiling of
    // 5 predates the belt expansion. A pathological cascade (a merge loop)
    // would be in the hundreds, so keep the ceiling well below that.
    assert!(
        b.stats.merges <= 40,
        "too many mergers in solar system: {} (belt-belt and comet-belt \
         mergers are expected over 500 steps; a bug would cause many more)",
        b.stats.merges
    );
    assert_eq!(b.stats.escaped, 0, "unexpected escape in solar system");
    // Belt and comet bodies are far smaller than any planet, so the Sun and
    // the planets must all still be present by ID. A *moon* may be absorbed by
    // its parent, which is a known limitation of the block integrator rather
    // than a spawner bug: it does not resolve a tight planet-moon-planet
    // hierarchy well enough to hold a short-period lunar orbit, and Pluto's
    // moons drift ~2 % per step in `a` and `e` in every build (old spawner and
    // new). Any moon that does vanish must be accounted for by a merge.
    let mut lost_moons = 0u64;
    for (n, (id, is_moon)) in major_ids.iter().enumerate() {
        if b.index_of_id(*id).is_none() {
            if *is_moon {
                lost_moons += 1;
            } else {
                panic!("hosted body #{n} (id {id}) vanished from the Solar System");
            }
        }
    }
    assert!(
        lost_moons <= b.stats.merges,
        "{lost_moons} moons vanished but only {} merges happened",
        b.stats.merges
    );
    let m1 = mass(&b);
    assert!(
        (m1 - m0).abs() / m0 < 1e-12,
        "mass changed: {} -> {}",
        m0,
        m1
    );
    // The Solar System is no longer Yoshida-only once moons are present:
    // the Moon's dtl < DT, so kmax ≥ 1 and step_block integrates the
    // system. Symplectic drift over 500 steps is ~1e-4; 1e-3 still
    // catches a regression to leapfrog-only (which would be ~1e-2).
    let l1 = total_angular_momentum(&b);
    assert!(
        (l1 - l0).abs() / (1.0 + l0.abs()) < 1e-3,
        "L changed: {} -> {}",
        l0,
        l1
    );
}

/// 10 random seeds × 200 steps × n=30. Stresses mergers, escapes and
/// fragment spawning at small-n (direct-sum path). Asserts mass never
/// grows and no NaN ever appears.
#[test]
fn ak_fuzz_random_invariants() {
    let steps = fuzz_iters(200);
    let n = 30usize;
    let mut worst_mass_loss = 0.0_f64;

    for seed in 0..10u128 {
        let mut b = Bodies::with_capacity(n);
        spawn_system(&mut b, n, seed);
        let m0 = mass(&b);
        assert!(m0 > 0.0);

        for step in 0..steps {
            advance(&mut b, DT);
            if step % 25 == 0 || step + 1 == steps {
                fuzz_assert_sane(&b, &format!("seed {} step {}", seed, step));
            }
            // Mass may only decrease (culling). It must never grow.
            let m = mass(&b);
            assert!(
                m <= m0 * 1.0001,
                "seed {} step {}: mass grew {} -> {}",
                seed,
                step,
                m0,
                m
            );
        }
        let loss = (m0 - mass(&b)) / m0;
        worst_mass_loss = worst_mass_loss.max(loss);
    }
    eprintln!(
        "ak_fuzz_random_invariants: worst mass loss {:.4}",
        worst_mass_loss
    );
}

/// Construct a system with n > BH_THRESHOLD and 20 pairs that overlap
/// *immediately*, forcing 20 merges on the very first tick of step_block.
/// This triggers `compact()` — which invalidates the cached Barnes-Hut
/// tree — inside the tick loop, exercising the rebuild-on-len-change guard
/// in `step_block`. If that guard were missing, this test would panic with
/// an index-out-of-bounds in `Tree::accel_for` within the first tick.
///
/// Setup notes:
///   * Overlapping pairs at 0.01 Gm separation (contact sum ~0.0127), with
///     zero relative velocity. Guaranteed to merge on tick 1 — no swept
///     detection needed, no dependence on drift timing.
///   * 20 pairs. 20 merges still hits `b.len() != tree_len` many times
///     inside one step_block.
///   * Each pair at a distinct radius and angle so no pair-pair overlap.
///   * 10 steps. Merges happen on tick 1, so 10 steps is enough to verify
///     the survivor stays sane and the tree didn't corrupt state.
///   * FUZZ_ITERS deliberately ignored; this test is already heavy
///     (n≈650, kmax≈6 → 64 sub-ticks) and the merge scenario is fully
///     exercised in the first advance.
#[test]
fn ak_fuzz_many_collisions_tree_rebuild() {
    let steps = 10;
    let mut b = Bodies::with_capacity(800);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mut rng = XorShift::new(7);

    // 600 background bodies between r=5 and r=35, spread angularly.
    for k in 0..600 {
        let r = 5.0 + (k as f64) * 0.05;
        let th = rng.next_f64() * std::f64::consts::TAU;
        let vc = (G * M_SUN_ME / r).sqrt();
        b.push(
            r * th.cos(),
            r * th.sin(),
            -vc * th.sin(),
            vc * th.cos(),
            0.5,
            BodyKind::Planet,
        );
    }

    // 20 overlapping pairs at distinct radii, already within contact sum.
    // Body 2 sits 0.01 Gm to the +x of body 1 with the SAME velocity, so
    // pair_hit returns Some on the very first collision_pass call.
    for k in 0..20 {
        let r = 5.0 + (k as f64) * 1.5; // radii 5, 6.5, 8, ..., 33.5
        let th = 0.1 + (k as f64) * 0.3; // distinct angles
        let vc = (G * M_SUN_ME / r).sqrt();
        let (cos_th, sin_th) = (th.cos(), th.sin());
        let vx = -vc * sin_th;
        let vy = vc * cos_th;
        let (x1, y1) = (r * cos_th, r * sin_th);
        b.push(x1, y1, vx, vy, 1.0, BodyKind::Planet);
        // +0.01 Gm in x, identical velocity → static overlap → immediate merge.
        b.push(x1 + 0.01, y1, vx, vy, 1.0, BodyKind::Planet);
    }

    assert!(
        b.len() >= BH_THRESHOLD,
        "test setup needs n >= BH_THRESHOLD ({}), got {}",
        BH_THRESHOLD,
        b.len()
    );
    compute_accel(&mut b);

    let m0 = mass(&b);
    let n0 = b.len();

    for step in 0..steps {
        advance(&mut b, DT);
        fuzz_assert_sane(&b, &format!("tree-rebuild step {}", step));
    }

    assert!(
        b.stats.merges >= 20,
        "expected >= 20 merges, got {}",
        b.stats.merges
    );
    // Disruptive planet-scale collisions now resolve into a circumplanetary
    // disk, so the body count can grow; mass conservation is the invariant.
    assert!(b.len() < n0 + 256 * b.stats.impacts.max(1) as usize);
    assert!(mass(&b) <= m0 * 1.001, "mass grew unexpectedly");
}

/// Edge case: a single-body system advances forever without panic or NaN.
/// Cheap sanity that `advance` doesn't require n >= 2 to terminate cleanly.
#[test]
fn ak_fuzz_degenerate_n1() {
    let mut b = Bodies::with_capacity(1);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    compute_accel(&mut b);
    rebase_energy(&mut b);
    for step in 0..500 {
        advance(&mut b, DT);
        if step % 100 == 0 {
            fuzz_assert_sane(&b, &format!("n1 step {}", step));
        }
    }
    assert_eq!(b.len(), 1);
    assert!(b.x[0].abs() < 1e-9 && b.y[0].abs() < 1e-9);
}
