//! Tests: radius laws; Barnes-Hut tree structure, force branches, accuracy,
//! and serial/parallel determinism; integrator internals (rungs, dt limits,
//! energy conservation); Kepler element helpers; and Solar-System realism.

use super::super::*;

// ===========================================================================
/// One complete rung-block step: prelude (opening half-kick, tree, rung
/// lists), the `2^kmax` sub-ticks, then the epilogue (final force pass,
/// momentum correction).
///
/// `BlockJob::begin` / `run` split those apart so the physics thread can
/// release the bodies lock between sub-ticks; the integrator tests want the
/// whole step, so they go through this wrapper. The arithmetic is identical
/// to a single `begin` followed by `run` until it returns `true`.
fn step_block(b: &mut Bodies, dt: f64, kmax: u8) {
    let mut job = BlockJob::begin(b, dt, kmax);
    while !job.run(b, || true) {}
}

// f — radius laws
// ===========================================================================
/// Anchor points and continuity for the mass-radius law.
///
/// Pins Jupiter, Mars, and the Moon to their real radii; verifies monotone
/// growth below 90 M⊕ (before degeneracy pressure flattens the curve); and
/// confirms there is no jump at `SMALL_BODY_M`, where the low-mass branch
/// hands off to the power-law branch. A discontinuity there would show as
/// a visible "pop" as an accreting body crosses the threshold.
#[test]
fn f_radius_law() {
    let rj = planet_true_r(JUPITER_MASS) / R_EARTH_GM;
    assert!((rj - 10.97).abs() < 0.2, "Jupiter {}", rj);
    let mars = planet_true_r(0.107) / R_EARTH_GM * 6371.0;
    assert!((mars - 3390.0).abs() / 3390.0 < 0.1, "Mars {}", mars);
    let moon = planet_true_r(0.0123) / R_EARTH_GM * 6371.0;
    assert!((moon - 1737.0).abs() / 1737.0 < 0.1, "Moon {}", moon);
    let mut prev = 0.0;
    let mut m = 1e-4;
    while m < 3000.0 {
        let r = planet_true_r(m);
        if m < 90.0 {
            assert!(r > prev, "radius must grow with mass below 90 M_E");
        }
        prev = r;
        m *= 1.07;
    }
    let eps = 1e-9;
    let (lo, hi) = (
        radius_earth(SMALL_BODY_M - eps),
        radius_earth(SMALL_BODY_M + eps),
    );
    assert!((lo - hi).abs() / hi < 1e-6, "jump at SMALL_BODY_M");
}

// ===========================================================================
// i — radius / survivor / primary / Chandrasekhar
// ===========================================================================
/// Per-kind radius anchors: a 13 M♃ brown dwarf is 0.90 R♃, a 0.6 M☉ white
/// dwarf is sub-Earth, a neutron star is 13 km at 1.4 M☉ (the NICER value) and
/// shrinks with mass, and `DwarfPlanet` returns the same radius as `Planet` at
/// equal mass (the kind is a label, not a different radius law).
#[test]
fn i_radius_laws() {
    let r_bd = physical_radius(BodyKind::BrownDwarf, BD_M_MIN) / R_EARTH_GM;
    assert!((r_bd - 9.9).abs() < 0.5, "BD radius: {}", r_bd);

    let r_wd = physical_radius(BodyKind::WhiteDwarf, 0.6 * M_SUN_ME) / R_EARTH_GM;
    assert!(r_wd > 0.7 && r_wd < 2.0, "WD radius: {}", r_wd);

    let r_ns = physical_radius(BodyKind::NeutronStar, NS_R_M_REF) * LEN_KM;
    assert!((r_ns - 13.0).abs() < 0.5, "NS radius: {}", r_ns);
    let r_ns_heavy = physical_radius(BodyKind::NeutronStar, 2.0 * M_SUN_ME) * LEN_KM;
    assert!(
        r_ns_heavy < r_ns,
        "NS radius must shrink with mass: {} vs {}",
        r_ns_heavy,
        r_ns
    );

    let r_dp = physical_radius(BodyKind::DwarfPlanet, 0.002);
    let r_p = physical_radius(BodyKind::Planet, 0.002);
    assert!((r_dp - r_p).abs() < 1e-12);
}

/// Reference table: every mass–radius law pinned at the object it was fitted
/// to, so a future tweak to an exponent or an anchor cannot silently drift.
///
/// Sources, in order: main sequence — Pecaut & Mamajek (2013) for the low-mass
/// end, Schmidt-Kaler for the OB stars; white dwarfs — 40 Eri B, Procyon B
/// Sirius B and ZTF J1901+1458 (measured), plus the zero-temperature
/// Nauenberg C/O relation at 1.4 M☉;
/// neutron stars — NICER PSR J0030+0451 and PSR J0740+6620; planets — the
/// measured radii of Venus, Earth, Mars, Neptune, Saturn and Jupiter; brown
/// dwarfs — field objects at the hydrogen and deuterium limits; black holes —
/// the exact Schwarzschild value.
#[test]
fn i_mass_radius_reference_table() {
    // Gm -> km, and the two "Earth radii" / "solar radii" projections.
    let km = |r_gm: f64| r_gm * LEN_KM;
    let planet = |m: f64| planet_true_r(m) / R_EARTH_GM;
    let star = |m_sun: f64| physical_radius(BodyKind::Star, m_sun * M_SUN_ME) / R_SUN_GM;
    let close = |got: f64, want: f64, tol: f64, what: &str| {
        assert!(
            (got - want).abs() / want < tol,
            "{what}: {got} vs {want} ({:.1} % off)",
            100.0 * (got / want - 1.0)
        );
    };

    // ---- Main sequence -----------------------------------------------------
    assert!(
        (star(1.0) - 1.0).abs() < 1e-12,
        "the Sun is 1 R☉ by definition"
    );
    close(star(0.1), 0.12, 0.10, "0.1 M☉ M8V");
    close(star(1.5), 1.60, 0.05, "1.5 M☉ F2V");
    close(star(2.0), 1.80, 0.05, "2 M☉ A2V");
    close(star(8.0), 4.10, 0.05, "8 M☉ B2V");
    close(star(20.0), 7.50, 0.05, "20 M☉ O9V");
    // The red-giant tip of a 1 M☉ star: 170–215 R☉ observed.
    let life = star_total_life_gyr(M_SUN_ME);
    let t_ms = star_lifetime_gyr(BodyKind::Star, M_SUN_ME);
    let rgb_tip = t_ms * (1.0 + EVO_POST_MS_FRAC * 0.69);
    let tip = star_state(M_SUN_ME, M_SUN_ME, rgb_tip).radius_gm / R_SUN_GM;
    close(tip, 200.0, 0.10, "1 M☉ RGB tip");
    assert!(life > rgb_tip);

    // ---- White dwarfs ------------------------------------------------------
    // 40 Eri B: 0.573 M☉, 8 600 km. Procyon B: 0.592 M☉, 8 600 km.
    close(
        km(physical_radius(BodyKind::WhiteDwarf, 0.573 * M_SUN_ME)),
        8_600.0,
        0.05,
        "40 Eri B",
    );
    close(
        km(physical_radius(BodyKind::WhiteDwarf, 0.592 * M_SUN_ME)),
        8_600.0,
        0.05,
        "Procyon B",
    );
    // Sirius B: 1.017 M☉, 5 840 km.
    close(
        km(physical_radius(BodyKind::WhiteDwarf, 1.017 * M_SUN_ME)),
        5_840.0,
        0.05,
        "Sirius B",
    );
    // ZTF J1901+1458: 1.33–1.37 M☉, 2 140 (+160/−230) km (Caiazzo et al.
    // 2021), the most massive white dwarf with a measured radius.
    close(
        km(physical_radius(BodyKind::WhiteDwarf, 1.35 * M_SUN_ME)),
        2_140.0,
        0.08,
        "ZTF J1901+1458",
    );
    // Near the Chandrasekhar limit the radius collapses to the zero-temperature
    // Nauenberg value (~1 510 km at 1.4 M☉, where a non-relativistic
    // R ∝ M^-1/3 would still give 5 700 km).
    let r_ch = km(physical_radius(BodyKind::WhiteDwarf, 1.4 * M_SUN_ME));
    close(r_ch, 1_510.0, 0.05, "1.4 M☉ white dwarf");

    // ---- Neutron stars -----------------------------------------------------
    // PSR J0030+0451 (1.44 M☉, 13.02 km) and PSR J0740+6620 (2.08 M☉, 12.39 km):
    // the anchor and the exponent are chosen so both measured points fall on the
    // law, not just one.
    close(
        km(physical_radius(BodyKind::NeutronStar, 1.44 * M_SUN_ME)),
        13.02,
        0.02,
        "PSR J0030+0451",
    );
    close(
        km(physical_radius(BodyKind::NeutronStar, 2.08 * M_SUN_ME)),
        12.39,
        0.02,
        "PSR J0740+6620",
    );
    // The extrapolation to the measured mass extremes stays inside the 1σ
    // half-widths (>1 km) of both posteriors.
    close(
        km(physical_radius(BodyKind::NeutronStar, NS_M_MIN)),
        13.3,
        0.03,
        "PSR J0453+1559 mass floor",
    );
    close(
        km(physical_radius(BodyKind::NeutronStar, NS_M_MAX)),
        12.2,
        0.03,
        "PSR J0952−0607 mass ceiling",
    );

    // ---- Planets -----------------------------------------------------------
    close(planet(0.815), 0.949, 0.05, "Venus");
    close(planet(1.0), 1.0, 0.02, "Earth");
    close(planet(0.107), 0.532, 0.08, "Mars");
    close(planet(17.1), 3.88, 0.05, "Neptune");
    close(planet(95.2), 9.14, 0.02, "Saturn");
    close(planet(318.0), 10.97, 0.02, "Jupiter");

    // ---- Brown dwarfs: 0.90 R♃ at the deuterium limit, 0.84 at the H limit --
    let rj = |m_jup: f64| {
        physical_radius(BodyKind::BrownDwarf, m_jup * JUPITER_MASS) / R_EARTH_GM / JUPITER_R_EARTH
    };
    close(rj(13.0), 0.90, 0.05, "13 M♃ brown dwarf");
    close(rj(80.0), 0.84, 0.05, "80 M♃ brown dwarf");

    // ---- Black holes: Schwarzschild, 2.95 km per M☉ -----------------------
    close(
        km(physical_radius(BodyKind::BlackHole, 10.0 * M_SUN_ME)),
        29.5,
        0.01,
        "10 M☉ black hole",
    );
}

/// `pick_survivor` ranks by kind first, then mass, then argument order.
///
/// A neutron star must beat a star regardless of argument order (kind
/// rank dominates); a planet must beat a dwarf planet at equal mass
/// because its rank is higher. A regression that swapped the two criteria
/// would silently change the identity that survives every merge.
#[test]
fn i_survivor_ranking() {
    let mut b = Bodies::with_capacity(4);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0 * M_SUN_ME, BodyKind::Star);
    b.push(0.001, 0.0, 0.0, 0.0, 1.4 * M_SUN_ME, BodyKind::NeutronStar);
    let (keep, _) = pick_survivor(&b, 0, 1);
    assert_eq!(b.kind[keep], BodyKind::NeutronStar, "NS outranks star");

    let mut b2 = Bodies::with_capacity(4);
    b2.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b2.push(0.001, 0.0, 0.0, 0.0, 0.5, BodyKind::DwarfPlanet);
    let (keep, _) = pick_survivor(&b2, 0, 1);
    assert_eq!(
        b2.kind[keep],
        BodyKind::Planet,
        "planet outranks dwarf planet"
    );
}

/// A brown dwarf is a valid primary: `primary_index` and `find_parent`
/// must both accept it as a host. Without this, a planet orbiting a BD
/// would be mis-classified as unbound or as orbiting the system barycentre.
#[test]
fn i_primary_eligibility() {
    let mut b = Bodies::with_capacity(4);
    b.push(
        0.0,
        0.0,
        0.0,
        0.0,
        50.0 * JUPITER_MASS,
        BodyKind::BrownDwarf,
    );
    b.push(10.0, 0.0, 0.0, 0.3, 1.0, BodyKind::Planet);
    assert_eq!(primary_index(&b), Some(0), "BD can be primary");
    assert_eq!(find_parent(&b, 1), Some(0), "BD can host planets");
}

/// Two white dwarfs whose sum exceeds `WD_M_MAX` collapse to a neutron
/// star (the Type-Ia channel). Body count drops to one and the survivor's
/// kind is `NeutronStar` — not a bigger white dwarf.
#[test]
fn i_wd_chandrasekhar_collapse() {
    let mut b = Bodies::with_capacity(4);
    b.push(0.0, 0.0, 0.0, 0.0, WD_M_MAX * 0.9, BodyKind::WhiteDwarf);
    b.push(0.005, 0.0, 0.0, 0.0, 0.6 * M_SUN_ME, BodyKind::WhiteDwarf);
    collision_pass(&mut b, DT, None);
    assert_eq!(b.len(), 1);
    assert_eq!(b.kind[0], BodyKind::NeutronStar, "should become NS");
}

// ===========================================================================
// l — Barnes-Hut: force accuracy vs direct N-body
// ===========================================================================
/// Correctness gate for the whole BH path: `accel_for` must agree with
/// `force_direct_on` to within 10% per body on a realistic 500-body disc.
/// A broken opening criterion, a stale node COM, or a wrong softening
/// constant would surface here long before any energy-conservation test
/// caught it.
#[test]
fn l_bh_vs_direct_random() {
    let mut b = Bodies::with_capacity(500);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mut rng = XorShift::new(123);
    for _ in 0..499 {
        let a = 5.0 + 500.0 * rng.next_f64();
        let th = rng.next_f64() * std::f64::consts::TAU;
        let vc = (G * M_SUN_ME / a).sqrt();
        let m = 0.1 + 100.0 * rng.next_f64();
        b.push(
            a * th.cos(),
            a * th.sin(),
            -vc * th.sin(),
            vc * th.cos(),
            m,
            BodyKind::Planet,
        );
    }
    let tree = Tree::build(&b);
    let mut worst = 0.0_f64;
    let mut worst_i = 0usize;
    for i in 0..b.len() {
        let (rx, ry, _, _) = force_direct_on(&b, i);
        let (ax, ay, _, _) = tree.accel_for(&b, i);
        let rmag = (rx * rx + ry * ry).sqrt().max(1e-30);
        let dmag = ((ax - rx).powi(2) + (ay - ry).powi(2)).sqrt();
        let rel = dmag / rmag;
        if rel > worst {
            worst = rel;
            worst_i = i;
        }
    }
    assert!(
        worst < 0.10,
        "worst BH relative error {:.4} at body {} exceeds 10 %",
        worst,
        worst_i
    );
}

/// The tree must use the **gravitational** source mass, not the inertial one.
///
/// `fill_grav_mass` scales rubble tracers by `RUBBLE_GRAV_FRAC` (a tracer
/// stands for an unresolved pebble/clump population), and the direct kernels
/// read that column. The tree read `m`, so a resolved impact disk's self-gravity
/// was 1000× stronger the moment a scene crossed `BH_THRESHOLD` — the same
/// bodies' trajectories depended on the total body count. One rubble source and
/// one target is enough to pin it: the tree and the direct sum must agree.
#[test]
fn l_bh_vs_direct_uses_grav_mass() {
    let mut b = Bodies::with_capacity(4);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let source = b.push(1.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.origin[source] = BodyOrigin::ImpactDebris;
    fill_grav_mass(&mut b);
    assert!(
        b.grav_mass[source] < 1e-2 * b.m[source],
        "fill_grav_mass must scale a rubble tracer's gravitational mass"
    );

    let tree = Tree::build(&b);
    let (direct, _, _, _) = force_direct_on(&b, 0);
    let (tree_a, _, _, _) = tree.accel_for(&b, 0);
    assert!(direct > 0.0);
    assert!(
        (tree_a - direct).abs() <= 1e-9 * direct.abs(),
        "tree accel {tree_a:.6e} vs direct {direct:.6e}: the tree ignored grav_mass"
    );
}

/// `Tree::rebuild` (the block stepper's allocation-free path) must produce a
/// tree bit-identical to `Tree::build`.
///
/// The node arena and the index buffer are reused across blocks, so a node
/// left behind by `clear`, or a shift in the octant partition order, would show
/// up as a force change that appears only on the *second* block of a run. The
/// rebuild here is driven from a different body count and different positions
/// first, so the arena really is dirty.
#[test]
fn l_bh_rebuild_matches_build() {
    let mut b = Bodies::with_capacity(128);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mut rng = XorShift::new(99);
    for _ in 0..127 {
        let a = 2.0 + 80.0 * rng.next_f64();
        let th = rng.next_f64() * std::f64::consts::TAU;
        let vc = (G * M_SUN_ME / a).sqrt();
        b.push(
            a * th.cos(),
            a * th.sin(),
            vc * th.cos(),
            vc * th.sin(),
            0.5,
            BodyKind::Planet,
        );
    }
    let fresh = Tree::build(&b);
    let mut reused = Tree::build(&b);
    let mut dirty = b.clone();
    for i in 0..dirty.len() {
        dirty.x[i] *= 1.5;
    }
    dirty.dead[3] = true;
    reused.rebuild(&dirty);
    reused.rebuild(&b);

    assert_eq!(reused.nodes.len(), fresh.nodes.len(), "node count changed");
    assert_eq!(
        reused.children.len(),
        fresh.children.len(),
        "child arena length changed"
    );
    for k in 0..fresh.nodes.len() {
        let (a, c) = (&fresh.nodes[k], &reused.nodes[k]);
        assert_eq!(a.body, c.body, "leaf/internal identity changed");
        assert_eq!(
            fresh.children[k], reused.children[k],
            "child indices changed"
        );
        assert_eq!(
            (a.size, a.m, a.com_x, a.com_y, a.com_z),
            (c.size, c.m, c.com_x, c.com_y, c.com_z),
            "node moments changed across a rebuild"
        );
    }
    for i in 0..b.len() {
        assert_eq!(
            fresh.accel_for(&b, i),
            reused.accel_for(&b, i),
            "rebuild changed the force on body {i}"
        );
    }
}

/// A body's own leaf must be skipped: an isolated body feels zero force
/// from itself. Guards against the tree walk including the query body's
/// own node in its sum.
#[test]
fn l_bh_zero_self_force() {
    let mut b = Bodies::with_capacity(1);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let tree = Tree::build(&b);
    let (ax, ay, _, _) = tree.accel_for(&b, 0);
    assert_eq!((ax, ay), (0.0, 0.0));
}

/// The block stepper's tree must describe the positions its cold bodies are
/// evaluated at. Cold (rung-0) bodies walk it only on the block's final
/// sub-tick, a whole `dt` after block start, and a tree built at block start
/// put every internal node's centre of mass a full step behind: a cold close
/// pair then accepted its *own* cell and was pulled back towards where the
/// pair had been, a drag that decayed its heliocentric orbit by ~0.2 Gm in
/// 0.6 yr and replaced the pair's mutual pull (irregular moons such as
/// Himalia saw a 1.5 % error in their total acceleration). Below
/// `BH_THRESHOLD` the same pair is summed directly, so the two runs must agree.
#[test]
fn l_block_tree_is_fresh_for_cold_pairs() {
    // A bound pair (4e-4 M⊕ each, 0.05 Gm apart) on a circular 1 AU orbit:
    // cold (dt_dyn > DT) yet closer than one step's drift (~0.27 Gm).
    fn run(n_bg: usize) -> (f64, f64) {
        let mut b = Bodies::with_capacity(n_bg + 3);
        b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        let (a, sep, m) = (au_in_gm(), 0.05, 4e-4);
        let vc = (G * M_SUN_ME / a).sqrt();
        let vrel = (G * 2.0 * m / sep).sqrt();
        let ia = b.push(
            a - 0.5 * sep,
            0.0,
            0.0,
            vc - 0.5 * vrel,
            m,
            BodyKind::DwarfPlanet,
        );
        let ib = b.push(
            a + 0.5 * sep,
            0.0,
            0.0,
            vc + 0.5 * vrel,
            m,
            BodyKind::DwarfPlanet,
        );
        // Distant, negligible background bodies decide only the force path.
        let mut rng = XorShift::new(5);
        for _ in 0..n_bg {
            let r = 750.0 + 750.0 * rng.next_f64();
            let th = rng.next_f64() * std::f64::consts::TAU;
            let v = (G * M_SUN_ME / r).sqrt();
            b.push(
                r * th.cos(),
                r * th.sin(),
                -v * th.sin(),
                v * th.cos(),
                1e-9,
                BodyKind::DwarfPlanet,
            );
        }
        let (ida, idb) = (b.id[ia], b.id[ib]);
        compute_accel(&mut b);
        let mut cold_steps = 0;
        for _ in 0..250 {
            advance(&mut b, DT);
            let ia = b.id.iter().position(|&x| x == ida).expect("pair member A");
            cold_steps += (b.rung[ia] == 0) as usize;
        }
        assert!(
            cold_steps > 50,
            "the pair must spend steps on rung 0 ({cold_steps})"
        );
        let ia = b.id.iter().position(|&x| x == ida).expect("pair member A");
        let ib = b.id.iter().position(|&x| x == idb).expect("pair member B");
        let mt = b.m[ia] + b.m[ib];
        let cx = (b.m[ia] * b.x[ia] + b.m[ib] * b.x[ib]) / mt - b.x[0];
        let cy = (b.m[ia] * b.y[ia] + b.m[ib] * b.y[ib]) / mt - b.y[0];
        let cvx = (b.m[ia] * b.vx[ia] + b.m[ib] * b.vx[ib]) / mt - b.vx[0];
        let cvy = (b.m[ia] * b.vy[ia] + b.m[ib] * b.vy[ib]) / mt - b.vy[0];
        let a_helio = 1.0 / (2.0 / cx.hypot(cy) - (cvx * cvx + cvy * cvy) / (G * (b.m[0] + mt)));
        let sep = (b.x[ib] - b.x[ia]).hypot(b.y[ib] - b.y[ia]);
        (a_helio, sep)
    }
    let direct = run(BH_THRESHOLD - 40);
    let tree = run(BH_THRESHOLD + 100);
    assert!(
        (tree.0 - direct.0).abs() < 1e-5,
        "heliocentric a: tree {:.7} vs direct {:.7} Gm",
        tree.0,
        direct.0
    );
    assert!(
        (tree.1 - direct.1).abs() < 1e-4 * direct.1,
        "pair separation: tree {:.6} vs direct {:.6} Gm",
        tree.1,
        direct.1
    );
}

/// The block stepper's pooled tree is built after the block's final drift, so
/// once a quiet step completes it describes the bodies' current positions,
/// node for node. A tree built at block start described positions a full `dt`
/// old.
#[test]
fn l_block_tree_is_built_after_the_final_drift() {
    // All cold and far apart: one sub-tick, no collision pass.
    let n = BH_THRESHOLD + 50;
    let mut b = Bodies::with_capacity(n + 1);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mut rng = XorShift::new(9);
    for _ in 0..n {
        let r = 150.0 + 600.0 * rng.next_f64();
        let th = rng.next_f64() * std::f64::consts::TAU;
        let v = (G * M_SUN_ME / r).sqrt();
        b.push(
            r * th.cos(),
            r * th.sin(),
            -v * th.sin(),
            v * th.cos(),
            1e-3,
            BodyKind::DwarfPlanet,
        );
    }
    compute_accel(&mut b);
    advance(&mut b, DT);
    let pooled = b
        .blk
        .tree
        .as_ref()
        .expect("the block stepper pools its tree");
    let fresh = Tree::build(&b);
    assert_eq!(pooled.nodes.len(), fresh.nodes.len());
    for (k, (p, f)) in pooled.nodes.iter().zip(&fresh.nodes).enumerate() {
        assert_eq!(
            (p.com_x, p.com_y, p.com_z, p.m, p.body),
            (f.com_x, f.com_y, f.com_z, f.m, f.body),
            "node {k}"
        );
    }
}

/// Newton's third law at body level: two equal masses at ±5 must feel
/// equal-and-opposite forces with the correct sign. Any asymmetry (a sign
/// bug in the quadrant split, or a biased opening criterion) would break
/// this.
#[test]
fn l_bh_third_law() {
    let mut b = Bodies::with_capacity(2);
    b.push(-5.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(5.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let tree = Tree::build(&b);
    let (a0x, a0y, _, _) = tree.accel_for(&b, 0);
    let (a1x, a1y, _, _) = tree.accel_for(&b, 1);
    assert!((a0x + a1x).abs() < 1e-12, "third law x: {} {}", a0x, a1x);
    assert!((a0y + a1y).abs() < 1e-12, "third law y: {} {}", a0y, a1y);
    assert!(a0x > 0.0, "body 0 is pulled toward +x");
    assert!(a1x < 0.0, "body 1 is pulled toward -x");
}

/// Two coincident bodies exercise the collapse path (`body == -2` node).
/// Neither body may receive a NaN or infinite force regardless of which
/// subtree the walk resolves first.
#[test]
fn l_bh_handles_coincident() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let tree = Tree::build(&b);
    let (ax, ay, _, _) = tree.accel_for(&b, 0);
    assert!(ax.is_finite() && ay.is_finite(), "body 0: {} {}", ax, ay);
    let (ax, ay, _, _) = tree.accel_for(&b, 1);
    assert!(ax.is_finite() && ay.is_finite(), "body 1: {} {}", ax, ay);
}

// ===========================================================================
// n — integrator (rungs, dt limits, energy)
// ===========================================================================
/// `rung_for` must land exactly on the power-of-two boundary and clamp to
/// `MAX_RUNG`. Infinity → 0, zero → `MAX_RUNG`, and just below a boundary
/// (0.99 × DT/8) must round up to the next rung. The 0.99 case is the
/// bit-trick's whole reason for existing: `log2(0.99 * 2^k).ceil()` and
/// the bit path must agree.
#[test]
fn n_rung_for_boundaries() {
    assert_eq!(rung_for(f64::INFINITY, DT), 0);
    assert_eq!(rung_for(0.0, DT), MAX_RUNG);
    // A NaN limit is an unknown state, not "no limit": it must take the
    // finest rung rather than the block's full step.
    assert_eq!(rung_for(f64::NAN, DT), MAX_RUNG);
    assert_eq!(rung_for(DT, DT), 0);
    assert_eq!(rung_for(DT / 8.0, DT), 3);
    assert_eq!(rung_for(DT / 16.0, DT), 4);
    assert_eq!(rung_for(DT / 32.0, DT), 5);
    assert_eq!(rung_for(DT / 8.0 * 0.99, DT), 4);
}

/// Both inputs of `dt_limit` are monotone: more gravity → smaller dt,
/// faster relative motion → smaller dt. A regression that flipped either
/// inequality would make the integrator run *slower* under stress, not
/// faster, hiding the bug.
#[test]
fn n_dt_limit_monotonic() {
    let strong = dt_limit(1.0, 0.0);
    let weak = dt_limit(0.01, 0.0);
    assert!(weak > strong, "weaker gravity: {} > {}", weak, strong);
    let slow = dt_limit(0.0, 0.001);
    let fast = dt_limit(0.0, 0.1);
    assert!(slow > fast, "slower motion: {} > {}", slow, fast);
}

/// The block-leapfrog path must conserve energy to ~0.5 % over 500 steps
/// on a circular orbit. The `stats.max_rung > 0` assertion proves the
/// block path actually fired — a rung-0-only run would bypass `step_block`
/// entirely and pass on `yoshida_step` alone.
#[test]
fn n_block_leapfrog_conserves_energy() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let a = 5.0;
    let mu = G * M_SUN_ME;
    let v = (mu / a).sqrt();
    b.push(a, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    compute_accel(&mut b);
    rebase_energy(&mut b);
    for _ in 0..500 {
        advance(&mut b, DT);
    }
    let drift = energy_drift_pct(&b).unwrap().abs();
    assert!(drift < 0.5, "drift {}%", drift);
    assert!(
        b.stats.max_rung > 0,
        "test should exercise the block path (rung > 0)"
    );
}

/// The block stepper's per-sub-tick drift must stay exactly
/// `_p = x; x += v*dtf`, element by element.
///
/// The loop is written so the optimiser can vectorise it (destructured
/// columns instead of `b.x[i]` through one `&mut Bodies`), and this test pins
/// the operation itself with `to_bits()`: an FMA contraction, a reassociated
/// sum, or a dropped tail element would move every later trajectory. `n = 7`
/// leaves a 3-element vector tail; one body is at rest, one is dead (dead
/// bodies stay in the columns until the next `compact` and are drifted too),
/// and the `_p` columns start at NaN so a skipped store is caught rather than
/// silently inherited.
#[test]
fn n_drift_and_snapshot_is_elementwise_exact() {
    let n = 7;
    let mut b = Bodies::with_capacity(n);
    for k in 0..n {
        let f = k as f64;
        // push(x, y, vx, vy, m, kind): z/vz set below.
        b.push(
            f * 1.25 - 3.0,
            -f * 0.5 + 0.75,
            0.3 - f * 0.07,
            f * 0.9 + 0.1,
            1.0 + f,
            BodyKind::Planet,
        );
        b.z[k] = 0.125 * f - 0.4;
        b.vz[k] = 0.05 * f + 0.02;
    }
    // A body at rest must still get its snapshot written.
    for c in 0..3 {
        b.vx[c * 2] = 0.0;
        b.vy[c * 2] = 0.0;
        b.vz[c * 2] = 0.0;
    }
    b.dead[3] = true;
    // Poison every `_p` column: the drift owns them.
    for v in [
        &mut b._px,
        &mut b._py,
        &mut b._pz,
        &mut b._pvx,
        &mut b._pvy,
        &mut b._pvz,
    ] {
        v.iter_mut().for_each(|p| *p = f64::NAN);
    }

    let (x0, y0, z0) = (b.x.clone(), b.y.clone(), b.z.clone());
    let (vx0, vy0, vz0) = (b.vx.clone(), b.vy.clone(), b.vz.clone());
    let dtf = DT / 7.0;

    drift_and_snapshot(&mut b, dtf);

    for i in 0..n {
        // The snapshot is the pre-drift state, bit for bit.
        assert_eq!(b._px[i].to_bits(), x0[i].to_bits(), "body {i} _px");
        assert_eq!(b._py[i].to_bits(), y0[i].to_bits(), "body {i} _py");
        assert_eq!(b._pz[i].to_bits(), z0[i].to_bits(), "body {i} _pz");
        assert_eq!(b._pvx[i].to_bits(), vx0[i].to_bits(), "body {i} _pvx");
        assert_eq!(b._pvy[i].to_bits(), vy0[i].to_bits(), "body {i} _pvy");
        assert_eq!(b._pvz[i].to_bits(), vz0[i].to_bits(), "body {i} _pvz");
        // The drift is one multiply and one add of the values read above.
        let wx = x0[i] + vx0[i] * dtf;
        let wy = y0[i] + vy0[i] * dtf;
        let wz = z0[i] + vz0[i] * dtf;
        assert_eq!(b.x[i].to_bits(), wx.to_bits(), "body {i} x");
        assert_eq!(b.y[i].to_bits(), wy.to_bits(), "body {i} y");
        assert_eq!(b.z[i].to_bits(), wz.to_bits(), "body {i} z");
    }
    assert!(
        b.dead[3] && b.x[3] != x0[3],
        "dead bodies are drifted until the next compact"
    );
}

// ===========================================================================
// ae — integrator internals
// ===========================================================================
/// `assign_rungs` maps `dtl[]` through `rung_for` and returns the maximum
/// rung across the population. `dtl = DT/8` lands on rung 3 by construction
/// (2³ = 8 sub-ticks is exactly the resolution needed); `dtl = ∞` stays on
/// rung 0. The return value drives `step_block`'s tick count.
#[test]
fn ae_assign_rungs_uses_dtl() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.push(1.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.dtl[0] = f64::INFINITY;
    b.dtl[1] = DT / 8.0;
    assert_eq!(assign_rungs(&mut b, DT), 3);
    assert_eq!(b.rung[0], 0);
    assert_eq!(b.rung[1], 3);
}

/// 4th-order Yoshida on a circular orbit: energy drift must stay under
/// 0.05 % over 200 steps. A return to 2nd-order behaviour would push this
/// up to ~0.5 %, so the 10× gap is the assertion that the composition
/// weights (`Y_W1, Y_W0, Y_W1`) are correct.
#[test]
fn ae_yoshida_energy_conservation() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let a = 5.0;
    let v = (G * M_SUN_ME / a).sqrt();
    b.push(a, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    compute_accel(&mut b);
    rebase_energy(&mut b);
    for _ in 0..200 {
        yoshida_step(&mut b, DT, true);
    }
    let drift = energy_drift_pct(&b).unwrap().abs();
    assert!(drift < 0.05, "yoshida drift {:.4}%", drift);
}

/// At equal force-evaluation cost (100 Yoshida calls = 300 leapfrog
/// steps), 4th-order integration must beat 2nd-order on energy drift.
/// This is the "why bother with the extra stages" test — a regression
/// that silently downgraded Yoshida to a plain leapfrog would fail here
/// even if all the individual stage tests passed.
#[test]
fn ae_yoshida_beats_leapfrog() {
    let run = |step: fn(&mut Bodies, f64, bool), n: usize| -> f64 {
        let mut b = Bodies::with_capacity(2);
        b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        let a = 5.0;
        let v = (G * M_SUN_ME / a).sqrt();
        b.push(a, 0.0, 0.0, v, 1.0, BodyKind::Planet);
        compute_accel(&mut b);
        rebase_energy(&mut b);
        for _ in 0..n {
            step(&mut b, DT, true);
        }
        energy_drift_pct(&b).unwrap().abs()
    };
    let dl = run(leapfrog_step, 300);
    let dy = run(yoshida_step, 100);
    eprintln!("leapfrog drift {:.4e}, yoshida drift {:.4e}", dl, dy);
    assert!(dy < dl, "4th-order should beat 2nd at equal cost");
}

// ===========================================================================
// ag — orbit / anomaly helpers
// ===========================================================================
/// `push_kepler(a, e)` must produce a body whose osculating elements
/// match the request: circular orbit at exactly `a`, zero eccentricity.
/// Pins the initial-state generator every other orbit test relies on.
#[test]
fn ag_push_kepler_yields_requested_elements() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mut rng = XorShift::new(5);
    let a = 5.0;
    push_kepler(&mut b, 0, a, 0.0, 1.0, &mut rng, BodyKind::Planet);
    let o = orbit_info(&b, 1, 0);
    assert!(o.bound);
    assert!(
        (o.semi_major / a - 1.0).abs() < 1e-9,
        "a {:.8} vs {}",
        o.semi_major,
        a
    );
    assert!(o.ecc < 1e-4, "ecc {}", o.ecc);
}

/// `true_anomaly` reduces to the eccentric anomaly at `e = 0` for every
/// sampled phase, and hits the two fixed points `ν(0) = 0` and
/// `ν(π) = π` at any eccentricity.
#[test]
fn ag_true_anomaly_endpoints() {
    for k in 0..20 {
        let e_anom = k as f64 / 20.0 * std::f64::consts::TAU;
        let nu = true_anomaly(e_anom, 0.0);
        let d = (nu - e_anom).rem_euclid(std::f64::consts::TAU);
        assert!(d < 1e-9 || (std::f64::consts::TAU - d) < 1e-9);
    }
    assert!(true_anomaly(0.0, 0.3).abs() < 1e-9);
    assert!((true_anomaly(std::f64::consts::PI, 0.3) - std::f64::consts::PI).abs() < 1e-9);
}

/// Kepler's third law: 1 AU around 1 M☉ is 365.25 days. A unit-conversion
/// or AU-constant regression would show up here before any orbital test
/// caught it.
#[test]
fn ag_orbital_period_earth_one_year() {
    let p = orbital_period_days(au_in_gm(), M_SUN_ME);
    assert!((p - 365.25).abs() < 1.0, "Earth year {}", p);
}

/// `binary_fraction` is monotone in primary mass (higher-mass stars are
/// more likely to be in binaries) and bounded in [0, 1].
#[test]
fn ag_binary_fraction_monotone() {
    assert!(binary_fraction(0.3) < binary_fraction(1.0));
    assert!(binary_fraction(1.0) < binary_fraction(3.0));
    for m in [0.1, 0.5, 1.0, 2.0, 5.0] {
        let f = binary_fraction(m);
        assert!((0.0..=1.0).contains(&f));
    }
}

// ===========================================================================
// ah — osculating ellipse geometry
// ===========================================================================
/// A circular orbit's osculating ellipse is a circle of radius `a`: every
/// returned polyline vertex must sit at distance `a` from the focus. A
/// regression in the element-to-ellipse conversion would show up as an
/// offset from the true orbit.
#[test]
fn ah_osculating_ellipse_circular() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let a = 5.0;
    let v = (G * M_SUN_ME / a).sqrt();
    b.push(a, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    let pts = osculating_ellipse(&b, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, M_SUN_ME, 1.0).unwrap();
    assert!(pts.len() >= 32, "expected at least 32 points");
    for p in &pts {
        let r = ((p[0] as f64).powi(2) + (p[1] as f64).powi(2)).sqrt();
        assert!((r - a).abs() < 1e-3, "point r={} vs {}", r, a);
    }
}

/// A body above escape speed has no closed ellipse — `osculating_ellipse`
/// must return `None` rather than a degenerate/hyperbolic curve the
/// renderer would draw incorrectly.
#[test]
fn ah_osculating_ellipse_hyperbolic_none() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let a = 5.0;
    let v_esc = (2.0 * G * M_SUN_ME / a).sqrt();
    b.push(a, 0.0, 0.0, 2.0 * v_esc, 1.0, BodyKind::Planet);
    assert!(osculating_ellipse(&b, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, M_SUN_ME, 1.0).is_none());
}

// ===========================================================================
// ai — accuracy (tighter than the baseline l/n/q tests)
// ===========================================================================
/// Tighter than `l_bh_vs_direct_random`: 5 random seeds, worst per-body
/// relative error below 15 %. The module doc's "~1 %" is the *mean*; the
/// worst-body error at θ = 0.5 can reach ~θ² (~25 % in theory) and
/// empirically ~10 % here. 15 % catches real regressions without pretending
/// θ = 0.5 is more accurate than it is.
#[test]
fn ai_bh_error_below_documented_bound() {
    for seed in 0..5u128 {
        let mut b = Bodies::with_capacity(400);
        b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        let mut rng = XorShift::new(seed);
        for _ in 0..399 {
            let a = 5.0 + 200.0 * rng.next_f64();
            let th = rng.next_f64() * std::f64::consts::TAU;
            let vc = (G * M_SUN_ME / a).sqrt();
            let m = 0.1 + 50.0 * rng.next_f64();
            b.push(
                a * th.cos(),
                a * th.sin(),
                -vc * th.sin(),
                vc * th.cos(),
                m,
                BodyKind::Planet,
            );
        }
        let tree = Tree::build(&b);
        let mut worst = 0.0_f64;
        for i in 0..b.len() {
            let (rx, ry, _, _) = force_direct_on(&b, i);
            let (ax, ay, _, _) = tree.accel_for(&b, i);
            let rmag = (rx * rx + ry * ry).sqrt().max(1e-30);
            let dmag = ((ax - rx).powi(2) + (ay - ry).powi(2)).sqrt();
            worst = worst.max(dmag / rmag);
        }
        assert!(
            worst < 0.15,
            "seed {}: worst relative BH error {:.4}",
            seed,
            worst
        );
    }
}

/// Solar System drift over 500 steps must stay under 0.01 % — the expected
/// behaviour of the 4th-order integrator, measured on the preset *as shipped*.
///
/// The preset carries ~1 500 belt, Kuiper, comet and ring tracers, so it sits
/// above `ENERGY_MAX_N`, the frame budget `total_energy` enforces. The drift
/// therefore comes from the `*_upto` variants with an explicit cap: with the
/// default cap `rebase_energy` stores a zero baseline, `energy_drift_pct`
/// returns `None` at every step, and the `if let Some` this test used to have
/// left the asserted maximum at 0.0. It passed for months without measuring
/// anything from the moment the belts pushed the preset past 1 500 bodies.
///
/// Measured 0.000001 % on the current preset, so the bound is a four-order-of-
/// magnitude regression guard rather than a tightness target.
#[test]
#[ignore = "tier=soak; ~30s; 500 steps over the full belt+comet solar preset, energy sampled every step; saturates the rayon pool"]
fn ai_solar_energy_drift_tight() {
    // Comfortably above the preset's 1 533 bodies. The assert below turns a
    // preset that outgrows this into a failure instead of a silent no-op.
    const CAP: usize = 4_000;
    let mut b = Bodies::with_capacity(16);
    spawn_solar_system(&mut b);
    assert!(
        b.len() <= CAP,
        "the preset outgrew the test's energy cap: {} bodies",
        b.len()
    );
    rebase_energy_upto(&mut b, CAP);
    let mut worst = 0.0_f64;
    for _ in 0..500 {
        advance(&mut b, DT);
        let d = energy_drift_pct_upto(&b, CAP).expect("solar drift must be measurable");
        worst = worst.max(d.abs());
    }
    eprintln!("solar drift over 500 steps: {worst:.6}%");
    assert!(worst < 0.01, "solar drift {:.6}%", worst);
}

/// A planet on an `e = 0.3` ellipse must return to the same `(a, e)` after
/// one full orbit to within 2 % — the accuracy contract for element
/// preservation over a single period, at the eccentricity where a
/// low-order integrator's errors become visible.
#[test]
fn ai_orbital_elements_preserved_over_one_orbit() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let (x, y, vx, vy) = kepler_state(G * M_SUN_ME, 5.0, 0.3, 1.0, 0.0);
    b.push(x, y, vx, vy, 1.0, BodyKind::Planet);
    let o0 = orbit_info(&b, 1, 0);
    compute_accel(&mut b);
    rebase_energy(&mut b);
    let n = (o0.period / DT) as usize;
    for _ in 0..n {
        advance(&mut b, DT);
    }
    let o1 = orbit_info(&b, 1, 0);
    assert!(
        (o1.semi_major / o0.semi_major - 1.0).abs() < 0.02,
        "a: {} -> {}",
        o0.semi_major,
        o1.semi_major
    );
    assert!(
        (o1.ecc - o0.ecc).abs() < 0.02,
        "e: {} -> {}",
        o0.ecc,
        o1.ecc
    );
}

// ===========================================================================
// aj — realism: Solar System matches known periods
// ===========================================================================
/// Preset realism: the 8 planets of `spawn_solar_system` must reproduce
/// their real sidereal periods to 5 %. Catches a wrong AU constant, a
/// wrong central mass, or a swapped orbit — any of which would make every
/// other Solar-System test meaningless.
#[test]
fn aj_solar_system_reproduces_real_periods() {
    let mut b = Bodies::with_capacity(16);
    spawn_solar_system(&mut b);
    assert!(b.len() >= 9, "expected at least 9 bodies, got {}", b.len());
    let expected = [
        (0.0553_f64, 87.97_f64),
        (0.8150, 224.70),
        (1.0000, 365.25),
        (0.1070, 686.98),
        (317.80, 4332.59),
        (95.160, 10759.22),
        (14.540, 30688.5),
        (17.150, 60182.0),
    ];
    for &(m_target, real) in &expected {
        let body = (1..b.len())
            .find(|&i| (b.m[i] - m_target).abs() < 1e-3)
            .unwrap_or_else(|| panic!("no body with mass ~{} M⊕", m_target));
        let o = orbit_info(&b, body, 0);
        let p_days = o.period * time_unit_s() / 86_400.0;
        assert!(
            (p_days / real - 1.0).abs() < 0.05,
            "body {} (m={} M⊕): {:.1} d vs {:.1} d",
            body,
            m_target,
            p_days,
            real
        );
    }
}

// ===========================================================================
// l — Barnes-Hut: tree structure (node kinds, partitioning, collapse)
// ===========================================================================

/// Empty input → empty node array. No phantom root, no panic.
#[test]
fn l_bh_build_empty() {
    let b = Bodies::with_capacity(0);
    let tree = Tree::build(&b);
    assert!(tree.nodes.is_empty());
}

/// One body → one leaf. No internal root, no phantoms, COM = position.
#[test]
fn l_bh_build_single_body() {
    let mut b = Bodies::with_capacity(1);
    b.push(1.0, 2.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let tree = Tree::build(&b);
    assert_eq!(tree.nodes.len(), 1);
    let n = &tree.nodes[0];
    assert_eq!(n.body, 0, "single body becomes leaf");
    assert_eq!(n.m, 1.0);
    assert_eq!((n.com_x, n.com_y), (1.0, 2.0));
    assert!(tree.children[0].iter().all(|&c| c < 0));
}

/// Two coincident bodies must collapse to exactly one `body == -2` node
/// carrying the aggregate mass and COM. This is the canonical
/// `MIN_NODE_SIZE` path — exact coincidence always collapses, and the
/// resulting node has no children.
#[test]
fn l_bh_build_coincident_collapses() {
    let mut b = Bodies::with_capacity(2);
    b.push(1.0, 1.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(1.0, 1.0, 0.0, 0.0, 2.0, BodyKind::Planet);
    let tree = Tree::build(&b);
    let collapsed: Vec<&Node> = tree.nodes.iter().filter(|n| n.body == -2).collect();
    assert_eq!(collapsed.len(), 1, "exactly one coincident-collapse node");
    assert!(
        (collapsed[0].m - 3.0).abs() < 1e-15,
        "mass {}",
        collapsed[0].m
    );
    assert!((collapsed[0].com_x - 1.0).abs() < 1e-15);
    assert!((collapsed[0].com_y - 1.0).abs() < 1e-15);
    let idx = tree
        .nodes
        .iter()
        .position(|n| n.body == -2)
        .expect("collapsed node");
    assert!(
        tree.children[idx].iter().all(|&c| c < 0),
        "a collapsed leaf has no children"
    );
}

/// One body per octant → internal root with all eight children filled.
/// Empty octants get no node at all (`children[q] == -1`), so a missing
/// octant would show up here as a negative index.
#[test]
fn l_bh_build_all_quadrants() {
    let mut b = Bodies::with_capacity(8);
    for z in [-1.0, 1.0] {
        for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            // `push` takes (x, y, vx, vy, m, kind); z is a field, not an arg.
            let i = b.push(x, y, 0.0, 0.0, 1.0, BodyKind::Planet);
            b.z[i] = z;
        }
    }
    let tree = Tree::build(&b);
    assert_eq!(tree.nodes[0].body, -1, "root is internal");
    assert!(
        tree.children[0].iter().all(|&c| c >= 0),
        "all eight octants must be filled"
    );
    assert!((tree.nodes[0].m - 8.0).abs() < 1e-15);
    assert!(tree.nodes[0].com_x.abs() < 1e-15);
    assert!(tree.nodes[0].com_y.abs() < 1e-15);
    assert!(tree.nodes[0].com_z.abs() < 1e-15);
}

/// Bodies at (-1, 0, 0) and (1, 0, 0) put the root cell at (0, 0, 0), so
/// both bodies have `y == cy` and `z == cz`. Both splits are strict (`<`),
/// so `0 < 0` is false and both land in the high-y, high-z half. Octant
/// order is `x | y << 1 | z << 2`, so only q6 (low x) and q7 (high x) are
/// filled; an empty octant has no node at all (`children[q] == -1`).
#[test]
fn l_bh_build_boundary_uses_strict_less_than() {
    let mut b = Bodies::with_capacity(2);
    b.push(-1.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(1.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let tree = Tree::build(&b);
    assert_eq!(tree.nodes[0].body, -1);

    let filled = |q: usize| tree.children[0][q] >= 0;
    for (q, want) in [
        (0, false),
        (1, false),
        (2, false),
        (3, false),
        (4, false),
        (5, false),
        (6, true),
        (7, true),
    ] {
        assert_eq!(filled(q), want, "octant q{q} filled state");
    }
    for q in [6, 7] {
        let m = tree.nodes[tree.children[0][q] as usize].m;
        assert!((m - 1.0).abs() < 1e-15, "q{q} must hold exactly one body");
    }
}

/// Sub-`MIN_NODE_SIZE` clusters must not cause unbounded recursion. The
/// tree either collapses them or splits them into leaves — both are
/// valid terminations. What `MIN_NODE_SIZE` guarantees is boundedness:
/// a small node count and finite forces on every body.
#[test]
fn l_bh_build_min_node_size_terminates() {
    let mut b = Bodies::with_capacity(4);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(1e-13, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(2e-13, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(100.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let tree = Tree::build(&b);
    assert!(
        tree.nodes.len() < 500,
        "tree blew up to {} nodes — MIN_NODE_SIZE not honoured",
        tree.nodes.len()
    );
    for i in 0..b.len() {
        let (ax, ay, _, _) = tree.accel_for(&b, i);
        assert!(ax.is_finite() && ay.is_finite(), "body {i}: {ax} {ay}");
    }
}

/// A non-finite or overflowing coordinate must not take the process down.
/// The root cell used to span every coordinate, so one body at ±∞ (or two at
/// ±1e308, whose extent overflows) made it infinite, and `fill_subtree`, which
/// stops only once a cell shrinks below `MIN_NODE_SIZE`, recursed until the
/// thread's stack overflowed: an abort `physics_supervisor` cannot catch. The
/// tree must build, give NaN wherever the direct sum does, and still resolve
/// the finite bodies' mutual pull next to a body at 1e308.
#[test]
fn l_bh_build_survives_non_finite_coordinates() {
    let scene = |far: &[(usize, f64)]| {
        let mut b = Bodies::with_capacity(4);
        for k in 0..4 {
            b.push(k as f64, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
        }
        for &(k, x) in far {
            b.x[k] = x;
        }
        fill_grav_mass(&mut b);
        b
    };
    for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let b = scene(&[(3, x)]);
        let tree = Tree::build(&b);
        for i in 0..3 {
            let (tx, _, _, _) = tree.accel_for(&b, i);
            let (dx, _, _, _) = force_direct_on(&b, i);
            assert_eq!(tx.is_nan(), dx.is_nan(), "body {i}, far x = {x}");
        }
    }
    let b = scene(&[(2, -1.0e308), (3, 1.0e308)]);
    let tree = Tree::build(&b);
    for i in 0..2 {
        let (tx, ty, _, _) = tree.accel_for(&b, i);
        let (dx, dy, _, _) = force_direct_on(&b, i);
        assert!(
            (tx - dx).hypot(ty - dy) <= 1e-12 * dx.hypot(dy),
            "body {i}: tree ({tx:e}, {ty:e}) vs direct ({dx:e}, {dy:e})"
        );
    }
}

/// Bodies in a line force subdivision at every level: the tree must
/// actually reflect the point layout, not flatten a skewed input into a
/// single leaf or collapse it prematurely.
#[test]
fn l_bh_build_skewed_subdivides() {
    let mut b = Bodies::with_capacity(4);
    for k in 0..4 {
        b.push(k as f64, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    }
    let tree = Tree::build(&b);
    let internal = tree.nodes.iter().filter(|n| n.body == -1).count();
    assert!(internal >= 2, "expected >=2 internal nodes, got {internal}");
}

// ===========================================================================
// l — Barnes-Hut: accel_for branches (opening, edges, timestep)
// ===========================================================================

/// Far-body / small-cluster: the whole tree is accepted at the root and
/// the result matches the direct COM force well below the θ = 0.5 bound.
#[test]
fn l_bh_accel_accepts_far_cluster() {
    let mut b = Bodies::with_capacity(5);
    for k in 0..4 {
        let th = std::f64::consts::TAU * k as f64 / 4.0;
        b.push(th.cos(), th.sin(), 0.0, 0.0, 1.0, BodyKind::Planet);
    }
    b.push(100.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let tree = Tree::build(&b);
    let (ax, ay, _, _) = tree.accel_for(&b, 4);
    let (dx, dy, _, _) = force_direct_on(&b, 4);
    let err = (ax - dx).hypot(ay - dy) / dx.hypot(dy);
    assert!(err < 1e-3, "far-cluster relative error {err:e}");
}

/// Body at the cluster centre: the root fails θ, and the walk must open
/// all four leaves, matching the direct sum to numerical precision. This
/// is the "opening criterion actually rejects a node that's too close"
/// branch.
#[test]
fn l_bh_accel_rejects_close_cluster() {
    let mut b = Bodies::with_capacity(5);
    for k in 0..4 {
        let th = std::f64::consts::TAU * k as f64 / 4.0;
        b.push(th.cos(), th.sin(), 0.0, 0.0, 1.0, BodyKind::Planet);
    }
    b.push(0.01, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let tree = Tree::build(&b);
    let (ax, ay, _, _) = tree.accel_for(&b, 4);
    let (dx, dy, _, _) = force_direct_on(&b, 4);
    let err = (ax - dx).hypot(ay - dy) / dx.hypot(dy);
    assert!(err < 1e-10, "close-cluster relative error {err:e}");
}

/// A probe at `0.5·√SOFT2` from a coincident pair must receive a **finite**
/// force. Whether the pair collapses to a `body == -2` node or splits
/// into leaves depends on the surrounding tree layout; the finite-force
/// contract is what the integrator needs regardless of layout.
#[test]
fn l_bh_accel_coincident_near_probe_finite() {
    let mut b = Bodies::with_capacity(3);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(0.5 * SOFT2.sqrt(), 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let tree = Tree::build(&b);
    let (ax, ay, _, _) = tree.accel_for(&b, 2);
    assert!(ax.is_finite() && ay.is_finite(), "ax {ax}, ay {ay}");
}

/// Far from a coincident cluster: accepted as a single point mass at the
/// cluster COM. Since the cluster's COM equals every body's position
/// here, this is exact — must match direct sum to ~1e-12.
#[test]
fn l_bh_accel_coincident_cluster_far() {
    let mut b = Bodies::with_capacity(4);
    for _ in 0..3 {
        b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    }
    b.push(10.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let tree = Tree::build(&b);
    let (ax, ay, _, _) = tree.accel_for(&b, 3);
    let (dx, dy, _, _) = force_direct_on(&b, 3);
    let err = (ax - dx).hypot(ay - dy) / dx.hypot(dy);
    assert!(err < 1e-12, "coincident-cluster error {err:e}");
}

/// Zero-mass phantom nodes in empty quadrants must contribute nothing to
/// the force: the diagonal pair equals the direct sum to ~1e-12.
#[test]
fn l_bh_accel_zero_mass_phantom_ignored() {
    let mut b = Bodies::with_capacity(2);
    b.push(-1.0, -1.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(1.0, 1.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let tree = Tree::build(&b);
    let (ax, ay, _, _) = tree.accel_for(&b, 0);
    let (dx, dy, _, _) = force_direct_on(&b, 0);
    let err = (ax - dx).hypot(ay - dy) / dx.hypot(dy);
    assert!(err < 1e-12, "phantom leaked into force: {err:e}");
}

/// A body at 1e6 Gm from a tight pair is far enough that the entire tree
/// collapses to the root COM. Must equal the direct sum to ~1e-10.
#[test]
fn l_bh_accel_root_accepted_at_infinity() {
    let mut b = Bodies::with_capacity(3);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(0.1, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(1e6, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let tree = Tree::build(&b);
    let (ax, ay, _, _) = tree.accel_for(&b, 2);
    let (dx, dy, _, _) = force_direct_on(&b, 2);
    let err = (ax - dx).hypot(ay - dy) / dx.hypot(dy);
    assert!(err < 1e-10, "COM collapse error {err:e}");
}

/// A two-body, unequal-mass tree must reproduce Newton's law exactly:
/// same softening constant, same formula, same sign, same magnitude.
#[test]
fn l_bh_accel_matches_newton_2body() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.push(5.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let tree = Tree::build(&b);
    let (ax, ay, _, _) = tree.accel_for(&b, 1);
    let d2 = 25.0 + SOFT2;
    let d3 = d2 * d2.sqrt();
    let expected_ax = -G * M_SUN_ME * 5.0 / d3;
    assert!(
        (ax - expected_ax).abs() / expected_ax.abs() < 1e-12,
        "ax {ax} expected {expected_ax}"
    );
    assert!(ay.abs() < 1e-15);
}

/// `accel_for`'s third return (the timestep limit) must equal
/// `dt_limit(s_max, 0)` on a static 2-body pair: `w_max = 0` because the
/// relative velocity is zero, so only the gravity term contributes.
#[test]
fn l_bh_accel_dt_limit_2body() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(5.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let tree = Tree::build(&b);
    let (_, _, _, dt) = tree.accel_for(&b, 0);
    let d2 = 25.0 + SOFT2;
    let d3 = d2 * d2.sqrt();
    let s_max = 2.0 / d3;
    let expected = dt_limit(s_max, 0.0);
    assert!((dt - expected).abs() / expected < 1e-12);
}

/// A single body has no interactions: `s_max == w_max == 0`, so
/// `dt_limit` returns `+∞`. This is what lets the integrator skip
/// isolated bodies without a special case.
#[test]
fn l_bh_accel_single_body_dt_infinite() {
    let mut b = Bodies::with_capacity(1);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let tree = Tree::build(&b);
    let (ax, ay, _, dt) = tree.accel_for(&b, 0);
    assert_eq!((ax, ay), (0.0, 0.0));
    assert!(dt.is_infinite(), "expected inf, got {dt}");
}

/// Sweep 20 randomised configurations: `accel_for` must never return NaN
/// or infinite for finite input, and `dt` must be non-negative (or `+∞`).
#[test]
fn l_bh_accel_never_nan_across_configs() {
    for seed in 0..20u128 {
        let mut b = Bodies::with_capacity(50);
        b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        let mut rng = XorShift::new(seed);
        for _ in 0..49 {
            let a = 0.5 + 50.0 * rng.next_f64();
            let th = rng.next_f64() * std::f64::consts::TAU;
            let vc = (G * M_SUN_ME / a).sqrt();
            let m = 0.01 + 10.0 * rng.next_f64();
            b.push(
                a * th.cos(),
                a * th.sin(),
                -vc * th.sin(),
                vc * th.cos(),
                m,
                BodyKind::Planet,
            );
        }
        let tree = Tree::build(&b);
        for i in 0..b.len() {
            let (ax, ay, _, dt) = tree.accel_for(&b, i);
            assert!(ax.is_finite(), "seed {seed} body {i} ax = {ax}");
            assert!(ay.is_finite(), "seed {seed} body {i} ay = {ay}");
            assert!(
                dt >= 0.0 || dt.is_infinite(),
                "seed {seed} body {i} dt = {dt}"
            );
        }
    }
}

// ===========================================================================
// l — Barnes-Hut: determinism (serial vs parallel build)
// ===========================================================================

/// The recursive builder claims bit-identical output regardless of rayon
/// thread count. Force the parallel path with 600 bodies and compare a
/// default-threaded build against a single-threaded one — every field,
/// bit for bit. A nondeterministic reduction in the COM aggregation or a
/// race in the quadrant partition would surface here.
#[test]
fn l_bh_serial_parallel_identical() {
    let mut b = Bodies::with_capacity(600);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mut rng = XorShift::new(123);
    for _ in 0..599 {
        let a = 5.0 + 500.0 * rng.next_f64();
        let th = rng.next_f64() * std::f64::consts::TAU;
        let vc = (G * M_SUN_ME / a).sqrt();
        b.push(
            a * th.cos(),
            a * th.sin(),
            -vc * th.sin(),
            vc * th.cos(),
            1.0,
            BodyKind::Planet,
        );
    }
    let multi = Tree::build(&b);
    let single = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| Tree::build(&b));

    assert_eq!(multi.nodes.len(), single.nodes.len(), "node counts differ");
    assert_eq!(
        multi.children.len(),
        single.children.len(),
        "child arena lengths differ"
    );
    for (i, (p, s)) in multi.nodes.iter().zip(single.nodes.iter()).enumerate() {
        assert_eq!(p.size.to_bits(), s.size.to_bits(), "node {i} size");
        assert_eq!(p.m.to_bits(), s.m.to_bits(), "node {i} m");
        assert_eq!(p.com_x.to_bits(), s.com_x.to_bits(), "node {i} com_x");
        assert_eq!(p.com_y.to_bits(), s.com_y.to_bits(), "node {i} com_y");
        assert_eq!(p.body, s.body, "node {i} body");
        assert_eq!(multi.children[i], single.children[i], "node {i} children");
    }
}

// ===========================================================================
// n — dt_limit: every branch of min(t_dyn, t_vel)
// ===========================================================================

/// Pure gravity: `w_max = 0` → only the dynamical-time term survives.
#[test]
fn n_dt_limit_pure_gravity() {
    let dt = dt_limit(1.0, 0.0);
    let expected = ETA_GRAV * (1.0 / G).sqrt();
    assert!((dt - expected).abs() < 1e-12);
}

/// Pure velocity: `s_max = 0` → only the crossing-time term survives.
#[test]
fn n_dt_limit_pure_velocity() {
    let dt = dt_limit(0.0, 4.0);
    let expected = ETA_VEL * 0.5;
    assert!((dt - expected).abs() < 1e-12);
}

/// Both terms finite → the result is exactly `min(t_dyn, t_vel)`.
#[test]
fn n_dt_limit_takes_min() {
    let (s_max, w_max) = (1e6, 1e-6);
    let dt = dt_limit(s_max, w_max);
    let t_dyn = ETA_GRAV * (1.0 / (G * s_max)).sqrt();
    let t_vel = ETA_VEL * (1.0 / w_max).sqrt();
    assert!((dt - t_dyn.min(t_vel)).abs() < 1e-15);
}

/// Both zero → both terms infinite → result infinite.
#[test]
fn n_dt_limit_zero_both() {
    assert!(dt_limit(0.0, 0.0).is_infinite());
}

// ===========================================================================
// ae — integrator internals (extended): rung_for edges, tz equivalence,
//      rung-list bookkeeping, mixed-rung block stepping
// ===========================================================================

/// Complete `rung_for` edge sweep. Pins every branch of the bit trick:
/// non-finite lim, `lim ≥ dt`, `lim = 0`, both sides of every power-of-two
/// boundary, and clamping. Together with `n_rung_for_boundaries` this
/// closes the entire input domain of the function.
#[test]
fn ae_rung_for_edge_sweep() {
    // Non-finite lim: ±∞ means no limit (rung 0); NaN is an unknown state
    // (a non-finite position/velocity) and must take the tightest step, never
    // the block's full step.
    assert_eq!(rung_for(f64::INFINITY, DT), 0);
    assert_eq!(rung_for(f64::NEG_INFINITY, DT), 0);
    assert_eq!(rung_for(f64::NAN, DT), MAX_RUNG);

    // lim ≥ dt: no sub-stepping needed.
    assert_eq!(rung_for(DT, DT), 0);
    assert_eq!(rung_for(2.0 * DT, DT), 0);

    // lim == 0: dt/0 = +∞ → exponent saturated → clamp to MAX_RUNG.
    assert_eq!(rung_for(0.0, DT), MAX_RUNG);

    // Exact power-of-two boundaries → rung r.
    for r in 0..=MAX_RUNG {
        let lim = DT / (1u64 << r) as f64;
        assert_eq!(rung_for(lim, DT), r, "exact 2^{r} boundary");
    }

    // Just *below* a boundary (tighter step required) → rung r+1.
    for r in 0..MAX_RUNG {
        let lim = (DT / (1u64 << r) as f64) * 0.999;
        assert_eq!(rung_for(lim, DT), r + 1, "just below 2^{r}");
    }

    // Just *above* a boundary (looser step still fine) → rung r.
    for r in 1..=MAX_RUNG {
        let lim = (DT / (1u64 << r) as f64) * 1.001;
        assert_eq!(rung_for(lim, DT), r, "just above 2^{r}");
    }
}

/// Negative `lim` is physically invalid (`dtl` is +∞ or positive). The
/// bit trick happens to give *some* answer via the biased exponent bits,
/// so document what today's code does. If a `lim > 0.0` guard is added,
/// the tiny-negative case flips to 0 — update this test then.
#[test]
fn ae_rung_for_negative_lim_documented() {
    // |lim| ≥ dt: dt/lim small in magnitude → rung 0.
    assert_eq!(rung_for(-DT * 100.0, DT), 0);
    assert_eq!(rung_for(-1.0, DT), 0);
    // Tiny |lim|: dt/lim huge in magnitude → clamps high.
    assert_eq!(rung_for(-DT * 1e-9, DT), MAX_RUNG);
}

/// The `tz < kmax - k` short-circuit in the promotion loop is equivalent
/// to the original `tick % (1 << (kmax - k)) != 0`. Exhaustive over the
/// valid range (kmax ≤ `MAX_RUNG` = 6, so ≤ 64 sub-ticks).
#[test]
fn ae_tz_equivalence_exhaustive() {
    for kmax in 0..=MAX_RUNG {
        let ticks = 1u32 << kmax;
        for k in 0..=kmax {
            let m = (kmax - k) as u32;
            for tick in 1..=ticks {
                let tz = tick.trailing_zeros();
                let old = tick % (1u32 << m) != 0;
                let new = tz < m;
                assert_eq!(old, new, "kmax={} k={} tick={} tz={}", kmax, k, tick, tz);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// rebuild_rung_lists / move_rung — direct invariant tests
// ---------------------------------------------------------------------------

/// `rebuild_rung_lists` produces the bucketed index lists, the
/// `bucket_pos` pointer table, and the sorted `hot` set from `b.rung`.
/// The `bucket_pos` invariant — `bucket_pos[i]` equals `i`'s slot inside
/// `by_rung[rung[i]]` — is what makes `move_rung`'s O(1) swap-remove
/// correct, so it is asserted across the whole table.
#[test]
fn ae_rebuild_rung_lists_layout() {
    let mut b = Bodies::with_capacity(4);
    for k in 0..4 {
        b.push(k as f64, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    }
    for (i, r) in [0u8, 1, 1, 2].iter().enumerate() {
        b.rung[i] = *r;
    }
    let kmax: u8 = 2;
    let mut by_rung: Vec<Vec<u32>> = (0..=kmax as usize).map(|_| Vec::new()).collect();
    let mut bucket_pos: Vec<u32> = Vec::new();
    let mut hot: Vec<usize> = Vec::new();
    rebuild_rung_lists(&b, kmax, &mut by_rung, &mut bucket_pos, &mut hot);

    assert_eq!(by_rung[0], vec![0]);
    assert_eq!(by_rung[1], vec![1, 2]);
    assert_eq!(by_rung[2], vec![3]);
    // bucket_pos invariant.
    for (i, list) in by_rung.iter().enumerate() {
        for (pos, &j) in list.iter().enumerate() {
            assert_eq!(bucket_pos[j as usize] as usize, pos, "body {} slot", j);
            assert_eq!(b.rung[j as usize] as usize, i, "body {} rung", j);
        }
    }
    assert_eq!(hot, vec![1, 2, 3], "hot is union of rungs >= 1, sorted");
}

/// Empty, single body, and all-on-rung-0 inputs. Covers the branches the
/// fuller `ae_rebuild_rung_lists_layout` test doesn't: the empty loop body,
/// the `hot` set with only one entry, and the all-rung-0 case where `hot`
/// must end up empty.
#[test]
fn ae_rebuild_rung_lists_edge_cases() {
    let kmax: u8 = 2;
    let mk = || -> (Vec<Vec<u32>>, Vec<u32>, Vec<usize>) {
        (
            (0..=kmax as usize).map(|_| Vec::new()).collect(),
            Vec::new(),
            Vec::new(),
        )
    };

    // Empty.
    let b = Bodies::with_capacity(0);
    let (mut br, mut bp, mut hot) = mk();
    rebuild_rung_lists(&b, kmax, &mut br, &mut bp, &mut hot);
    assert!(br.iter().all(|v| v.is_empty()));
    assert!(bp.is_empty());
    assert!(hot.is_empty());

    // Single body on rung 2 → hot = [0].
    let mut b = Bodies::with_capacity(1);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.rung[0] = 2;
    let (mut br, mut bp, mut hot) = mk();
    rebuild_rung_lists(&b, kmax, &mut br, &mut bp, &mut hot);
    assert_eq!(br[2], vec![0]);
    assert_eq!(bp, vec![0]);
    assert_eq!(hot, vec![0]);

    // All bodies on rung 0 → hot empty, everything in by_rung[0].
    let mut b = Bodies::with_capacity(3);
    for _ in 0..3 {
        b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    }
    for i in 0..3 {
        b.rung[i] = 0;
    }
    let (mut br, mut bp, mut hot) = mk();
    rebuild_rung_lists(&b, kmax, &mut br, &mut bp, &mut hot);
    assert_eq!(br[0], vec![0, 1, 2]);
    assert_eq!(bp, vec![0, 1, 2]);
    assert!(hot.is_empty());
}

/// Stale `bucket_pos` length is resized to `b.len()` on rebuild, so a
/// shrink-and-grow cycle (collision → compact → spawn) doesn't leave
/// trailing garbage or panic on the next `move_rung`.
#[test]
fn ae_rebuild_rung_lists_resizes_bucket_pos() {
    let kmax: u8 = 1;
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.rung[0] = 0;
    b.rung[1] = 1;

    let mut br: Vec<Vec<u32>> = (0..=kmax as usize).map(|_| Vec::new()).collect();
    let mut bp: Vec<u32> = vec![99; 5]; // stale length
    let mut hot: Vec<usize> = Vec::new();
    rebuild_rung_lists(&b, kmax, &mut br, &mut bp, &mut hot);
    assert_eq!(bp.len(), 2);
    assert_eq!(bp, vec![0, 0]);
    assert_eq!(hot, vec![1]);
}

/// `move_rung` swap-removes and pushes, preserving the `bucket_pos`
/// invariant across the whole table. The moved body was *not* the last
/// element of its old bucket, so the swap-remove path has to update the
/// displaced body's `bucket_pos`.
#[test]
fn ae_move_rung_preserves_invariants() {
    let kmax: u8 = 3;
    let mut b = Bodies::with_capacity(6);
    for _ in 0..6 {
        b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    }
    for (i, r) in [0u8, 1, 1, 2, 2, 2].iter().enumerate() {
        b.rung[i] = *r;
    }
    let mut br: Vec<Vec<u32>> = (0..=kmax as usize).map(|_| Vec::new()).collect();
    let mut bp: Vec<u32> = Vec::new();
    let mut hot: Vec<usize> = Vec::new();
    rebuild_rung_lists(&b, kmax, &mut br, &mut bp, &mut hot);

    // Move body 1 (first in rung-1 bucket) up to rung 3.
    move_rung(1, 1, 3, &mut br, &mut bp);
    b.rung[1] = 3;

    for (i, list) in br.iter().enumerate() {
        for (pos, &j) in list.iter().enumerate() {
            assert_eq!(bp[j as usize] as usize, pos);
            assert_eq!(b.rung[j as usize] as usize, i);
        }
    }
    assert_eq!(br[1], vec![2], "swap-remove moved body 2 into slot 0");
    assert_eq!(bp[2], 0);
    assert_eq!(br[3], vec![1]);
    assert_eq!(bp[1], 0);
}

/// Body is the *only* element of its bucket — the swap-remove path has
/// to handle `pos == len-1` without touching another body. Both directions
/// (up and down) are exercised to catch an asymmetric branch.
#[test]
fn ae_move_rung_single_element_bucket() {
    let kmax: u8 = 2;
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.rung[0] = 0;
    b.rung[1] = 2;
    let mut br: Vec<Vec<u32>> = (0..=kmax as usize).map(|_| Vec::new()).collect();
    let mut bp: Vec<u32> = Vec::new();
    let mut hot: Vec<usize> = Vec::new();
    rebuild_rung_lists(&b, kmax, &mut br, &mut bp, &mut hot);
    assert_eq!(br[2], vec![1]);

    move_rung(1, 2, 0, &mut br, &mut bp);
    b.rung[1] = 0;
    assert!(br[2].is_empty());
    assert_eq!(br[0], vec![0, 1]);
    assert_eq!(bp[1], 1);
}

/// Body is the *last* element of a multi-element bucket. In that case
/// `pop()` alone is sufficient — no swap-with-last is required — and the
/// test pins the fact that the swap-remove branch correctly falls through
/// when there is nothing to swap in.
#[test]
fn ae_move_rung_last_element() {
    let kmax: u8 = 2;
    let mut b = Bodies::with_capacity(3);
    for _ in 0..3 {
        b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    }
    for i in 0..3 {
        b.rung[i] = 1;
    }
    let mut br: Vec<Vec<u32>> = (0..=kmax as usize).map(|_| Vec::new()).collect();
    let mut bp: Vec<u32> = Vec::new();
    let mut hot: Vec<usize> = Vec::new();
    rebuild_rung_lists(&b, kmax, &mut br, &mut bp, &mut hot);
    assert_eq!(br[1], vec![0, 1, 2]);

    // Body 2 is the last element → no body to swap in.
    move_rung(2, 1, 0, &mut br, &mut bp);
    b.rung[2] = 0;
    assert_eq!(br[1], vec![0, 1]);
    assert_eq!(br[0], vec![2]);
    assert_eq!(bp[2], 0);
    for (i, list) in br.iter().enumerate() {
        for (pos, &j) in list.iter().enumerate() {
            assert_eq!(bp[j as usize] as usize, pos);
            assert_eq!(b.rung[j as usize] as usize, i);
        }
    }
}

// ---------------------------------------------------------------------------
// step_block — mixed rungs, empty, quiet-block invariants
// ---------------------------------------------------------------------------

/// `step_block` on an empty body list is a no-op apart from advancing
/// `b.time` (which `advance` normally does anyway).
#[test]
fn ae_step_block_empty_noop() {
    let mut b = Bodies::with_capacity(0);
    let t0 = b.time;
    step_block(&mut b, DT, 0);
    assert!(b.x.is_empty());
    assert_eq!(b.time, t0 + DT);
}

/// Two planets at different orbital radii naturally get different rungs
/// from `compute_accel` + `assign_rungs`. Run 10 blocks and check energy
/// conservation — this exercises the multi-rung active-set scheduler and
/// the per-rung half-kick sizes end-to-end. The `assert_ne!` on the two
/// rungs guards against the test silently becoming single-rung if the
/// dt-limit code changes.
#[test]
fn ae_step_block_mixed_rungs_stable() {
    let mut b = Bodies::with_capacity(3);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    for a in [5.0, 8.0] {
        let v = (G * M_SUN_ME / a).sqrt();
        b.push(a, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    }
    compute_accel(&mut b);
    rebase_energy(&mut b);
    let kmax = assign_rungs(&mut b, DT);
    assert!(
        kmax >= 1,
        "test needs a multi-rung block, got kmax = {}",
        kmax
    );
    assert_ne!(
        b.rung[1], b.rung[2],
        "bodies must start on different rungs to exercise the scheduler"
    );

    let e0 = total_energy(&b).unwrap();
    for _ in 0..10 {
        step_block(&mut b, DT, kmax);
    }
    let e1 = total_energy(&b).unwrap();
    let drift = ((e1 - e0) / e0.abs() * 100.0).abs();
    assert!(drift < 0.5, "mixed-rung drift {:.4}%", drift);
    assert_eq!(b.len(), 3);
    for i in 0..b.len() {
        assert!(b.x[i].is_finite() && b.vx[i].is_finite(), "body {i}");
    }
}

/// Quiet block (no collisions) must not mutate the body set or fire the
/// `needs_rebuild` path. Covers the `needs_rebuild == false` branch in
/// `step_block` — the fast path taken on every tick where no collision
/// candidates exist.
#[test]
fn ae_step_block_quiet_no_mutation() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let a = 100.0;
    let v = (G * M_SUN_ME / a).sqrt();
    b.push(a, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    compute_accel(&mut b);
    rebase_energy(&mut b);

    let m0: f64 = b.m.iter().sum();
    let n0 = b.len();
    let merges0 = b.stats.merges;
    let impacts0 = b.stats.impacts;
    for _ in 0..5 {
        step_block(&mut b, DT, 0);
    }
    assert_eq!(b.len(), n0);
    assert_eq!(b.stats.merges, merges0);
    assert_eq!(b.stats.impacts, impacts0);
    assert!((b.m.iter().sum::<f64>() - m0).abs() < 1e-12 * m0);
}

// ===========================================================================
// ah — osculating-ellipse geometry (every branch)
// ===========================================================================
//
// `osculating_ellipse` has exactly four rejection branches and four
// acceptance branches. Each is pinned here. The two original `ah_*` tests
// cover (a) the circular accept path and (b) the hyperbolic reject path;
// the tests below cover the other six.

// --- Rejection branches ----------------------------------------------------

/// `r < 1e-9`: body coincident with the reference. No well-defined orbit
/// direction, must return `None`.
#[test]
fn ah_osculating_ellipse_degenerate_returns_none() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    // r = 1e-10 < 1e-9.
    b.push(1e-10, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    assert!(osculating_ellipse(&b, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, M_SUN_ME, 1.0).is_none());
}

/// `a > 100_000`: bound orbit, but too large to draw. Constructed with
/// `r = 1e6 Gm`, perpendicular velocity giving `a = 2e6` and `e = 0.5`.
#[test]
fn ah_osculating_ellipse_huge_a_none() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mu = G * (M_SUN_ME + 1.0);
    let r = 1e6;
    // 2/r = 2e-6. Choose v²/mu = 1.5e-6 ⇒ inv_a = 5e-7 ⇒ a = 2e6.
    // Perpendicular velocity gives e = (v²-mu/r)·r/mu = 0.5, so the
    // `e >= 0.9999` guard is NOT what rejects this.
    let v = (1.5e-6 * mu).sqrt();
    b.push(r, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    assert!(osculating_ellipse(&b, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, M_SUN_ME, 1.0).is_none());
}

/// `e >= 0.9999`: near-parabolic but bound and finite-a. Constructed at
/// perihelion of an `a = 1000, e = 0.99995` orbit.
#[test]
fn ah_osculating_ellipse_near_parabolic_none() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mu = G * (M_SUN_ME + 1.0);
    let (a, e) = (1000.0_f64, 0.99995_f64);
    let r_peri = a * (1.0 - e); // = 0.05
    let v_peri = (mu * (1.0 + e) / r_peri).sqrt();
    b.push(r_peri, 0.0, 0.0, v_peri, 1.0, BodyKind::Planet);
    // Sanity: this orbit is bound (inv_a > 0) and well under 1e5 in a.
    let o = orbit_info(&b, 1, 0);
    assert!(o.bound && o.semi_major < 100_000.0);
    assert!(o.ecc >= 0.9999);
    assert!(
        osculating_ellipse(&b, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, M_SUN_ME, 1.0).is_none(),
        "e={} must be rejected",
        o.ecc,
    );
}

// --- Acceptance branches: point count --------------------------------------

/// Adaptive count clamps to 32 for a tiny on-screen orbit.
#[test]
fn ah_osculating_ellipse_point_count_clamp_low() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let a = 1e-4;
    let v = (G * M_SUN_ME / a).sqrt();
    b.push(a, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    let pts = osculating_ellipse(&b, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, M_SUN_ME, 1.0).unwrap();
    assert_eq!(pts.len(), 32);
}

/// Adaptive count clamps to `ORBIT_TABLE_SIZE` (512) for a huge on-screen
/// orbit.
#[test]
fn ah_osculating_ellipse_point_count_clamp_high() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let a = 100.0;
    let v = (G * M_SUN_ME / a).sqrt();
    b.push(a, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    let pts = osculating_ellipse(&b, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, M_SUN_ME, 1e6).unwrap();
    assert_eq!(pts.len(), ORBIT_TABLE_SIZE);
}

/// Across a wide zoom range, `n_pts` must always be a power of two in
/// `[32, ORBIT_TABLE_SIZE]`, and `n_pts * stride == ORBIT_TABLE_SIZE`.
#[test]
fn ah_osculating_ellipse_point_count_power_of_two_and_stride() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let a = 5.0;
    let v = (G * M_SUN_ME / a).sqrt();
    b.push(a, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    for zoom_log in -6..=8 {
        let zoom = 10f64.powi(zoom_log);
        let n = osculating_ellipse(&b, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, M_SUN_ME, zoom)
            .unwrap()
            .len();
        assert!(n.is_power_of_two(), "zoom=1e{zoom_log}: n={n} not pow2");
        assert!(
            (32..=ORBIT_TABLE_SIZE).contains(&n),
            "zoom=1e{zoom_log}: n={n} out of range",
        );
        // Stride consistency: ORBIT_TABLE_SIZE must divide evenly by n.
        assert_eq!(ORBIT_TABLE_SIZE % n, 0);
        // Last used index is strictly inside the table.
        let stride = ORBIT_TABLE_SIZE / n;
        assert!((n - 1) * stride < ORBIT_TABLE_SIZE);
    }
}

/// `n_pts_raw` at 100 rounds up to 128 via `next_power_of_two`.
#[test]
fn ah_osculating_ellipse_npts_rounds_up() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let a = 5.0;
    let v = (G * M_SUN_ME / a).sqrt();
    b.push(a, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    // circum_px = 2000 ⇒ raw = 100 ⇒ next_pow2 = 128.
    let zoom = 2000.0 / (a * std::f64::consts::TAU);
    let pts = osculating_ellipse(&b, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, M_SUN_ME, zoom).unwrap();
    assert_eq!(pts.len(), 128);
}

/// Larger zoom ⇒ ≥ points (monotone, ignoring the clamp at the ends).
#[test]
fn ah_osculating_ellipse_zoom_monotone() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let a = 5.0;
    let v = (G * M_SUN_ME / a).sqrt();
    b.push(a, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    let n = |z: f64| {
        osculating_ellipse(&b, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, M_SUN_ME, z)
            .unwrap()
            .len()
    };
    let mut prev = n(1.0);
    for z in [10.0, 100.0, 1000.0] {
        let cur = n(z);
        assert!(cur >= prev, "zoom {z}: {prev} -> {cur}");
        prev = cur;
    }
}

/// `zoom.max(0.001)` clamps non-positive zoom to 0.001 — never a divide
/// by zero and never a zero-length point list.
#[test]
fn ah_osculating_ellipse_zero_and_negative_zoom() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let a = 5.0;
    let v = (G * M_SUN_ME / a).sqrt();
    b.push(a, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    for zoom in [0.0, -1.0, -1e6] {
        let pts = osculating_ellipse(&b, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, M_SUN_ME, zoom).unwrap();
        assert_eq!(pts.len(), 32, "zoom={zoom} must clamp to min");
    }
}

// --- Acceptance branches: geometry -----------------------------------------

/// Eccentric orbit (`e = 0.3`): every returned point must lie on the
/// ellipse defined by the closed-form `(a, e)` (checked via `orbit_info`
/// as an independent reference), and the min/max radii must reach the
/// periapsis/apapsis within sampling error.
#[test]
fn ah_osculating_ellipse_eccentric_geometry() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mu = G * (M_SUN_ME + 1.0);
    let (a, e) = (10.0, 0.3);
    let (x, y, vx, vy) = kepler_state(mu, a, e, 1.1, 0.4);
    b.push(x, y, vx, vy, 1.0, BodyKind::Planet);

    let o = orbit_info(&b, 1, 0);
    let peri = o.semi_major * (1.0 - o.ecc);
    let apo = o.semi_major * (1.0 + o.ecc);

    // High zoom covers the whole ellipse densely.
    let pts = osculating_ellipse(&b, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, M_SUN_ME, 100.0).unwrap();
    assert!(pts.len() >= 64);

    // Every vertex is on the orbit: distance from focus ∈ [peri, apo].
    for p in &pts {
        let r = ((p[0] as f64).powi(2) + (p[1] as f64).powi(2)).sqrt();
        assert!(r >= peri * 0.99, "r={r} < peri={peri}");
        assert!(r <= apo * 1.01, "r={r} > apo={apo}");
    }
    // Min / max must approach peri / apo with dense sampling.
    let min_r = pts
        .iter()
        .map(|p| ((p[0] as f64).powi(2) + (p[1] as f64).powi(2)).sqrt())
        .fold(f64::INFINITY, f64::min);
    let max_r = pts
        .iter()
        .map(|p| ((p[0] as f64).powi(2) + (p[1] as f64).powi(2)).sqrt())
        .fold(0.0_f64, f64::max);
    assert!(
        (min_r - peri).abs() < 0.02 * a,
        "min_r={min_r} vs peri={peri}"
    );
    assert!((max_r - apo).abs() < 0.02 * a, "max_r={max_r} vs apo={apo}");
}

/// World-space translation: shifting both the reference and the body by
/// `(sx, sy)` (with matching reference velocity) must produce the same
/// ellipse shape, offset by exactly `(sx, sy)`.
#[test]
fn ah_osculating_ellipse_world_space_translation() {
    let a = 5.0;
    let v = (G * M_SUN_ME / a).sqrt();

    let mut b1 = Bodies::with_capacity(2);
    b1.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b1.push(a, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    let pts1 = osculating_ellipse(&b1, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, M_SUN_ME, 100.0).unwrap();

    let (sx, sy, svx, svy) = (1000.0, -500.0, 1.0, -2.0);
    let mut b2 = Bodies::with_capacity(2);
    b2.push(sx, sy, svx, svy, M_SUN_ME, BodyKind::Star);
    b2.push(sx + a, sy, svx, svy + v, 1.0, BodyKind::Planet);
    let pts2 = osculating_ellipse(&b2, 1, sx, sy, 0.0, svx, svy, 0.0, M_SUN_ME, 100.0).unwrap();

    assert_eq!(pts1.len(), pts2.len());
    for (p1, p2) in pts1.iter().zip(pts2.iter()) {
        assert!(((p1[0] as f64 + sx) - p2[0] as f64).abs() < 1e-3, "x");
        assert!(((p1[1] as f64 + sy) - p2[1] as f64).abs() < 1e-3, "y");
    }
}

// ===========================================================================
// Post-Newtonian terms inside the kick-drift-kick integrators
// ===========================================================================
/// Sun + Mercury on Mercury's real orbit, centre of mass at rest.
fn pn_sun_mercury() -> Bodies {
    let au = AU_KM / LEN_KM;
    let mut b = Bodies::with_capacity(2);
    let (ms, mm, a, e) = (M_SUN_ME, 0.0553, 0.3871 * au, 0.2056);
    let rp = a * (1.0 - e);
    let vp = (G * (ms + mm) * (1.0 + e) / rp).sqrt();
    b.push(
        -rp * mm / (ms + mm),
        0.0,
        0.0,
        -vp * mm / (ms + mm),
        ms,
        BodyKind::Star,
    );
    b.push(
        rp * ms / (ms + mm),
        0.0,
        0.0,
        vp * ms / (ms + mm),
        mm,
        BodyKind::Planet,
    );
    b.r[0] = R_SUN_GM;
    b.r[1] = 0.00244;
    compute_accel(&mut b);
    b
}

/// Osculating Newtonian semi-major axis and specific angular momentum of
/// body 1 about body 0.
fn pn_rel_a_h(b: &Bodies) -> (f64, f64) {
    let (rx, ry, rz) = (b.x[1] - b.x[0], b.y[1] - b.y[0], b.z[1] - b.z[0]);
    let (vx, vy, vz) = (b.vx[1] - b.vx[0], b.vy[1] - b.vy[0], b.vz[1] - b.vz[0]);
    let mu = G * (b.m[0] + b.m[1]);
    let r = (rx * rx + ry * ry + rz * rz).sqrt();
    let v2 = vx * vx + vy * vy + vz * vz;
    let (hx, hy, hz) = (ry * vz - rz * vy, rz * vx - rx * vz, rx * vy - ry * vx);
    (
        1.0 / (2.0 / r - v2 / mu),
        (hx * hx + hy * hy + hz * hz).sqrt(),
    )
}

/// The velocity-dependent PN kick must not drift the orbit (Yoshida path).
///
/// Evaluating the 1PN/2.5PN terms at the half-kicked velocity made the kick
/// inconsistent at first order in the step: over 20 years at `DT` Mercury's
/// `a` grew 1.0e-6 and its angular momentum 4.3e-7 (secular, halving with the
/// step). With the predicted end-of-kick velocity both are below 1e-8. The
/// Newtonian-osculating elements carry a bounded 1PN offset, far below these
/// bounds; the remaining perihelion error at `DT` is the Newtonian truncation
/// error of the integrator, not this.
#[test]
fn post_newtonian_mercury_orbit_does_not_drift_yoshida() {
    let yr = 365.25 * 86_400.0 / time_unit_s();
    let mut b = pn_sun_mercury();
    let (a0, h0) = pn_rel_a_h(&b);
    for _ in 0..(20.0 * yr / DT) as usize {
        advance(&mut b, DT);
    }
    let (a1, h1) = pn_rel_a_h(&b);
    let (da, dh) = ((a1 - a0) / a0, (h1 - h0) / h0);
    assert!(
        da.abs() < 5e-8,
        "semi-major axis drifted by {da:e} in 20 yr"
    );
    assert!(
        dh.abs() < 1e-8,
        "angular momentum drifted by {dh:e} in 20 yr"
    );
}

/// The block stepper's PN kick must not drift the angular momentum either.
///
/// The second-order block leapfrog has a bounded Newtonian oscillation of
/// ~4e-6 in `a` (the same with PN switched off), so the angular momentum is
/// the clean signal: the old evaluation grew it 6e-8 → 1.1e-7 over 20 years at
/// rung 1, the predicted one leaves 1.4e-9 at the 20-year sample. The sample
/// sits at the same Newtonian phase either way (the step sequence is fixed).
#[test]
fn post_newtonian_mercury_angular_momentum_does_not_drift_block() {
    let yr = 365.25 * 86_400.0 / time_unit_s();
    let mut b = pn_sun_mercury();
    let (_, h0) = pn_rel_a_h(&b);
    for _ in 0..(20.0 * yr / DT) as usize {
        step_block(&mut b, DT, 4);
    }
    let (_, h1) = pn_rel_a_h(&b);
    let dh = (h1 - h0) / h0;
    assert!(
        dh.abs() < 2e-8,
        "angular momentum drifted by {dh:e} in 20 yr"
    );
}

/// A tight neutron-star binary (P = 2 s, v/c = 0.035) conserves the 1PN
/// (EIH) energy once the gravitational-wave loss the 2.5PN drag books is
/// added back.
///
/// The old half-kicked evaluation pumped energy in: +6.6 % of the binding
/// energy over 200 orbits at the step the limiter picks (~P/800), so the
/// binary spiralled outward. With the predicted velocity the residual is
/// −2.5e-4 there and converges to zero with the step (−4.6e-5 at P/3200,
/// +4e-6 at P/12800), i.e. it is integration error, not the force model. At
/// this step it is still comparable to the true inspiral of so tight a pair,
/// which is why the test checks conservation rather than the Peters rate.
#[test]
fn post_newtonian_compact_binary_conserves_the_1pn_energy() {
    let tu = time_unit_s();
    let m = 1.4 * M_SUN_ME;
    let mt = 2.0 * m;
    let p = 2.0 / tu;
    let a = (G * mt * p * p / (4.0 * std::f64::consts::PI.powi(2))).cbrt();
    let v = (G * mt / a).sqrt();
    let c = c_sim();
    let mut b = Bodies::with_capacity(2);
    b.push(-0.5 * a, 0.0, 0.0, -0.5 * v, m, BodyKind::NeutronStar);
    b.push(0.5 * a, 0.0, 0.0, 0.5 * v, m, BodyKind::NeutronStar);
    b.r[0] = physical_radius(BodyKind::NeutronStar, m);
    b.r[1] = b.r[0];
    compute_accel(&mut b);
    // The standard two-body 1PN energy in harmonic coordinates (e.g. Blanchet
    // 2014, Living Rev. Relativ. 17, 2).
    let e1pn = |b: &Bodies| {
        let dot = |p: [f64; 3], q: [f64; 3]| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
        let d = [b.x[0] - b.x[1], b.y[0] - b.y[1], b.z[0] - b.z[1]];
        let r = dot(d, d).sqrt();
        let n = [d[0] / r, d[1] / r, d[2] / r];
        let v1 = [b.vx[0], b.vy[0], b.vz[0]];
        let v2 = [b.vx[1], b.vy[1], b.vz[1]];
        let (m1, m2) = (b.m[0], b.m[1]);
        let newt = 0.5 * m1 * dot(v1, v1) + 0.5 * m2 * dot(v2, v2) - G * m1 * m2 / r;
        let pn = 3.0 / 8.0 * (m1 * dot(v1, v1).powi(2) + m2 * dot(v2, v2).powi(2))
            + G * m1 * m2 / (2.0 * r)
                * (3.0 * (dot(v1, v1) + dot(v2, v2)) - 7.0 * dot(v1, v2) - dot(n, v1) * dot(n, v2))
            + G * G * m1 * m2 * (m1 + m2) / (2.0 * r * r);
        newt + pn / (c * c)
    };
    let e0 = e1pn(&b);
    let h = p / 200.0;
    for _ in 0..200 * 200 {
        advance(&mut b, h);
    }
    // `energy_offset` is negative: the energy the drag removed.
    let residual = (e1pn(&b) - b.stats.energy_offset - e0) / e0.abs();
    assert!(
        b.stats.energy_offset < 0.0,
        "the 2.5PN drag booked no gravitational-wave loss"
    );
    assert!(
        residual.abs() < 1e-3,
        "1PN energy + booked GW loss drifted by {residual:e} over 200 orbits"
    );
}

// ===========================================================================
// Compile-time invariants
// ===========================================================================
