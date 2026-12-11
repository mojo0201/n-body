//! Tests: initial conditions, multi-system layout, spawn variants.
//!
//! Test-name prefixes group tests by the code path under test:
//!
//!   `g_`  initial-condition statistics — IMF, remnant mix, occurrence rates
//!   `j_`  compaction invariants — `Bodies::compact` and the parent cache
//!   `t_`  multi-system spawn — ring layout and per-system binding
//!   `aa_` user-facing spawn entry points — `spawn_random_systems`, presets
//!   `b_`  belt spawning internals — tracers, Kirkwood gaps, comets (`belts.rs`)
//!   `m_`  samplers, Kepler helpers, small-body spawners (`mod.rs`)
//!   `c_`  cluster placement — ring and Plummer layout (`cluster.rs`)
//!   `s_`  evolved/remnant systems (`systems.rs`)
//!
//! `TAU` is written fully qualified (`std::f64::consts::TAU`) below, matching
//! the existing style here; the bare name is not in scope via the globs.
//!
//! Thirteen `#[ignore]`d tests here: twelve run 200–4 000 full `spawn_system`
//! draws (`g_ic_random_architecture_sane`, `g_ic_primary_mix_realistic`,
//! `g_ic_primary_diversity`, `g_ic_hot_jupiter_rate`, `g_ic_imf_median_mass`,
//! `hierarchical_stars_respect_stability_limit`,
//! `spawn_triples_and_quadruples_exist`, `s_evolved_remnants_produce_debris`,
//! `spawn_bd_binaries_exist`,
//! `spawn_locks_hot_planets_and_leaves_distant_ones_free`,
//! `spawn_never_exceeds_body_count`, and
//! `inclined_s_type_pair_survives_early_evolution`), and `t_multi_system_ring`
//! spawns three Solar-System presets. A draw is not cheap — it runs the
//! early-evolution integrator — so they carry `tier=population` (the inclined
//! pair is `isolated`). Run them with `scripts/tests.sh --tier population`.

use super::super::*;
use super::shared::*;

// ===========================================================================
// g — initial-condition statistics
// ===========================================================================

/// `spawn_system` must yield a primary, never more than `body_count` bodies,
/// and — across a sample — belts in the majority of systems. A failure means
/// either the count ceiling is broken, or belt spawning regressed below its
/// physical occurrence rate.
///
/// Ignored because 200 draws each run the early-evolution integrator (~16 s);
/// a cheap fixture cannot see a 64 % belt-occurrence rate, and the unit tier
/// keeps the body-count ceiling in `random_systems_never_exceed_body_count`.
#[test]
#[ignore = "tier=population; ~16s; 200 draws, each a full early-evolution integration; belt occurrence and the body cap"]
fn g_ic_random_architecture_sane() {
    // `debris_belt_occurrence_fraction` is ~0.80 for an old Sun-like star
    // (0.90 at birth), but a belt is also *depleted* (hot-Jupiter
    // architecture) or its geometry has no room (a wide outer giant), and the
    // body budget can cut it, so the realised fraction is lower: the 2000-seed
    // census measures ~64 % of all systems. The 0.40 floor leaves ~2σ margin
    // over 200 seeds and still catches the belt channel disappearing.
    let mut with_belt = 0;
    for seed in 0..200u128 {
        let mut b = Bodies::with_capacity(100);
        spawn_system(&mut b, 100, seed);
        assert!(b.len() <= 100, "seed {} produced {} bodies", seed, b.len());
        assert!(primary_index(&b).is_some(), "seed {} has no primary", seed);
        if (1..b.len()).any(|i| b.origin[i].is_belt()) {
            with_belt += 1;
        }
    }
    assert!(
        with_belt >= 80,
        "only {}/200 seeds produced a belt",
        with_belt
    );
}

/// Every host kind `spawn_aged_primary` can return must appear as a primary:
/// MS star, brown dwarf, white dwarf, neutron star, black hole. A miss means
/// one of the three `sample_primary` branches (stellar / BD draw) or the
/// `remnant_of` conversion has stopped firing.
#[test]
#[ignore = "tier=population; ~58s; 1 500 draws, each a full early-evolution integration; saturates the rayon pool"]
fn g_ic_primary_diversity() {
    let mut seen = [false; 5];
    for seed in 0..1500u128 {
        let mut b = Bodies::with_capacity(30);
        spawn_system(&mut b, 30, seed);
        match b.kind[0] {
            BodyKind::Star => seen[0] = true,
            BodyKind::BrownDwarf => seen[1] = true,
            BodyKind::WhiteDwarf => seen[2] = true,
            BodyKind::NeutronStar => seen[3] = true,
            BodyKind::BlackHole => seen[4] = true,
            _ => {}
        }
    }
    assert!(seen[0], "no MS stars in 1500 seeds");
    assert!(seen[1], "no brown dwarfs in 1500 seeds");
    assert!(seen[2], "no white dwarfs in 1500 seeds");
    assert!(seen[3], "no neutron stars in 1500 seeds");
    assert!(seen[4], "no black holes in 1500 seeds");
}

/// The default `SpawnOptions` must be the old spawner, not merely similar:
/// every seeded body has to match bit-for-bit.
#[test]
fn g_ic_default_spawn_options_are_bit_identical() {
    for seed in 0..4u128 {
        let mut old = Bodies::with_capacity(40);
        spawn_system_opts(&mut old, 40, seed, 0.0);
        let mut new = Bodies::with_capacity(40);
        spawn_system_opts_with(&mut new, 40, seed, 0.0, SpawnOptions::default());
        assert_eq!(old.len(), new.len(), "seed {seed}: body count");
        for i in 0..old.len() {
            assert_eq!(old.kind[i], new.kind[i], "seed {seed}: kind[{i}]");
            assert_eq!(old.m[i], new.m[i], "seed {seed}: mass[{i}]");
            assert_eq!(old.x[i], new.x[i], "seed {seed}: x[{i}]");
            assert_eq!(old.y[i], new.y[i], "seed {seed}: y[{i}]");
            assert_eq!(old.z[i], new.z[i], "seed {seed}: z[{i}]");
            assert_eq!(old.age_gyr[i], new.age_gyr[i], "seed {seed}: age[{i}]");
        }
    }
}

/// Each conditioned primary class must produce the body kind it names. These
/// are constraints on the realistic sampler, not relabelled bodies: the
/// remnant classes must come from a progenitor that has actually died.
#[test]
fn g_ic_conditioned_primary_classes_are_physical() {
    for (class, expected) in [
        (PrimaryClass::SingleStar, BodyKind::Star),
        (PrimaryClass::Binary, BodyKind::Star),
        (PrimaryClass::BrownDwarf, BodyKind::BrownDwarf),
        (PrimaryClass::WhiteDwarf, BodyKind::WhiteDwarf),
        (PrimaryClass::NeutronStar, BodyKind::NeutronStar),
        (PrimaryClass::BlackHole, BodyKind::BlackHole),
    ] {
        for seed in [1u128, 2, 3] {
            let mut b = Bodies::with_capacity(40);
            let info = spawn_system_opts_with(
                &mut b,
                40,
                seed,
                0.0,
                SpawnOptions {
                    primary: class,
                    age_gyr: None,
                },
            );
            assert_eq!(b.kind[0], expected, "{class:?} seed {seed}");
            match class {
                PrimaryClass::SingleStar => {
                    assert!(info.binary.is_none(), "single star got a companion");
                    let hosts = (0..b.len()).filter(|&i| is_host_kind(b.kind[i])).count();
                    assert_eq!(hosts, 1, "single star seed {seed}: {hosts} hosts");
                }
                PrimaryClass::Binary => {
                    assert!(info.binary.is_some(), "binary seed {seed}: no companion");
                }
                PrimaryClass::BrownDwarf => {
                    assert!((BD_M_MIN..=BD_M_MAX).contains(&b.m[0]));
                }
                PrimaryClass::WhiteDwarf => {
                    assert!(b.m_init[0] < EVO_MASSIVE_M);
                }
                PrimaryClass::NeutronStar => {
                    assert!(b.m_init[0] >= EVO_MASSIVE_M);
                    assert!(b.m_init[0] < EVO_BH_PROGENITOR_M);
                }
                PrimaryClass::BlackHole => {
                    assert!(b.m_init[0] >= EVO_BH_PROGENITOR_M);
                }
                PrimaryClass::Any => {}
            }
        }
    }
}

/// `SingleStar` and `Binary` promise a main-sequence host. The rejection test
/// used to compare against the total lifetime, which includes the giant
/// branch, and let about 1 % of draws arrive as red giants (seed 6 · 7919
/// spawned a 1.19 M☉ giant 220 Gm across).
#[test]
fn g_ic_single_and_binary_hosts_are_main_sequence() {
    for class in [PrimaryClass::SingleStar, PrimaryClass::Binary] {
        for seed in 1..=300u128 {
            let mut b = Bodies::with_capacity(8);
            spawn_system_opts_with(
                &mut b,
                8,
                seed * 7919,
                0.0,
                SpawnOptions {
                    primary: class,
                    age_gyr: None,
                },
            );
            for i in (0..b.len()).filter(|&i| b.kind[i] == BodyKind::Star) {
                let t_ms = star_lifetime_gyr(BodyKind::Star, b.m_init[i]);
                assert!(
                    b.age_gyr[i] <= t_ms,
                    "{class:?} seed {seed}: star {i} of {:.2} M☉ is {:.2} Gyr old, \
                     past its {t_ms:.2} Gyr main sequence",
                    b.m_init[i] / M_SUN_ME,
                    b.age_gyr[i],
                );
            }
        }
    }
}

/// An explicit `Binary` request gets a stellar companion at any body count
/// that has room for one, not only when `BIN_MIN_BODIES` planets also fit;
/// below that it used to fall back to a single star or a brown dwarf.
#[test]
fn g_ic_binary_request_is_honoured_at_low_body_counts() {
    for body_count in 2..=BIN_MIN_BODIES {
        for seed in 1..=8u128 {
            let mut b = Bodies::with_capacity(body_count);
            let info = spawn_system_opts_with(
                &mut b,
                body_count,
                seed,
                0.0,
                SpawnOptions {
                    primary: PrimaryClass::Binary,
                    age_gyr: None,
                },
            );
            let bi = info
                .binary
                .unwrap_or_else(|| panic!("{body_count} bodies, seed {seed}: no companion"));
            assert_eq!(b.kind[bi.companion], BodyKind::Star);
            assert!(b.len() <= body_count, "{} > {body_count} bodies", b.len());
        }
    }
}

/// A remnant's `age_gyr` is its cooling age, so a young-looking white dwarf
/// is not a young system: the early (gas-disk) pass must not run on it.
#[test]
fn g_ic_remnant_hosts_are_never_early_systems() {
    for kind in [
        BodyKind::WhiteDwarf,
        BodyKind::NeutronStar,
        BodyKind::BlackHole,
    ] {
        let mut b = Bodies::with_capacity(1);
        let i = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, kind);
        b.age_gyr[i] = 0.1 * EARLY_MAX_AGE_GYR;
        assert!(!is_early_system(&b), "{kind:?} with a young cooling age");
    }
    let mut b = Bodies::with_capacity(1);
    let i = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.age_gyr[i] = 0.1 * EARLY_MAX_AGE_GYR;
    assert!(is_early_system(&b), "a young star is still early");
}

/// A fixed age conditions the mass draw rather than being stored as an
/// arbitrary age on an incompatible star.
#[test]
fn g_ic_fixed_age_keeps_the_requested_class() {
    let mut b = Bodies::with_capacity(40);
    spawn_system_opts_with(
        &mut b,
        40,
        11,
        0.0,
        SpawnOptions {
            primary: PrimaryClass::SingleStar,
            age_gyr: Some(1.0),
        },
    );
    assert_eq!(b.kind[0], BodyKind::Star);
    assert_eq!(b.age_gyr[0], 1.0);

    let mut wd = Bodies::with_capacity(40);
    spawn_system_opts_with(
        &mut wd,
        40,
        11,
        0.0,
        SpawnOptions {
            primary: PrimaryClass::WhiteDwarf,
            age_gyr: Some(2.0),
        },
    );
    assert_eq!(wd.kind[0], BodyKind::WhiteDwarf);
    assert!(wd.m_init[0] > 0.0);
}

/// Type/age choices are a single-system feature; a population always uses the
/// realistic field mixture.
#[test]
fn g_ic_multi_system_spawn_options_fall_back_to_the_field() {
    let constrained = SpawnOptions {
        primary: PrimaryClass::BlackHole,
        age_gyr: Some(1.0),
    };
    assert_eq!(constrained.for_system_count(2), SpawnOptions::default());
    assert_eq!(constrained.for_system_count(1), constrained);
}

/// Early evolution is on by default, but the gate follows the same physical
/// rule the UI uses: no young-star pass for remnants or settled old systems.
#[test]
fn g_ic_early_evolution_gate_follows_age_and_type() {
    assert!(SpawnOptions::default().allows_early_evolution());
    assert!(
        SpawnOptions {
            primary: PrimaryClass::SingleStar,
            age_gyr: Some(EARLY_MAX_AGE_GYR * 0.5),
        }
        .allows_early_evolution()
    );
    assert!(
        !SpawnOptions {
            primary: PrimaryClass::SingleStar,
            age_gyr: Some(EARLY_MAX_AGE_GYR),
        }
        .allows_early_evolution()
    );
    assert!(
        !SpawnOptions {
            primary: PrimaryClass::BlackHole,
            age_gyr: None,
        }
        .allows_early_evolution()
    );
}

/// A neutron-star primary is spawned with a birth spin, and doing so consumes no
/// extra draws from the caller's RNG: the spin comes from the body id, so the
/// shared stream stays aligned with a white-dwarf spawn (which also takes exactly
/// one age draw). This is the invariant that keeps seeded systems reproducible.
#[test]
fn aa_spawned_neutron_star_primary_keeps_the_rng_stream_aligned() {
    let mut a = Bodies::with_capacity(1);
    let mut ra = XorShift::new(7);
    let ns = spawn_aged_primary(&mut a, 1.3 * M_SUN_ME, BodyKind::NeutronStar, &mut ra);
    assert_eq!(a.kind[ns], BodyKind::NeutronStar);
    assert!(a.spin[ns] > 0.0, "a spawned pulsar must rotate");

    let mut w = Bodies::with_capacity(1);
    let mut rw = XorShift::new(7);
    let wd = spawn_aged_primary(&mut w, 1.3 * M_SUN_ME, BodyKind::WhiteDwarf, &mut rw);
    assert_eq!(w.kind[wd], BodyKind::WhiteDwarf);
    assert_eq!(w.spin[wd], 0.0, "a white dwarf gets no birth spin");

    assert_eq!(ra.next_u32(), rw.next_u32(), "NS spawn consumed extra RNG");
}

/// The scattered populations stay inside the ranges they are named for and carry
/// the composition that defines them: an icy Centaur between Jupiter and
/// Neptune, a rocky NEO inside 1.3 AU.
///
/// Twenty independent draws are used because a single seed may legitimately
/// produce neither population (the means are one and 0.8 per system).
#[test]
fn aa_scattered_small_bodies_stay_in_their_bands() {
    let au = au_in_gm();
    let centre = (0.0, 0.0, 0.0, 0.0, M_SUN_ME);
    let (mut centaurs, mut neos) = (0usize, 0usize);
    for seed in 1..=20u128 {
        let mut b = Bodies::with_capacity(16);
        b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        let mut rng = XorShift::new(seed);
        spawn_scattered_small(&mut b, centre, R_SUN_GM, 2.7, 8, &mut rng);

        let (mut c_here, mut n_here) = (0usize, 0usize);
        for i in 1..b.len() {
            let a_au = orbit_info(&b, i, 0).semi_major / au;
            match b.origin[i] {
                BodyOrigin::Centaur => {
                    c_here += 1;
                    assert_eq!(b.class[i], BodyClass::Icy, "seed {seed}, body {i}");
                    assert!((4.9..=30.1).contains(&a_au), "Centaur a = {a_au} AU");
                }
                BodyOrigin::NearEarth => {
                    n_here += 1;
                    assert_eq!(b.class[i], BodyClass::Rocky, "seed {seed}, body {i}");
                    assert!((0.59..=1.31).contains(&a_au), "NEO a = {a_au} AU");
                }
                o => panic!("unexpected origin {o:?} at {i}"),
            }
        }
        assert_eq!(b.len(), 1 + c_here + n_here, "seed {seed}: stray bodies");
        centaurs += c_here;
        neos += n_here;
    }
    assert!(centaurs > 0, "no Centaur in 20 draws");
    assert!(neos > 0, "no near-Earth object in 20 draws");
}

/// `spawn_scattered_small` draws only from the stream it is handed: the system's
/// shared `b.rng` does not advance, and the same private stream yields the same
/// bodies. This is what keeps a seeded system bit-identical to before the
/// feature existed.
#[test]
fn aa_scattered_small_draws_only_from_its_own_stream() {
    let centre = (0.0, 0.0, 0.0, 0.0, M_SUN_ME);
    let mut a = Bodies::with_capacity(8);
    a.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mut shared_before = a.rng.clone();

    let mut own = XorShift::new(3);
    spawn_scattered_small(&mut a, centre, R_SUN_GM, 2.7, 4, &mut own);
    assert_eq!(
        a.rng.next_u32(),
        shared_before.next_u32(),
        "the system's shared RNG advanced"
    );

    let mut c = Bodies::with_capacity(8);
    c.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mut own2 = XorShift::new(3);
    spawn_scattered_small(&mut c, centre, R_SUN_GM, 2.7, 4, &mut own2);
    assert_eq!(a.len(), c.len(), "same private stream, different count");
    for i in 0..a.len() {
        assert_eq!(a.origin[i], c.origin[i], "origin[{i}]");
        assert_eq!(a.x[i], c.x[i], "x[{i}]");
        assert_eq!(a.vy[i], c.vy[i], "vy[{i}]");
    }
}

/// The scattered additions never push a system past its body-count budget, and a
/// budget of 0 still produces nothing but the primary.
#[test]
fn aa_scattered_small_respects_the_body_budget() {
    for seed in 0..60u128 {
        let mut b = Bodies::with_capacity(40);
        spawn_system(&mut b, 40, seed);
        assert!(b.len() <= 40, "seed {seed}: {} bodies", b.len());
        for i in 0..b.len() {
            assert!(
                !matches!(b.origin[i], BodyOrigin::Centaur | BodyOrigin::NearEarth) || i > 0,
                "seed {seed}: scattered body at the primary's index"
            );
        }
    }
    let mut one = Bodies::with_capacity(0);
    spawn_system(&mut one, 0, 1);
    assert_eq!(one.len(), 1, "budget 0 must still be just the primary");
}

/// `sample_primary` returns a stellar-mass primary 85 % of the time
/// (Kroupa-integral approximation). This tests the sampler directly, so the
/// 15 % brown-dwarf branch is visible *before* `spawn_aged_primary` filters
/// some stellar draws into remnants.
#[test]
fn g_ic_primary_imf_mass_vs_remnant_split() {
    let mut rng = XorShift::new(12345);
    let n = 20_000;
    let stars = (0..n)
        .filter(|_| sample_primary(&mut rng).1 == BodyKind::Star)
        .count();
    let f = stars as f64 / n as f64;
    assert!((0.82..=0.88).contains(&f), "stellar-mass fraction {}", f);
}

/// After aging, the sample is still mostly MS stars but contains a realistic
/// remnant fraction and every compact kind. The 50–85 % star band is wide
/// on purpose: the remnant rate depends on the uniform-in-lifetime draw,
/// `AGE_UNIVERSE_GYR`, and the per-mass `star_total_life_gyr`.
#[test]
#[ignore = "tier=population; ~37s; 3 000 draws of 3 bodies, each a full early-evolution integration; saturates the rayon pool"]
fn g_ic_primary_mix_realistic() {
    let n = 3000u128;
    let (mut ms, mut bd, mut wd, mut ns, mut bh) = (0, 0, 0, 0, 0);
    for seed in 0..n {
        let mut b = Bodies::with_capacity(3);
        spawn_system(&mut b, 3, seed);
        match b.kind[0] {
            BodyKind::Star => ms += 1,
            BodyKind::BrownDwarf => bd += 1,
            BodyKind::WhiteDwarf => wd += 1,
            BodyKind::NeutronStar => ns += 1,
            BodyKind::BlackHole => bh += 1,
            _ => panic!("primary must be a host"),
        }
    }
    let f = |c: i32| c as f64 / n as f64;
    assert!((0.50..=0.85).contains(&f(ms)), "star fraction {}", f(ms));
    assert!(
        (0.05..=0.15).contains(&f(bd)),
        "brown dwarf fraction {}",
        f(bd)
    );
    assert!(wd > 0 && ns > 0 && bh > 0, "wd {} ns {} bh {}", wd, ns, bh);
    assert!(f(wd) > 0.0, "white dwarf fraction {}", f(wd));
}

/// The Kroupa (2001) IMF is heavily skewed low; a median well below 0.6
/// M☉ confirms the two-piece power law in `sample_imf_mass` is not
/// degenerating to a uniform draw. A median outside [0.2, 0.6] points to a
/// wrong endpoint or exponent.
#[test]
#[ignore = "tier=population; ~33s; 1 000 spawns, each a full early-evolution integration; saturates the rayon pool"]
fn g_ic_imf_median_mass() {
    let mut ms: Vec<f64> = Vec::new();
    for seed in 0..1000u128 {
        let mut b = Bodies::with_capacity(30);
        spawn_system(&mut b, 30, seed);
        if b.kind[0] == BodyKind::Star {
            ms.push(b.m[0] / M_SUN_ME);
        }
    }
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = ms[ms.len() / 2];
    println!("IMF median mass: {:.3} Msun over {} stars", med, ms.len());
    assert!(med > 0.20 && med < 0.60, "median {}", med);
}

/// Hot Jupiters occur in ~1 % of FGK hosts (Steffen 2012). The wide
/// [0.3 %, 3 %] band accommodates Poisson noise over 4000 seeds plus the
/// per-host metallicity boost from `giant_occ`.
///
/// 4000 seeds, not 2000: only ~14 % of draws give a 0.5–2 M☉ main-sequence
/// single star, so 2000 seeds yield ~277 hosts and an expected handful of hot
/// Jupiters — too few to tell a 1 % rate from zero. 4000 doubles the host
/// count for about a minute more.
#[test]
#[ignore = "tier=population; ~174s; 4 000 draws, each a full early-evolution integration; saturates the rayon pool"]
fn g_ic_hot_jupiter_rate() {
    let au = au_in_gm();
    let (mut hosts, mut hj) = (0u32, 0u32);
    for seed in 0..4000u128 {
        let mut b = Bodies::with_capacity(30);
        spawn_system(&mut b, 30, seed);
        assert!(b.len() <= 30, "seed {}: {} bodies", seed, b.len());
        let m_sun = b.m[0] / M_SUN_ME;
        if b.kind[0] != BodyKind::Star || !(0.5..=2.0).contains(&m_sun) {
            continue;
        }
        hosts += 1;
        let found = (1..b.len()).any(|i| {
            let d = ((b.x[i] - b.x[0]).powi(2) + (b.y[i] - b.y[0]).powi(2)).sqrt();
            d / au < 0.1 && b.m[i] > 50.0 && b.m[i] < 0.1 * M_SUN_ME
        });
        if found {
            hj += 1;
        }
    }
    let f = hj as f64 / hosts as f64;
    println!("hot Jupiter rate: {}/{} = {:.4}", hj, hosts, f);
    assert!(f > 0.003 && f < 0.03, "rate {}", f);
}

/// The USP channel fires at the observed ~0.7 % rate and every planet it
/// places stays in the P = 0.2–1 d, 0.5–3 M⊕ box, on a circular orbit and
/// with a rocky composition (inside the snow line).
#[test]
fn usp_channel_produces_hot_rocky_planets() {
    let au = au_in_gm();
    let mut found = 0usize;
    for seed in 0..400u128 {
        let b = solar_mass_system_at(seed, 60, 4.6);
        for i in 1..b.len() {
            if b.origin[i] != BodyOrigin::Spawned || b.kind[i] != BodyKind::Planet || is_moon(&b, i)
            {
                continue;
            }
            let o = orbit_info(&b, i, 0);
            let a_au = o.semi_major / au;
            if !(a_au < 0.03) {
                continue;
            }
            found += 1;
            let p_days = o.period * time_unit_s() / 86_400.0;
            assert!(
                (0.2..=1.05).contains(&p_days),
                "seed {seed}: USP period {p_days} d"
            );
            assert!(
                (0.49..=3.01).contains(&b.m[i]),
                "seed {seed}: USP mass {} Me",
                b.m[i]
            );
            assert!(o.ecc < 0.06, "seed {seed}: USP e = {}", o.ecc);
            assert_eq!(b.class[i], BodyClass::Rocky, "seed {seed}: USP class");
        }
    }
    assert!(found > 0, "no USP in 400 solar-mass systems");
}

/// A circumbinary frame's `a_lo_au` is a real stability floor, so no USP may
/// be placed inside it. (The S-type path shares the code but leaves
/// `p_type = false`, which the test above exercises.)
#[test]
fn usp_is_suppressed_in_a_circumbinary_frame() {
    use crate::physics::spawn::systems::{Frame, spawn_ms_frame};
    let fr = Frame {
        centre: (0.0, 0.0, 0.0, 0.0, M_SUN_ME),
        m_class_sun: 1.0,
        lum: 1.0,
        inner_au: 0.03,
        a_lo_au: 1.0,
        a_hi_au: 50.0,
        // A real P-type frame raises the hot-Jupiter floor to the stability
        // limit (`hj_floor_au >= a_lo_au`); mirror that invariant here.
        hj_floor_au: 1.0,
        occ_scale: 1.0,
        m_star: M_SUN_ME,
        age_gyr: 4.6,
        p_type: true,
    };
    let au = au_in_gm();
    for seed in 0..300u128 {
        let mut b = Bodies::with_capacity(60);
        b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        let mut rng = XorShift::new(seed);
        spawn_ms_frame(&mut b, &fr, 59, &mut rng);
        b.refresh_parent_cache();
        for i in 1..b.len() {
            if b.origin[i] == BodyOrigin::Spawned
                && b.kind[i] == BodyKind::Planet
                && !is_moon(&b, i)
            {
                let a_au = orbit_info(&b, i, 0).semi_major / au;
                assert!(
                    a_au >= 1.0 - 1e-9,
                    "seed {seed}: body {i} at {a_au} AU inside the P-type floor"
                );
            }
        }
    }
}

/// A circumbinary frame's planet class follows the pair total, not the
/// primary: a 0.5 + 0.5 M☉ pair may build giants up to the 1 M☉ cap
/// (`0.01 M☉` ≈ 3329 M⊕), whereas a primary-only class would stop at 1664.
#[test]
fn p_type_host_class_uses_the_pair_total() {
    let au = au_in_gm();
    let (mut p_pairs, mut high) = (0usize, 0usize);
    for seed in 0..4000u128 {
        let mut b = Bodies::with_capacity(200);
        let m = 0.5 * M_SUN_ME;
        let s1 = b.push(-0.5 * 0.2 * au, 0.0, 0.0, 0.0, m, BodyKind::Star);
        let s2 = b.push(0.5 * 0.2 * au, 0.0, 0.0, 0.0, m, BodyKind::Star);
        b.age_gyr[s1] = 4.6;
        b.age_gyr[s2] = 4.6;
        let mut bi = BinaryInfo {
            companion: s2,
            period_days: 10.0,
            a_au: 0.2,
            ecc: 0.0,
            mass_ratio: 1.0,
            arch: BinaryArch::PType,
            a_crit_au: 0.0,
        };
        let mut rng = XorShift::new(seed ^ 0x5054_5950);
        spawn_binary_planets(&mut b, s1, &mut bi, 200, f64::INFINITY, &mut rng);
        if bi.arch != BinaryArch::PType {
            continue;
        }
        p_pairs += 1;
        if (2..b.len()).any(|i| {
            b.origin[i] == BodyOrigin::Spawned && b.kind[i] == BodyKind::Planet && b.m[i] > 1700.0
        }) {
            high += 1;
        }
    }
    assert!(p_pairs > 50, "only {p_pairs} P-type pairs");
    assert!(
        high > 0,
        "no circumbinary giant above the primary-only mass cap ({high}/{p_pairs})"
    );
}

/// The star-formation history must reproduce the broad local-field age mix:
/// a median near 5 Gyr, a quarter of the draws below 2 Gyr, and a 10 % thick
/// disk tail beyond 10 Gyr. The old 70 % N(10,2) mix failed the first and
/// third of those.
#[test]
fn system_age_distribution_matches_the_local_field() {
    const N: usize = 20_000;
    let mut rng = XorShift::new(0x5F1);
    let (mut young, mut old, mut thick) = (0usize, 0usize, 0usize);
    let mut ages = Vec::with_capacity(N);
    for _ in 0..N {
        let a = sample_system_age(&mut rng);
        assert!(a.is_finite() && (0.0..=AGE_UNIVERSE_GYR).contains(&a));
        young += (a < 2.0) as usize;
        old += (a > 8.0) as usize;
        thick += (a > 10.0) as usize;
        ages.push(a);
    }
    ages.sort_by(|a, b| a.total_cmp(b));
    let med = ages[N / 2];
    let frac = |k: usize| k as f64 / N as f64;
    eprintln!(
        "system age: median {med:.2} Gyr, <2 {:.0}%, >8 {:.0}%, >10 {:.0}%",
        100.0 * frac(young),
        100.0 * frac(old),
        100.0 * frac(thick)
    );
    assert!((3.5..=6.5).contains(&med), "median age {med}");
    assert!((0.18..=0.35).contains(&frac(young)), "young <2 Gyr");
    assert!((0.20..=0.40).contains(&frac(old)), "old >8 Gyr");
    assert!((0.10..=0.25).contains(&frac(thick)), "thick >10 Gyr");
}

/// The stellar rotation law is the Skumanich √t relation with a mass
/// dependence: the Sun's median is ~25 d, a young star spins faster than an
/// old one, an M dwarf is slower than a Sun-like star at the same age, and a
/// massive star is faster. The scatter stays inside the 0.5–100 d clamp.
#[test]
fn star_rotation_follows_the_skumanich_law() {
    let median = |m: f64, age: f64| {
        let mut v: Vec<f64> = (0..400)
            .map(|k| star_rotation_period_days(m, age, tilt_key(&[m, age, k as f64])))
            .collect();
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    let sun = median(1.0, 4.6);
    eprintln!(
        "rotation: Sun {sun:.1} d, 0.1 Gyr {:.1}, 10 Gyr {:.1}",
        median(1.0, 0.1),
        median(1.0, 10.0)
    );
    assert!((15.0..=40.0).contains(&sun), "solar rotation {sun} d");
    assert!(median(1.0, 0.1) < median(1.0, 1.0));
    assert!(median(1.0, 1.0) < median(1.0, 10.0));
    assert!(
        median(0.3, 4.6) > sun,
        "M dwarfs must be slower at the same age"
    );
    assert!(
        median(1.5, 4.6) < sun,
        "massive stars must be faster at the same age"
    );
    for k in 0..200 {
        let p = star_rotation_period_days(1.0, 4.6, tilt_key(&[k as f64]));
        assert!((0.5..=100.0).contains(&p), "rotation {p} d");
    }
}

/// Every kind of just-placed star or brown dwarf gets a finite, non-zero
/// rotation: a main-sequence primary, a brown-dwarf primary, a stellar
/// companion and a wide outer star. Remnants keep the spin rules they had
/// (neutron stars spin, white dwarfs do not).
#[test]
fn spawned_stellar_bodies_rotate() {
    let mut stars = 0usize;
    for seed in 0..200u128 {
        let mut b = Bodies::with_capacity(4);
        let mut rng = XorShift::new(seed);
        let i = spawn_aged_primary(&mut b, 1.0 * M_SUN_ME, BodyKind::Star, &mut rng);
        if b.kind[i] != BodyKind::Star {
            continue; // a 1 M_sun star older than its lifetime is a remnant
        }
        assert!(b.spin[i] > 0.0, "seed {seed}: star has no spin");
        let p = spin_period_s(&b, i);
        assert!(p.is_finite() && p > 0.0, "seed {seed}: star period {p}");
        stars += 1;
    }
    assert!(stars > 100, "only {stars} main-sequence primaries");

    // A brown-dwarf primary rotates fast.
    let mut b = Bodies::with_capacity(2);
    let mut rng = XorShift::new(7);
    let bd = spawn_aged_primary(&mut b, BD_M_MIN, BodyKind::BrownDwarf, &mut rng);
    assert!(b.spin[bd] > 0.0, "brown dwarf has no spin");
    assert!((0.5 * 86_400.0..=2.01 * 86_400.0).contains(&spin_period_s(&b, bd)));

    // A companion co-forming with the primary is spun too.
    let mut b = Bodies::with_capacity(4);
    let mut rng = XorShift::new(11);
    let i = spawn_aged_primary(&mut b, 1.0 * M_SUN_ME, BodyKind::Star, &mut rng);
    let age = b.age_gyr[i];
    if let Some(bi) = spawn_companion(&mut b, i, &mut rng, age) {
        assert!(b.spin[bi.companion] > 0.0, "companion has no spin");
    }

    // Remnants: a neutron star keeps its pulsar spin; a white dwarf stays 0.
    let mut n = Bodies::with_capacity(1);
    let mut rng = XorShift::new(3);
    let ns = spawn_aged_primary(&mut n, 1.3 * M_SUN_ME, BodyKind::NeutronStar, &mut rng);
    assert!(n.spin[ns] > 0.0);
    let mut w = Bodies::with_capacity(1);
    let mut rng = XorShift::new(3);
    let wd = spawn_aged_primary(&mut w, 1.3 * M_SUN_ME, BodyKind::WhiteDwarf, &mut rng);
    assert_eq!(w.spin[wd], 0.0);
}

// ===========================================================================
// j — compaction invariants
// ===========================================================================

/// `compact()` must remap `parent_cache` to the new indices and null out
/// entries whose parent was removed. A failure means subsequent
/// `find_parent` calls return stale or dangling indices.
#[test]
fn j_compact_remaps_parent_cache() {
    let mut b = Bodies::with_capacity(8);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.push(10.0, 0.0, 0.0, 0.1, 1.0, BodyKind::Planet);
    b.push(20.0, 0.0, 0.0, 0.1, 1.0, BodyKind::Planet);
    b.parent_cache = vec![None, Some(0), Some(1)];
    b.dead[1] = true;
    b.compact();
    assert_eq!(b.len(), 2);
    assert_eq!(b.parent_cache, vec![None, None], "dead parent -> None");

    let mut c = Bodies::with_capacity(8);
    for k in 0..4 {
        c.push(k as f64, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    }
    c.parent_cache = vec![None, None, Some(3), Some(2)];
    c.dead[0] = true;
    c.compact();
    assert_eq!(c.parent_cache, vec![None, Some(2), Some(1)]);
}

/// `compact()` must survive a `parent_cache` that has been dropped.
///
/// The cache's only legal lengths are 0 and `n` (`assert_columns_consistent`),
/// and `copy_from` deliberately leaves it empty — the snapshot/replay path
/// depends on that. The copy loop used to index the cache unconditionally, so
/// the first death in a `copy_from`-built `Bodies` panicked with "index out of
/// bounds: the len is 0".
#[test]
fn j_compact_survives_a_dropped_parent_cache() {
    let mut src = Bodies::with_capacity(4);
    src.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    src.push(10.0, 0.0, 0.0, 0.1, 1.0, BodyKind::Planet);
    src.push(20.0, 0.0, 0.0, 0.1, 1.0, BodyKind::Planet);
    src.refresh_parent_cache();

    let mut b = Bodies::with_capacity(4);
    b.copy_from(&src);
    assert!(b.parent_cache.is_empty(), "copy_from drops the cache");
    // A live body after a dead one is what makes `compact` shift indices.
    b.dead[1] = true;
    b.compact();
    b.assert_columns_consistent();
    assert_eq!(b.len(), 2);
    assert!(b.parent_cache.is_empty(), "a dropped cache stays dropped");
    assert!(!b.parent_cache_valid, "a dropped cache is not valid");
    assert_eq!(b.m[1], 1.0, "compact lost a body");
    assert_eq!(b.id[1], 3, "compact shifted the wrong body");
}

/// Every per-body column survives `push`, `compact` and `copy_from` with the
/// same length.
///
/// `Bodies` is a struct of 33 parallel vectors, and an index into one is an
/// index into all of them. `assert_columns_consistent` runs after each of the
/// three in debug builds, so a column a future edit forgets to push, copy or
/// truncate trips at the edit rather than as a wrong mass, a stale name or an
/// index panic deep in the force loop. This test drives all three paths
/// through it, and keeps working under `cargo test --release`.
#[test]
fn j_columns_stay_aligned_across_push_compact_and_copy() {
    let mut b = Bodies::with_capacity(16);
    for k in 0..6 {
        b.push(k as f64, 0.0, 0.0, 0.0, 1.0 + k as f64, BodyKind::Planet);
    }
    b.pole[1] = Some([0.6, 0.0, 0.8]);
    b.pole[3] = Some([0.0, 1.0, 0.0]);
    b.assert_columns_consistent();
    assert_eq!(b.len(), 6);

    // Drop a body from the middle and one from the end: `compact` has to
    // truncate all 33 columns, not only the ones the step loop reads.
    b.dead[2] = true;
    b.dead[5] = true;
    b.compact();
    b.assert_columns_consistent();
    assert_eq!(b.len(), 4);
    assert_eq!(b.m[2], 4.0, "compaction moved the wrong body into slot 2");
    assert_eq!(b.pole[2], Some([0.0, 1.0, 0.0]), "compact lost the pole");

    let mut dst = Bodies::with_capacity(1);
    dst.copy_from(&b);
    dst.assert_columns_consistent();
    assert_eq!(dst.len(), b.len());
    assert_eq!(dst.pole, b.pole, "copy_from lost the pole column");
    assert_eq!(dst.id, b.id, "copy_from lost the id column");
}

// ===========================================================================
// t — multi-system spawn
// ===========================================================================

/// The three spawned suns must stay near their initial ring radius for 50
/// steps. `spawn_solar_systems_impl` gives each system the circular-ring
/// velocity for the ring's summed mutual potential, so the ring is in
/// equilibrium: a failure means `ring_sum` or `ring_slot` is wrong, and the
/// cluster collapses or flies apart.
///
/// Ignored because the fixture is three full Solar-System presets (~6 000
/// bodies); a three-body stand-in cannot exercise `ring_sum`/`ring_slot`.
#[test]
#[ignore = "tier=population; ~10s; three Solar-System presets (~6 000 bodies) advanced 50 steps"]
fn t_multi_system_ring() {
    let mut b = Bodies::with_capacity(32);
    let (_radius, ranges) = spawn_solar_systems_impl(&mut b, 3);
    let suns: Vec<usize> = (0..b.len())
        .filter(|&i| b.kind[i] == BodyKind::Star)
        .collect();
    assert_eq!(suns.len(), 3);
    let initial: Vec<(f64, f64)> = suns.iter().map(|&i| (b.x[i], b.y[i])).collect();
    for _ in 0..50 {
        advance(&mut b, DT);
    }
    for (k, &i) in suns.iter().enumerate() {
        let (x0, y0) = initial[k];
        let r0 = x0.hypot(y0).max(1.0);
        let r = b.x[i].hypot(b.y[i]);
        assert!(r < 3.0 * r0, "sun {i}: r={r:.0} from r0={r0:.0}",);
    }
    let _ = ranges;
}

/// Every spawned planet in a 3-system run must be bound to the sun it was
/// spawned around — not a foreign one — and on a near-circular orbit. Belts
/// and debris are skipped: they may be unbound by design (Hildas, comets).
/// Moons are skipped too: their velocity is dominated by the planet orbit,
/// so "bound to nearest sun" is the wrong test.
#[test]
fn t_multi_system_planets_bound_to_own_sun() {
    let mut b = Bodies::with_capacity(32);
    spawn_solar_systems(&mut b, 3);
    let suns: Vec<usize> = (0..b.len())
        .filter(|&i| b.kind[i] == BodyKind::Star)
        .collect();
    assert_eq!(suns.len(), 3);
    for i in 0..b.len() {
        if b.kind[i] != BodyKind::Planet {
            continue;
        }
        if b.origin[i] != BodyOrigin::Spawned {
            continue;
        }
        if b.m[i] < 0.01 {
            continue;
        }
        if is_moon(&b, i) {
            continue;
        }
        let mut nearest = suns[0];
        let mut best = f64::INFINITY;
        for &k in &suns {
            let d = (b.x[i] - b.x[k]).hypot(b.y[i] - b.y[k]);
            if d < best {
                best = d;
                nearest = k;
            }
        }
        let o = orbit_info(&b, i, nearest);
        assert!(o.bound, "planet {} not bound to nearest sun {}", i, nearest);
        // Preset eccentricities: Mercury 0.2056, most < 0.1. Cap at 0.3.
        assert!(o.ecc < 0.3, "planet {} ecc {:.4} too high", i, o.ecc);
    }
}

/// `rotate_frame_to_normal` is a rigid rotation of a spawned frame about its
/// host: it preserves every orbit's semi-major axis, eccentricity and
/// boundness, maps the frame plane onto the requested normal, leaves bodies
/// outside the frame untouched, and is a bit-exact no-op for a planar frame.
#[test]
fn frame_rotation_is_rigid_and_preserves_every_orbit() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(8);
    // A bystander before the host: the rotation must not touch it.
    let bystander = b.push(10.0, 20.0, 0.1, 0.2, 1.0, BodyKind::Planet);
    b.z[bystander] = 5.0;
    b.vz[bystander] = 0.3;
    b._pz[bystander] = 5.0;
    let host = push3(
        &mut b,
        [3.0 * au, -2.0 * au, 0.0],
        [0.2, -0.1, 0.0],
        M_SUN_ME,
        BodyKind::Star,
    );
    let centre = (b.x[host], b.y[host], b.vx[host], b.vy[host], b.m[host]);
    let (hx, hy, hz) = (b.x[host], b.y[host], b.z[host]);
    let (hvx, hvy, hvz) = (b.vx[host], b.vy[host], b.vz[host]);
    let mut rng = XorShift::new(7);
    let planets: Vec<usize> = [1.0, 5.0, 20.0]
        .iter()
        .map(|&a| push_kepler_about(&mut b, centre, a * au, 0.2, 1.0, &mut rng, BodyKind::Planet))
        .collect();
    // A massless probe exactly on the frame's +z axis: after the rotation its
    // offset from the host must be the requested normal itself.
    let probe = push3(
        &mut b,
        [hx, hy, hz + 1.0],
        [hvx, hvy, hvz],
        1e-9,
        BodyKind::Planet,
    );
    // Relative states and unit orbit normals of the planets before rotation.
    let before: Vec<([f64; 3], [f64; 3], [f64; 3], f64, f64, bool)> = planets
        .iter()
        .map(|&i| {
            let r = [b.x[i] - hx, b.y[i] - hy, b.z[i] - hz];
            let v = [b.vx[i] - hvx, b.vy[i] - hvy, b.vz[i] - hvz];
            let h = [
                r[1] * v[2] - r[2] * v[1],
                r[2] * v[0] - r[0] * v[2],
                r[0] * v[1] - r[1] * v[0],
            ];
            let hm = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
            let h0 = if hm > 0.0 {
                [h[0] / hm, h[1] / hm, h[2] / hm]
            } else {
                [0.0, 0.0, 1.0]
            };
            let o = orbit_info(&b, i, host);
            (r, v, h0, o.semi_major, o.ecc, o.bound)
        })
        .collect();
    let fixed = (
        b.x[bystander],
        b.y[bystander],
        b.z[bystander],
        b.vx[bystander],
        b.vy[bystander],
        b.vz[bystander],
    );

    // Planar frame: exactly a no-op, body for body.
    b.pole[probe] = Some([0.0, 0.0, 1.0]);
    b.set_spin_vec(probe, [0.2, -0.3, 0.4]);
    let snapshot: Vec<[f64; 6]> = (0..b.len())
        .map(|i| [b.x[i], b.y[i], b.z[i], b.vx[i], b.vy[i], b.vz[i]])
        .collect();
    let end = b.len();
    rotate_frame_to_normal(&mut b, host, 2, end, [0.0, 0.0, 1.0], (0.0, 0.0));
    for (i, s) in snapshot.iter().enumerate() {
        assert_eq!(
            [b.x[i], b.y[i], b.z[i], b.vx[i], b.vy[i], b.vz[i]],
            *s,
            "body {i} moved in the flat no-op"
        );
    }
    assert_eq!(b.pole[probe], Some([0.0, 0.0, 1.0]));
    assert_eq!(b.spin_vec(probe), [0.2, -0.3, 0.4]);

    let normal = {
        let v = [0.3f64, -0.4, 0.5];
        let m = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / m, v[1] / m, v[2] / m]
    };
    let tilt = (0.4, 1.1);
    let want = tilted_normal(normal, tilt);
    let (e1, e2) = plane_basis_pub(want);
    let rot = |w: [f64; 3]| [0, 1, 2].map(|k| w[0] * e1[k] + w[1] * e2[k] + w[2] * want[k]);
    assert_eq!(probe + 1, end, "probe {probe}, end {end}");
    rotate_frame_to_normal(&mut b, host, 2, end, normal, tilt);

    assert_eq!(
        (
            b.x[bystander],
            b.y[bystander],
            b.z[bystander],
            b.vx[bystander],
            b.vy[bystander],
            b.vz[bystander],
        ),
        fixed,
        "the rotation touched a body before the frame"
    );
    // The probe's pole was local +z, so it must rotate with the frame.
    let pole = b.pole[probe].expect("probe pole");
    for k in 0..3 {
        assert!(
            (pole[k] - want[k]).abs() < 1e-12,
            "pole[{k}] = {} (want {})",
            pole[k],
            want[k]
        );
    }
    let spin = b.spin_vec(probe);
    let want_spin = rot([0.2, -0.3, 0.4]);
    for k in 0..3 {
        assert!(
            (spin[k] - want_spin[k]).abs() < 1e-12,
            "spin[{k}] = {} (want {})",
            spin[k],
            want_spin[k]
        );
    }
    // The frame's local +z now points along `want`.
    let d = [
        b.x[probe] - b.x[host],
        b.y[probe] - b.y[host],
        b.z[probe] - b.z[host],
    ];
    for k in 0..3 {
        assert!(
            (d[k] - want[k]).abs() < 1e-12,
            "frame +z maps to {d:?}, want {want:?}"
        );
    }
    // Every relative state is the same rigid rotation of its value before, so
    // the orbit shape is unchanged exactly (not merely to a tolerance).
    for (k, &i) in planets.iter().enumerate() {
        let (r0, v0, h0, a0, e0, bound0) = before[k];
        let r = [b.x[i] - b.x[host], b.y[i] - b.y[host], b.z[i] - b.z[host]];
        let v = [
            b.vx[i] - b.vx[host],
            b.vy[i] - b.vy[host],
            b.vz[i] - b.vz[host],
        ];
        for (got, want) in [(r, rot(r0)), (v, rot(v0))] {
            for q in 0..3 {
                assert!(
                    (got[q] - want[q]).abs() < 1e-9 * (1.0 + want[q].abs()),
                    "planet {i}: component {q} is not a rigid rotation"
                );
            }
        }
        let h = [
            r[1] * v[2] - r[2] * v[1],
            r[2] * v[0] - r[0] * v[2],
            r[0] * v[1] - r[1] * v[0],
        ];
        let hm = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
        let h = [h[0] / hm, h[1] / hm, h[2] / hm];
        let hr = rot(h0);
        for q in 0..3 {
            assert!(
                (h[q] - hr[q]).abs() < 1e-9,
                "planet {i}: orbit normal did not rotate with the frame"
            );
        }
        let o = orbit_info(&b, i, host);
        assert_eq!(o.bound, bound0, "planet {i} changed boundness");
        assert!(
            (o.semi_major / a0 - 1.0).abs() < 1e-9,
            "planet {i}: a {} vs {a0}",
            o.semi_major
        );
        assert!((o.ecc - e0).abs() < 1e-9, "planet {i}: e {} vs {e0}", o.ecc);
    }
}

/// `embed_frame_at_host` lifts a system built in the reference plane to a host
/// at `z != 0`: every body in the frame gains exactly the host's z and vz,
/// its in-plane state is untouched, and a host already in the plane is a
/// bit-exact no-op.
#[test]
fn embed_frame_lifts_a_system_to_its_host_plane() {
    let mut b = Bodies::with_capacity(6);
    let host = push3(
        &mut b,
        [1.0, 2.0, 30.0],
        [0.1, 0.2, -0.3],
        M_SUN_ME,
        BodyKind::Star,
    );
    for k in 0..3 {
        push3(
            &mut b,
            [3.0 + k as f64, 2.0, 0.0],
            [0.0, 1.0 + k as f64, 0.0],
            1.0,
            BodyKind::Planet,
        );
    }
    let keep: Vec<(f64, f64, f64, f64)> = (host + 1..b.len())
        .map(|i| (b.x[i], b.y[i], b.vx[i], b.vy[i]))
        .collect();
    let end = b.len();
    embed_frame_at_host(&mut b, host, host + 1, end);
    for (k, i) in (host + 1..b.len()).enumerate() {
        assert_eq!(
            (b.x[i], b.y[i], b.vx[i], b.vy[i]),
            keep[k],
            "in-plane state changed"
        );
        assert!((b.z[i] - 30.0).abs() < 1e-12, "z {} not lifted", b.z[i]);
        assert!((b.vz[i] + 0.3).abs() < 1e-12, "vz {} not lifted", b.vz[i]);
        assert_eq!(b._pz[i], b.z[i]);
    }

    // A host already in the plane is exactly a no-op.
    let mut c = Bodies::with_capacity(2);
    let h = push3(
        &mut c,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        M_SUN_ME,
        BodyKind::Star,
    );
    let p = push3(
        &mut c,
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        1.0,
        BodyKind::Planet,
    );
    let before = [c.x[p], c.y[p], c.z[p], c.vx[p], c.vy[p], c.vz[p]];
    let end = c.len();
    embed_frame_at_host(&mut c, h, p, end);
    assert_eq!(
        [c.x[p], c.y[p], c.z[p], c.vx[p], c.vy[p], c.vz[p]],
        before,
        "planar host moved a body"
    );
}

/// `outer_star_hill` measures the Hill radius of an outer star against
/// everything interior to it: it ignores the star itself and dead bodies, and
/// scales as the cube root of the star-to-interior mass ratio.
#[test]
fn outer_star_hill_excludes_the_star_and_dead_bodies() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(4);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let star = push3(
        &mut b,
        [500.0 * au, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        0.5 * M_SUN_ME,
        BodyKind::Star,
    );
    let want = 500.0 * au * (0.5 / 3.0f64).cbrt();
    assert!((outer_star_hill(&b, star) - want).abs() < 1e-9 * want);

    // A dead body is not interior mass.
    let dead = b.push(100.0 * au, 0.0, 0.0, 0.0, 10.0 * M_SUN_ME, BodyKind::Star);
    b.dead[dead] = true;
    assert!((outer_star_hill(&b, star) - want).abs() < 1e-9 * want);

    // ...but a live one is, and it drags the reference centre toward itself.
    b.dead[dead] = false;
    let got = outer_star_hill(&b, star);
    assert!(
        got.is_finite() && got > 0.0 && got < want,
        "live interior mass must shrink the Hill radius: got {got}, flat {want}"
    );
}

/// The outer-star ring window follows the host: its outer edge is capped at
/// 10 snow lines (an M dwarf's ring stays at a few AU, an A star's can reach
/// the 56 AU ceiling), its inner edge never falls inside 1 AU or 3 stellar
/// radii, and a Hill sphere smaller than the stellar floor gets no ring.
#[test]
fn outer_star_ring_window_follows_the_snow_line() {
    let m_dwarf = outer_ring_window(100.0, 0.3, 0.002, 0.0).unwrap();
    let solar = outer_ring_window(100.0, 2.7, 0.005, 0.0).unwrap();
    let a_star = outer_ring_window(100.0, 10.0, 0.02, 0.0).unwrap();
    eprintln!("outer rings: M {m_dwarf:?} solar {solar:?} A {a_star:?}");
    assert!(
        m_dwarf.1 <= 3.0 + 1e-9,
        "M dwarf ring reaches {}",
        m_dwarf.1
    );
    assert!(solar.1 > m_dwarf.1 && a_star.1 > solar.1);
    for (lo, hi) in [m_dwarf, solar, a_star] {
        assert!(lo >= 1.0, "inner edge {lo} inside the floor");
        assert!(hi > lo && hi <= 56.0 && hi <= 50.0 * 1.001);
    }
    assert!(outer_ring_window(0.2, 2.7, 0.005, 0.0).is_none());
    assert!(outer_ring_window(100.0, 2.7, 20.0, 0.0).is_none());
}

/// A star's own planetary frame must not overlap its ring: the ring's inner
/// edge starts outside the frame's outer stability limit, and a frame that
/// fills the available annulus leaves no ring at all.
#[test]
fn outer_ring_window_respects_frame_extent() {
    // The unconstrained ring starts at 0.15·r_hill = 15 AU for a 100-AU Hill
    // radius; a frame out to 20 AU pushes it to 21 AU.
    let plain = outer_ring_window(100.0, 2.7, 0.005, 0.0).unwrap();
    let framed = outer_ring_window(100.0, 2.7, 0.005, 20.0).unwrap();
    assert!(
        (framed.0 - 21.0).abs() < 1e-9,
        "ring starts at {}",
        framed.0
    );
    assert!(framed.0 > plain.0);
    assert!((framed.1 - plain.1).abs() < 1e-9, "outer edge moved");
    // A frame wider than the available annulus leaves nowhere for a ring.
    assert!(outer_ring_window(100.0, 2.7, 0.005, 40.0).is_none());
    // A non-finite frame extent is treated as "no frame".
    assert!(outer_ring_window(100.0, 2.7, 0.005, f64::INFINITY).is_some());
}

/// A ring that reaches inside the host's snow line is rocky there and icy
/// outside it, while keeping the `KuiperCold` origin that labels it debris.
#[test]
fn outer_star_ring_composition_follows_the_snow_line() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(8);
    b.push(0.0, 0.0, 0.0, 0.0, 4.0 * M_SUN_ME, BodyKind::Star);
    let star = push3(
        &mut b,
        [30.0 * au, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        M_SUN_ME,
        BodyKind::Star,
    );
    b.age_gyr[star] = 4.6;
    b.set_mass(star, M_SUN_ME);
    let r_hill = outer_star_hill(&b, star);
    let mut rng = XorShift::new(7);
    let _ = spawn_outer_star_debris(&mut b, star, [0.0, 0.0, 1.0], r_hill, 0.0, 400, &mut rng);
    let snow = (2.7 * luminosity_of(&b, star).max(1e-6).sqrt()).max(1.0);
    let (mut rocky, mut icy) = (0usize, 0usize);
    for i in 2..b.len() {
        assert_eq!(b.origin[i], BodyOrigin::KuiperCold);
        let a_au = orbit_info(&b, i, star).semi_major / au;
        if a_au < snow {
            rocky += 1;
            assert_eq!(b.class[i], BodyClass::Rocky, "body {i} at {a_au} AU");
        } else {
            icy += 1;
            assert_eq!(b.class[i], BodyClass::Icy, "body {i} at {a_au} AU");
        }
    }
    assert_eq!(rocky + icy, 400);
    assert!(
        rocky > 0 && icy > 0,
        "composition did not split at the snow line ({snow} AU): rocky {rocky}, icy {icy}"
    );
}

/// The ring's total mass follows the Kuiper-belt law times the ring share,
/// independently of how many tracers the body budget grants: 200 and 400
/// tracers carry the same measured mass (one dominant body plus the tracer
/// population). The returned IR proxy is finite and bounded.
#[test]
fn outer_ring_mass_follows_the_belt_law() {
    let au = au_in_gm();
    let build = |budget: usize| {
        let mut b = Bodies::with_capacity(1 + budget);
        b.push(0.0, 0.0, 0.0, 0.0, 4.0 * M_SUN_ME, BodyKind::Star);
        let star = push3(
            &mut b,
            [30.0 * au, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            M_SUN_ME,
            BodyKind::Star,
        );
        b.age_gyr[star] = 4.6;
        b.set_mass(star, M_SUN_ME);
        let r_hill = outer_star_hill(&b, star);
        // Replay the law from the same starting state to know the total.
        let mut rng = XorShift::new(7);
        let mut probe = rng.clone();
        let expected = belt_mass_earth_outer(1.0, 0.0, 4.6, &mut probe) * OUTER_RING_MASS_FRAC;
        let ir =
            spawn_outer_star_debris(&mut b, star, [0.0, 0.0, 1.0], r_hill, 0.0, budget, &mut rng);
        let got: f64 = (2..b.len()).map(|i| b.m[i]).sum();
        (got, expected, ir)
    };
    let (got400, expected, ir) = build(400);
    let (got200, _, _) = build(200);
    assert!(expected > 0.0, "expected total {expected}");
    for got in [got200, got400] {
        assert!(
            (got / expected - 1.0).abs() < 0.02,
            "ring mass {got} vs expected {expected}"
        );
    }
    assert!(
        ir.is_finite() && (0.0..=1.0).contains(&ir),
        "ring IR proxy {ir}"
    );
}

/// The formation-history pass moves old giant hosts' giants inward, keeps the
/// ordering, and shifts each moon by its giant's Δv so the moon's relative
/// orbit is unchanged exactly.
#[test]
fn giant_migration_history_moves_giants_inward() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(8);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mut rng = XorShift::new(7);
    let g1 = push_kepler(
        &mut b,
        sun,
        5.0 * au,
        0.05,
        JUPITER_MASS,
        &mut rng,
        BodyKind::Planet,
    );
    let g2 = push_kepler(
        &mut b,
        sun,
        9.0 * au,
        0.05,
        95.2,
        &mut rng,
        BodyKind::Planet,
    );
    let moon = push_circular_about(
        &mut b,
        g1,
        [0.0, 0.0, 1.0],
        (0.0, 0.0),
        0.05 * au,
        0.7,
        1e-4,
        BodyKind::Planet,
    );
    b.origin[g1] = BodyOrigin::Spawned;
    b.origin[g2] = BodyOrigin::Spawned;
    b.refresh_parent_cache();
    let moon_before = orbit_info(&b, moon, g1);
    let mut placed = vec![(g1, JUPITER_MASS, 5.0), (g2, 95.2, 9.0)];
    apply_giant_migration_pass(&mut b, &mut placed);
    let a1 = orbit_info(&b, g1, sun).semi_major / au;
    let a2 = orbit_info(&b, g2, sun).semi_major / au;
    assert!(a1 < 5.0, "inner giant did not migrate: {a1} AU");
    assert!(a2 < 9.0, "outer giant did not migrate: {a2} AU");
    assert!(a2 > a1, "giant ordering changed: {a1} then {a2}");
    assert!((placed[0].2 - a1).abs() < 1e-9);
    assert!((placed[1].2 - a2).abs() < 1e-9);
    let moon_after = orbit_info(&b, moon, g1);
    assert!(moon_after.bound, "the moon was unbound by the pass");
    assert!(
        (moon_after.semi_major / moon_before.semi_major - 1.0).abs() < 1e-9,
        "moon orbit changed: {} -> {}",
        moon_before.semi_major,
        moon_after.semi_major
    );
    for i in 0..b.len() {
        assert!(b.vx[i].is_finite() && b.vy[i].is_finite() && b.vz[i].is_finite());
    }
    assert!(
        !b.parent_cache_valid,
        "the pass left the parent cache valid"
    );
}

/// The scattering end-state raises eccentricity and inclination while keeping
/// the semi-major axes and every moon's relative orbit; a hot Jupiter is left
/// alone, and an already-unstable layout is rolled back exactly.
#[test]
fn giant_scatter_pass_raises_e_and_i_but_keeps_stability() {
    let au = au_in_gm();
    let build = || {
        let mut b = Bodies::with_capacity(8);
        let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        let mut rng = XorShift::new(7);
        let g1 = push_kepler(
            &mut b,
            sun,
            5.0 * au,
            0.05,
            JUPITER_MASS,
            &mut rng,
            BodyKind::Planet,
        );
        let g2 = push_kepler(
            &mut b,
            sun,
            15.0 * au,
            0.05,
            95.2,
            &mut rng,
            BodyKind::Planet,
        );
        let moon = push_circular_about(
            &mut b,
            g1,
            [0.0, 0.0, 1.0],
            (0.0, 0.0),
            0.05 * au,
            0.7,
            1e-4,
            BodyKind::Planet,
        );
        b.origin[g1] = BodyOrigin::Spawned;
        b.origin[g2] = BodyOrigin::Spawned;
        let placed = vec![(g1, JUPITER_MASS, 5.0), (g2, 95.2, 15.0)];
        (b, sun, g1, g2, moon, placed)
    };
    let (mut b, sun, g1, g2, moon, mut placed) = build();
    let moon_before = orbit_info(&b, moon, g1);
    let mut rng = XorShift::new(11);
    apply_giant_scatter_pass(&mut b, &mut placed, &mut rng);
    let o1 = orbit_info(&b, g1, sun);
    let o2 = orbit_info(&b, g2, sun);
    assert!(
        o1.ecc > 0.06 || o2.ecc > 0.06,
        "scattering did not raise eccentricity: {} {}",
        o1.ecc,
        o2.ecc
    );
    assert!(o1.inc > 0.0 || o2.inc > 0.0, "no inclination kick");
    assert!((o1.semi_major / au - 5.0).abs() < 1e-9);
    assert!((o2.semi_major / au - 15.0).abs() < 1e-9);
    let moon_after = orbit_info(&b, moon, g1);
    assert!(
        (moon_after.semi_major / moon_before.semi_major - 1.0).abs() < 1e-9,
        "moon orbit changed"
    );
}

/// A hot Jupiter is tidally circularised; the scatter pass must not touch it.
#[test]
fn giant_scatter_pass_skips_hot_jupiters() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(2);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mut rng = XorShift::new(7);
    let hj = push_kepler(
        &mut b,
        sun,
        0.05 * au,
        0.01,
        JUPITER_MASS,
        &mut rng,
        BodyKind::Planet,
    );
    b.origin[hj] = BodyOrigin::Spawned;
    let before = (b.x[hj], b.y[hj], b.z[hj], b.vx[hj], b.vy[hj], b.vz[hj]);
    let mut placed = vec![(hj, JUPITER_MASS, 0.05)];
    apply_giant_scatter_pass(&mut b, &mut placed, &mut XorShift::new(3));
    assert_eq!(
        (b.x[hj], b.y[hj], b.z[hj], b.vx[hj], b.vy[hj], b.vz[hj]),
        before,
        "hot Jupiter was scattered"
    );
}

/// An unstable giant layout (inside five mutual Hill radii) is rejected and
/// rolled back exactly.
#[test]
fn giant_scatter_pass_reverts_an_unstable_layout() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(4);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mut rng = XorShift::new(7);
    let g1 = push_kepler(
        &mut b,
        sun,
        5.0 * au,
        0.05,
        JUPITER_MASS,
        &mut rng,
        BodyKind::Planet,
    );
    let g2 = push_kepler(
        &mut b,
        sun,
        5.2 * au,
        0.05,
        JUPITER_MASS,
        &mut rng,
        BodyKind::Planet,
    );
    b.origin[g1] = BodyOrigin::Spawned;
    b.origin[g2] = BodyOrigin::Spawned;
    let before: Vec<(f64, f64)> = [g1, g2]
        .iter()
        .map(|&i| {
            let o = orbit_info(&b, i, sun);
            (o.semi_major, o.ecc)
        })
        .collect();
    let mut placed = vec![(g1, JUPITER_MASS, 5.0), (g2, JUPITER_MASS, 5.2)];
    apply_giant_scatter_pass(&mut b, &mut placed, &mut XorShift::new(3));
    for (k, &i) in [g1, g2].iter().enumerate() {
        let o = orbit_info(&b, i, sun);
        assert!(
            (o.semi_major / before[k].0 - 1.0).abs() < 1e-12 && (o.ecc - before[k].1).abs() < 1e-12,
            "unstable layout was not rolled back"
        );
    }
}

/// A young host must not get the scattering gate: its live early-evolution
/// dynamics is the real process, and the gate consumes no draw.
#[test]
fn scatter_history_skips_young_hosts() {
    let mut b = Bodies::with_capacity(1);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mut placed: Vec<(usize, f64, f64)> = Vec::new();
    let mut gate = XorShift::new(3);
    let mut expect = gate.clone();
    scatter_giant_history(&mut b, &mut placed, 0.1, &mut gate);
    assert_eq!(gate.next_u32(), expect.next_u32(), "young path drew");
}

/// The migration end-state guard rejects a crossing, an orbit inside the
/// chain/host floor, a non-finite radius, and a missing host.
#[test]
fn giant_layout_guard_rejects_crossings() {
    assert!(giant_layout_is_stable(
        &[(1, JUPITER_MASS, 5.0), (2, 95.2, 9.0)],
        M_SUN_ME,
        0.1
    ));
    assert!(!giant_layout_is_stable(
        &[(1, JUPITER_MASS, 9.0), (2, 95.2, 5.0)],
        M_SUN_ME,
        0.1
    ));
    assert!(!giant_layout_is_stable(
        &[(1, JUPITER_MASS, 5.0), (2, 95.2, 5.1)],
        M_SUN_ME,
        0.1
    ));
    assert!(!giant_layout_is_stable(
        &[(1, JUPITER_MASS, 0.01)],
        M_SUN_ME,
        0.1
    ));
    assert!(!giant_layout_is_stable(
        &[(1, JUPITER_MASS, f64::NAN)],
        M_SUN_ME,
        0.1
    ));
    assert!(!giant_layout_is_stable(&[(1, JUPITER_MASS, 5.0)], 0.0, 0.1));
}

/// A young host must not get the history pass: its live early-evolution
/// migration runs later, and the gate must not even consume a draw.
#[test]
fn migration_history_skips_young_hosts() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(4);
    let sun = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mut rng = XorShift::new(7);
    let g = push_kepler(
        &mut b,
        sun,
        5.0 * au,
        0.05,
        JUPITER_MASS,
        &mut rng,
        BodyKind::Planet,
    );
    b.refresh_parent_cache();
    let mut placed = vec![(g, JUPITER_MASS, 5.0)];
    let v = [b.vx[g], b.vy[g], b.vz[g]];
    let mut gate = XorShift::new(3);
    let mut expect = gate.clone();
    migrate_giant_history(&mut b, &mut placed, 0.1, &mut gate);
    assert_eq!(placed[0].2, 5.0, "a young giant moved");
    assert_eq!([b.vx[g], b.vy[g], b.vz[g]], v);
    assert_eq!(
        gate.next_u32(),
        expect.next_u32(),
        "the young path consumed a draw"
    );
}

// ===========================================================================
// aa — spawn variants
// ===========================================================================

/// `spawn_random_systems(_, 20, _, 3)` must produce 3 systems, a body count
/// in the plausible range (realistic spawning under-fills `body_count` —
/// typically 5–15 bodies per system), and non-overlapping layout.
#[test]
fn aa_random_systems_ring_and_count() {
    let mut b = Bodies::with_capacity(64);
    let infos = spawn_random_systems(&mut b, 20, 42, 3);
    // 3 × (5–15) = 15–45 expected; 10–60 gives headroom on both sides.
    assert!(
        (10..=60).contains(&b.len()),
        "3 systems of n=20 produced {} bodies",
        b.len()
    );
    assert_eq!(infos.len(), 3);
    let max_r: f64 = (0..b.len())
        .map(|i| b.x[i].hypot(b.y[i]))
        .fold(0.0, f64::max);
    assert!(
        max_r > 1000.0,
        "systems should not pile at origin: {}",
        max_r
    );
}

/// `spawn_solar_system` must produce a Sun at the preset age (4.6 Gyr), an
/// Earth at ~1 AU, and at least the 9 preset planets. Belt bodies join them,
/// so the exact count depends on `PRESET_BELT_BUDGET`.
#[test]
fn solar_preset_loads_at_present_age() {
    let preset = solar_system_preset();
    assert_eq!(preset.name, "Solar System");
    // 8 planets + 8 dwarfs + 8 named main-belt asteroids + 4 TNOs + 2 centaurs
    // + 3 comets. The count is deliberate: it is the one place a body that fell
    // out of the JSON during an edit shows up. Moons live in the planets'
    // `moons` arrays and are not counted here.
    assert_eq!(preset.planets.len(), 33);
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);
    assert!(b.len() >= 9, "Solar System spawned {} bodies", b.len());
    assert_eq!(b.kind[0], BodyKind::Star);
    assert_eq!(b.kind[0], BodyKind::Star);
    assert!(
        (b.age_gyr[0] - 4.6).abs() < 1e-9,
        "preset star age = {}",
        b.age_gyr[0]
    );
    assert_eq!(b.m[0], M_SUN_ME);
    let earth = (0..b.len())
        .find(|&i| (b.m[i] - 1.0).abs() < 1e-9)
        .expect("earth");
    let o = orbit_info(&b, earth, 0);
    assert!((o.semi_major / au_in_gm() - 1.0).abs() < 0.01);
}

/// Three independent Solar spawns must give each Earth a distinct azimuth,
/// i.e. the per-system phase seed actually varies. A failure means the
/// spawner is not seeding per-system RNG correctly, and the multi-system
/// ring degenerates to a single phase.
#[test]
fn solar_ring_systems_have_independent_phases() {
    let mut b = Bodies::with_capacity(0);
    spawn_solar_systems(&mut b, 3);
    assert!(
        b.len() >= 27,
        "expected at least 27 bodies, got {}",
        b.len()
    );
    let suns: Vec<usize> = (0..b.len())
        .filter(|&i| b.kind[i] == BodyKind::Star)
        .collect();
    assert_eq!(suns.len(), 3);
    // Earth is sun + 3 (Sun, Mercury, Venus, Earth).
    let ang: Vec<f64> = suns
        .iter()
        .map(|&s| (b.y[s + 3] - b.y[s]).atan2(b.x[s + 3] - b.x[s]))
        .collect();
    assert!((ang[0] - ang[1]).abs() > 1e-6 && (ang[1] - ang[2]).abs() > 1e-6);
}

/// The preset must spawn a dense belt (not just the 9 planets). 100 is the
/// loosest bound that still rules out an empty belt population.
#[test]
fn solar_preset_has_belt_bodies() {
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);
    let n_belt = (0..b.len()).filter(|&i| b.origin[i].is_belt()).count();
    assert!(n_belt > 100, "belt bodies: {}", n_belt);
}

/// Every belt population the Solar System preset declares must actually
/// appear. A miss means one of the belt spec branches in `belt_spec_for`
/// (asteroid, Kuiper cold/hot/resonant/scattered, Trojan, Hilda) is not
/// firing for the preset's parameters.
#[test]
fn solar_preset_has_every_belt_population() {
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);
    for o in [
        BodyOrigin::AsteroidBelt,
        BodyOrigin::KuiperCold,
        BodyOrigin::KuiperHot,
        BodyOrigin::KuiperResonant,
        BodyOrigin::KuiperScattered,
        BodyOrigin::Trojan,
        BodyOrigin::Hilda,
    ] {
        let n = (0..b.len()).filter(|&i| b.origin[i] == o).count();
        assert!(n > 0, "no bodies of origin {:?}", o);
    }
}

/// Mean-anomaly sampling must be uniform in *time*, not in true anomaly.
/// For e = 0.5, a time-uniform sampler spends (π/2 − e)/π ≈ 0.34 of its
/// time with r < a; a true-anomaly sampler would give 2/3 instead. So this
/// distinguishes the two conventions.
#[test]
fn mean_anomaly_sampling_is_uniform_in_time() {
    let mut b = Bodies::with_capacity(1000);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mut rng = XorShift::new(7);
    for _ in 0..1000 {
        push_kepler(&mut b, 0, 5.0, 0.5, 1.0, &mut rng, BodyKind::Planet);
    }
    let near = (1..b.len()).filter(|&i| b.x[i].hypot(b.y[i]) < 5.0).count();
    let f = near as f64 / 1000.0;
    let expect = (std::f64::consts::FRAC_PI_2 - 0.5) / std::f64::consts::PI;
    assert!(
        (f - expect).abs() < 0.05,
        "fraction r<a: {} (expect {})",
        f,
        expect
    );
}

/// `body_count` is a strict ceiling for `spawn_system`: a sparse system may
/// under-fill it, but no path (belts, comets, background debris, moons) may
/// exceed it. Twenty draws keep the unit tier fast; the population twin
/// `spawn_never_exceeds_body_count` covers seeds 200–400.
#[test]
fn random_systems_never_exceed_body_count() {
    for seed in 0..20u128 {
        let mut b = Bodies::with_capacity(100);
        spawn_system(&mut b, 100, seed);
        assert!(b.len() <= 100, "seed {}: {} bodies", seed, b.len());
    }
}

/// `push` seeds `bulk_density` so that `radius_from_density` reproduces
/// `planet_true_r` at the body's initial mass. This is what keeps a
/// freshly-spawned planet visually the same size as before the bulk-density
/// change.
#[test]
fn default_density_matches_mass_radius_law() {
    let mut b = Bodies::with_capacity(4);
    for &m in &[0.01, 1.0, 5.0, 100.0] {
        let i = b.push(1.0, 0.0, 0.0, 0.0, m, BodyKind::Planet);
        assert!((b.radius_now(i) - planet_true_r(m)).abs() / planet_true_r(m) < 1e-9);
    }
}

/// `spawn_solar_system` and `spawn_from_preset(solar_system_preset())` must
/// agree on body count. The UI's "systems" row multiplies this count by
/// system count; the old code hard-coded 9 and the row read "1 × 9" while
/// the body row read "214".
#[test]
fn solar_system_spawn_count_matches_preset() {
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);
    let mut b2 = Bodies::with_capacity(0);
    spawn_from_preset(&mut b2, &solar_system_preset());
    assert_eq!(b.len(), b2.len());
    assert!(
        b.len() > 100,
        "Solar System produced only {} bodies",
        b.len()
    );
}

/// `fit` on the Solar preset must reach Neptune (30 AU ≈ 4500 Gm). A
/// smaller extent would clip the outer solar system off-screen.
#[test]
fn fit_solar_includes_neptune() {
    let neptune_gm = 30.07 * au_in_gm();
    assert!(
        solar_extent_gm(1) >= neptune_gm,
        "solar_extent {} < Neptune {}",
        solar_extent_gm(1),
        neptune_gm
    );
}

/// R on the Solar preset must re-phase the planets: two different phase
/// seeds must put Earth at different azimuths. A failure means the reset
/// path is not threading the seed through the spawner.
#[test]
fn solar_reset_changes_phases() {
    let mut b1 = Bodies::with_capacity(0);
    spawn_solar_system_seeded(&mut b1, 0xC0DE);
    let mut b2 = Bodies::with_capacity(0);
    spawn_solar_system_seeded(&mut b2, 0xC0DF);
    assert_eq!(b1.len(), b2.len());
    let earth1 = (0..b1.len())
        .find(|&i| (b1.m[i] - 1.0).abs() < 1e-9)
        .expect("earth 1");
    let earth2 = (0..b2.len())
        .find(|&i| (b2.m[i] - 1.0).abs() < 1e-9)
        .expect("earth 2");
    let a1 = b1.y[earth1].atan2(b1.x[earth1]);
    let a2 = b2.y[earth2].atan2(b2.x[earth2]);
    assert!((a1 - a2).abs() > 1e-6, "phases identical: {a1} vs {a2}");
}

/// Collisions inside `step_block` must trigger a tree rebuild. If they don't,
/// stale body indices either panic or silently compute wrong forces. This
/// exercises the `stats_before != stats_after` rebuild path by seeding 20
/// overlapping pairs that force ≥20 merges in five steps.
#[test]
fn step_block_with_collisions_runs_clean() {
    let mut b = Bodies::with_capacity(800);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mut rng = XorShift::new(7);
    for k in 0..696 {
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
    for k in 0..20 {
        let r = 5.0 + (k as f64) * 1.5;
        let th = 0.1 + (k as f64) * 0.3;
        let vc = (G * M_SUN_ME / r).sqrt();
        let (x, y) = (r * th.cos(), r * th.sin());
        b.push(x, y, -vc * th.sin(), vc * th.cos(), 1.0, BodyKind::Planet);
        b.push(
            x + 0.01,
            y,
            -vc * th.sin(),
            vc * th.cos(),
            1.0,
            BodyKind::Planet,
        );
    }
    compute_accel(&mut b);
    for step in 0..5 {
        advance(&mut b, DT);
        fuzz_assert_sane(&b, &format!("collision step {step}"));
    }
    assert!(b.stats.merges >= 20, "expected ≥ 20 merges");
}

// --- ring geometry ---------------------------------------------------------

/// `ring_radius_for_extent` must never shrink below `solar_ring_radius_gm(n)`
/// and must widen to 3× the widest system extent. A failure means wide
/// binaries overlap their neighbours at spawn.
#[test]
fn m1_ring_accommodates_wide_binary() {
    assert!((ring_radius_for_extent(3, 0.0) - solar_ring_radius_gm(3)).abs() < 1e-9);
    assert!((ring_radius_for_extent(2, 44_880.0) - 3.0 * 44_880.0).abs() < 1e-6);
    assert_eq!(ring_radius_for_extent(1, 1e9), 0.0);
    for seed in 0..500u128 {
        let mut b = Bodies::with_capacity(0);
        let (infos, ranges) = spawn_random_systems_impl(&mut b, 30, seed, 2);
        let wide = infos
            .iter()
            .any(|i| i.binary.is_some_and(|bi| bi.a_au > 100.0));
        if !wide {
            continue;
        }
        let c: Vec<(f64, f64)> = ranges.iter().map(|&r| range_com(&b, r)).collect();
        let reach: Vec<f64> = ranges
            .iter()
            .zip(&c)
            .map(|(&(s, e), &(cx, cy))| {
                (s..e)
                    .map(|i| (b.x[i] - cx).hypot(b.y[i] - cy))
                    .fold(0.0, f64::max)
            })
            .collect();
        let d = (c[0].0 - c[1].0).hypot(c[0].1 - c[1].1);
        assert!(
            d > reach[0] + reach[1],
            "seed {seed}: d {d} reach {reach:?}"
        );
        return;
    }
    panic!("no wide binary in 500 seeds - adjust seed range");
}

/// `ring_slots` must scatter systems radially. A failure means the semi-major
/// axis jitter (±15 % around the ring radius) has been lost, collapsing the
/// ring to a single radius.
#[test]
fn m2_radial_scatter() {
    let mut b = Bodies::with_capacity(0);
    let _ = spawn_random_systems(&mut b, 5, 42, 6);
    let prim: Vec<f64> = (0..b.len())
        .filter(|&i| is_host_kind(b.kind[i]))
        .map(|i| b.x[i].hypot(b.y[i]))
        .collect();
    assert!(prim.len() >= 6);
    let ring = solar_ring_radius_gm(6);
    let min_r = prim.iter().copied().fold(f64::INFINITY, f64::min);
    let max_r = prim.iter().copied().fold(0.0, f64::max);
    assert!(max_r - min_r > 0.05 * ring, "no radial scatter");
}

/// `ring_theta` must add jitter of exactly ±0.15 polygon steps. A failure
/// means the angular jitter coefficient has changed or the base angle is off.
#[test]
fn m3_angular_jitter() {
    let n = 6usize;
    let step = std::f64::consts::TAU / n as f64;
    let lo = ring_theta(n, 2, 0.0);
    let hi = ring_theta(n, 2, 1.0);
    assert!(((hi - lo) / step - 0.3).abs() < 1e-12);
    assert!((ring_theta(n, 2, 0.5) - 2.0 * step).abs() < 1e-12);
    let masses = vec![1.0; n];
    let a = ring_slots(n, 1, 1e4, &masses);
    let c = ring_slots(n, 2, 1e4, &masses);
    let differs = (0..n).any(|k| {
        let ta = a[k].1.atan2(a[k].0);
        let tc = c[k].1.atan2(c[k].0);
        (ta - tc).abs() > 0.05 * step
    });
    assert!(differs, "seeds give the same angles");
}

/// `ring_slot` must give the e = 0 circular speed for the summed ring
/// potential, and speed must scale as √m (Kepler's third law at fixed `a`).
#[test]
fn m4_per_system_speed() {
    let s = ring_sum(4);
    let speed = |m: f64| {
        let (_, _, vx, vy) = ring_slot(m, s, 1e4, 0.0, 0.0, 0.0);
        vx.hypot(vy)
    };
    assert!((speed(10.0) / speed(1.0) - 10f64.sqrt()).abs() < 1e-9);
    assert!((speed(2.0) - (G * 2.0 * s / 1e4).sqrt()).abs() < 1e-9);
    let mut b = Bodies::with_capacity(0);
    let (_, ranges) = spawn_random_systems_impl(&mut b, 5, 42, 4);
    let v: Vec<f64> = ranges
        .iter()
        .map(|&(s, e)| {
            let m: f64 = (s..e).map(|i| b.m[i]).sum();
            let px: f64 = (s..e).map(|i| b.m[i] * b.vx[i]).sum::<f64>() / m;
            let py: f64 = (s..e).map(|i| b.m[i] * b.vy[i]).sum::<f64>() / m;
            px.hypot(py)
        })
        .collect();
    assert!(v.iter().all(|x| x.is_finite()));
    let (lo, hi) = (
        v.iter().copied().fold(f64::INFINITY, f64::min),
        v.iter().copied().fold(0.0, f64::max),
    );
    assert!(hi > lo * 1.0001, "all systems have the same speed: {v:?}");
}

/// The M5 rescale in `spawn_random_systems_impl` must keep each system within
/// [1, 60] bodies. A single body is legitimate: a BD + BD degenerate
/// (~1.7 % of systems) spawns no planets or belts, and the comet count is a
/// Poisson draw that can also come up empty.
#[test]
fn m5_body_count_scales_with_mass() {
    let mut any_scaled = false;
    for seed in 0..20u128 {
        let mut b = Bodies::with_capacity(0);
        let (_, ranges) = spawn_random_systems_impl(&mut b, 30, seed, 4);
        for &(s, e) in &ranges {
            assert!((1..=60).contains(&(e - s)), "seed {seed}: size {}", e - s);
            any_scaled |= e - s != 30;
        }
    }
    assert!(any_scaled, "no system was rescaled");
    let mut b = Bodies::with_capacity(0);
    let _ = spawn_random_systems(&mut b, 30, 5, 1);
    assert!(b.len() <= 30, "{} bodies", b.len());
}

/// `ring_slot` must produce states on the intended Kepler ellipse for
/// eccentric mutual orbits, and periapsis must be closer than apoapsis.
#[test]
fn m6_eccentric_mutual_orbits() {
    let s = ring_sum(6);
    let (m, a, e) = (3.0, 1e4, 0.3);
    let mu = G * m * s;
    for nu in [0.0, 1.0, 3.0] {
        let (x, y, vx, vy) = ring_slot(m, s, a, e, nu, 0.7);
        let r = x.hypot(y);
        let energy = 0.5 * (vx * vx + vy * vy) - mu / r;
        assert!((energy + mu / (2.0 * a)).abs() < 1e-9 * mu / a, "nu {nu}");
    }
    let (xp, yp, _, _) = ring_slot(m, s, a, e, 0.0, 0.0);
    let (xa, ya, _, _) = ring_slot(m, s, a, e, std::f64::consts::PI, 0.0);
    assert!(xa.hypot(ya) > 1.5 * xp.hypot(yp));
}

// --- planet-architecture statistics ----------------------------------------

/// Compact chains are "peas in a pod": a system either has a chain of two to
/// six compact planets or none at all. `P_COMPACT_CHAIN` is ~40 %, and with
/// the body budget, the ancient-migration pass and `ROCKY_A_MAX` clipping, a
/// *lone* compact planet is a minority mode (~12 %) rather than impossible —
/// these bounds pin that shape, not an exact rate.
#[test]
fn spawn_compact_chain_is_bimodal() {
    let (mut zero, mut one, mut chain) = (0u32, 0u32, 0u32);
    for seed in 0..1000u128 {
        let b = solar_mass_system(seed, 100);
        match count_compact_and_giants(&b).0 {
            0 => zero += 1,
            1 => one += 1,
            2..=6 => chain += 1,
            _ => {}
        }
    }
    // Measured with the current spawn mix: a chain is the common case, a
    // system with no compact planet is common, and a *lone* compact planet is
    // the minority mode (a chain that the body budget truncated, or a system
    // whose second planet had to be placed outside `ROCKY_A_MAX`).
    eprintln!("zero {zero} one {one} chain {chain}");
    assert!(one < 250, "exactly one compact planet: {}/1000", one);
    assert!(chain > 250, "2-6 compact planets: {}/1000", chain);
    assert!(zero > 300, "no compact planet: {}/1000", zero);
}

/// Compact chains and giant planets must coexist sometimes: a system with a
/// full 3+ super-Earth chain and a giant below is the standard Kepler
/// architecture (e.g. our own Solar System, if Jupiter counts as a giant).
#[test]
fn spawn_compact_and_giant_coexist() {
    let mut both = 0u32;
    for seed in 0..1000u128 {
        let b = solar_mass_system(seed, 100);
        let (c, g) = count_compact_and_giants(&b);
        if c >= 3 && g >= 1 {
            both += 1;
        }
    }
    assert!(both > 20, "systems with a chain and a giant: {}", both);
}

/// The IR-excess proxy must reproduce the observed old solar-type yield even
/// though the spawner's intrinsic belt occurrence is much higher: the model
/// produces a belt around ~78 % of old stars, but only its massive tail is
/// bright enough for a 24-μm excess survey (~20 % observed).
#[test]
fn belt_detectability_matches_ir_excess_surveys() {
    const N: u128 = 2000;
    let mut expected = 0.0;
    let mut belt_hosts = 0usize;
    for seed in 0..N {
        let (b, belt_ir) = solar_mass_system_at_proxy(seed, 60, 4.6);
        if (1..b.len()).any(|i| b.origin[i].is_belt()) {
            belt_hosts += 1;
        }
        expected += belt_ir;
    }
    let per_system = expected / N as f64;
    let per_belt = expected / belt_hosts.max(1) as f64;
    let intrinsic = belt_hosts as f64 / N as f64;
    eprintln!(
        "IR excess: {:.0}% of old solar-type systems, {:.0}% of belt hosts ({belt_hosts}/{N} belts)",
        100.0 * per_system,
        100.0 * per_belt
    );
    assert!(
        (0.12..=0.30).contains(&per_system),
        "old IR-excess yield {per_system}"
    );
    assert!(
        per_belt > per_system,
        "the conditional rate must exceed the unconditional one"
    );
    // The intrinsic belt rate is a different quantity: ~78% at 4.6 Gyr, so
    // most belts are too faint for the proxy's survey threshold.
    assert!(
        (0.60..=0.90).contains(&intrinsic),
        "intrinsic belt occurrence {intrinsic}"
    );
}

/// Sanity checks on the detectability proxy: monotone in belt mass, easier for
/// a closer belt, and zero for invalid inputs.
#[test]
fn debris_excess_proxy_is_monotone_and_finite() {
    let p = |m: f64| debris_excess_detectability(m, 1.0, 1.0, 30.0);
    assert!(
        p(0.001) < 0.05,
        "a trace belt is not detectable: {}",
        p(0.001)
    );
    assert!(p(0.03) < p(0.3), "mass must help");
    assert!(p(3.0) > 0.9, "a massive belt is detectable: {}", p(3.0));
    assert!(
        debris_excess_detectability(0.1, 1.0, 1.0, 5.0)
            > debris_excess_detectability(0.1, 1.0, 1.0, 50.0),
        "a closer belt must be easier to detect"
    );
    assert_eq!(debris_excess_detectability(0.0, 1.0, 1.0, 30.0), 0.0);
    assert_eq!(debris_excess_detectability(f64::NAN, 1.0, 1.0, 30.0), 0.0);
    assert_eq!(debris_excess_detectability(1.0, 0.0, 1.0, 30.0), 0.0);
    for m in [1e-6, 1e-3, 0.1, 1.0, 100.0] {
        let v = p(m);
        assert!(v.is_finite() && (0.0..=1.0).contains(&v), "m {m}: {v}");
    }
}

/// The Kuiper belt with a Jupiter at 5.2 AU must carry a mass in the observed
/// cold-classical range (median ≈ 0.03 M⊕) and the tracer population must
/// carry a reasonable fraction of that mass. The ±5× band accommodates the
/// log-normal scatter and the per-tracer mass cap.
#[test]
fn spawn_outer_belt_mass_realistic() {
    let centre = (0.0, 0.0, 0.0, 0.0, M_SUN_ME);
    let planets = [(1usize, 317.8, 5.2)];
    let mut spec_masses = Vec::new();
    let mut ratios = Vec::new();
    for seed in 0..300u128 {
        let mut rng = XorShift::new(seed.wrapping_mul(7919) + 1);
        let mut b = Bodies::with_capacity(2000);
        b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        let spec = belt_spec_for(
            &b,
            M_SUN_ME,
            0.0,
            4.6,
            &planets,
            2.7,
            0.1,
            f64::INFINITY,
            &mut rng,
        );
        let Some(outer) = &spec.outer else { continue };
        let frac: f64 = outer.populations.iter().map(|p| p.mass_frac).sum();
        let expected = spec.outer_mass * frac;
        spec_masses.push(spec.outer_mass);
        spawn_belts(&mut b, centre, &spec, 2.7, 1000, &mut rng);
        let got: f64 = (0..b.len())
            .filter(|&i| {
                matches!(
                    b.origin[i],
                    BodyOrigin::KuiperCold
                        | BodyOrigin::KuiperHot
                        | BodyOrigin::KuiperResonant
                        | BodyOrigin::KuiperScattered
                )
            })
            .map(|i| b.m[i])
            .sum();
        ratios.push(got / expected);
    }
    assert!(
        spec_masses.len() > 150,
        "outer belts: {}",
        spec_masses.len()
    );
    let median = |v: &mut Vec<f64>| {
        v.sort_by(|a, c| a.total_cmp(c));
        v[v.len() / 2]
    };
    // Observed cold classical Kuiper belt: ~0.03 M⊕. ±5× = the log-normal
    // scatter budget.
    let m_med = median(&mut spec_masses);
    assert!(
        m_med > 0.03 / 5.0 && m_med < 0.03 * 5.0,
        "median outer mass {}",
        m_med
    );
    let r_med = median(&mut ratios);
    assert!(
        r_med > 0.2 && r_med < 5.0,
        "tracer mass / outer_mass = {}",
        r_med
    );
}

/// Outer-belt mass barely declines with age: the `(1 + t/3)⁻⁰·³` factor is
/// mild by design, unlike the inner belt's `(1 + t/0.3)⁻¹`. A failure means
/// the depletion exponents were swapped.
#[test]
fn outer_belt_mass_barely_declines_with_age() {
    let old = belt_mass_earth_outer(1.0, 0.0, 10.0, &mut XorShift::new(42));
    let young = belt_mass_earth_outer(1.0, 0.0, 0.0, &mut XorShift::new(42));
    assert!(old > 0.5 * young, "old {} young {}", old, young);
}

/// `debris_belt_occurrence_fraction` is an *intrinsic* (formation) rate, not a
/// detection rate — belts persist even when too faint for IR-excess surveys.
/// It is age-dependent: a young system is close to universal, a 2-Gyr-old one
/// settles at ~0.80 for a solar-mass host.
#[test]
fn debris_belt_occurrence_declines_with_age() {
    let young = debris_belt_occurrence_fraction(1.0, 0.0);
    let old = debris_belt_occurrence_fraction(1.0, 10.0);
    assert!(young >= 0.85, "young {young}");
    assert!((0.75..=0.82).contains(&old), "old {old}");
    assert!(young > old, "no age trend: young {young} old {old}");
    // M dwarfs slightly lower, massive stars slightly higher.
    assert!(debris_belt_occurrence_fraction(0.3, 10.0) < old);
    assert!(debris_belt_occurrence_fraction(3.0, 10.0) > old);
}

/// A wide brown-dwarf companion is substellar, outside the 5-AU desert, on a
/// bound barycentric orbit, and rotating. The mass and separation ranges are
/// what make it a *wide BD* rather than a stellar companion.
#[test]
fn wide_bd_companions_are_substellar_and_wide() {
    let au = au_in_gm();
    for seed in 0..200u128 {
        let mut b = Bodies::with_capacity(4);
        let i = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        b.age_gyr[i] = 4.6;
        b.set_mass(i, M_SUN_ME);
        let mut rng = XorShift::new(seed);
        let bi = spawn_substellar_companion(&mut b, i, 4.6, &mut rng)
            .expect("a 1 M_sun primary always clears a wide BD orbit");
        let c = bi.companion;
        assert_eq!(b.kind[c], BodyKind::BrownDwarf);
        assert!(
            (BD_M_MIN..=BD_M_MAX).contains(&b.m[c]),
            "BD mass {}",
            b.m[c]
        );
        assert!((10.0..=300.0).contains(&bi.a_au), "BD a {}", bi.a_au);
        assert!(bi.ecc < 0.61, "BD e {}", bi.ecc);
        assert!(b.spin[c] > 0.0, "BD companion has no spin");
        // Barycentric split: the mass-weighted position is the origin.
        let mt = b.m[i] + b.m[c];
        let cx = (b.m[i] * b.x[i] + b.m[c] * b.x[c]) / mt;
        let cy = (b.m[i] * b.y[i] + b.m[c] * b.y[c]) / mt;
        assert!(
            cx.abs() < 1e-9 * au && cy.abs() < 1e-9 * au,
            "COM at {cx}, {cy}"
        );
    }
}

/// The 1 % wide-BD channel actually fires in generated systems: over 8000
/// seeds at least one *star* has a brown-dwarf (not stellar) companion in the
/// 10–300 AU window. Brown-dwarf primaries with BD companions are a different
/// channel (`spawn_companion`) and are excluded.
#[test]
fn wide_bd_companion_channel_fires() {
    let mut found = 0usize;
    let mut star_hosts = 0usize;
    for seed in 0..8000u128 {
        let mut b = Bodies::with_capacity(40);
        let info = spawn_system_opts(&mut b, 40, seed, 0.0);
        if b.kind[0] != BodyKind::Star {
            continue;
        }
        star_hosts += 1;
        if let Some(bi) = info.binary
            && b.kind[bi.companion] == BodyKind::BrownDwarf
        {
            found += 1;
            assert!(
                (10.0..=300.0).contains(&bi.a_au),
                "seed {seed}: BD at {} AU",
                bi.a_au
            );
        }
    }
    assert!(
        found > 0,
        "no wide BD companion in {star_hosts} star-hosting systems"
    );
}

/// Brown-dwarf hosts get a BD companion in ~20 % of cases; over 500 seeds
/// that is ~100 draws, so "more than 5" is a very safe floor that still
/// catches a total failure of the BD-binary branch in `spawn_companion`.
#[test]
#[ignore = "tier=population; ~53s; 500 spawns, each a full early-evolution integration; saturates the rayon pool"]
fn spawn_bd_binaries_exist() {
    let mut n = 0;
    for seed in 0..500u128 {
        let mut b = Bodies::with_capacity(30);
        let info = spawn_system_with_info(&mut b, 30, seed);
        if b.kind[0] == BodyKind::BrownDwarf && info.binary.is_some() {
            n += 1;
        }
    }
    assert!(n > 5, "brown-dwarf binaries: {}", n);
}

/// The BD mass function declines toward the hydrogen-burning limit, so the
/// median BD draw sits below the midpoint of [BD_M_MIN, BD_M_MAX]. A failure
/// means `sample_primary`'s BD branch is not log-uniform.
#[test]
fn sample_primary_bd_mass_skews_low() {
    let mut rng = XorShift::new(11);
    let (mut low, mut total) = (0u32, 0u32);
    let mid = (BD_M_MIN + BD_M_MAX) / 2.0;
    while total < 5000 {
        let (m, kind) = sample_primary(&mut rng);
        if kind == BodyKind::BrownDwarf {
            total += 1;
            if m < mid {
                low += 1;
            }
        }
    }
    assert!(
        low as f64 / total as f64 > 0.55,
        "below midpoint: {}/{}",
        low,
        total
    );
}

/// The second half of the body-count census:
/// `random_systems_never_exceed_body_count` covers seeds 0–19 in the unit
/// tier, and this runs seeds 200–400, where the belt, comet and moon channels
/// draw a different architecture mix.
///
/// Ignored because 200 draws each run the early-evolution integrator (~42 s);
/// one draw is not a cheap fixture.
#[test]
#[ignore = "tier=population; ~42s; 200 spawns (seeds 200-400, a heavier architecture mix), each a full early-evolution integration; saturates the rayon pool"]
fn spawn_never_exceeds_body_count() {
    for seed in 200..400u128 {
        let mut b = Bodies::with_capacity(100);
        spawn_system(&mut b, 100, seed);
        assert!(b.len() <= 100, "seed {}: {} bodies", seed, b.len());
    }
}

/// Kuiper surface density Σ ∝ a⁻¹·⁵ gives a median semi-major axis below
/// the midpoint of [10, 50] AU. A flat draw would put the median at 30;
/// the falling Σ pulls it to ~26. A failure means `draw_a_outer` lost its
/// √a weighting.
#[test]
fn outer_belt_radii_follow_falling_surface_density() {
    let mut rng = XorShift::new(3);
    let mut v: Vec<f64> = (0..5000)
        .map(|_| draw_a_outer(&mut rng, 10.0, 50.0, &[]).unwrap())
        .collect();
    assert!(v.iter().all(|&a| (10.0..=50.0).contains(&a)));
    v.sort_by(|a, c| a.total_cmp(c));
    assert!(v[2500] < 28.0, "median {}", v[2500]);
}

/// The stable-giant spacing law keeps the observed 1.5–2.2 base but never
/// lets a pair sit inside five mutual Hill radii; a pair too massive for any
/// Hill-stable separation returns infinity (the caller then places no second
/// giant).
#[test]
fn stable_giant_spacing_respects_hill_floor() {
    let (m_host, a1, m1, cap) = (M_SUN_ME, 5.0, JUPITER_MASS, MASS_GIANT_MAX);
    for u in [0.0, 0.5, 1.0] {
        let a2 = stable_giant_spacing(a1, m1, cap, m_host, u);
        assert!(a2 >= a1 * 1.5, "base spacing lost: {a2}");
        let rh = 0.5 * (a1 + a2) * ((m1 + cap) / (3.0 * m_host)).cbrt();
        assert!(
            a2 - a1 >= 5.0 * rh - 1e-9,
            "u {u}: {a2} - {a1} < 5 R_H ({})",
            5.0 * rh
        );
    }
    // Monotone in the drawn base component.
    assert!(
        stable_giant_spacing(a1, m1, cap, m_host, 1.0)
            > stable_giant_spacing(a1, m1, cap, m_host, 0.0)
    );
    // Two bodies at the giant mass cap around a solar star are still stable;
    // an unphysical host mass makes the floor infinite.
    assert!(stable_giant_spacing(a1, 1e9, 1e9, m_host, 0.5).is_infinite());
}

/// Every adjacent pair of spawned giants passes the same layout guard the
/// formation-history pass uses. This covers the warm-Jupiter / hot-Jupiter
/// companion channels, whose giants are placed before the cold-giant loop.
#[test]
fn spawned_stable_giants_are_hill_separated() {
    let au = au_in_gm();
    let mut checked = 0usize;
    for seed in 0..400u128 {
        let b = solar_mass_system_at(seed, 60, 4.6);
        let mut giants: Vec<(usize, f64, f64)> = (1..b.len())
            .filter(|&i| {
                b.origin[i] == BodyOrigin::Spawned
                    && b.kind[i] == BodyKind::Planet
                    && b.m[i] >= GIANT_MASS
                    && !is_moon(&b, i)
            })
            .map(|i| (i, b.m[i], sma_about_primary(&b, i) / au))
            .collect();
        giants.sort_by(|x, y| x.2.total_cmp(&y.2));
        checked += giants.len();
        assert!(
            giant_layout_is_stable(&giants, b.m[0], 0.0),
            "seed {seed}: giant layout {giants:?}"
        );
    }
    assert!(checked > 30, "only {checked} giants checked");
}

/// Lone giants follow Rayleigh(0.15) truncated at 0.7, giving a mean
/// eccentricity of ~0.20. Observed single giants are similar (Kipping 2013).
/// A mean outside [0.12, 0.30] signals a wrong σ or truncation.
#[test]
fn spawn_lone_giants_are_eccentric() {
    let mut es = Vec::new();
    for seed in 0..600u128 {
        let b = solar_mass_system(seed, 100);
        let giants: Vec<usize> = (1..b.len())
            .filter(|&i| {
                b.origin[i] == BodyOrigin::Spawned
                    && b.kind[i] == BodyKind::Planet
                    && b.m[i] > 50.0
                    && !is_moon(&b, i)
            })
            .collect();
        if giants.len() != 1 {
            continue;
        }
        let i = giants[0];
        let (dx, dy) = (b.x[i] - b.x[0], b.y[i] - b.y[0]);
        let (dvx, dvy) = (b.vx[i] - b.vx[0], b.vy[i] - b.vy[0]);
        let mu = G * (b.m[0] + b.m[i]);
        let r = dx.hypot(dy);
        let rv = dx * dvx + dy * dvy;
        let v2 = dvx * dvx + dvy * dvy;
        let ex = ((v2 - mu / r) * dx - rv * dvx) / mu;
        let ey = ((v2 - mu / r) * dy - rv * dvy) / mu;
        es.push(ex.hypot(ey));
    }
    assert!(es.len() > 30, "lone giants: {}", es.len());
    let mean = es.iter().sum::<f64>() / es.len() as f64;
    assert!(mean > 0.12 && mean < 0.30, "mean e {}", mean);
}

/// Chains near 3:2 or 2:1 period ratios are a real Kepler feature (TRAPPIST-1
/// being the famous example). `P_RESONANT_CHAIN` is ~30 %, so >15 % resonant
/// chains with 3+ small planets confirms the branch fires and survives
/// neighbour-spacing draws.
#[test]
fn spawn_compact_chains_include_resonant_systems() {
    let (mut chains, mut resonant) = (0u32, 0u32);
    for seed in 0..800u128 {
        let b = solar_mass_system(seed, 100);
        let mut a: Vec<f64> = (1..b.len())
            .filter(|&i| {
                b.origin[i] == BodyOrigin::Spawned
                    && b.kind[i] == BodyKind::Planet
                    && b.m[i] <= 30.0
                    && !is_moon(&b, i)
            })
            .map(|i| sma_about_primary(&b, i))
            .collect();
        if a.len() < 3 {
            continue;
        }
        chains += 1;
        a.sort_by(|x, y| x.total_cmp(y));
        let near = a
            .windows(2)
            .filter(|w| {
                let pr = (w[1] / w[0]).powf(1.5);
                (1.49..1.55).contains(&pr) || (1.98..2.06).contains(&pr)
            })
            .count();
        if near >= 2 {
            resonant += 1;
        }
    }
    assert!(chains > 40, "chains: {}", chains);
    assert!(
        resonant as f64 / chains as f64 > 0.15,
        "resonant chains: {}/{}",
        resonant,
        chains
    );
}

/// Whether `b` has a giant pair packed inside 4.6 mutual Hill radii — the
/// signature of the `P_UNSTABLE_GIANTS` branch (a stable 1.5–2.2 period
/// spacing gives ≫4.6).
fn has_packed_giant_pair(b: &Bodies) -> bool {
    let mut g: Vec<(f64, f64)> = (1..b.len())
        .filter(|&i| {
            b.origin[i] == BodyOrigin::Spawned
                && b.kind[i] == BodyKind::Planet
                && b.m[i] > 50.0
                && !is_moon(b, i)
        })
        .map(|i| (sma_about_primary(b, i), b.m[i]))
        .collect();
    g.sort_by(|x, y| x.0.total_cmp(&y.0));
    g.windows(2).any(|w| {
        let rh = ((w[0].1 + w[1].1) / (3.0 * b.m[0])).cbrt() * 0.5 * (w[0].0 + w[1].0);
        (w[1].0 - w[0].0) / rh < 4.6
    })
}

/// `P_UNSTABLE_GIANTS` packs 2+ giants inside ~2–3.5 mutual Hill radii so the
/// system will scatter. The branch only fires for young hosts, and the joint
/// prior turns a chain + packed-giant overlap into a single giant, so this
/// uses a 100-Myr host; finding >10/1000 confirms the branch still fires.
#[test]
fn spawn_unstable_giant_systems_exist() {
    let packed = (0..1000u128)
        .filter(|&seed| has_packed_giant_pair(&solar_mass_system_at(seed, 100, 0.1)))
        .count();
    assert!(packed > 10, "packed giant systems: {}/1000", packed);
}

/// The other half of `spawn_unstable_giant_systems_exist`: the unstable branch
/// is gated on `EARLY_MAX_AGE_GYR`, because the early-evolution pass that
/// removes the packing only runs on young systems. An old host must therefore
/// never be spawned with a packed pair (which would survive into the live
/// simulation as an initial condition no relaxed field system has).
#[test]
fn spawn_packed_giants_are_young_only() {
    let count_at = |age: f64| {
        (0..1000u128)
            .filter(|&seed| has_packed_giant_pair(&solar_mass_system_at(seed, 100, age)))
            .count()
    };
    let young = count_at(0.1);
    let old = count_at(4.6);
    eprintln!("packed giants: young {young}/1000, old {old}/1000");
    assert!(
        young > 10,
        "young packed giants: {}/1000 (the joint prior trims the chain overlap)",
        young
    );
    assert!(
        old * 5 < young,
        "old hosts must not take the unstable branch: old {old} young {young}"
    );
}

/// Outer-companion separations follow the observed wide-binary law: a
/// log-normal in log10(a/AU) centred on 100 AU, never inside the Mardling
/// stability floor or 3·a_in of periapsis, never beyond 3000 AU, with the
/// caller's stream advancing by exactly three draws (q, e and the old a).
#[test]
fn outer_companion_separations_match_the_wide_binary_law() {
    let mut a_all = Vec::new();
    for seed in 0..500u128 {
        let mut rng = XorShift::new(seed);
        let s = plan_outer_star(M_SUN_ME, M_SUN_ME, 1.0, &mut rng)
            .unwrap_or_else(|| panic!("seed {seed}: no outer star"));
        let crit = 2.8 * ((1.0 + s.m / M_SUN_ME) * (1.0 + s.ecc) / (1.0 - s.ecc).sqrt()).powf(0.4);
        let floor = crit.max(3.0 / (1.0 - s.ecc)).max(1.0);
        assert!(
            s.a_au >= floor - 1e-9,
            "seed {seed}: a = {} below floor {floor}",
            s.a_au
        );
        assert!(s.a_au <= OUTER_A_MAX_AU);
        assert!(s.ecc <= 0.8);
        assert!((STAR_M_MIN..=M_SUN_ME).contains(&s.m));
        a_all.push(s.a_au);
    }
    a_all.sort_by(|a, b| a.total_cmp(b));
    let med = a_all[a_all.len() / 2];
    eprintln!("outer-star median separation {med:.1} AU");
    assert!(
        (30.0..=300.0).contains(&med),
        "median outer separation {med} AU"
    );
    // The private a draw must not move the caller's stream: exactly q, e and
    // the (discarded) old a draw.
    let mut x = XorShift::new(7);
    let mut y = x.clone();
    let _ = plan_outer_star(M_SUN_ME, M_SUN_ME, 1.0, &mut x);
    y.next_f64();
    y.next_f64();
    y.next_f64();
    assert_eq!(x.next_u32(), y.next_u32(), "caller stream length changed");
}

/// Hierarchical multiplicity (`P_TRIPLE_GIVEN_BINARY` × `P_QUAD_GIVEN_TRIPLE`)
/// must actually produce triples and quadruples. The >3 % triple floor is a
/// safe bound given ~46 % of FGK stars are binary and the triple/quad
/// probabilities stack on top.
#[test]
#[ignore = "tier=population; ~170s; 4 000 draws, each a full early-evolution integration; saturates the rayon pool"]
fn spawn_triples_and_quadruples_exist() {
    let (mut hosts, mut triples, mut quads) = (0u32, 0u32, 0u32);
    for seed in 0..4000u128 {
        let mut b = Bodies::with_capacity(20);
        spawn_system(&mut b, 20, seed);
        assert!(b.len() <= 20, "seed {}: {} bodies", seed, b.len());
        if b.kind[0] != BodyKind::Star {
            continue;
        }
        hosts += 1;
        let stars = (0..b.len())
            .filter(|&i| b.kind[i] == BodyKind::Star)
            .count();
        if stars >= 3 {
            triples += 1;
        }
        if stars >= 4 {
            quads += 1;
        }
    }
    assert!(
        triples as f64 / hosts as f64 > 0.03,
        "triples or more: {}/{}",
        triples,
        hosts
    );
    assert!(quads >= 3, "quadruples: {}", quads);
}

/// Outer stars must sit beyond twice the inner binary's periapsis. This is
/// the Mardling–Aarseth stability check with a healthy safety margin;
/// a failure means `plan_outer_star` is producing unstable hierarchies.
#[test]
#[ignore = "tier=population; ~107s; 3 000 draws, each a full early-evolution integration; saturates the rayon pool"]
fn hierarchical_stars_respect_stability_limit() {
    for seed in 0..3000u128 {
        let mut b = Bodies::with_capacity(20);
        let info = spawn_system_with_info(&mut b, 20, seed);
        let Some(bi) = info.binary else { continue };
        let stars: Vec<usize> = (0..b.len())
            .filter(|&i| b.kind[i] == BodyKind::Star && i != 0 && i != bi.companion)
            .collect();
        // 3D separation: a tilted hierarchy's projected separation in the
        // xy plane is shorter than the real one, which would fail the limit
        // even when the spawner got it right.
        let bary = star_pair_centre3(&b);
        for &s in &stars {
            let d_au = dist3(&b, s, bary) / au_in_gm();
            assert!(
                d_au > 2.0 * bi.a_au * (1.0 - bi.ecc),
                "seed {}: outer star at {} AU, inner binary a = {} AU",
                seed,
                d_au,
                bi.a_au
            );
        }
    }
}

/// Every component of a wide pair keeps its own disc, so both stars must carry
/// bodies of their own: the companion's planets and debris sit inside its own
/// stability zone instead of the S-type host's. A failure means the pair
/// collapsed back to one system with a bare companion. (An inclined disc
/// shrinks its own stability zone through the Kozai guard, so a marginal
/// companion can legitimately end up with no room for a frame.)
///
/// Attribution is by nearest *host*, not nearest star: a tertiary's unparented
/// ring tracers can sit nearer one member of the pair without belonging to it.
/// Every spawned planet is checked against the zone of the star it belongs to —
/// the companion is as constrained by the pair as the host is.
#[test]
fn spawn_wide_binaries_populate_both_stars() {
    let (mut wide, mut wide_populated) = (0usize, 0usize);
    let mut close_populated = (0usize, 0usize);
    let mut companion_planets = 0usize;
    for seed in 0..300u128 {
        let mut b = Bodies::with_capacity(60);
        let info = spawn_system_opts(&mut b, 60, seed, 0.0);
        let Some(bi) = info.binary else { continue };
        if bi.arch == BinaryArch::PType {
            continue; // planets orbit the pair's barycentre, not one star
        }
        let host = if bi.arch == BinaryArch::STypePrimary {
            0
        } else {
            1
        };
        let other = 1 - host;
        let ref_other = body_ref3(&b, other);
        let stars: Vec<usize> = (0..b.len()).filter(|&i| is_host_kind(b.kind[i])).collect();
        // The zone the pair leaves the companion, the mirror image of `s_ok`.
        let a_hi_other =
            HW_MARGIN_S * hw_critical_s(bi.a_au, bi.ecc, b.m[host] / (b.m[0] + b.m[1]));
        let mut around_other = 0usize;
        for i in 0..b.len() {
            // The two stars, a tertiary, a brown-dwarf companion and every
            // other star are components of the multiple, not bodies of a frame.
            if i == host || i == other || is_host_kind(b.kind[i]) {
                continue;
            }
            let parent = find_parent(&b, i);
            // A planet of a tertiary belongs to that star, not to the pair,
            // even when the pair is wide enough that raw distance puts it
            // (barely) nearer one of the two stars. `find_parent` is the
            // attribution the renderer and the early-evolution pass use.
            if matches!(parent, Some(p) if is_host_kind(b.kind[p]) && p != other) {
                continue;
            }
            // Nearest host, not nearest star: a tertiary's unparented ring
            // tracers can be nearer one member of the pair without belonging
            // to it.
            let nearest = stars.iter().copied().min_by(|&x, &y| {
                dist3(&b, i, body_ref3(&b, x)).total_cmp(&dist3(&b, i, body_ref3(&b, y)))
            });
            if nearest != Some(other) {
                continue;
            }
            around_other += 1;
            if b.origin[i] != BodyOrigin::Spawned
                || !matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet)
                || is_moon(&b, i)
            {
                continue;
            }
            if parent != Some(other) {
                continue;
            }
            companion_planets += 1;
            let o = orbit_info(&b, i, other);
            assert!(
                o.bound,
                "seed {seed}: companion planet {i} unbound from star {other}"
            );
            let a = osc_a3(&b, i, ref_other) / au_in_gm();
            assert!(
                a > 0.0 && a <= a_hi_other * 1.001,
                "seed {seed}: companion planet {i} at {a:.2} AU outside its {a_hi_other:.2} AU zone"
            );
        }
        if bi.a_au >= 20.0 {
            wide += 1;
            wide_populated += (around_other > 0) as usize;
        } else if bi.a_au <= 5.0 {
            close_populated.0 += 1;
            close_populated.1 += (around_other > 0) as usize;
        }
    }
    eprintln!(
        "wide pairs {wide}: {wide_populated} have bodies on both stars \
         ({companion_planets} companion planets, all bound and inside their zone); \
         close pairs {}: {} populated (mild close-pair suppression)",
        close_populated.0, close_populated.1
    );
    assert!(wide >= 20, "only {wide} wide pairs in 300 seeds");
    // Independent disc tilts shrink a marginal companion zone by up to 1/2
    // (the Kozai guard), and with the broad local-field age mix a quarter of
    // wide pairs leave the companion less than three inner edges of room.
    // Measured 31/43; 65 % still rules out the collapse to one system this
    // test exists to catch, and the check above already proves every companion
    // planet that *is* placed is bound and inside its zone.
    assert!(
        wide_populated * 20 >= wide * 13,
        "second star had no bodies in {}/{wide} wide pairs",
        wide - wide_populated
    );
    // Close pairs are limited by geometry, not by the (mild) occurrence
    // suppression: a 1–5 AU pair leaves the companion a zone of a few tenths
    // of an AU, and `comp_any` refuses a frame there when it cannot hold three
    // inner edges. Measured 5/25 with the broad local-field age mix; a fifth
    // is the floor that still catches the companion collapsing to a bare star.
    assert!(
        close_populated.1 * 5 >= close_populated.0,
        "close pairs populated only {}/{}",
        close_populated.1,
        close_populated.0
    );
}

/// A companion that co-formed with the pair is not systematically starved when
/// the body budget is small: with only three bodies reserved for each frame,
/// both the host's and the companion's frame still produce bodies for a
/// substantial share of pairs. (A given frame can legitimately come up empty:
/// a 3-body budget holds no chain and a narrow S-type zone may leave no belt.)
#[test]
fn low_budget_companions_still_get_a_frame() {
    let au = au_in_gm();
    const TRIALS: usize = 20;
    let (mut host_any, mut comp_any) = (0usize, 0usize);
    for trial in 0..TRIALS {
        let a_b_au = 20.0 + trial as f64;
        let mut b = Bodies::with_capacity(16);
        let s1 = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        let s2 = push3(
            &mut b,
            [a_b_au * au, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            M_SUN_ME,
            BodyKind::Star,
        );
        b.age_gyr[s1] = 4.6;
        b.age_gyr[s2] = 4.6;
        b.set_mass(s1, M_SUN_ME);
        b.set_mass(s2, M_SUN_ME);
        let mut bi = BinaryInfo {
            companion: s2,
            period_days: 10_000.0,
            a_au: a_b_au,
            ecc: 0.0,
            mass_ratio: 1.0,
            arch: BinaryArch::STypePrimary,
            a_crit_au: 0.0,
        };
        let mut rng = XorShift::new(11 + trial as u128 * 101);
        spawn_binary_planets(&mut b, s1, &mut bi, 6, f64::INFINITY, &mut rng);
        assert!(b.len() <= 2 + 6, "trial {trial}: {} bodies", b.len());
        let populated = |star: usize| {
            let other = if star == s1 { s2 } else { s1 };
            (2..b.len()).any(|i| {
                if is_host_kind(b.kind[i]) {
                    return false;
                }
                match find_parent(&b, i) {
                    Some(p) if is_host_kind(b.kind[p]) => p == star,
                    // Parentless debris belongs to the nearer star.
                    _ => dist3(&b, i, body_ref3(&b, star)) < dist3(&b, i, body_ref3(&b, other)),
                }
            })
        };
        let host = if bi.arch == BinaryArch::STypePrimary {
            s1
        } else {
            s2
        };
        let comp = if host == s1 { s2 } else { s1 };
        host_any += populated(host) as usize;
        comp_any += populated(comp) as usize;
    }
    assert!(
        host_any * 4 >= TRIALS && comp_any * 4 >= TRIALS,
        "low-budget frames populated: host {host_any}/{TRIALS}, companion {comp_any}/{TRIALS}"
    );
}

/// The disc-tilt law is separation-dependent: aligned Rayleigh(6°) discs for
/// close pairs, Rayleigh(15°) at intermediate separations, and isotropic
/// orientations for the widest pairs. The sample means are σ·√(π/2) = 7.5°,
/// 18.8° and 57.3° respectively.
#[test]
fn disc_tilt_law_is_separation_dependent() {
    let mean_inc = |a_b: f64| {
        let n = 2000u64;
        let mut sum = 0.0;
        for k in 0..n {
            let key = tilt_key(&[k as f64, a_b]);
            sum += disc_tilt_for_binary(key, a_b).0.to_degrees();
        }
        sum / n as f64
    };
    let close = mean_inc(10.0);
    let mid = mean_inc(50.0);
    let wide = mean_inc(200.0);
    eprintln!("disc tilt mean: close {close:.1} mid {mid:.1} wide {wide:.1}");
    assert!((5.0..=11.0).contains(&close), "close-pair mean {close}");
    assert!((14.0..=25.0).contains(&mid), "intermediate mean {mid}");
    assert!(wide > 40.0, "wide-pair mean {wide}");
    assert!(close < mid && mid < wide);
}

/// Independent discs mean the two components of an S-type pair are not
/// coplanar: over a population of pairs, individual planet orbits reach large
/// tilts to the reference plane, and at least some pairs have their two
/// systems misaligned by more than 10°. Close pairs (the aligned branch) are
/// also represented, so the law is not simply "different everywhere".
#[test]
fn s_type_discs_are_misaligned() {
    let mut tilts: Vec<f64> = Vec::new();
    let mut mutuals: Vec<f64> = Vec::new();
    let mut pairs = 0usize;
    let mut close_host_tilts: Vec<f64> = Vec::new();
    for seed in 0..300u128 {
        let mut b = Bodies::with_capacity(80);
        let info = spawn_system_opts(&mut b, 80, seed, 0.0);
        let Some(bi) = info.binary else { continue };
        if bi.arch == BinaryArch::PType {
            continue;
        }
        let host = if bi.arch == BinaryArch::STypePrimary {
            0
        } else {
            1
        };
        let other = 1 - host;
        let mut normals: Vec<Option<[f64; 3]>> = Vec::new();
        for star in [host, other] {
            let ref_s = body_ref3(&b, star);
            let ref_o = body_ref3(&b, other);
            let mut sum = [0.0; 3];
            let mut n = 0usize;
            for i in 0..b.len() {
                if i == host || i == other || is_host_kind(b.kind[i]) {
                    continue;
                }
                if b.origin[i] != BodyOrigin::Spawned
                    || !matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet)
                    || is_moon(&b, i)
                {
                    continue;
                }
                // Attribution by nearest star: a frame stays well inside a/2.
                if dist3(&b, i, ref_s) > dist3(&b, i, ref_o) {
                    continue;
                }
                let h = orbit_normal(
                    &b,
                    i,
                    [ref_s.0, ref_s.1, ref_s.2, ref_s.3, ref_s.4, ref_s.5],
                );
                let tilt = h[2].clamp(-1.0, 1.0).acos().to_degrees();
                tilts.push(tilt);
                if star == host && bi.a_au < DISC_TILT_MID_AU {
                    close_host_tilts.push(tilt);
                }
                for k in 0..3 {
                    sum[k] += h[k];
                }
                n += 1;
            }
            let m = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
            normals.push(if n > 0 && m > 0.3 {
                Some([sum[0] / m, sum[1] / m, sum[2] / m])
            } else {
                None
            });
        }
        if let (Some(a), Some(c)) = (normals[0], normals[1]) {
            pairs += 1;
            let dot = (a[0] * c[0] + a[1] * c[1] + a[2] * c[2]).clamp(-1.0, 1.0);
            mutuals.push(dot.acos().to_degrees());
        }
    }
    tilts.sort_by(|a, b| a.total_cmp(b));
    mutuals.sort_by(|a, b| a.total_cmp(b));
    let med = tilts[tilts.len() / 2];
    let p90 = tilts[tilts.len() * 9 / 10];
    let close_med = if close_host_tilts.is_empty() {
        f64::NAN
    } else {
        close_host_tilts.sort_by(|a, b| a.total_cmp(b));
        close_host_tilts[close_host_tilts.len() / 2]
    };
    eprintln!(
        "S-type tilts: n {}, median {med:.1} p90 {p90:.1}; close-pair median {close_med:.1}; \
         two-system pairs {pairs}, mutual median {:.1}",
        tilts.len(),
        mutuals.get(mutuals.len() / 2).copied().unwrap_or(f64::NAN)
    );
    assert!(tilts.len() > 100, "S-type planets: {}", tilts.len());
    assert!(med > 2.0, "median planet tilt {med}");
    assert!(p90 > 10.0, "p90 planet tilt {p90}");
    assert!(pairs > 25, "pairs with planets on both stars: {pairs}");
    assert!(
        mutuals.iter().any(|&m| m > 10.0),
        "no pair has its two systems misaligned by more than 10°"
    );
    // Close pairs are the aligned branch: their discs may be tilted, but not
    // isotropically (the Rayleigh(6°) median is ~5°).
    assert!(close_med < 15.0, "close-pair disc median {close_med}");
}

/// A young, wide S-type pair whose discs are inclined must survive the full
/// early-evolution relaxation without producing a non-finite state. This is
/// the slow companion to `s_type_discs_are_misaligned`: the static initial
/// conditions are checked there, the dynamics here.
#[test]
#[ignore = "tier=isolated; ~6s; full early-evolution relaxation on a young inclined pair; saturates the rayon pool"]
fn inclined_s_type_pair_survives_early_evolution() {
    for seed in 0..2000u128 {
        let mut b = Bodies::with_capacity(60);
        let info = spawn_system_opts(&mut b, 60, seed, 0.0);
        let Some(bi) = info.binary else { continue };
        if bi.arch == BinaryArch::PType
            || bi.a_au < DISC_TILT_MID_AU
            || b.age_gyr[0] >= EARLY_MAX_AGE_GYR
        {
            continue;
        }
        evolve_early_scaled(&mut b, 1.0);
        assert!(b.len() <= 60, "seed {seed}: {} bodies", b.len());
        for i in 0..b.len() {
            assert!(
                b.x[i].is_finite()
                    && b.y[i].is_finite()
                    && b.z[i].is_finite()
                    && b.vx[i].is_finite()
                    && b.vy[i].is_finite()
                    && b.vz[i].is_finite(),
                "seed {seed}: non-finite state for body {i}"
            );
        }
        assert!(
            b.kind.iter().any(|&k| is_host_kind(k)),
            "seed {seed}: the relaxation removed every host"
        );
        return;
    }
    panic!("no young wide S-type pair in 2000 seeds - adjust the seed range");
}

/// S-type occurrence suppression is a mild, separation-dependent ramp: half
/// the single-star rate at ≤10 AU, 75 % at 55 AU, and no suppression from
/// 100 AU out. A failure means the old 10×-at-20-AU ramp is back.
#[test]
fn binary_suppression_is_mild_for_wide_pairs() {
    assert!((s_type_occurrence_scale(0.0) - 0.5).abs() < 1e-12);
    assert!((s_type_occurrence_scale(10.0) - 0.5).abs() < 1e-12);
    assert!((s_type_occurrence_scale(55.0) - 0.75).abs() < 1e-12);
    assert!((s_type_occurrence_scale(100.0) - 1.0).abs() < 1e-12);
    assert!((s_type_occurrence_scale(300.0) - 1.0).abs() < 1e-12);
    assert!(s_type_occurrence_scale(20.0) > 0.5);
    assert!(s_type_occurrence_scale(20.0) < s_type_occurrence_scale(50.0));
}

/// A tertiary or quaternary star is a component of the multiple too, so it gets
/// bodies of its own — a debris ring, and (when its Hill sphere leaves room) a
/// planetary system, which `spawn_outer_stars_get_their_own_planets` checks.
/// The bodies counted here stay in the ring window and nearer to this star than
/// to any other; before this feature an outer star was a bare point mass.
#[test]
fn spawn_hierarchy_outer_stars_get_a_ring() {
    let (mut outers, mut ringed) = (0usize, 0usize);
    for seed in 0..600u128 {
        let mut b = Bodies::with_capacity(60);
        let _ = spawn_system_opts(&mut b, 60, seed, 0.0);
        let stars: Vec<usize> = (0..b.len()).filter(|&i| is_host_kind(b.kind[i])).collect();
        for &s in stars.iter().skip(2) {
            outers += 1;
            let ref_s = body_ref3(&b, s);
            let n = (0..b.len())
                .filter(|&i| !is_host_kind(b.kind[i]))
                .filter(|&i| {
                    // In the ring window, and nearer this star than any other.
                    dist3(&b, i, ref_s) / au_in_gm() <= 56.5
                        && stars.iter().all(|&k| {
                            k == s || dist3(&b, i, ref_s) <= dist3(&b, i, body_ref3(&b, k))
                        })
                })
                .count();
            ringed += (n >= 2) as usize;
        }
    }
    eprintln!("outer stars {outers}, with a ring of their own {ringed}");
    assert!(outers >= 10, "only {outers} outer stars in 600 seeds");
    assert!(
        ringed * 10 >= outers * 9,
        "outer star rings: {ringed}/{outers}"
    );
}

/// Every star of a multiple carries bodies of its own: an outer star's Hill
/// sphere now hosts a planetary system, not just a ring. Each such planet must
/// be bound to its own star, attributed to it by `find_parent` (so the app's
/// orbit lines and the early-evolution pass agree), and inside the 60 AU frame
/// envelope.
#[test]
fn spawn_outer_stars_get_their_own_planets() {
    let (mut outers, mut with_planets, mut n_planets) = (0usize, 0usize, 0usize);
    for seed in 0..600u128 {
        let mut b = Bodies::with_capacity(200);
        let _ = spawn_system_opts(&mut b, 200, seed, 0.0);
        let stars: Vec<usize> = (0..b.len()).filter(|&i| is_host_kind(b.kind[i])).collect();
        for &s in stars.iter().skip(2) {
            outers += 1;
            let mut here = 0usize;
            for i in 0..b.len() {
                if is_host_kind(b.kind[i])
                    || b.origin[i] != BodyOrigin::Spawned
                    || !matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet)
                    || is_moon(&b, i)
                {
                    continue;
                }
                if find_parent(&b, i) != Some(s) {
                    continue;
                }
                let o = orbit_info(&b, i, s);
                assert!(
                    o.bound,
                    "seed {seed}: planet {i} unbound from outer star {s}"
                );
                let a = o.semi_major / au_in_gm();
                assert!(
                    a > 0.0 && a <= 60.0 * 1.001,
                    "seed {seed}: outer-star planet {i} at {a} AU"
                );
                here += 1;
            }
            n_planets += here;
            with_planets += (here > 0) as usize;
        }
    }
    eprintln!("outer stars {outers}: {with_planets} with planets ({n_planets} planets)");
    assert!(outers >= 20, "only {outers} outer stars in 600 seeds");
    assert!(
        with_planets * 5 >= outers * 2,
        "only {with_planets}/{outers} outer stars have planets"
    );
}

/// The outer-star frames and rings come out of their reserved budget: the
/// global body-count ceiling still holds at every slider position.
#[test]
fn outer_star_frames_respect_the_body_budget() {
    for count in [60usize, 120, 300] {
        for seed in 0..80u128 {
            let mut b = Bodies::with_capacity(count);
            spawn_system_opts(&mut b, count, seed, 0.0);
            assert!(
                b.len() <= count,
                "count {count} seed {seed}: {} bodies",
                b.len()
            );
        }
    }
}
#[test]
fn spawn_interstellar_object_is_inbound_and_logged() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let n = spawn_interstellar_object(&mut b).expect("ISO should spawn");
    assert!(matches!(
        b.origin[n],
        BodyOrigin::Interstellar | BodyOrigin::InterstellarComet
    ));
    if b.origin[n] == BodyOrigin::InterstellarComet {
        assert_eq!(b.class[n], BodyClass::Icy, "only an icy ISO can be active");
    }
    // Full 3D geometry: the arrival direction is isotropic, so the start
    // radius and the inbound test must include z.
    let (dx, dy, dz) = (b.x[n] - b.x[0], b.y[n] - b.y[0], b.z[n] - b.z[0]);
    let r0 = (dx * dx + dy * dy + dz * dz).sqrt();
    assert!(
        (r0 - 0.9 * CULL_DIST).abs() < 1e-6 * CULL_DIST,
        "ISO start radius {} vs 0.9 × CULL_DIST",
        r0
    );
    let (vx, vy, vz) = (b.vx[n] - b.vx[0], b.vy[n] - b.vy[0], b.vz[n] - b.vz[0]);
    assert!(
        dx * vx + dy * vy + dz * vz < 0.0,
        "ISO must be inbound: r·v = {}",
        dx * vx + dy * vy + dz * vz
    );
    let v2 = vx * vx + vy * vy + vz * vz;
    let r = r0;
    let e_spec = 0.5 * v2 - G * b.m[0] / r;
    assert!(e_spec > 0.0, "ISO must be unbound: E = {}", e_spec);
    assert!(
        b.events
            .iter()
            .any(|e| { matches!(e.kind, EventKind::Interstellar) && e.text.contains("entered") }),
        "ISO entry must be logged (no Interstellar event found)"
    );
}

/// A rogue planet uses the same `setup_inbound` trajectory but is 0.1–10
/// M_Jup. Both mass bound and the inbound/unbound state must hold; a failure
/// means the mass draw or the geometry regressed.
#[test]
fn spawn_rogue_planet_is_heavy_and_inbound() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let n = spawn_rogue_planet(&mut b).expect("rogue should spawn");
    assert_eq!(b.origin[n], BodyOrigin::RoguePlanet);
    assert!(
        b.m[n] >= ROGUE_MIN_MASS,
        "rogue mass {} below threshold {}",
        b.m[n],
        ROGUE_MIN_MASS
    );
    assert!(
        b.m[n] <= 10.0 * JUPITER_MASS,
        "rogue mass {} above upper bound",
        b.m[n]
    );
    let (dx, dy, dz) = (b.x[n] - b.x[0], b.y[n] - b.y[0], b.z[n] - b.z[0]);
    let r0 = (dx * dx + dy * dy + dz * dz).sqrt();
    assert!(
        (r0 - 0.9 * CULL_DIST).abs() < 1e-6 * CULL_DIST,
        "rogue start radius {} vs 0.9 × CULL_DIST",
        r0
    );
    let (vx, vy, vz) = (b.vx[n] - b.vx[0], b.vy[n] - b.vy[0], b.vz[n] - b.vz[0]);
    assert!(dx * vx + dy * vy + dz * vz < 0.0, "rogue must be inbound");
    let v2 = vx * vx + vy * vy + vz * vz;
    let r = r0;
    assert!(0.5 * v2 - G * b.m[0] / r > 0.0, "rogue must be unbound");
}

/// An unbound rogue must have no parent: `refresh_parent_cache` runs the
/// binding test and must reject it. A failure means the binding criterion
/// is too permissive and treats unbound bodies as moons.
#[test]
fn rogue_planet_is_not_a_moon() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let n = spawn_rogue_planet(&mut b).expect("rogue should spawn");
    b.refresh_parent_cache();
    assert_eq!(
        find_parent(&b, n),
        None,
        "rogue must not report a parent — it's unbound"
    );
}

// ===========================================================================
// b — belt spawning internals
// ===========================================================================

/// `tracers_for_mass` must reject non-finite/non-positive masses, honour
/// the budget ceiling, apply the physical and visibility floors, and be
/// linear in mass below the cap. Each branch is a distinct consumer:
/// bad inputs → 0, tiny belt → floor, huge belt → ceiling, moderate belt →
/// proportional.
/// `spawn_jupiter_family_comets` stays inside the short-period box: a = 3–6 AU,
/// e = 0.2–0.6, icy composition, with perihelion and apohelion inside the
/// stability window.
#[test]
fn b_jupiter_family_comets_stay_in_their_bands() {
    let au = au_in_gm();
    let centre = (0.0, 0.0, 0.0, 0.0, M_SUN_ME);
    let mut found = 0usize;
    for seed in 1..=30u128 {
        let mut b = Bodies::with_capacity(8);
        b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        let mut rng = XorShift::new(seed);
        spawn_jupiter_family_comets(&mut b, centre, 2.7, (0.0, f64::INFINITY), 2, &mut rng);
        for i in 1..b.len() {
            let o = orbit_info(&b, i, 0);
            let a_au = o.semi_major / au;
            assert_eq!(b.origin[i], BodyOrigin::Comet);
            assert_eq!(b.class[i], BodyClass::Icy);
            assert!((2.99..=6.01).contains(&a_au), "seed {seed}: JFC a = {a_au}");
            assert!(
                (0.19..=0.61).contains(&o.ecc),
                "seed {seed}: JFC e = {}",
                o.ecc
            );
            found += 1;
        }
    }
    assert!(found > 0, "no Jupiter-family comet in 30 draws");
}

/// The spawner's systems contain short-period comets as well as Oort-cloud
/// ones. The two are the same `BodyOrigin`; they differ in semi-major axis.
#[test]
fn b_systems_contain_jupiter_family_comets() {
    let au = au_in_gm();
    let mut found = 0usize;
    for seed in 0..200u128 {
        let b = solar_mass_system_at(seed, 200, 4.6);
        for i in 1..b.len() {
            if b.origin[i] == BodyOrigin::Comet {
                let a_au = orbit_info(&b, i, 0).semi_major / au;
                if a_au < 10.0 {
                    found += 1;
                    assert!((2.99..=6.01).contains(&a_au), "seed {seed}: a = {a_au}");
                }
            }
        }
    }
    assert!(found > 0, "no JFC in 200 systems");
}

#[test]
fn b_tracers_for_mass_boundaries() {
    assert_eq!(tracers_for_mass(0.0, 100), 0);
    assert_eq!(tracers_for_mass(-1.0, 100), 0);
    assert_eq!(tracers_for_mass(f64::NAN, 100), 0);
    assert_eq!(tracers_for_mass(f64::INFINITY, 100), 0);
    assert_eq!(tracers_for_mass(1.0, 0), 0);
    assert_eq!(tracers_for_mass(1e-9, 0), 0);
    assert_eq!(tracers_for_mass(1e-9, 100), BELT_MIN_TRACERS);
    assert_eq!(tracers_for_mass(1e-9, 1), 1);
    assert_eq!(tracers_for_mass(1e6, 50), 50);
    // Linear while the count is under the per-part cap...
    let n1 = tracers_for_mass(1e-4, 10_000);
    let n2 = tracers_for_mass(2e-4, 10_000);
    assert!(n1 > 0, "1e-4 M⊕ must get tracers");
    assert_eq!(n2, 2 * n1, "expected {n1}*2, got {n2}");
    // ...and clamped to it above.
    assert_eq!(
        tracers_for_mass(0.01, 10_000),
        BELT_MAX_TRACERS_PER_PART,
        "a heavy belt must stop at the per-part cap"
    );
}

/// Kirkwood gap positions for a Jupiter-mass perturber at 5.203 AU must
/// follow the p:q formula `a = a_J · (q/p)^(2/3)`, giving ratios 0.48 /
/// 0.54 / 0.57 / 0.63 in ascending order. Order matters: `crosses_gap`
/// short-circuits.
#[test]
fn b_kirkwood_gaps_positions() {
    let gaps = kirkwood_gaps(5.203);
    assert_eq!(gaps.len(), 4);
    let expect = [0.4807, 0.5429, 0.5714, 0.6300];
    for (g, r) in gaps.iter().zip(expect) {
        assert!(
            (g.a_au / 5.203 - r).abs() < 0.005,
            "ratio {}",
            g.a_au / 5.203
        );
        assert!(g.width_au > 0.0);
    }
    for w in gaps.windows(2) {
        assert!(w[0].a_au < w[1].a_au);
    }
}

/// `draw_a_outside_gaps` must reject 100 % of samples that fall in a gap.
/// A failure means the loop bound (16 tries) is insufficient for a dense
/// gap set, or `crosses_gap` is missing gaps.
#[test]
fn b_crosses_gap_and_draw_avoidance() {
    let gaps = kirkwood_gaps(5.203);
    assert!(crosses_gap(gaps[0].a_au, &gaps));
    assert!(!crosses_gap(1.0, &gaps));
    assert!(!crosses_gap(2.5, &[]));

    let mut rng = XorShift::new(99);
    for _ in 0..5000 {
        let a = draw_a_outside_gaps(&mut rng, 2.0, 5.0, &gaps).unwrap();
        assert!(!crosses_gap(a, &gaps));
    }
}

/// When gaps fully cover the target range, `draw_a_outside_gaps` must
/// return `None` rather than looping forever or panicking.
#[test]
fn b_draw_a_outside_gaps_returns_none_when_fully_covered() {
    let gaps = vec![Gap {
        a_au: 3.0,
        width_au: 100.0,
    }];
    let mut rng = XorShift::new(1);
    assert!(draw_a_outside_gaps(&mut rng, 2.0, 4.0, &gaps).is_none());
}

/// The inner belt's median mass at solar age matches the observed asteroid
/// belt (5.0e-4 M⊕, i.e. 3.0e21 kg), and collisional depletion must be
/// strong: a young belt is >2× heavier than a 10-Gyr one under the
/// `(1 + t/0.3)⁻¹` factor.
#[test]
fn b_belt_mass_earth_inner_calibrated_and_depletes() {
    let mut v = Vec::new();
    for seed in 0..5000u128 {
        v.push(belt_mass_earth(1.0, 0.0, 4.6, &mut XorShift::new(seed)));
    }
    v.sort_by(|a, c| a.total_cmp(c));
    let med = v[v.len() / 2];
    assert!((3e-4..8e-4).contains(&med), "median inner mass {med}");

    let mean = |ts: &[f64]| ts.iter().sum::<f64>() / ts.len() as f64;
    let young: Vec<_> = (0..2000u128)
        .map(|s| belt_mass_earth(1.0, 0.0, 0.1, &mut XorShift::new(s)))
        .collect();
    let old: Vec<_> = (0..2000u128)
        .map(|s| belt_mass_earth(1.0, 0.0, 10.0, &mut XorShift::new(s)))
        .collect();
    assert!(mean(&young) > 2.0 * mean(&old));
}

/// `giant_near` picks the closest spawned giant inside the 10 % window,
/// ignoring dwarfs (< 50 M⊕) and non-spawned bodies. Both the angle and the
/// mass must come from the same scan.
#[test]
fn b_giant_near_selects_heaviest_within_window() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(4);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    // Circular orbit: `giant_near` matches on the vis-viva semi-major axis,
    // and a body at rest would have a = r/2.
    let vg = (G * (M_SUN_ME + 317.8) / (5.0 * au)).sqrt();
    let giant = b.push(5.0 * au, 0.0, 0.0, vg, 317.8, BodyKind::Planet);
    b.origin[giant] = BodyOrigin::Spawned;
    let dwarf = b.push(5.1 * au, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.origin[dwarf] = BodyOrigin::Spawned;

    let centre = (0.0, 0.0, 0.0, 0.0, M_SUN_ME);
    assert!((giant_mass_near(&b, centre, 5.0).unwrap() - 317.8).abs() < 1e-9);
    assert!(giant_angle(&b, centre, 5.0).unwrap().abs() < 1e-9);
    assert!(giant_near(&b, centre, 1.0).is_none());
}

/// A belt body carries its caller's `origin`, gets a class from `class_for`
/// (S-type inside 2.5 AU for asteroid-belt origin), and lands on the `a_au`
/// it was spawned with. `class_for` must see the same AU as the caller for
/// gap checks.
#[test]
fn b_spawn_belt_body_sets_origin_class_and_keeps_a() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let mut rng = XorShift::new(7);
    let centre = (0.0, 0.0, 0.0, 0.0, M_SUN_ME);

    let i = spawn_belt_body(
        &mut b,
        centre,
        2.0,
        0.1,
        1e-4,
        BodyOrigin::AsteroidBelt,
        2.7,
        &mut rng,
    );
    assert_eq!(b.origin[i], BodyOrigin::AsteroidBelt);
    assert_eq!(b.class[i], BodyClass::S);
    let o = orbit_info(&b, i, 0);
    assert!(o.bound);
    assert!((o.semi_major / au_in_gm() - 2.0).abs() < 1e-3);
}

/// Comets are drawn with perihelion q ≤ 3 AU and semi-major axis a ≥ 20 AU,
/// giving e = 1 − q/a ≥ 0.85 (clamped at 0.99). They must be `Icy` and
/// bound. A failure means the sungrazer orbit geometry regressed.
#[test]
fn b_spawn_comets_are_icy_and_high_e() {
    let mut b = Bodies::with_capacity(64);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let centre = (0.0, 0.0, 0.0, 0.0, M_SUN_ME);
    let mut rng = XorShift::new(1);
    spawn_comets(&mut b, centre, 2.7, (0.0, f64::INFINITY), 50, &mut rng);
    let comets: Vec<usize> = (1..b.len())
        .filter(|&i| b.origin[i] == BodyOrigin::Comet)
        .collect();
    assert!(!comets.is_empty() && comets.len() <= 8);
    for i in comets {
        assert_eq!(b.class[i], BodyClass::Icy);
        let o = orbit_info(&b, i, 0);
        assert!(o.bound);
        assert!(o.ecc > 0.8, "comet ecc {} too low", o.ecc);
    }
}

/// `spawn_background` clamps its Poisson draw to [0, 8] and then to the
/// budget. A budget of 0 must add nothing; any budget must produce only
/// `BackgroundDebris` bodies and no more than `budget` of them.
#[test]
fn b_spawn_background_respects_budget() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let centre = (0.0, 0.0, 0.0, 0.0, M_SUN_ME);
    let mut rng = XorShift::new(1);
    spawn_background(&mut b, centre, 2.7, (0.0, f64::INFINITY), 0, &mut rng);
    assert_eq!(b.len(), 1, "budget 0 added bodies");
    for budget in [1, 3, 5, 8] {
        let mut b = Bodies::with_capacity(2);
        b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        let mut rng = XorShift::new(1);
        spawn_background(&mut b, centre, 2.7, (0.0, f64::INFINITY), budget, &mut rng);
        assert!(b.len() - 1 <= budget);
        for i in 1..b.len() {
            assert_eq!(b.origin[i], BodyOrigin::BackgroundDebris);
        }
    }
}

/// `draw_a_outer` gives a √a-uniform distribution when `hi` is finite
/// (median ≈26 AU for [10, 50]), and falls back to `draw_a_outside_gaps`
/// when `hi` is not finite. The non-finite fallback must not panic.
#[test]
fn b_draw_a_outer_sqrt_distribution_and_fallback() {
    let mut rng = XorShift::new(1);
    let mut v: Vec<f64> = (0..10_000)
        .map(|_| draw_a_outer(&mut rng, 10.0, 50.0, &[]).unwrap())
        .collect();
    v.sort_by(|a, c| a.total_cmp(c));
    let expected = ((10f64.sqrt() + 50f64.sqrt()) / 2.0).powi(2); // ≈26.2
    assert!((v[v.len() / 2] - expected).abs() < 1.0);
    assert!(v.iter().all(|&a| (10.0..=50.0).contains(&a)));

    let a = draw_a_outer(&mut rng, 1.0, f64::INFINITY, &[]);
    assert!(a.is_some());
}

// ===========================================================================
// m — samplers, Kepler helpers, small bodies
// ===========================================================================

/// `sample_rayleigh` must reproduce the Rayleigh mean σ·√(π/2) to within 2 %.
/// A failure means the inverse-CDF transform (`√(−2 ln(1−u))`) is wrong.
#[test]
fn m_sample_rayleigh_mean() {
    let mut rng = XorShift::new(3);
    let n = 20_000;
    let s = 0.3;
    let mean = (0..n).map(|_| sample_rayleigh(&mut rng, s)).sum::<f64>() / n as f64;
    let expected = s * (std::f64::consts::PI / 2.0).sqrt();
    assert!((mean - expected).abs() < 0.02 * expected);
    let mut rng = XorShift::new(4);
    assert!((0..1000).all(|_| sample_rayleigh(&mut rng, 1.0) >= 0.0));
}

/// `sample_mass_power_law` must stay inside [m_min, m_max] and, for p > 1,
/// concentrate most draws in the low-mass tail (below the geometric midpoint
/// in the example below, taken as the boundary for a sharp skew test).
#[test]
fn m_sample_mass_power_law_bounds_and_skew() {
    let mut rng = XorShift::new(9);
    for _ in 0..5000 {
        let m = sample_mass_power_law(&mut rng, 1e-3, 1e-1, 1.8);
        assert!((1e-3..=1e-1).contains(&m));
    }
    let mut rng = XorShift::new(9);
    let n = 10_000;
    let below_mid = (0..n)
        .filter(|_| sample_mass_power_law(&mut rng, 1e-3, 1e-1, 1.8) < 5e-3)
        .count();
    assert!(below_mid > n / 2, "p=1.8 should skew low: {below_mid}/{n}");
}

/// `spacing_range` returns `(base_lo, base_hi)` when n ≤ 1 or when the
/// spacing that fits all planets across [a_min, a_max] is ≥ base_hi;
/// otherwise it compresses both bounds to fit. Both branches must be hit.
#[test]
fn m_spacing_range_branches() {
    assert_eq!(spacing_range(1, 0.1, 10.0, 1.4, 2.2), (1.4, 2.2));
    // n=2: ratio_fit = 100 > 2.2 → unchanged.
    assert_eq!(spacing_range(2, 0.1, 10.0, 1.4, 2.2), (1.4, 2.2));
    // n=10: ratio_fit ≈ 1.668 < 2.2 → compressed.
    let (lo, hi) = spacing_range(10, 0.1, 10.0, 1.4, 2.2);
    let ratio_fit = (10.0f64 / 0.1).powf(1.0 / 9.0);
    assert!(lo >= 1.02);
    assert!((hi - ratio_fit.max(1.02)).abs() < 1e-9);
}

/// Holman–Wiegert (1999): S-type critical axis is 0.464·a_b at (e=0, μ=0)
/// and floors at 0.01·a_b; it decreases monotonically with eccentricity.
/// P-type is 1.60·a_b at (e=0, μ=0) and increases with perturber mass.
#[test]
fn m_hw_critical_limits() {
    assert!((hw_critical_s(1.0, 0.0, 0.0) - 0.464).abs() < 1e-9);
    assert!(hw_critical_s(1.0, 0.99, 0.99) >= 0.01);
    let a0 = hw_critical_s(1.0, 0.0, 0.3);
    let a1 = hw_critical_s(1.0, 0.3, 0.3);
    let a2 = hw_critical_s(1.0, 0.6, 0.3);
    assert!(a0 > a1 && a1 > a2);

    assert!((hw_critical_p(1.0, 0.0, 0.0) - 1.60).abs() < 1e-9);
    assert!(hw_critical_p(1.0, 0.0, 0.3) > hw_critical_p(1.0, 0.0, 0.1));
}

/// `orbital_period_days` must satisfy Kepler's third law in code units:
/// `(a³ / P²) = G·M / (2π)²` after converting the period from days back to
/// code time. A failure means the unit conversion or the `G` factor is off.
#[test]
fn m_orbital_period_round_trips_kepler3() {
    let au = au_in_gm();
    let tu = time_unit_s();
    for &(a_au, m) in &[(1.0, M_SUN_ME), (5.2, M_SUN_ME), (0.1, M_SUN_ME * 0.5)] {
        let p_days = orbital_period_days(a_au * au, m);
        let p_code = p_days * 86_400.0 / tu;
        let lhs = (a_au * au).powi(3) / p_code.powi(2);
        let rhs = G * m / (std::f64::consts::TAU * std::f64::consts::TAU);
        assert!((lhs - rhs).abs() / rhs < 1e-9, "a={a_au}");
    }
}

/// `class_for` must be exhaustive across every `BodyOrigin` and match the
/// documented physical mapping (inner asteroid S-type / outer C-type,
/// Kuiper/Trojan/Comet Icy, Hilda C, generic Spawned split by snow line,
/// Interstellar and Rogue always override). A miss means a variant added
/// to the enum is falling through to the wrong class.
#[test]
fn m_class_for_every_origin() {
    let snow = 2.7;
    assert_eq!(class_for(BodyOrigin::AsteroidBelt, 2.0, snow), BodyClass::S);
    assert_eq!(class_for(BodyOrigin::AsteroidBelt, 3.0, snow), BodyClass::C);
    for o in [
        BodyOrigin::KuiperCold,
        BodyOrigin::KuiperHot,
        BodyOrigin::KuiperResonant,
        BodyOrigin::KuiperScattered,
        BodyOrigin::Trojan,
        BodyOrigin::Comet,
    ] {
        assert_eq!(class_for(o, 10.0, snow), BodyClass::Icy);
    }
    assert_eq!(class_for(BodyOrigin::Hilda, 4.0, snow), BodyClass::C);
    for o in [
        BodyOrigin::Spawned,
        BodyOrigin::ImpactDebris,
        BodyOrigin::TidalDebris,
        BodyOrigin::BackgroundDebris,
    ] {
        assert_eq!(class_for(o, 1.0, snow), BodyClass::Rocky);
        assert_eq!(class_for(o, 5.0, snow), BodyClass::Icy);
    }
    assert_eq!(
        class_for(BodyOrigin::Interstellar, 1.0, snow),
        BodyClass::Rocky
    );
    assert_eq!(
        class_for(BodyOrigin::RoguePlanet, 1.0, snow),
        BodyClass::Icy
    );
}

/// `draw_density` must produce densities inside the documented range for
/// each class. The bounds mirror the per-class linear expressions in
/// `draw_density`; a failure means a coefficient was changed without
/// updating the docs.
#[test]
fn m_draw_density_per_class() {
    let ranges = [
        (BodyClass::C, 1.2, 2.0),
        (BodyClass::S, 2.4, 3.4),
        (BodyClass::M, 5.0, 8.0),
        (BodyClass::V, 2.9, 3.4),
        (BodyClass::Icy, 0.5, 2.5),
        (BodyClass::Rocky, 2.5, 5.5),
    ];
    let mut rng = XorShift::new(1);
    for (c, lo, hi) in ranges {
        for _ in 0..500 {
            let d = draw_density(&mut rng, c);
            assert!((lo..=hi).contains(&d), "{c:?} density {d}");
        }
    }
}

/// `kepler_state` and `orbit_info` must round-trip: given (a, e) and a
/// state built from `kepler_state`, `orbit_info` recovers `a` and `e` to
/// 1e-6 across circular, moderate, and high eccentricity.
#[test]
fn m_kepler_state_round_trips() {
    let au = au_in_gm();
    let mu = G * M_SUN_ME;
    for &(a_au, e) in &[(1.0, 0.0), (5.0, 0.3), (2.0, 0.8)] {
        let a = a_au * au;
        for nu in [0.0, 1.0, 2.0, 3.0, 5.0] {
            for omega in [0.0, 1.5, 3.0] {
                let (x, y, vx, vy) = kepler_state(mu, a, e, nu, omega);
                let mut b = Bodies::with_capacity(2);
                b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
                b.push(x, y, vx, vy, 1e-6, BodyKind::Planet);
                let o = orbit_info(&b, 1, 0);
                assert!(o.bound, "a={a_au} e={e} nu={nu} unbound");
                assert!((o.semi_major / a - 1.0).abs() < 1e-6);
                assert!((o.ecc - e).abs() < 1e-6);
            }
        }
    }
}

/// `push_kepler_about` must place the body on the requested Kepler orbit
/// about an arbitrary (moving) centre, keeping the centre's translation
/// baked into the returned state.
#[test]
fn m_push_kepler_about_nonzero_centre() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(2);
    b.push(100.0, 200.0, 5.0, -3.0, M_SUN_ME, BodyKind::Star);
    let centre = (100.0, 200.0, 5.0, -3.0, M_SUN_ME);
    let mut rng = XorShift::new(1);
    let i = push_kepler_about(
        &mut b,
        centre,
        5.0 * au,
        0.2,
        1.0,
        &mut rng,
        BodyKind::Planet,
    );
    let o = orbit_info(&b, i, 0);
    assert!(o.bound);
    assert!((o.semi_major / au - 5.0).abs() < 0.01);
}

/// `compact_period_p0` returns a period in [2, 20] days. A failure means the
/// log-uniform range `10^(0.3 + u)` or its day conversion is off.
#[test]
fn m_compact_period_p0_range() {
    let tu = time_unit_s();
    let mut rng = XorShift::new(1);
    for _ in 0..1000 {
        let p_days = compact_period_p0(&mut rng) * tu / 86_400.0;
        assert!((2.0..=20.0).contains(&p_days), "p0 = {p_days} d");
    }
}

/// `inner_edge_au` floors at 5·r★ and 0.005 AU; the larger dominates.
/// A failure means one of the two `.max()` calls has been dropped.
#[test]
fn m_inner_edge_au_floors() {
    assert!((inner_edge_au(1e-9, M_SUN_ME, 0.1) - 0.5).abs() < 1e-9);
    assert!((inner_edge_au(1e-9, M_SUN_ME, 1e-9) - 0.005).abs() < 1e-9);
}

/// `binary_fraction` follows the piecewise constants in `mod.rs`. The
/// monotone inequalities catch a piece-swap even when the individual
/// constants are correct.
#[test]
fn m_binary_fraction_values() {
    assert!((binary_fraction(0.3) - 0.30).abs() < 1e-9);
    assert!((binary_fraction(1.0) - 0.46).abs() < 1e-9);
    assert!((binary_fraction(5.0) - 0.80).abs() < 1e-9);
    assert!(binary_fraction(0.1) < binary_fraction(0.6));
    assert!(binary_fraction(0.6) < binary_fraction(0.9));
    assert!(binary_fraction(1.3) < binary_fraction(2.0));
}

/// `spawn_moon` must place the moon inside the parent's Hill radius, on a
/// bound orbit about the planet, and inherit the parent's `BodyClass`
/// (moons of icy giants stay Icy). Non-planet hosts must be rejected.
#[test]
fn m_spawn_moon_orbits_parent_and_inherits_class() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(4);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let p = b.push(5.0 * au, 0.0, 0.0, 10.0, 317.8, BodyKind::Planet);
    b.class[p] = BodyClass::Icy;
    b.bulk_density[p] = 1.0;
    b.r[p] = b.radius_now(p);
    let mut rng = XorShift::new(2);
    let moon = spawn_moon(&mut b, p, &mut rng).expect("moon should spawn");
    assert_eq!(b.class[moon], BodyClass::Icy);
    let r_hill = 5.0 * au * (b.m[p] / (3.0 * M_SUN_ME)).cbrt();
    let d = (b.x[moon] - b.x[p]).hypot(b.y[moon] - b.y[p]);
    assert!(d < r_hill);
    assert!(orbit_info(&b, moon, p).bound);

    assert!(spawn_moon(&mut b, 0, &mut rng).is_none());
}

/// The moon-spacing law keeps 4 mutual Hill radii and returns infinity when
/// the two moons are too massive for any stable separation.
#[test]
fn moon_spacing_respects_hill_floor() {
    let (a1, m_planet, m1, m2) = (1.0, JUPITER_MASS, 1e-4, 1e-4);
    let a2 = moon_hill_floor(a1, m1, m2, m_planet);
    let rh = 0.5 * (a1 + a2) * ((m1 + m2) / (3.0 * m_planet)).cbrt();
    assert!(a2 - a1 >= 3.98 * rh, "{a2} - {a1} < 4 R_H");
    assert!(a2 > a1);
    assert!(moon_hill_floor(a1, 1e9, 1e9, m_planet).is_infinite());
}

/// Every pair of adjacent regular moons of a spawned giant is at least four
/// mutual Hill radii apart. Irregular (retrograde) satellites are excluded:
/// they are captured bodies on wide, inclined orbits, not regular members of
/// the system this spacing models.
#[test]
fn spawned_regular_moons_are_hill_separated() {
    let mut checked = 0usize;
    for seed in 0..400u128 {
        let b = solar_mass_system_at(seed, 100, 4.6);
        for giant in 1..b.len() {
            if b.m[giant] < 50.0 || is_moon(&b, giant) {
                continue;
            }
            let mut moons: Vec<(f64, f64)> = (0..b.len())
                .filter(|&i| {
                    b.kind[i] == BodyKind::Planet
                        && find_parent(&b, i) == Some(giant)
                        && b.origin[i] != BodyOrigin::IrregularMoon
                })
                .map(|i| {
                    let o = orbit_info(&b, i, giant);
                    if let Some(pole) = b.pole[giant] {
                        let c = [
                            b.x[giant],
                            b.y[giant],
                            b.z[giant],
                            b.vx[giant],
                            b.vy[giant],
                            b.vz[giant],
                        ];
                        let n = orbit_normal(&b, i, c);
                        let dot =
                            (pole[0] * n[0] + pole[1] * n[1] + pole[2] * n[2]).clamp(-1.0, 1.0);
                        assert!(
                            dot > 0.94,
                            "seed {seed}: regular moon {i} is {:.1}° from giant {giant}'s pole",
                            dot.acos().to_degrees()
                        );
                    }
                    (o.semi_major, b.m[i])
                })
                .collect();
            moons.sort_by(|x, y| x.0.total_cmp(&y.0));
            for w in moons.windows(2) {
                let (a1, m1) = w[0];
                let (a2, m2) = w[1];
                let rh = 0.5 * (a1 + a2) * ((m1 + m2) / (3.0 * b.m[giant])).cbrt();
                assert!(
                    a2 - a1 >= 3.98 * rh,
                    "seed {seed}: moons at {a1} and {a2} Gm are inside 4 R_H ({rh})"
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 100, "only {checked} moon pairs checked");
}

/// `add_ring` must place each particle between 1.4 and 2.6 planet radii on
/// a circular orbit (v_rel/v_circ ≈ 1), tag it `ImpactDebris`, and make it
/// Icy. Non-planet hosts must return an empty vector.
#[test]
fn m_add_ring_particles_in_radii_band() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(32);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let p = b.push(5.0 * au, 0.0, 0.0, 10.0, 317.8, BodyKind::Planet);
    b.r[p] = 1e6;
    let mut rng = XorShift::new(3);
    let ids = add_ring(&mut b, p, 25, &mut rng);
    assert_eq!(ids.len(), 25);
    for &k in &ids {
        assert_eq!(b.origin[k], BodyOrigin::ImpactDebris);
        assert_eq!(b.class[k], BodyClass::Icy);
        let ratio = (b.x[k] - b.x[p]).hypot(b.y[k] - b.y[p]) / b.r[p];
        assert!((1.4..=2.6).contains(&ratio), "ratio {ratio}");
        let v_rel = (b.vx[k] - b.vx[p]).hypot(b.vy[k] - b.vy[p]);
        let v_c = (G * b.m[p] / (ratio * b.r[p])).sqrt();
        assert!((v_rel / v_c - 1.0).abs() < 0.01);
    }
    assert!(add_ring(&mut b, 0, 25, &mut rng).is_empty());
}

/// The public equatorial wrapper follows the planet's stored pole; the legacy
/// `add_ring_with` remains the orbital-plane entry point.
#[test]
fn m_ring_with_equatorial_and_legacy_orbital_planes() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(64);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let p = b.push(5.0 * au, 0.0, 0.0, 10.0, 317.8, BodyKind::Planet);
    b.r[p] = 1e6;
    b.bulk_density[p] = 1.0;
    b.pole[p] = Some([0.6, 0.0, 0.8]);
    let c = [b.x[p], b.y[p], b.z[p], b.vx[p], b.vy[p], b.vz[p]];

    let mut rng = XorShift::new(3);
    let eq = add_ring_with_equatorial(&mut b, p, 8, 1e-4, 1.4, 2.6, &mut rng);
    assert_eq!(eq.len(), 8);
    for &k in &eq {
        let n = orbit_normal(&b, k, c);
        let dot = (n[0] * 0.6 + n[2] * 0.8).clamp(-1.0, 1.0);
        assert!(
            dot > 0.9999,
            "equatorial ring particle is {:.2}° from the pole",
            dot.acos().to_degrees()
        );
    }

    let orbit = planet_orbital_normal(&b, p);
    let mut rng = XorShift::new(4);
    let old = add_ring_with(&mut b, p, 8, 1e-4, 1.4, 2.6, &mut rng);
    assert_eq!(old.len(), 8);
    for &k in &old {
        let n = orbit_normal(&b, k, c);
        let dot = (n[0] * orbit[0] + n[1] * orbit[1] + n[2] * orbit[2]).clamp(-1.0, 1.0);
        assert!(
            dot > 0.9999,
            "legacy ring particle is {:.2}° from the orbital plane",
            dot.acos().to_degrees()
        );
    }
}

/// `body_count` is a *soft* ceiling: the primary is always spawned, even
/// when `body_count` is 0. This documents the actual behaviour of
/// `spawn_system` (the body budget applies to everything after the primary).
#[test]
fn m_spawn_system_zero_body_count_still_spawns_primary() {
    let mut b = Bodies::with_capacity(0);
    spawn_system(&mut b, 0, 1);
    assert_eq!(b.len(), 1);
    assert!(is_host_kind(b.kind[0]));
}

/// Spawned planets carry a spin pole, most are near their orbit normal, and the
/// tail reaches strongly tilted and retrograde orientations. The draw is from a
/// private stream, so this is independent of the shared spawn RNG.
#[test]
fn m_spawned_planets_have_a_pole_and_a_tilted_tail() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(64);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let centre = (0.0, 0.0, 0.0, 0.0, M_SUN_ME);
    let mut rng = XorShift::new(17);
    let mut angles = Vec::new();
    for k in 0..48 {
        let m = match k % 3 {
            0 => 100.0,
            1 => 20.0,
            _ => 1.0,
        };
        let i = spawn_planet(
            &mut b,
            centre,
            (1.0 + 0.1 * k as f64) * au,
            0.05,
            m,
            BodyKind::Planet,
            2.7,
            &mut rng,
        );
        let pole = b.pole[i].expect("a spawned planet must have a pole");
        let n = orbit_normal(&b, i, [centre.0, centre.1, 0.0, centre.2, centre.3, 0.0]);
        let dot = (pole[0] * n[0] + pole[1] * n[1] + pole[2] * n[2]).clamp(-1.0, 1.0);
        angles.push(dot.acos().to_degrees());
    }
    assert!(angles.iter().all(|a| a.is_finite()));
    assert!(
        angles.iter().filter(|&&a| a < 5.0).count() >= 4,
        "too few near-aligned poles: {angles:?}"
    );
    assert!(
        angles.iter().any(|&a| a > 25.0),
        "no strongly tilted pole: {angles:?}"
    );
}

/// A moon and a ring added to a planet follow its stored pole, not the
/// planet's orbital plane.
#[test]
fn m_spawn_moon_and_ring_follow_the_planet_pole() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(32);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let p = b.push(5.0 * au, 0.0, 0.0, 10.0, 317.8, BodyKind::Planet);
    b.class[p] = BodyClass::Icy;
    b.bulk_density[p] = 1.0;
    b.r[p] = b.radius_now(p);
    b.pole[p] = Some([0.6, 0.0, 0.8]);

    let mut rng = XorShift::new(3);
    let moon = spawn_moon(&mut b, p, &mut rng).expect("moon should spawn");
    let c = [b.x[p], b.y[p], b.z[p], b.vx[p], b.vy[p], b.vz[p]];
    let n_moon = orbit_normal(&b, moon, c);
    let dot_moon = (n_moon[0] * 0.6 + n_moon[2] * 0.8).clamp(-1.0, 1.0);
    assert!(
        dot_moon > 0.95,
        "moon plane is {:.1}° from the pole",
        dot_moon.acos().to_degrees()
    );

    let ring = add_ring(&mut b, p, 8, &mut rng);
    assert_eq!(ring.len(), 8);
    for k in ring {
        let n = orbit_normal(&b, k, c);
        let dot = (n[0] * 0.6 + n[2] * 0.8).clamp(-1.0, 1.0);
        assert!(dot > 0.9999, "ring particle is not in the equatorial plane");
    }
}

/// Without a stored pole, a planet's satellite plane comes from its regular
/// moons; with a pole, the pole wins.
#[test]
fn m_satellite_plane_prefers_pole_then_existing_moons() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(8);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let p = b.push(5.0 * au, 0.0, 0.0, 10.0, 317.8, BodyKind::Planet);
    b.bulk_density[p] = 1.0;
    b.r[p] = b.radius_now(p);

    let c = [b.x[p], b.y[p], b.z[p], b.vx[p], b.vy[p], b.vz[p]];
    let orbit = planet_orbital_normal(&b, p);
    let before = satellite_plane_normal(&b, p);
    let dot = (before[0] * orbit[0] + before[1] * orbit[1] + before[2] * orbit[2]).abs();
    assert!(dot > 0.9999, "a planet with no moons must use its orbit");

    let mut rng = XorShift::new(9);
    let moon = spawn_moon(&mut b, p, &mut rng).expect("moon should spawn");
    let moon_n = orbit_normal(&b, moon, c);
    let from_moon = satellite_plane_normal(&b, p);
    let dot = (from_moon[0] * moon_n[0] + from_moon[1] * moon_n[1] + from_moon[2] * moon_n[2])
        .clamp(-1.0, 1.0);
    assert!(dot > 0.9999, "the existing moon's plane was not used");

    b.pole[p] = Some([0.0, 0.6, 0.8]);
    let from_pole = satellite_plane_normal(&b, p);
    assert!((from_pole[1] - 0.6).abs() < 1e-12 && (from_pole[2] - 0.8).abs() < 1e-12);
}

/// A captured moon must not tilt the mean regular-satellite plane. The regular
/// moon lies in +z and the irregular one in +x; averaging both would move the
/// normal away from +z.
#[test]
fn m_satellite_plane_ignores_irregular_moons() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(8);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let p = b.push(5.0 * au, 0.0, 0.0, 10.0, 317.8, BodyKind::Planet);
    b.bulk_density[p] = 1.0;
    b.r[p] = b.radius_now(p);

    let regular = push_circular_about(
        &mut b,
        p,
        [0.0, 0.0, 1.0],
        (0.0, 0.0),
        0.02 * au,
        0.3,
        1e-6,
        BodyKind::Planet,
    );
    let irregular = push_circular_about(
        &mut b,
        p,
        [1.0, 0.0, 0.0],
        (0.0, 0.0),
        0.03 * au,
        1.1,
        1e-6,
        BodyKind::Planet,
    );
    b.origin[irregular] = BodyOrigin::IrregularMoon;
    b.refresh_parent_cache();
    assert_eq!(find_parent(&b, regular), Some(p));
    assert_eq!(find_parent(&b, irregular), Some(p));

    let n = satellite_plane_normal(&b, p);
    assert!(n[2] > 0.9999, "irregular moon pulled the plane to {n:?}");
}

/// The irregular-moon tilt is 120–160° at the realistic scale and exactly
/// coplanar when inclinations are disabled.
#[test]
fn m_irregular_tilt_respects_the_inclination_scale() {
    assert_eq!(irregular_tilt(0.0, 0.37), 0.0);
    let lo = irregular_tilt(1.0, 0.0);
    let hi = irregular_tilt(1.0, 1.0);
    assert!((lo - (std::f64::consts::PI - 20f64.to_radians())).abs() < 1e-12);
    assert!((hi - (std::f64::consts::PI - 60f64.to_radians())).abs() < 1e-12);
    let mid = irregular_tilt(0.5, 0.0);
    assert!(
        mid > 0.0 && mid < std::f64::consts::FRAC_PI_2,
        "half scale should interpolate through a prograde tilt, got {mid}"
    );
}

/// The isotropic draw is scaled by the global inclination multiplier: half
/// scale halves the angle, and scale zero is exactly coplanar.
#[test]
fn m_isotropic_tilt_scales_with_the_inclination_scale() {
    let key = tilt_key(&[1.0, 2.0, 3.0]);
    let (full, full_node) = tilt_isotropic_scaled(key, 1.0);
    let (half, half_node) = tilt_isotropic_scaled(key, 0.5);
    assert_eq!(full_node.to_bits(), half_node.to_bits());
    assert!((half - full * 0.5).abs() < 1e-15);
    assert!(half <= std::f64::consts::FRAC_PI_2 + 1e-12);
    assert_eq!(tilt_isotropic_scaled(key, 0.0), (0.0, 0.0));
}

// ===========================================================================
// c — cluster placement internals
// ===========================================================================

/// `cluster_slots` must place every pair at least `SEP_FACTOR · (reach_i +
/// reach_j)` apart and produce finite velocities. A failure means the
/// scale-radius growth loop is not escaping a crowded configuration, or the
/// separation test is comparing the wrong quantity.
#[test]
fn c_cluster_slots_no_overlap_and_finite_velocities() {
    let reaches = vec![100.0; 5];
    let masses = vec![M_SUN_ME; 5];
    let slots = cluster_slots(7, &reaches, &masses);
    for i in 0..5 {
        for j in (i + 1)..5 {
            let d = (slots[i].0 - slots[j].0).hypot(slots[i].1 - slots[j].1);
            assert!(d >= SEP_FACTOR * (reaches[i] + reaches[j]), "pair {i},{j}");
        }
        assert!(slots[i].2.is_finite() && slots[i].3.is_finite());
    }
}

/// `cluster_slots` with n ≤ 1 returns one zero-state slot per caller; an
/// empty input produces an empty output. No infinite loop.
#[test]
fn c_cluster_slots_trivial_n() {
    assert!(cluster_slots(1, &[], &[]).is_empty());
    let slots = cluster_slots(1, &[100.0], &[1.0]);
    assert_eq!(slots.len(), 1);
    assert_eq!(slots[0], (0.0, 0.0, 0.0, 0.0));
}

/// `system_reach_gm` returns 0 for empty input, is floored at 200 Gm for a
/// single body, and `system_extent_gm` includes the apoapsis of an eccentric
/// bound orbit (not just the instantaneous distance).
#[test]
fn c_system_reach_and_extent() {
    let b = Bodies::with_capacity(0);
    assert_eq!(system_reach_gm(&b), 0.0);
    assert_eq!(system_extent_gm(&b), 0.0);

    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    assert_eq!(system_reach_gm(&b), 200.0);

    let au = au_in_gm();
    let mut rng = XorShift::new(1);
    push_kepler(&mut b, 0, 2.0 * au, 0.5, 1.0, &mut rng, BodyKind::Planet);
    let ext = system_extent_gm(&b);
    assert!(ext >= 3.0 * au * 0.99, "ext {ext} < apoapsis 3 AU");
}

/// A system's reach is measured in 3-D. Populations are reoriented at random
/// after it is taken, so a body straight out of the plane — an inclined
/// tertiary — must count at its full distance, not its projection.
#[test]
fn c_system_reach_counts_out_of_plane_stars() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let t = b.push(0.0, 0.0, 0.0, 0.0, 0.5 * M_SUN_ME, BodyKind::Star);
    b.z[t] = 500.0 * au;
    let reach = system_reach_gm(&b);
    // The mass centre is 1/3 of the way up, so the tertiary is 2/3 of 500 AU
    // from it, times the 1.5 margin.
    assert!(
        reach >= 1.5 * (2.0 / 3.0) * 500.0 * au * 0.999,
        "reach {reach} Gm ignores a polar star at 500 AU"
    );
    assert!(system_extent_gm(&b) >= 500.0 * au * 0.999);
}

// ===========================================================================
// s — evolved systems
// ===========================================================================

/// Stellar remnants (WD / NS / BH) sometimes host debris belts. Over 500
/// seeds enough remnant primaries exist to require at least one to have
/// debris — a stricter check would test a rate, but `belt_spec_for_evolved`
/// is currently probabilistic and the simpler "at least one" catches total
/// failure of the evolved belt path.
#[test]
#[ignore = "tier=population; ~56s; 500 spawns, each a full early-evolution integration; saturates the rayon pool"]
fn s_evolved_remnants_produce_debris() {
    let (mut n_rem, mut n_with) = (0u32, 0u32);
    for seed in 0..500u128 {
        let mut b = Bodies::with_capacity(20);
        spawn_system(&mut b, 20, seed);
        if !matches!(
            b.kind[0],
            BodyKind::WhiteDwarf | BodyKind::NeutronStar | BodyKind::BlackHole
        ) {
            continue;
        }
        n_rem += 1;
        let has = (1..b.len()).any(|i| {
            matches!(
                b.origin[i],
                BodyOrigin::AsteroidBelt
                    | BodyOrigin::KuiperCold
                    | BodyOrigin::KuiperHot
                    | BodyOrigin::KuiperResonant
                    | BodyOrigin::KuiperScattered
                    | BodyOrigin::BackgroundDebris
            )
        });
        if has {
            n_with += 1;
        }
    }
    assert!(n_rem > 20, "only {n_rem} remnant primaries");
    assert!(n_with > 0, "no evolved system produced debris");
}

/// Hot planets must be spawned **already locked** (Ω = n), and nothing else
/// may be.
///
/// A hot Jupiter left on its 10 h birth day has Ω_p ≫ n, so its own tide
/// drives the orbit *outward* until it locks; under the accelerated planet
/// tide that outward term is comparable to the stellar tide pulling it in, so
/// the planet recedes and never migrates. Distant planets must stay free:
/// their despinning time is longer than the system's age, and capping them at
/// corotation would be unphysical (Jupiter is supersynchronous).
#[test]
#[ignore = "tier=population; ~43s; 300 spawns, each a full early-evolution integration; saturates the rayon pool"]
fn spawn_locks_hot_planets_and_leaves_distant_ones_free() {
    let mut hot = 0u32;
    let mut far = 0u32;
    for seed in 0..300u128 {
        let mut b = Bodies::with_capacity(100);
        spawn_system(&mut b, 100, seed);
        for i in 1..b.len() {
            if b.kind[i] != BodyKind::Planet || b.origin[i] != BodyOrigin::Spawned || is_moon(&b, i)
            {
                continue;
            }
            let Some(host) = find_parent(&b, i) else {
                continue;
            };
            if !matches!(b.kind[host], BodyKind::Star | BodyKind::BrownDwarf) {
                continue;
            }
            let o = orbit_info(&b, i, host);
            if !o.bound || !(o.semi_major > 0.0) {
                continue;
            }
            let a_au = o.semi_major / au_in_gm();
            if a_au < 0.1 {
                hot += 1;
                // The production rule is "locked when three despinning
                // e-folds (`LOCK_E_FOLDS` in tides.rs) fit inside the system's
                // age". A young system therefore legitimately has an unlocked
                // hot planet — pin the rule, not the age.
                let locked_by_rule =
                    despin_time_gyr(&b, host, i, o.semi_major) * 3.0 < b.age_gyr[host];
                let want = corotation_spin(&b, host, i, o.semi_major);
                if locked_by_rule {
                    assert!(
                        want > 0.0 && (b.spin_mag(i) / want - 1.0).abs() < 1e-9,
                        "seed {seed}: planet at {a_au:.3} AU must spawn locked (spin {} vs {want})",
                        b.spin_mag(i)
                    );
                } else {
                    assert_eq!(
                        b.spin_mag(i),
                        0.0,
                        "seed {seed}: a system younger than its despinning time keeps the birth day"
                    );
                }
            } else if a_au > 2.0 {
                far += 1;
                assert_eq!(
                    b.spin[i], 0.0,
                    "seed {seed}: planet at {a_au:.2} AU must keep its birth day"
                );
            }
        }
    }
    assert!(
        hot > 0,
        "no planet inside 0.1 AU in 300 seeds — the test proves nothing"
    );
    assert!(far > 0, "no planet beyond 2 AU in 300 seeds");
}

#[test]
fn copy_from_then_refresh_restores_parent_cache() {
    let mut a = Bodies::with_capacity(64);
    spawn_solar_system(&mut a);
    a.refresh_parent_cache();
    let mut c = Bodies::with_capacity(1);
    c.copy_from(&a);
    assert!(!c.parent_cache_valid);
    c.refresh_parent_cache();
    assert_eq!(c.parent_cache.len(), c.len());
    for i in 0..c.len() {
        assert_eq!(c.parent_cache[i], find_parent(&c, i));
    }
}

/// Trojans sit in the giant's own orbital plane, not the reference plane: the
/// cloud must be close to perpendicular to the giant's angular momentum and
/// 60° from it in that plane.
#[test]
fn trojan_cloud_follows_the_giant_orbital_plane() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(8);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let a = 5.2 * au;
    // A giant inclined 60° to the reference plane.
    let (x, y, z, vx, vy, vz) =
        kepler_state_incl(G * M_SUN_ME, a, 0.05, 0.0, 0.3, 60f64.to_radians(), 0.0);
    let giant = push3(&mut b, [x, y, z], [vx, vy, vz], 318.0, BodyKind::Planet);
    b.origin[giant] = BodyOrigin::Spawned;

    let centre = (0.0, 0.0, 0.0, 0.0, M_SUN_ME);
    let mut rng = XorShift::new(7);
    let t = spawn_trojan(&mut b, centre, a, giant, 1.0, 1e-10, &mut rng);

    let n = orbit_normal(&b, giant, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let rt = [b.x[t], b.y[t], b.z[t]];
    let rg = [b.x[giant], b.y[giant], b.z[giant]];
    let rt_len = (rt[0] * rt[0] + rt[1] * rt[1] + rt[2] * rt[2]).sqrt();
    let rg_len = (rg[0] * rg[0] + rg[1] * rg[1] + rg[2] * rg[2]).sqrt();
    let out_of_plane = (rt[0] * n[0] + rt[1] * n[1] + rt[2] * n[2]).abs();
    assert!(
        out_of_plane < 0.6 * rt_len,
        "trojan is {:.0}° out of the giant's plane",
        (out_of_plane / rt_len).asin().to_degrees()
    );
    let cos = (rt[0] * rg[0] + rt[1] * rg[1] + rt[2] * rg[2]) / (rt_len * rg_len);
    assert!(
        (cos - 0.5).abs() < 0.25,
        "in-plane angle cos = {cos}, expected ~0.5"
    );
}

// ===========================================================================
// Planet and satellite channels added by the spawner audit
// ===========================================================================

/// `sample_imf_mass` must derive its branch weight from the integral over the
/// endpoints it samples, not carry a literal: with [0.08, 50] the low-mass
/// piece holds 61.4 % of the draws, which puts the median at 0.33 M☉ and
/// 15.6 % of draws above 1 M☉. The old hard-coded 0.76 gave a 0.24 M☉ median
/// and 9.7 % above 1 M☉ — every downstream statistic shifted with it.
#[test]
fn sample_imf_split_matches_the_integral() {
    let mut rng = XorShift::new(0x1F4D);
    let n = 50_000;
    let (mut low, mut above_one) = (0u32, 0u32);
    let mut ms: Vec<f64> = Vec::with_capacity(n);
    for _ in 0..n {
        let m = sample_imf_mass(&mut rng);
        assert!((IMF_M_LO_SUN..=IMF_M_HI_SUN).contains(&m), "mass {m}");
        low += (m < IMF_M_BREAK_SUN) as u32;
        above_one += (m > 1.0) as u32;
        ms.push(m);
    }
    // Analytic weights of the two pieces: ∫_{m1}^{m2} m^-α dm.
    let i_lo = (IMF_M_LO_SUN.powf(-0.3) - IMF_M_BREAK_SUN.powf(-0.3)) / 0.3;
    let i_hi = (IMF_M_BREAK_SUN.powf(-1.3) - IMF_M_HI_SUN.powf(-1.3)) / 1.3;
    let i_one = (1.0f64.powf(-1.3) - IMF_M_HI_SUN.powf(-1.3)) / 1.3;
    let (want, want_one) = (i_lo / (i_lo + i_hi), i_one / (i_lo + i_hi));
    let (f_low, f_one) = (low as f64 / n as f64, above_one as f64 / n as f64);
    ms.sort_by(|a, b| a.total_cmp(b));
    let med = ms[n / 2];
    assert!((want - 0.614).abs() < 0.003, "analytic split {want}");
    assert!(
        (want_one - 0.156).abs() < 0.003,
        "analytic >1 Msun {want_one}"
    );
    assert!((f_low - want).abs() < 0.01, "drawn split {f_low} vs {want}");
    assert!(
        (f_one - want_one).abs() < 0.01,
        ">1 Msun {f_one} vs {want_one}"
    );
    assert!((0.32..=0.34).contains(&med), "median mass {med}");
}

/// Planets of `b` as `(a_au, mass_earth)`, moons excluded.
fn planets_of(b: &Bodies) -> Vec<(f64, f64)> {
    let au = au_in_gm();
    (1..b.len())
        .filter(|&i| {
            b.origin[i] == BodyOrigin::Spawned
                && matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet)
                && !is_moon(b, i)
        })
        .map(|i| (sma_about_primary(b, i) / au, b.m[i]))
        .collect()
}

/// Half of hot Jupiters have a distant massive companion (Knutson 2014). The
/// spawner must place it outside 1 AU and outside 3x the hot-Jupiter orbit, so
/// it can never destabilise the tidally circularised inner planet.
#[test]
fn spawn_hj_systems_get_an_outer_companion() {
    let (mut hj, mut with, mut lone) = (0u32, 0u32, 0u32);
    for seed in 0..2000u128 {
        let b = solar_mass_system_at(seed, 60, 4.6);
        let planets = planets_of(&b);
        let Some(&(a_hj, _)) = planets.iter().find(|&&(a, m)| m > 50.0 && a < 0.1) else {
            continue;
        };
        hj += 1;
        // A hot Jupiter keeps at most itself, one companion and one cold
        // Neptune: the compact chain and the cold-giant branch are zeroed.
        assert!(
            planets.len() <= 3,
            "seed {seed}: {} planets beside a hot Jupiter",
            planets.len()
        );
        if planets
            .iter()
            .any(|&(a, m)| m > 50.0 && a > 1.0 && a > 3.0 * a_hj)
        {
            with += 1;
        } else {
            lone += 1;
        }
    }
    eprintln!("hot Jupiters {hj}: {with} with a companion, {lone} lone");
    assert!(hj > 4, "too few hot Jupiters to test ({hj})");
    let f = with as f64 / hj as f64;
    assert!((0.25..=0.75).contains(&f), "companion fraction {f}");
}

/// Circumbinary planets are a minority even around the tightest binaries:
/// `CBP_OCC_MAX` caps the P-type choice at 20 %, so a 2 AU pair (where both
/// architectures fit) takes the circumbinary branch far less often than not.
#[test]
fn spawn_circumbinary_planets_are_a_minority() {
    let (mut p, mut total) = (0u32, 0u32);
    for seed in 0..2000u128 {
        let mut b = Bodies::with_capacity(30);
        let s1 = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        let s2 = b.push(0.0, 0.0, 0.0, 0.0, 0.9 * M_SUN_ME, BodyKind::Star);
        b.set_mass(s1, M_SUN_ME);
        b.set_mass(s2, 0.9 * M_SUN_ME);
        b.age_gyr[s1] = 4.6;
        // A 2 AU pair: the Holman-Wiegert zones leave room for both an S-type
        // and a P-type system, so the draw alone decides (unlike a 0.2 AU
        // pair, where S-type never fits and the P-type fallback always fires).
        let mut bi = BinaryInfo {
            companion: s2,
            period_days: 748.0,
            a_au: 2.0,
            ecc: 0.0,
            mass_ratio: 0.9,
            arch: BinaryArch::STypePrimary,
            a_crit_au: 0.0,
        };
        let mut rng = XorShift::new(seed);
        spawn_binary_planets(&mut b, s1, &mut bi, 29, f64::INFINITY, &mut rng);
        total += 1;
        p += (bi.arch == BinaryArch::PType) as u32;
    }
    let f = p as f64 / total as f64;
    eprintln!("circumbinary: {p}/{total} = {f:.3}");
    // The ramp at 2 AU gives ~0.11; the band covers Poisson noise and the
    // S-type-does-not-fit fallback, which p_prob does not control.
    assert!(p > 0, "no circumbinary system in {total} draws");
    assert!((0.03..=0.30).contains(&f), "circumbinary fraction {f}");
}

/// The hot/warm-Neptune channel fills 0.04–0.15 AU around ~2 % of hosts, keeps
/// out of the P < 4 d desert, and never shares a system with a hot Jupiter.
///
/// A chain of 2+ planets starting at ≤0.15 AU always puts at least two planets
/// inside 0.5 AU, so requiring a single planet below 0.5 AU selects exactly the
/// chain-free systems the channel needs — otherwise a 5–20 M⊕ chain member at
/// 0.03 AU would be indistinguishable from a channel planet.
#[test]
fn spawn_close_neptunes_fill_the_warm_band() {
    let (mut n, mut beside_hj) = (0u32, 0u32);
    for seed in 0..2000u128 {
        let b = solar_mass_system_at(seed, 60, 4.6);
        let planets = planets_of(&b);
        let has_hj = planets.iter().any(|&(a, m)| m > 50.0 && a < 0.1);
        let below_half = planets.iter().filter(|&&(a, _)| a < 0.5).count();
        let close: Vec<(f64, f64)> = planets
            .iter()
            .copied()
            .filter(|&(a, m)| a < 0.2 && (5.0..20.0).contains(&m))
            .collect();
        if close.len() != 1 || below_half != 1 {
            continue;
        }
        let (a, _) = close[0];
        assert!(
            a >= 0.04,
            "seed {seed}: close Neptune at {a} AU inside the desert"
        );
        n += 1;
        beside_hj += has_hj as u32;
    }
    eprintln!("lone close Neptunes: {n}/2000 ({beside_hj} beside a hot Jupiter)");
    // P_HOT_NEPTUNE = 0.02 over hosts without a chain, minus the giants and
    // HJs; ~0.8 % of draws is the expected rate.
    assert!((5..=60).contains(&n), "close-Neptune systems {n}/2000");
    assert_eq!(beside_hj, 0, "a hot Jupiter must not keep a close Neptune");
}

/// Joint architecture of single stars: the channels (compact chain, cold
/// giant, warm/hot giant, belt) are drawn as separate Bernoulli decisions, so
/// the *joint* matrix is the place a wrong prior shows up even when every
/// marginal is right. Literature anchors: cold giants and inner super-Earths
/// co-occur more often than chance (Zhu & Wu 2018; Bryan 2019), warm Jupiters
/// are a minority of giant hosts, hot Jupiters are mostly lone, and a compact
/// chain or a hot Jupiter depletes the belt.
#[test]
fn joint_architecture_matrix_matches_literature() {
    const N: u128 = 2000;
    let (mut singles, mut chain, mut giant, mut both) = (0u32, 0u32, 0u32, 0u32);
    let (mut warm, mut hj, mut multi_giant) = (0u32, 0u32, 0u32);
    let mut chain_multi = 0u32;
    let (mut belt_both, mut belt_chain_only, mut belt_giant_only, mut belt_neither) =
        (0u32, 0u32, 0u32, 0u32);
    let mut giant_no_belt = 0u32;
    for seed in 0..N {
        let b = solar_mass_system_at(seed, 60, 4.6);
        let (mut n_chain, mut n_giant) = (0u32, 0u32);
        let (mut has_warm, mut has_hj) = (false, false);
        for i in 1..b.len() {
            if b.origin[i] != BodyOrigin::Spawned
                || !matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet)
                || is_moon(&b, i)
                || find_parent(&b, i) != Some(0)
            {
                continue;
            }
            let a_au = osc_a3(&b, i, body_ref3(&b, 0)) / au_in_gm();
            let m = b.m[i];
            if m > 50.0 {
                n_giant += 1;
                if a_au < 0.1 {
                    has_hj = true;
                } else if a_au < 1.0 {
                    has_warm = true;
                }
            } else if m <= 30.0 && a_au < 1.0 {
                n_chain += 1;
            }
        }
        let has_chain = n_chain >= 2;
        let has_giant = n_giant > 0;
        singles += 1;
        chain += has_chain as u32;
        giant += has_giant as u32;
        both += (has_chain && has_giant) as u32;
        warm += (has_warm && has_giant) as u32;
        hj += (has_hj && has_giant) as u32;
        multi_giant += (n_giant >= 2) as u32;
        chain_multi += (has_chain && n_giant >= 2) as u32;
        let has_belt = (1..b.len()).any(|i| b.origin[i].is_belt());
        if has_chain && has_giant {
            belt_both += has_belt as u32;
        } else if has_chain {
            belt_chain_only += has_belt as u32;
        } else if has_giant {
            belt_giant_only += has_belt as u32;
        } else {
            belt_neither += has_belt as u32;
        }
        giant_no_belt += (has_giant && !has_belt) as u32;
    }
    let pct = |a: u32, b: u32| 100.0 * a as f64 / b.max(1) as f64;
    let neither = singles - chain - giant + both;
    eprintln!(
        "joint: singles {singles}  chain {:.0}%  giant {:.0}%  both {:.0}%  \
         P(chain|giant) {:.0}%  P(giant|chain) {:.0}%",
        pct(chain, singles),
        pct(giant, singles),
        pct(both, singles),
        pct(both, giant),
        pct(both, chain)
    );
    eprintln!(
        "       warm {:.0}% of giants  HJ {:.0}%  multi-giant {:.0}%  chain+multi {chain_multi}  \
         giant/no-belt {giant_no_belt}  belt | chain {:.0}% | giant {:.0}% | neither {:.0}%",
        pct(warm, giant),
        pct(hj, giant),
        pct(multi_giant, giant),
        pct(belt_both + belt_chain_only, chain),
        pct(belt_both + belt_giant_only, giant),
        pct(belt_neither, neither)
    );
    // Chain and giant marginals.
    assert!(
        (0.30..=0.55).contains(&(chain as f64 / N as f64)),
        "chain rate"
    );
    assert!(
        (0.04..=0.20).contains(&(giant as f64 / N as f64)),
        "giant rate"
    );
    // The joint correlation: a cold giant host is *more* likely to keep a
    // chain, not less. Wide bands: this pins the sign and rough size.
    let p_chain_given_giant = both as f64 / giant.max(1) as f64;
    let p_chain = chain as f64 / N as f64;
    assert!(
        p_chain_given_giant > 0.9 * p_chain,
        "P(chain|giant) {p_chain_given_giant} vs P(chain) {p_chain}"
    );
    assert!(
        (0.30..=0.75).contains(&p_chain_given_giant),
        "P(chain|giant) {p_chain_given_giant}"
    );
    assert!(
        (0.04..=0.30).contains(&(both as f64 / chain.max(1) as f64)),
        "P(giant|chain)"
    );
    // Giants: a minority are warm, a few per cent are hot, and multi-giant
    // systems stay a minority even with the packed-giant branch.
    assert!(
        (0.03..=0.30).contains(&(warm as f64 / giant.max(1) as f64)),
        "warm fraction of giants"
    );
    assert!((hj as f64 / giant.max(1) as f64) <= 0.15);
    assert!(multi_giant * 10 <= giant * 3);
    // The joint prior keeps a chain inside a packed multi-giant system rare
    // (before it, ~17/2000 hosts took that cell).
    assert!(
        chain_multi <= 10,
        "chain + multi-giant systems: {chain_multi}"
    );
    // Belt occurrence is high in every architecture, including giant hosts:
    // the inner/outer belt branches do not simply vanish when a giant exists.
    for (what, num, den) in [
        ("chain", belt_both + belt_chain_only, chain),
        ("giant", belt_both + belt_giant_only, giant),
        ("neither", belt_neither, neither),
    ] {
        let f = num as f64 / den.max(1) as f64;
        assert!((0.50..=1.0).contains(&f), "belt | {what} = {f}");
    }
}

/// Aggregate census: the spawner's population statistics must sit near the
/// literature values its constants cite. The bands are wide (2–3×) because
/// these are population statements over 2000 draws, not per-system ones, and
/// the census runs the *spawner* (`relax_frac = 0`: early evolution skipped,
/// since that pass deliberately thins planet counts afterwards).
///
/// The numbers in the assertion messages are the measured values at the time of
/// writing; a large drift is the signal that a constant moved.
#[test]
fn census_matches_literature() {
    const N: u128 = 2000;
    let (mut stars, mut binaries, mut p_type) = (0u32, 0u32, 0u32);
    let (mut n_planets, mut n_giant, mut n_moon, mut n_belt) = (0u32, 0u32, 0u32, 0u32);
    let mut masses: Vec<f64> = Vec::new();
    for seed in 0..N {
        let mut b = Bodies::with_capacity(60);
        let info = spawn_system_opts(&mut b, 60, seed, 0.0);
        b.refresh_parent_cache();
        if b.kind[0] == BodyKind::Star {
            stars += 1;
            masses.push(b.m[0] / M_SUN_ME);
        }
        if let Some(bi) = info.binary {
            binaries += 1;
            p_type += (bi.arch == BinaryArch::PType) as u32;
        }
        let planets = planets_of(&b);
        n_planets += planets.len() as u32;
        n_giant += planets.iter().filter(|&&(_, m)| m > 50.0).count() as u32;
        n_moon += (1..b.len()).filter(|&i| is_moon(&b, i)).count() as u32;
        n_belt += (1..b.len()).any(|i| b.origin[i].is_belt()) as u32;
    }
    masses.sort_by(|a, b| a.total_cmp(b));
    let med_ms = masses[masses.len() / 2];
    let f = |n: u32| n as f64 / N as f64;
    let per_giant = n_moon as f64 / n_giant.max(1) as f64;
    eprintln!(
        "census: MS {:.2}  median M* {med_ms:.2}  planets {:.2}/system  giants {:.2}/system  \
         moons/giant {per_giant:.1}  binaries {:.2} (P {p_type}/{binaries})  belts {:.2}",
        f(stars),
        f(n_planets),
        f(n_giant),
        f(binaries),
        f(n_belt)
    );
    // Main-sequence survivors, not birth draws: the >1 Msun tail has already
    // turned into remnants, so this median sits below the IMF's 0.33.
    assert!((0.24..=0.33).contains(&med_ms), "MS median mass {med_ms}");
    assert!((1.0..=2.6).contains(&f(n_planets)), "planets/system");
    assert!((0.03..=0.16).contains(&f(n_giant)), "giants/system");
    assert!(
        (1.0..=8.0).contains(&per_giant),
        "moons per giant {per_giant}"
    );
    assert!((0.15..=0.40).contains(&f(binaries)), "binary fraction");
    assert!(
        p_type as f64 / binaries.max(1) as f64 <= 0.45,
        "circumbinary share {p_type}/{} ",
        binaries
    );
    // The `debris_belt_occurrence_fraction` model is the ceiling here (~0.78
    // of old stars, ~0.90 of young ones); the rest is systems whose stable
    // window is too narrow for any belt even after `fit_truncated_belt`, plus
    // the occurrence misses themselves. Measured 0.63.
    assert!((0.35..=0.80).contains(&f(n_belt)), "belt fraction");
}

/// `copy_from` drops the parent cache. A later `push` must leave the cache
/// empty rather than append one entry while the body arrays grow: its only
/// legal lengths are 0 and `len`, and `assert_columns_consistent` (debug
/// builds) rejects anything else.
#[test]
fn p_push_after_copy_from_keeps_the_parent_cache_invariant() {
    let mut src = Bodies::with_capacity(2);
    src.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    src.push(1.0, 0.0, 0.0, 1.0, 1.0, BodyKind::Planet);
    let mut dst = Bodies::with_capacity(2);
    dst.copy_from(&src);
    assert!(dst.parent_cache.is_empty(), "copy_from must drop the cache");
    dst.push(2.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    dst.assert_columns_consistent();
    assert!(
        dst.parent_cache.is_empty() || dst.parent_cache.len() == dst.len(),
        "parent cache has length {} for {} bodies",
        dst.parent_cache.len(),
        dst.len()
    );
}

/// The early pass can scatter a binary's planet out of the Holman–Wiegert
/// zone (seed 793 left one at 61 AU against a 3.85 AU limit). The spawner
/// counts such a planet as ejected, with its moons, using the same margin it
/// placed planets with, and leaves the planets inside the zone untouched.
#[test]
fn prune_drops_planets_scattered_out_of_the_binary_zone() {
    let mut b = Bodies::with_capacity(8);
    let p = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let c = push_orbit(&mut b, p, 20.0, 0.0, 0.5 * M_SUN_ME, 0.0);
    b.kind[c] = BodyKind::Star;
    let mu = b.m[c] / (b.m[p] + b.m[c]);
    let a_crit = spawn::hw_critical_s(20.0, 0.0, mu);
    let lim = HW_MARGIN_S * a_crit;
    // One planet well inside the zone, one scattered past it (still bound to
    // the primary, on the side away from the companion), and its moon.
    let inside = push_orbit(&mut b, p, 0.5 * lim, 0.0, 1.0, 0.0);
    let outside = push_orbit(&mut b, p, 1.3 * lim, 0.0, 1.0, std::f64::consts::PI);
    let moon = push_orbit(&mut b, outside, 0.002, 0.0, 0.01, 0.0);
    let (id_in, id_out, id_moon) = (b.id[inside], b.id[outside], b.id[moon]);
    b.refresh_parent_cache();
    assert_eq!(find_parent(&b, outside), Some(p), "test setup: parent");
    assert_eq!(find_parent(&b, moon), Some(outside), "test setup: moon");
    let bi = spawn::BinaryInfo {
        companion: c,
        period_days: 0.0,
        a_au: 20.0,
        ecc: 0.0,
        mass_ratio: 0.5,
        arch: spawn::BinaryArch::STypePrimary,
        a_crit_au: a_crit,
    };
    spawn::prune_binary_unstable_planets(&mut b, &bi);
    assert!(
        b.index_of_id(id_in).is_some(),
        "the stable planet was removed"
    );
    assert!(
        b.index_of_id(id_out).is_none(),
        "the scattered planet survived"
    );
    assert!(b.index_of_id(id_moon).is_none(), "its moon survived");
    assert_eq!(b.len(), 3, "both stars and the stable planet remain");
}

// ===========================================================================
// r — system-level realism passes (`spawn_ms_frame`, `orient_stellar_spins`)
// ===========================================================================

/// Angle in degrees between two vectors.
fn angle_deg(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let na = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let nb = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
    (dot / (na * nb)).clamp(-1.0, 1.0).acos().to_degrees()
}

/// Planets of host 0 (spawned, not moons): index list.
fn planets_of_primary(b: &Bodies) -> Vec<usize> {
    (0..b.len())
        .filter(|&i| {
            !b.dead[i]
                && b.kind[i] == BodyKind::Planet
                && b.origin[i] == BodyOrigin::Spawned
                && find_parent(b, i) == Some(0)
        })
        .collect()
}

/// Orbital angular momentum of planet `i` about host 0.
fn orbit_l(b: &Bodies, i: usize) -> [f64; 3] {
    let r = [b.x[i] - b.x[0], b.y[i] - b.y[0], b.z[i] - b.z[0]];
    let v = [b.vx[i] - b.vx[0], b.vy[i] - b.vy[0], b.vz[i] - b.vz[0]];
    let m = b.m[i];
    [
        m * (r[1] * v[2] - r[2] * v[1]),
        m * (r[2] * v[0] - r[0] * v[2]),
        m * (r[0] * v[1] - r[1] * v[0]),
    ]
}

/// The multiplicity laws fall with the number of planets and stay inside
/// their clamps: two-planet systems are several degrees hot, five-planet
/// systems sit at the Kepler-multi ~1.5°.
#[test]
fn r_multiplicity_laws_fall_with_planet_count() {
    assert!((inc_sigma_for_multiplicity(5) - INC_SIGMA_K5_DEG).abs() < 1e-12);
    assert!(inc_sigma_for_multiplicity(1) == inc_sigma_for_multiplicity(2));
    assert!(inc_sigma_for_multiplicity(2) > 5.0);
    for k in 2..15 {
        assert!(inc_sigma_for_multiplicity(k + 1) <= inc_sigma_for_multiplicity(k));
        assert!(chain_e_sigma(k + 1) <= chain_e_sigma(k));
    }
    assert!((chain_e_sigma(3) - CHAIN_E_SIGMA_K3).abs() < 1e-12);
    assert_eq!(chain_e_sigma(40), CHAIN_E_SIGMA_RANGE.0);
    assert_eq!(inc_sigma_for_multiplicity(40), INC_SIGMA_RANGE_DEG.0);
}

/// Spawned systems show the dichotomy: planets of two- and three-planet
/// systems scatter several times more about their invariable plane than those
/// of five-plus-planet systems.
#[test]
fn r_spawned_mutual_inclinations_fall_with_multiplicity() {
    let (mut low, mut high) = (Vec::new(), Vec::new());
    for seed in 1..=800u128 {
        let mut b = Bodies::with_capacity(30);
        spawn_system_opts_with(
            &mut b,
            30,
            seed * 7919,
            0.0,
            SpawnOptions {
                primary: PrimaryClass::SingleStar,
                age_gyr: Some(3.0),
            },
        );
        let ps = planets_of_primary(&b);
        if ps.len() < 2 {
            continue;
        }
        let mut l = [0.0; 3];
        for &i in &ps {
            let li = orbit_l(&b, i);
            l = [l[0] + li[0], l[1] + li[1], l[2] + li[2]];
        }
        let ms = ps
            .iter()
            .map(|&i| angle_deg(orbit_l(&b, i), l).powi(2))
            .sum::<f64>()
            / ps.len() as f64;
        match ps.len() {
            2 | 3 => low.push(ms),
            k if k >= 5 => high.push(ms),
            _ => {}
        }
    }
    assert!(
        low.len() >= 20 && high.len() >= 20,
        "{} / {}",
        low.len(),
        high.len()
    );
    let rms = |v: &[f64]| (v.iter().sum::<f64>() / v.len() as f64).sqrt();
    let (lo, hi) = (rms(&low), rms(&high));
    eprintln!("rms mutual inclination: 2-3 planets {lo:.2}°, 5+ planets {hi:.2}°");
    assert!(lo > 2.0 * hi, "2-3 planets {lo:.2}° vs 5+ planets {hi:.2}°");
    assert!((0.3..3.0).contains(&hi), "5+ planet spread {hi:.2}°");
}

/// The obliquity law: cool stars are aligned, hot-Jupiter hosts above the
/// Kraft break are broad, cool hot-Jupiter hosts are mostly realigned.
#[test]
fn r_stellar_obliquity_follows_the_kraft_break() {
    let frac_over = |teff: f64, hj: bool, deg: f64| {
        let n = 4000;
        (0..n)
            .filter(|&k| {
                stellar_obliquity_tilt(tilt_key(&[k as f64, teff]), teff, hj).0 > deg.to_radians()
            })
            .count() as f64
            / n as f64
    };
    let cool_field = frac_over(5600.0, false, 15.0);
    let cool_hj = frac_over(5600.0, true, 40.0);
    let hot_hj = frac_over(6600.0, true, 40.0);
    assert!(cool_field < 0.10, "cool field stars over 15°: {cool_field}");
    assert!(
        (0.08..0.20).contains(&cool_hj),
        "cool HJ hosts over 40°: {cool_hj}"
    );
    assert!(
        (0.35..0.55).contains(&hot_hj),
        "hot HJ hosts over 40°: {hot_hj}"
    );
}

/// A spawned host's spin follows its planets' plane (not the reference +z),
/// keeps its magnitude, and is tilted from that plane by a realistic amount.
#[test]
fn r_spawned_star_spin_follows_its_planets() {
    let mut angles = Vec::new();
    let mut tilted = 0;
    for seed in 1..=150u128 {
        let mut b = Bodies::with_capacity(30);
        spawn_system_opts_with(
            &mut b,
            30,
            seed * 104_729,
            0.0,
            SpawnOptions {
                primary: PrimaryClass::SingleStar,
                age_gyr: Some(3.0),
            },
        );
        let ps = planets_of_primary(&b);
        if ps.is_empty() {
            continue;
        }
        let mut l = [0.0; 3];
        for &i in &ps {
            let li = orbit_l(&b, i);
            l = [l[0] + li[0], l[1] + li[1], l[2] + li[2]];
        }
        let s = b.spin_vec(0);
        assert!(b.spin_mag(0) > 0.0, "seed {seed}: the host lost its spin");
        if s[0] != 0.0 || s[1] != 0.0 {
            tilted += 1;
        }
        angles.push(angle_deg(s, l));
    }
    angles.sort_by(f64::total_cmp);
    let median = angles[angles.len() / 2];
    assert!(
        tilted * 2 > angles.len(),
        "{tilted}/{} hosts tilted",
        angles.len()
    );
    assert!(
        (2.0..15.0).contains(&median),
        "median obliquity {median:.1}°"
    );
}

/// Birth flybys: the configured share of hosts, periastra in range, and the
/// Breslau truncation law (an equal-mass pass at 180 AU cuts at ~50 AU).
#[test]
fn r_birth_flyby_rate_and_truncation_law() {
    let n = 6000;
    let mut hits = 0;
    for k in 0..n {
        if let Some(f) = birth_flyby(M_SUN_ME, tilt_key(&[k as f64, 0.5])) {
            hits += 1;
            assert!((FLYBY_Q_MIN_AU..=FLYBY_Q_MAX_AU).contains(&f.q_au));
            let expect = 0.28 * f.q_au * (M_SUN_ME / f.m_pert).powf(0.32);
            assert!((f.r_trunc_au - expect).abs() < 1e-9 * expect);
        }
    }
    let frac = hits as f64 / n as f64;
    assert!((P_BIRTH_FLYBY - frac).abs() < 0.03, "flyby fraction {frac}");
    let r_equal = 0.28 * 180.0;
    assert!((45.0..55.0).contains(&r_equal));
}

/// The flyby kick leaves `FLYBY_E_AT_TRUNC · (a/r_t)^2.5` near the edge, keeps
/// `a` to second order, and leaves orbits well inside the edge untouched.
#[test]
fn r_flyby_excites_only_the_outer_disc() {
    let au = au_in_gm();
    let mut b = Bodies::with_capacity(4);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let flyby = BirthFlyby {
        q_au: 180.0,
        m_pert: M_SUN_ME,
        r_trunc_au: 50.0,
    };
    let fr = Frame {
        centre: (0.0, 0.0, 0.0, 0.0, M_SUN_ME),
        m_class_sun: 1.0,
        lum: 1.0,
        inner_au: 0.05,
        a_lo_au: 0.05,
        a_hi_au: f64::INFINITY,
        hj_floor_au: 0.005,
        occ_scale: 1.0,
        m_star: M_SUN_ME,
        age_gyr: 1.0,
        p_type: false,
    };
    let mut placed = Vec::new();
    for a_au in [5.0, 40.0, 50.0] {
        let a = a_au * au;
        let v = (G * (M_SUN_ME + 1.0) / a).sqrt();
        let i = b.push(a, 0.0, 0.0, v, 1.0, BodyKind::Planet);
        placed.push((i, 1.0, a_au));
    }
    excite_by_flyby(&mut b, &fr, &placed, &flyby, 7);
    let ecc = |b: &Bodies, i: usize| {
        let o = orbit_info(b, i, 0);
        (o.apo - o.peri) / (o.apo + o.peri)
    };
    assert!(ecc(&b, placed[0].0) < 1e-9, "5 AU was stirred");
    for &(i, _, a_au) in &placed[1..] {
        let want = FLYBY_E_AT_TRUNC * (a_au / 50.0f64).powf(2.5);
        let e = ecc(&b, i);
        assert!(
            (0.6 * want..1.6 * want).contains(&e),
            "a={a_au}: e {e} vs {want}"
        );
        let o = orbit_info(&b, i, 0);
        let a_new = 0.5 * (o.apo + o.peri) / au;
        assert!(
            (a_new / a_au - 1.0).abs() < 0.15,
            "a={a_au}: a moved to {a_new}"
        );
    }
}

/// Young giants are inflated along hot-start cooling tracks, and the pass
/// applies the factor to the radius through the density.
#[test]
fn r_young_giants_are_inflated() {
    let f = young_giant_radius_factor;
    assert!((1.3..1.5).contains(&f(0.01)), "10 Myr: {}", f(0.01));
    assert!((1.08..1.18).contains(&f(0.1)), "100 Myr: {}", f(0.1));
    assert!((1.0..1.05).contains(&f(1.0)), "1 Gyr: {}", f(1.0));
    assert_eq!(f(4.5), 1.0);
    assert_eq!(f(10.0), 1.0);
    for t in [0.005, 0.01, 0.05, 0.2, 1.0, 3.0] {
        assert!(f(t) >= f(t * 1.5));
    }
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let i = b.push(1000.0, 0.0, 0.0, 1.0, 318.0, BodyKind::Planet);
    b.bulk_density[i] = 1.33;
    b.r[i] = b.radius_now(i);
    let r_old = b.r[i];
    inflate_young_giants(&mut b, &[(i, 318.0, 5.0)], 0.01);
    assert!((b.r[i] / r_old - f(0.01)).abs() < 1e-9);
}
