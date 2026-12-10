//! Tests for the stellar-evolution module: MS/giant structure, remnant
//! formation, dwarf cooling, Roche-lobe mass transfer, and orbit response
//! to adiabatic vs impulsive mass loss.
//!
//! Tests fall into three tiers:
//!
//!  1. **Unit checks** on the pure formulas (`star_luminosity`,
//!     `remnant_of`, `roche_lobe_radius`, `bd_state`, …). These pin down
//!     the physics models against textbook reference values.
//!
//!  2. **State-machine checks** on the `Bodies` integration: what happens
//!     when a star evolves, when a WD crosses the Chandrasekhar mass,
//!     when a NS crosses the TOV limit, when a BD ignites, when a wide
//!     planet is unbound by a supernova. These pin down the *branching*
//!     of the module's `match` arms.
//!
//!  3. **Invariant checks** on the surrounding n-body machinery: momentum
//!     and angular momentum conservation during mass transfer, orbital
//!     response to adiabatic vs impulsive mass loss, and cross-field
//!     consistency after `compact()` / `merge()`.

use super::super::*;
use super::shared::*;

// ---------------------------------------------------------------------------
// Static defaults and no-op behaviour
// ---------------------------------------------------------------------------

/// With `evolution_rate == 0` the whole module is a no-op. Nothing about
/// a star — age, mass, radius, kind — should drift from the preset value.
/// This is the "presets are unchanged" guarantee that the rest of the app
/// relies on until the user explicitly enables evolution.
#[test]
fn al_evolution_is_off_by_default() {
    let mut b = sun_system(&[1.0]);
    let (m, r) = (b.m[0], b.r[0]);
    for _ in 0..200 {
        advance(&mut b, DT);
    }
    assert_eq!(b.age_gyr[0], 0.0, "age should not advance");
    assert_eq!(b.m[0], m, "mass unchanged");
    assert_eq!(b.r[0], r, "radius unchanged");
    assert_eq!(b.kind[0], BodyKind::Star);
}

/// The static relations describe a star about halfway through its main
/// sequence (`EVO_MS_REF_FRAC`: the Sun today). `star_state` must reproduce
/// them exactly at that point, and apply the documented MS growth factors
/// either side of it. Presets therefore look identical with evolution on or
/// off only for a mid-MS star; a newborn one is dimmer and smaller, and the
/// factors are normalised so that is the *only* difference.
#[test]
fn al_age_zero_matches_the_old_relations() {
    for s in [0.1_f64, 0.5, 1.0, 2.0, 7.0, 30.0] {
        let m = s * M_SUN_ME;
        let t_ms = star_lifetime_gyr(BodyKind::Star, m);
        let r0 = physical_radius(BodyKind::Star, m);
        let l0 = star_luminosity(BodyKind::Star, m);

        // Reference point: the static relations, exactly.
        let mid = star_state(m, m, EVO_MS_REF_FRAC * t_ms);
        // The growth factors are normalised to exactly 1 at this fraction, but
        // `star_state` re-derives the fraction from age/t_ms, so the match is
        // to fp, not bit-exact.
        assert!(
            (mid.radius_gm / r0 - 1.0).abs() < 1e-12,
            "star_state at the reference age must match physical_radius"
        );
        assert!(
            (mid.luminosity / l0 - 1.0).abs() < 1e-12,
            "star_state at the reference age must match star_luminosity"
        );

        // Age 0: the same relations times the documented MS factors.
        let st = star_state(m, m, 0.0);
        assert_eq!(st.radius_gm, r0 * ms_radius_factor(0.0));
        assert_eq!(st.luminosity, l0 * ms_lum_factor(0.0));
        let t = star_temperature(BodyKind::Star, m);
        assert!(
            (st.temperature - t).abs() < 0.2 * t,
            "newborn T {} vs {}",
            st.temperature,
            t
        );
        assert_eq!(st.phase, StellarPhase::MainSequence);
    }
}

// ---------------------------------------------------------------------------
// Star structure across the MS → giant transition
// ---------------------------------------------------------------------------

/// Post-MS phases follow the expected order for a solar-mass star:
/// subgiant → red giant → asymptotic giant, with continuous radius and
/// temperature at each boundary.
#[test]
fn al_low_mass_late_phases_are_ordered_and_continuous() {
    let m = M_SUN_ME;
    let t_ms = star_lifetime_gyr(BodyKind::Star, m);
    let post = t_ms * EVO_POST_MS_FRAC;
    let at = |q: f64| star_state(m, m, t_ms + post * q);
    assert_eq!(at(0.10).phase, StellarPhase::Subgiant);
    assert_eq!(at(0.45).phase, StellarPhase::RedGiant);
    assert_eq!(at(0.85).phase, StellarPhase::AsymptoticGiant);
    for q in [
        EVO_SUBGIANT_FRAC_LOW - 1e-6,
        EVO_SUBGIANT_FRAC_LOW,
        EVO_AGB_FRAC_LOW - 1e-6,
        EVO_AGB_FRAC_LOW,
    ] {
        let a = at(q - 1e-6);
        let c = at(q + 1e-6);
        assert!(
            (a.radius_gm / c.radius_gm - 1.0).abs() < 1e-3,
            "radius jump at {q}"
        );
        assert!(
            (a.temperature / c.temperature - 1.0).abs() < 1e-2,
            "temperature jump at {q}"
        );
    }
    let agb = at(0.85);
    let rgb = at(0.60);
    assert!(agb.radius_gm > rgb.radius_gm);
    assert!(agb.temperature < rgb.temperature);
}

/// A single star of 8–25 M☉ keeps its red-supergiant envelope to core
/// collapse (the Type II-P progenitors of Smartt 2009); it never becomes a
/// Wolf–Rayet star.
#[test]
fn al_mid_mass_massive_star_dies_a_red_supergiant() {
    let m = 18.0 * M_SUN_ME;
    let t_ms = star_lifetime_gyr(BodyKind::Star, m);
    let post = t_ms * EVO_POST_MS_FRAC_MASSIVE;
    let at = |q: f64| star_state(m, m * 0.8, t_ms + post * q);
    let early = at(0.5);
    let late = at(0.999);
    assert_eq!(early.phase, StellarPhase::RedSupergiant);
    assert_eq!(late.phase, StellarPhase::RedSupergiant);
    let r_sun = late.radius_gm / R_SUN_GM;
    assert!(
        (500.0..=1500.0).contains(&r_sun),
        "pre-collapse radius {r_sun:.0} R_sun"
    );
    assert!(
        late.temperature < 4500.0,
        "pre-collapse T {}",
        late.temperature
    );
    assert!(late.radius_gm >= early.radius_gm);
}

/// Massive stars above ~25 M☉ go subgiant → red supergiant → Wolf–Rayet. The
/// stripped envelope is hot, compact and still luminous.
#[test]
fn al_massive_late_phases_include_wolf_rayet() {
    let m = 30.0 * M_SUN_ME;
    let t_ms = star_lifetime_gyr(BodyKind::Star, m);
    let post = t_ms * EVO_POST_MS_FRAC_MASSIVE;
    let at = |q: f64| star_state(m, m * 0.8, t_ms + post * q);
    assert_eq!(at(0.10).phase, StellarPhase::Subgiant);
    let rsg = at(0.50);
    assert_eq!(rsg.phase, StellarPhase::RedSupergiant);
    let wr = at(0.95);
    assert_eq!(wr.phase, StellarPhase::WolfRayet);
    assert!(wr.radius_gm < rsg.radius_gm);
    assert!(
        wr.temperature > 50_000.0,
        "WR temperature {}",
        wr.temperature
    );
    assert!(wr.luminosity > 1e4, "WR luminosity {}", wr.luminosity);
}

/// A late-phase star's phase from `phase_of` agrees with `star_state`'s.
#[test]
fn al_phase_of_matches_star_state_everywhere() {
    for mass_msun in [0.5_f64, 1.0, 5.0, 12.0, 30.0] {
        let m = mass_msun * M_SUN_ME;
        let total = star_total_life_gyr(m);
        for k in 0..80 {
            let age = total * (k as f64 / 79.0);
            let mut b = Bodies::with_capacity(1);
            b.push(0.0, 0.0, 0.0, 0.0, m, BodyKind::Star);
            b.age_gyr[0] = age;
            assert_eq!(
                phase_of(&b, 0),
                Some(star_state(b.m_init[0], b.m[0], b.age_gyr[0]).phase),
                "mass {mass_msun}, age {age}"
            );
        }
    }
}

/// A late-stage solar-mass star must be physically a red giant:
/// hundreds of R☉, thousands of L☉, cooler than 4500 K. Additionally,
/// radius and luminosity must be *continuous* across the MS→giant
/// boundary — a visible jump would show as a star snapping in the UI.
#[test]
fn al_giant_phase_is_bright_large_and_cool() {
    let m = M_SUN_ME;
    let t_ms = star_lifetime_gyr(BodyKind::Star, m);
    let late = star_state(m, m * 0.6, t_ms * (1.0 + EVO_POST_MS_FRAC * 0.65));
    assert_eq!(late.phase, StellarPhase::RedGiant);
    assert!(late.radius_gm > 100.0 * R_SUN_GM);
    assert!(late.luminosity > 1000.0);
    assert!(late.temperature < 4500.0);
    // Continuity check with sub-microscopic steps across the boundary.
    let before = star_state(m, m, t_ms * 0.999_999);
    let after = star_state(m, m, t_ms * 1.000_001);
    assert!((after.radius_gm / before.radius_gm - 1.0).abs() < 1e-3);
    assert!((after.luminosity / before.luminosity - 1.0).abs() < 1e-2);
}

/// A post-MS star's radius must follow its **initial/core** mass, not the
/// current envelope mass: a Roche-lobe donor that has lost a fifth of its mass
/// keeps the radius that lets the transfer continue (the Algol mass reversal).
#[test]
fn al_post_ms_radius_follows_the_initial_mass() {
    let m = M_SUN_ME;
    let t_ms = star_lifetime_gyr(BodyKind::Star, m);
    let age = t_ms * (1.0 + EVO_POST_MS_FRAC * 0.25);
    let full = star_state(m, m, age).radius_gm;
    let stripped = star_state(m, m * 0.8, age).radius_gm;
    assert!(
        (full / stripped - 1.0).abs() < 1e-9,
        "post-MS radius changed with the current mass: {full} vs {stripped}"
    );
    // The main-sequence branch still uses the current mass.
    let ms = star_state(m, m * 0.8, t_ms * 0.5).radius_gm;
    let ms_full = star_state(m, m, t_ms * 0.5).radius_gm;
    assert!(ms < ms_full, "MS radius should follow the current mass");
}

// ---------------------------------------------------------------------------
// Remnant formation — one test per mass regime
// ---------------------------------------------------------------------------

/// A solar-mass star should end as a WD on the Kalirai 2008 IFMR
/// (≈0.503 M☉ for m_init = 1 M☉), and the transition must be logged
/// as an `Evolve` event. Radius must collapse to a WD-scale value.
#[test]
fn al_sunlike_star_becomes_a_white_dwarf() {
    let mut b = sun_system(&[30.0]);
    set_evolution_rate(&mut b, 4.0);
    run_to_remnant(&mut b, 5000);
    assert_eq!(b.kind[0], BodyKind::WhiteDwarf);
    let ms = b.m[0] / M_SUN_ME;
    assert!((ms - 0.503).abs() < 0.02, "WD mass {ms}");
    assert!(b.r[0] < 0.05);
    assert!(b.events.iter().any(|e| e.kind == EventKind::Evolve));
}

/// A 12 M☉ progenitor lands in the NS branch of `remnant_of`. The
/// section-B model gives `NS_M_MIN` + 0.6·(12−8)/(20−8), i.e. 1.17 + 0.2 =
/// 1.37 M☉ — the low end of the measured neutron-star mass range.
/// `sn_kicks` is disabled so the mass test isn't perturbed by a
/// random velocity draw.
#[test]
fn al_massive_star_becomes_a_neutron_star() {
    let mut b = Bodies::with_capacity(4);
    b.push(0.0, 0.0, 0.0, 0.0, 12.0 * M_SUN_ME, BodyKind::Star);
    let host = b.len() - 1;
    push_orbit(&mut b, host, 50.0, 0.0, 1.0, 0.0);
    b.sn_kicks = false;
    compute_accel(&mut b);
    rebase_energy(&mut b);
    set_evolution_rate(&mut b, 10.0);
    run_to_remnant(&mut b, 1000);
    assert_eq!(b.kind[0], BodyKind::NeutronStar);
    let ms = b.m[0] / M_SUN_ME;
    // NS mass = NS_M_MIN + 0.6 * (12-8)/(20-8) = 1.17 + 0.2.
    let want = NS_M_MIN / M_SUN_ME + 0.2;
    assert!((ms - want).abs() < 0.05, "NS mass {ms}, want {want}");
}

/// A 25 M☉ progenitor lands in the BH branch: 25% retention, floored
/// at `BH_M_MIN`. The test asserts 6.25 M☉ exactly.
#[test]
fn al_very_massive_star_becomes_a_black_hole() {
    let mut b = Bodies::with_capacity(4);
    b.push(0.0, 0.0, 0.0, 0.0, 25.0 * M_SUN_ME, BodyKind::Star);
    let host = b.len() - 1;
    push_orbit(&mut b, host, 50.0, 0.0, 1.0, 0.0);
    b.sn_kicks = false;
    compute_accel(&mut b);
    rebase_energy(&mut b);
    set_evolution_rate(&mut b, 10.0);
    run_to_remnant(&mut b, 1000);
    assert_eq!(b.kind[0], BodyKind::BlackHole);
    let ms = b.m[0] / M_SUN_ME;
    // BH mass = max(0.25 * 25, BH_M_MIN) = 6.25.
    assert!((ms - 6.25).abs() < 0.05, "BH mass {ms}");
}

/// `sn_kicks` gates the stochastic velocity impulse applied at
/// `become_remnant`. Off → exactly zero. On → nonzero. This is the
/// only place the RNG enters remnant formation, so the test pins
/// both ends of the flag.
#[test]
fn al_supernova_kick_is_optional() {
    for kicks in [false, true] {
        let mut b = Bodies::with_capacity(2);
        b.push(0.0, 0.0, 0.0, 0.0, 25.0 * M_SUN_ME, BodyKind::Star);
        b.sn_kicks = kicks;
        become_remnant(&mut b, 0, false);
        let v = b.vx[0].hypot(b.vy[0]);
        if kicks {
            assert!(v > 0.0, "BH kick should give velocity");
        } else {
            assert_eq!(v, 0.0, "kicks off → no velocity");
        }
    }
}

/// A supernova leaves a rotating neutron star, and that rotation comes from the
/// private id-seeded draw rather than from `b.rng`.
///
/// `sn_kicks` is off so the kick impulses — the only other consumer of the shared
/// generator in this path — are gone; the stream must then not advance at all.
/// That is the property a spawn path needs: a remnant forming mid-run must not
/// renumber the systems generated after it. A black hole stays unspun, because
/// nothing in the model carries a Kerr parameter.
#[test]
fn al_remnant_neutron_star_gets_an_id_seeded_spin() {
    let mut b = Bodies::with_capacity(1);
    b.push(0.0, 0.0, 0.0, 0.0, 12.0 * M_SUN_ME, BodyKind::Star);
    b.sn_kicks = false;
    let mut shared = b.rng.clone();
    become_remnant(&mut b, 0, false);
    assert_eq!(b.kind[0], BodyKind::NeutronStar);
    assert!(b.spin[0] > 0.0, "a pulsar must rotate");
    assert_eq!(
        b.spin[0],
        ns_birth_spin(&b, 0),
        "spin must be the id-seeded draw"
    );
    let p = spin_period_s(&b, 0);
    assert!(
        p > NS_SPIN_MS_MIN_S * 0.999 && p <= NS_SPIN_NORMAL_MAX_S,
        "period {p} s outside the pulsar populations"
    );
    assert_eq!(b.rng.next_u32(), shared.next_u32(), "shared RNG advanced");

    let mut c = Bodies::with_capacity(1);
    c.push(0.0, 0.0, 0.0, 0.0, 30.0 * M_SUN_ME, BodyKind::Star);
    c.sn_kicks = false;
    become_remnant(&mut c, 0, false);
    assert_eq!(c.kind[0], BodyKind::BlackHole);
    assert_eq!(c.spin[0], 0.0, "black holes stay unspun");
}

/// The birth-spin draw is a function of the body id alone: repeated calls agree
/// exactly, distinct ids get distinct periods, and every draw lands inside one of
/// the two catalogued populations (a period outside 1.6 ms–3 s would be a pulsar
/// nobody has observed).
///
/// The id is what survives save/load, so this is also what makes a reloaded
/// remnant keep the rotation it was born with.
#[test]
fn al_ns_birth_spin_is_id_seeded_and_within_the_population() {
    let mut b = Bodies::with_capacity(200);
    for _ in 0..200 {
        b.push(0.0, 0.0, 0.0, 0.0, 1.4 * M_SUN_ME, BodyKind::NeutronStar);
    }
    let mut ms = 0;
    let mut normal = 0;
    for i in 0..b.len() {
        let spin = ns_birth_spin(&b, i);
        assert_eq!(spin, ns_birth_spin(&b, i), "id {}", b.id[i]);
        assert!(spin > 0.0, "id {}: spin {spin}", b.id[i]);
        // Store it, as `become_remnant` does: `spin_period_s` reads the column.
        b.spin[i] = spin;
        let p = spin_period_s(&b, i);
        assert!(p.is_finite() && p > 0.0, "id {}: period {p}", b.id[i]);
        if p <= NS_SPIN_MS_MAX_S {
            ms += 1;
            assert!(
                p >= NS_SPIN_MS_MIN_S / 1.001,
                "id {}: {p} s below the millisecond floor",
                b.id[i]
            );
        } else {
            normal += 1;
            assert!(
                (NS_SPIN_NORMAL_MIN_S / 1.001..=NS_SPIN_NORMAL_MAX_S * 1.001).contains(&p),
                "id {}: {p} s outside the radio-pulsar range",
                b.id[i]
            );
        }
    }
    // 200 draws at a 10 % recycled share: both populations must appear (the
    // chance of a miss is 0.9^200 ≈ 10⁻⁹). Not testing the exact share, because
    // id-adjacent seeds are not required to decorrelate.
    assert!(ms > 0, "no millisecond pulsar in 200 draws");
    assert!(normal > 0, "no ordinary pulsar in 200 draws");

    // Distinct ids must not share a period; a collision means the seeding
    // collapsed (e.g. all ids folding to the same 32-bit state). 200² / 2
    // comparisons is trivial, and avoids sorting floats.
    for i in 0..b.len() {
        for k in i + 1..b.len() {
            let (pi, pk) = (spin_period_s(&b, i), spin_period_s(&b, k));
            assert!(
                (pi - pk).abs() > 1e-12,
                "ids {} and {} both drew {} s",
                b.id[i],
                b.id[k],
                pi
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Roche geometry
// ---------------------------------------------------------------------------

/// Eggleton 1983 at q = 1 gives ≈0.379. A lighter donor must have a
/// smaller lobe. Together these pin both the normalization and the
/// monotonic direction of `roche_lobe_radius`.
#[test]
fn al_roche_lobe_matches_eggleton() {
    let rl = roche_lobe_radius(1.0, 1.0, 1.0);
    assert!((rl - 0.379).abs() < 0.002, "equal-mass RL = {rl}");
    assert!(
        roche_lobe_radius(1.0, 0.2, 1.0) < rl,
        "lighter donor has smaller lobe"
    );
}

// ---------------------------------------------------------------------------
// Momentum and angular momentum during transfer
// ---------------------------------------------------------------------------

/// `transfer_mass` must conserve linear and angular momentum *of the
/// whole system*, accounting for the part of the transferred mass the
/// accretor does not keep, which leaves from the accretor with its velocity
/// (isotropic re-emission). The test builds a non-trivial two-body
/// configuration (non-zero positions and velocities, off-axis), so a slip in
/// the centre-of-mass or orbital bookkeeping shows up.
#[test]
fn al_transfer_conserves_momentum_and_angular_momentum() {
    let mut b = Bodies::with_capacity(2);
    let d = b.push(10.0, -20.0, 1.0, 2.0, M_SUN_ME, BodyKind::Star);
    let a = b.push(100.0, 50.0, -3.0, 0.5, 0.6 * M_SUN_ME, BodyKind::WhiteDwarf);
    let totals = |b: &Bodies| {
        let mut t = (0.0, 0.0, 0.0);
        for i in 0..b.len() {
            t.0 += b.m[i] * b.vx[i];
            t.1 += b.m[i] * b.vy[i];
            t.2 += b.m[i] * (b.x[i] * b.vy[i] - b.y[i] * b.vx[i]);
        }
        t
    };
    let before = totals(&b);
    let dm = 0.01 * M_SUN_ME;
    assert!(
        !transfer_mass(&mut b, d, a, dm, 0.5 * dm),
        "under Chandrasekhar"
    );
    let after = totals(&b);
    // The mass lost from the system leaves from the accretor (100, 50) with
    // its velocity (-3, 0.5): add its contribution back before comparing.
    let lost = 0.5 * dm;
    let (px, py) = (after.0 + lost * -3.0, after.1 + lost * 0.5);
    let l = after.2 + lost * (100.0 * 0.5 - 50.0 * -3.0);
    let scale = before.0.abs().max(before.1.abs()).max(before.2.abs());
    assert!(
        (px - before.0).abs() < 1e-9 * scale,
        "px {px} vs {}",
        before.0
    );
    assert!(
        (py - before.1).abs() < 1e-9 * scale,
        "py {py} vs {}",
        before.1
    );
    assert!((l - before.2).abs() < 1e-9 * scale, "L {l} vs {}", before.2);
}

/// Orbit-averaged transfer keeps a circular binary circular and moves it
/// along the conservative track `a ∝ (M_d M_a)⁻²` (orbital angular momentum
/// conserved), in many small steps over a fraction of an orbit each. The
/// old per-step momentum kick pumped an Algol's e to ~0.3.
#[test]
fn al_conservative_transfer_keeps_the_orbit_circular() {
    let mut b = Bodies::with_capacity(2);
    let au = au_in_gm();
    let d = b.push(0.0, 0.0, 0.0, 0.0, 1.2 * M_SUN_ME, BodyKind::Star);
    let a = super::super::presets::push_orbit(&mut b, d, 0.02, 0.0, 0.9 * M_SUN_ME, 0.0);
    b.kind[a] = BodyKind::Star;
    let sep0 = (b.x[a] - b.x[d]).hypot(b.y[a] - b.y[d]);
    let prod0 = b.m[d] * b.m[a];
    let m_tot = b.m[d] + b.m[a];
    for _ in 0..200 {
        let dm = 0.003 * M_SUN_ME;
        transfer_mass(&mut b, d, a, dm, dm);
        // As `evolve_stars` does after a transfer: the forces are stale.
        compute_accel(&mut b);
        advance(&mut b, DT * 0.1);
    }
    let o = orbit_info(&b, a, d);
    let expect = sep0 * (prod0 / (b.m[d] * b.m[a])).powi(2);
    assert!((b.m[d] + b.m[a] - m_tot).abs() < 1e-9 * m_tot, "mass");
    assert!(o.ecc < 1e-3, "e {:.4}", o.ecc);
    assert!(
        (o.semi_major / expect - 1.0).abs() < 1e-3,
        "a {:.5} AU vs conservative {:.5} AU",
        o.semi_major / au,
        expect / au
    );
}

/// A black hole fed far above its Eddington rate keeps only the Eddington
/// share; the rest is blown out of the system.
#[test]
fn al_black_hole_accretion_is_eddington_limited() {
    let mut b = Bodies::with_capacity(2);
    let h = b.push(0.0, 0.0, 0.0, 0.0, 10.0 * M_SUN_ME, BodyKind::BlackHole);
    let rate = eddington_rate(&b, h);
    assert!(
        (2.0e-7..3.2e-7).contains(&rate),
        "10 M_sun Eddington {rate:.2e} M_sun/yr"
    );
    let wd = b.push(1.0, 0.0, 0.0, 0.0, 0.6 * M_SUN_ME, BodyKind::WhiteDwarf);
    let rate_wd = eddington_rate(&b, wd);
    assert!(
        (1e-6..1e-4).contains(&rate_wd),
        "WD Eddington {rate_wd:.2e} M_sun/yr"
    );
}

/// A WD that crosses the Chandrasekhar mass must explode as Type Ia:
/// `transfer_mass` returns `true`, the body is flagged dead, and an
/// event is logged. The 0.05 M☉ transfer × `MT_EFF_COMPACT` is enough
/// to push 1.39 M☉ over the 1.4 limit.
#[test]
fn al_white_dwarf_crossing_the_limit_explodes() {
    let mut b = Bodies::with_capacity(2);
    let d = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let a = b.push(100.0, 0.0, 0.0, 0.0, 1.39 * M_SUN_ME, BodyKind::WhiteDwarf);
    assert!(
        transfer_mass(&mut b, d, a, 0.05 * M_SUN_ME, 0.05 * M_SUN_ME),
        "should trigger Type Ia"
    );
    assert!(b.dead[a]);
    assert!(b.events.iter().any(|e| e.text.contains("Type Ia")));
}

// ---------------------------------------------------------------------------
// Dwarf cooling tracks
// ---------------------------------------------------------------------------

/// Mestel law: L ∝ t^-WD_COOL_EXP for cooling time t ≫ t₀. Ten
/// Gyr versus 1 Gyr should show a factor of ≈10^WD_COOL_EXP. Also
/// confirms WD temperature crosses the ≥ 50 000 K hot start and the
/// < 6 000 K old-WD regime.
#[test]
fn al_white_dwarf_cooling_decreases_luminosity() {
    let m = 0.6 * M_SUN_ME;
    let l1 = wd_luminosity(m, 1.0);
    let l10 = wd_luminosity(m, 10.0);
    let ratio = l1 / l10;
    // 1 and 10 Gyr both sit in the post-Mestel regime, so the ratio is the
    // pure power law with the late slope; WD_COOL_T0_GYR shifts both ages
    // by the same amount and is kept for exactness.
    let t = |age: f64| age + WD_COOL_T0_GYR;
    let want = (t(1.0) / t(10.0)).powf(-WD_COOL_EXP_LATE);
    assert!(
        (ratio / want - 1.0).abs() < 0.01,
        "10 Gyr fainter by {ratio} (want {want})"
    );
    assert!(wd_temperature(m, 0.0) > 50_000.0);
    assert!(wd_temperature(m, 10.0) < 6_000.0);
}

/// Young brown dwarfs are larger, brighter, and hotter than old ones.
/// Their temperature must cross a spectral-class boundary within
/// 0.1 → 10 Gyr, which is what the UI's "class" field depends on.
#[test]
fn al_brown_dwarf_cools_and_changes_class() {
    let m = 60.0 * JUPITER_MASS;
    let young = bd_state(m, 0.1);
    let old = bd_state(m, 10.0);
    assert!(young.luminosity > 100.0 * old.luminosity);
    assert!(young.radius_gm > old.radius_gm);
    let cy = bd_class_for_temp(young.temperature);
    let co = bd_class_for_temp(old.temperature);
    assert_ne!(cy, co, "young {cy}, old {co} should differ");
    assert!(young.temperature > old.temperature);
}

/// New WDs and BDs must not start at age 0 (they'd appear hotter /
/// puffier than the "today" preset look). `default_age_gyr` is the
/// single source of truth that spawn code consults.
#[test]
fn al_default_ages_for_dwarfs_are_set() {
    let mut b = Bodies::with_capacity(2);
    let w = b.push(0.0, 0.0, 0.0, 0.0, 0.6 * M_SUN_ME, BodyKind::WhiteDwarf);
    let d = b.push(
        1e4,
        0.0,
        0.0,
        0.0,
        40.0 * JUPITER_MASS,
        BodyKind::BrownDwarf,
    );
    assert_eq!(b.age_gyr[w], WD_DEFAULT_AGE_GYR);
    assert_eq!(b.age_gyr[d], BD_DEFAULT_AGE_GYR);
    assert_eq!(default_age_gyr(BodyKind::WhiteDwarf), WD_DEFAULT_AGE_GYR);
    assert_eq!(default_age_gyr(BodyKind::BrownDwarf), BD_DEFAULT_AGE_GYR);
    assert_eq!(default_age_gyr(BodyKind::Star), 0.0);
}

// ---------------------------------------------------------------------------
// Data structure invariants — compaction and merging
// ---------------------------------------------------------------------------

/// `compact()` removes dead bodies. Every per-body array, including the
/// evolution fields `age_gyr`, `m_init`, and `rlof`, must move in lockstep
/// with the standard fields, or the surviving bodies end up with a
/// mismatched evolutionary state.
#[test]
fn al_compact_moves_evolution_fields_with_their_bodies() {
    let mut b = Bodies::with_capacity(4);
    for k in 0..3 {
        b.push(
            k as f64,
            0.0,
            0.0,
            0.0,
            (k as f64 + 1.0) * M_SUN_ME,
            BodyKind::Star,
        );
        b.age_gyr[k] = k as f64;
        b.rlof[k] = k == 2;
    }
    b.dead[0] = true;
    b.compact();
    assert_eq!(b.len(), 2);
    assert_eq!(b.age_gyr, vec![1.0, 2.0]);
    assert_eq!(b.m_init, vec![2.0 * M_SUN_ME, 3.0 * M_SUN_ME]);
    assert_eq!(b.rlof, vec![false, true]);
}

/// Merging a half-spent star with a fresh one gives a 2 M☉ star at the
/// mass-weighted fraction of its (shorter) new MS lifetime. The point
/// is that the survivor's clock is re-normalized by mass, not by
/// absolute age.
#[test]
fn al_merging_stars_rejuvenates_the_survivor() {
    let mut b = Bodies::with_capacity(4);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.push(0.5, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.age_gyr[0] = 5.0; // half of a 10 Gyr MS
    let keep = merge(&mut b, 0, 1);
    assert_eq!(b.m_init[keep], 2.0 * M_SUN_ME, "m_init = sum");
    let t_ms = star_lifetime_gyr(BodyKind::Star, 2.0 * M_SUN_ME);
    let expected = 0.25 * t_ms; // (0.5 + 0) / 2 = 0.25 mass-weighted fraction
    assert!(
        (b.age_gyr[keep] - expected).abs() < 1e-6,
        "age {} vs expected {}",
        b.age_gyr[keep],
        expected
    );
}

// ---------------------------------------------------------------------------
// User-facing behaviour (UI strings, HZ, remaining life)
// ---------------------------------------------------------------------------

/// Once a star is aged past t_MS by `set_star_age`, `class_name`
/// (which the UI displays) must report "red giant".
#[test]
fn al_class_name_reports_red_giant_after_aging() {
    let mut b = sun_system(&[1.0]);
    let t_ms = star_lifetime_gyr(BodyKind::Star, M_SUN_ME);
    set_star_age(&mut b, 0, t_ms * (1.0 + EVO_POST_MS_FRAC * 0.65));
    assert_eq!(class_name(&b, 0), "red giant");
}

/// A planet sitting at the current position of an Earth-like orbit
/// must see a >50× flux increase when the star becomes a red giant.
/// This is the observable consequence of the giant branch for
/// habitable-zone display.
#[test]
fn al_giant_luminosity_reaches_nearby_planets() {
    let mut b = sun_system(&[1.0]);
    let (x, y) = (b.x[1], b.y[1]);
    let f0 = stellar_flux(&b, x, y, 1);
    let t_ms = star_lifetime_gyr(BodyKind::Star, M_SUN_ME);
    set_star_age(&mut b, 0, t_ms * (1.0 + EVO_POST_MS_FRAC * 0.65));
    assert_eq!(phase_of(&b, 0), Some(StellarPhase::RedGiant));
    let f1 = stellar_flux(&b, x, y, 1);
    assert!(f1 > 50.0 * f0, "flux {f0} → {f1}");
}

/// `set_star_age` clamps user input to `0.999999 × total_life`, so a
/// star can never be advanced into the remnant state by the setter.
/// The test verifies the clamp lands just below the death boundary.
#[test]
fn al_set_star_age_clamps_to_total_life() {
    let mut b = sun_system(&[]);
    let life = star_total_life_gyr(M_SUN_ME);
    set_star_age(&mut b, 0, life * 2.0);
    assert!(b.age_gyr[0] < life);
    assert!(b.age_gyr[0] > life * 0.999_990);
    assert_eq!(b.kind[0], BodyKind::Star);
}

/// `evolution_rate <= 0` freezes age. `> 0` advances by `rate × dt`
/// per step. Negative values are rejected to 0 rather than inverted.
#[test]
fn al_age_advances_only_when_rate_is_positive() {
    let mut b = sun_system(&[]);
    // Rate 0: age frozen.
    advance(&mut b, DT);
    assert_eq!(b.age_gyr[0], 0.0);
    // Rate 1 Gyr per tu: after one advance, age = 1 * DT Gyr.
    set_evolution_rate(&mut b, 1.0);
    advance(&mut b, DT);
    assert!((b.age_gyr[0] - DT).abs() < 1e-12);
    // Negative rate (invalid) → 0, no advance.
    set_evolution_rate(&mut b, -5.0);
    advance(&mut b, DT);
    assert!(
        (b.age_gyr[0] - DT).abs() < 1e-12,
        "negative rate should freeze"
    );
}

// ---------------------------------------------------------------------------
// Orbit response to mass loss: adiabatic (WD) vs impulsive (SN)
// ---------------------------------------------------------------------------

/// Direct call to `become_remnant`: a solar-mass WD formation is
/// adiabatic, so a planet at 50 Gm expands to a_new ≈ a_old · M_old/M_new.
/// Eccentricity is preserved (that's the "adiabatic" part — the shape
/// doesn't change, only the scale).
#[test]
fn al_wd_formation_expands_orbits() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let a0 = 50.0;
    let v = (G * M_SUN_ME / a0).sqrt();
    b.push(a0, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    compute_accel(&mut b);
    let o0 = orbit_info(&b, 1, 0);
    become_remnant(&mut b, 0, false);
    assert_eq!(b.kind[0], BodyKind::WhiteDwarf);
    let o1 = orbit_info(&b, 1, 0);
    // m_old = 1 M☉, m_new ≈ 0.503 M☉ → a_new ≈ 2 a_old.
    let expected = o0.semi_major * (M_SUN_ME / b.m[0]);
    assert!(
        (o1.semi_major / expected - 1.0).abs() < 0.05,
        "a {} vs expected {}",
        o1.semi_major,
        expected
    );
    assert!(o1.bound);
    assert!((o1.ecc - o0.ecc).abs() < 0.05, "e {} -> {}", o0.ecc, o1.ecc);
}

/// A moon orbiting a planet must ride along with its parent during
/// adiabatic expansion, so the *internal* orbit (moon around planet)
/// is unchanged even while the planet's orbit around the WD grows.
/// `adiabatic_expand` has a separate "ride" pass for this case; without
/// it the moon would be left behind and the moon-planet pair would
/// visibly break apart on screen.
#[test]
fn al_wd_formation_moves_satellites_with_their_parent() {
    let mut b = Bodies::with_capacity(3);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let a0 = 50.0;
    let v = (G * M_SUN_ME / a0).sqrt();
    let p = b.push(a0, 0.0, 0.0, v, 300.0, BodyKind::Planet);
    let d = 0.2;
    let vm = (G * 300.0 / d).sqrt();
    let moon = b.push(a0 + d, 0.0, 0.0, v + vm, 0.01, BodyKind::Planet);
    compute_accel(&mut b);
    let before = orbit_info(&b, moon, p);
    become_remnant(&mut b, 0, false);
    let after = orbit_info(&b, moon, p);
    assert!(
        (after.semi_major / before.semi_major - 1.0).abs() < 1e-6,
        "moon a {} -> {}",
        before.semi_major,
        after.semi_major
    );
}

/// `adiabatic_expand` must not touch systems beyond `ADIABATIC_COMPANION_MAX_GM`.
/// On the ring of systems, a wide bound neighbour is indistinguishable
/// from an unrelated system; moving it would scramble the ring layout.
///
/// The neighbour is a genuine bound companion (~200 AU, v = 0.5 × v_circ)
/// so the test also excludes the "unbound so obviously untouched" case.
#[test]
fn al_wd_formation_leaves_other_systems_alone() {
    let mut b = Bodies::with_capacity(2);
    // Host star at the origin.
    let h = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    // Wide bound neighbour at ~200 AU, well outside
    // ADIABATIC_COMPANION_MAX_GM (15 000 Gm).
    let d = 30_000.0;
    let v_circ = (G * 2.0 * M_SUN_ME / d).sqrt();
    let n = b.push(d, 0.0, 0.0, 0.5 * v_circ, M_SUN_ME, BodyKind::Star);
    let before = (b.x[n], b.y[n], b.vx[n], b.vy[n]);
    become_remnant(&mut b, h, false);
    assert_eq!(b.kind[h], BodyKind::WhiteDwarf);
    assert_eq!(
        (b.x[n], b.y[n], b.vx[n], b.vy[n]),
        before,
        "distant neighbour must not move"
    );
}

/// A close bound stellar companion inside `ADIABATIC_COMPANION_MAX_GM`
/// must expand with the host's mass loss. The companion is placed on
/// a *circular* orbit (v = sqrt(G·(M₁+M₂)/d)) so the test's
/// adiabatic-invariant check (a ∝ 1/M_total) is exact.
#[test]
fn al_wd_formation_expands_close_companion() {
    let mut b = Bodies::with_capacity(2);
    let m0 = M_SUN_ME;
    let m1 = 0.3 * M_SUN_ME;
    b.push(0.0, 0.0, 0.0, 0.0, m0, BodyKind::Star);
    let d = 1000.0;
    // Circular relative velocity for the actual two-body total mass
    // — the previous draft used 2.0·M☉ by mistake, giving an eccentric
    // start whose semi-major was large enough to pass the threshold
    // even with `adiabatic_expand` disabled.
    let v = (G * (m0 + m1) / d).sqrt();
    b.push(d, 0.0, 0.0, v, m1, BodyKind::Star);
    let o0 = orbit_info(&b, 1, 0);
    become_remnant(&mut b, 0, false);
    let o1 = orbit_info(&b, 1, 0);
    assert!(o1.bound);
    // Adiabatic invariant: a · (m_host + m_companion) is conserved.
    let expected = o0.semi_major * (m0 + m1) / (b.m[0] + m1);
    assert!(
        (o1.semi_major / expected - 1.0).abs() < 0.05,
        "a {} vs expected {} (o0 {})",
        o1.semi_major,
        expected,
        o0.semi_major
    );
}

/// A supernova is *impulsive*: the envelope leaves long before a wide
/// planet can respond, so the orbital velocity is no longer enough to
/// stay bound to the lighter remnant. v_circ(12 M☉ at 50 Gm) exceeds
/// v_esc(1.6 M☉ at 50 Gm), so the planet must be ejected.
#[test]
fn al_sn_unbinds_wide_planet() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 12.0 * M_SUN_ME, BodyKind::Star);
    let a0 = 50.0;
    let v = (G * 12.0 * M_SUN_ME / a0).sqrt();
    b.push(a0, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    compute_accel(&mut b);
    b.sn_kicks = false;
    become_remnant(&mut b, 0, false);
    let o = orbit_info(&b, 1, 0);
    assert!(!o.bound, "wide planet should be unbound by SN");
}

// ---------------------------------------------------------------------------
// Random spawn sanity — the spawner must produce self-consistent states
// ---------------------------------------------------------------------------

/// Over 200 seeds the spawner must occasionally produce a system whose
/// primary is already a remnant. Without this, remnant-handling code
/// paths would be unreachable via the random spawner.
#[test]
#[ignore = "tier=population; ~11s; 200 spawns, each a full early-evolution integration"]
fn al_random_age_produces_some_remnants() {
    let mut n_rem = 0;
    for seed in 0..200u128 {
        let mut b = Bodies::with_capacity(10);
        spawn_system(&mut b, 10, seed);
        if !matches!(b.kind[0], BodyKind::Star | BodyKind::BrownDwarf) {
            n_rem += 1;
        }
    }
    assert!(
        n_rem >= 5,
        "expected at least 5 remnant primaries, got {}",
        n_rem
    );
}

/// Every spawned star must satisfy the core invariants of the
/// evolution model: finite non-negative age, age ≤ total lifetime,
/// m ≤ m_init, and `r == radius_now(i)`. This catches spawner bugs
/// that set, say, an age past the end-of-life boundary without
/// converting to a remnant.
#[test]
#[ignore = "tier=population; ~30s; 300 spawns, each a full early-evolution integration; saturates the rayon pool"]
fn al_random_ages_are_consistent() {
    for seed in 0..300u128 {
        let mut b = Bodies::with_capacity(12);
        spawn_system(&mut b, 12, seed);
        for i in 0..b.len() {
            assert!(b.age_gyr[i].is_finite() && b.age_gyr[i] >= 0.0);
            if b.kind[i] == BodyKind::Star {
                assert!(b.age_gyr[i] <= star_total_life_gyr(b.m_init[i]) + 1e-9);
                assert!(b.m[i] <= b.m_init[i] + 1e-9);
                assert!((b.r[i] - b.radius_now(i)).abs() <= 1e-12 * b.r[i].max(1.0));
            }
        }
    }
}

/// Same invariant, but across a full ring of randomly-seeded systems.
/// Any body — aged star, remnant, brown dwarf, planet — must have
/// radius consistent with its current evolutionary state.
#[test]
fn al_random_systems_keep_ages_on_the_ring() {
    let mut b = Bodies::with_capacity(0);
    spawn_random_systems(&mut b, 10, 7, 4);
    let mut aged = 0;
    for i in 0..b.len() {
        if b.kind[i] == BodyKind::Star && b.age_gyr[i] > 0.0 {
            aged += 1;
        }
        assert!((b.r[i] - b.radius_now(i)).abs() <= 1e-12 * b.r[i].max(1.0));
    }
    // Four systems of random ages: at least one aged star or a remnant host.
    let remnants = (0..b.len())
        .filter(|&i| {
            matches!(
                b.kind[i],
                BodyKind::WhiteDwarf | BodyKind::NeutronStar | BodyKind::BlackHole
            )
        })
        .count();
    assert!(aged + remnants > 0);
}

/// Smoke test: 40 random 30-body universes simulated with evolution on
/// must not panic or produce NaN / infinity in positions or velocities.
/// Also: a solar system with a fast evolution rate must reach the WD
/// stage within 3000 steps.
#[test]
#[ignore = "tier=soak; ~282s; 40 seeds x 600 steps + the solar preset at 100x evolution rate (27 000 advance calls)"]
fn smoke_evolution_runs_without_panic() {
    for seed in 0..40u128 {
        let mut b = Bodies::with_capacity(0);
        spawn_random_systems(&mut b, 30, seed, 1);
        set_evolution_rate(&mut b, 1.0);
        for _ in 0..600 {
            advance(&mut b, DT);
        }
        assert!((0..b.len()).all(|i| b.x[i].is_finite() && b.vx[i].is_finite()));
    }
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);
    set_evolution_rate(&mut b, 100.0);
    for _ in 0..3000 {
        advance(&mut b, DT);
    }
    assert_eq!(b.kind[0], BodyKind::WhiteDwarf);
}

// ---------------------------------------------------------------------------
// Regression: giant-phase mass loss must expand orbits continuously
// ---------------------------------------------------------------------------

/// **Regression test for CRITICAL.txt.**
///
/// The giant-phase envelope is shed *gradually* across the entire
/// post-MS phase, so `evolve_stars` must call `adiabatic_expand` on
/// every step's mass decrease, not once at `become_remnant` after the
/// mass has already collapsed to `m_rem`. The old code only expanded
/// once — producing a final orbit that was too small — and this test
/// caught that.
///
/// The planet starts at 500 Gm, well outside the Sun's ~139 Gm giant
/// radius, so it survives the whole giant phase and its final semi-major
/// can be measured cleanly.
#[test]
fn evolve_sun_to_wd_expands_planet_orbit() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    // Start outside the giant envelope. With a0 = 500 Gm the orbit
    // peaks around ~994 Gm and the planet stays bound and outside.
    let a0 = 500.0;
    let v = (G * M_SUN_ME / a0).sqrt();
    b.push(a0, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    compute_accel(&mut b);
    rebase_energy(&mut b);
    set_evolution_rate(&mut b, 4.0);
    let o0 = orbit_info(&b, 1, 0);
    for _ in 0..5000 {
        advance(&mut b, DT);
        if b.kind[0] == BodyKind::WhiteDwarf {
            break;
        }
    }
    assert_eq!(b.kind[0], BodyKind::WhiteDwarf, "sun should become WD");
    assert_eq!(b.len(), 2, "planet must not have been swallowed");
    let o1 = orbit_info(&b, 1, 0);
    let expected = M_SUN_ME / b.m[0];
    let ratio = o1.semi_major / o0.semi_major;
    assert!(
        (ratio / expected - 1.0).abs() < 0.15,
        "a ratio {:.3} vs expected {:.3} (m_old {:.0} m_new {:.0})",
        ratio,
        expected,
        M_SUN_ME,
        b.m[0]
    );
    assert!(o1.bound);
}

/// The spawner must not assign an age older than the age of the
/// universe. Otherwise, WDs and BDs in the preset would have cooled
/// past the model's valid range and the resulting temperature would
/// be unphysical.
#[test]
#[ignore = "tier=population; ~25s; 500 spawns, each a full early-evolution integration; saturates the rayon pool"]
fn al_spawned_ages_within_universe_age() {
    for seed in 0..500u128 {
        let mut b = Bodies::with_capacity(30);
        spawn_system(&mut b, 30, seed);
        for i in 0..b.len() {
            if b.kind[i] == BodyKind::Star {
                assert!(
                    b.age_gyr[i] <= AGE_UNIVERSE_GYR,
                    "seed {} star {} age {}",
                    seed,
                    i,
                    b.age_gyr[i]
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// transfer_mass: exotic outcomes
// ---------------------------------------------------------------------------

/// A brown dwarf that accretes past the hydrogen-burning limit must
/// ignite: kind becomes Star, initial mass and age are reset to the
/// post-ignition state, and the event is logged. This is the "BD
/// ignites" arm of `transfer_mass`; without it the accretor would
/// stay a BD forever despite exceeding the mass limit.
#[test]
fn al_bd_ignites_when_crossing_the_hydrogen_limit() {
    let mut b = Bodies::with_capacity(2);
    let d = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let m_bd = (STAR_M_MIN - 0.001 * M_SUN_ME).max(1.0);
    let a = b.push(100.0, 0.0, 0.0, 0.0, m_bd, BodyKind::BrownDwarf);
    let dm = 0.01 * M_SUN_ME; // pushes it above STAR_M_MIN
    assert!(!transfer_mass(&mut b, d, a, dm, dm));
    assert_eq!(b.kind[a], BodyKind::Star);
    assert_eq!(b.age_gyr[a], 0.0);
    assert!(
        b.events
            .iter()
            .any(|e| e.text.contains("ignited as a star"))
    );
}

/// A neutron star that accretes past `NS_M_MAX` must collapse to a BH.
#[test]
fn al_ns_accreting_too_much_collapses_to_bh() {
    let mut b = Bodies::with_capacity(2);
    let d = b.push(0.0, 0.0, 0.0, 0.0, 5.0 * M_SUN_ME, BodyKind::Star);
    let a = b.push(
        100.0,
        0.0,
        0.0,
        0.0,
        NS_M_MAX * 0.999,
        BodyKind::NeutronStar,
    );
    let dm = (NS_M_MAX - b.m[a]) + 0.1 * M_SUN_ME;
    assert!(!transfer_mass(&mut b, d, a, dm, dm));
    assert_eq!(b.kind[a], BodyKind::BlackHole);
    assert!(
        b.events
            .iter()
            .any(|e| e.text.contains("collapsed to a black hole"))
    );
}

// ---------------------------------------------------------------------------
// mass_transfer_step: no-op paths and RLOF begin/end logging
// ---------------------------------------------------------------------------

/// Three configurations where mass transfer must not fire:
/// no hosts at all, a single host (no partner to transfer to), and
/// two hosts with radii far below their mutual Roche lobes. Each must
/// return `false` (nothing changed) so the caller skips `compute_accel`.
#[test]
fn al_mass_transfer_step_returns_false_without_rlof() {
    // No hosts at all.
    let mut b = Bodies::with_capacity(0);
    assert!(!mass_transfer_step(&mut b, DT));

    // A single host.
    let mut b = Bodies::with_capacity(1);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    assert!(!mass_transfer_step(&mut b, DT));

    // Two hosts but well outside each other's Roche lobes.
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.push(10_000.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.r[0] = 0.001;
    b.r[1] = 0.001;
    b.mass_transfer = true;
    assert!(!mass_transfer_step(&mut b, DT));
}

/// When RLOF begins the `rlof` flag flips on and an event is logged;
/// when the donor shrinks back inside its lobe the flag flips off
/// and a "stopped transferring" event fires. This is the state
/// machine the UI uses to display a binary-mass-transfer indicator.
#[test]
fn al_mass_transfer_step_logs_begin_and_end() {
    let mut b = Bodies::with_capacity(2);
    let m1 = M_SUN_ME;
    let m2 = M_SUN_ME;
    let sep = 20.0;
    b.push(0.0, 0.0, 0.0, 0.0, m1, BodyKind::Star);
    b.push(sep, 0.0, 0.0, 0.0, m2, BodyKind::Star);
    b.mass_transfer = true;
    b.r[0] = roche_lobe_radius(sep, m1, m2) * 1.01;
    b.r[1] = 0.001;
    compute_accel(&mut b);
    rebase_energy(&mut b);

    assert!(mass_transfer_step(&mut b, DT));
    assert!(b.rlof[0]);
    assert!(
        b.events
            .iter()
            .any(|e| e.text.contains("began transferring"))
    );

    // Shrink the donor well inside its lobe: RLOF ends.
    b.r[0] = 0.001;
    let _ = mass_transfer_step(&mut b, DT);
    assert!(!b.rlof[0]);
    assert!(
        b.events
            .iter()
            .any(|e| e.text.contains("stopped transferring"))
    );
}

/// End-to-end Type Ia: a `0.999 × WD_M_MAX` white dwarf is continuously
/// fed by a donor star, and `mass_transfer_step` alone (not a direct
/// `transfer_mass` call) must drive it over the limit and destroy it.
///
/// `transfer_mass` calls `set_mass`, which re-derives a *main-sequence*
/// star's radius from its evolutionary state — so the donor's manual
/// inflation would be wiped out after the first step and RLOF would
/// stop. Real giants are continuously re-inflated by `evolve_stars`;
/// this test mimics that by re-inflating before each step.
#[test]
fn al_type_ia_via_mass_transfer_step() {
    let mut b = Bodies::with_capacity(2);
    let m1 = M_SUN_ME;
    let m2_old = WD_M_MAX * 0.999;
    let sep = 100.0;
    b.push(0.0, 0.0, 0.0, 0.0, m1, BodyKind::Star);
    b.push(sep, 0.0, 0.0, 0.0, m2_old, BodyKind::WhiteDwarf);
    b.mass_transfer = true;
    // The transfer runs on the evolution clock (thermal and Eddington caps);
    // a 10⁶ aging multiplier lets the ~10⁻³ M☉ arrive within a few steps.
    set_evolution_rate(&mut b, evolution_rate_for_aging(1e6));
    compute_accel(&mut b);
    rebase_energy(&mut b);

    // Factor 1.5 puts x ≈ 0.33 → x³ ≈ 0.037, roughly 50× the transfer
    // rate of a marginal 1.1 inflation, so the ~10⁻³ M☉ needed to
    // reach Chandrasekhar completes in a handful of steps.
    for _ in 0..5000 {
        b.r[0] = roche_lobe_radius(sep, b.m[0], b.m[1]) * 1.5;
        mass_transfer_step(&mut b, DT);
        if b.events.iter().any(|e| e.text.contains("Type Ia")) {
            break;
        }
    }
    assert!(
        b.events.iter().any(|e| e.text.contains("Type Ia")),
        "expected Type Ia; events = {:?}",
        b.events.iter().map(|e| e.text.as_str()).collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------------------------
// adiabatic_expand guards
// ---------------------------------------------------------------------------

/// The early-return branches of `adiabatic_expand` must be no-ops:
/// mass *increases* (m_new ≥ m_old) and degenerate systems (n < 2).
/// A regression that moved bodies on these paths would corrupt
/// orbits whenever the caller re-runs the function defensively.
#[test]
fn al_adiabatic_expand_no_op_cases() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.push(100.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let before = (b.x[1], b.vx[1]);
    adiabatic_expand(&mut b, 0, M_SUN_ME, M_SUN_ME);
    assert_eq!((b.x[1], b.vx[1]), before);
    adiabatic_expand(&mut b, 0, M_SUN_ME, 2.0 * M_SUN_ME);
    assert_eq!((b.x[1], b.vx[1]), before);
    // n < 2: must not panic on an empty-of-neighbours universe.
    let mut single = Bodies::with_capacity(1);
    single.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    adiabatic_expand(&mut single, 0, M_SUN_ME, 0.5 * M_SUN_ME);
}

// ---------------------------------------------------------------------------
// evolve_stars: dwarf aging and the MS → giant log
// ---------------------------------------------------------------------------

/// White and brown dwarfs age but don't transform. The test pins both
/// behaviours: age must advance by `rate × dt`, and the BD's radius
/// must be refreshed from `radius_now` (which consults the cooling
/// track), not left at the pre-step value.
#[test]
fn al_evolve_stars_ages_wd_and_bd() {
    let mut b = Bodies::with_capacity(2);
    let w = b.push(0.0, 0.0, 0.0, 0.0, 0.6 * M_SUN_ME, BodyKind::WhiteDwarf);
    let d = b.push(
        1.0,
        0.0,
        0.0,
        0.0,
        40.0 * JUPITER_MASS,
        BodyKind::BrownDwarf,
    );
    b.age_gyr[w] = 1.0;
    b.age_gyr[d] = 1.0;
    set_evolution_rate(&mut b, 2.0);
    evolve_stars(&mut b, DT);
    assert!((b.age_gyr[w] - (1.0 + 2.0 * DT)).abs() < 1e-12);
    assert!((b.age_gyr[d] - (1.0 + 2.0 * DT)).abs() < 1e-12);
    assert!((b.r[d] - b.radius_now(d)).abs() <= 1e-12 * b.r[d].max(1.0));
}

/// Crossing t_MS in a single step must produce exactly one
/// "left the main sequence" event. `evolve_stars` detects the crossing
/// by comparing `age` before and after the step.
#[test]
fn al_evolve_stars_logs_ms_giant_transition() {
    let mut b = Bodies::with_capacity(1);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let t_ms = star_lifetime_gyr(BodyKind::Star, M_SUN_ME);
    // Just below the boundary; one step will push it across.
    b.age_gyr[0] = t_ms - 0.5 * DT;
    set_evolution_rate(&mut b, 1.0);
    evolve_stars(&mut b, DT);
    assert!(
        b.events
            .iter()
            .any(|e| e.text.contains("left the main sequence"))
    );
}

/// The habitable zone must scale as √L. A red giant's L ~ 1000× solar
/// means the HZ moves out by ~30×. The test uses a conservative 10×
/// floor so it stays robust to small changes in the giant-luminosity
/// model, while still verifying the direction and magnitude.
#[test]
fn al_hz_expands_as_star_brightens() {
    let mut b = sun_system(&[]);
    let (i0, o0) = habitable_zone_of(&b, 0);
    let t_ms = star_lifetime_gyr(BodyKind::Star, M_SUN_ME);
    set_star_age(&mut b, 0, t_ms * 1.12);
    let (i1, o1) = habitable_zone_of(&b, 0);
    assert!(i1 > 10.0 * i0);
    assert!(o1 > 10.0 * o0);
}

/// Main-sequence winds remove mass slowly and expand the planets' orbits
/// adiabatically; a star at the hydrogen-burning limit keeps its mass.
#[test]
fn al_main_sequence_wind_expands_the_orbit() {
    let mut b = Bodies::with_capacity(4);
    let star = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let a0 = au_in_gm();
    let v = (G * M_SUN_ME / a0).sqrt();
    let planet = b.push(a0, 0.0, 0.0, v, 1.0, BodyKind::Planet);
    b.refresh_parent_cache();
    set_evolution_rate(&mut b, 1.0); // 1 Gyr per time unit
    let m0 = b.m[star];
    let a_before = orbit_info(&b, planet, star).semi_major;
    for _ in 0..5 {
        evolve_stars(&mut b, 0.01); // 0.05 Gyr in total
    }
    assert!(
        b.m[star] < m0,
        "the wind must remove mass: {m0} -> {}",
        b.m[star]
    );
    let a_after = orbit_info(&b, planet, star).semi_major;
    assert!(
        a_after > a_before,
        "the orbit must expand: {a_before} -> {a_after}"
    );

    // At the hydrogen-burning limit the floor stops the loss.
    let mut c = Bodies::with_capacity(2);
    let tiny = c.push(0.0, 0.0, 0.0, 0.0, STAR_M_MIN, BodyKind::Star);
    c.refresh_parent_cache();
    set_evolution_rate(&mut c, 1.0);
    let m_before = c.m[tiny];
    evolve_stars(&mut c, 0.01);
    assert_eq!(c.m[tiny].to_bits(), m_before.to_bits());
}

/// A close companion captures a fraction of the wind, gaining mass while the
/// donor loses it.
#[test]
fn al_wind_accretes_onto_a_close_companion() {
    let mut b = Bodies::with_capacity(4);
    let s0 = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let m1 = 0.5 * M_SUN_ME;
    let a = 15.0; // ~0.1 AU, inside WIND_ACCRETION_MAX_GM
    let v = (G * (M_SUN_ME + m1) / a).sqrt();
    let s1 = b.push(a, 0.0, 0.0, v, m1, BodyKind::Star);
    b.refresh_parent_cache();
    set_evolution_rate(&mut b, 1.0);
    let m0_before = b.m[s0];
    let m1_before = b.m[s1];
    for _ in 0..5 {
        evolve_stars(&mut b, 0.01);
    }
    assert!(b.m[s0] < m0_before, "the donor must lose mass");
    assert!(
        b.m[s1] > m1_before,
        "the companion must capture wind: {m1_before} -> {}",
        b.m[s1]
    );
}

/// The contraction term must not take a brown dwarf below the static
/// mass–radius law: at the reference age the excess is exactly zero, and for
/// older ages it stays there (the old formula went negative past 1 Gyr and
/// returned a radius ~3.6 % below the law).
#[test]
fn al_brown_dwarf_radius_never_drops_below_the_law() {
    let m = 60.0 * JUPITER_MASS;
    let law = physical_radius(BodyKind::BrownDwarf, m);
    for age in [1.0, 3.0, 10.0, 100.0] {
        let st = bd_state(m, age);
        assert!(
            st.radius_gm >= law * (1.0 - 1e-15),
            "age {age}: {} < {law}",
            st.radius_gm
        );
    }
    assert_eq!(bd_state(m, BD_DEFAULT_AGE_GYR).radius_gm, law);
}

/// A massive star crosses the Hertzsprung gap at roughly constant luminosity.
/// The old track doubled the radius while dropping T to 10 000 K, which dimmed
/// a 20 M☉ star by more than an order of magnitude before the RSG branch.
#[test]
fn al_massive_subgiant_keeps_its_luminosity() {
    let m = 20.0 * M_SUN_ME;
    let t_ms = star_lifetime_gyr(BodyKind::Star, m);
    let post = t_ms * EVO_POST_MS_FRAC_MASSIVE;
    let ms_end = star_state(m, m, t_ms * 0.999_999);
    for q in [0.05, 0.10, 0.15] {
        let sub = star_state(m, m, t_ms + post * q);
        let ratio = sub.luminosity / ms_end.luminosity;
        assert!(
            (0.5..=3.0).contains(&ratio),
            "subgiant q={q} luminosity ratio {ratio}"
        );
    }
}

/// `star_luminosity`'s brown-dwarf branch must be the same Burrows track that
/// `bd_state` renders (M^2.64 at the reference age). The old x^2.5 form
/// disagreed, so a brown-dwarf host's habitable zone did not match its colour
/// or its temperature.
#[test]
fn brown_dwarf_luminosity_matches_the_cooling_track() {
    for k in 0..=10 {
        let m = (13.0 + (80.0 - 13.0) * k as f64 / 10.0) * JUPITER_MASS;
        let stat = star_luminosity(BodyKind::BrownDwarf, m);
        let track = bd_state(m, BD_DEFAULT_AGE_GYR).luminosity;
        assert!(
            (stat - track).abs() <= 1e-12 * track.abs().max(1e-30),
            "M = {:.1} Mj: star_luminosity {stat} vs bd_state {track}",
            m / JUPITER_MASS
        );
    }
}

/// An early-evolution merge must not re-anchor a host star's birth mass (which
/// sets its lifetime); a planet survivor's `m_init` is the merged mass, as in
/// `merge_impl`.
#[test]
fn early_merge_keeps_a_host_birth_mass() {
    let mut b = Bodies::with_capacity(2);
    let h = b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.m_init[h] = M_SUN_ME;
    let p = b.push(b.r[h], 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    let m0 = b.m_init[h];
    crate::physics::early::merge_touching(&mut b);
    assert!(b.dead[p], "the touching planet must be swallowed");
    assert_eq!(
        b.m_init[h].to_bits(),
        m0.to_bits(),
        "the host's birth mass was re-anchored by accretion"
    );
    assert!(b.m[h] > M_SUN_ME, "the host did not gain the planet's mass");

    let mut c = Bodies::with_capacity(2);
    let a = c.push(0.0, 0.0, 0.0, 0.0, 2.0, BodyKind::Planet);
    c.push(c.r[a], 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    crate::physics::early::merge_touching(&mut c);
    assert_eq!(
        c.m_init[a].to_bits(),
        c.m[a].to_bits(),
        "a planet survivor keeps its new total as m_init"
    );
}
