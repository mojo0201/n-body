//! Spawn: primaries, companions, outer stars and binary planets.

use super::*;

/// Rotation period (days) of a main-sequence star of `m_sun` at `age_gyr`
/// from the Skumanich law, with a mass dependence and a private log-normal
/// scatter.
///
/// Sun-like stars follow `P ∝ √t` (Skumanich 1972): 25 d at 4.6 Gyr, ~12 d at
/// 1 Gyr, ~3.7 d at 100 Myr. Lower-mass stars spin down less efficiently and
/// are slower at the same age (a 0.3 M☉ star is ~1.8× the solar period), while
/// massive stars are faster. The 0.12-dex scatter is the observed spread at
/// fixed mass and age. Clamped to 0.5–100 d: below half a day the star is a
/// rapid rotator, above 100 d it is effectively a slow old M dwarf.
///
/// `key` comes from `tilt_key` over the body's own values, so this consumes a
/// private stream and never shifts the spawner's shared sequence.
pub(in crate::physics) fn star_rotation_period_days(m_sun: f64, age_gyr: f64, key: u64) -> f64 {
    let mut rng = XorShift::new(key as u128 ^ 0x5354_4152);
    let z = sample_normal(&mut rng, 0.0, 1.0).clamp(-2.5, 2.5);
    let p = 25.0
        * (age_gyr.max(0.01) / 4.6).sqrt()
        * m_sun.clamp(0.1, 2.0).powf(-0.5)
        * 10f64.powf(0.12 * z);
    p.clamp(0.5, 100.0)
}

/// Give a just-placed star or brown dwarf its rotation. Stars follow the
/// Skumanich law; brown dwarfs are fast rotators (0.5–2 d) that do not spin
/// down on a Gyr timescale. Remnants keep their own birth spin (`ns_birth_spin`
/// for pulsars, zero for white dwarfs and black holes), so this only touches
/// `Star` and `BrownDwarf`.
///
/// Scenario builders call this from `scenarios::finish`: a star with zero spin
/// is not a physical initial state, and the host spin feeds `tidal_dissipation`.
pub(in crate::physics) fn spin_new_stellar_body(b: &mut Bodies, i: usize) {
    match b.kind[i] {
        BodyKind::Star => {
            let m_sun = b.m[i] / M_SUN_ME;
            let age = b.age_gyr[i];
            let key = tilt_key(&[b.m_init[i], age, b.id[i] as f64]);
            let p_days = star_rotation_period_days(m_sun, age, key);
            b.spin[i] = spin_for_period(BodyKind::Star, b.m[i], b.r[i], p_days * 86_400.0);
        }
        BodyKind::BrownDwarf => {
            let mut rng =
                XorShift::new(tilt_key(&[b.m_init[i], b.age_gyr[i]]) as u128 ^ 0x4244_5350);
            let p_days = 0.5 * 4f64.powf(rng.next_f64()); // 0.5–2 d
            b.spin[i] = spin_for_period(BodyKind::BrownDwarf, b.m[i], b.r[i], p_days * 86_400.0);
        }
        _ => {}
    }
}

/// Stellar obliquity — the tilt of a host's spin from its planets' orbital
/// plane — as a `(tilt, node)` pair for `tilted_normal`.
///
/// Cool stars (below the Kraft break) are well aligned: the Sun is 7°, Kepler
/// multis are mostly within ~10° (Albrecht et al. 2013; Winn et al. 2017).
/// Hot stars are less aligned even without a hot Jupiter (Louden et al. 2021).
/// Hot-Jupiter hosts split at the Kraft break: cool ones are realigned by
/// tides, with a minority still oblique; hot ones have a broad distribution
/// that includes polar and retrograde orbits (Winn et al. 2010; Albrecht et al.
/// 2012). Private stream; the global inclination scale is folded in, so a
/// planar setting keeps every star aligned.
pub(in crate::physics) fn stellar_obliquity_tilt(
    key: u64,
    teff_k: f64,
    has_hot_jupiter: bool,
) -> (f64, f64) {
    let u = tilt_rng(key).next_f64();
    let hot = teff_k >= KRAFT_BREAK_TEFF_K;
    match (has_hot_jupiter, hot) {
        (true, true) => {
            if u < 0.5 {
                tilt_isotropic(key ^ 0x11)
            } else {
                tilt_rayleigh(key ^ 0x12, 15.0)
            }
        }
        (true, false) => {
            if u < 0.85 {
                tilt_rayleigh(key ^ 0x21, 8.0)
            } else {
                tilt_isotropic(key ^ 0x22)
            }
        }
        (false, true) => tilt_rayleigh(key ^ 0x31, 15.0),
        (false, false) => tilt_rayleigh(key ^ 0x41, 6.0),
    }
}

/// Point each planet-hosting star's spin along its planets' plane, tilted by
/// a drawn stellar obliquity (`stellar_obliquity_tilt`).
///
/// A star is spawned spinning about +z, the reference plane, which an S-type
/// or outer-star disc does not share. The plane used is the host's planets'
/// total orbital angular momentum about it (the invariable plane). The spin
/// magnitude is kept. The two stars of a circumbinary pair are left on the
/// binary's axis: close binaries are spin–orbit aligned, and their planets
/// are nearly coplanar with them. No main-stream draw is taken.
pub(in crate::physics) fn orient_stellar_spins(b: &mut Bodies, binary: Option<&BinaryInfo>) {
    let n = b.len();
    let au = au_in_gm();
    let ptype = binary
        .filter(|bi| bi.arch == BinaryArch::PType)
        .map(|bi| (0usize, bi.companion));
    let mut l = vec![[0.0f64; 3]; n];
    let mut hot_jupiter = vec![false; n];
    let mut hosts = vec![false; n];
    for i in 0..n {
        if b.dead[i] || b.origin[i] != BodyOrigin::Spawned || b.kind[i] != BodyKind::Planet {
            continue;
        }
        let Some(h) = find_parent(b, i) else {
            continue;
        };
        if !matches!(b.kind[h], BodyKind::Star | BodyKind::BrownDwarf) {
            continue;
        }
        let r = [b.x[i] - b.x[h], b.y[i] - b.y[h], b.z[i] - b.z[h]];
        let v = [b.vx[i] - b.vx[h], b.vy[i] - b.vy[h], b.vz[i] - b.vz[h]];
        let m = b.m[i];
        l[h][0] += m * (r[1] * v[2] - r[2] * v[1]);
        l[h][1] += m * (r[2] * v[0] - r[0] * v[2]);
        l[h][2] += m * (r[0] * v[1] - r[1] * v[0]);
        hosts[h] = true;
        let rr = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        let v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        let a = 1.0 / (2.0 / rr - v2 / (G * (b.m[h] + m)));
        if m >= GIANT_MASS && a > 0.0 && a < 0.1 * au {
            hot_jupiter[h] = true;
        }
    }
    for h in 0..n {
        if !hosts[h] || ptype.is_some_and(|(p, c)| h == p || h == c) {
            continue;
        }
        let Some(plane) = unit3(l[h]) else {
            continue;
        };
        let s = b.spin_vec(h);
        let mag = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
        if !(mag > 0.0) || !mag.is_finite() {
            continue;
        }
        let r_sun = (b.r[h] / R_SUN_GM).max(1e-6);
        let teff = 5772.0 * (luminosity_of(b, h).max(0.0) / (r_sun * r_sun)).powf(0.25);
        let key = tilt_key(&[b.id[h] as f64, b.m_init[h], b.age_gyr[h]]) ^ 0x4F42_4C51;
        let axis = tilted_normal(plane, stellar_obliquity_tilt(key, teff, hot_jupiter[h]));
        b.set_spin_vec(h, [mag * axis[0], mag * axis[1], mag * axis[2]]);
    }
}

/// System age in Gyr from a three-component local star-formation history:
/// 65 % thin disk (uniform 0–11 Gyr), 25 % young (exponential with a 2.5-Gyr
/// e-folding, truncated at 11 Gyr), and 10 % thick disk (uniform 10–13 Gyr).
///
/// The local field's age distribution is broad: about half the stars are
/// younger than ~5 Gyr, a quarter are younger than ~2 Gyr, and a 10 % thick
/// disk tail sits at 10–13 Gyr. The previous 70 % N(10, 2) + 30 % exp(2.5)
/// mix over-produced 8–12 Gyr stars: it made the spawner's field much older
/// than the solar neighbourhood and suppressed every age-dependent channel
/// (warm Jupiters, young debris disks, the giant-host fraction).
///
/// Two draws in every branch: the component selector and one distribution
/// draw. The old Gaussian branch consumed a third; this is a deliberate
/// re-baseline of the seeded population, not a hidden extra draw.
pub(in crate::physics) fn sample_system_age(rng: &mut XorShift) -> f64 {
    let u = rng.next_f64();
    let v = rng.next_f64();
    let age = if u < 0.65 {
        11.0 * v
    } else if u < 0.90 {
        (-2.5 * (1.0 - v).ln()).min(11.0)
    } else {
        10.0 + 3.0 * v
    };
    age.clamp(0.0, AGE_UNIVERSE_GYR)
}

///
/// Ages come from `sample_system_age` (65 % thin disk, 25 % young, 10 % thick
/// — see above).
/// A star whose sampled age exceeds its total lifetime is instead spawned as
/// its remnant (kind, mass and cooling age), preserving `m_init`. Surviving
/// stars are placed on the main sequence or giant branch at the mass and radius
/// `evolve_stars` would have produced by that age. Ages are capped at
/// `AGE_UNIVERSE_GYR`. Non-stellar primaries get an age drawn from the range
/// appropriate to their kind.
pub(in crate::physics) fn spawn_aged_primary(
    b: &mut Bodies,
    m_init: f64,
    kind: BodyKind,
    rng: &mut XorShift,
) -> usize {
    // Draw exactly as before, then share the placement logic with the
    // conditioned path. Keeping the draws here preserves the default seed
    // sequence bit-for-bit.
    let age = if kind == BodyKind::Star {
        sample_system_age(rng)
    } else {
        // Brown dwarfs cool with their system, so they share the same
        // star-formation history. The remnant kinds are kept for direct
        // callers even though `sample_primary` does not draw them.
        match kind {
            BodyKind::BrownDwarf => sample_system_age(rng).max(0.05),
            BodyKind::WhiteDwarf => 0.1 + 9.9 * rng.next_f64(),
            BodyKind::NeutronStar | BodyKind::BlackHole => 1.0 + 9.0 * rng.next_f64(),
            k => default_age_gyr(k),
        }
    };
    spawn_aged_primary_at(b, m_init, kind, age)
}

/// Place a primary at a caller-supplied total age.
///
/// A star older than its lifetime becomes its remnant, with the excess time
/// as cooling age; a younger star is placed on the main sequence or giant
/// branch at the mass and radius `evolve_stars` would have produced. Direct
/// remnant kinds (WD/NS/BH) keep their kind and use `age` as their cooling
/// age. This is the conditioned-spawner entry point; `spawn_aged_primary`
/// samples the age first and then calls it.
pub(in crate::physics) fn spawn_aged_primary_at(
    b: &mut Bodies,
    m_init: f64,
    kind: BodyKind,
    age: f64,
) -> usize {
    if kind != BodyKind::Star {
        let i = b.push(0.0, 0.0, 0.0, 0.0, m_init, kind);
        b.age_gyr[i] = age;
        // Radius (e.g. a cooling brown dwarf) depends on age.
        b.set_mass(i, m_init);
        spin_new_stellar_body(b, i);
        // A remnant born this way is a real pulsar, not an inert sphere.
        if kind == BodyKind::NeutronStar {
            b.spin[i] = ns_birth_spin(b, i);
        }
        return i;
    }
    let age = age.clamp(0.0, AGE_UNIVERSE_GYR);
    let t_total = star_total_life_gyr(m_init);
    if age > t_total {
        let (rkind, m_rem) = remnant_of(m_init);
        let cool_age = match rkind {
            BodyKind::WhiteDwarf | BodyKind::NeutronStar | BodyKind::BlackHole => {
                (age - t_total).max(0.0)
            }
            _ => 0.0,
        };
        let i = b.push(0.0, 0.0, 0.0, 0.0, m_rem, rkind);
        b.m_init[i] = m_init; // keep progenitor mass for evolution bookkeeping
        b.age_gyr[i] = cool_age;
        if rkind == BodyKind::NeutronStar {
            b.spin[i] = ns_birth_spin(b, i);
        }
        i
    } else {
        let i = b.push(0.0, 0.0, 0.0, 0.0, m_init, BodyKind::Star);
        b.age_gyr[i] = age;
        // Apply the mass loss and radius growth `evolve_stars` would have
        // produced, so the star starts out self-consistent.
        let m_now = star_mass_at(m_init, age).min(m_init);
        b.set_mass(i, m_now);
        spin_new_stellar_body(b, i);
        i
    }
}

/// Place a stellar companion on a bound orbit about `prim` (which sits at the
/// origin) and move both stars onto their barycentric orbits. Returns `None`
/// if the primary is too light to have a stellar companion. The companion
/// co-forms with the primary, so it inherits `age_gyr`.
pub(in crate::physics) fn spawn_companion(
    b: &mut Bodies,
    prim: usize,
    rng: &mut XorShift,
    age_gyr: f64,
) -> Option<BinaryInfo> {
    let m1 = b.m[prim];
    // Brown-dwarf primaries get brown-dwarf companions; otherwise the
    // companion floor is the hydrogen-burning limit.
    let is_bd = b.kind[prim] == BodyKind::BrownDwarf;
    let m_floor = if is_bd { BD_M_MIN } else { STAR_M_MIN };
    let q_lo = m_floor / m1;
    if q_lo >= 1.0 {
        return None;
    }
    // Mass-ratio distribution (Moe & Di Stefano 2017; Burgasser 2007):
    // density ~ q^alpha on [q_lo, 1]. Solar-type and massive primaries are
    // consistent with flat, M-dwarf pairs prefer equal masses (alpha ~ 1), and
    // brown-dwarf pairs are strongly peaked at q ~ 1. Primaries above 0.5 M☉
    // also have a "twin" excess at q > 0.95 (10 % here; tune this value).
    let alpha = if is_bd {
        4.0
    } else if m1 < 0.5 * M_SUN_ME {
        1.0
    } else {
        0.0
    };
    let twin = !is_bd && m1 > 0.5 * M_SUN_ME && q_lo < 0.95 && rng.next_f64() < 0.10;
    let q = if twin {
        0.95 + 0.05 * rng.next_f64()
    } else {
        // Inverse CDF of density ~ q^alpha on [q_lo, 1].
        let k = 1.0 + alpha;
        let c = q_lo.powf(k);
        (c + (1.0 - c) * rng.next_f64()).powf(1.0 / k)
    };
    let m2 = q * m1;
    let mt = m1 + m2;
    let au = au_in_gm();
    let tu = time_unit_s();

    // Evolved radii: a giant primary is much larger than its MS size.
    let r1 = b.r[prim].max(physical_radius(BodyKind::Star, m1));
    let r2 = if is_bd {
        r1
    } else {
        star_state(m2, m2, age_gyr)
            .radius_gm
            .max(physical_radius(BodyKind::Star, m2))
    };
    let clear = BIN_PERI_CLEAR * (r1 + r2);

    // Kepler's third law in code units:
    //   a(P) = (G·mt·(P_days·86400/tu/TAU)²)^(1/3).
    // Hoist the constant factor out of the rejection loop.
    let day_unit = 86_400.0 / tu / std::f64::consts::TAU;
    let a_k = G * mt * day_unit * day_unit;
    let a_of_p = |p_days: f64| (a_k * p_days * p_days).cbrt();
    // Compare in gm units to avoid dividing `a` by `au` each iteration.
    let a_max_gm = BIN_A_MAX_AU * au;

    // Rejection-sample a period; if 64 tries fail (e.g. an extreme m1 that
    // forces a small q_lo), fall back to the integrator's minimum period
    // stretched outward to clear the collision limit.
    let (p_days, a, e) = 'search: {
        for _ in 0..64 {
            let p_days = if is_bd {
                // Brown-dwarf binaries: log10(a/AU) ~ N(0.55, 0.45),
                // truncated at 20 AU (Burgasser 2007).
                let a_bd_au = 10f64.powf(sample_normal(rng, 0.55, 0.45));
                if a_bd_au > 20.0 {
                    continue; // truncate by rejection, not by clamping
                }
                orbital_period_days(a_bd_au * au, mt)
            } else {
                10f64.powf(sample_normal(rng, BIN_LOGP_MEAN, BIN_LOGP_SIGMA))
            };
            if p_days < BIN_P_MIN_D {
                continue;
            }
            let a = a_of_p(p_days);
            if a > a_max_gm {
                continue;
            }
            // Tight binaries are tidally circularised; wider ones follow a
            // thermal distribution f(e) = 2e, while brown-dwarf pairs stay
            // nearly circular.
            let e = if p_days < BIN_CIRC_P_D {
                0.0
            } else if is_bd {
                rng.next_f64() * 0.3
            } else {
                // Upper envelope of observed e versus P (Moe & Kratter 2021):
                // e_max = 1 - (P / 2 d)^(-2/3), capped at 0.95.
                let e_max = (1.0 - (p_days / 2.0).powf(-2.0 / 3.0)).clamp(0.0, 0.95);
                rng.next_f64().sqrt() * e_max
            };
            if a * (1.0 - e) < clear {
                continue;
            }
            break 'search (p_days, a, e);
        }
        let a = a_of_p(BIN_P_MIN_D).max(clear);
        (orbital_period_days(a, mt), a, 0.0)
    };

    // Uniform in mean anomaly (time), not in true anomaly.
    let mean_anom = rng.next_f64() * std::f64::consts::TAU;
    let nu = true_anomaly(solve_kepler(mean_anom, e), e);
    let omega = rng.next_f64() * std::f64::consts::TAU;
    let (rx, ry, rvx, rvy) = kepler_state(G * mt, a, e, nu, omega);
    // Split the relative state into barycentric pieces. `prim` was at the
    // origin, so this simultaneously moves it and leaves the companion
    // opposite across the barycentre.
    let (f1, f2) = (m2 / mt, m1 / mt);
    b.x[prim] = -f1 * rx;
    b.y[prim] = -f1 * ry;
    b._px[prim] = b.x[prim];
    b._py[prim] = b.y[prim];
    b.vx[prim] = -f1 * rvx;
    b.vy[prim] = -f1 * rvy;
    let comp_kind = if is_bd {
        BodyKind::BrownDwarf
    } else {
        BodyKind::Star
    };
    let comp = b.push(f2 * rx, f2 * ry, f2 * rvx, f2 * rvy, m2, comp_kind);
    b.age_gyr[comp] = age_gyr;
    b.set_mass(comp, m2); // radius at this age
    spin_new_stellar_body(b, comp);

    Some(BinaryInfo {
        companion: comp,
        period_days: p_days,
        a_au: a / au,
        ecc: e,
        mass_ratio: q,
        arch: BinaryArch::PType,
        a_crit_au: 0.0,
    })
}

/// A wide brown-dwarf companion to a main-sequence star.
///
/// The brown-dwarf desert — the paucity of BDs within ~5 AU of a solar-type
/// star — means a BD companion is a *wide* object when it exists at all: the
/// mass is 13–80 M_J (log-uniform) and the separation 10–300 AU
/// (log-uniform). The orbit is thermal with e ≤ 0.6, and the pair is split
/// about its barycentre exactly as `spawn_companion` does for two stars.
///
/// Its draws come from the caller's private stream, so the gate and the
/// orbital parameters never shift the main spawn sequence.
pub(in crate::physics) fn spawn_substellar_companion(
    b: &mut Bodies,
    prim: usize,
    age_gyr: f64,
    rng: &mut XorShift,
) -> Option<BinaryInfo> {
    let m1 = b.m[prim];
    let m_bd = BD_M_MIN * (BD_M_MAX / BD_M_MIN).powf(rng.next_f64());
    let a_au = 10.0 * 30f64.powf(rng.next_f64()); // 10–300 AU
    let au = au_in_gm();
    let a = a_au * au;
    let mt = m1 + m_bd;
    let ecc = rng.next_f64().sqrt() * 0.6;
    // The BD must clear the primary at periapsis.
    let r_bd = physical_radius(BodyKind::BrownDwarf, m_bd);
    let clear = BIN_PERI_CLEAR * (b.r[prim] + r_bd);
    if a * (1.0 - ecc) < clear {
        return None;
    }
    let mean_anom = rng.next_f64() * std::f64::consts::TAU;
    let nu = true_anomaly(solve_kepler(mean_anom, ecc), ecc);
    let omega = rng.next_f64() * std::f64::consts::TAU;
    let (rx, ry, rvx, rvy) = kepler_state(G * mt, a, ecc, nu, omega);
    // Split the relative state about the barycentre; `prim` was at the origin.
    let (f1, f2) = (m_bd / mt, m1 / mt);
    b.x[prim] = -f1 * rx;
    b.y[prim] = -f1 * ry;
    b._px[prim] = b.x[prim];
    b._py[prim] = b.y[prim];
    b.vx[prim] = -f1 * rvx;
    b.vy[prim] = -f1 * rvy;
    let comp = b.push(
        f2 * rx,
        f2 * ry,
        f2 * rvx,
        f2 * rvy,
        m_bd,
        BodyKind::BrownDwarf,
    );
    b.age_gyr[comp] = age_gyr;
    b.set_mass(comp, m_bd);
    spin_new_stellar_body(b, comp);
    Some(BinaryInfo {
        companion: comp,
        period_days: orbital_period_days(a, mt),
        a_au,
        ecc,
        mass_ratio: m_bd / m1,
        arch: BinaryArch::STypePrimary,
        a_crit_au: 0.0,
    })
}

/// A planned outer star of a hierarchical triple or quadruple.
#[derive(Clone, Copy, Debug)]
pub(in crate::physics) struct OuterStar {
    /// Mass in Earth masses.
    pub(in crate::physics) m: f64,
    /// Semi-major axis about the centre of mass of everything inside it, AU.
    pub(in crate::physics) a_au: f64,
    pub(in crate::physics) ecc: f64,
}

/// Plan a star on a wide orbit about an inner system of mass `m_in` whose
/// own widest orbit is `a_in_au`.
///
/// The semi-major axis is drawn from the observed wide-binary separation
/// distribution — log-normal in `log10(a/AU)` with median 100 AU and
/// 0.7 dex scatter — truncated at 1 AU and `OUTER_A_MAX_AU`, and rejected if
/// it falls below the Mardling & Aarseth (2001) stability limit
///   a_out / a_in > 2.8 · [(1+q)(1+e)/√(1-e)]^(2/5)
/// or below a periapsis of 3·a_in. The old log-uniform factor in [1, 20] piled
/// companions up just outside the stability edge instead of at the observed
/// separations.
///
/// `m1` is the primary mass, used only to scale the companion's mass ratio.
/// The q and e draws stay in the caller's stream; the a draw is taken from a
/// private stream keyed on the pair (the old a draw is still consumed, so the
/// caller's stream length is unchanged).
pub(in crate::physics) fn plan_outer_star(
    m1: f64,
    m_in: f64,
    a_in_au: f64,
    rng: &mut XorShift,
) -> Option<OuterStar> {
    // Mass-ratio density ~ q^1.5: wide, likely-captured outer stars share the
    // companion peak-toward-unity seen in field binaries.
    let q_lo = STAR_M_MIN / m1;
    if q_lo >= 1.0 {
        return None;
    }
    // Inverse CDF of density ~ q^1.5 on [q_lo, 1].
    let c = q_lo.powf(2.5);
    let q = (c + (1.0 - c) * rng.next_f64()).powf(1.0 / 2.5);
    let m = q * m1;
    // Thermal eccentricity distribution truncated at 0.8.
    let ecc = rng.next_f64().sqrt() * 0.8;
    let q_out = m / m_in;
    let crit = 2.8 * ((1.0 + q_out) * (1.0 + ecc) / (1.0 - ecc).sqrt()).powf(0.4);
    let a_floor = (a_in_au * crit).max(3.0 * a_in_au / (1.0 - ecc)).max(1.0);
    // Consume the old a draw: the private stream below must not change the
    // caller's draw count.
    let _ = rng.next_f64();
    let mut a_rng =
        XorShift::new(tilt_key(&[m1, m_in, a_in_au, q, ecc]) as u128 ^ 0x4F55_5445_5241);
    let mut a_au = f64::NAN;
    for _ in 0..64 {
        let cand = 10f64.powf(sample_normal(&mut a_rng, 2.0, 0.7));
        if cand.is_finite() && cand >= a_floor && cand <= OUTER_A_MAX_AU {
            a_au = cand;
            break;
        }
    }
    if !a_au.is_finite() {
        return None;
    }
    Some(OuterStar { m, a_au, ecc })
}

/// Add the planned outer star on its orbit about the centre of mass of every
/// body already in `b`. The inner system is translated as a rigid unit about
/// the new common COM, so its internal relative orbits are unchanged.
///
/// Returns the new star's index and the unit normal of its orbit about the
/// inner system, so the caller can put that star's own debris ring in the
/// plane the star orbits in.
pub(in crate::physics) fn place_outer_star(
    b: &mut Bodies,
    s: &OuterStar,
    age_gyr: f64,
    rng: &mut XorShift,
) -> (usize, [f64; 3]) {
    let au = au_in_gm();
    let n0 = b.len();
    let m_in: f64 = b.m[..n0].iter().sum();
    let mt = m_in + s.m;
    let mean_anom = rng.next_f64() * std::f64::consts::TAU;
    let nu = true_anomaly(solve_kepler(mean_anom, s.ecc), s.ecc);
    let omega = rng.next_f64() * std::f64::consts::TAU;
    // Wide companions are randomly oriented relative to the inner system
    // (cos i uniform), which is what drives Kozai-Lidov cycles in its
    // planets; close ones stay roughly aligned.
    let key = tilt_key(&[mean_anom, omega, s.a_au]);
    let (inc, node) = if s.a_au < 50.0 {
        tilt_rayleigh(key, 15.0)
    } else {
        tilt_isotropic(key)
    };
    let (rx, ry, rz, rvx, rvy, rvz) =
        kepler_state_incl(G * mt, s.a_au * au, s.ecc, nu, omega, inc, node);
    let (f_in, f_out) = (s.m / mt, m_in / mt);
    let (dx, dy, dz, dvx, dvy, dvz) = (
        f_in * rx,
        f_in * ry,
        f_in * rz,
        f_in * rvx,
        f_in * rvy,
        f_in * rvz,
    );

    // Single fused pass: accumulate the pre-shift COM and translate every
    // inner body by the same barycentric offset. Reading the pre-shift
    // values first keeps the COM bit-identical to a separate loop.
    let (mut cx, mut cy, mut cz, mut cvx, mut cvy, mut cvz) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n0 {
        let mi = b.m[i];
        let (xi, yi, zi) = (b.x[i], b.y[i], b.z[i]);
        let (vxi, vyi, vzi) = (b.vx[i], b.vy[i], b.vz[i]);
        cx += mi * xi;
        cy += mi * yi;
        cz += mi * zi;
        cvx += mi * vxi;
        cvy += mi * vyi;
        cvz += mi * vzi;
        let (nx, ny, nz) = (xi - dx, yi - dy, zi - dz);
        b.x[i] = nx;
        b.y[i] = ny;
        b.z[i] = nz;
        b.vx[i] = vxi - dvx;
        b.vy[i] = vyi - dvy;
        b.vz[i] = vzi - dvz;
        b._px[i] = nx;
        b._py[i] = ny;
        b._pz[i] = nz;
    }
    // The outer star sits at the (shifted) inner-system COM plus its own
    // barycentric offset.
    let star = push3(
        b,
        [
            cx / m_in + f_out * rx,
            cy / m_in + f_out * ry,
            cz / m_in + f_out * rz,
        ],
        [
            cvx / m_in + f_out * rvx,
            cvy / m_in + f_out * rvy,
            cvz / m_in + f_out * rvz,
        ],
        s.m,
        BodyKind::Star,
    );
    b.age_gyr[star] = age_gyr;
    b.set_mass(star, s.m);
    spin_new_stellar_body(b, star);

    // Normal of the star's orbit about the inner system (r × v of the relative
    // state), the plane its own disc is drawn in.
    let h = [
        ry * rvz - rz * rvy,
        rz * rvx - rx * rvz,
        rx * rvy - ry * rvx,
    ];
    let hm = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
    let normal = if hm > 0.0 {
        [h[0] / hm, h[1] / hm, h[2] / hm]
    } else {
        [0.0, 0.0, 1.0]
    };
    (star, normal)
}

/// Hill radius (Gm) of `star` about everything interior to its orbit.
///
/// Outer stars are placed in order, so every body already in `b` except
/// `star` is interior to it. The caller must compute this **before** spawning
/// the star's own frame: those planets are satellites of the star, not
/// interior mass, and including them would pull the reference centre toward
/// the star and shrink its Hill radius for the wrong reason.
pub(in crate::physics) fn outer_star_hill(b: &Bodies, star: usize) -> f64 {
    if b.dead[star] {
        return 0.0;
    }
    let (mut m_in, mut cx, mut cy, mut cz) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..b.len() {
        if i == star || b.dead[i] {
            continue;
        }
        let mi = b.m[i];
        m_in += mi;
        cx += mi * b.x[i];
        cy += mi * b.y[i];
        cz += mi * b.z[i];
    }
    if !(m_in > 0.0) {
        return 0.0;
    }
    let d = (b.x[star] - cx / m_in)
        .hypot(b.y[star] - cy / m_in)
        .hypot(b.z[star] - cz / m_in);
    d * (b.m[star] / (3.0 * m_in)).cbrt()
}

/// Build a planetary system around an outer star of a hierarchy, inside the
/// star's Hill sphere about the inner system.
///
/// `spawn_ms_frame` builds the frame in the reference plane, so the bodies are
/// re-embedded at the star (`embed_frame_at_host`) and rotated onto the star's
/// own disc plane (`rotate_frame_to_normal`). Planets, moons and belts then
/// share one disc. `disc_normal` is the unit normal of that plane.
///
/// `budget` is what the caller reserved for this star minus the ring's
/// minimum; the ring receives whatever this function leaves. A star whose
/// Hill sphere leaves less than three inner edges of room gets no planets —
/// the material there really is circumbinary/interstellar, which the ring
/// models. Returns the number of bodies added, the frame's belt
/// detectability proxy, and the frame's outer stability limit (`zone_hi_au`),
/// which the ring must start outside.
pub(in crate::physics) fn spawn_outer_star_system(
    b: &mut Bodies,
    star: usize,
    s: &OuterStar,
    r_hill_gm: f64,
    disc_normal: [f64; 3],
    budget: usize,
    rng: &mut XorShift,
) -> (usize, f64, f64) {
    if budget == 0 || b.dead[star] {
        return (0, 0.0, 0.0);
    }
    let au = au_in_gm();
    let r_hill_au = r_hill_gm / au;
    // The Hill radius is the hard ceiling. The star's closest approach to the
    // inner system caps it again (when the star is at periapsis the planets
    // must still clear it), and 60 AU keeps the frame inside the same
    // render/cluster envelope the ring uses.
    let q_star_au = s.a_au * (1.0 - s.ecc);
    let zone_hi = (0.40 * r_hill_au).min(0.50 * q_star_au).min(60.0);
    let r_star_au = (b.r[star] / au).max(1e-5);
    let p0 = compact_period_p0(rng);
    let zone_lo = inner_edge_au(p0, b.m[star], r_star_au);
    if !(zone_hi >= 3.0 * zone_lo) {
        return (0, 0.0, zone_hi);
    }
    let fr = Frame {
        centre: (b.x[star], b.y[star], b.vx[star], b.vy[star], b.m[star]),
        m_class_sun: b.m[star] / M_SUN_ME,
        lum: luminosity_of(b, star).max(1e-6),
        inner_au: zone_lo,
        a_lo_au: zone_lo,
        a_hi_au: zone_hi,
        hj_floor_au: (2.5 * r_star_au).max(0.005),
        occ_scale: 1.0,
        m_star: b.m[star],
        age_gyr: b.age_gyr[star],
        p_type: false,
    };
    let start = b.len();
    let belt_ir = spawn_ms_frame(b, &fr, budget, rng);
    let end = b.len();
    embed_frame_at_host(b, star, start, end);
    rotate_frame_to_normal(b, star, start, end, disc_normal, (0.0, 0.0));
    (end - start, belt_ir, zone_hi)
}

/// Radial window (AU) of an outer star's debris ring.
///
/// The ring lives between 15 % and 50 % of the star's Hill radius, but never
/// inside 1 AU, 3 stellar radii, or 1.05× the star's own planetary frame
/// (`frame_hi_au`, the frame's outer stability limit — a ring at 15 % of the
/// Hill radius would otherwise cut straight through the frame's planets).
/// It never reaches beyond 56 AU, and its outer edge is capped at 10 snow
/// lines. An M dwarf's ring therefore stays a few AU out while an A star's can
/// reach the 56 AU ceiling. `None` when the Hill sphere is smaller than the
/// floor, the frame fills the Hill sphere, or the annulus would be degenerate.
pub(in crate::physics) fn outer_ring_window(
    r_hill_au: f64,
    snow_line_au: f64,
    r_star_au: f64,
    frame_hi_au: f64,
) -> Option<(f64, f64)> {
    if !(r_hill_au.is_finite() && snow_line_au.is_finite() && r_star_au.is_finite()) {
        return None;
    }
    let a_hi = 56.0f64.min(0.5 * r_hill_au).min(10.0 * snow_line_au);
    let stellar_floor = 1.0f64.max(3.0 * r_star_au.max(0.0));
    // The frame's own outer edge (0 for a star whose frame was never spawned).
    let frame_floor = if frame_hi_au.is_finite() {
        1.05 * frame_hi_au.max(0.0)
    } else {
        0.0
    };
    let floor = stellar_floor.max(frame_floor);
    if !(floor < a_hi) {
        return None;
    }
    // Pull the inner edge in if the annulus would otherwise be thin, but never
    // below the stellar or frame floor.
    let a_lo = (0.15 * r_hill_au).max(floor).min((0.6 * a_hi).max(floor));
    (a_lo < a_hi).then_some((a_lo, a_hi))
}

/// A cold debris ring about an outer star of a hierarchy, `budget` bodies —
/// Kuiper-like, a 0.15–0.5 Hill-radius annulus capped at 10 snow lines and
/// 56 AU (see `outer_ring_window`).
///
/// Every other component of a multiple keeps its own proto-planetary material,
/// so the tertiary and quaternary stars get a ring of their own instead of
/// being point masses with nothing around them.
///
/// `spawn_belt_body` cannot place this: it assumes a centre in the reference
/// plane, and an outer star's orbit is tilted (`place_outer_star` spans z with
/// `kepler_state_incl`). `push_circular_about` takes the full 3D state instead,
/// and `normal` — the star's own disc plane — orients the ring. The orbits are
/// circular: a tracer ring this far out barely needs eccentricity, and an
/// eccentric version would have to keep each apoapsis clear of the inner
/// system, which the ring has no `a_hi` to bound.
///
/// `r_hill_gm` is the star's Hill radius, computed by `outer_star_hill`
/// before the star's frame is spawned; `frame_hi_au` is that frame's outer
/// stability limit (0 when it has none), which the ring starts outside.
/// Returns the ring's IR-excess detection proxy.
///
/// The ring's *total* mass follows the Kuiper-law `belt_mass_earth_outer`
/// times `OUTER_RING_MASS_FRAC`, rather than one 1e-6–1e-4 M⊕ tracer draw per
/// body: the number of tracers is a body-budget choice, so per-body masses
/// would make the ring's mass depend on the slider. `draw_masses_to_total`
/// keeps the measured total and lets the dominant/tracer split carry the
/// size distribution.
#[allow(clippy::too_many_arguments)]
pub(in crate::physics) fn spawn_outer_star_debris(
    b: &mut Bodies,
    star: usize,
    normal: [f64; 3],
    r_hill_gm: f64,
    frame_hi_au: f64,
    budget: usize,
    rng: &mut XorShift,
) -> f64 {
    if budget == 0 || b.dead[star] {
        return 0.0;
    }
    let au = au_in_gm();
    // The star's own snow line sets what the ring is made of and, through the
    // 10-snow-line cap, how far out it reaches.
    let snow_line_au = (2.7 * luminosity_of(b, star).max(1e-6).sqrt()).max(1.0);
    let r_star_au = (b.r[star] / au).max(1e-5);
    let Some((a_lo_au, a_hi_au)) =
        outer_ring_window(r_hill_gm / au, snow_line_au, r_star_au, frame_hi_au)
    else {
        return 0.0;
    };
    let m_star_sun = b.m[star] / M_SUN_ME;
    let total = belt_mass_earth_outer(m_star_sun, b.metallicity, b.age_gyr[star], rng)
        * OUTER_RING_MASS_FRAC;
    let masses = draw_masses_to_total(rng, budget, 1e-6, 1e-4, 1.8, total);
    for &m in masses.iter() {
        let a_au = a_lo_au + (a_hi_au - a_lo_au) * rng.next_f64();
        let phi = rng.next_f64() * std::f64::consts::TAU;
        // A cold belt: the population's own 2° inclination spread (see
        // `population_sigma_deg`) about the star's disc plane.
        let key = tilt_key(&[a_au, phi, b.m[star]]);
        let tilt = tilt_rayleigh(key, 2.0);
        let i = push_circular_about(
            b,
            star,
            normal,
            tilt,
            a_au * au,
            phi,
            m,
            classify_small_body(m),
        );
        b.origin[i] = BodyOrigin::KuiperCold;
        // `class_for(KuiperCold, ...)` is always Icy; the ring is the one place
        // where a Kuiper-origin body can sit inside the snow line, so its
        // composition is taken from the radius explicitly.
        b.class[i] = if a_au < snow_line_au {
            BodyClass::Rocky
        } else {
            BodyClass::Icy
        };
        b.bulk_density[i] = draw_density(rng, b.class[i]);
        b.r[i] = b.radius_now(i);
    }
    // A survey-yield proxy for the ring's own 24-μm excess, over the same
    // mass-weighted representative radius the frame's belt proxy uses.
    let a_rep = (a_lo_au * a_hi_au).sqrt();
    debris_excess_detectability(total, luminosity_of(b, star), m_star_sun, a_rep)
}

/// Choose S-type or P-type, then build the planetary system inside the
/// Holman-Wiegert stability limits.
///
/// A wide S-type pair hosts **two** systems: each component keeps its own
/// protoplanetary disc, so the companion gets planets and debris of its own
/// inside its own stability zone. The two discs are tilted independently
/// (`disc_tilt_for_binary`), so the systems need not be coplanar with each
/// other or with the pair. Close pairs keep one (the material there is
/// circumbinary, which is what the P-type branch models).
pub(in crate::physics) fn spawn_binary_planets(
    b: &mut Bodies,
    prim: usize,
    bi: &mut BinaryInfo,
    remaining: usize,
    a_outer_limit_au: f64,
    rng: &mut XorShift,
) -> f64 {
    let au = au_in_gm();
    let comp = bi.companion;
    let (m1, m2) = (b.m[prim], b.m[comp]);
    let mt = m1 + m2;
    let p0 = compact_period_p0(rng);

    // S-type host: usually the primary, occasionally the secondary when the
    // mass ratio favours it.
    let host = if rng.next_f64() < 0.5 * m2 / m1 {
        comp
    } else {
        prim
    };
    let other = if host == prim { comp } else { prim };
    // Each S-type component's disc is drawn independently: the pair's two
    // planetary systems are not assumed to be coplanar with the pair or with
    // each other. The tilt also shrinks that component's stable zone, because
    // a Kozai cycle at inclination i raises the apastron by up to (1 + sin i).
    let host_tilt = disc_tilt_for_binary(
        tilt_key(&[bi.a_au, bi.ecc, b.m[host]]) ^ 0x484F_5354,
        bi.a_au,
    );
    let other_tilt = disc_tilt_for_binary(
        tilt_key(&[bi.a_au, bi.ecc, b.m[other]]) ^ 0x434F_4D50,
        bi.a_au,
    );
    let a_crit_s = hw_critical_s(bi.a_au, bi.ecc, b.m[other] / mt);
    let a_hi_s = HW_MARGIN_S * a_crit_s;
    let a_hi_host = a_hi_s.min(a_outer_limit_au) * kozai_zone_factor(host_tilt);
    let r_host_au = (b.r[host] / au).max(1e-5);
    let inner_s = inner_edge_au(p0, b.m[host], r_host_au);

    // P-type probability: circumbinary planets are a minority even around the
    // tightest binaries (`CBP_OCC_MAX`, a few to ~20 % of close EBs), ramping
    // linearly in log(a) to zero for wide pairs, where the stable zone is far
    // outside the disk that formed them.
    let p_prob = if bi.a_au <= BIN_P_TYPE_BELOW_AU {
        CBP_OCC_MAX
    } else if bi.a_au >= BIN_S_TYPE_ABOVE_AU {
        0.0
    } else {
        CBP_OCC_MAX
            * (1.0
                - (bi.a_au / BIN_P_TYPE_BELOW_AU).ln()
                    / (BIN_S_TYPE_ABOVE_AU / BIN_P_TYPE_BELOW_AU).ln())
    };
    // S-type needs enough room between the host's inner edge and the
    // (tilt-shrunk) Holman-Wiegert limit to fit a compact planetary system.
    let s_ok = a_hi_host >= 3.0 * inner_s;
    // P-type also needs its stable zone to start inside the outer limit.
    let p_ok = HW_MARGIN_P * hw_critical_p(bi.a_au, bi.ecc, m2 / mt) < a_outer_limit_au;
    // If only one architecture fits, its zone still hosts planets at the same
    // low rate: a tight pair has a circumbinary zone, but `CBP_OCC_MAX` is the
    // occurrence, not a certainty. (A pair with no room for either zone gets
    // no planets.) The draw is taken on both one-zone branches so the stream
    // stays consistent with the two-zone case.
    let use_p = match (s_ok, p_ok) {
        (true, true) | (false, true) => rng.next_f64() < p_prob,
        (true, false) | (false, false) => false,
    };

    if use_p {
        let a_crit_p = hw_critical_p(bi.a_au, bi.ecc, m2 / mt);
        let lum = luminosity_of(b, prim) + luminosity_of(b, comp);
        let r_au = (b.r[prim].max(b.r[comp]) / au).max(1e-5);
        // Circumbinary planets sit outside the binary's disk cavity: the
        // innermost one has P ~ 50-200 d, not the 2-20 d of a stellar disk.
        let p0_cb = 50.0 * 86_400.0 / time_unit_s() * (1.0 + 3.0 * rng.next_f64());
        let inner = inner_edge_au(p0_cb, mt, r_au);
        bi.arch = BinaryArch::PType;
        bi.a_crit_au = a_crit_p;
        // The binary was placed about the barycentre, which is still at the
        // origin, so the P-type frame uses a zero-offset COM at rest.
        let fr = Frame {
            centre: (0.0, 0.0, 0.0, 0.0, mt),
            // The planet-count class, compact-chain mean and giant mass cap
            // follow the mass of the *disc*, which for a circumbinary planet
            // is the pair total, not the primary alone.
            m_class_sun: mt / M_SUN_ME,
            lum: lum.max(1e-6),
            inner_au: inner,
            a_lo_au: inner.max(HW_MARGIN_P * a_crit_p),
            a_hi_au: a_outer_limit_au,
            // Circumbinary hot Jupiters do not exist (the disk cavity is
            // wider), so the P-type limit is the floor and the `a_hj <=
            // a_top` check below then rejects every one of them.
            hj_floor_au: (HW_MARGIN_P * a_crit_p).max(0.005),
            occ_scale: BIN_OCC_P,
            m_star: mt,
            age_gyr: b.age_gyr[if m1 >= m2 { prim } else { comp }],
            p_type: true,
        };
        // No circumbinary planets are known around binaries with P < ~7 d.
        if bi.period_days >= 7.0 {
            spawn_ms_frame(b, &fr, remaining, rng)
        } else {
            0.0
        }
    } else {
        bi.arch = if host == prim {
            BinaryArch::STypePrimary
        } else {
            BinaryArch::STypeSecondary
        };
        bi.a_crit_au = a_crit_s;
        // S-type planets orbit the host's current state; the companion
        // contributes half its light to the outer-HZ estimate only.
        let fr = Frame {
            centre: (b.x[host], b.y[host], b.vx[host], b.vy[host], b.m[host]),
            m_class_sun: b.m[host] / M_SUN_ME,
            lum: (luminosity_of(b, host) + 0.5 * luminosity_of(b, other)).max(1e-6),
            inner_au: inner_s,
            a_lo_au: inner_s,
            a_hi_au: a_hi_host,
            hj_floor_au: (2.5 * r_host_au).max(0.005),
            occ_scale: s_type_occurrence_scale(bi.a_au),
            m_star: b.m[host],
            age_gyr: b.age_gyr[host],
            p_type: false,
        };

        // ---- The other star's own system ----
        // Each component of an S-type pair keeps its own disc, so the companion
        // is a system in its own right, inside its own stability zone — the
        // pair as seen from its side. A zone too small to hold a compact chain
        // gets none: that is the regime where the material really is
        // circumbinary, which the P-type branch models. Everything here draws
        // from a private stream keyed on the pair, so the host's stream — and
        // every system seeded after this one — is untouched.
        let mut comp_rng =
            XorShift::new(tilt_key(&[bi.a_au, bi.ecc, b.m[other]]) as u128 ^ 0x5345_434F_4E44);
        let p0_other = compact_period_p0(&mut comp_rng);
        // Same limit as the host's, with the roles swapped and the companion's
        // own disc tilt folded in: what the pair looks like from the companion.
        let a_hi_2 = (HW_MARGIN_S * hw_critical_s(bi.a_au, bi.ecc, b.m[host] / mt))
            .min(a_outer_limit_au)
            * kozai_zone_factor(other_tilt);
        let r_other_au = (b.r[other] / au).max(1e-5);
        let inner_2 = inner_edge_au(p0_other, b.m[other], r_other_au);
        // Its share of the pair's mass, capped at half so the host keeps the
        // larger half of the budget at any body count.
        let comp_share = ((remaining as f64) * b.m[other] / mt) as usize;
        let comp_budget = comp_share.min(remaining / 2);
        // Same room rule as the host's `s_ok`: a compact system needs three
        // inner edges inside its zone. Eccentric pairs and inclined discs
        // shrink both zones (`hw_critical_s` folds in `e`, the Kozai guard
        // folds in the tilt), which is correct — a 0.2 AU zone still holds an
        // M dwarf's whole chain.
        //
        // Any non-zero budget spawns a frame: 1–3 bodies cannot hold a chain,
        // but they still support a belt or a single planet, and a companion
        // that co-formed with the pair should not be a bare star merely
        // because the slider is low.
        let comp_any = a_hi_2 >= 3.0 * inner_2 && comp_budget > 0;

        let host_start = b.len();
        let mut belt_ir = spawn_ms_frame(
            b,
            &fr,
            remaining - if comp_any { comp_budget } else { 0 },
            rng,
        );
        let host_end = b.len();
        // Tilt the host's whole frame (planets, moons, belts, comets) onto its
        // disc plane. The bodies were built about (x, y) with z = 0, so the
        // embedding step is a no-op for an S-type star in the reference plane
        // and the rotation is a rigid turn about the host.
        embed_frame_at_host(b, host, host_start, host_end);
        rotate_frame_to_normal(b, host, host_start, host_end, [0.0, 0.0, 1.0], host_tilt);
        if comp_any {
            let fr2 = Frame {
                centre: (b.x[other], b.y[other], b.vx[other], b.vy[other], b.m[other]),
                m_class_sun: b.m[other] / M_SUN_ME,
                // Symmetric to the host's frame: each star's own light, plus
                // half of the other's for the outer-HZ estimate.
                lum: (luminosity_of(b, other) + 0.5 * luminosity_of(b, host)).max(1e-6),
                inner_au: inner_2,
                a_lo_au: inner_2,
                a_hi_au: a_hi_2,
                hj_floor_au: (2.5 * r_other_au).max(0.005),
                // The pair suppresses planet formation for both components
                // equally, so the companion uses the same separation-dependent
                // factor as the host.
                occ_scale: s_type_occurrence_scale(bi.a_au),
                m_star: b.m[other],
                age_gyr: b.age_gyr[other],
                p_type: false,
            };
            let other_start = b.len();
            belt_ir += spawn_ms_frame(b, &fr2, comp_budget, &mut comp_rng);
            let other_end = b.len();
            embed_frame_at_host(b, other, other_start, other_end);
            rotate_frame_to_normal(
                b,
                other,
                other_start,
                other_end,
                [0.0, 0.0, 1.0],
                other_tilt,
            );
        }
        belt_ir
    }
}
