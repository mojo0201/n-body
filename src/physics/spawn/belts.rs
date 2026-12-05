//! Spawn belts, trojans and background populations.
//!
//! Belt members are "tracers": a handful of bodies each carrying a real
//! debris mass and standing in for a much larger swarm. Counts and masses
//! are calibrated against the observed asteroid and Kuiper belts, and
//! every tracer is capped in mass so it can never dominate collisions.

use super::*;

/// Fewest tracers of one belt population, so even a thin belt is visible.
pub(in crate::physics) const BELT_MIN_TRACERS: usize = 3;
/// Upper limit of tracers for one belt part.
pub(in crate::physics) const BELT_MAX_TRACERS_PER_PART: usize = 1000;

/// Reference belt mass (M⊕) that receives `BELT_TRACER_SCALE` tracers.
pub(in crate::physics) const BELT_REF_MASS: f64 = 0.01;

/// Tracers per `BELT_REF_MASS` of belt mass. Each tracer therefore stands
/// for `BELT_REF_MASS / BELT_TRACER_SCALE` = 5×10⁻⁷ M⊕ of real debris, about a
/// 100 km asteroid. The Solar System's main belt (≈5×10⁻⁴ M⊕) has roughly
/// 200 asteroids that large, so a belt of that mass gets about that many —
/// 400 by this scale, of which the preset's proportional split then grants it
/// 87. That is why the preset pins its count instead (see `spawn_belts`).
pub(in crate::physics) const BELT_TRACER_SCALE: f64 = 20_000.0;

/// Smallest mass (M⊕) a single tracer may carry (a ~100 km asteroid). Total
/// belt mass is conserved, so a light belt has fewer tracers rather than
/// lighter ones.
pub(in crate::physics) const BELT_MIN_TRACER_MASS: f64 = 1e-6;

/// Largest mass (M⊕) a single tracer may carry. Prevents a heavy belt
/// from producing body-scale collisions that dominate the dynamics.
pub(in crate::physics) const BELT_MAX_TRACER_MASS: f64 = 0.1;

/// Hilda mass as a fraction of `spec.total_mass`. Real Hildas total
/// ~10⁻⁶ M⊕ — ~0.2 % of the asteroid belt — so 0.2 % is the observed share;
/// the tracers still stay well below body-scale.
pub(in crate::physics) const HILDA_MASS_FRAC: f64 = 0.002;

/// Intrinsic probability that a star of mass `m_sun` of age `age_gyr` hosts a
/// leftover planetesimal belt.
///
/// This is an occurrence rate, not a detection rate: belts form generically
/// and persist even when too faint for IR-excess or millimetre surveys (whose
/// 2–25 % rates are a different quantity, so this is a modelling assumption,
/// not a measured number). Most field stars are assumed to form and retain a
/// planetesimal belt — ~80 % at 2 Gyr, the Solar System keeps two — with the
/// remainder either never forming one or having it cleared early. The rate
/// rises toward the youngest systems, where the birth disk has not yet been
/// cleared: ~0.90 at 0 Gyr, flat after 2 Gyr. Massive stars are slightly more
/// likely to show debris, M dwarfs slightly less.
pub(in crate::physics) fn debris_belt_occurrence_fraction(m_sun: f64, age_gyr: f64) -> f64 {
    let mass_factor = if m_sun < 0.5 {
        0.85
    } else if m_sun < 2.5 {
        1.0
    } else {
        1.05
    };
    // Clearing e-folding of 0.5 Gyr: a 100-Myr system is still 82 % "born with".
    let young = 0.10 * (-age_gyr.max(0.0) / 0.5).exp();
    ((0.78 + young) * mass_factor).min(0.95)
}

/// Expected detection probability of a debris belt's infrared excess.
///
/// A survey-yield proxy, not radiative transfer. The belt's planetesimal mass
/// is converted to dust at a fixed cascade ratio, the grains are put at the
/// blow-out size `s = 3 L*/(16π G M* c ρ)`, and the blackbody cross-section
/// `A = 3 M_dust/(4 ρ s)` gives `f = A/(4π a²)`. An excess is called
/// detectable around a flux ratio `f = 5e-5` with a 0.5-dex soft edge.
/// The constants are fitted so the *old solar-type* rate lands at the observed
/// ~20 % IR-excess yield, while the spawner's intrinsic belt occurrence is
/// ~78 % — the two numbers are different quantities and the census reports
/// both.
///
/// `outer_mass_earth` is the belt's planetesimal mass (M⊕), `l_star_sun` /
/// `m_star_sun` the host's luminosity and mass in solar units, and
/// `a_belt_au` the belt's representative radius. Returns 0 for non-positive
/// inputs.
pub fn debris_excess_detectability(
    outer_mass_earth: f64,
    l_star_sun: f64,
    m_star_sun: f64,
    a_belt_au: f64,
) -> f64 {
    if !(outer_mass_earth > 0.0 && l_star_sun > 0.0 && m_star_sun > 0.0 && a_belt_au > 0.0)
        || !outer_mass_earth.is_finite()
    {
        return 0.0;
    }
    // Dust mass as a fraction of the planetesimal mass (collision cascade).
    const DUST_TO_PLANETESIMAL: f64 = 1e-4;
    // Icy grain bulk density, kg/m³.
    const GRAIN_DENSITY: f64 = 1000.0;
    // 24-μm excess threshold and the soft edge in dex. The threshold is
    // fitted to the observed old-star yield given the spawner's belt-mass
    // distribution; it sits in the range WISE/Spitzer reach for old field
    // stars.
    const F_THRESHOLD: f64 = 5e-5;
    const EDGE_DEX: f64 = 0.5;
    let m_dust = outer_mass_earth * 5.9722e24 * DUST_TO_PLANETESIMAL;
    let l_w = l_star_sun * 3.828e26;
    let m_kg = m_star_sun * 1.989e30;
    let s_blow = 3.0 * l_w
        / (16.0 * std::f64::consts::PI * 6.6743e-11 * m_kg * 2.997_924_58e8 * GRAIN_DENSITY);
    if !(s_blow.is_finite() && s_blow > 0.0) {
        return 0.0;
    }
    let area = 3.0 * m_dust / (4.0 * GRAIN_DENSITY * s_blow);
    let a_m = a_belt_au * 1.495_978_707e11;
    let f = area / (4.0 * std::f64::consts::PI * a_m * a_m);
    let dex = (f.max(1e-30).log10() - F_THRESHOLD.log10()) / EDGE_DEX;
    let t = dex.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Median inner (asteroid-like) belt mass in Earth masses, with a
/// log-normal scatter. Calibrated so a solar analogue at 4.6 Gyr has
/// ~5×10⁻⁴ M⊕ — the real asteroid belt. The `(1 + t/0.3 Gyr)⁻¹`
/// factor models collisional depletion over a 300-Myr timescale
/// (Wyatt 2008): a 100-Myr belt is ~13× heavier than a 5-Gyr one.
pub(in crate::physics) fn belt_mass_earth(
    m_sun: f64,
    feh: f64,
    age_gyr: f64,
    rng: &mut XorShift,
) -> f64 {
    // 0.008 gives 4.9e-4 Me at 4.6 Gyr: the real main belt (3.0e21 kg).
    let baseline = 0.008 * m_sun * 10f64.powf(1.5 * feh);
    let scatter = 10f64.powf(sample_normal(rng, 0.0, 1.0).clamp(-2.0, 2.0));
    baseline * scatter * (1.0 + age_gyr / 0.3).powf(-1.0)
}

/// Median outer (Kuiper-like) belt mass in Earth masses, with a
/// log-normal scatter. Calibrated so a solar analogue at 4.6 Gyr has
/// ~0.03 M⊕ — the observed cold classical Kuiper belt. The mild
/// `(1 + t/3 Gyr)⁻⁰·³` factor reflects that a primordial cold belt is
/// barely collisionally depleted, unlike the inner belt above.
pub(in crate::physics) fn belt_mass_earth_outer(
    m_sun: f64,
    feh: f64,
    age_gyr: f64,
    rng: &mut XorShift,
) -> f64 {
    let baseline = 0.035 * m_sun * 10f64.powf(1.5 * feh);
    let scatter = 10f64.powf(sample_normal(rng, 0.0, 1.0).clamp(-2.0, 2.0));
    baseline * scatter * (1.0 + age_gyr / 3.0).powf(-0.3)
}

/// Kirkwood gaps: the 3:1, 5:2, 7:3 and 2:1 mean-motion resonances with
/// a giant at `a_giant_au`. A p:q resonance (giant : body periods) lies
/// at `a = a_giant * (q/p)^(2/3)`.
pub(in crate::physics) fn kirkwood_gaps(a_giant_au: f64) -> Vec<Gap> {
    kirkwood_gaps_for(a_giant_au, JUPITER_MASS)
}

/// As `kirkwood_gaps`, scaled to the giant's actual mass (M⊕).
pub(in crate::physics) fn kirkwood_gaps_for(a_giant_au: f64, m_giant: f64) -> Vec<Gap> {
    let mu = m_giant / M_SUN_ME;
    let w = a_giant_au * mu.powf(2.0 / 7.0) * 0.05;
    let at = |p: f64, q: f64| a_giant_au * (q / p).powf(2.0 / 3.0);
    // The (q/p)^(2/3) factors are 0.48, 0.54, 0.57, 0.63, so this literal
    // order is already ascending; no post-sort is needed.
    vec![
        Gap {
            a_au: at(3.0, 1.0),
            width_au: w * 1.5,
        },
        Gap {
            a_au: at(5.0, 2.0),
            width_au: w * 0.8,
        },
        Gap {
            a_au: at(7.0, 3.0),
            width_au: w * 0.6,
        },
        Gap {
            a_au: at(2.0, 1.0),
            width_au: w * 2.0,
        },
    ]
}

/// Number of tracers a belt of mass `mass` (M⊕) receives, capped at
/// `budget`. Linear in mass: doubling the mass doubles the count. Two
/// floors apply — a physical one (`BELT_MIN_TRACER_MASS`) and a
/// visibility one (`BELT_MIN_TRACERS`) — neither of which exceeds
/// `budget`.
pub(in crate::physics) fn tracers_for_mass(mass: f64, budget: usize) -> usize {
    if mass <= 0.0 || !mass.is_finite() {
        return 0;
    }
    let by_mass = (BELT_TRACER_SCALE * mass / BELT_REF_MASS).round() as usize;
    let by_floor = (mass / BELT_MIN_TRACER_MASS).floor() as usize;
    by_mass
        .min(by_floor)
        .min(budget)
        .min(BELT_MAX_TRACERS_PER_PART)
        .max(BELT_MIN_TRACERS.min(budget))
}

pub(in crate::physics) fn crosses_gap(a_au: f64, gaps: &[Gap]) -> bool {
    gaps.iter().any(|g| (a_au - g.a_au).abs() < g.width_au)
}

/// Draw a semi-major axis in `[lo, hi]` AU that is outside every gap.
/// Returns `None` if 16 consecutive draws all land in gaps.
pub(in crate::physics) fn draw_a_outside_gaps(
    rng: &mut XorShift,
    lo: f64,
    hi: f64,
    gaps: &[Gap],
) -> Option<f64> {
    for _ in 0..16 {
        let a = lo + (hi - lo) * rng.next_f64();
        if !crosses_gap(a, gaps) {
            return Some(a);
        }
    }
    None
}

/// Draw a semi-major axis in `[lo, hi]` AU for an outer (Kuiper-like)
/// belt, outside every gap. The surface density falls as a⁻¹·⁵, so the
/// number of bodies per unit a goes as a⁻⁰·⁵; drawing sqrt(a) uniformly
/// gives exactly that distribution. Falls back to a flat draw when `hi`
/// is not finite.
pub(in crate::physics) fn draw_a_outer(
    rng: &mut XorShift,
    lo: f64,
    hi: f64,
    gaps: &[Gap],
) -> Option<f64> {
    if !(hi.is_finite() && lo > 0.0 && hi > lo) {
        return draw_a_outside_gaps(rng, lo, hi, gaps);
    }
    let (s_lo, s_hi) = (lo.sqrt(), hi.sqrt());
    for _ in 0..16 {
        let s = s_lo + (s_hi - s_lo) * rng.next_f64();
        let a = s * s;
        if !crosses_gap(a, gaps) {
            return Some(a);
        }
    }
    None
}

/// Spawn one belt body on a Keplerian orbit about `centre`. `a_au` is
/// the semi-major axis in AU; `centre` is (x, y, vx, vy, mass). The AU
/// value is converted to gm only where `kepler_state` needs it, so
/// `class_for` sees exactly the `a_au` the caller used for gap checks.
#[allow(clippy::too_many_arguments)]
pub(in crate::physics) fn spawn_belt_body(
    b: &mut Bodies,
    centre: (f64, f64, f64, f64, f64),
    a_au: f64,
    e: f64,
    m: f64,
    origin: BodyOrigin,
    snow_line_au: f64,
    rng: &mut XorShift,
) -> usize {
    // 0.99 so sungrazing comets (e = 1 - q/a) keep their intended perihelion.
    let e = e.clamp(0.0, 0.99);
    let mean_anom = rng.next_f64() * std::f64::consts::TAU;
    let nu = true_anomaly(solve_kepler(mean_anom, e), e);
    let omega = rng.next_f64() * std::f64::consts::TAU;
    let (cx, cy, cvx, cvy, mc) = centre;
    let key = tilt_key(&[mean_anom, omega, a_au]);
    let (inc, node) = match population_sigma_deg(origin, a_au) {
        Some(sigma) => tilt_rayleigh(key, sigma),
        None => tilt_isotropic(key),
    };
    let (x, y, z, vx, vy, vz) =
        kepler_state_incl(G * mc, a_au * au_in_gm(), e, nu, omega, inc, node);
    let kind = classify_small_body(m);
    let i = push3(b, [cx + x, cy + y, z], [cvx + vx, cvy + vy, vz], m, kind);
    b.origin[i] = origin;
    b.class[i] = class_for(origin, a_au, snow_line_au);
    b.bulk_density[i] = draw_density(rng, b.class[i]);
    b.r[i] = b.radius_now(i);
    i
}

/// Angle (rad), mass (M⊕) and index of the spawned giant nearest to `a_au`
/// about `centre`, if one lies within 10 %. A single planet scan yields all
/// three, so callers that need more than one (trojan placement + Hilda gating)
/// only pay for one pass.
pub(in crate::physics) fn giant_near(
    b: &Bodies,
    centre: (f64, f64, f64, f64, f64),
    a_au: f64,
) -> Option<(f64, f64, usize)> {
    let au = au_in_gm();
    let mut best: Option<(f64, f64, f64, usize)> = None; // (delta, angle, mass, index)
    for i in 0..b.len() {
        if b.dead[i]
            || b.kind[i] != BodyKind::Planet
            || b.origin[i] != BodyOrigin::Spawned
            || b.m[i] <= 50.0
        {
            continue;
        }
        // Compare the semi-major axis (vis-viva), not the instantaneous
        // radius, so eccentric giants still match their trojan clusters.
        // Full 3D state: systems are tilted, and a 2D vis-viva would give
        // every inclined giant the wrong `a` (and hence drop its Trojans).
        let (dx, dy, dz) = (b.x[i] - centre.0, b.y[i] - centre.1, b.z[i]);
        let (dvx, dvy, dvz) = (b.vx[i] - centre.2, b.vy[i] - centre.3, b.vz[i]);
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        let v2 = dvx * dvx + dvy * dvy + dvz * dvz;
        let inv_a = 2.0 / r - v2 / (G * (centre.4 + b.m[i]));
        if inv_a <= 0.0 {
            continue; // unbound
        }
        let d = (1.0 / inv_a / au - a_au).abs();
        if d < 0.1 * a_au && best.is_none_or(|(bd, _, _, _)| d < bd) {
            best = Some((d, dy.atan2(dx), b.m[i], i));
        }
    }
    best.map(|(_, ang, m, i)| (ang, m, i))
}

/// Angle (rad) of the spawned giant nearest to `a_au` about `centre`,
/// if one lies within 10 %. Thin wrapper over [`giant_near`].
pub(in crate::physics) fn giant_angle(
    b: &Bodies,
    centre: (f64, f64, f64, f64, f64),
    a_au: f64,
) -> Option<f64> {
    giant_near(b, centre, a_au).map(|(ang, _, _)| ang)
}

/// Mass (M⊕) of the spawned giant nearest to `a_au` about `centre`, if
/// one lies within 10 %. Thin wrapper over [`giant_near`].
pub(in crate::physics) fn giant_mass_near(
    b: &Bodies,
    centre: (f64, f64, f64, f64, f64),
    a_au: f64,
) -> Option<f64> {
    giant_near(b, centre, a_au).map(|(_, m, _)| m)
}

/// Spawn a Trojan at the L4 (`lead = +1`) or L5 (`lead = -1`) point of the
/// giant at index `giant`, in that giant's own orbital plane.
///
/// The L4/L5 offset is measured from the giant's current direction in the
/// plane normal to its angular momentum, so a tilted system gets its cloud in
/// the giant's plane rather than 60° away from it in projection.
pub(in crate::physics) fn spawn_trojan(
    b: &mut Bodies,
    centre: (f64, f64, f64, f64, f64),
    a_gm: f64,
    giant: usize,
    lead: f64,
    m: f64,
    rng: &mut XorShift,
) -> usize {
    let e = rng.next_f64() * 0.05;
    // A little scatter around the Lagrange point.
    let jitter = (rng.next_f64() - 0.5) * 0.7; // ±20 degrees
    let omega = lead * std::f64::consts::PI / 3.0 + jitter;
    let (cx, cy, cvx, cvy, mc) = centre;
    // Build the cloud in the giant's orbital plane: `u` points from the host to
    // the giant, `n` is its orbit normal, and `v = n × u` completes the frame.
    let c3 = [cx, cy, 0.0, cvx, cvy, 0.0];
    let n = orbit_normal(b, giant, c3);
    let rx = b.x[giant] - cx;
    let ry = b.y[giant] - cy;
    let rz = b.z[giant];
    let rm = (rx * rx + ry * ry + rz * rz).sqrt();
    let (u, v) = if rm > 0.0 {
        let u = [rx / rm, ry / rm, rz / rm];
        (
            u,
            [
                n[1] * u[2] - n[2] * u[1],
                n[2] * u[0] - n[0] * u[2],
                n[0] * u[1] - n[1] * u[0],
            ],
        )
    } else {
        plane_basis_pub(n)
    };
    // Only the inclination is taken from the tilt draw: a random longitude of
    // the ascending node would rotate the orbit's azimuth, which is exactly
    // where the L4/L5 offset lives — a random node smears the cloud around
    // the whole orbit instead of leaving it 60° from the giant. The draw is
    // still consumed so the RNG stream is unchanged.
    let (inc, _node) = tilt_rayleigh(
        tilt_key(&[omega, a_gm, e]),
        population_sigma_deg(BodyOrigin::Trojan, 0.0).unwrap_or(12.0),
    );
    let (lx, ly, lz, lvx, lvy, lvz) = kepler_state_incl(G * mc, a_gm, e, 0.0, omega, inc, 0.0);
    let kind = classify_small_body(m);
    let pos = [
        cx + u[0] * lx + v[0] * ly + n[0] * lz,
        cy + u[1] * lx + v[1] * ly + n[1] * lz,
        u[2] * lx + v[2] * ly + n[2] * lz,
    ];
    let vel = [
        cvx + u[0] * lvx + v[0] * lvy + n[0] * lvz,
        cvy + u[1] * lvx + v[1] * lvy + n[1] * lvz,
        u[2] * lvx + v[2] * lvy + n[2] * lvz,
    ];
    let i = push3(b, pos, vel, m, kind);
    b.origin[i] = BodyOrigin::Trojan;
    // Trojan clouds are icy planetesimals trapped at L4/L5.
    b.class[i] = BodyClass::Icy;
    b.bulk_density[i] = draw_density(rng, b.class[i]);
    b.r[i] = b.radius_now(i);
    i
}

/// One part of a belt that will receive bodies.
pub(in crate::physics) enum BeltPart<'a> {
    Inner(&'a InnerBelt),
    Outer(&'a OuterPopulation),
    Trojan(&'a Trojan, usize),
}

/// A small population of scattered background bodies — interstellar
/// interlopers and escaped belt members. Real systems have a handful,
/// not hundreds: Poisson mean of 2, capped at 8.
pub(in crate::physics) fn spawn_background(
    b: &mut Bodies,
    centre: (f64, f64, f64, f64, f64),
    snow_line_au: f64,
    window: (f64, f64),
    budget: usize,
    rng: &mut XorShift,
) {
    let lo = 5.0f64.max(window.0);
    let hi = 56.0f64.min(window.1);
    if lo >= hi {
        return;
    }
    let n = poisson(rng, 2.0).min(8).min(budget);
    for _ in 0..n {
        let a_au = lo + rng.next_f64() * (hi - lo);
        let e = sample_rayleigh(rng, 0.30).min(0.9);
        // Orbit must stay inside the stable window (periapsis and apoapsis).
        if a_au * (1.0 - e) < window.0 || a_au * (1.0 + e) > window.1 {
            continue;
        }
        let m = sample_mass_power_law(rng, 1e-6, 1e-4, 1.8);
        spawn_belt_body(
            b,
            centre,
            a_au,
            e,
            m,
            BodyOrigin::BackgroundDebris,
            snow_line_au,
            rng,
        );
    }
}

/// Spawn the bodies of `spec` about `centre`, using at most `budget`
/// bodies.
///
/// Tracers, not real bodies: a thin belt still gets a few, a massive one
/// is capped by the budget. When the parts want more than the budget, it
/// is shared in proportion to each part's demand (linear in mass), so a
/// population with twice the mass keeps twice the tracers.
///
/// A part may instead *pin* its count (`InnerBelt::tracers` /
/// `OuterPopulation::tracers`, from a preset). Pinned counts are taken off
/// the top of `budget` first and the rest is shared as above, which is how a
/// preset feeds one part without changing the total: the Solar System uses it
/// to give the main belt 300 tracers out of the same 1000-body budget.
pub(in crate::physics) fn spawn_belts(
    b: &mut Bodies,
    centre: (f64, f64, f64, f64, f64),
    spec: &BeltSpec,
    snow_line_au: f64,
    budget: usize,
    rng: &mut XorShift,
) {
    if budget == 0 {
        return;
    }
    let au = au_in_gm();

    // Resolve the giant each trojan cluster sits near, once per cluster:
    // its mass gates the Hilda block below, its angle places the L4/L5
    // bodies. One planet scan per cluster instead of two.
    let trojan_giants: Vec<Option<(f64, f64, usize)>> = spec
        .trojans
        .iter()
        .map(|t| giant_near(b, centre, t.giant_a_au))
        .collect();

    // Hildas: a 3:2 group about a Saturn-mass or heavier giant (>= 95 M⊕). They
    // take their share of the budget first.
    let hilda_giant = spec
        .trojans
        .iter()
        .zip(&trojan_giants)
        .find(|(_, g)| g.is_some_and(|(_, m, _)| m >= 95.0))
        .map(|(t, _)| t.giant_a_au);
    let n_hilda = if hilda_giant.is_some() {
        (budget / 20).clamp(1, 30).min(budget)
    } else {
        0
    };
    let avail = budget - n_hilda;

    // Plan: (part, wanted count, mass weight). The weight only matters
    // if total demand exceeds `avail`.
    let mut plan: Vec<(BeltPart, usize, f64)> = Vec::new();
    let want = |mass: f64| -> usize { tracers_for_mass(mass, avail) };
    if let Some(inner) = &spec.inner {
        plan.push((
            BeltPart::Inner(inner),
            want(spec.total_mass * inner.mass_frac),
            inner.mass_frac,
        ));
    }
    if let Some(outer) = &spec.outer {
        for pop in &outer.populations {
            plan.push((
                BeltPart::Outer(pop),
                want(spec.outer_mass * pop.mass_frac),
                pop.mass_frac,
            ));
        }
    }
    for (ti, (t, g)) in spec.trojans.iter().zip(&trojan_giants).enumerate() {
        // L4/L5 need a giant and are stable only if m_giant / m_host < 0.0385
        // (Routh limit).
        match g {
            Some((_, mg, _)) if mg / centre.4 <= 0.0385 => {}
            _ => continue,
        }
        plan.push((
            BeltPart::Trojan(t, ti),
            want(spec.total_mass * t.mass_frac),
            t.mass_frac,
        ));
    }

    // Authored tracer counts come off the top of the budget, in plan order, so
    // a preset can pin (say) its main-belt count without changing
    // `belt_budget`. Pinned parts are removed from the proportional split
    // below, because a preset that asks for a number should get that number or
    // nothing — never a silently scaled version of it.
    let mut pinned: Vec<(BeltPart, usize)> = Vec::new();
    let mut pinned_total = 0usize;
    let mut k = 0;
    while k < plan.len() {
        let authored = match &plan[k].0 {
            BeltPart::Inner(inner) => inner.tracers,
            BeltPart::Outer(pop) => pop.tracers,
            BeltPart::Trojan(..) => None,
        };
        if let Some(count) = authored {
            let take = count.min(avail - pinned_total);
            pinned_total += take;
            let (part, _, _) = plan.remove(k);
            if take > 0 {
                pinned.push((part, take));
            }
        } else {
            k += 1;
        }
    }
    let avail = avail - pinned_total;

    // Keep only the parts that want the most tracers if we have more
    // parts than slots. A selection is O(n) and leaves the prefix as the
    // correct set; ordering within it does not matter downstream.
    if plan.len() > avail {
        plan.select_nth_unstable_by_key(avail, |p| std::cmp::Reverse(p.1));
        plan.truncate(avail);
    }

    let wanted: usize = plan.iter().map(|p| p.1).sum();
    if wanted > avail {
        // Proportional down-scale. Weighting by `mass_frac` (not sqrt) is
        // the physically correct share: a population with twice the mass
        // keeps twice the tracers.
        let mut assigned = 0usize;
        for (_, n, _) in plan.iter_mut() {
            *n = (((avail as f64) * (*n as f64) / (wanted as f64)).floor() as usize).max(1);
            assigned += *n;
        }
        // The per-part floor of 1 can overshoot; take the excess back
        // from the largest parts (each keeps at least one tracer).
        while assigned > avail {
            let Some(big) = plan.iter_mut().filter(|p| p.1 > 1).max_by_key(|p| p.1) else {
                break;
            };
            big.1 -= 1;
            assigned -= 1;
        }
        // Distribute the flooring remainder so the total hits `avail`
        // exactly. Which parts receive it is arbitrary; only the total
        // is meaningful.
        let mut leftover = avail.saturating_sub(assigned);
        for (_, n, _) in plan.iter_mut() {
            if leftover == 0 {
                break;
            }
            *n += 1;
            leftover -= 1;
        }
    }

    // Pinned parts rejoin the plan with their authored counts; the split above
    // only ever ran over the unpinned ones. The weight is unused from here on.
    plan.extend(pinned.into_iter().map(|(part, n)| (part, n, 0.0)));

    for (part, n, _) in &plan {
        match part {
            BeltPart::Inner(inner) => {
                let m_total = spec.total_mass * inner.mass_frac;
                let masses =
                    draw_masses_to_total(rng, *n, inner.m_min, inner.m_max, inner.plaw, m_total);
                for &m in masses.iter() {
                    let Some(a_au) =
                        draw_a_outside_gaps(rng, inner.a_lo_au, inner.a_hi_au, &spec.gaps)
                    else {
                        continue;
                    };
                    let e = sample_rayleigh(rng, inner.e_sigma);
                    spawn_belt_body(
                        b,
                        centre,
                        a_au,
                        e,
                        m,
                        BodyOrigin::AsteroidBelt,
                        snow_line_au,
                        rng,
                    );
                }
            }
            BeltPart::Outer(pop) => {
                let m_total = spec.outer_mass * pop.mass_frac;
                let masses = draw_masses_to_total(rng, *n, pop.m_min, pop.m_max, pop.plaw, m_total);
                for &m in masses.iter() {
                    let Some(a_au) = draw_a_outer(rng, pop.a_lo_au, pop.a_hi_au, &spec.gaps) else {
                        continue;
                    };
                    let e = if let Some(q_giant) = pop.q_frac {
                        let q = q_giant * (0.9 + 0.2 * rng.next_f64());
                        (1.0 - q / a_au).clamp(0.05, 0.85)
                    } else {
                        sample_rayleigh(rng, pop.e_sigma)
                    };
                    spawn_belt_body(b, centre, a_au, e, m, pop.kind, snow_line_au, rng);
                }
            }
            BeltPart::Trojan(troj, ti) => {
                // Trojans are only planned when a giant was found.
                if let Some((_, _, giant)) = trojan_giants[*ti] {
                    let m_total = spec.total_mass * troj.mass_frac;
                    let masses = draw_masses_to_total(
                        rng,
                        *n,
                        MASS_ASTEROID_MIN,
                        MASS_ASTEROID_MAX,
                        MASS_PLAW_ASTEROID,
                        m_total,
                    );
                    for (k, &m) in masses.iter().enumerate() {
                        let lead = if (k as f64) < troj.leading_frac * *n as f64 {
                            1.0
                        } else {
                            -1.0
                        };
                        spawn_trojan(b, centre, troj.giant_a_au * au, giant, lead, m, rng);
                    }
                }
            }
        }
    }

    if let Some(g_au) = hilda_giant {
        // 3:2 resonance with the giant sits at a = a_giant·(2/3)^(2/3).
        let a_hilda_au = g_au * (2.0f64 / 3.0).powf(2.0 / 3.0);
        let m_total = spec.total_mass * HILDA_MASS_FRAC;
        let masses = draw_masses_to_total(
            rng,
            n_hilda,
            MASS_ASTEROID_MIN,
            MASS_ASTEROID_MAX,
            MASS_PLAW_ASTEROID,
            m_total,
        );
        for &m in masses.iter() {
            let e = sample_rayleigh(rng, 0.15);
            spawn_belt_body(
                b,
                centre,
                a_hilda_au,
                e,
                m,
                BodyOrigin::Hilda,
                snow_line_au,
                rng,
            );
        }
    }
}

/// Spawn highly eccentric, icy comets from the outer system.
///
/// Real comets have extreme orbits. To make their tails actually visible
/// we draw a perihelion `q` close to the star and a large `a` in the
/// outer system, then derive `e = 1 − q/a` — the classic sungrazer /
/// long-period orbit.
pub(in crate::physics) fn spawn_comets(
    b: &mut Bodies,
    centre: (f64, f64, f64, f64, f64),
    snow_line_au: f64,
    window: (f64, f64),
    budget: usize,
    rng: &mut XorShift,
) {
    if budget == 0 {
        return;
    }
    // A system has a handful of comets (Poisson mean 2.5, capped at 8): more
    // than a token sprinkle, and the extra bodies feed the dust fields.
    let n = poisson(rng, 2.5).clamp(0, 8).min(budget);

    for _ in 0..n {
        // Perihelion 0.2–3.0 AU — inside the snow line, so they become active.
        let q_au = (0.2 + rng.next_f64() * 2.8) * (snow_line_au / 2.7).clamp(0.2, 3.0);

        // Semi-major axis 20–500 AU (Kuiper belt to inner Oort cloud).
        // Capped at 500 AU so they don't immediately hit HARD_CULL_DIST.
        let a_au = 20.0 + rng.next_f64() * 480.0;

        // e = 1 − q/a, clamped to keep the orbit well-defined.
        let e = (1.0 - q_au / a_au).clamp(0.0, 0.99);

        // Truncated Oort cloud around S-type hosts; no comets whose
        // perihelion lies inside a P-type cavity.
        if q_au < window.0 || a_au * (1.0 + e) > window.1 {
            continue;
        }

        // Comet nucleus mass: 1e-12 to 1e-9 Earth masses.
        let m = sample_mass_power_law(rng, 1e-12, 1e-9, 1.8);

        // spawn_belt_body builds the Keplerian orbit; class_for assigns
        // BodyClass::Icy to Comet origins automatically.
        spawn_belt_body(b, centre, a_au, e, m, BodyOrigin::Comet, snow_line_au, rng);
    }
}

/// Spawn Jupiter-family comets (JFCs): the short-period, low-inclination tail
/// of the scattered Kuiper population (Levison & Duncan 1997; Nesvorný 2018).
///
/// A JFC orbit is 3–6 AU with e = 0.2–0.6, so it stays near the giant planets
/// instead of the Oort cloud the long-period comets come from. They are a
/// separate channel from `spawn_comets`: the caller hands a **private** stream
/// and only body budget that belts, long-period comets and background debris
/// did not use, so no existing draw moves and no system exceeds its ceiling.
pub(in crate::physics) fn spawn_jupiter_family_comets(
    b: &mut Bodies,
    centre: (f64, f64, f64, f64, f64),
    snow_line_au: f64,
    window: (f64, f64),
    budget: usize,
    rng: &mut XorShift,
) {
    if budget == 0 {
        return;
    }
    // About one per system, capped at two: the observed JFC inventory is a
    // handful of active nuclei per star, not a belt.
    let n = poisson(rng, 1.0).min(2).min(budget);
    for _ in 0..n {
        // Log-uniform 3–6 AU: the Jupiter-to-Jupiter-Saturn region where the
        // 3:1 and 2:1 resonances hand KBOs to the giant planets.
        let a_au = 3.0 * 2f64.powf(rng.next_f64());
        let e = 0.2 + 0.4 * rng.next_f64();
        // Keep both perihelion and apohelion inside the stable window.
        if a_au * (1.0 - e) < window.0 || a_au * (1.0 + e) > window.1 {
            continue;
        }
        // A JFC nucleus: 1e-11 to 1e-9 M⊕ (roughly 1–10 km).
        let m = sample_mass_power_law(rng, 1e-11, 1e-9, 1.8);
        spawn_belt_body(b, centre, a_au, e, m, BodyOrigin::Comet, snow_line_au, rng);
    }
}

/// The two scattered populations that live *between* the belts and the planets:
/// Centaurs (escaped Kuiper-belt objects on wide, eccentric, icy orbits between
/// Jupiter and Neptune) and near-Earth objects (rocky fragments whose perihelion
/// has been dragged inside 1.3 AU).
///
/// The caller hands in a **private** stream, so this adds no draw to a system's
/// shared sequence: the same seed keeps producing exactly the system it produced
/// before, plus these bodies in whatever body budget nobody else claimed.
/// `prim_radius_gm` sets the NEO floor, so the band moves outward around a giant
/// star rather than starting inside its photosphere.
pub(in crate::physics) fn spawn_scattered_small(
    b: &mut Bodies,
    centre: (f64, f64, f64, f64, f64),
    prim_radius_gm: f64,
    snow_line_au: f64,
    budget: usize,
    rng: &mut XorShift,
) {
    if budget == 0 {
        return;
    }

    // Centaurs: one or two at most. Their orbits are chaotic between Jupiter and
    // Neptune on Gyr timescales, so an old system holds a scattered few rather
    // than a belt's worth.
    let n_c = poisson(rng, 1.0).min(2).min(budget);
    for _ in 0..n_c {
        // Log-uniform 5–30 AU: the classical Centaur range (Chiron 13.7 AU,
        // Pholus 20.4 AU, Chariklo 15.9 AU are all inside it).
        let a_au = 5.0 * 6.0f64.powf(rng.next_f64());
        let e = (0.05 + 0.45 * rng.next_f64()).clamp(0.0, 0.7);
        // A Centaur is a KBO first: nucleus masses of 1e-9 to 1e-6 M⊕.
        let m = sample_mass_power_law(rng, 1e-9, 1e-6, 1.8);
        spawn_belt_body(
            b,
            centre,
            a_au,
            e,
            m,
            BodyOrigin::Centaur,
            snow_line_au,
            rng,
        );
    }

    // Near-Earth objects: 0.6–1.3 AU, eccentric enough to cross a planet's
    // orbit. Kept clear of 3 × the primary's radius so a red giant does not
    // swallow them at spawn.
    let floor_au = 3.0 * prim_radius_gm / au_in_gm() + 0.02;
    let (lo, hi) = (0.6f64.max(floor_au), 1.3f64.max(1.6 * floor_au));
    if hi <= lo {
        return;
    }
    let left = budget.saturating_sub(n_c);
    let n_n = poisson(rng, 0.8).min(2).min(left);
    for _ in 0..n_n {
        let a_au = lo + (hi - lo) * rng.next_f64();
        let e = (0.05 + 0.40 * rng.next_f64()).clamp(0.0, 0.6);
        // A NEO is a chip of rock: 1e-12 M⊕ is a ~1 km body, 1e-9 about 10 km.
        let m = sample_mass_power_law(rng, 1e-12, 1e-9, 1.8);
        spawn_belt_body(
            b,
            centre,
            a_au,
            e,
            m,
            BodyOrigin::NearEarth,
            snow_line_au,
            rng,
        );
    }
}
