//! Spawn: planetary architectures for main-sequence and evolved hosts.
//!
//! One entry point (`spawn_architecture`) dispatches to two builders:
//! `spawn_ms_frame` for stars and brown dwarfs, and `spawn_evolved_system`
//! for stellar remnants. Both draw from the same `remaining` body budget and
//! share the `XorShift` stream, so a given seed always yields the same bodies.

use super::*;

/// Build the planetary system around one primary. Returns the expected
/// IR-excess detection probability of its outer belt (a survey-yield proxy;
/// `0` for a system with no outer belt).
pub(in crate::physics) fn spawn_architecture(
    b: &mut Bodies,
    prim: usize,
    remaining: usize,
    rng: &mut XorShift,
) -> f64 {
    match b.kind[prim] {
        BodyKind::Star | BodyKind::BrownDwarf => {
            let au = au_in_gm();
            let r_star_au = (b.r[prim] / au).max(1e-5);
            let p0 = compact_period_p0(rng);
            let inner = inner_edge_au(p0, b.m[prim], r_star_au);
            let fr = Frame {
                centre: (b.x[prim], b.y[prim], b.vx[prim], b.vy[prim], b.m[prim]),
                m_class_sun: b.m[prim] / M_SUN_ME,
                lum: luminosity_of(b, prim).max(1e-6),
                inner_au: inner,
                a_lo_au: inner,
                a_hi_au: f64::INFINITY,
                hj_floor_au: (2.5 * r_star_au).max(0.005),
                occ_scale: 1.0,
                m_star: b.m[prim],
                age_gyr: b.age_gyr[prim],
                p_type: false,
            };
            spawn_ms_frame(b, &fr, remaining, rng)
        }
        BodyKind::WhiteDwarf | BodyKind::NeutronStar | BodyKind::BlackHole => {
            spawn_evolved_system(b, prim, remaining, rng);
            0.0
        }
        _ => 0.0,
    }
}

/// Geometry and physics of a main-sequence system, threaded through
/// `spawn_ms_frame` unchanged. `centre` is either a single star or the
/// barycentre of a pair (with the total mass); `m_star` is what the belts
/// and moons orbit.
pub(in crate::physics) struct Frame {
    /// Orbital centre: x, y, vx, vy and central mass.
    pub(in crate::physics) centre: (f64, f64, f64, f64, f64),
    /// Host mass in solar masses — selects the planet-count class.
    pub(in crate::physics) m_class_sun: f64,
    /// Total luminosity in solar units — sets the snow line.
    pub(in crate::physics) lum: f64,
    /// Physical inner edge (overrides a Keplerian inner edge for compact
    /// planets; also a floor on the snow line).
    pub(in crate::physics) inner_au: f64,
    /// P-type stability limit (nothing inside this).
    pub(in crate::physics) a_lo_au: f64,
    /// S-type stability limit (nothing outside this).
    pub(in crate::physics) a_hi_au: f64,
    /// Innermost orbit a hot Jupiter may take: the Roche limit of the host,
    /// raised to the P-type limit for circumbinary hosts. Hot Jupiters are the
    /// one class allowed inside `a_lo_au`, which for a single star is the
    /// compact chain's inner edge (a 2–20 d Kepler period), not a stability
    /// limit.
    pub(in crate::physics) hj_floor_au: f64,
    /// Multiplier on planet-occurrence rates (0 = suppress all planets).
    pub(in crate::physics) occ_scale: f64,
    /// Mass in Earth masses of the star or pair that belts and moons orbit.
    pub(in crate::physics) m_star: f64,
    /// Host age in Gyr — drives belt archetype and dynamical heating.
    pub(in crate::physics) age_gyr: f64,
    /// True for a circumbinary frame: `a_lo_au` is a hard stability limit,
    /// so the USP channel (which lives inside a stellar disc's inner edge) is
    /// suppressed. False for a single star, an S-type component, or an outer
    /// star, where `a_lo_au` is only the compact chain's inner edge.
    pub(in crate::physics) p_type: bool,
}

/// Minimum semi-major axis for a moon of mass `m_next` to sit four mutual Hill
/// radii outside a moon of mass `m_prev` about a planet of mass `m_planet`.
///
/// Regular satellites (Jupiter's Galileans, Saturn's mid-sized moons) are
/// separated by several mutual Hill radii; below ~3.5 the pair is dynamically
/// unstable. The same closed form as [`giant_hill_floor`] with 4 R_H instead
/// of 5. Returns infinity when no Hill-stable separation exists.
pub(in crate::physics) fn moon_hill_floor(
    a_prev: f64,
    m_prev: f64,
    m_next: f64,
    m_planet: f64,
) -> f64 {
    if !(m_planet > 0.0) {
        return a_prev;
    }
    let k = ((m_prev + m_next) / (3.0 * m_planet)).cbrt();
    if !(2.0 * k < 1.0) {
        return f64::INFINITY;
    }
    a_prev * (1.0 + 2.0 * k) / (1.0 - 2.0 * k)
}

/// Tilt of a captured irregular moon relative to its planet's equator:
/// 120–160° at `scale = 1`, and exactly coplanar at `scale = 0`.
pub(in crate::physics) fn irregular_tilt(scale: f64, u: f64) -> f64 {
    let base = std::f64::consts::PI - (20.0 + 40.0 * u.clamp(0.0, 1.0)).to_radians();
    base * scale.clamp(0.0, 1.0)
}

/// Semi-major axis of the next giant in a stable multi-giant system.
///
/// The observed 1.5–2.2 spacing is kept as the base, but the orbit may never
/// sit inside five mutual Hill radii of its neighbour — the same floor that
/// `giant_layout_is_stable` enforces after the formation-history pass. Solving
/// `a₂ ≥ a₁ + 5·R_H(a₂)` for `a₂` gives
/// `a₂ ≥ a₁·(1 + 2.5k)/(1 − 2.5k)` with `k = ((m₁+m₂)/(3M_host))^(1/3)`;
/// `m_next` is passed as the giant mass cap, so the floor is conservative for
/// every mass the channel can draw. Returns infinity when `2.5k ≥ 1`: two
/// bodies that massive cannot be Hill-stable at any separation.
pub(in crate::physics) fn stable_giant_spacing(
    a1_au: f64,
    m1: f64,
    m_next: f64,
    m_host: f64,
    u: f64,
) -> f64 {
    let base = a1_au * (1.5 + 0.7 * u);
    base.max(giant_hill_floor(a1_au, m1, m_next, m_host))
}

/// Minimum semi-major axis for a body of mass `m_next` to sit five mutual Hill
/// radii outside a giant at `a_prev_au`: the `a₂` term of the spacing law,
/// without the observed 1.5–2.2 base. Used to clear giants placed by earlier
/// channels (warm Jupiters, hot-Jupiter companions), which do not go through
/// the giant loop's spacing update.
pub(in crate::physics) fn giant_hill_floor(
    a_prev_au: f64,
    m_prev: f64,
    m_next: f64,
    m_host: f64,
) -> f64 {
    if !(m_host > 0.0) {
        return a_prev_au;
    }
    let k = ((m_prev + m_next) / (3.0 * m_host)).cbrt();
    if !(2.5 * k < 1.0) {
        return f64::INFINITY;
    }
    a_prev_au * (1.0 + 2.5 * k) / (1.0 - 2.5 * k)
}

/// Period of the innermost compact planet: 2–20 d, log-uniform. This is the
/// Kepler-like inner edge — chains of super-Earths start here, not at the
/// stellar surface.
pub(in crate::physics) fn compact_period_p0(rng: &mut XorShift) -> f64 {
    10f64.powf(0.3 + rng.next_f64()) * 86_400.0 / time_unit_s()
}

/// Semi-major axis corresponding to `p0`, floored at 5 stellar radii and at
/// 0.005 AU (so very compact hosts still get a non-degenerate range).
pub(in crate::physics) fn inner_edge_au(p0: f64, mass: f64, r_star_au: f64) -> f64 {
    let a0_gm = (G * mass * (p0 / std::f64::consts::TAU).powi(2)).cbrt();
    (a0_gm / au_in_gm()).max(5.0 * r_star_au).max(0.005)
}

/// Mutual-inclination spread (Rayleigh σ, degrees) of a system of `k`
/// planets, before the per-system factor. A lone planet is given the
/// two-planet value: its tilt only sets it against its star's spin.
pub(in crate::physics) fn inc_sigma_for_multiplicity(k: usize) -> f64 {
    let k = k.max(2) as f64;
    (INC_SIGMA_K5_DEG * (k / 5.0).powf(INC_SIGMA_SLOPE))
        .clamp(INC_SIGMA_RANGE_DEG.0, INC_SIGMA_RANGE_DEG.1)
}

/// Rayleigh σ of compact-chain eccentricities in a system of `k` planets.
pub(in crate::physics) fn chain_e_sigma(k: usize) -> f64 {
    let k = k.max(2) as f64;
    (CHAIN_E_SIGMA_K3 * 3.0 / k).clamp(CHAIN_E_SIGMA_RANGE.0, CHAIN_E_SIGMA_RANGE.1)
}

/// Rescale every planet's tilt in a frame to the spread for its multiplicity.
///
/// `push_kepler_about` drew each tilt as Rayleigh(σ₀) with a provisional σ₀
/// from `frame_tilt_u`. Multiplying a Rayleigh variate by σ/σ₀ gives exactly a
/// Rayleigh(σ) variate, so rotating each orbit about its node to the scaled
/// inclination draws from the multiplicity law without a single new draw.
/// The same `u` sets the per-system factor (0.5–2×), so how hot a system is
/// stays correlated with its old draw. A planar setting (all tilts zero)
/// stays planar. Spin poles turn with their orbits, keeping each obliquity.
pub(in crate::physics) fn rescale_frame_inclinations(
    b: &mut Bodies,
    fr: &Frame,
    placed: &[(usize, f64, f64)],
) {
    if placed.is_empty() {
        return;
    }
    let (cx, cy, cvx, cvy, mc) = fr.centre;
    let u = frame_tilt_u(mc);
    let sigma_new = inc_sigma_for_multiplicity(placed.len()) * 2f64.powf(2.0 * u - 1.0);
    let ratio = sigma_new / provisional_inc_sigma_deg(mc);
    for &(i, _, _) in placed {
        let r = [b.x[i] - cx, b.y[i] - cy, b.z[i]];
        let v = [b.vx[i] - cvx, b.vy[i] - cvy, b.vz[i]];
        let h = [
            r[1] * v[2] - r[2] * v[1],
            r[2] * v[0] - r[0] * v[2],
            r[0] * v[1] - r[1] * v[0],
        ];
        let Some(n) = unit3(h) else { continue };
        let inc_old = n[2].clamp(-1.0, 1.0).acos();
        // Exactly planar, or a node axis too short to define.
        let Some(axis) = unit3([-n[1], n[0], 0.0]) else {
            continue;
        };
        if !(inc_old > 0.0) {
            continue;
        }
        let inc_new = (inc_old * ratio).min(0.45 * std::f64::consts::PI);
        let delta = inc_new - inc_old;
        let r2 = rotate_about(r, axis, delta);
        let v2 = rotate_about(v, axis, delta);
        b.x[i] = cx + r2[0];
        b.y[i] = cy + r2[1];
        b.z[i] = r2[2];
        b.vx[i] = cvx + v2[0];
        b.vy[i] = cvy + v2[1];
        b.vz[i] = v2[2];
        b._px[i] = b.x[i];
        b._py[i] = b.y[i];
        b._pz[i] = b.z[i];
        if let Some(p) = b.pole[i] {
            b.pole[i] = Some(rotate_about(p, axis, delta));
        }
    }
}

/// A close stellar passage in the birth cluster.
#[derive(Clone, Copy, Debug)]
pub(in crate::physics) struct BirthFlyby {
    /// Periastron of the passage, AU.
    pub(in crate::physics) q_au: f64,
    /// Perturber mass, Earth masses.
    pub(in crate::physics) m_pert: f64,
    /// Disc truncation radius, AU.
    pub(in crate::physics) r_trunc_au: f64,
}

/// Draw the birth-cluster flyby of a disc around `m_host`, if it had one.
///
/// `P_BIRTH_FLYBY` of hosts had a passage inside `FLYBY_Q_MAX_AU`, with q
/// uniform (focusing-dominated rate ∝ q) above `FLYBY_Q_MIN_AU` and a
/// perturber from the IMF. The disc is truncated at
/// `r_t = 0.28 q (M_host / M_pert)^0.32` (Breslau et al. 2014): ~50 AU for an
/// equal-mass pass at 180 AU, the Kuiper belt's edge. Private stream.
pub(in crate::physics) fn birth_flyby(m_host: f64, key: u64) -> Option<BirthFlyby> {
    let mut rng = XorShift::new(key as u128 ^ 0x464C_5942_5953);
    if !(m_host > 0.0) || rng.next_f64() >= P_BIRTH_FLYBY {
        return None;
    }
    let q_au = FLYBY_Q_MIN_AU + (FLYBY_Q_MAX_AU - FLYBY_Q_MIN_AU) * rng.next_f64();
    let m_pert = sample_imf_mass(&mut rng) * M_SUN_ME;
    let r_trunc_au = 0.28 * q_au * (m_host / m_pert).powf(0.32);
    Some(BirthFlyby {
        q_au,
        m_pert,
        r_trunc_au,
    })
}

/// Stir the planets of a frame that had a birth flyby.
///
/// A passage leaves an eccentricity `FLYBY_E_AT_TRUNC · (a / r_t)^(5/2)` on an
/// initially circular orbit (Heggie & Rasio 1996; Kobayashi & Ida 2001) and
/// an inclination of about half that in radians. It is applied as a radial
/// plus out-of-plane velocity kick, which changes `a` only at second order
/// (Δa/a ~ e²). Orbits well inside the edge are untouched. Private stream.
pub(in crate::physics) fn excite_by_flyby(
    b: &mut Bodies,
    fr: &Frame,
    placed: &[(usize, f64, f64)],
    flyby: &BirthFlyby,
    key: u64,
) {
    let (cx, cy, cvx, cvy, mc) = fr.centre;
    let mut rng = XorShift::new(key as u128 ^ 0x4B49_434B_4659);
    for &(i, _, a_au) in placed {
        let e_kick = FLYBY_E_AT_TRUNC * (a_au / flyby.r_trunc_au).powf(2.5);
        // One draw pair per planet either way keeps later planets' kicks
        // independent of whether an earlier one qualified.
        let (u1, u2) = (rng.next_f64(), rng.next_f64());
        if !(e_kick > 1e-3) {
            continue;
        }
        let e_kick = e_kick.min(0.6);
        let r = [b.x[i] - cx, b.y[i] - cy, b.z[i]];
        let v = [b.vx[i] - cvx, b.vy[i] - cvy, b.vz[i]];
        let rr = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        let (Some(rhat), Some(nhat)) = (
            unit3(r),
            unit3([
                r[1] * v[2] - r[2] * v[1],
                r[2] * v[0] - r[0] * v[2],
                r[0] * v[1] - r[1] * v[0],
            ]),
        ) else {
            continue;
        };
        let v_c = (G * (mc + b.m[i]) / rr).sqrt();
        let s_r = if u1 < 0.5 { -1.0 } else { 1.0 };
        let s_n = 2.0 * u2 - 1.0;
        let dv = e_kick * v_c;
        b.vx[i] += dv * (s_r * rhat[0] + 0.5 * s_n * nhat[0]);
        b.vy[i] += dv * (s_r * rhat[1] + 0.5 * s_n * nhat[1]);
        b.vz[i] += dv * (s_r * rhat[2] + 0.5 * s_n * nhat[2]);
    }
}

/// Radius factor of a young, still-cooling gas giant relative to its 4.5 Gyr
/// size. Hot-start cooling tracks (Burrows et al. 1997; Fortney et al. 2007;
/// Spiegel & Burrows 2012) put a Jupiter-mass planet at ~1.5 R_J at 5 Myr,
/// ~1.4 at 10 Myr, ~1.12 at 100 Myr and ~1.02 at 1 Gyr. Fitted by
/// `1 + 0.05 t^-0.47` normalised at 4.5 Gyr; never below 1.
pub fn young_giant_radius_factor(age_gyr: f64) -> f64 {
    let g = |t: f64| 1.0 + 0.05 * t.max(0.005).powf(-0.47);
    (g(age_gyr) / g(4.5)).max(1.0)
}

/// Inflate the gas giants of a young frame by `young_giant_radius_factor`,
/// through their bulk density so `radius_now` keeps the larger radius.
pub(in crate::physics) fn inflate_young_giants(
    b: &mut Bodies,
    placed: &[(usize, f64, f64)],
    age_gyr: f64,
) {
    let f = young_giant_radius_factor(age_gyr);
    if !(f > 1.0) {
        return;
    }
    for &(i, _, _) in placed {
        if b.m[i] >= GIANT_DENSITY_M_MIN {
            b.bulk_density[i] /= f * f * f;
            b.r[i] = b.radius_now(i);
        }
    }
}

pub(in crate::physics) fn spawn_ms_frame(
    b: &mut Bodies,
    fr: &Frame,
    remaining: usize,
    rng: &mut XorShift,
) -> f64 {
    let au = au_in_gm();
    let m_sun = fr.m_class_sun;
    let inner_au = fr.inner_au;
    let (a_lo, a_hi) = (fr.a_lo_au, fr.a_hi_au);
    // Body count on entry, so the tail of the function can hand only genuinely
    // unused budget to the private Jupiter-family-comet channel.
    let start_len = b.len();

    // Snow line from equilibrium temperature; floored at 3× inner edge so
    // hot inner systems still get a physically distinct volatile zone.
    let snow_line_au = (2.7 * fr.lum.sqrt()).max(inner_au * 3.0);

    // ---- Birth-cluster flyby ----
    // A close stellar passage while the disc was young truncates it and
    // stirs what forms near the edge. Planets and belts respect the truncated
    // edge; comets and background bodies keep the frame's full window, since
    // the Oort cloud is not a disc product. Private stream keyed on the frame.
    let flyby_key = tilt_key(&[fr.centre.0, fr.centre.1, fr.m_star, fr.inner_au, fr.age_gyr]);
    let flyby = birth_flyby(fr.m_star, flyby_key);
    let a_hi_window = a_hi;
    let a_hi = flyby.as_ref().map_or(a_hi, |f| a_hi.min(f.r_trunc_au));

    // Giant occurrence scales as 10^(2.0 [Fe/H]) (Fischer & Valenti 2005).
    // Small planets show no such trend (Buchhave 2012) — apply to giants
    // only, never to the compact chain.
    let giant_occ = fr.occ_scale * 10f64.powf(2.0 * b.metallicity);

    // ---- Planet-count classes ----
    let max_planets_here = MAX_PLANETS.min(remaining);

    // Compact chains ("peas in a pod"): ~40 % of stars have one, and it
    // holds 2+ planets — never a lone one. Count is Poisson about a mean
    // that decreases with host mass (M dwarfs pack more).
    let compact_mean = (if m_sun < 0.5 {
        2.5
    } else if m_sun < 1.5 {
        1.5
    } else {
        1.0
    }) * fr.occ_scale;
    // M dwarfs host more compact chains (Dressing & Charbonneau 2015).
    let p_chain = if m_sun < 0.5 { 0.60 } else { P_COMPACT_CHAIN };
    let mut n_compact = if rng.next_f64() < p_chain {
        (2 + poisson(rng, (compact_mean - 1.0).max(0.1))).min(max_planets_here)
    } else {
        0
    };
    // Reserve a third of the slot budget for giants.
    let compact_cap = (max_planets_here * 2) / 3;
    n_compact = n_compact.min(compact_cap);

    // Giants, and the fraction of giant hosts that are "unstable" (packed
    // inside mutual Hill stability so the system will scatter).
    // Giant occurrence rises with host mass (Johnson 2010: f ~ M*). The base
    // value of 0.12 gives about 18 % for Sun-like stars after the mean
    // metallicity boost of 1.53 (Cumming 2008: 17-20 % within 20 AU).
    // A disk around a low-mass star cannot build a planet much above ~1 % of the
    // star's mass, so cap giants by host mass (no RNG: sampled masses are clamped).
    let giant_cap = (0.01 * m_sun * M_SUN_ME).clamp(MASS_GIANT_MIN, MASS_GIANT_MAX);
    let giant_mass_scale = m_sun.clamp(0.1, 2.0);
    let has_giant = rng.next_f64() < (0.12 * giant_occ * giant_mass_scale).min(0.95);
    // Giant hosts are about twice as likely to have inner super-Earths
    // (Bryan 2019; Zhu & Wu 2018).
    if has_giant && n_compact == 0 && rng.next_f64() < 0.30 {
        n_compact = (2 + poisson(rng, (compact_mean - 1.0).max(0.1))).min(compact_cap);
    }
    let p_second = (0.10 * giant_occ).min(0.5);
    // Packed giants are a young-host configuration: the early-evolution pass
    // that sands them down only runs on young systems, so an old host must not
    // be spawned in a state no relaxed field system shows. The draw stays
    // exactly where it was (consumed iff `has_giant`), so the stream is intact.
    let unstable_giants =
        has_giant && rng.next_f64() < P_UNSTABLE_GIANTS && fr.age_gyr < EARLY_MAX_AGE_GYR;
    let mut n_giants = if unstable_giants {
        2 + (rng.next_f64() < 0.4) as usize + (rng.next_f64() < 0.15) as usize
    } else if has_giant {
        if rng.next_f64() < 1.0 - p_second {
            1
        } else {
            2
        }
    } else {
        0
    }
    .min(max_planets_here.saturating_sub(n_compact));

    // ---- Joint prior ----
    // The channels above are independent Bernoulli decisions. This pass
    // enforces the one joint cell they cannot express: a compact chain inside
    // a packed multi-giant system. Suppress most of that overlap, on a private
    // stream keyed on the frame so the main spawn stream is untouched.
    if n_compact > 0 && n_giants >= 2 {
        let key = tilt_key(&[
            fr.centre.0,
            fr.centre.1,
            fr.inner_au,
            fr.m_star,
            b.metallicity,
            fr.age_gyr,
        ]);
        let mut joint_rng = XorShift::new(key as u128 ^ 0x4A4F_494E);
        if joint_rng.next_f64() >= P_KEEP_CHAIN_MULTI_GIANT {
            n_giants = 1;
        }
    }

    // Hot Jupiters: ~1 % of FGK hosts, ~0.1 % of M dwarfs, and mostly lone
    // (Steffen 2012). Decided up front so the slot is removed from every later
    // budget (compact chain, giants, moons).
    //
    // The orbit is drawn from the observed range (P = 2-7 d, i.e. 0.03-0.07 AU
    // for a Sun-like host, scaling as m^(1/3)) and floored at the Roche limit.
    // It must NOT be pegged to `inner_au`: that is the *compact chain's* inner
    // edge (a 2-20 d Kepler period, 0.03-0.15 AU), so tying the hot Jupiter to
    // it disabled the branch on every host whose chain started wide of ~0.06 AU.
    //
    // 0.01 is per host, before the metallicity boost: `giant_occ` averages ~1.0
    // over the spawned population, because the age-metallicity trend pushes old
    // hosts to [Fe/H] ~ -0.2. Measured 3/572 = 0.5 % of FGK hosts on seeds
    // 0..4000 (evolved hosts with a large Roche floor and circumbinary hosts
    // take the rest); the pre-fix 0.006 assumed a mean boost of 1.53.
    let hj_frac = if (0.5..2.0).contains(&m_sun) {
        0.01
    } else {
        0.001
    };
    let a_top = 0.07 * m_sun.cbrt();
    let a_hj = (0.03 * (a_top / 0.03).powf(rng.next_f64())).max(fr.hj_floor_au);
    let has_hj = rng.next_f64() < (hj_frac * giant_occ).min(0.5)
        && n_giants < max_planets_here
        // A circumbinary floor (or a large host) can push the draw out of the
        // hot-Jupiter range; such a host simply gets no hot Jupiter.
        && a_hj <= a_top
        && a_hj <= a_hi;
    if has_hj {
        // Hot Jupiters are overwhelmingly lone giants (Steffen 2012): zero
        // the compact chain and the cold-giant branch in the same system.
        n_compact = 0;
        n_giants = 0;
    }

    // The distant companion that half of hot Jupiters have (Knutson 2014)
    // replaces the cold-giant branch the "lone giant" rule removes. Drawn from
    // a private stream keyed on the host and the hot-Jupiter orbit, so the
    // main spawn stream is untouched and nothing later is renumbered.
    let mut hj_rng =
        XorShift::new(tilt_key(&[a_hj, fr.m_star, snow_line_au]) as u128 ^ 0x484A_434F_504E);
    let hj_companion = if has_hj {
        let c_lo = 1.0f64.max(3.0 * a_hj);
        let c_hi = 20.0f64.min(a_hi);
        if c_lo < c_hi && hj_rng.next_f64() < P_HJ_COMPANION {
            let a_c = c_lo * (c_hi / c_lo).powf(hj_rng.next_f64());
            let m_c =
                sample_mass_power_law(&mut hj_rng, MASS_GIANT_MIN, MASS_GIANT_MAX, MASS_PLAW_GIANT)
                    .min(giant_cap);
            Some((a_c, m_c))
        } else {
            None
        }
    } else {
        None
    };

    // Every planet placed so far, as (index, mass, semi-major axis). Passed
    // to `belt_spec_for` and iterated for moon seeding.
    let mut placed: Vec<(usize, f64, f64)> = Vec::new();

    // ---- Compact super-Earths / sub-Neptunes ----
    // Radius valley (Fulton 2017): each system is one composition class —
    // rocky (median ~2 Me) or volatile-rich (median ~8 Me). Intra-system
    // scatter is small (Weiss 2018). Mass cap at 30 Me keeps chains compact.
    let rocky_system = rng.next_f64() < 0.55;
    let log_mu = if rocky_system { 0.30 } else { 0.90 };
    let log_sigma_sys = 0.25;
    let log_sigma_intra = 0.10;
    let sys_scale = sample_normal(rng, 0.0, log_sigma_sys);
    // Per-system log-mass mean, constant across the chain — hoisted.
    let log_base = log_mu + sys_scale;
    let m_scale = m_sun.clamp(0.1, 1.5).sqrt();

    let mut a_au = inner_au.max(a_lo);
    let mut placed_c = 0usize;
    // Hot-Jupiter outer companions actually placed (budget bookkeeping only).
    let mut placed_hjc = 0usize;

    // ---- Ultra-short-period planet ----
    // ~0.7 % of hosts, P = 0.2–1 d, 0.5–3 M⊕ (Sanchis-Ojeda 2014; Winn et al.
    // 2018). USPs are a distinct channel, not chain members: suppressed around
    // hot-Jupiter hosts and in circumbinary frames, whose `a_lo_au` is a real
    // stability floor rather than the compact chain's inner edge. Drawn from a
    // private stream keyed on the frame, so no existing spawn draw moves.
    let mut usp_rng = XorShift::new(
        tilt_key(&[
            fr.centre.0,
            fr.centre.1,
            fr.inner_au,
            fr.m_star,
            b.metallicity,
            fr.age_gyr,
        ]) as u128
            ^ 0x5553_5050_4C4E,
    );
    let p_usp_d = 0.2 * 5f64.powf(usp_rng.next_f64()); // 0.2–1 d
    let a_usp_raw = inner_edge_au(p_usp_d * 86_400.0 / time_unit_s(), fr.m_star, 0.0);
    // The Roche floor is the stellar surface: a floor above the drawn orbit
    // means the period would be inside the star, so the host gets no USP.
    let a_usp = a_usp_raw.max(fr.hj_floor_au);
    let usp_floor = if fr.p_type {
        fr.a_lo_au
    } else {
        fr.hj_floor_au
    };
    let has_usp = !has_hj
        && fr.hj_floor_au <= a_usp_raw
        && a_usp >= usp_floor
        && a_usp <= a_hi
        && usp_rng.next_f64() < P_USP * fr.occ_scale;
    let mut placed_usp = 0usize;
    if has_usp {
        let m = 0.5 * 6f64.powf(usp_rng.next_f64()); // 0.5–3 M⊕
        let e = 0.05 * usp_rng.next_f64(); // tidally circularised
        let k = spawn_planet(
            b,
            fr.centre,
            a_usp * au,
            e,
            m,
            BodyKind::Planet,
            snow_line_au,
            &mut usp_rng,
        );
        placed.push((k, m, a_usp));
        placed_usp = 1;
        // Keep the compact chain's first planet clear of the USP.
        a_au = a_au.max(a_usp * 2.0);
    }
    // A USP takes a planet slot like any other channel.
    let max_planets_here = max_planets_here.saturating_sub(placed_usp);
    let n_compact = n_compact.min(max_planets_here);
    let n_giants = n_giants.min(max_planets_here.saturating_sub(n_compact));

    // ~30 % of chains sit near a 3:2 or 2:1 period ratio, just wide of
    // exact (1–2 %) — matches the Kepler period-ratio peaks and
    // TRAPPIST-1-like architectures.
    let resonant_chain = rng.next_f64() < 0.30;
    // Eccentricities fall with multiplicity. The count is the planned one
    // (the chain, the giants and the channels already decided); a later
    // Neptune or warm Jupiter is drawn after these eccentricities.
    let k_planned =
        n_compact + n_giants + has_hj as usize + hj_companion.is_some() as usize + placed_usp;
    let chain_sigma_e = chain_e_sigma(k_planned);

    for _ in 0..n_compact {
        if a_au > a_hi {
            break;
        }
        let z = sample_normal(rng, 0.0, 1.0);
        let m = (10f64.powf(log_base + log_sigma_intra * z) * m_scale).clamp(0.1, 30.0);
        let e = sample_rayleigh(rng, chain_sigma_e);
        let k = spawn_planet(
            b,
            fr.centre,
            a_au * au,
            e,
            m,
            BodyKind::Planet,
            snow_line_au,
            rng,
        );
        placed.push((k, m, a_au));
        placed_c += 1;
        a_au *= if resonant_chain {
            // Near but not exactly at a 3:2 or 2:1 commensurability.
            let pr = if rng.next_f64() < 0.5 { 1.5 } else { 2.0 };
            (pr * (1.01 + 0.01 * rng.next_f64())).powf(2.0 / 3.0)
        } else {
            // Non-resonant spacing: an adjacent *period* ratio uniform in
            // 1.4–2.2 (Fabrycky 2014 and Weiss 2018 both fit periods), which
            // is a semi-major-axis ratio of 1.25–1.69 after the ^(2/3) Kepler
            // conversion, floored at ~8 mutual Hill radii (Chambers 1996;
            // Smith & Lissauer 2009) so M-dwarf chains are stable.
            let pr = 1.4 + rng.next_f64() * 0.8;
            let k = (2.0 * m / (3.0 * fr.m_star)).cbrt();
            let x = (8.0 * k).min(1.5);
            pr.powf(2.0 / 3.0).max((2.0 + x) / (2.0 - x))
        };
    }

    // ---- Hot Jupiter ----
    if has_hj {
        let m = sample_mass_power_law(rng, 50.0, 300.0, MASS_PLAW_GIANT);
        let e = rng.next_f64() * 0.05; // tidally circularised
        let k = spawn_planet(
            b,
            fr.centre,
            a_hj * au,
            e,
            m,
            BodyKind::Planet,
            snow_line_au,
            rng,
        );
        placed.push((k, m, a_hj));
        a_au = a_au.max(a_hj * 1.5);
        // The distant companion half of hot Jupiters keep, placed from the
        // private stream decided above: outside 1 AU (or 3× the hot-Jupiter
        // orbit), so it cannot destabilise the tidally circularised inner one.
        if let Some((a_c, m_c)) = hj_companion {
            let e = sample_rayleigh(&mut hj_rng, 0.15).min(0.7);
            let k = spawn_planet(
                b,
                fr.centre,
                a_c * au,
                e,
                m_c,
                BodyKind::Planet,
                snow_line_au,
                &mut hj_rng,
            );
            placed.push((k, m_c, a_c));
            placed_hjc += 1;
            a_au = a_au.max(a_c * 1.2);
        }
    }

    // ---- Warm Jupiter (~10 % of giant hosts, never with a hot Jupiter) ----
    // Real systems (WASP-107, WASP-117) put one giant at 0.1–1 AU with
    // moderate eccentricity — inside the snow line.
    // About 14 % of giant hosts, 4 % when a chain is present. RV surveys put
    // warm Jupiters at ~1 % of FGK hosts, i.e. roughly one in eight giant
    // hosts; the chain anti-correlation (Kepler + RV) cuts that further.
    let p_warm = if n_compact > 0 { 0.04 } else { 0.14 };
    let has_warm =
        has_giant && rng.next_f64() < p_warm && n_compact + n_giants < max_planets_here && !has_hj;
    let mut placed_w = 0usize;
    if has_warm {
        // Log-uniform from 0.1 AU (or 1.5x the inner edge) to 1 AU (or 0.9
        // snow lines). NaN fails the range check below, so a host with no
        // room gets no warm Jupiter.
        let w_lo = (inner_au * 1.5).max(0.1);
        let w_hi = (snow_line_au * 0.9).min(1.0);
        let a_warm = if w_lo < w_hi {
            w_lo * (w_hi / w_lo).powf(rng.next_f64())
        } else {
            f64::NAN
        };
        if a_warm >= a_lo && a_warm <= a_hi {
            let m = sample_mass_power_law(rng, MASS_GIANT_MIN, MASS_GIANT_MAX, MASS_PLAW_GIANT)
                .min(giant_cap);
            let e = sample_rayleigh(rng, 0.15);
            let k = spawn_planet(
                b,
                fr.centre,
                a_warm * au,
                e,
                m,
                BodyKind::Planet,
                snow_line_au,
                rng,
            );
            placed.push((k, m, a_warm));
            placed_w += 1;
            a_au = a_au.max(a_warm * 1.2);
        }
    }

    // ---- Giants near or beyond the snow line ----
    // Start at 1.5–2.5× the snow line, and no closer than any compact or
    // warm-Jupiter planet already placed.
    let mut a_au = (snow_line_au * (0.8 + rng.next_f64() * 1.7)).max(a_au);
    // Clear any giant placed by an earlier channel (a warm Jupiter or a
    // hot-Jupiter companion) by the same five-Hill-radius floor the multi-giant
    // loop uses. Deterministic: consumes no draw.
    for &(_, pm, pa) in placed.iter() {
        if pm >= GIANT_MASS {
            a_au = a_au.max(giant_hill_floor(pa, pm, giant_cap, fr.m_star));
        }
    }
    let mut placed_g = 0usize;
    for _ in 0..n_giants {
        if a_au > a_hi {
            break;
        }
        let m = sample_mass_power_law(rng, MASS_GIANT_MIN, MASS_GIANT_MAX, MASS_PLAW_GIANT)
            .min(giant_cap);
        // Observed giants are fairly eccentric (mean e ~ 0.2 for a lone
        // giant, Kipping 2013); multi-giant systems are rounder.
        let sigma_e = if n_giants == 1 { 0.15 } else { 0.08 };
        let e = sample_rayleigh(rng, sigma_e).min(0.7);
        let k = spawn_planet(
            b,
            fr.centre,
            a_au * au,
            e,
            m,
            BodyKind::Planet,
            snow_line_au,
            rng,
        );
        placed.push((k, m, a_au));
        placed_g += 1;
        a_au = if unstable_giants {
            // Pack to 2–3.5 mutual Hill radii. Equal-mass pairs are Hill
            // stable only beyond 2·sqrt(3) = 3.46, so this configuration
            // is dynamically unstable and will scatter.
            let mu_h = (2.0 * m / (3.0 * fr.m_star)).cbrt();
            let h = (2.0 + 1.5 * rng.next_f64()) * mu_h;
            a_au * (1.0 + h / (1.0 - 0.5 * h))
        } else {
            stable_giant_spacing(a_au, m, giant_cap, fr.m_star, rng.next_f64())
        };
    }

    // ---- Cold Neptunes (10-50 Me) ----
    // Microlensing finds about 0.3 per star at 1-10 AU (Suzuki 2016). This
    // mass range sits between the compact chain (< 30 Me, close in) and the
    // giants (>= 50 Me). The rate has no metallicity trend.
    let mut placed_n = 0usize;
    let n_so_far = placed_c + placed_g + placed_w + placed_usp + has_hj as usize + placed_hjc;
    if rng.next_f64() < 0.30 * fr.occ_scale && n_so_far < max_planets_here {
        // 1 to 12 snow lines, log-uniform.
        let a_n = snow_line_au * 10f64.powf(1.08 * rng.next_f64());
        let clear = placed
            .iter()
            .all(|&(_, _, a)| (a_n / a).max(a / a_n) >= 2.0);
        if clear && a_n >= a_lo && a_n <= a_hi {
            let m = sample_mass_power_law(rng, 10.0, 50.0, MASS_PLAW_GIANT);
            let e = sample_rayleigh(rng, 0.10).min(0.5);
            let k = spawn_planet(
                b,
                fr.centre,
                a_n * au,
                e,
                m,
                BodyKind::Planet,
                snow_line_au,
                rng,
            );
            placed.push((k, m, a_n));
            placed_n += 1;
        }
    }

    // ---- Hot / warm Neptunes (5-20 M⊕ inside 0.15 AU) ----
    // A distinct architecture rather than a chain member: one close Neptune
    // around ~2 % of hosts, never beside a hot Jupiter and never with a
    // compact chain (Mazeh 2016; Bean 2021). Drawn entirely from a private
    // stream keyed on the host, so no existing draw moves.
    let mut placed_hn = 0usize;
    let mut hn_rng =
        XorShift::new(tilt_key(&[fr.m_star, inner_au, snow_line_au]) as u128 ^ 0x4E45_5054_554E);
    if n_compact == 0
        && !has_hj
        && placed.len() < max_planets_here
        && hn_rng.next_f64() < P_HOT_NEPTUNE
    {
        // Inside 0.15 AU but outside the P < 4 d desert, the host's physical
        // edge, and any circumbinary stability floor.
        let a_lo_n = (inner_au * 1.2).max(0.04).max(a_lo);
        let a_hi_n = 0.15f64.min(a_hi);
        if a_lo_n < a_hi_n {
            let a_n = a_lo_n * (a_hi_n / a_lo_n).powf(hn_rng.next_f64());
            let m = 5.0 * 4f64.powf(hn_rng.next_f64()); // 5-20 M⊕, log-uniform
            let e = sample_rayleigh(&mut hn_rng, 0.08).min(0.3);
            let k = spawn_planet(
                b,
                fr.centre,
                a_n * au,
                e,
                m,
                BodyKind::Planet,
                snow_line_au,
                &mut hn_rng,
            );
            placed.push((k, m, a_n));
            placed_hn += 1;
        }
    }
    // ---- System-level dynamics and structure ----
    // Every planet is placed; moons are not yet. None of these passes takes a
    // main-stream draw.
    // Mutual inclinations take the spread of this multiplicity.
    rescale_frame_inclinations(b, fr, &placed);
    // A birth flyby stirs the orbits near the truncated edge.
    if let Some(f) = &flyby {
        excite_by_flyby(b, fr, &placed, f, flyby_key);
    }
    // Young giants are still hot and inflated (moons then start outside them).
    inflate_young_giants(b, &placed, fr.age_gyr);

    // ---- Moons around giant planets ----
    // Gas giants host moons in ~70 % of systems (1–4 moons, mass ratio
    // 3e-5 to 3e-4 of the planet). Moons draw from the background budget,
    // so the body count stays under the ceiling.
    //
    // `base_placed` and `moon_budget_limit` are invariant across the moon
    // loop; hoist them so `base_placed` is also reusable for the belt budget.
    let base_placed = placed_c
        + placed_g
        + placed_w
        + placed_n
        + placed_hn
        + placed_usp
        + has_hj as usize
        + placed_hjc;
    // A quarter of the leftover budget, not a tenth: at a 100-body slider the
    // old /10 capped a two-giant system at ~9 moons, well under the 4-6
    // regular satellites each real giant keeps.
    let moon_budget_limit = remaining.saturating_sub(base_placed) / 4;
    let mut moons_spawned = 0usize;
    // Iterate `placed` directly (skipping non-giants *before* the RNG roll,
    // matching the original filter order so the RNG stream is unchanged).
    for &(giant_idx, gm, _) in placed.iter() {
        if gm < 50.0 {
            continue;
        }
        if rng.next_f64() > 0.7 {
            continue;
        }
        // Real giants keep a handful of regular satellites (Jupiter's four
        // Galileans); 2–6 is the range this body budget supports.
        let n_moons = 2 + (rng.next_f64() * 5.0).floor() as usize; // 2..=6
        if moons_spawned + n_moons > moon_budget_limit {
            // Don't eat the whole background budget on moons.
            break;
        }
        let m_p = b.m[giant_idx];
        let r_giant_gm = b.r[giant_idx];
        let d_star = (b.x[giant_idx] - fr.centre.0).hypot(b.y[giant_idx] - fr.centre.1);
        // Hill radius of the giant about the host; place moons between
        // 5 giant radii and a fraction of the Hill radius.
        let r_hill = d_star * (m_p / (3.0 * fr.m_star)).cbrt();
        let a_lo_m = 5.0 * r_giant_gm;
        let a_hi_m = (MOON_SPAWN_HILL_FRAC * r_hill).min(40.0 * r_giant_gm);
        if a_lo_m >= a_hi_m {
            continue;
        }
        // Regular satellites: spread in semi-major axis, with a 2:1 pair
        // (Io–Europa / Europa–Ganymede style) for the first two, and never
        // inside four mutual Hill radii of the previous moon.
        let mut prev_a = a_lo_m;
        let mut prev_m = 0.0f64;
        for k in 0..n_moons {
            let m_ratio = 10f64.powf(-4.5 + rng.next_f64() * 1.0); // 3e-5 to 3e-4
            let m_moon = m_p * m_ratio;
            let mut a_moon = if k == 1 {
                let pair = prev_a * 2f64.powf(2.0 / 3.0) * (1.01 + 0.01 * rng.next_f64());
                pair.min(a_hi_m)
            } else {
                let frac = (k as f64 + 1.0) / (n_moons as f64 + 1.0);
                a_lo_m * (a_hi_m / a_lo_m).powf(frac)
            }
            .max(a_lo_m);
            if k > 0 {
                a_moon = a_moon.max(moon_hill_floor(prev_a, prev_m, m_moon, m_p));
            }
            // The next Hill-stable orbit is outside the giant's moon system:
            // this moon is skipped, not squeezed in on top of its neighbour.
            if a_moon > a_hi_m {
                continue;
            }
            prev_a = a_moon;
            prev_m = m_moon;
            let angle = rng.next_f64() * std::f64::consts::TAU;
            // Regular satellites of giants sit within ~1-2 degrees of the
            // planet's equator, which is the stored pole for a spawned planet.
            let n_orb = satellite_plane_normal(b, giant_idx);
            let tilt = tilt_rayleigh(tilt_key(&[angle, a_moon]), 1.5);
            let moon_idx = push_circular_about(
                b,
                giant_idx,
                n_orb,
                tilt,
                a_moon,
                angle,
                m_moon,
                BodyKind::Planet,
            );
            // Inherit the giant's composition class so moons stay Icy.
            b.class[moon_idx] = b.class[giant_idx];
            b.bulk_density[moon_idx] = draw_density(rng, b.class[moon_idx]);
            b.r[moon_idx] = b.radius_now(moon_idx);
            moons_spawned += 1;
        }
        // ~10 % of giants keep a captured, retrograde irregular at a few times
        // the regular satellites' distance (Phoebe, Triton-style).
        if rng.next_f64() < 0.10 && moons_spawned < moon_budget_limit {
            let a_irr = (r_hill * (0.15 + 0.20 * rng.next_f64())).max(a_hi_m * 1.5);
            let angle = rng.next_f64() * std::f64::consts::TAU;
            // Retrograde: tilt past 90°, about the giant's equatorial plane.
            let tilt = (
                irregular_tilt(inclination_scale(), rng.next_f64()),
                rng.next_f64() * std::f64::consts::TAU,
            );
            let m_irr = m_p * 10f64.powf(-6.0 + rng.next_f64());
            let n_orb = satellite_plane_normal(b, giant_idx);
            let moon_idx = push_circular_about(
                b,
                giant_idx,
                n_orb,
                tilt,
                a_irr,
                angle,
                m_irr,
                BodyKind::Planet,
            );
            b.origin[moon_idx] = BodyOrigin::IrregularMoon;
            b.class[moon_idx] = b.class[giant_idx];
            b.bulk_density[moon_idx] = draw_density(rng, b.class[moon_idx]);
            b.r[moon_idx] = b.radius_now(moon_idx);
            moons_spawned += 1;
        }
    }

    // ---- Moons of terrestrial planets ----
    // Large moons form in giant impacts (Earth–Moon, Pluto–Charon): about
    // 25 % of rocky planets between 0.3 and 50 M⊕ get one, with a mass of
    // 0.3–3 % of the planet's. Drawn from a private RNG seeded by the
    // planet itself, so the main spawn stream (and every belt, comet and
    // background body after this point) is unchanged.
    for &(pi, pm, _) in placed.iter() {
        if !(0.3..50.0).contains(&pm) || b.class[pi] != BodyClass::Rocky {
            continue;
        }
        if moons_spawned + 1 > moon_budget_limit {
            break;
        }
        let seed = (pm.to_bits()
            ^ b.x[pi].to_bits().rotate_left(17)
            ^ b.y[pi].to_bits().rotate_left(41)) as u128;
        let mut mrng = XorShift::new(seed ^ 0x4D4F_4F4E);
        if mrng.next_f64() > 0.25 {
            continue;
        }
        let d_star = (b.x[pi] - fr.centre.0).hypot(b.y[pi] - fr.centre.1);
        let r_hill = d_star * (pm / (3.0 * fr.m_star)).cbrt();
        let a_lo_m = 10.0 * b.r[pi];
        let a_hi_m = (MOON_SPAWN_HILL_FRAC * r_hill).min(45.0 * b.r[pi]);
        if a_lo_m >= a_hi_m {
            continue;
        }
        let a_moon = a_lo_m * (a_hi_m / a_lo_m).powf(mrng.next_f64());
        let angle = mrng.next_f64() * std::f64::consts::TAU;
        let m_moon = pm * 10f64.powf(-2.5 + mrng.next_f64() * 1.0);
        // Giant-impact moons start close to the planet's equatorial plane.
        // The Moon's present 5° tilt to the ecliptic is a later tidal/orbital
        // history, not its formation plane.
        let n_orb = satellite_plane_normal(b, pi);
        let tilt = tilt_rayleigh(tilt_key(&[angle, a_moon]), 4.0);
        let moon_idx =
            push_circular_about(b, pi, n_orb, tilt, a_moon, angle, m_moon, BodyKind::Planet);
        b.class[moon_idx] = b.class[pi];
        b.bulk_density[moon_idx] = draw_density(&mut mrng, b.class[moon_idx]);
        b.r[moon_idx] = b.radius_now(moon_idx);
        moons_spawned += 1;
    }

    // ---- Formation history for old giant hosts ----
    // The live early-evolution pass only runs on young systems. An old host's
    // gas is long gone, but its giants still migrated before it dispersed, so
    // a fraction get the same torque for a short burst. The stream is private
    // and keyed on the frame, so no main-spawn draw moves.
    if !placed.is_empty() {
        let key = tilt_key(&[
            fr.centre.0,
            fr.centre.1,
            fr.inner_au,
            fr.m_star,
            b.metallicity,
            fr.age_gyr,
        ]);
        let mut hist_rng = XorShift::new(key as u128 ^ 0x4D49_4752);
        migrate_giant_history(b, &mut placed, fr.age_gyr, &mut hist_rng);
        scatter_giant_history(b, &mut placed, fr.age_gyr, &mut hist_rng);
    }

    // ---- Belts ----
    // Archetype chosen from host mass, metallicity, age, and the planets
    // already placed (a giant inside the belt gaps it).
    let spec = belt_spec_for(
        b,
        fr.m_star,
        b.metallicity,
        fr.age_gyr,
        &placed,
        snow_line_au,
        a_lo,
        a_hi,
        rng,
    );
    // Survey-yield proxy for this frame's outer belt, using the model's belt
    // mass and a mass-weighted geometric mean radius (the tracers are a
    // budget-dependent display sample, not the calibrated mass).
    let belt_ir = spec.outer.as_ref().map_or(0.0, |outer| {
        let mass_frac: f64 = outer.populations.iter().map(|p| p.mass_frac).sum();
        if !(mass_frac > 0.0) {
            return 0.0;
        }
        let a_rep = outer
            .populations
            .iter()
            .map(|p| p.mass_frac * (p.a_lo_au * p.a_hi_au).sqrt())
            .sum::<f64>()
            / mass_frac;
        debris_excess_detectability(spec.outer_mass, fr.lum, fr.m_star / M_SUN_ME, a_rep)
    });
    let belt_budget = remaining.saturating_sub(base_placed + moons_spawned);
    let len_before = b.len();
    spawn_belts(b, fr.centre, &spec, snow_line_au, belt_budget, rng);
    let belt_budget_used = b.len() - len_before;

    // ---- Comets ----
    // Reserve up to 4 slots from what belts left over; the rest goes to
    // background debris.
    let avail_after_belts = belt_budget.saturating_sub(belt_budget_used);
    // Nothing inside the P-type limit, nothing beyond the S-type limit.
    // Single stars: no lower bound (sungrazers are fine).
    let window = (if a_lo > inner_au { a_lo } else { 0.0 }, a_hi_window);
    let comet_budget = avail_after_belts.min(8);
    let len_before_comets = b.len();
    spawn_comets(b, fr.centre, snow_line_au, window, comet_budget, rng);
    let comet_budget_used = b.len() - len_before_comets;

    spawn_background(
        b,
        fr.centre,
        snow_line_au,
        window,
        avail_after_belts.saturating_sub(comet_budget_used),
        rng,
    );

    // ---- Jupiter-family comets ----
    // A short-period population distinct from the Oort-cloud comets above.
    // They take only body budget nobody else used, and draw from a private
    // stream keyed on the frame, so the main spawn sequence is untouched.
    let slack = remaining.saturating_sub(b.len() - start_len);
    if slack > 0 {
        let mut jfc_rng = XorShift::new(
            tilt_key(&[fr.centre.0, fr.centre.1, fr.m_star, fr.age_gyr]) as u128 ^ 0x4A46_4300,
        );
        spawn_jupiter_family_comets(
            b,
            fr.centre,
            snow_line_au,
            window,
            slack.min(2),
            &mut jfc_rng,
        );
    }
    belt_ir
}

/// Stellar remnant (white dwarf, neutron star, or black hole): sometimes a
/// scattered belt of leftover bodies, plus background debris for the rest
/// of the budget.
pub(in crate::physics) fn spawn_evolved_system(
    b: &mut Bodies,
    prim: usize,
    remaining: usize,
    rng: &mut XorShift,
) {
    let m_sun = b.m[prim] / M_SUN_ME;
    let spec = belt_spec_for_evolved(m_sun, b.age_gyr[prim], rng);
    let centre = (b.x[prim], b.y[prim], b.vx[prim], b.vy[prim], b.m[prim]);

    // Deliberate simplification: a fixed 3 AU snow line gives a physically
    // mixed debris population. The geometric snow line of a white dwarf
    // (L ~ 1e-3 Lsun) sits at ~0.1 AU, which would make every body Icy —
    // not what is observed around polluted WDs.
    let snow_line_au_for_density = 3.0;
    // Only white dwarfs keep planets. Pulsar planets are very rare, and
    // black holes get none.
    let n_planets = if b.kind[prim] == BodyKind::WhiteDwarf {
        spawn_wd_planets(b, prim, remaining, snow_line_au_for_density, rng)
    } else {
        0
    };
    let remaining = remaining - n_planets;
    let len_before = b.len();

    spawn_belts(b, centre, &spec, snow_line_au_for_density, remaining, rng);
    let belt_budget_used = b.len() - len_before;

    spawn_background(
        b,
        centre,
        snow_line_au_for_density,
        (0.0, f64::INFINITY),
        remaining.saturating_sub(belt_budget_used),
        rng,
    );
}

/// Planets that survive the giant phase of a white dwarf's progenitor.
/// Orbits inside the engulfment radius are lost. The rest expand with the
/// stellar mass loss: a_final = a_init * m_init / m_wd (adiabatic).
/// Returns the number of planets placed.
fn spawn_wd_planets(
    b: &mut Bodies,
    prim: usize,
    remaining: usize,
    snow_line_au: f64,
    rng: &mut XorShift,
) -> usize {
    let au = au_in_gm();
    let m_wd = b.m[prim];
    let ratio = (b.m_init[prim] / m_wd).max(1.0);
    // Engulfment limit before mass loss: about 3 AU for a 1 solar-mass
    // progenitor, larger for heavier progenitors.
    let a_engulf = 3.0 * (b.m_init[prim] / M_SUN_ME).max(0.8).sqrt();
    let a_lo = a_engulf * 1.2;
    // Keep the final orbit inside 300 AU.
    let a_hi = 300.0 / ratio;
    if a_hi <= a_lo {
        return 0;
    }
    let centre = (b.x[prim], b.y[prim], b.vx[prim], b.vy[prim], m_wd);
    let budget = remaining.min(3);
    let mut finals: Vec<f64> = Vec::new();
    // (probability, minimum mass, maximum mass) in Earth masses.
    for &(p, m_lo, m_hi) in &[(0.15, MASS_GIANT_MIN, MASS_GIANT_MAX), (0.25, 10.0, 50.0)] {
        if finals.len() >= budget || rng.next_f64() >= p {
            continue;
        }
        let a_final = a_lo * (a_hi / a_lo).powf(rng.next_f64()) * ratio;
        if finals.iter().any(|&a| (a_final / a).max(a / a_final) < 2.0) {
            continue;
        }
        let m = sample_mass_power_law(rng, m_lo, m_hi, MASS_PLAW_GIANT);
        let e = sample_rayleigh(rng, 0.10).min(0.6);
        spawn_planet(
            b,
            centre,
            a_final * au,
            e,
            m,
            BodyKind::Planet,
            snow_line_au,
            rng,
        );
        finals.push(a_final);
    }
    finals.len()
}
