//! Stellar evolution, end-of-life remnants, brown- and white-dwarf cooling
//! tracks, and Roche-lobe mass transfer in binaries.
//!
//! Stars have a main-sequence lifetime, mild MS growth, and a giant /
//! supergiant swelling phase. Mass is lost during the giant phase
//! (adiabatically) or in a supernova (impulsively). White dwarfs and
//! brown dwarfs cool along Mestel / Burrows tracks. Binary mass transfer
//! conserves linear and angular momentum and can change a star's mass,
//! luminosity, and eventual fate.

use super::*;

/// Bolometric luminosity in L☉ for a body of mass `m` (internal units).
///
/// Main-sequence stars interpolate `STAR_L_TABLE` in log–log space over the
/// measured anchors (the old piecewise L ∝ M^4 / 1.4 M^3.5 fit ran 25 % bright
/// at 2 M☉ and 300 % bright above 50 M☉). Brown dwarfs scale as M^2.5 (no
/// stable hydrogen burning). Remnants are given flat representative values
/// here; their real brightness comes from the cooling tracks
/// (`wd_luminosity`, `bd_state`) in `luminosity_of`.
pub fn star_luminosity(kind: BodyKind, m: f64) -> f64 {
    match kind {
        BodyKind::Star => {
            let s = m / M_SUN_ME;
            if !(s > 0.0) {
                0.0
            } else {
                interp_log(&STAR_L_TABLE, s)
            }
        }
        BodyKind::BrownDwarf => {
            // The same Burrows track `bd_state` renders (L ∝ M^2.64 at the
            // reference age). The old x^2.5 form disagreed with it, so a
            // brown-dwarf host's habitable zone did not match its colours or
            // its temperature.
            let mj = m / JUPITER_MASS;
            BD_L_REF * (mj / 80.0).powf(BD_L_MASS_EXP)
        }
        BodyKind::WhiteDwarf => 1e-3,
        BodyKind::NeutronStar => 1e-5,
        _ => 0.0,
    }
}

/// Effective surface temperature in K.
///
/// Main-sequence stars use Stefan-Boltzmann, T = T☉ · (L/L☉)^(1/4) ·
/// (R☉/R)^(1/2). Brown dwarfs use a linear ramp from ~500 K at the
/// planetary-mass end toward the hydrogen-burning limit. Remnants are
/// given flat values; the WD branch is superseded by the cooling
/// track in `wd_temperature`.
pub fn star_temperature(kind: BodyKind, m: f64) -> f64 {
    match kind {
        BodyKind::Star => {
            let l = star_luminosity(kind, m);
            let r = (physical_radius(kind, m) / R_SUN_GM).max(1e-6);
            5772.0 * (l / (r * r)).sqrt().sqrt()
        }
        BodyKind::BrownDwarf => {
            let mj = m / JUPITER_MASS;
            500.0 + 2000.0 * (mj / 80.0)
        }
        BodyKind::WhiteDwarf => 15_000.0,
        BodyKind::NeutronStar => 600_000.0,
        _ => 0.0,
    }
}

/// Main-sequence lifetime in Gyr.
///
/// From the fuel-burn-rate argument: available fuel ∝ M, burn rate ∝ L(M),
/// so t_MS ∝ M/L(M) — with the piecewise `star_luminosity`, that is
/// 10 Gyr · M/L. Floored at 3 Myr: the most massive stars do not live
/// shorter than that. Brown dwarfs and remnants have no main sequence and
/// return infinity, and so does a non-positive mass (there is no star to
/// evolve), which keeps `age/t_life` finite for degenerate input.
pub fn star_lifetime_gyr(kind: BodyKind, m: f64) -> f64 {
    match kind {
        BodyKind::Star => {
            let s = m / M_SUN_ME;
            if !(s > 0.0) {
                return f64::INFINITY;
            }
            (10.0 * s / star_luminosity(kind, m)).max(0.003)
        }
        BodyKind::BrownDwarf | BodyKind::WhiteDwarf | BodyKind::NeutronStar => f64::INFINITY,
        _ => 0.0,
    }
}

/// Evolutionary stage of a star.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StellarPhase {
    MainSequence,
    Subgiant,
    RedGiant,
    /// Asymptotic giant branch: low/intermediate-mass stars after the RGB.
    AsymptoticGiant,
    RedSupergiant,
    /// Stripped-envelope Wolf–Rayet star before core collapse.
    WolfRayet,
}

/// Snapshot of a star's structure at one moment of its life.
#[derive(Clone, Copy, Debug)]
pub struct StarState {
    pub phase: StellarPhase,
    /// Progress through the current phase, from 0 to 1.
    pub progress: f64,
    pub radius_gm: f64,
    /// In L☉.
    pub luminosity: f64,
    /// Surface temperature in K.
    pub temperature: f64,
}

/// Hermite smoothstep on [0, 1]. Eases the temperature ramp so the
/// giant branch cools in gradually rather than linearly.
pub(super) fn smoothstep(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Fraction of MS lifetime spent in the giant phase. Massive stars
/// burn a shorter (relative) tail; low- and intermediate-mass stars
/// spend a larger fraction of their total life post-MS.
pub(super) fn post_ms_frac(m_init: f64) -> f64 {
    if m_init >= EVO_MASSIVE_M {
        EVO_POST_MS_FRAC_MASSIVE
    } else {
        EVO_POST_MS_FRAC
    }
}

/// Total lifetime (MS + giant phase) in Gyr.
pub fn star_total_life_gyr(m_init: f64) -> f64 {
    let t_ms = star_lifetime_gyr(BodyKind::Star, m_init);
    t_ms * (1.0 + post_ms_frac(m_init))
}

/// Object left when a star of initial mass `m_init` dies, and its mass.
///
///  * Low/intermediate mass: white dwarf via the Kalirai et al. (2008)
///    initial-final mass relation, capped at the Chandrasekhar limit.
///  * Massive: neutron star, linear in mass up to the BH threshold.
///  * Very massive: black hole, ~25% of the progenitor's mass.
pub fn remnant_of(m_init: f64) -> (BodyKind, f64) {
    let s = m_init / M_SUN_ME;
    if m_init < EVO_MASSIVE_M {
        let wd = (0.109 * s + 0.394).clamp(0.2, WD_M_MAX / M_SUN_ME);
        (BodyKind::WhiteDwarf, (wd * M_SUN_ME).min(m_init))
    } else if m_init < EVO_BH_PROGENITOR_M {
        let t = (m_init - EVO_MASSIVE_M) / (EVO_BH_PROGENITOR_M - EVO_MASSIVE_M);
        (BodyKind::NeutronStar, NS_M_MIN + 0.6 * M_SUN_ME * t)
    } else {
        (BodyKind::BlackHole, (0.25 * m_init).max(BH_M_MIN))
    }
}

/// Structure of a star from its initial mass, current mass, and age.
///
/// Main sequence: radius and luminosity grow by fixed small factors
/// over the MS lifetime, and T follows from L and R. Giant phase: the
/// star swells to the giant (or supergiant) radius and cools along a
/// smoothstep ramp to the giant effective temperature; L again follows
/// from the new R and T.
///
/// Age 0 gives exactly the static `physical_radius` / `star_luminosity`
/// relations, so presets are unchanged until evolution is switched on.
pub fn star_state(m_init: f64, m: f64, age_gyr: f64) -> StarState {
    let t_ms = star_lifetime_gyr(BodyKind::Star, m_init).max(1e-12);

    // Main-sequence (R, L, T) at fraction f of the MS, for a given
    // current mass. Factored out because the giant branch also needs
    // the endpoint (f = 1) as its starting point.
    let ms = |mass: f64, f: f64| -> (f64, f64, f64) {
        let r = physical_radius(BodyKind::Star, mass) * ms_radius_factor(f);
        let l = star_luminosity(BodyKind::Star, mass) * ms_lum_factor(f);
        let rr = r / R_SUN_GM;
        let t = 5772.0 * (l / (rr * rr)).sqrt().sqrt();
        (r, l, t)
    };

    if age_gyr < t_ms {
        let f = (age_gyr / t_ms).clamp(0.0, 1.0);
        let (r, l, t) = ms(m, f);
        return StarState {
            phase: StellarPhase::MainSequence,
            progress: f,
            radius_gm: r,
            luminosity: l,
            temperature: t,
        };
    }

    // Post-main-sequence track. The old single giant ramp is split into
    // a short subgiant cooling phase, the red-giant/supergiant plateau and a
    // late AGB (low mass) or Wolf–Rayet (massive) phase. Every segment starts
    // exactly where the previous one ended, so radius and temperature stay
    // continuous across each boundary.
    let massive = m_init >= EVO_MASSIVE_M;
    let post = t_ms * post_ms_frac(m_init);
    let p = ((age_gyr - t_ms) / post).clamp(0.0, 1.0);
    // Anchor the post-MS track on the *initial* mass (the core's memory). A
    // post-MS donor that loses its envelope (Roche-lobe transfer) keeps the
    // radius its core dictates instead of shrinking with the current mass,
    // which is what lets an Algol-type donor strip down to its companion. The
    // MS branch above still uses the current mass, so only a star stripped
    // *before* `t_ms` sees a jump at the boundary, and the MS wind is ~1e-4 M☉.
    let anchor = if m_init > 0.0 { m_init } else { m };
    let (r0, _l0, t0) = ms(anchor, 1.0);
    let smooth_r = |a: f64, c: f64, q: f64| a * (c / a).powf(smoothstep(q));
    let (r, t, phase) = if massive {
        // Cross the Hertzsprung gap at roughly constant luminosity: a massive
        // star does not dim by an order of magnitude on its way to the red
        // supergiant branch. Keeping `R²T⁴` fixed from the MS endpoint gives
        // `r_sg = r0·(t0/t_sg)²`; the `.max` floor keeps a cool anchor from
        // shrinking the star at the start of the subgiant phase.
        let t_sg = 10_000.0;
        let r_sg = (r0 * (t0 / t_sg).powi(2)).max(r0 * 1.05);
        let r_rsg = (EVO_SUPERGIANT_R_SUN * (m_init / (20.0 * M_SUN_ME)).sqrt())
            .clamp(500.0, 1500.0)
            * R_SUN_GM;
        let r_wr = (10.0 * R_SUN_GM).max(r0 * 0.5);
        let t_wr = 80_000.0;
        let wr_frac = wr_start_frac(m_init);
        if p < EVO_SUBGIANT_FRAC_MASSIVE {
            let q = p / EVO_SUBGIANT_FRAC_MASSIVE;
            (
                smooth_r(r0, r_sg, q),
                t0 + (t_sg - t0) * smoothstep(q),
                StellarPhase::Subgiant,
            )
        } else if p < wr_frac || wr_frac >= 1.0 {
            let q = (p - EVO_SUBGIANT_FRAC_MASSIVE) / (wr_frac - EVO_SUBGIANT_FRAC_MASSIVE);
            (
                smooth_r(r_sg, r_rsg, q),
                t_sg + (EVO_SUPERGIANT_T - t_sg) * smoothstep(q),
                StellarPhase::RedSupergiant,
            )
        } else {
            let q = (p - EVO_WR_FRAC_MASSIVE) / (1.0 - EVO_WR_FRAC_MASSIVE);
            (
                smooth_r(r_rsg, r_wr, q),
                EVO_SUPERGIANT_T + (t_wr - EVO_SUPERGIANT_T) * smoothstep(q),
                StellarPhase::WolfRayet,
            )
        }
    } else {
        let r_rgb = (EVO_GIANT_R_SUN * (m_init / M_SUN_ME).sqrt() * R_SUN_GM).max(r0);
        let r_sub = (r0 * 1.35).min(r_rgb);
        let t_sub = t0 * 0.85 + 4_800.0 * 0.15;
        let r_agb = r_rgb * 1.5;
        let t_agb = 3_000.0;
        if p < EVO_SUBGIANT_FRAC_LOW {
            let q = p / EVO_SUBGIANT_FRAC_LOW;
            (
                smooth_r(r0, r_sub, q),
                t0 + (t_sub - t0) * smoothstep(q),
                StellarPhase::Subgiant,
            )
        } else if p < EVO_AGB_FRAC_LOW {
            let q = (p - EVO_SUBGIANT_FRAC_LOW) / (EVO_AGB_FRAC_LOW - EVO_SUBGIANT_FRAC_LOW);
            (
                smooth_r(r_sub, r_rgb, q),
                t_sub + (EVO_GIANT_T - t_sub) * smoothstep(q),
                StellarPhase::RedGiant,
            )
        } else {
            let q = (p - EVO_AGB_FRAC_LOW) / (1.0 - EVO_AGB_FRAC_LOW);
            (
                smooth_r(r_rgb, r_agb, q),
                EVO_GIANT_T + (t_agb - EVO_GIANT_T) * smoothstep(q),
                StellarPhase::AsymptoticGiant,
            )
        }
    };
    let l = (r / R_SUN_GM).powi(2) * (t / 5772.0).powi(4);
    StarState {
        phase,
        progress: p,
        radius_gm: r,
        luminosity: l,
        temperature: t,
    }
}

/// Mass at the given age, after envelope loss but before mass transfer.
///
/// Low-mass stars peel off their envelope during the giant phase
/// (gradually, steepening near the end: ∝ p²). Massive stars lose a
/// fixed fraction of their mass to winds but keep at least their
/// remnant mass. Whatever is left leaves abruptly in the supernova,
/// which is handled in `become_remnant`, not here.
///
/// `t_ms` is passed in so callers that already have it avoid a
/// redundant `star_lifetime_gyr` evaluation in the hot loop.
pub(super) fn star_mass_at_pre(m_init: f64, t_ms: f64, age_gyr: f64) -> f64 {
    let t_ms = t_ms.max(1e-12);
    let post = t_ms * post_ms_frac(m_init);
    let p = ((age_gyr - t_ms) / post).clamp(0.0, 1.0);
    if p <= 0.0 {
        return m_init;
    }
    let (_, m_rem) = remnant_of(m_init);
    if m_init >= EVO_MASSIVE_M {
        let m_pre = (m_init * (1.0 - EVO_WIND_LOSS_MASSIVE)).max(m_rem);
        m_init - (m_init - m_pre) * p
    } else {
        m_init - (m_init - m_rem) * p * p
    }
}

/// Convenience wrapper that computes `t_ms` on the fly.
pub(super) fn star_mass_at(m_init: f64, age_gyr: f64) -> f64 {
    let t_ms = star_lifetime_gyr(BodyKind::Star, m_init).max(1e-12);
    star_mass_at_pre(m_init, t_ms, age_gyr)
}

/// Classify a body's stellar phase without computing full structure.
/// Non-stars return `None`. This mirrors `star_state`'s branch choice,
/// so callers that only need the phase skip the (more expensive)
/// radius/luminosity computation.
/// Post-MS progress at which a massive star becomes a Wolf–Rayet star, or 1
/// (never) below `EVO_WR_MIN_M`: those stars keep their red-supergiant
/// envelope to core collapse.
fn wr_start_frac(m_init: f64) -> f64 {
    if m_init >= EVO_WR_MIN_M {
        EVO_WR_FRAC_MASSIVE
    } else {
        1.0
    }
}

pub fn phase_of(b: &Bodies, i: usize) -> Option<StellarPhase> {
    if b.kind[i] != BodyKind::Star {
        return None;
    }
    let t_ms = star_lifetime_gyr(BodyKind::Star, b.m_init[i]).max(1e-12);
    if b.age_gyr[i] < t_ms {
        return Some(StellarPhase::MainSequence);
    }
    let post = t_ms * post_ms_frac(b.m_init[i]);
    let p = ((b.age_gyr[i] - t_ms) / post).clamp(0.0, 1.0);
    Some(if b.m_init[i] >= EVO_MASSIVE_M {
        if p < EVO_SUBGIANT_FRAC_MASSIVE {
            StellarPhase::Subgiant
        } else if p < wr_start_frac(b.m_init[i]) || wr_start_frac(b.m_init[i]) >= 1.0 {
            StellarPhase::RedSupergiant
        } else {
            StellarPhase::WolfRayet
        }
    } else if p < EVO_SUBGIANT_FRAC_LOW {
        StellarPhase::Subgiant
    } else if p < EVO_AGB_FRAC_LOW {
        StellarPhase::RedGiant
    } else {
        StellarPhase::AsymptoticGiant
    })
}

/// Luminosity of body `i` in L☉, including evolution. Each kind uses
/// its appropriate track: `star_state` for stars, the Mestel law for
/// white dwarfs, the Burrows track for brown dwarfs, and the flat
/// values from `star_luminosity` for everything else.
pub fn luminosity_of(b: &Bodies, i: usize) -> f64 {
    match b.kind[i] {
        BodyKind::Star => star_state(b.m_init[i], b.m[i], b.age_gyr[i]).luminosity,
        BodyKind::WhiteDwarf => wd_luminosity(b.m[i], b.age_gyr[i]),
        BodyKind::BrownDwarf => bd_state(b.m[i], b.age_gyr[i]).luminosity,
        k => star_luminosity(k, b.m[i]),
    }
}

/// Surface temperature of body `i` in K, including evolution.
pub fn temperature_of(b: &Bodies, i: usize) -> f64 {
    match b.kind[i] {
        BodyKind::Star => star_state(b.m_init[i], b.m[i], b.age_gyr[i]).temperature,
        BodyKind::WhiteDwarf => wd_temperature(b.m[i], b.age_gyr[i]),
        BodyKind::BrownDwarf => bd_state(b.m[i], b.age_gyr[i]).temperature,
        k => star_temperature(k, b.m[i]),
    }
}

/// Habitable zone (inner, outer) in AU.
///
/// Inverse-square scaling L = flux · r² with temperature-dependent
/// Kopparapu flux limits (`hz_flux_limits`). Returns (NaN, NaN) for a
/// non-luminous body.
pub fn habitable_zone_of(b: &Bodies, i: usize) -> (f64, f64) {
    let l = luminosity_of(b, i);
    if l <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let (si, so) = hz_flux_limits(temperature_of(b, i));
    ((l / si).sqrt(), (l / so).sqrt())
}

/// Time remaining until star `i` dies, in Gyr. Infinite for anything
/// that does not evolve (remnants, brown dwarfs, planets).
pub fn star_time_left_gyr(b: &Bodies, i: usize) -> f64 {
    if b.kind[i] != BodyKind::Star {
        return f64::INFINITY;
    }
    (star_total_life_gyr(b.m_init[i]) - b.age_gyr[i]).max(0.0)
}

/// Enable or disable stellar evolution. `gyr_per_time_unit` is the
/// number of simulated Gyr that pass per simulation time unit.
/// Non-finite or non-positive values disable evolution.
pub fn set_evolution_rate(b: &mut Bodies, gyr_per_time_unit: f64) {
    b.evolution_rate = if gyr_per_time_unit.is_finite() && gyr_per_time_unit > 0.0 {
        gyr_per_time_unit
    } else {
        0.0
    };
}

/// Force a star to a given age. Clamped to just before its death so
/// it remains a star. Mass, radius, and velocity-dependent forces are
/// refreshed via `set_mass`.
pub fn set_star_age(b: &mut Bodies, i: usize, age_gyr: f64) {
    if b.kind[i] != BodyKind::Star || !age_gyr.is_finite() {
        return;
    }
    let end = star_total_life_gyr(b.m_init[i]);
    let age = age_gyr.clamp(0.0, end * 0.999_999);
    b.age_gyr[i] = age;
    let target = star_mass_at(b.m_init[i], age);
    let m = target.min(b.m[i]);
    b.set_mass(i, m);
    let text = format!("{} set to age {:.3} Gyr", tag(b, i), age);
    let (x, y) = (b.x[i], b.y[i]);
    b.log(EventKind::User, text, x, y);
    user_modified(b);
}

// ---- Dwarf cooling -----------------------------------------------------------

/// Initial age assigned to a newly created body. White and brown dwarfs
/// start partly cooled so their presets match the pre-evolution
/// appearance at default age.
pub fn default_age_gyr(kind: BodyKind) -> f64 {
    match kind {
        BodyKind::WhiteDwarf => WD_DEFAULT_AGE_GYR,
        BodyKind::BrownDwarf => BD_DEFAULT_AGE_GYR,
        _ => 0.0,
    }
}

/// White dwarf luminosity in L☉.
///
/// A degenerate core with no nuclear source radiates its stored thermal energy,
/// giving L ∝ M · t^(-α). The slope is the Mestel 7/5 before 1 Gyr and 0.85
/// after it (see `WD_COOL_EXP_LATE`); the two meet at 1 Gyr. `t₀` smooths the
/// initial hot, non-degenerate phase.
pub fn wd_luminosity(m: f64, cooling_age_gyr: f64) -> f64 {
    let t = cooling_age_gyr.max(0.0) + WD_COOL_T0_GYR;
    let alpha = if t < 1.0 {
        WD_COOL_EXP_EARLY
    } else {
        WD_COOL_EXP_LATE
    };
    WD_COOL_L_REF * (m / (0.6 * M_SUN_ME)) * t.powf(-alpha)
}

/// White dwarf effective temperature in K, from L and the (fixed) WD
/// radius via Stefan-Boltzmann.
pub fn wd_temperature(m: f64, cooling_age_gyr: f64) -> f64 {
    let r = physical_radius(BodyKind::WhiteDwarf, m) / R_SUN_GM;
    5772.0 * (wd_luminosity(m, cooling_age_gyr) / (r * r)).powf(0.25)
}

/// Brown dwarf structure at one moment of its life.
#[derive(Clone, Copy, Debug)]
pub struct DwarfState {
    pub radius_gm: f64,
    /// In L☉.
    pub luminosity: f64,
    /// Surface temperature in K.
    pub temperature: f64,
}

/// Brown dwarf radius, luminosity, and temperature from mass and age.
///
/// Young brown dwarfs are puffy and bright, then contract and dim
/// along the Burrows et al. (2001) tracks:
///   L ∝ M^2.64 · t^-1.3
/// The radius relaxes toward `physical_radius` on a timescale of
/// `BD_R_CONTRACT_GYR`, normalized so that at `BD_DEFAULT_AGE_GYR`
/// the radius matches the static preset value (zero excess). The excess is
/// clamped at zero: past the reference age the contraction term would go
/// negative and push the radius *below* the mass–radius law, which is not a
/// state any brown dwarf reaches.
pub fn bd_state(m: f64, age_gyr: f64) -> DwarfState {
    let mj = m / JUPITER_MASS;
    let age = age_gyr.max(0.0);
    let shrink = ((-age / BD_R_CONTRACT_GYR).exp()
        - (-BD_DEFAULT_AGE_GYR / BD_R_CONTRACT_GYR).exp())
    .max(0.0);
    let r = physical_radius(BodyKind::BrownDwarf, m) * (1.0 + BD_R_YOUNG_EXCESS * shrink);
    let t = age.max(BD_AGE_FLOOR_GYR) / BD_DEFAULT_AGE_GYR;
    let l = BD_L_REF * (mj / 80.0).powf(BD_L_MASS_EXP) * t.powf(-BD_L_TIME_EXP);
    let temp = 5772.0 * (l / (r / R_SUN_GM).powi(2)).powf(0.25);
    DwarfState {
        radius_gm: r,
        luminosity: l,
        temperature: temp,
    }
}

// ---- Mass transfer in binaries ----------------------------------------------

/// Roche-lobe radius of the donor in a binary with separation `sep`.
///
/// Eggleton (1983) approximation, accurate to ~1% over all mass ratios:
///   r_L / sep = 0.49 q^(2/3) / (0.6 q^(2/3) + ln(1 + q^(1/3)))
/// with q = m_donor / m_other.
pub fn roche_lobe_radius(sep: f64, m_donor: f64, m_other: f64) -> f64 {
    let q = (m_donor / m_other).max(1e-12);
    let q13 = q.cbrt();
    let q23 = q13 * q13;
    sep * 0.49 * q23 / (0.6 * q23 + (1.0 + q13).ln())
}

/// Add `dm` to a star's initial mass.
///
/// A main-sequence star keeps the same fraction of its (now longer)
/// MS lifetime, so accretion makes it appear rejuvenated. A post-MS
/// star keeps its age but must not overrun the new end of life, so
/// its age is clamped to just below the new total lifetime.
pub(super) fn add_mass_to_star(b: &mut Bodies, i: usize, dm: f64) {
    let t0 = star_lifetime_gyr(BodyKind::Star, b.m_init[i]);
    if b.age_gyr[i] < t0 {
        let f = (b.age_gyr[i] / t0).clamp(0.0, 0.99);
        b.m_init[i] += dm;
        b.age_gyr[i] = f * star_lifetime_gyr(BodyKind::Star, b.m_init[i]);
    } else {
        b.m_init[i] += dm;
        let t_ms = star_lifetime_gyr(BodyKind::Star, b.m_init[i]);
        let end = t_ms * (1.0 + post_ms_frac(b.m_init[i]));
        b.age_gyr[i] = b.age_gyr[i].min(0.999 * end);
    }
}

/// Move `dm` from donor `d` to accretor `a`, of which the accretor keeps
/// `dm_acc` (≤ `dm`; a compact accretor is Eddington-limited, see
/// `eddington_rate`). The rest leaves the system from the accretor with its
/// orbital motion ("isotropic re-emission", the standard model of the outflow
/// a super-Eddington accretor drives).
///
/// The orbit responds as orbit-averaged transfer does: the pair's
/// centre-of-mass momentum and its orbital angular momentum change only by
/// what the lost mass carries, and the relative orbit keeps its eccentricity,
/// orientation and phase. Conservative transfer therefore follows
/// `a ∝ (M_d M_a)⁻²` and leaves a circular binary circular. A per-step
/// momentum kick (the earlier scheme) moved a few per cent of the donor every
/// ~1/7 of an Algol orbit and pumped e to ~0.3; real Roche-lobe binaries are
/// circular.
///
/// After the transfer, the accretor's fate is checked:
///   * super-Chandrasekhar white dwarf → Type Ia supernova (destroyed);
///   * heavy neutron star → collapse to black hole;
///   * brown dwarf crossing the hydrogen-burning limit → ignites.
///
/// Returns true if the accretor was destroyed.
pub(super) fn transfer_mass(b: &mut Bodies, d: usize, a: usize, dm: f64, dm_acc: f64) -> bool {
    let dm_acc = dm_acc.clamp(0.0, dm);
    let lost = dm - dm_acc;
    let (md, ma) = (b.m[d], b.m[a]);
    let mt = md + ma;
    let m_d = md - dm;
    let m_a = ma + dm_acc;
    let mt2 = m_d + m_a;
    let pd = [b.x[d], b.y[d], b.z[d]];
    let pa = [b.x[a], b.y[a], b.z[a]];
    let vd = [b.vx[d], b.vy[d], b.vz[d]];
    let va = [b.vx[a], b.vy[a], b.vz[a]];
    let mut com = [0.0; 3];
    let mut vcom = [0.0; 3];
    let mut r = [0.0; 3];
    let mut v = [0.0; 3];
    for k in 0..3 {
        // The lost mass leaves from the accretor with its velocity.
        com[k] = (md * pd[k] + ma * pa[k] - lost * pa[k]) / mt2;
        vcom[k] = (md * vd[k] + ma * va[k] - lost * va[k]) / mt2;
        r[k] = pd[k] - pa[k];
        v[k] = vd[k] - va[k];
    }
    let h = [
        r[1] * v[2] - r[2] * v[1],
        r[2] * v[0] - r[0] * v[2],
        r[0] * v[1] - r[1] * v[0],
    ];
    let hm = h[0].hypot(h[1]).hypot(h[2]);
    // Orbital angular momentum, J = μ h, less what the lost mass carries. The
    // accretor sits at -(m_d/M) r from the centre of mass, so the loss is
    // parallel to h; the M/M' factor is the exact shift of the centre of
    // mass when that mass is removed.
    let mu = md * ma / mt;
    let mu2 = m_d * m_a / mt2;
    let j2 = mu - lost * (md / mt).powi(2) * mt / mt2;
    let h2 = j2 / mu2 * hm;
    // Same conic: r scales with the semi-latus rectum p = h²/(GM) and v with
    // √(GM/p), which keeps e and the true anomaly.
    let (kr, kv) = if hm > 0.0 && h2 > 0.0 && mt2 > 0.0 {
        let kr = (h2 / hm).powi(2) * mt / mt2;
        (kr, (mt2 / mt / kr).sqrt())
    } else {
        (1.0, 1.0)
    };
    let (fd, fa) = (m_a / mt2, m_d / mt2);
    let new_pd: [f64; 3] = std::array::from_fn(|k| com[k] + fd * kr * r[k]);
    let new_pa: [f64; 3] = std::array::from_fn(|k| com[k] - fa * kr * r[k]);
    b.x[d] = new_pd[0];
    b.y[d] = new_pd[1];
    b.z[d] = new_pd[2];
    b.x[a] = new_pa[0];
    b.y[a] = new_pa[1];
    b.z[a] = new_pa[2];
    b._px[d] += new_pd[0] - pd[0];
    b._py[d] += new_pd[1] - pd[1];
    b._pz[d] += new_pd[2] - pd[2];
    b._px[a] += new_pa[0] - pa[0];
    b._py[a] += new_pa[1] - pa[1];
    b._pz[a] += new_pa[2] - pa[2];
    b.vx[d] = vcom[0] + fd * kv * v[0];
    b.vy[d] = vcom[1] + fd * kv * v[1];
    b.vz[d] = vcom[2] + fd * kv * v[2];
    b.vx[a] = vcom[0] - fa * kv * v[0];
    b.vy[a] = vcom[1] - fa * kv * v[1];
    b.vz[a] = vcom[2] - fa * kv * v[2];

    b.set_mass(d, m_d);
    if b.kind[a] == BodyKind::Star {
        add_mass_to_star(b, a, dm_acc);
    }
    b.set_mass(a, m_a);
    if b.kind[a] != BodyKind::Star {
        b.m_init[a] = m_a;
    }

    let (x, y) = (b.x[a], b.y[a]);
    match b.kind[a] {
        BodyKind::WhiteDwarf if m_a > WD_M_MAX => {
            let text = format!("{} exploded as a Type Ia supernova", tag(b, a));
            b.log(EventKind::Evolve, text, x, y);
            b.dead[a] = true;
            return true;
        }
        BodyKind::NeutronStar if m_a > NS_M_MAX => {
            b.kind[a] = BodyKind::BlackHole;
            b.set_mass(a, m_a);
            let text = format!("{} collapsed to a black hole", tag(b, a));
            b.log(EventKind::Evolve, text, x, y);
        }
        BodyKind::BrownDwarf if m_a >= STAR_M_MIN => {
            b.kind[a] = BodyKind::Star;
            b.m_init[a] = m_a;
            b.age_gyr[a] = 0.0;
            b.set_mass(a, m_a);
            let text = format!("{} ignited as a star", tag(b, a));
            b.log(EventKind::Evolve, text, x, y);
        }
        _ => {}
    }
    false
}

/// Simulation time `dt` in years.
fn years(dt: f64) -> f64 {
    dt * time_unit_s() / (SECONDS_PER_GYR / 1e9)
}

/// Kelvin–Helmholtz time of star `i`, in years: `G M² / (R L)`.
fn kelvin_helmholtz_yr(b: &Bodies, i: usize) -> f64 {
    let m = b.m[i] / M_SUN_ME;
    let r = b.r[i] / R_SUN_GM;
    let l = luminosity_of(b, i);
    let t = KH_TIME_SUN_YR * m * m / (r * l);
    if t > 0.0 { t } else { f64::INFINITY }
}

/// Eddington-limited accretion rate of body `i`, in M☉/yr. The radiative
/// efficiency is `η = GM/(Rc²)` for a white dwarf or neutron star and 0.1
/// for a black hole (a thin disk to the innermost stable orbit). A 10 M☉ hole
/// takes ~2.6e-7 M☉/yr, a 1.4 M☉ neutron star ~2e-8, a 0.6 M☉ white dwarf
/// ~1e-5.
pub fn eddington_rate(b: &Bodies, i: usize) -> f64 {
    let eta = match b.kind[i] {
        BodyKind::BlackHole => 0.1,
        _ => {
            let c = c_sim();
            (G * b.m[i] / (b.r[i] * c * c)).clamp(1e-5, 0.4)
        }
    };
    EDDINGTON_MDOT_PER_MSUN / eta * (b.m[i] / M_SUN_ME)
}

/// Most mass accretor `a` can take in `dt`: unlimited for a star, the
/// Eddington rate (on the evolution clock) for a white dwarf, neutron star or
/// black hole. The excess is blown out of the system.
fn accretion_cap(b: &Bodies, a: usize, dt: f64) -> f64 {
    if matches!(
        b.kind[a],
        BodyKind::WhiteDwarf | BodyKind::NeutronStar | BodyKind::BlackHole
    ) {
        eddington_rate(b, a) * M_SUN_ME * years(dt) * clock_speedup(b)
    } else {
        f64::INFINITY
    }
}

/// Least mass the donor can reach before transfer stalls.
///
/// A still-main-sequence star stops at the hydrogen-burning limit;
/// a post-MS star stops at its future remnant mass (the core it
/// cannot shed). `t_ms` is the donor's MS lifetime, passed in so the
/// hot loop doesn't re-evaluate it.
pub(super) fn donor_floor_pre(b: &Bodies, i: usize, t_ms: f64) -> f64 {
    if b.age_gyr[i] < t_ms {
        STAR_M_MIN
    } else {
        remnant_of(b.m_init[i]).1
    }
}

/// One step of Roche-lobe overflow.
///
/// For every star that fills its Roche lobe with respect to its binary
/// partner, transfer mass at the dynamical rate scaled by the cube of
/// the overflow depth, capped by a small fraction of the donor per
/// step and by the donor floor. A giant that has been stripped of its
/// entire envelope is converted to its remnant in place.
///
/// Returns true if any mass changed (the caller must recompute forces).
pub(super) fn mass_transfer_step(b: &mut Bodies, dt: f64) -> bool {
    let hosts = host_list(b);
    if hosts.len() < 2 {
        return false;
    }
    let mut changed = false;
    let mut destroyed = false;
    for &d in &hosts {
        if b.dead[d] || b.kind[d] != BodyKind::Star {
            continue;
        }
        let rd = b.r[d];
        let reach = MT_NEAR_RADII * rd;
        let near = hosts.iter().any(|&k| {
            k != d
                && (b.x[k] - b.x[d])
                    .hypot(b.y[k] - b.y[d])
                    .hypot(b.z[k] - b.z[d])
                    < reach
        });
        let partner = if near {
            binary_partner_in(b, &hosts, d)
        } else {
            None
        };

        // Overflow fraction x ∈ (0, 1]: how far inside the Roche lobe
        // the donor's surface has moved. 0 means it exactly fills.
        let overflow = partner.filter(|&a| !b.dead[a]).and_then(|a| {
            let sep = (b.x[a] - b.x[d])
                .hypot(b.y[a] - b.y[d])
                .hypot(b.z[a] - b.z[d]);
            let x = ((rd - roche_lobe_radius(sep, b.m[d], b.m[a])) / rd).clamp(0.0, 1.0);
            (x > 0.0).then_some((a, x))
        });

        let Some((a, x)) = overflow else {
            if b.rlof[d] {
                b.rlof[d] = false;
                let text = format!("{} stopped transferring mass", tag(b, d));
                let (px, py) = (b.x[d], b.y[d]);
                b.log(EventKind::Evolve, text, px, py);
            }
            continue;
        };
        if !b.rlof[d] {
            // Stability: a donor much heavier than its partner shrinks its
            // lobe as it loses mass, so the transfer runs away. Giants
            // (deep convective envelopes) tolerate q = m_d/m_a only up to
            // ~1.4; main-sequence donors to ~3. Beyond that the partner is
            // swallowed in a common envelope, which here ends in a merger.
            let post_ms = b.age_gyr[d] >= star_lifetime_gyr(BodyKind::Star, b.m_init[d]);
            let q = b.m[d] / b.m[a].max(1e-30);
            let q_crit = if post_ms { 1.4 } else { 3.0 };
            if q > q_crit && b.kind[a] != BodyKind::BlackHole {
                let text = format!(
                    "{} overflowed unstably onto {}: common envelope",
                    tag(b, d),
                    tag(b, a)
                );
                let (px, py) = (b.x[d], b.y[d]);
                b.log(EventKind::Evolve, text, px, py);
                super::collisions::merge(b, d, a);
                destroyed = true;
                changed = true;
                continue;
            }
            b.rlof[d] = true;
            let text = format!("{} began transferring mass to {}", tag(b, d), tag(b, a));
            let (px, py) = (b.x[d], b.y[d]);
            b.log(EventKind::Evolve, text, px, py);
        }

        let t_ms = star_lifetime_gyr(BodyKind::Star, b.m_init[d]).max(1e-12);
        let floor = donor_floor_pre(b, d, t_ms);
        let room = (b.m[d] - floor).max(0.0);
        let t_dyn = (rd.powi(3) / (G * b.m[d])).sqrt();
        let rate = MT_RATE_COEFF * b.m[d] / t_dyn * x.powi(3);
        // Physical ceiling: the donor's thermal (Kelvin–Helmholtz) rate, on
        // the evolution clock. Below it the transfer regulates itself through
        // the orbit: it runs only as fast as the donor's growth and the lobe's
        // response keep it overflowing.
        let thermal = clock_speedup(b) * years(dt) * b.m[d] / kelvin_helmholtz_yr(b, d);
        let dm = (rate * dt)
            .min(MT_MAX_FRAC_PER_STEP * b.m[d])
            .min(room)
            .min(thermal);
        if dm > 0.0 {
            mark_energy(b);
            if transfer_mass(b, d, a, dm, accretion_cap(b, a, dt).min(dm)) {
                destroyed = true;
            }
            changed = true;
        }

        // A low-mass giant with no envelope left is a bare core: a
        // white dwarf. Convert in place so the next step sees a WD.
        if b.m_init[d] < EVO_MASSIVE_M && b.age_gyr[d] >= t_ms && b.m[d] - floor <= 1e-9 * floor {
            b.rlof[d] = false;
            become_remnant(b, d, false);
            changed = true;
        }
    }
    if destroyed {
        b.compact();
        b.parent_cache_valid = false;
    }
    changed
}

/// km/s per simulation velocity unit. Used to convert supernova kick
/// dispersions (given in km/s) into simulation units.
pub(super) fn vel_unit_kms() -> f64 {
    LEN_KM / time_unit_s()
}

/// Rescale the orbit of everything bound to a host that lost mass
/// slowly, i.e. adiabatically with respect to the orbital period.
///
/// Under adiabatic mass loss the orbital action a·M is invariant, so
/// separations grow as M_old / M_new and orbital velocities shrink by
/// the inverse factor. This is not expressible by simply changing the
/// host's mass while leaving the state alone — that would correspond
/// to impulsive loss. So positions and velocities are rewritten
/// explicitly here.
///
/// Only bodies orbiting `i` are touched:
///   * its planets and debris, whose stored parent is `i`;
///   * a close bound stellar companion. Wide pairs are left alone,
///     because on a ring they cannot be told apart from neighboring
///     systems that must not move.
/// Their own satellites (moons, S-type planets) ride along with them
/// so their internal orbits stay intact. Linear momentum is not
/// conserved here: the ejected envelope carries the difference.
pub(super) fn adiabatic_expand(b: &mut Bodies, i: usize, m_old: f64, m_new: f64) {
    /// Companion stars closer than this (about 100 AU, in Gm) expand
    /// with the orbit; wider pairs stay put.
    const ADIABATIC_COMPANION_MAX_GM: f64 = 15_000.0;
    let n = b.len();
    if m_new >= m_old || n < 2 {
        return;
    }
    let hosts = host_list(b);
    let use_cache = b.parent_cache_valid && b.parent_cache.len() == n;
    let parents: Vec<Option<usize>> = (0..n)
        .map(|k| {
            if k == i || b.dead[k] {
                None
            } else if use_cache {
                b.parent_cache[k]
            } else {
                find_parent(b, k)
            }
        })
        .collect();

    // Host state at the start of the expansion.
    let (sx, sy, sz, svx, svy, svz) = (b.x[i], b.y[i], b.z[i], b.vx[i], b.vy[i], b.vz[i]);

    // (dx, dy, dz, dvx, dvy, dvz) to apply to each body.
    let mut delta: Vec<Option<[f64; 6]>> = vec![None; n];
    for k in 0..n {
        if k == i || b.dead[k] {
            continue;
        }
        let direct = if is_host_kind(b.kind[k]) {
            // Close bound stellar companion only; wide pairs may be
            // other systems.
            (b.x[k] - sx).hypot(b.y[k] - sy).hypot(b.z[k] - sz) < ADIABATIC_COMPANION_MAX_GM
                && binary_partner_in(b, &hosts, k) == Some(i)
        } else {
            parents[k] == Some(i)
        };
        if !direct {
            continue;
        }

        // Two-body parameter: include the satellite's own mass in the
        // total, so a massive companion shrinks less than a light one.
        let rho = (m_new + b.m[k]) / (m_old + b.m[k]);
        let (rx, ry, rz) = (b.x[k] - sx, b.y[k] - sy, b.z[k] - sz);
        let (rvx, rvy, rvz) = (b.vx[k] - svx, b.vy[k] - svy, b.vz[k] - svz);
        delta[k] = Some([
            rx / rho - rx,
            ry / rho - ry,
            rz / rho - rz,
            rvx * rho - rvx,
            rvy * rho - rvy,
            rvz * rho - rvz,
        ]);
    }

    // Satellites of a moved body ride along with it. Their own orbit
    // around their parent is preserved because both get the same delta.
    let mut ride: Vec<Option<[f64; 6]>> = vec![None; n];
    for k in 0..n {
        if k == i || b.dead[k] || delta[k].is_some() {
            continue;
        }
        if let Some(p) = parents[k]
            && p != i
        {
            ride[k] = delta[p];
        }
    }

    for k in 0..n {
        if let Some(d) = delta[k].or(ride[k]) {
            b.x[k] += d[0];
            b.y[k] += d[1];
            b.z[k] += d[2];
            b.vx[k] += d[3];
            b.vy[k] += d[4];
            b.vz[k] += d[5];
            b._px[k] = b.x[k];
            b._py[k] = b.y[k];
            b._pz[k] = b.z[k];
        }
    }
}

/// Salt that separates the neutron-star spin draw from any other id-seeded
/// private stream (the Yarkovsky spin sign, moon tilts).
const NS_SPIN_SEED_SALT: u64 = 0x9e37_79b9_7f4a_7c15;

/// Birth spin (angular momentum, sim units) for neutron star `i`.
///
/// Drawn from a **private RNG seeded from the body id**, never from `b.rng`: a
/// draw on the shared stream would renumber every system generated after it, and
/// the id survives save/load, so a reloaded remnant keeps the rotation it was
/// born with. The period is log-uniform inside one of the two populations (see
/// `NS_SPIN_MS_FRAC` and its neighbours), then converted through
/// `spin_for_period`, so `spin_period_s` inverts it back to a real period.
pub fn ns_birth_spin(b: &Bodies, i: usize) -> f64 {
    let mut rng = XorShift::new((b.id[i] ^ NS_SPIN_SEED_SALT) as u128);
    let (lo, hi) = if rng.next_f64() < NS_SPIN_MS_FRAC {
        (NS_SPIN_MS_MIN_S, NS_SPIN_MS_MAX_S)
    } else {
        (NS_SPIN_NORMAL_MIN_S, NS_SPIN_NORMAL_MAX_S)
    };
    let period_s = lo * (hi / lo).powf(rng.next_f64());
    spin_for_period(BodyKind::NeutronStar, b.m[i], b.r[i], period_s)
}

/// End of a star's life: turn it into its remnant.
///
/// The evolutionary path matters:
///   * White dwarfs form by slow (adiabatic) envelope ejection, so
///     surrounding orbits expand with `adiabatic_expand`.
///   * Neutron stars and black holes form in a sudden supernova: the
///     envelope leaves before the orbiting bodies can respond, so
///     velocities are kept as they are and wide planets may become
///     unbound. A stochastic kick is added if `sn_kicks` is enabled.
///     Black holes receive the same impulse as a canonical neutron
///     star, so a heavier remnant moves more slowly.
///   * A neutron star keeps the core's rotation, so `ns_birth_spin` sets its
///     spin (born near breakup, log-uniform within the pulsar populations).
///     Black holes get no spin: there is no Kerr parameter to carry one.
///
/// `eject` launches the visible planetary-nebula / supernova ejecta shell. It
/// is false when the envelope was stripped by Roche-lobe transfer (the Algol
/// and black-hole demos): that mass went to the companion, not into a shell.
pub(super) fn become_remnant(b: &mut Bodies, i: usize, eject: bool) {
    mark_energy(b);
    let (kind, m_rem) = remnant_of(b.m_init[i]);
    let m_old = b.m[i];
    let m_init_old = b.m_init[i];
    let r_old = b.r[i];
    let before = tag(b, i);
    let (x, y) = (b.x[i], b.y[i]);
    if kind == BodyKind::WhiteDwarf {
        adiabatic_expand(b, i, m_old, m_rem.min(m_old));
    }
    b.kind[i] = kind;
    b.bulk_density[i] = EARTH_RHO_GCC;
    b.set_mass(i, m_rem.min(b.m[i]));
    b.age_gyr[i] = 0.0;
    b.m_init[i] = b.m[i];
    b.origin[i] = BodyOrigin::Spawned;
    // The shell stands for the whole ejected envelope, including the wind
    // mass already lost during the giant/WR phase; the instantaneous
    // `m_old - m_rem` is zero for a WR star whose wind has already removed
    // everything above the remnant.
    let lost = (m_init_old - b.m[i]).max(0.0);
    let v_esc = (2.0 * G * b.m[i] / r_old.max(1e-9)).sqrt();
    match kind {
        BodyKind::WhiteDwarf => {
            let text = format!("{} shed its envelope and became {}", before, tag(b, i));
            b.log(EventKind::Evolve, text, x, y);
            // The ejected envelope is a planetary nebula: launch it at the old
            // envelope radius, just above the remnant's escape speed. A donor
            // stripped by Roche-lobe transfer (`eject == false`) sent its
            // envelope to the companion, not into a shell.
            if eject {
                dust::eject_shell(b, i, lost, r_old, 1.1 * v_esc, dust::DUST_SHELL_GRAINS);
            }
        }
        _ => {
            let what = if kind == BodyKind::BlackHole {
                "black hole"
            } else {
                "neutron star"
            };
            let text = format!("{} exploded as a supernova and left a {}", before, what);
            b.log(EventKind::Evolve, text, x, y);
            // The SN ejecta shell is compressed to a visible speed: the real
            // ~10^4 km/s would cross the field (and the whole demo) in a
            // fraction of a step. 5x the remnant escape speed keeps it in
            // frame for the ~0.6 yr the scenario runs.
            if eject {
                dust::eject_shell(b, i, lost, r_old, 5.0 * v_esc, dust::DUST_SHELL_GRAINS);
            }
            if b.sn_kicks {
                // Same momentum kick for BH as for NS, so heavier
                // remnants recoil more slowly.
                let scale = (NS_M_MIN / b.m[i]).min(1.0);
                let sigma = SN_KICK_SIGMA_KMS / vel_unit_kms() * scale;
                let kx = sample_normal(&mut b.rng, 0.0, sigma);
                let ky = sample_normal(&mut b.rng, 0.0, sigma);
                b.vx[i] += kx;
                b.vy[i] += ky;
                // The third component is drawn only in a non-planar system,
                // so planar runs keep their random stream.
                if (0..b.len()).any(|k| b.z[k] != 0.0 || b.vz[k] != 0.0) {
                    b.vz[i] += sample_normal(&mut b.rng, 0.0, sigma);
                }
            }
        }
    }
    // A neutron star carries the angular momentum of the collapsing core with it:
    // born near breakup, then spinning down through the pulsar population. This
    // is a private id-seeded draw, so it does not shift the SN-kick stream above.
    if kind == BodyKind::NeutronStar {
        b.spin[i] = ns_birth_spin(b, i);
        b.spin_x[i] = 0.0;
        b.spin_y[i] = 0.0;
        b.pole[i] = None;
    } else if matches!(kind, BodyKind::WhiteDwarf | BodyKind::BlackHole) {
        b.set_spin_vec(i, [0.0, 0.0, 0.0]);
        b.pole[i] = None;
    }
    b._px[i] = b.x[i];
    b._py[i] = b.y[i];
    b._pz[i] = b.z[i];
    b.parent_cache_valid = false;
}

/// Advance every evolving body by `dt` simulation time.
///
/// Order of operations:
///   1. White and brown dwarfs: age only; their structure follows from
///      age alone, so just refresh the radius.
///   2. Stars: detect the MS → giant transition (for logging), advance
///      mass loss, and collect those that reached end of life.
///   3. Convert dying stars to remnants.
///   4. Run one mass-transfer step if the feature is enabled.
///   5. Recompute accelerations if mass or membership changed.
///
/// A no-op while `evolution_rate` is zero.
pub(super) fn evolve_stars(b: &mut Bodies, dt: f64) {
    if b.evolution_rate <= 0.0 {
        return;
    }
    let dage = dt * b.evolution_rate;
    // Host list once per call: wind capture needs the companions.
    let hosts = host_list(b);
    let mut dying: Vec<usize> = Vec::new();
    let mut mass_changed = false;
    for i in 0..b.len() {
        if b.dead[i] {
            continue;
        }
        match b.kind[i] {
            BodyKind::WhiteDwarf => {
                b.age_gyr[i] += dage;
                continue;
            }
            BodyKind::BrownDwarf => {
                b.age_gyr[i] += dage;
                b.r[i] = b.radius_now(i);
                continue;
            }
            BodyKind::Star => {}
            _ => continue,
        }
        let m0 = b.m_init[i];
        let t_ms = star_lifetime_gyr(BodyKind::Star, m0).max(1e-12);
        let end = t_ms * (1.0 + post_ms_frac(m0));

        // Detect the MS → giant crossing within this step (only for
        // logging; the structure itself doesn't need it).
        let leaving_ms = b.age_gyr[i] < t_ms && b.age_gyr[i] + dage >= t_ms;
        let before = leaving_ms.then(|| tag(b, i));

        b.age_gyr[i] += dage;
        let age = b.age_gyr[i];
        if age >= end {
            dying.push(i);
            continue;
        }
        if let Some(before) = before {
            let text = format!("{} left the main sequence and began to swell", before);
            let (x, y) = (b.x[i], b.y[i]);
            b.log(EventKind::Evolve, text, x, y);
        }

        if age < t_ms {
            // Main sequence: a slow wind (the Sun loses ~2e-14 M☉/yr) shrinks
            // the star, and `adiabatic_expand` makes its planets drift out as
            // the binding mass falls.
            let l = star_state(m0, b.m[i], age).luminosity;
            let m_sun = (b.m[i] / M_SUN_ME).max(1e-6);
            let r_sun = (b.r[i] / R_SUN_GM).max(1e-6);
            let rate = MS_WIND_MDOT_SUN * l * r_sun / m_sun; // M☉/yr
            let dm = (rate * 1e9 * dage * M_SUN_ME).min(0.5 * b.m[i]);
            let m_new = (b.m[i] - dm).max(STAR_M_MIN);
            // Skip a change below the star mass's own resolution (and the
            // resulting three population-sized allocations in
            // `adiabatic_expand`): at the default aging rate a step's Reimers
            // wind is far below one ULP of a solar mass.
            if m_new < b.m[i] && (b.m[i] - m_new) > 1e-12 * b.m[i] {
                mark_energy(b);
                adiabatic_expand(b, i, b.m[i], m_new);
                b.set_mass(i, m_new);
                mass_changed = true;
                // A close companion captures a fraction of the wind.
                if let Some(comp) = wind_companion(b, &hosts, i) {
                    accrete_wind(b, i, comp, dm * WIND_ACCRETION_FRAC);
                }
            }
            let f = (age / t_ms).clamp(0.0, 1.0);
            b.r[i] = physical_radius(BodyKind::Star, b.m[i]) * ms_radius_factor(f);
        } else {
            // Post-MS: mass loss.
            let target = star_mass_at_pre(m0, t_ms, age);
            if target < b.m[i] {
                mark_energy(b);
                adiabatic_expand(b, i, b.m[i], target);
                b.set_mass(i, target);
                mass_changed = true;
            } else {
                b.r[i] = b.radius_now(i);
            }
        }
    }
    for &i in &dying {
        become_remnant(b, i, true);
    }
    if b.mass_transfer && mass_transfer_step(b, dt) {
        mass_changed = true;
    }
    // Masses changed, so the stored accelerations are stale.
    if mass_changed || !dying.is_empty() {
        compute_accel(b);
    }
}

/// Nearest other host within `WIND_ACCRETION_MAX_GM`: a wind-capturing
/// companion. Approximate — the real capture fraction is Bondi–Hoyle — but it
/// keeps the wind's mass inside the system when a companion is close.
fn wind_companion(b: &Bodies, hosts: &[usize], i: usize) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for &h in hosts {
        if h == i || b.dead[h] {
            continue;
        }
        let dx = b.x[h] - b.x[i];
        let dy = b.y[h] - b.y[i];
        let dz = b.z[h] - b.z[i];
        let d2 = dx * dx + dy * dy + dz * dz;
        if best.is_none_or(|(_, bd)| d2 < bd) {
            best = Some((h, d2));
        }
    }
    best.filter(|&(_, d2)| d2 < WIND_ACCRETION_MAX_GM * WIND_ACCRETION_MAX_GM)
        .map(|(h, _)| h)
}

/// Mix `dm` of `donor`'s wind into `acc`, conserving momentum: the donor keeps
/// its velocity and the accretor takes the momentum-weighted mean.
fn accrete_wind(b: &mut Bodies, donor: usize, acc: usize, dm: f64) {
    if dm <= 0.0 || b.m[acc] <= 0.0 || acc == donor {
        return;
    }
    let m_a = b.m[acc];
    let f = dm / (m_a + dm);
    b.vx[acc] += f * (b.vx[donor] - b.vx[acc]);
    b.vy[acc] += f * (b.vy[donor] - b.vy[acc]);
    b.vz[acc] += f * (b.vz[donor] - b.vz[acc]);
    b.set_mass(acc, m_a + dm);
}
