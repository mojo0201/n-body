//! Surface climate: the atmosphere criterion and the greenhouse term, checked
//! against the Solar System bodies the two fudge factors were calibrated on.
//!
//! Real surface temperatures: Mercury 440 K (day side), Venus 737, Earth 288,
//! Mars 210, Titan 94. Airless bodies scatter their absorbed light back out, so
//! the model's day-side average lands a little above the textbook mean.

use super::super::*;

/// `surface_climate` for a body of mass `m` (M⊕) and radius `r_km`, sitting at
/// stellar flux `s` (S⊕) from a Sun-like star, with `hz` limits from that star.
fn climate_at(m: f64, r_km: f64, s: f64) -> SurfaceClimate {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let p = b.push(au_in_gm(), 0.0, 0.0, 0.0, m, BodyKind::Planet);
    b.r[p] = r_km / LEN_KM;
    let (hz_in, hz_out) = hz_flux_limits(5780.0);
    surface_climate(&b, p, s, hz_in, hz_out, 0.0)
}

/// The four terrestrial planets, including Venus's runaway greenhouse, which the
/// optical depth has to be calibrated on: 33 gave 675 K, 62 K below the planet.
#[test]
fn climate_reproduces_the_terrestrial_planets() {
    for (name, m, r_km, s, want_atm, want_t) in [
        ("Mercury", 0.055, 2440.0, 6.677, Atmosphere::None, 434.0),
        ("Venus", 0.815, 6052.0, 1.913, Atmosphere::Runaway, 735.0),
        ("Earth", 1.0, 6371.0, 1.0, Atmosphere::Full, 288.0),
        ("Mars", 0.107, 3390.0, 0.4306, Atmosphere::Thin, 208.0),
    ] {
        let c = climate_at(m, r_km, s);
        assert_eq!(c.atmosphere, want_atm, "{name}: atmosphere class");
        assert!(
            (c.t_surface - want_t).abs() < 15.0,
            "{name}: {:.0} K, want ~{want_t:.0} K",
            c.t_surface
        );
    }
}

/// Titan keeps an atmosphere three times denser than Earth's, although it is
/// held only 70% as tightly against escape as Mars is (v_esc²/T_eq of 0.085
/// against 0.12): the Sun heats it 40× less. The gravity-only test called it
/// thin, which is the same mistake as calling Mars thick.
#[test]
fn climate_titan_keeps_a_thick_atmosphere() {
    let titan = climate_at(0.0225, 2575.0, 0.0109);
    assert_eq!(titan.atmosphere, Atmosphere::Full, "Titan holds 1.45 bar");
    let mars = climate_at(0.107, 3390.0, 0.4306);
    assert_eq!(mars.atmosphere, Atmosphere::Thin, "Mars holds 6 mbar");
    assert!(
        (titan.t_surface - 94.0).abs() < 15.0,
        "Titan: {:.0} K, real 94 K",
        titan.t_surface
    );
}

/// The Galilean moons stay thin: they are colder than Titan but far less
/// massive, and the flux weighting must not promote them along with it.
#[test]
fn climate_galilean_moons_stay_thin() {
    for (name, m, r_km) in [
        ("Europa", 0.008, 1561.0),
        ("Ganymede", 0.025, 2634.0),
        ("Callisto", 0.018, 2410.0),
    ] {
        let c = climate_at(m, r_km, 0.0369);
        assert_eq!(
            c.atmosphere,
            Atmosphere::Thin,
            "{name} has no more than a tenuous exosphere"
        );
    }
}

/// A hot planet loses its atmosphere and a cold one keeps it: the criterion has
/// to be monotone in the flux, or a body's class would flip as its orbit moved.
#[test]
fn climate_escape_is_monotone_in_flux() {
    let rank = |a: Atmosphere| match a {
        Atmosphere::None => 0,
        Atmosphere::Thin => 1,
        Atmosphere::Full | Atmosphere::Runaway | Atmosphere::Giant => 2,
    };
    let mut prev = 2;
    for s in [0.01, 0.1, 1.0, 3.0, 30.0, 100.0] {
        let c = climate_at(1.0, 6371.0, s);
        let r = rank(c.atmosphere);
        assert!(
            r <= prev,
            "at {s} S⊕ an Earth-mass planet holds a *better* atmosphere ({:?}) than at lower flux",
            c.atmosphere
        );
        prev = r;
    }
    assert_eq!(
        climate_at(1.0, 6371.0, 100.0).atmosphere,
        Atmosphere::None,
        "100 S⊕ strips an Earth: 0.49/√S falls below the airless threshold at ~97"
    );
}

/// The interior diagnostic is illustrative but must be finite, additive and
/// reflect the obvious cases: an Earth-like density is iron-bearing, a gas
/// giant is envelope-dominated and an icy class keeps a large ice fraction.
#[test]
fn interior_fractions_are_additive_and_class_sensitive() {
    let mut b = Bodies::with_capacity(4);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let earth = b.push(1.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.bulk_density[earth] = 5.51;
    b.class[earth] = BodyClass::Rocky;
    b.r[earth] = radius_from_density(1.0, 5.51);
    let e = planet_interior(&b, earth).expect("Earth interior");
    assert!((e.iron + e.silicate + e.ice + e.gas - 1.0).abs() < 1e-9);
    assert!(e.iron > 0.2, "Earth iron fraction {:.3}", e.iron);
    assert!(e.core_radius_fraction > 0.0);

    let gas = b.push(5.0, 0.0, 0.0, 0.0, 318.0, BodyKind::Planet);
    b.bulk_density[gas] = 1.33;
    b.class[gas] = BodyClass::C;
    let g = planet_interior(&b, gas).expect("Jupiter interior");
    assert!(g.gas > 0.4, "gas fraction {:.3}", g.gas);
    assert!((g.iron + g.silicate + g.ice + g.gas - 1.0).abs() < 1e-9);

    let icy = b.push(9.0, 0.0, 0.0, 0.0, 0.05, BodyKind::DwarfPlanet);
    b.bulk_density[icy] = 1.0;
    b.class[icy] = BodyClass::Icy;
    let i = planet_interior(&b, icy).expect("icy interior");
    assert!(i.ice > 0.3, "ice fraction {:.3}", i.ice);
    assert!((i.iron + i.silicate + i.ice + i.gas - 1.0).abs() < 1e-9);
}

/// The runaway switch sits at the moist-greenhouse limit: just inside it the
/// planet is merely hot, at and beyond it the atmosphere is a runaway one.
#[test]
fn climate_runaway_starts_at_the_moist_greenhouse_limit() {
    let (hz_in, _) = hz_flux_limits(5780.0);
    let just_below = climate_at(0.815, 6052.0, hz_in * 0.95);
    let beyond = climate_at(0.815, 6052.0, hz_in * 1.8);
    assert_eq!(just_below.atmosphere, Atmosphere::Full);
    assert_eq!(beyond.atmosphere, Atmosphere::Runaway);
    assert!(
        beyond.t_surface > just_below.t_surface + 100.0,
        "runaway {:.0} K vs moist {:.0} K",
        beyond.t_surface,
        just_below.t_surface
    );
}

/// A moon's tidal heating is raised by its **planet**, not by the star.
///
/// Io is the canonical case: its equilibrium temperature must include the
/// Jupiter-raised tide, which is orders of magnitude larger than the
/// Sun-raised one. `planet_equilibrium_temp` used to hop to the star before
/// calling `tidal_heating_w`, so the tidal term on any moon was effectively
/// zero while the inspector (which passes the immediate parent) showed the
/// real value.
#[test]
fn planet_equilibrium_temp_includes_the_planet_tide_on_a_moon() {
    let moon_system = |e: f64| -> Bodies {
        let mut b = Bodies::with_capacity(3);
        b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
        let a_planet = 5.2 * au_in_gm();
        let v_planet = (G * M_SUN_ME / a_planet).sqrt();
        let planet = b.push(a_planet, 0.0, 0.0, v_planet, 318.0, BodyKind::Planet);
        let a_moon = 0.0028 * au_in_gm();
        let m_moon = 0.015;
        let mu = G * (b.m[planet] + m_moon);
        let r = a_moon * (1.0 - e);
        let v = (mu * (1.0 + e) / r).sqrt();
        b.push(
            a_planet + r,
            0.0,
            0.0,
            v_planet + v,
            m_moon,
            BodyKind::Planet,
        );
        b.refresh_parent_cache();
        b
    };
    let cold = moon_system(0.0);
    let warm = moon_system(0.02);
    assert_eq!(
        cold.parent_cache[2],
        Some(1),
        "the moon must be parented to the planet"
    );
    let t_cold = planet_equilibrium_temp(&cold, 2).expect("lit moon");
    let t_warm = planet_equilibrium_temp(&warm, 2).expect("lit moon");
    assert!(
        t_warm > t_cold + 1.0,
        "tidal heating missing: e=0 {t_cold:.1} K vs e=0.02 {t_warm:.1} K"
    );
}
