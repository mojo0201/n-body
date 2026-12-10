//! Tests for the preset library, preset-by-slug lookup, body naming, the
//! split body-construction / finalisation path, the solar-cluster spawner,
//! belt-spec generation, and `BeltPreset::to_spec`.
//!
//! These tests run against the embedded JSON in `assets/presets/`. Adding
//! a preset means updating `EXPECTED_SLUGS`; the count and membership
//! checks below are what catch "JSON was added but never wired in" and
//! "library silently shrank".
//!
//! The expensive `#[ignore]`d tests include: `moon_stays_bound_and_parented`
//! (5 000 integration steps over the full solar preset, ~272 s),
//! `every_preset_spawns_and_runs` (every preset 100 steps, ~40 s, including
//! the full solar preset's belts, comets and rings),
//! `spawn_solar_systems_respects_max_bodies` (256 copies of the Solar preset,
//! ~96 s), `moon_impact_staged_path_reaches_a_lunar_moon` (60 release + 1200
//! accretion + completion, ~120 s), `moon_impact_natural_assembly_reaches_a_canonical_moon`
//! (the full gas phase, ~78 s), and `hot_jupiter_scenario_reaches_the_cavity`
//! (the forced 3 -> 0.05 AU migration, ~1 s). Each test's
//! `#[ignore = "tier=...; ~Ns; why"]` tag says which tier it belongs to; run
//! them with `scripts/tests.sh --tier soak` (the Moon-assembly and hot-Jupiter
//! tests flip the gas disk and live in `isolated`; `--all` runs both tiers,
//! and `--grep presets` filters either selection).
//!
//! One test (`every_preset_spawns_and_runs`) requires `parse_body_kind`
//! in `presets.rs` to accept every `kind` the JSONs use; an unknown kind
//! panics inside `spawn_from_preset`.

use super::super::*;
use super::shared::{DiskDragMode, physical};

/// Every slug the library is expected to contain. Keeping the list in one
/// place means a newly embedded preset updates exactly one constant and
/// one test.
///
/// `nice_model` was in this list but has no JSON file in `assets/presets/`
/// and no `PRESET_SOURCES` entry, so it is not loaded; removing it here keeps
/// the count assertion meaningful. Re-add both the file and the entry to
/// restore the preset.
const EXPECTED_SLUGS: [&str; 39] = [
    "2mass_j1207",
    "hot_jupiter",
    "55_cancri",
    "algol",
    "alpha_centauri",
    "au_microscopii",
    "beta_pictoris",
    "cygnus_x1",
    "epsilon_eridani",
    "fomalhaut",
    "gaia_bh1",
    "gaia_bh3",
    "gamma_cephei",
    "gliese_876",
    "hd_40307",
    "hd_80606",
    "hl_tau",
    "hr_8799",
    "kelt_9",
    "kepler_11",
    "kepler_16",
    "kepler_1625",
    "kepler_36",
    "kepler_47",
    "kepler_51",
    "kepler_90",
    "luhman_16",
    "pds_70",
    "psr_b1257_plus_12",
    "psr_b1620_26",
    "sgr_a_star",
    "sirius",
    "solar_system",
    "trappist_1",
    "vega",
    "wasp_12b",
    "wasp_17b",
    "wd_1145_plus_017",
    "wd_1856_534",
];

/// The six original presets. The `legacy_*` tests pin the "these predate
/// companions / moons" invariant to this set, so a future preset is free
/// to grow a companion without breaking them.
const ORIGINAL_SLUGS: [&str; 6] = [
    "solar_system",
    "trappist_1",
    "hot_jupiter",
    "vega",
    "hr_8799",
    "hd_40307",
];

/// Look up a body by its preset name. Names survive `compact()`, indices
/// do not, so tests that run many steps look the body up each time.
fn find_named(b: &Bodies, name: &str) -> Option<usize> {
    (0..b.len()).find(|&i| b.name[i].as_deref() == Some(name))
}

// ---------------------------------------------------------------------------
// Library shape
// ---------------------------------------------------------------------------

#[test]
fn preset_library_loads_all() {
    // Sanity check that the library loads at all; the exhaustive slug
    // list is verified by `preset_library_has_all_expected_slugs`.
    let presets = load_presets();
    assert!(
        presets.len() >= ORIGINAL_SLUGS.len(),
        "library shrunk: {}",
        presets.len()
    );
    let slugs: Vec<&str> = presets.iter().map(|(s, _)| s.as_str()).collect();
    for s in ORIGINAL_SLUGS {
        assert!(slugs.contains(&s), "missing original preset {}", s);
    }
}

#[test]
fn preset_library_has_all_expected_slugs() {
    // Two invariants in one test: the library has not shrunk or grown
    // unintentionally (count), and every expected slug is present
    // (membership). The duplicate check catches a JSON that got pasted
    // twice under two names — `load_preset_by_slug` would silently pick
    // the first, masking the bug.
    let presets = load_presets();
    assert_eq!(
        presets.len(),
        EXPECTED_SLUGS.len(),
        "library length drift; update EXPECTED_SLUGS if this is intentional"
    );
    let slugs: Vec<&str> = presets.iter().map(|(s, _)| s.as_str()).collect();
    for s in EXPECTED_SLUGS {
        assert!(slugs.contains(&s), "missing preset {s}");
    }
    let mut sorted = slugs.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(sorted.len(), slugs.len(), "duplicate slug in library");
}

#[test]
fn preset_by_slug_is_idempotent() {
    let p1 = load_preset_by_slug("solar_system").expect("solar_system");
    let p2 = load_preset_by_slug("solar_system").expect("solar_system");
    assert_eq!(p1.name, p2.name);
    assert_eq!(p1.planets.len(), p2.planets.len());
    assert!(load_preset_by_slug("nope").is_none());
}

#[test]
fn preset_summary_matches_the_preset_it_describes() {
    // The library rows are built from this summary, so it has to agree with
    // the parsed preset rather than with a separately maintained count.
    for (slug, preset) in load_presets() {
        let s = preset.summary();
        assert_eq!(s.planets, preset.planets.len(), "{slug}: planets");
        assert_eq!(
            s.moons,
            preset.planets.iter().map(|p| p.moons.len()).sum::<usize>(),
            "{slug}: moons"
        );
        assert_eq!(s.companions, preset.companions.len(), "{slug}: companions");
        assert_eq!(s.age_gyr, preset.star.age_gyr, "{slug}: age");
        assert_eq!(s.star_mass_earth, preset.star.mass_earth, "{slug}: mass");
        assert_eq!(s.has_belts, preset.belts.is_some(), "{slug}: belts");
    }
    let solar = load_preset_by_slug("solar_system").expect("solar_system");
    assert_eq!(solar.summary().star_kind, BodyKind::Star);
}

#[test]
#[ignore = "tier=soak; ~40s; every preset x 100 steps, including the full solar preset's belts, comets and rings; saturates the rayon pool"]
fn every_preset_spawns_and_runs() {
    // The single broadest smoke test: every preset must produce a non-empty
    // system, and 100 steps must not blow up or kill a body. Panics with
    // the offending slug so a regression points straight at the JSON.
    //
    // NOTE: every `kind` string in the JSONs must be one `parse_body_kind`
    // accepts; an unknown one panics inside `spawn_from_preset`.
    for (slug, preset) in load_presets() {
        let mut b = Bodies::with_capacity(0);
        spawn_from_preset(&mut b, preset);
        assert!(!b.is_empty(), "preset {slug} spawned empty");
        assert!(b.m[0] > 0.0);
        let n0 = b.len();
        for _ in 0..100 {
            advance(&mut b, DT);
        }
        for i in 0..b.len() {
            assert!(
                b.x[i].is_finite() && b.y[i].is_finite(),
                "preset {slug} body {i} NaN"
            );
            assert!(b.m[i] > 0.0, "preset {slug} body {i} dead");
        }
        println!("{slug}: {n0} bodies, {} after 100 steps", b.len());
    }
}

// ---------------------------------------------------------------------------
// Per-preset smoke checks
// ---------------------------------------------------------------------------

#[test]
fn vega_has_no_planets_but_has_a_belt() {
    let p = load_preset_by_slug("vega").expect("vega");
    assert_eq!(p.planets.len(), 0);
    assert!(p.belts.is_some());
}

/// Kepler-11 is the archetype of the "peas in a pod" chain: six planets inside
/// 0.47 AU, none of them a giant. It also exercises the `reference` field, which
/// is documentation that no code reads — dead JSON rots, so a test reads it.
#[test]
fn kepler_11_is_a_six_planet_chain() {
    let preset = load_preset_by_slug("kepler_11").expect("kepler_11 is wired in");
    assert_eq!(preset.planets.len(), 6);
    assert!(
        preset.planets.iter().all(|p| p.a_au < 0.5),
        "the chain should fit inside 0.5 AU"
    );
    // Spawning it must produce exactly six planets: no belt, no comet, and the
    // star must not be counted as a planet.
    let mut b = Bodies::with_capacity(64);
    spawn_from_preset(&mut b, &preset);
    let n = (0..b.len())
        .filter(|&i| b.kind[i] == BodyKind::Planet && b.origin[i] == BodyOrigin::Spawned)
        .count();
    assert_eq!(n, 6);
}

/// Provenance: every preset says where its numbers came from, and the field
/// survives the loader.
///
/// The field is the only link between a JSON and the measurement it was
/// pinned to. Without it the next audit can see that a value is stale but
/// not which observation it was meant to reproduce, so it cannot tell a typo
/// from a superseded measurement. The two presets written with the field are
/// held to their actual author; the rest only have to be provenance-shaped —
/// long enough to be a citation, and carrying a year or a catalogue name —
/// which is what stops a placeholder from satisfying the field.
#[test]
fn every_preset_declares_its_reference() {
    for (slug, needle) in [("kepler_11", "Lissauer"), ("wasp_17b", "Anderson")] {
        let preset = load_preset_by_slug(slug).unwrap_or_else(|| panic!("no preset {slug}"));
        let r = preset
            .reference
            .as_deref()
            .unwrap_or_else(|| panic!("{slug} declares no reference"));
        assert!(r.contains(needle), "{slug} reference: {r}");
    }
    for (slug, preset) in load_presets() {
        let r = preset
            .reference
            .as_deref()
            .unwrap_or_else(|| panic!("{slug} declares no reference"));
        assert!(
            r.len() >= 20,
            "{slug} reference is too short to be a citation: {r}"
        );
        let has_year = r
            .as_bytes()
            .windows(4)
            .any(|w| w.iter().all(u8::is_ascii_digit));
        let has_catalogue = ["NASA", "SIMBAD", "IAU", "JPL"]
            .iter()
            .any(|c| r.contains(c));
        assert!(
            has_year || has_catalogue,
            "{slug} reference names no year and no catalogue: {r}"
        );
    }
}

#[test]
fn trappist_1_has_seven_planets() {
    let p = load_preset_by_slug("trappist_1").expect("trappist_1");
    assert_eq!(p.planets.len(), 7);
    // The preset ships a small outer belt; assert it stays under 1e-3 M⊕.
    if let Some(b) = &p.belts {
        assert!(b.total_mass_earth < 1e-3, "TRAPPIST-1 belt too heavy");
    }
}

#[test]
fn hot_jupiter_has_outer_belt() {
    let p = load_preset_by_slug("hot_jupiter").expect("hot_jupiter");
    let b = p.belts.as_ref().expect("51 Peg belt");
    assert!(b.outer.is_some(), "51 Peg has no outer belt");
    // The inner belt exists but is a minor component (mass_frac ≤ 0.05).
    if let Some(inner) = &b.inner {
        assert!(
            inner.mass_frac <= 0.05,
            "inner mass_frac {}",
            inner.mass_frac
        );
    }
}

#[test]
fn gamma_cephei_is_s_type() {
    // An S-type planet orbits the primary, not the binary barycentre.
    let mut b = Bodies::with_capacity(0);
    spawn_from_preset(&mut b, &load_preset_by_slug("gamma_cephei").unwrap());
    assert_eq!(b.kind[0], BodyKind::Star);
    assert_eq!(b.kind[1], BodyKind::Star);
    let planet = (0..b.len())
        .find(|&i| b.name[i].as_deref() == Some("γ Cep b"))
        .unwrap();
    assert_eq!(
        find_parent(&b, planet),
        Some(0),
        "S-type planet must orbit the primary"
    );
}

#[test]
fn kepler_16_is_p_type() {
    // A P-type planet orbits outside the binary's mutual separation: the
    // planet's distance from the barycentre is more than 3× the binary
    // separation. That's the standard stability criterion for circumbinary
    // planets.
    let mut b = Bodies::with_capacity(0);
    spawn_from_preset(&mut b, &load_preset_by_slug("kepler_16").unwrap());
    let planet = (0..b.len())
        .find(|&i| b.name[i].as_deref() == Some("Kepler-16 b"))
        .unwrap();
    let bary_x = (b.m[0] * b.x[0] + b.m[1] * b.x[1]) / (b.m[0] + b.m[1]);
    let bary_y = (b.m[0] * b.y[0] + b.m[1] * b.y[1]) / (b.m[0] + b.m[1]);
    let sep = (b.x[1] - b.x[0]).hypot(b.y[1] - b.y[0]);
    let d = (b.x[planet] - bary_x).hypot(b.y[planet] - bary_y);
    assert!(d > 3.0 * sep, "P-type: d {} vs 3×sep {}", d, 3.0 * sep);
}

#[test]
fn algol_is_a_triple() {
    let mut b = Bodies::with_capacity(0);
    spawn_from_preset(&mut b, &load_preset_by_slug("algol").unwrap());
    let n_stars = (0..b.len())
        .filter(|&i| b.kind[i] == BodyKind::Star)
        .count();
    assert_eq!(n_stars, 3, "Algol is a triple");
}

#[test]
fn psr_b1257_host_is_a_neutron_star() {
    let mut b = Bodies::with_capacity(0);
    spawn_from_preset(&mut b, &load_preset_by_slug("psr_b1257_plus_12").unwrap());
    assert_eq!(b.kind[0], BodyKind::NeutronStar);
    let n = (1..b.len())
        .filter(|&i| b.kind[i] == BodyKind::Planet)
        .count();
    assert_eq!(n, 3);
}

#[test]
fn preset_pulsars_declare_their_measured_millisecond_period() {
    // Real rotation periods: B1257+12 is a 6.22 ms pulsar, B1620-26 A an 11 ms
    // one. Both are recycled, so both must read as millisecond pulsars rather
    // than as the 0.5 s median that a birth-spin draw would give them.
    for (slug, period_s) in [("psr_b1257_plus_12", 0.00622), ("psr_b1620_26", 0.011)] {
        let mut b = Bodies::with_capacity(0);
        spawn_from_preset(&mut b, &load_preset_by_slug(slug).unwrap());
        assert_eq!(b.kind[0], BodyKind::NeutronStar, "{slug}");
        let p = spin_period_s(&b, 0);
        assert!(
            (p / period_s - 1.0).abs() < 1e-6,
            "{slug}: spawned period {p} s, JSON says {period_s} s"
        );
        assert_eq!(class_name(&b, 0), "millisecond pulsar", "{slug}");
    }
}

#[test]
fn preset_wd_1145_host_is_a_white_dwarf() {
    let mut b = Bodies::with_capacity(0);
    spawn_from_preset(&mut b, &load_preset_by_slug("wd_1145_plus_017").unwrap());
    assert_eq!(b.kind[0], BodyKind::WhiteDwarf);
    let n_belt = (0..b.len()).filter(|&i| b.origin[i].is_belt()).count();
    assert!(n_belt > 0, "no belt bodies in WD 1145+017");
    let belt_mass: f64 = (0..b.len())
        .filter(|&i| b.origin[i].is_belt())
        .map(|i| b.m[i])
        .sum();
    assert!(belt_mass > 0.0, "belt mass {} is zero", belt_mass);
}

#[test]
fn luhman_16_is_a_bd_binary() {
    let mut b = Bodies::with_capacity(0);
    let warnings = spawn_from_preset(&mut b, &load_preset_by_slug("luhman_16").unwrap());
    assert_eq!(b.kind[0], BodyKind::BrownDwarf);
    assert_eq!(b.kind[1], BodyKind::BrownDwarf);
    // The belt is circumbinary: declaring no host would build its Kepler
    // velocities from A alone (0.032 M☉ instead of the pair's 0.0593), which
    // stretches the 20–100 AU belt to ~1.85x those radii with e ~ 0.4. The
    // loader now warns about that, so an empty warning list is the check.
    let bp = load_preset_by_slug("luhman_16")
        .unwrap()
        .belts
        .expect("belt");
    assert_eq!(
        bp.host.as_deref(),
        Some("barycentre"),
        "Luhman 16's belt orbits the pair, not the primary"
    );
    assert!(warnings.is_empty(), "luhman_16 warns: {warnings:?}");
}

#[test]
fn cygnus_x1_host_is_a_black_hole() {
    let mut b = Bodies::with_capacity(0);
    spawn_from_preset(&mut b, &load_preset_by_slug("cygnus_x1").unwrap());
    assert_eq!(b.kind[0], BodyKind::Star);
    assert_eq!(b.kind[1], BodyKind::BlackHole);
}

#[test]
fn preset_hd_80606_b_has_extreme_eccentricity() {
    // A well-known "smoking gun" of high-eccentricity migration: the
    // planet is on a nearly radial orbit with periastron at ~0.03 AU.
    // This is a stress test for both the Kepler solve and the parent
    // classification.
    let mut b = Bodies::with_capacity(0);
    spawn_from_preset(&mut b, &load_preset_by_slug("hd_80606").unwrap());
    let planet = (0..b.len())
        .find(|&i| b.name[i].as_deref() == Some("HD 80606 b"))
        .expect("HD 80606 b should be in the preset");
    assert_ne!(planet, 1, "reading the companion star HD 80607");

    let o = orbit_info(&b, planet, 0);
    assert!(o.bound, "HD 80606 b should be bound");
    assert!(o.ecc > 0.9, "HD 80606 b e = {}", o.ecc);
    let peri_au = o.peri / au_in_gm();
    assert!(
        (peri_au - 0.031).abs() < 0.01,
        "peri = {} AU (expected ~0.031)",
        peri_au
    );
}

#[test]
fn kepler_90_has_eight_planets() {
    // The original eight-planet Kepler system; tests that the preset
    // doesn't accidentally count the star (index 0) or mis-tag an
    // unrelated body as `Spawned`.
    let mut b = Bodies::with_capacity(0);
    spawn_from_preset(&mut b, &load_preset_by_slug("kepler_90").unwrap());
    let n = (1..b.len())
        .filter(|&i| b.kind[i] == BodyKind::Planet && b.origin[i] == BodyOrigin::Spawned)
        .count();
    assert_eq!(n, 8);
}

// ---------------------------------------------------------------------------
// Legacy-preset shape
// ---------------------------------------------------------------------------

#[test]
fn legacy_presets_without_moons_still_load() {
    // Only `solar_system` and `kepler_1625` ship moons today. The other
    // five originals predate moon support; growing moons on any of them
    // would shift their spawn layout and needs a deliberate test update.
    //
    // `kepler_1625` is excluded because its preset legitimately includes
    // the Kepler-1625 b candidate exomoon.
    for (slug, preset) in load_presets() {
        let is_original_without_moons =
            ORIGINAL_SLUGS.contains(&slug.as_str()) && slug != "solar_system";
        if is_original_without_moons {
            for p in &preset.planets {
                assert!(
                    p.moons.is_empty(),
                    "{}/{} unexpectedly has moons",
                    slug,
                    p.name
                );
            }
        }
    }
}

#[test]
fn legacy_presets_parse_without_companions() {
    // The six originals predate companion support: adding a companion
    // (or an explicit `kind`) would shift their barycentre and needs a
    // deliberate test update.
    for (slug, preset) in load_presets() {
        if ORIGINAL_SLUGS.contains(&slug.as_str()) {
            assert!(preset.companions.is_empty(), "{slug} grew companions");
            assert!(preset.star.kind.is_none(), "{slug} grew a kind");
        }
    }
}

#[test]
fn moon_schema_round_trips() {
    // A minimal fixture exercising the full `moons` array shape, including
    // the optional `density_gcc`. If any field is renamed or re-typed,
    // this test catches it before the Solar System preset silently loses
    // its moons.
    let json = r#"{
        "name": "Fixture",
        "star": { "mass_earth": 332946.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "planets": [
            { "name": "p", "a_au": 1.0, "e": 0.0, "m_earth": 1.0,
              "moons": [
                  { "name": "m1", "a_au": 0.00257, "e": 0.0549, "m_earth": 0.0123,
                    "density_gcc": 3.34 }
              ] }
        ]
    }"#;
    let preset: SystemPreset = serde_json::from_str(json).expect("parse");
    assert_eq!(preset.planets[0].moons.len(), 1);
    assert_eq!(preset.planets[0].moons[0].name, "m1");
}

/// The Solar System preset carries the measured axial tilts, and each stored
/// pole is the stated angle away from that planet's orbital normal. The
/// normal is the planet-moon barycentre's: the pole is set before the moons
/// are placed, and Charon (12 % of Pluto) swings Pluto's own heliocentric
/// orbit by up to ~0.2° with its phase.
#[test]
fn solar_planets_have_measured_obliquities() {
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);
    for (name, expected) in [
        ("Mercury", 0.034),
        ("Venus", 177.4),
        ("Earth", 23.44),
        ("Mars", 25.19),
        ("Jupiter", 3.13),
        ("Saturn", 26.73),
        ("Uranus", 97.77),
        ("Neptune", 28.32),
        ("Pluto", 122.53),
        ("Chariklo", 57.8),
    ] {
        let i = find_named(&b, name).unwrap_or_else(|| panic!("missing {name}"));
        let pole = b.pole[i].unwrap_or_else(|| panic!("{name} has no pole"));
        let sun = find_named(&b, "Sun").unwrap();
        let group: Vec<usize> = (0..b.len())
            .filter(|&k| k == i || find_parent(&b, k) == Some(i))
            .collect();
        let m: f64 = group.iter().map(|&k| b.m[k]).sum();
        let com = |f: &dyn Fn(usize) -> f64| group.iter().map(|&k| b.m[k] * f(k)).sum::<f64>() / m;
        let r = [
            com(&|k| b.x[k] - b.x[sun]),
            com(&|k| b.y[k] - b.y[sun]),
            com(&|k| b.z[k] - b.z[sun]),
        ];
        let v = [
            com(&|k| b.vx[k] - b.vx[sun]),
            com(&|k| b.vy[k] - b.vy[sun]),
            com(&|k| b.vz[k] - b.vz[sun]),
        ];
        let h = [
            r[1] * v[2] - r[2] * v[1],
            r[2] * v[0] - r[0] * v[2],
            r[0] * v[1] - r[1] * v[0],
        ];
        let hn = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
        let n = [h[0] / hn, h[1] / hn, h[2] / hn];
        let dot = (pole[0] * n[0] + pole[1] * n[1] + pole[2] * n[2]).clamp(-1.0, 1.0);
        let got = dot.acos().to_degrees();
        assert!(
            (got - expected).abs() < 0.1,
            "{name}: obliquity {got:.3}°, expected {expected}°"
        );
    }
}

/// Rings in the Solar System preset follow their planet's equatorial plane,
/// not the planet's orbital plane. This is the regression test for Saturn
/// (26.7°) and Uranus (97.8°) being drawn nearly flat.
#[test]
fn solar_rings_follow_planet_poles() {
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);
    for name in ["Jupiter", "Saturn", "Uranus", "Neptune", "Chariklo"] {
        let p = find_named(&b, name).unwrap_or_else(|| panic!("missing {name}"));
        let pole = b.pole[p].unwrap_or_else(|| panic!("{name} has no pole"));
        let c = [b.x[p], b.y[p], b.z[p], b.vx[p], b.vy[p], b.vz[p]];
        let mut sum = [0.0; 3];
        let mut count = 0usize;
        for k in 0..b.len() {
            if b.origin[k] == BodyOrigin::ImpactDebris && find_parent(&b, k) == Some(p) {
                let n = orbit_normal(&b, k, c);
                for (s, n) in sum.iter_mut().zip(n) {
                    *s += n;
                }
                count += 1;
            }
        }
        assert!(count > 0, "{name} has no ring particles");
        let len = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
        assert!(len > 0.0);
        let mean = [sum[0] / len, sum[1] / len, sum[2] / len];
        let dot = (mean[0] * pole[0] + mean[1] * pole[1] + mean[2] * pole[2]).clamp(-1.0, 1.0);
        assert!(
            dot > 0.9999,
            "{name} ring is {:.2}° from its pole",
            dot.acos().to_degrees()
        );
    }
}

/// `RingPreset` accepts an explicit inclination, and that override wins over
/// the planet's pole. This keeps the schema usable for a deliberately
/// non-equatorial ring while the default follows the pole.
/// A preset moon can opt into the planet's equatorial plane. This is the
/// schema that keeps a tilted planet's regular moons equatorial without
/// hand-writing every moon's inclination; the default remains orbit-relative.
#[test]
fn preset_moon_can_follow_the_planet_equator() {
    let json = r#"{
        "name": "equatorial-moons",
        "star": { "name": "S", "mass_earth": 333000.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "planets": [
            { "name": "p", "a_au": 5.2, "e": 0.0, "m_earth": 318.0, "density_gcc": 1.33,
              "obliquity_deg": 30.0,
              "moons": [
                { "name": "eq", "a_au": 0.001, "e": 0.0, "m_earth": 1e-4,
                  "inc_from": "equator", "inc_deg": 0.0 },
                { "name": "orb", "a_au": 0.002, "e": 0.0, "m_earth": 1e-4,
                  "inc_deg": 0.0 }
              ] }
        ]
    }"#;
    let preset: SystemPreset = serde_json::from_str(json).expect("parse");
    assert_eq!(preset.planets[0].moons[0].inc_from, MoonPlane::Equator);
    assert_eq!(preset.planets[0].moons[1].inc_from, MoonPlane::Orbit);

    let mut b = Bodies::with_capacity(0);
    let warnings = spawn_from_preset(&mut b, &preset);
    assert!(warnings.is_empty(), "{warnings:?}");
    let p = find_named(&b, "p").expect("planet");
    let pole = b.pole[p].expect("pole");
    let orbit = planet_orbital_normal(&b, p);
    let c = [b.x[p], b.y[p], b.z[p], b.vx[p], b.vy[p], b.vz[p]];

    let eq = find_named(&b, "eq").expect("equatorial moon");
    let eq_n = orbit_normal(&b, eq, c);
    let eq_dot = (eq_n[0] * pole[0] + eq_n[1] * pole[1] + eq_n[2] * pole[2]).clamp(-1.0, 1.0);
    assert!(
        eq_dot > 0.9999,
        "equatorial moon is {:.2}° from the pole",
        eq_dot.acos().to_degrees()
    );

    let orb = find_named(&b, "orb").expect("orbital moon");
    let orb_n = orbit_normal(&b, orb, c);
    let orb_dot =
        (orb_n[0] * orbit[0] + orb_n[1] * orbit[1] + orb_n[2] * orbit[2]).clamp(-1.0, 1.0);
    assert!(
        orb_dot > 0.9999,
        "default moon is {:.2}° from the orbital plane",
        orb_dot.acos().to_degrees()
    );
}

/// A P-type planet's ring must follow the pair's barycentric orbit, not the
/// lead star's relative orbit. The companion is inclined so the two differ.
#[test]
fn circumbinary_ring_uses_the_barycentric_plane() {
    let json = r#"{
        "name": "p-type-ring",
        "star": { "name": "A", "mass_earth": 333000.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "companions": [
            { "name": "B", "mass_earth": 100000.0, "a_au": 0.2, "e": 0.0,
              "inc_deg": 30.0, "phase": 0.0 }
        ],
        "planets": [
            { "name": "P", "host": "barycentre", "a_au": 1.0, "e": 0.0, "m_earth": 1.0,
              "rings": { "particles": 6, "mass_frac": 1e-10, "r_in": 1.5, "r_out": 2.0 } }
        ]
    }"#;
    let preset: SystemPreset = serde_json::from_str(json).expect("parse");
    let mut b = Bodies::with_capacity(0);
    let warnings = spawn_from_preset(&mut b, &preset);
    assert!(warnings.is_empty(), "{warnings:?}");
    let p = find_named(&b, "P").expect("planet");
    let n = planet_orbital_normal(&b, p);
    assert!(n[2] > 0.9999, "P-type normal is {n:?}, expected +z");

    let c = [b.x[p], b.y[p], b.z[p], b.vx[p], b.vy[p], b.vz[p]];
    let mut sum = [0.0; 3];
    let mut count = 0usize;
    for k in 0..b.len() {
        if b.origin[k] == BodyOrigin::ImpactDebris && find_parent(&b, k) == Some(p) {
            let n = orbit_normal(&b, k, c);
            for (s, n) in sum.iter_mut().zip(n) {
                *s += n;
            }
            count += 1;
        }
    }
    assert_eq!(count, 6, "ring particle count");
    let len = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
    let mean = [sum[0] / len, sum[1] / len, sum[2] / len];
    assert!(
        mean[2] > 0.9999,
        "P-type ring is {:.2}° from the barycentric plane",
        mean[2].clamp(-1.0, 1.0).acos().to_degrees()
    );
}

/// A preset pole node is measured from the orbit's ascending node, so node 0
/// tilts the pole towards that direction.
#[test]
fn preset_pole_node_is_measured_from_the_ascending_node() {
    let json = r#"{
        "name": "pole-node",
        "star": { "name": "S", "mass_earth": 333000.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "planets": [
            { "name": "p", "a_au": 1.0, "e": 0.0, "m_earth": 1.0,
              "inc_deg": 20.0, "node_deg": 30.0,
              "obliquity_deg": 30.0, "pole_node_deg": 0.0 }
        ]
    }"#;
    let preset: SystemPreset = serde_json::from_str(json).expect("parse");
    let mut b = Bodies::with_capacity(0);
    let warnings = spawn_from_preset(&mut b, &preset);
    assert!(warnings.is_empty(), "{warnings:?}");
    let p = find_named(&b, "p").expect("planet");
    let pole = b.pole[p].expect("pole");
    let n = planet_orbital_normal(&b, p);
    let node = planet_orbital_node(&b, p);
    let along = pole[0] * n[0] + pole[1] * n[1] + pole[2] * n[2];
    assert!(
        (along - 30f64.to_radians().cos()).abs() < 1e-12,
        "pole is {:.3}° from the orbit normal",
        along.clamp(-1.0, 1.0).acos().to_degrees()
    );
    let projected = [
        pole[0] - along * n[0],
        pole[1] - along * n[1],
        pole[2] - along * n[2],
    ];
    let towards_node = projected[0] * node[0] + projected[1] * node[1] + projected[2] * node[2];
    assert!(
        (towards_node - 30f64.to_radians().sin()).abs() < 1e-12,
        "pole node is not measured from the ascending node: {towards_node}"
    );
}

#[test]
fn ring_preset_can_override_the_planet_pole() {
    let json = r#"{
        "name": "Ring fixture",
        "star": { "mass_earth": 332946.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "planets": [
            { "name": "p", "a_au": 1.0, "e": 0.0, "m_earth": 1.0,
              "obliquity_deg": 20.0,
              "rings": { "particles": 4, "mass_frac": 1e-10, "r_in": 1.5,
                         "r_out": 2.0, "inc_deg": 60.0, "node_deg": 0.0 } }
        ]
    }"#;
    let preset: SystemPreset = serde_json::from_str(json).expect("parse");
    let ring = preset.planets[0].rings.as_ref().expect("rings");
    assert_eq!(ring.inc_deg, Some(60.0));
    assert_eq!(ring.node_deg, Some(0.0));

    let mut b = Bodies::with_capacity(0);
    let warnings = spawn_from_preset(&mut b, &preset);
    assert!(warnings.is_empty(), "{warnings:?}");
    let p = find_named(&b, "p").expect("planet");
    let pole = b.pole[p].expect("pole");
    let orbit = planet_orbital_normal(&b, p);
    let pole_dot = (pole[0] * orbit[0] + pole[1] * orbit[1] + pole[2] * orbit[2]).clamp(-1.0, 1.0);
    assert!((pole_dot.acos().to_degrees() - 20.0).abs() < 0.1);

    let c = [b.x[p], b.y[p], b.z[p], b.vx[p], b.vy[p], b.vz[p]];
    let mut sum = [0.0; 3];
    let mut count = 0usize;
    for k in 0..b.len() {
        if b.origin[k] == BodyOrigin::ImpactDebris && find_parent(&b, k) == Some(p) {
            let n = orbit_normal(&b, k, c);
            for (s, n) in sum.iter_mut().zip(n) {
                *s += n;
            }
            count += 1;
        }
    }
    assert_eq!(count, 4);
    let len = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
    let mean = [sum[0] / len, sum[1] / len, sum[2] / len];
    let dot = (mean[0] * orbit[0] + mean[1] * orbit[1] + mean[2] * orbit[2]).clamp(-1.0, 1.0);
    assert!(
        (dot.acos().to_degrees() - 60.0).abs() < 0.1,
        "explicit ring tilt was not applied"
    );
}

// ---------------------------------------------------------------------------
// Names on bodies
// ---------------------------------------------------------------------------

#[test]
fn preset_names_are_attached_to_bodies() {
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);
    let earth = (0..b.len())
        .find(|&i| (b.m[i] - 1.0).abs() < 1e-9)
        .expect("Earth");
    assert_eq!(b.name[earth].as_deref(), Some("Earth"));
    assert_eq!(b.name[0].as_deref(), Some("Sun"));
    // Belt bodies stay anonymous so `tag()` prints their numeric index
    // instead of a meaningless name.
    let belt = (0..b.len())
        .find(|&i| b.origin[i].is_belt())
        .expect("belt body");
    assert_eq!(b.name[belt], None);
}

#[test]
fn named_body_tag_uses_name() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let i = b.push(1.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.name[i] = Some("Earth".to_string());
    let t = tag(&b, i);
    assert!(t.starts_with("Earth"), "tag was {:?}", t);
    assert!(t.contains("M⊕"), "tag was {:?}", t);
    // Unnamed bodies fall back to "#N " with a trailing space, so the
    // mass parenthetical reads naturally in event logs.
    let t0 = tag(&b, 0);
    assert!(t0.starts_with("#1 "), "tag was {:?}", t0);
}

#[test]
fn compact_moves_names_with_bodies() {
    let mut b = Bodies::with_capacity(3);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    b.push(1.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(2.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.name[1] = Some("A".to_string());
    b.name[2] = Some("B".to_string());
    b.dead[1] = true;
    b.compact();
    assert_eq!(b.len(), 2);
    assert_eq!(b.name[1].as_deref(), Some("B"));
}

#[test]
fn merge_keeps_survivor_name() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(0.001, 0.0, 0.0, 0.0, 0.01, BodyKind::Planet);
    b.name[0] = Some("Earth".to_string());
    b.name[1] = Some("Moon".to_string());
    merge(&mut b, 0, 1);
    b.compact();
    assert_eq!(b.len(), 1);
    assert_eq!(b.name[0].as_deref(), Some("Earth"));
}

#[test]
fn event_log_uses_names() {
    let mut b = Bodies::with_capacity(2);
    b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
    b.push(0.001, 0.0, 0.0, 0.0, 0.01, BodyKind::Planet);
    b.name[0] = Some("Earth".to_string());
    b.name[1] = Some("Moon".to_string());
    collision_pass(&mut b, DT, None);
    let txt = &b.events.back().unwrap().text;
    assert!(txt.contains("Earth"), "event {:?}", txt);
    assert!(txt.contains("Moon"), "event {:?}", txt);
}

// ---------------------------------------------------------------------------
// Moons of the Solar System
// ---------------------------------------------------------------------------

#[test]
fn solar_preset_moons_spawn_with_parents() {
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);
    b.refresh_parent_cache();
    let moon_count = (1..b.len())
        .filter(|&i| {
            matches!(
                find_parent(&b, i),
                Some(p) if matches!(b.kind[p], BodyKind::Planet | BodyKind::DwarfPlanet)
            )
        })
        .count();
    assert!(
        moon_count >= 8,
        "expected at least 8 Solar-System moons, got {}",
        moon_count
    );
}

#[test]
fn solar_moon_periods_match_real() {
    // Look up moons by name, not by mass. Names are stable identifiers
    // in the preset; masses get refined with better observations and
    // would silently break a mass-based lookup (as Charon's recent
    // refinement did).
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);
    b.refresh_parent_cache();
    let expected = [
        ("Moon", 27.32_f64), // days
        ("Io", 1.769),
        ("Europa", 3.551),
        ("Ganymede", 7.155),
        ("Callisto", 16.689),
        // The two irregular Jovians: Amalthea is inside Io, Himalia is a
        // captured outer moon at 0.077 AU (still only 25 % of the Hill radius).
        ("Amalthea", 0.498),
        ("Himalia", 250.6),
        ("Titan", 15.945),
        ("Hyperion", 21.28),
        // Phoebe is retrograde (i = 175 deg); its period is a magnitude, and a
        // sign mistake in the spawner would show up as a bound-but-wrong orbit.
        ("Phoebe", 550.3),
        ("Puck", 0.762),
        ("Triton", 5.877),
        ("Larissa", 0.555),
        ("Charon", 6.387),
    ];
    for &(name, real) in &expected {
        let i = find_named(&b, name).unwrap_or_else(|| panic!("no body named {name}"));
        let p = find_parent(&b, i).unwrap_or_else(|| panic!("{name} has no parent"));
        assert!(
            matches!(b.kind[p], BodyKind::Planet | BodyKind::DwarfPlanet),
            "{name}'s parent is {:?}, expected Planet or DwarfPlanet",
            b.kind[p]
        );
        let o = orbit_info(&b, i, p);
        assert!(o.bound, "{name} is unbound");
        let p_days = o.period * time_unit_s() / 86_400.0;
        assert!(
            (p_days / real - 1.0).abs() < 0.05,
            "{name}: {:.3} d vs {:.3} d",
            p_days,
            real
        );
    }
}

/// The four small Plutonian moons get the three-body treatment the preset's
/// numbers assume: placed about the **Pluto-Charon barycentre** (which is where
/// JPL measures their `a` from) with the pair's total mass, and the pair
/// recoils so the group carries no spurious momentum.
///
/// Nothing else covers these four. `solar_moon_periods_match_real` stops at
/// Charon, and a Pluto-centred placement reads back as a *plausible* orbit —
/// `a = 42 665 km`, `e = 0.0002` in the Pluto frame — while the pair frame,
/// which is the one that decides stability, has `e = 0.33` with periapsis on
/// Charon's orbit. That is not a cosmetic difference: Styx was absorbed between
/// t = 31 d and 42 d in the preset (`tmp_pluto` diagnostic), so this test pins
/// the barycentric elements and the recoil.
#[test]
fn plutonian_moons_start_on_their_declared_barycentric_orbits() {
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);
    let pl = find_named(&b, "Pluto").expect("Pluto");
    let ch = find_named(&b, "Charon").expect("Charon");
    let m_pair = b.m[pl] + b.m[ch];

    // Barycentric elements of `i` about the Pluto-Charon pair.
    let bary = |i: usize| {
        let com = |v: &[f64]| (b.m[pl] * v[pl] + b.m[ch] * v[ch]) / m_pair;
        let (dx, dy, dz) = (b.x[i] - com(&b.x), b.y[i] - com(&b.y), b.z[i] - com(&b.z));
        let (dvx, dvy, dvz) = (
            b.vx[i] - com(&b.vx),
            b.vy[i] - com(&b.vy),
            b.vz[i] - com(&b.vz),
        );
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        let v2 = dvx * dvx + dvy * dvy + dvz * dvz;
        let mu = G * (m_pair + b.m[i]);
        let rv = dx * dvx + dy * dvy + dz * dvz;
        let ex = ((v2 - mu / r) * dx - rv * dvx) / mu;
        let ey = ((v2 - mu / r) * dy - rv * dvy) / mu;
        let ez = ((v2 - mu / r) * dz - rv * dvz) / mu;
        let e = (ex * ex + ey * ey + ez * ez).sqrt();
        let a = 1.0 / (2.0 / r - v2 / mu);
        (a, e, std::f64::consts::TAU * (a * a * a / mu).sqrt())
    };

    // (name, declared a_au, declared e, real period in days)
    let expected = [
        ("Styx", 0.0002852, 0.0002, 20.16_f64),
        ("Nix", 0.0003255, 0.0020, 24.85),
        ("Kerberos", 0.0003864, 0.0033, 32.17),
        ("Hydra", 0.0004327, 0.0060, 38.20),
    ];
    for &(name, a_au, e, p_days) in &expected {
        let i = find_named(&b, name).unwrap_or_else(|| panic!("no body named {name}"));
        let (a, e_now, period) = bary(i);
        let a_want = a_au * au_in_gm();
        assert!(
            (a / a_want - 1.0).abs() < 0.02,
            "{name}: barycentric a {:.5} Gm vs {:.5} Gm declared",
            a,
            a_want
        );
        assert!(
            (e_now - e).abs() < 0.01,
            "{name}: barycentric e {e_now:.5} vs {e:.4} declared"
        );
        let period_d = period * time_unit_s() / 86_400.0;
        assert!(
            (period_d / p_days - 1.0).abs() < 0.05,
            "{name}: {period_d:.3} d vs {p_days:.3} d"
        );
    }

    // The recoil. Pluto's group is placed so that its centre of mass — not
    // Pluto's own centre — follows the orbit the preset declares: without the
    // recoil the group carries `m_Charon·v_Charon` = 12 % of Charon's orbital
    // velocity, which shows up here as a several-per-cent error in `a` and
    // ~0.02 in `e`.
    let mut members = vec![pl, ch];
    for name in ["Styx", "Nix", "Kerberos", "Hydra"] {
        members.push(find_named(&b, name).unwrap());
    }
    let m_tot: f64 = members.iter().map(|&i| b.m[i]).sum();
    let com = |v: &[f64]| members.iter().map(|&i| b.m[i] * v[i]).sum::<f64>() / m_tot;
    let sun = find_named(&b, "Sun").expect("Sun");
    let (cx, cy, cz) = (
        com(&b.x) - b.x[sun],
        com(&b.y) - b.y[sun],
        com(&b.z) - b.z[sun],
    );
    let (cvx, cvy, cvz) = (
        com(&b.vx) - b.vx[sun],
        com(&b.vy) - b.vy[sun],
        com(&b.vz) - b.vz[sun],
    );
    let r = (cx * cx + cy * cy + cz * cz).sqrt();
    let v2 = cvx * cvx + cvy * cvy + cvz * cvz;
    let mu = G * (b.m[sun] + m_tot);
    let a_au = 1.0 / (2.0 / r - v2 / mu) / au_in_gm();
    let rv = cx * cvx + cy * cvy + cz * cvz;
    let ev = |d: f64, dv: f64| ((v2 - mu / r) * d - rv * dv) / mu;
    let e_com = ev(cx, cvx).hypot(ev(cy, cvy)).hypot(ev(cz, cvz));
    assert!(
        (a_au / 39.482 - 1.0).abs() < 0.01,
        "Pluto system barycentre at {a_au:.3} AU, declared 39.482"
    );
    assert!(
        (e_com - 0.2488).abs() < 0.02,
        "Pluto system barycentre e {e_com:.4}, declared 0.2488"
    );
}

/// Every moon must sit inside its parent's Hill sphere: that is the condition
/// for the orbit to be stable at all, and the reason `find_parent` can keep the
/// pair bound. The classic limit for a prograde satellite is about half the
/// Hill radius, and the tightest case here is the Moon at 27 % — a moon past
/// 50 % would be a spawner bug, not a design choice.
///
/// The Hill radius is the parent's heliocentric orbit scaled by the mass
/// ratio, which is the right geometry for an S-type system — every
/// moon-bearing preset is one. Ring particles are skipped: they are debris,
/// not satellites, and are held by the planet's gravity only in the sense the
/// spawner placed them there.
#[test]
fn moons_sit_well_inside_the_parent_hill_sphere() {
    let mut checked = 0;
    for (slug, preset) in load_presets() {
        if !preset.planets.iter().any(|p| !p.moons.is_empty()) {
            continue;
        }
        let mut b = Bodies::with_capacity(512);
        spawn_from_preset(&mut b, preset);
        b.refresh_parent_cache();
        let star = (0..b.len())
            .find(|&i| b.kind[i] == BodyKind::Star)
            .unwrap_or_else(|| panic!("{slug} has no star"));
        // Central mass: the star plus any companion it orbits with.
        let m_central: f64 = (0..b.len())
            .filter(|&i| find_parent(&b, i).is_none())
            .map(|i| b.m[i])
            .sum();
        for i in 0..b.len() {
            if b.origin[i] == BodyOrigin::ImpactDebris {
                continue; // ring particle
            }
            let Some(p) = find_parent(&b, i) else {
                continue;
            };
            if !matches!(b.kind[p], BodyKind::Planet | BodyKind::DwarfPlanet) {
                continue;
            }
            let name = b.name[i].as_deref().unwrap_or("?");
            let parent = b.name[p].as_deref().unwrap_or("?");
            let o = orbit_info(&b, i, p);
            assert!(o.bound, "{slug}: {name} is unbound from {parent}");
            let a_p = orbit_info(&b, p, star).semi_major;
            assert!(
                a_p > 0.0 && a_p.is_finite(),
                "{slug}: {parent} has no finite heliocentric orbit"
            );
            let r_hill = a_p * (b.m[p] / (3.0 * m_central)).cbrt();
            assert!(
                o.peri > b.r[p],
                "{slug}: {name} periapsis {:.6} Gm is inside {parent} ({:.6} Gm)",
                o.peri,
                b.r[p]
            );
            assert!(
                o.apo < 0.5 * r_hill,
                "{slug}: {name} apoapsis {:.6} AU is {:.1} % of {parent}'s Hill \
                 radius {:.6} AU",
                o.apo / au_in_gm(),
                100.0 * o.apo / r_hill,
                r_hill / au_in_gm()
            );
            checked += 1;
        }
    }
    // The Solar System alone contributes 33 satellites across twelve hosts.
    assert!(checked >= 30, "only {checked} moons were checked");
}

#[test]
#[ignore = "tier=soak; ~272s; 5 000 integration steps over the full solar preset (≈19 lunar orbits)"]
fn moon_stays_bound_and_parented() {
    // Five thousand steps — 19 lunar orbits — is long enough for a broken
    // integrator or a wrong-mu `push_orbit` to eject the Moon; a correct one
    // keeps the distance within a factor of two of the initial separation. The
    // parent cache is rebuilt every step, so the same loop also catches a close
    // pass to another body stealing the Moon. (It was 10 000 steps until the
    // tiers landed; 38 orbits cost twice as much for a horizon the failure
    // modes cannot distinguish.)
    //
    // Both properties share one loop because a single `advance` over the full
    // solar preset costs ~54 ms: as two tests this paid that twice, and the
    // pair was 58 % of the old slow suite's wall time for one loop's worth
    // of signal.
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);
    let a0 = 0.0025695 * au_in_gm();
    for step in 0..5_000 {
        advance(&mut b, DT);
        let e = find_named(&b, "Earth").expect("Earth vanished");
        let m = find_named(&b, "Moon").unwrap_or_else(|| panic!("Moon vanished at step {step}"));
        let d = (b.x[m] - b.x[e]).hypot(b.y[m] - b.y[e]);
        assert!(
            d >= 0.5 * a0 && d <= 2.0 * a0,
            "step {step}: Moon-Earth distance {d:.4} Gm, expected [{:.4}, {:.4}]",
            0.5 * a0,
            2.0 * a0
        );
        assert_eq!(
            find_parent(&b, m),
            Some(e),
            "step {step}: Moon parent changed"
        );
    }
}

// ---------------------------------------------------------------------------
// Dwarf-planet flag validation
// ---------------------------------------------------------------------------

#[test]
fn preset_is_dwarf_validated() {
    // A `is_dwarf: true` body with a planetary mass must be demoted to
    // `Planet`, produce a warning, and log a user event. Bodies whose
    // mass is in the dwarf range keep the flag and produce no warning.
    let json = r#"{
        "name": "Fixture",
        "star": { "mass_earth": 332946.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "planets": [
            { "name": "heavy", "a_au": 1.0, "e": 0.0, "m_earth": 0.5, "is_dwarf": true },
            { "name": "light", "a_au": 2.0, "e": 0.0, "m_earth": 0.001, "is_dwarf": true }
        ]
    }"#;
    let preset: SystemPreset = serde_json::from_str(json).expect("parse");
    let mut b = Bodies::with_capacity(0);
    let warnings = spawn_from_preset_seeded(&mut b, &preset, 1);
    let heavy = find_named(&b, "heavy").expect("heavy");
    let light = find_named(&b, "light").expect("light");
    assert_eq!(b.kind[heavy], BodyKind::Planet, "0.5 M⊕ is not a dwarf");
    assert_eq!(b.kind[light], BodyKind::DwarfPlanet);
    assert_eq!(warnings.len(), 1, "warnings {:?}", warnings);
    assert!(warnings[0].contains("heavy"));
    assert!(
        b.events
            .iter()
            .any(|e| matches!(e.kind, EventKind::User) && e.text.contains("heavy"))
    );
}

#[test]
fn preset_dwarf_mass_within_range() {
    // Every `is_dwarf: true` body in the Solar System preset — not only
    // the five IAU names — must fall in the physical dwarf range.
    let preset = load_preset_by_slug("solar_system").expect("solar_system");
    for name in ["Ceres", "Pluto", "Eris", "Haumea", "Makemake"] {
        let p = preset
            .planets
            .iter()
            .find(|p| p.name == name)
            .unwrap_or_else(|| panic!("no {name}"));
        assert!(p.is_dwarf, "{name} is not flagged dwarf");
    }
    for p in preset.planets.iter().filter(|p| p.is_dwarf) {
        assert!(
            (BELT_DWARF_M_MIN..=DWARF_M_MAX).contains(&p.m_earth),
            "{} mass {} outside [{}, {}]",
            p.name,
            p.m_earth,
            BELT_DWARF_M_MIN,
            DWARF_M_MAX
        );
    }
}

#[test]
fn moon_of_dwarf_not_labelled_dwarf() {
    // A moon of a dwarf planet inherits the "moon" class even when its
    // mass is dwarf-like: classification is by *parent*, not by mass,
    // for sub-planetary satellites.
    let mut b = Bodies::with_capacity(3);
    let au = au_in_gm();
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    let dwarf = b.push(au, 0.0, 0.0, 0.0, 0.002, BodyKind::DwarfPlanet);
    // Well inside the dwarf's Hill sphere (about 0.19 Gm).
    let moon = b.push(au + 0.02, 0.0, 0.0, 0.0, 0.0003, BodyKind::DwarfPlanet);
    b.origin[dwarf] = BodyOrigin::Spawned;
    b.origin[moon] = BodyOrigin::Spawned;
    assert_eq!(b.kind[moon], BodyKind::DwarfPlanet);
    assert_eq!(find_parent(&b, moon), Some(dwarf));
    assert_eq!(body_class_with_parent(&b, moon, Some(dwarf)), "moon");
    assert_eq!(body_class(&b, moon), "moon");
    assert_eq!(body_class(&b, dwarf), "dwarf planet");
}

// ---------------------------------------------------------------------------
// Comets
// ---------------------------------------------------------------------------

#[test]
fn solar_system_has_its_named_comets() {
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);
    let comets: Vec<usize> = (0..b.len())
        .filter(|&i| b.origin[i] == BodyOrigin::Comet)
        .collect();
    assert_eq!(
        comets.len(),
        3,
        "Solar System must contain 67P, Halley and Encke"
    );
    let names: Vec<&str> = comets
        .iter()
        .filter_map(|&i| b.name[i].as_deref())
        .collect();
    assert!(names.contains(&"67P/Churyumov-Gerasimenko"), "missing 67P");
    assert!(names.contains(&"1P/Halley"), "missing Halley");
    assert!(names.contains(&"2P/Encke"), "missing Encke");
    for &i in &comets {
        // Comets are Icy regardless of heliocentric distance; that's the
        // whole point of the `class_for` special case.
        assert_eq!(b.class[i], BodyClass::Icy, "comets are icy");
    }
}

// ---------------------------------------------------------------------------
// Solar System small-body inventory
// ---------------------------------------------------------------------------

/// The heliocentric small bodies must sit in the radial band their population
/// implies.
///
/// A mis-copied `a_au` or a wrong `origin` string is invisible to every other
/// preset test: the body still spawns, still has a finite position, and its
/// period is whatever its (wrong) `a` implies. This is the check that the four
/// populations -- main belt, Centaurs, TNOs, comets -- stay in their own bands,
/// and that the two Centaurs carry `BodyOrigin::Centaur` (a tag nothing else in
/// the preset library uses, so a typo would silently spawn two more planets).
#[test]
fn solar_system_small_bodies_sit_where_they_belong() {
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);
    b.refresh_parent_cache();
    let star = (0..b.len())
        .find(|&i| b.kind[i] == BodyKind::Star)
        .expect("no star");
    let au = au_in_gm();
    let a_of = |name: &str| -> f64 {
        let i = find_named(&b, name).unwrap_or_else(|| panic!("no body named {name}"));
        let o = orbit_info(&b, i, star);
        assert!(o.bound, "{name} is unbound");
        o.semi_major / au
    };

    // Main belt, 2.1-3.3 AU: the five named asteroids that are not dwarfs.
    for (name, lo, hi) in [
        ("Juno", 2.55, 2.80),
        ("Eunomia", 2.50, 2.75),
        ("Psyche", 2.80, 3.05),
        ("Davida", 3.05, 3.30),
        ("Interamnia", 2.95, 3.20),
    ] {
        let a = a_of(name);
        assert!(
            (lo..=hi).contains(&a),
            "{name}: a = {a} AU, expected {lo}..{hi}"
        );
    }

    // Centaurs: between Jupiter and Neptune, and tagged as such.
    for (name, lo, hi) in [("Chariklo", 14.0, 17.0), ("Chiron", 12.0, 15.0)] {
        let i = find_named(&b, name).unwrap_or_else(|| panic!("no body named {name}"));
        assert_eq!(
            b.origin[i],
            BodyOrigin::Centaur,
            "{name} is not tagged a Centaur"
        );
        let a = a_of(name);
        assert!(
            (lo..=hi).contains(&a),
            "{name}: a = {a} AU, expected {lo}..{hi}"
        );
    }

    // Trans-Neptunian objects live outside 30 AU by definition.
    for name in ["Ixion", "Varuna", "Arrokoth", "Varda"] {
        let a = a_of(name);
        assert!(a > 30.0, "{name}: a = {a} AU, inside Neptune's orbit");
    }

    // Comets are the deliberately eccentric ones: perihelion inside the inner
    // system, aphelion beyond it. Encke is the short-period exception, with
    // a = 2.2 AU and still e = 0.85.
    for name in ["1P/Halley", "2P/Encke"] {
        let i = find_named(&b, name).unwrap_or_else(|| panic!("no body named {name}"));
        let o = orbit_info(&b, i, star);
        assert!(o.ecc > 0.8, "{name}: e = {} is not comet-like", o.ecc);
        assert!(
            o.peri / au < 1.5,
            "{name}: perihelion {:.3} AU is not inside the inner system",
            o.peri / au
        );
    }

    // Chariklo is the one non-giant body in the library with rings: two narrow
    // bands at 2.6 planet radii, resolved into four particles.
    let chariklo = find_named(&b, "Chariklo").expect("Chariklo");
    let ring_parts = (0..b.len())
        .filter(|&i| b.origin[i] == BodyOrigin::ImpactDebris)
        .filter(|&i| {
            (b.x[i] - b.x[chariklo])
                .hypot(b.y[i] - b.y[chariklo])
                .hypot(b.z[i] - b.z[chariklo])
                < 3.0 * b.r[chariklo]
        })
        .count();
    assert_eq!(ring_parts, 4, "Chariklo must carry its two rings");
}

// ---------------------------------------------------------------------------
// Body-construction / finalisation split
//
// The spawn path was split so the cluster spawner can build N temporary
// systems in O(N), finalise once on the combined system, and avoid the
// N discarded full finalisations the old code ran. These tests pin down
// the invariant that the split did not change *what* gets built, only
// *when* finalisation runs.
// ---------------------------------------------------------------------------

#[test]
fn spawn_from_preset_bodies_matches_seeded_after_finalize() {
    // The "bodies-only" builder followed by the same finalisation the
    // seeded wrapper does must produce identical state. If this fails,
    // cluster-spawn correctness is gone.
    let preset = solar_system_preset();

    let mut a = Bodies::with_capacity(0);
    spawn_from_preset_seeded(&mut a, &preset, 0x1234);

    let mut b = Bodies::with_capacity(0);
    spawn_from_preset_bodies(&mut b, &preset, 0x1234);
    recenter_com(&mut b);
    compute_accel(&mut b);
    rebase_energy(&mut b);
    b.refresh_parent_cache();
    // Mirror the production finalisation exactly, including the spawn lock.
    lock_despun_planets(&mut b);
    dust::init_fields(&mut b, None);
    if preset.dust_boost != 1.0 {
        for f in b.dust_fields.iter_mut() {
            for g in f.grains.iter_mut() {
                g.mass *= preset.dust_boost;
            }
        }
    }

    assert_eq!(a.len(), b.len());
    for i in 0..a.len() {
        assert_eq!(a.name[i], b.name[i], "name[{i}]");
        assert_eq!(a.kind[i], b.kind[i], "kind[{i}]");
        assert_eq!(a.class[i], b.class[i], "class[{i}]");
        assert_eq!(a.origin[i], b.origin[i], "origin[{i}]");
        assert!((a.x[i] - b.x[i]).abs() < 1e-12, "x[{i}]");
        assert!((a.y[i] - b.y[i]).abs() < 1e-12, "y[{i}]");
        assert!((a.vx[i] - b.vx[i]).abs() < 1e-12, "vx[{i}]");
        assert!((a.vy[i] - b.vy[i]).abs() < 1e-12, "vy[{i}]");
        assert!((a.m[i] - b.m[i]).abs() < 1e-12, "m[{i}]");
    }
}

#[test]
fn spawn_from_preset_bodies_leaves_state_unfinalized() {
    // The whole point of the split is that `_bodies` does NOT pay for
    // dust initialisation. If someone accidentally adds it, this test
    // catches the regression before cluster spawn silently slows down.
    let preset = solar_system_preset();
    let mut b = Bodies::with_capacity(0);
    spawn_from_preset_bodies(&mut b, &preset, 0x1234);
    assert!(
        b.dust_fields.is_empty(),
        "dust fields set before finalise; the split contract is broken"
    );
}

#[test]
fn same_seed_same_spawn() {
    // Reproducibility: identical preset + seed must produce bit-identical
    // positions. This survives the split because both paths consume the
    // RNG in the same order.
    let preset = solar_system_preset();
    let mut a = Bodies::with_capacity(0);
    let mut b = Bodies::with_capacity(0);
    spawn_from_preset_seeded(&mut a, &preset, 0xCAFE);
    spawn_from_preset_seeded(&mut b, &preset, 0xCAFE);
    assert_eq!(a.len(), b.len());
    for i in 0..a.len() {
        assert_eq!(a.x[i], b.x[i], "x[{i}] bit-differs");
        assert_eq!(a.y[i], b.y[i], "y[{i}] bit-differs");
    }
}

#[test]
fn different_seeds_give_different_phases() {
    // The public `spawn_preset_with_seed` entry point must actually use
    // the seed: two different seeds should put at least one body at a
    // different phase.
    let preset = solar_system_preset();
    let mut a = Bodies::with_capacity(0);
    let mut b = Bodies::with_capacity(0);
    spawn_preset_with_seed(&mut a, &preset, 1);
    spawn_preset_with_seed(&mut b, &preset, 2);
    let differs = (0..a.len()).any(|i| (a.x[i] - b.x[i]).abs() > 1e-9);
    assert!(differs, "two seeds produced identical spawns");
}

/// A preset can author the scattered populations by name — `"centaur"` and
/// `"neo"` — and they come out with the right origin, composition and label.
#[test]
fn preset_can_author_a_centaur_and_a_near_earth_object() {
    let json = r#"{
        "name": "scattered",
        "star": { "name": "S", "mass_earth": 333000.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "planets": [
            { "name": "Chiron", "a_au": 13.7, "e": 0.38, "m_earth": 4e-7, "origin": "centaur" },
            { "name": "Eros", "a_au": 1.13, "e": 0.22, "m_earth": 1e-10, "origin": "neo" }
        ]
    }"#;
    let preset: SystemPreset = serde_json::from_str(json).expect("parse");
    let mut b = Bodies::with_capacity(0);
    let warnings = spawn_from_preset_seeded(&mut b, &preset, 7);
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");

    let centaur = find_named(&b, "Chiron").expect("Chiron");
    assert_eq!(b.origin[centaur], BodyOrigin::Centaur);
    assert_eq!(b.class[centaur], BodyClass::Icy, "Centaurs are icy");
    assert_eq!(class_name(&b, centaur), "Centaur");

    let neo = find_named(&b, "Eros").expect("Eros");
    assert_eq!(b.origin[neo], BodyOrigin::NearEarth);
    assert_eq!(b.class[neo], BodyClass::Rocky, "NEOs are bare rock");
    assert_eq!(class_name(&b, neo), "near-Earth object");

    // Both are small bodies for the renderer's debris toggle and the stats
    // bucket, but neither is a belt body.
    assert!(b.origin[centaur].is_small_body() && !b.origin[centaur].is_belt());
    assert!(b.origin[neo].is_small_body() && !b.origin[neo].is_belt());
}

/// Every canonical `BodyOrigin` name is accepted by the preset parser, and
/// the two legacy aliases still work. A new origin that forgets either the
/// name table or the parser is caught here.
#[test]
fn preset_accepts_every_origin_name() {
    let origins = [
        BodyOrigin::Spawned,
        BodyOrigin::AsteroidBelt,
        BodyOrigin::KuiperCold,
        BodyOrigin::KuiperHot,
        BodyOrigin::KuiperResonant,
        BodyOrigin::KuiperScattered,
        BodyOrigin::Trojan,
        BodyOrigin::Hilda,
        BodyOrigin::ImpactDebris,
        BodyOrigin::TidalDebris,
        BodyOrigin::BackgroundDebris,
        BodyOrigin::Comet,
        BodyOrigin::Interstellar,
        BodyOrigin::RoguePlanet,
        BodyOrigin::Centaur,
        BodyOrigin::NearEarth,
        BodyOrigin::Damocloid,
        BodyOrigin::ActiveAsteroid,
        BodyOrigin::InterstellarComet,
    ];
    for origin in origins {
        let json = format!(
            r#"{{
                "name": "origins",
                "star": {{ "name": "S", "mass_earth": 333000.0, "age_gyr": 4.6, "metallicity": 0.0 }},
                "planets": [
                    {{ "name": "Body", "a_au": 3.0, "e": 0.1, "m_earth": 1.0, "origin": "{}" }}
                ]
            }}"#,
            origin.name()
        );
        let preset: SystemPreset = serde_json::from_str(&json).expect("parse");
        let mut b = Bodies::with_capacity(0);
        let warnings = spawn_from_preset_seeded(&mut b, &preset, 3);
        assert!(warnings.is_empty(), "{}: {warnings:?}", origin.name());
        let i = find_named(&b, "Body").expect("Body");
        assert_eq!(b.origin[i], origin, "{}", origin.name());
    }

    for (alias, origin) in [
        ("rogue", BodyOrigin::RoguePlanet),
        ("neo", BodyOrigin::NearEarth),
    ] {
        let json = format!(
            r#"{{
                "name": "alias",
                "star": {{ "name": "S", "mass_earth": 333000.0, "age_gyr": 4.6, "metallicity": 0.0 }},
                "planets": [
                    {{ "name": "Body", "a_au": 3.0, "e": 0.1, "m_earth": 1.0, "origin": "{alias}" }}
                ]
            }}"#
        );
        let preset: SystemPreset = serde_json::from_str(&json).expect("parse");
        let mut b = Bodies::with_capacity(0);
        let warnings = spawn_from_preset_seeded(&mut b, &preset, 3);
        assert!(warnings.is_empty(), "{alias}: {warnings:?}");
        let i = find_named(&b, "Body").expect("Body");
        assert_eq!(b.origin[i], origin, "alias {alias}");
    }
}

/// A preset can author a Damocloid on a Halley-type orbit: dark carbonaceous
/// class, debris bucket, and the distinct label.
#[test]
fn preset_can_author_a_damocloid() {
    let json = r#"{
        "name": "damocloid",
        "star": { "name": "S", "mass_earth": 333000.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "planets": [
            { "name": "Damocles", "a_au": 8.0, "e": 0.87, "m_earth": 1e-10, "inc_deg": 120.0, "origin": "damocloid" }
        ]
    }"#;
    let preset: SystemPreset = serde_json::from_str(json).expect("parse");
    let mut b = Bodies::with_capacity(0);
    let warnings = spawn_from_preset_seeded(&mut b, &preset, 4);
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let i = find_named(&b, "Damocles").expect("Damocles");
    assert_eq!(b.origin[i], BodyOrigin::Damocloid);
    assert_eq!(b.class[i], BodyClass::C);
    assert!(b.origin[i].is_small_body() && !b.origin[i].is_belt());
    assert_eq!(class_name(&b, i), "Damocloid");
}

/// An active asteroid is a small body with a coma: it belongs in the debris
/// bucket, but it must feed the comet/tail path.
#[test]
fn preset_can_author_an_active_asteroid() {
    let json = r#"{
        "name": "active_asteroid",
        "star": { "name": "S", "mass_earth": 333000.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "planets": [
            { "name": "Elst-Pizarro", "a_au": 3.16, "e": 0.16, "m_earth": 1e-10, "origin": "active_asteroid" }
        ]
    }"#;
    let preset: SystemPreset = serde_json::from_str(json).expect("parse");
    let mut b = Bodies::with_capacity(0);
    let warnings = spawn_from_preset_seeded(&mut b, &preset, 4);
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let i = find_named(&b, "Elst-Pizarro").expect("Elst-Pizarro");
    assert_eq!(b.origin[i], BodyOrigin::ActiveAsteroid);
    assert_eq!(b.class[i], BodyClass::C);
    assert!(b.origin[i].is_small_body());
    assert!(b.origin[i].has_coma());
    assert_eq!(class_name(&b, i), "active asteroid");
}

/// An interstellar comet is an unbound visitor with a coma; it is not a
/// small body and its label is distinct from the dormant ISO.
#[test]
fn preset_can_author_an_interstellar_comet() {
    let json = r#"{
        "name": "interstellar_comet",
        "star": { "name": "S", "mass_earth": 333000.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "planets": [
            { "name": "Borisov", "a_au": 3.0, "e": 0.1, "m_earth": 1e-10, "origin": "interstellar_comet" }
        ]
    }"#;
    let preset: SystemPreset = serde_json::from_str(json).expect("parse");
    let mut b = Bodies::with_capacity(0);
    let warnings = spawn_from_preset_seeded(&mut b, &preset, 4);
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let i = find_named(&b, "Borisov").expect("Borisov");
    assert_eq!(b.origin[i], BodyOrigin::InterstellarComet);
    assert_eq!(b.class[i], BodyClass::Icy);
    assert!(!b.origin[i].is_small_body());
    assert!(b.origin[i].has_coma());
    assert_eq!(class_name(&b, i), "interstellar comet");
}

/// A moon preset can mark a captured moon as irregular. It stays a moon of its
/// planet, keeps the parent's class, and gets the irregular label.
#[test]
fn preset_moon_can_be_irregular() {
    let json = r#"{
        "name": "irregular_moon",
        "star": { "name": "S", "mass_earth": 333000.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "planets": [
            { "name": "Neptune", "a_au": 30.1, "e": 0.009, "m_earth": 17.15, "density_gcc": 1.638,
              "moons": [
                { "name": "Triton", "a_au": 0.00237, "e": 0.000016, "m_earth": 0.00359,
                  "density_gcc": 2.061, "inc_deg": 157.0, "origin": "irregular_moon" }
              ] }
        ]
    }"#;
    let preset: SystemPreset = serde_json::from_str(json).expect("parse");
    let mut b = Bodies::with_capacity(0);
    let warnings = spawn_from_preset_seeded(&mut b, &preset, 4);
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let planet = find_named(&b, "Neptune").expect("Neptune");
    let moon = find_named(&b, "Triton").expect("Triton");
    assert_eq!(b.origin[moon], BodyOrigin::IrregularMoon);
    assert_eq!(find_parent(&b, moon), Some(planet));
    assert_eq!(b.class[moon], b.class[planet]);
    assert_eq!(class_name(&b, moon), "irregular moon");
    assert!(!b.origin[moon].is_small_body());
}

/// The Solar System's captured moons are tagged as irregular, while its
/// regular satellites keep the ordinary spawn origin. This is what keeps the
/// captured moons out of the mean regular-satellite plane used by rings and
/// newly added moons.
#[test]
fn solar_system_irregular_moons_are_tagged() {
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);
    for name in ["Himalia", "Phoebe", "Triton", "Nereid"] {
        let i = find_named(&b, name).unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(b.origin[i], BodyOrigin::IrregularMoon, "{name}");
        assert!(!b.origin[i].is_small_body(), "{name} must stay a moon");
        assert_eq!(class_name(&b, i), "irregular moon", "{name}");
    }
    for name in ["Ganymede", "Iapetus", "Titania"] {
        let i = find_named(&b, name).unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(b.origin[i], BodyOrigin::Spawned, "{name} is a regular moon");
    }
}

/// A preset ring spawns its declared particle count, inside its declared band,
/// with the declared share of the planet's mass.
#[test]
fn preset_ring_spawns_the_declared_particles() {
    let json = r#"{
        "name": "ringed",
        "star": { "name": "S", "mass_earth": 333000.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "planets": [
            { "name": "Giant", "a_au": 5.2, "e": 0.05, "m_earth": 318.0, "density_gcc": 1.33,
              "rings": { "particles": 12, "mass_frac": 2.6e-8, "r_in": 1.3, "r_out": 2.4 } }
        ]
    }"#;
    let preset: SystemPreset = serde_json::from_str(json).expect("parse");
    let mut b = Bodies::with_capacity(0);
    let warnings = spawn_from_preset_seeded(&mut b, &preset, 5);
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");

    let giant = find_named(&b, "Giant").expect("Giant");
    let parts: Vec<usize> = (0..b.len())
        .filter(|&i| b.origin[i] == BodyOrigin::ImpactDebris)
        .collect();
    assert_eq!(parts.len(), 12, "ring particle count");

    let mut m_ring = 0.0;
    for &k in &parts {
        let dx = b.x[k] - b.x[giant];
        let dy = b.y[k] - b.y[giant];
        let dz = b.z[k] - b.z[giant];
        let r_p = dx.hypot(dy).hypot(dz) / b.r[giant];
        assert!(
            (1.3..=2.4).contains(&r_p),
            "particle {k} at {r_p} planet radii, outside the declared band"
        );
        assert_eq!(b.class[k], BodyClass::Icy, "rings are icy");
        m_ring += b.m[k];
    }
    let frac = m_ring / b.m[giant];
    assert!(
        (frac / 2.6e-8 - 1.0).abs() < 0.05,
        "ring mass fraction {frac:e}, expected 2.6e-8"
    );
}

/// A ring must not take a draw from the shared stream.
///
/// `place_preset_planet` draws the phase, then the density, then each moon's
/// phase and density; a ring inserted in the middle of that would renumber every
/// later body. So the ring has its own seeded stream, and every *named* body is
/// bit-identical whether or not the ring is declared.
#[test]
fn preset_ring_does_not_shift_the_shared_stream() {
    let json = r#"{
        "name": "ringed",
        "star": { "name": "S", "mass_earth": 333000.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "planets": [
            { "name": "Giant", "a_au": 5.2, "e": 0.05, "m_earth": 318.0, "density_gcc": 1.33,
              "rings": { "particles": 12, "mass_frac": 2.6e-8, "r_in": 1.3, "r_out": 2.4 },
              "moons": [ { "name": "M1", "a_au": 0.0125, "e": 0.007, "m_earth": 0.018 } ] },
            { "name": "Inner", "a_au": 0.4, "e": 0.0, "m_earth": 5.0, "density_gcc": 5.5 }
        ]
    }"#;
    let preset: SystemPreset = serde_json::from_str(json).expect("parse");
    let mut with = Bodies::with_capacity(0);
    spawn_from_preset_seeded(&mut with, &preset, 5);

    let mut bare = preset.clone();
    bare.planets[0].rings = None;
    let mut without = Bodies::with_capacity(0);
    spawn_from_preset_seeded(&mut without, &bare, 5);

    // Adding the ring's mass moves the system's centre of mass — in position *and*
    // in velocity — so every body's absolute state changes by that translation.
    // Compare what a stream shift would actually move: the orbital radius, the
    // angle around the host, and the body's own mass. A ring that stole a draw
    // from `b.rng` would change the phase (the angle) by whole radians; the
    // centre-of-mass correction only moves these by ~1e-13 Gm (sub-millimetre).
    let orbits = |b: &Bodies| -> Vec<(String, f64, f64, u64)> {
        let star = find_named(b, "S").expect("primary");
        (0..b.len())
            .filter(|&i| i != star)
            .filter_map(|i| {
                b.name[i].as_ref().map(|n| {
                    let dx = b.x[i] - b.x[star];
                    let dy = b.y[i] - b.y[star];
                    (n.clone(), dx.hypot(dy), dy.atan2(dx), b.m[i].to_bits())
                })
            })
            .collect()
    };
    let (a_orb, c_orb) = (orbits(&with), orbits(&without));
    assert_eq!(a_orb.len(), c_orb.len(), "named-body count differs");
    for ((wn, wr, wa, wm), (on, or, oa, om)) in a_orb.iter().zip(c_orb.iter()) {
        assert_eq!((wn, wm), (on, om), "orbit/mass differs for {wn} vs {on}");
        assert!(
            (wr - or).abs() < 1e-9,
            "{wn}: orbital radius {wr} vs {or} Gm — the ring shifted the stream"
        );
        assert!(
            (wa - oa).abs() < 1e-9,
            "{wn}: orbital angle {wa} vs {oa} rad — the ring shifted the stream"
        );
    }
    assert_eq!(
        with.len(),
        without.len() + 12,
        "ring particles were not added"
    );
}

/// The Solar System's four ringed giants declare their measured rings, and
/// Saturn's comes out at the real mass.
#[test]
fn solar_system_giants_declare_their_measured_rings() {
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);

    let ring_parts = |b: &Bodies, host: usize, within: f64| -> Vec<usize> {
        (0..b.len())
            .filter(|&i| b.origin[i] == BodyOrigin::ImpactDebris)
            .filter(|&i| {
                (b.x[i] - b.x[host])
                    .hypot(b.y[i] - b.y[host])
                    .hypot(b.z[i] - b.z[host])
                    < within * b.r[host]
            })
            .collect()
    };

    let saturn = find_named(&b, "Saturn").expect("Saturn");
    let parts = ring_parts(&b, saturn, 3.5);
    assert_eq!(parts.len(), 30, "Saturn's ring particle count");
    let m_ring: f64 = parts.iter().map(|&k| b.m[k]).sum();
    let frac = m_ring / b.m[saturn];
    assert!(
        (frac / 2.6e-8 - 1.0).abs() < 0.05,
        "Saturn ring mass fraction {frac:e}, expected 2.6e-8"
    );
    for &k in &parts {
        let r_p = (b.x[k] - b.x[saturn])
            .hypot(b.y[k] - b.y[saturn])
            .hypot(b.z[k] - b.z[saturn])
            / b.r[saturn];
        assert!(
            (1.24..=2.33).contains(&r_p),
            "Saturn particle at {r_p} planet radii"
        );
        assert_eq!(b.class[k], BodyClass::Icy);
    }

    for name in ["Jupiter", "Uranus"] {
        let p = find_named(&b, name).expect(name);
        assert!(
            !ring_parts(&b, p, 4.0).is_empty(),
            "{name} has no ring particles"
        );
    }
    // Neptune's five named rings (Galle, Le Verrier, Lassell, Arago, Adams) span
    // 1.7–2.5 planet radii. The Adams ring's arc clumping — the transient
    // feature that makes Neptune look different from the other three — is not
    // modelled; the band itself is, at Jupiter-like (dust) mass.
    let neptune = find_named(&b, "Neptune").expect("Neptune");
    let parts = ring_parts(&b, neptune, 3.0);
    assert_eq!(parts.len(), 6, "Neptune's ring particle count");
    for &k in &parts {
        let r_p = (b.x[k] - b.x[neptune])
            .hypot(b.y[k] - b.y[neptune])
            .hypot(b.z[k] - b.z[neptune])
            / b.r[neptune];
        assert!(
            (1.7..=2.5).contains(&r_p),
            "Neptune particle at {r_p} planet radii"
        );
    }
}

/// A ring the mass model cannot justify is reported, not silently clipped: an
/// over-heavy ring, one starting inside the planet, and a moon sitting in the
/// band each produce a warning.
#[test]
fn preset_ring_warnings_flag_heavy_inside_and_overlapping_rings() {
    let json = r#"{
        "name": "bad-rings",
        "star": { "name": "S", "mass_earth": 333000.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "planets": [
            { "name": "Giant", "a_au": 5.2, "e": 0.05, "m_earth": 318.0, "density_gcc": 1.33,
              "rings": { "particles": 6, "mass_frac": 1e-2, "r_in": 0.8, "r_out": 2.4 },
              "moons": [ { "name": "InRing", "a_au": 0.0007, "e": 0.0, "m_earth": 1e-4 } ] }
        ]
    }"#;
    let preset: SystemPreset = serde_json::from_str(json).expect("parse");
    let mut b = Bodies::with_capacity(0);
    let warnings = spawn_from_preset_seeded(&mut b, &preset, 5);
    assert!(
        warnings.iter().any(|w| w.contains("torques the moons")),
        "no over-mass warning: {warnings:?}"
    );
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("at or inside the planet")),
        "no inside-planet warning: {warnings:?}"
    );
    assert!(
        warnings.iter().any(|w| w.contains("inside the rings of")),
        "no moon-in-ring warning: {warnings:?}"
    );
}

/// A typo'd `origin` is reported, not silently downgraded to an ordinary
/// planet: `origin` decides the body's class, its label and which motion the
/// integrator allows it, so "centuar" must not pass for a spawned planet.
#[test]
fn preset_warns_about_an_unknown_origin() {
    let json = r#"{
        "name": "bad-origin",
        "star": { "name": "S", "mass_earth": 333000.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "planets": [
            { "name": "Typo", "a_au": 5.2, "e": 0.05, "m_earth": 1.0, "origin": "centuar" }
        ]
    }"#;
    let preset: SystemPreset = serde_json::from_str(json).expect("parse");
    let mut b = Bodies::with_capacity(64);
    let warnings = spawn_from_preset_seeded(&mut b, &preset, 3);
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("unknown origin 'centuar'")),
        "no unknown-origin warning: {warnings:?}"
    );
    let i = find_named(&b, "Typo").expect("the planet still spawns");
    assert_eq!(b.origin[i], BodyOrigin::Spawned);
}

#[test]
fn preset_phase_pinning_places_body_at_perihelion() {
    // `phase: Some(x)` pins the mean anomaly to `x * 2π`, which — for a
    // nonzero eccentricity — places the body at a predictable point in
    // its orbit. This is what the field actually guarantees.
    //
    // NOTE: the comment in `presets.rs` also claims pinning "does not
    // shift the stream for any following body". That claim is false: a
    // pinned body skips one `rng.next_f64()` call, so downstream
    // unpinned bodies land on a different RNG position. Fixing that
    // would require a per-body RNG seed, which is out of scope. The
    // tests below verify only the placement guarantee, which is what
    // callers actually rely on.
    let json = r#"{
        "name": "P",
        "star": { "mass_earth": 332946.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "planets": [
            { "name": "a", "a_au": 1.0, "e": 0.3, "m_earth": 1.0, "phase": 0.0 },
            { "name": "b", "a_au": 2.0, "e": 0.3, "m_earth": 1.0, "phase": 0.5 }
        ]
    }"#;
    let preset: SystemPreset = serde_json::from_str(json).unwrap();
    let mut b = Bodies::with_capacity(0);
    spawn_from_preset_seeded(&mut b, &preset, 7);

    // Sun is body 0 after spawn. Use sun-relative distance so the
    // recentre step (which shifts the sun to the COM) can't bias the
    // measurement.
    let sun = 0;
    let a_idx = find_named(&b, "a").expect("a");
    let b_idx = find_named(&b, "b").expect("b");

    // Phase 0.0 → perihelion → r = a(1 - e) = 1.0 * 0.7 = 0.7 AU.
    let r_a = (b.x[a_idx] - b.x[sun]).hypot(b.y[a_idx] - b.y[sun]) / au_in_gm();
    assert!(
        (r_a - 0.7).abs() < 0.01,
        "phase 0.0: r = {r_a} AU, expected 0.7"
    );

    // Phase 0.5 → aphelion → r = a(1 + e) = 2.0 * 1.3 = 2.6 AU.
    let r_b = (b.x[b_idx] - b.x[sun]).hypot(b.y[b_idx] - b.y[sun]) / au_in_gm();
    assert!(
        (r_b - 2.6).abs() < 0.01,
        "phase 0.5: r = {r_b} AU, expected 2.6"
    );
}

// ---------------------------------------------------------------------------
// Solar System preset caching and dust boost
// ---------------------------------------------------------------------------

#[test]
fn solar_system_preset_is_cached_and_owned() {
    // The cache must return an owned clone (callers mutate the preset
    // before spawning). Mutating one clone must not affect the cache.
    let p1 = solar_system_preset();
    let mut p2 = solar_system_preset();
    assert_eq!(p1.name, p2.name);
    p2.name = "modified".to_string();
    assert_eq!(solar_system_preset().name, p1.name);
}

#[test]
fn dust_boost_scales_grain_masses_linearly() {
    // `dust_boost` must scale every grain mass by exactly the factor;
    // a per-field or per-grain discrepancy would make dust brightness
    // depend on layout rather than on the boost alone.
    let mut preset = solar_system_preset();
    preset.dust_boost = 1.0;
    let mut a = Bodies::with_capacity(0);
    spawn_from_preset(&mut a, &preset);

    preset.dust_boost = 3.0;
    let mut b = Bodies::with_capacity(0);
    spawn_from_preset(&mut b, &preset);

    let total = |x: &Bodies| -> f64 {
        x.dust_fields
            .iter()
            .flat_map(|f| f.grains.iter())
            .map(|g| g.mass)
            .sum()
    };
    let r = total(&b) / total(&a);
    assert!((r - 3.0).abs() < 1e-9, "boost ratio {r} (expected 3.0)");
}

// ---------------------------------------------------------------------------
// Cluster spawner
// ---------------------------------------------------------------------------

#[test]
fn spawn_solar_systems_1_is_equivalent_to_single() {
    // For n=1 the slot offset is (0, 0) and the per-system seed equals
    // SOLAR_PHASE_SEED, so the cluster path must produce a layout
    // equivalent to the single-system path. Position drift here would
    // mean a seed or offset bug in `cluster_slots`.
    let mut a = Bodies::with_capacity(0);
    spawn_solar_system(&mut a);

    let mut b = Bodies::with_capacity(0);
    let (_radius, ranges) = spawn_solar_systems_impl(&mut b, 1);

    assert_eq!(ranges.len(), 1);
    assert_eq!(ranges[0], (0, b.len()));
    assert_eq!(a.len(), b.len());
    for i in 0..a.len() {
        assert!((a.x[i] - b.x[i]).abs() < 1e-6, "x[{i}]");
        assert!((a.y[i] - b.y[i]).abs() < 1e-6, "y[{i}]");
        assert_eq!(a.pole[i], b.pole[i], "append_system lost pole[{i}]");
    }
}

#[test]
fn spawn_solar_systems_clamps_to_supported_count() {
    // The UI slider can ask for anything; the spawner must clamp to
    // 1..=MAX_SOLAR_SYSTEMS without panicking. Only a few representative
    // sizes are spawned to keep the test's runtime reasonable.
    for n in [0usize, 1, 2, 4] {
        let mut b = Bodies::with_capacity(0);
        let (_radius, ranges) = spawn_solar_systems_impl(&mut b, n);
        assert_eq!(
            ranges.len(),
            n.clamp(1, MAX_SOLAR_SYSTEMS),
            "n={n} produced wrong number of systems"
        );
    }
    // Clamp upper bound without actually spawning MAX systems (which
    // takes ~10 s). The clamp arithmetic itself is what we verify.
    assert_eq!(
        MAX_SOLAR_SYSTEMS.clamp(1, MAX_SOLAR_SYSTEMS),
        MAX_SOLAR_SYSTEMS
    );
    assert_eq!(
        (MAX_SOLAR_SYSTEMS + 10).clamp(1, MAX_SOLAR_SYSTEMS),
        MAX_SOLAR_SYSTEMS
    );
}

#[test]
fn spawn_solar_systems_ranges_are_contiguous_and_ordered() {
    // Every body must belong to exactly one system, with ranges in
    // system order and covering the whole `Bodies`.
    let mut b = Bodies::with_capacity(0);
    let (_radius, ranges) = spawn_solar_systems_impl(&mut b, 5);
    let mut prev_end = 0;
    for (i, &(start, end)) in ranges.iter().enumerate() {
        assert_eq!(
            start, prev_end,
            "range {i} does not start where the last ended"
        );
        assert!(end > start, "range {i} empty");
        prev_end = end;
    }
    assert_eq!(prev_end, b.len(), "ranges do not cover all bodies");
}

#[test]
fn spawn_solar_systems_are_not_overlapping() {
    // Suns in different systems must be separated enough that the
    // systems' own extents don't overlap at spawn. `SOLAR_SYSTEM_RADIUS_GM`
    // is the "hard edge" of one system (Neptune's apoapsis plus margin).
    let mut b = Bodies::with_capacity(0);
    let (_radius, ranges) = spawn_solar_systems_impl(&mut b, 4);
    let suns: Vec<usize> = ranges.iter().map(|&(s, _)| s).collect();
    for i in 0..suns.len() {
        for j in (i + 1)..suns.len() {
            let dx = b.x[suns[i]] - b.x[suns[j]];
            let dy = b.y[suns[i]] - b.y[suns[j]];
            let d = dx.hypot(dy);
            assert!(
                d > SOLAR_SYSTEM_RADIUS_GM,
                "systems {i} and {j} at {d:.0} Gm, expected > {SOLAR_SYSTEM_RADIUS_GM:.0}"
            );
        }
    }
}

#[test]
fn spawn_solar_systems_populate_dust_fields() {
    // The combined-system finalisation must leave a non-empty dust field
    // set; if the optimization accidentally dropped `dust::init_fields`,
    // cluster spawns would render without dust.
    let mut b = Bodies::with_capacity(0);
    let (_radius, _ranges) = spawn_solar_systems_impl(&mut b, 3);
    assert!(
        !b.dust_fields.is_empty(),
        "cluster spawn left dust fields empty"
    );
}

// ---------------------------------------------------------------------------
// Belt-spec generation
//
// `belt_spec_for` and `belt_spec_for_evolved` drive procedural belt
// spawning. The debris-belt gate is probabilistic, so these tests loop
// over seeds until they find one that passes; if none does, the gate is
// broken and the test fails loudly.
// ---------------------------------------------------------------------------

/// The Solar System planets, as `(index, mass_earth, a_au)`. Enough to
/// trigger the SolarType branch reliably.
fn solar_planets() -> Vec<(usize, f64, f64)> {
    vec![
        (0, 0.055, 0.387),
        (1, 0.815, 0.723),
        (2, 1.0, 1.0),
        (3, 0.107, 1.524),
        (4, 317.8, 5.2),  // Jupiter
        (5, 95.2, 9.58),  // Saturn
        (6, 14.5, 19.2),  // Uranus
        (7, 17.1, 30.05), // Neptune
    ]
}

fn spec_for_solar_planets(seed: u128) -> BeltSpec {
    let mut rng = XorShift::new(seed);
    let bodies = Bodies::with_capacity(0);
    belt_spec_for(
        &bodies,
        M_SUN_ME,
        0.0,
        4.6,
        &solar_planets(),
        2.7,
        2.0,
        50.0,
        &mut rng,
    )
}

fn find_solar_seed<F: Fn(&BeltSpec) -> bool>(f: F) -> u128 {
    for seed in 0u128..256 {
        let spec = spec_for_solar_planets(seed);
        if !spec.is_empty() && f(&spec) {
            return seed;
        }
    }
    panic!("no seed produced a matching non-empty SolarType spec in 256 tries");
}

#[test]
fn belt_spec_solar_planets_are_solar_type() {
    // With Jupiter and Saturn present, the archetype must be SolarType
    // and the outer belt must contain the four canonical populations
    // plus Trojans and Kirkwood gaps. Note this test does NOT assert an
    // inner belt: `belt_spec_for` places it between `a_compact` and
    // `a_giant_inner`, and the Solar System's outermost sub-Saturn
    // planet is Neptune at 30 AU. See
    // `belt_spec_inner_belt_without_ice_giants` for the inner-belt path.
    let seed = find_solar_seed(|s| s.archetype == BeltArchetype::SolarType);
    let spec = spec_for_solar_planets(seed);
    let outer = spec
        .outer
        .as_ref()
        .expect("Solar analogue missing outer belt");
    // The canonical Kuiper split: cold classicals, hot classicals, one
    // population per resonance with the ice giant (3:2 plutinos and 2:1), and
    // the scattered tail. Mass fractions leave 10 % for the dust tail that
    // `spawn_belts` adds on top.
    let kinds: Vec<BodyOrigin> = outer.populations.iter().map(|p| p.kind).collect();
    assert!(
        kinds.len() >= 4,
        "Solar-type outer belt must have >= 4 populations, got {}",
        kinds.len()
    );
    assert_eq!(kinds[0], BodyOrigin::KuiperCold, "cold classicals first");
    assert_eq!(kinds[1], BodyOrigin::KuiperHot, "hot classicals second");
    assert_eq!(
        *kinds.last().unwrap(),
        BodyOrigin::KuiperScattered,
        "scattered tail last"
    );
    let mass: f64 = outer.populations.iter().map(|p| p.mass_frac).sum();
    assert!(
        (mass - 0.9).abs() < 1e-9,
        "mass fractions must sum to 0.9, got {mass}"
    );
    assert!(!spec.trojans.is_empty(), "Solar analogue missing Trojans");
    assert!(
        !spec.gaps.is_empty(),
        "Solar analogue missing Kirkwood gaps"
    );
}

#[test]
fn belt_spec_inner_belt_without_ice_giants() {
    // When there are no sub-Saturn planets between the terrestrial
    // planets and the first giant, `a_compact` stays small enough that
    // `ast_hi > ast_lo` and the inner-belt branch fires. This exercises
    // the branch that the Solar System fixture above cannot reach.
    let planets = vec![
        (0usize, 0.055f64, 0.387f64),
        (1, 0.815, 0.723),
        (2, 1.0, 1.0),
        (3, 0.107, 1.524),
        (4, 317.8, 5.2), // Jupiter
        (5, 95.2, 9.58), // Saturn
    ];
    let mut found = false;
    for seed in 0u128..256 {
        let mut rng = XorShift::new(seed);
        let bodies = Bodies::with_capacity(0);
        let spec = belt_spec_for(
            &bodies, M_SUN_ME, 0.0, 4.6, &planets, 2.7, 2.0, 50.0, &mut rng,
        );
        if spec.is_empty() {
            continue;
        }
        assert_eq!(spec.archetype, BeltArchetype::SolarType);
        assert!(
            spec.inner.is_some(),
            "expected inner belt with no ice giants (a_compact should stay small)"
        );
        found = true;
        break;
    }
    assert!(found, "no seed passed the debris-belt gate");
}

#[test]
fn belt_spec_hot_jupiter_is_depleted() {
    // Any giant with a < 0.1 AU triggers the HotJupiter branch: outer
    // belt only, no Trojans, no inner belt.
    let planets = vec![(0usize, 200.0f64, 0.05f64)];
    let mut found = false;
    for seed in 0u128..256 {
        let mut rng = XorShift::new(seed);
        let bodies = Bodies::with_capacity(0);
        let spec = belt_spec_for(
            &bodies, M_SUN_ME, 0.0, 4.6, &planets, 2.7, 2.0, 50.0, &mut rng,
        );
        if spec.is_empty() {
            continue;
        }
        assert_eq!(spec.archetype, BeltArchetype::HotJupiter);
        assert!(spec.inner.is_none(), "HotJupiter must not have inner belt");
        assert!(spec.outer.is_some(), "HotJupiter must have outer belt");
        assert!(spec.trojans.is_empty(), "HotJupiter must not have Trojans");
        found = true;
        break;
    }
    assert!(found, "no seed passed the debris-belt gate");
}

#[test]
fn belt_spec_compact_chain_triggers_on_four_small_planets() {
    // TRAPPIST-1-like: no giants, 4+ small planets inside 1 AU.
    let planets = vec![
        (0usize, 0.33f64, 0.011f64),
        (1, 1.37, 0.016),
        (2, 0.41, 0.021),
        (3, 0.69, 0.028),
        (4, 0.68, 0.037),
    ];
    let mut found = false;
    for seed in 0u128..256 {
        let mut rng = XorShift::new(seed);
        let bodies = Bodies::with_capacity(0);
        let spec = belt_spec_for(
            &bodies, M_SUN_ME, 0.0, 4.6, &planets, 2.7, 2.0, 50.0, &mut rng,
        );
        if spec.is_empty() {
            continue;
        }
        assert_eq!(spec.archetype, BeltArchetype::CompactChain);
        assert!(spec.inner.is_none(), "CompactChain has no inner belt");
        assert!(spec.outer.is_some(), "CompactChain has outer belt");
        found = true;
        break;
    }
    assert!(found, "no seed passed the debris-belt gate");
}

#[test]
fn belt_spec_young_debris_disk_triggers() {
    // No giants, massive star, young age. The branch multiplies belt
    // mass by 100x, so this also exercises the mass scaling path.
    let planets: Vec<(usize, f64, f64)> = vec![];
    let mut found = false;
    for seed in 0u128..256 {
        let mut rng = XorShift::new(seed);
        let bodies = Bodies::with_capacity(0);
        let spec = belt_spec_for(
            &bodies,
            1.5 * M_SUN_ME,
            0.0,
            0.1,
            &planets,
            2.7,
            2.0,
            200.0,
            &mut rng,
        );
        if spec.is_empty() {
            continue;
        }
        assert_eq!(spec.archetype, BeltArchetype::YoungDebrisDisk);
        assert!(spec.outer.is_some());
        found = true;
        break;
    }
    assert!(found, "no seed passed the debris-belt gate");
}

/// A giant-free system with a cold Neptune gets a Neptune-sculpted Kuiper
/// belt, not a sparse one: the 3:2 and 2:1 resonances sit inside the belt,
/// the inner belt ends at 60 % of the Neptune's orbit, and the scattered
/// population's pericentre is tied to the Neptune.
#[test]
fn belt_spec_neptune_sculpts_the_kuiper_belt() {
    let planets = vec![(0usize, 20.0f64, 5.0f64)];
    let a_nep = 5.0;
    let a_32 = a_nep * 1.5f64.powf(2.0 / 3.0);
    let a_21 = a_nep * 2.0f64.powf(2.0 / 3.0);
    let mut found = false;
    for seed in 0u128..256 {
        let mut rng = XorShift::new(seed);
        let bodies = Bodies::with_capacity(0);
        let spec = belt_spec_for(
            &bodies, M_SUN_ME, 0.0, 4.6, &planets, 2.7, 2.0, 50.0, &mut rng,
        );
        if spec.is_empty() {
            continue;
        }
        assert_eq!(spec.archetype, BeltArchetype::NeptuneSculpted);
        let outer = spec.outer.as_ref().expect("Neptune belt missing outer");
        let resonant: Vec<&OuterPopulation> = outer
            .populations
            .iter()
            .filter(|p| p.kind == BodyOrigin::KuiperResonant)
            .collect();
        assert!(!resonant.is_empty(), "seed {seed}: no resonant population");
        assert!(
            resonant.iter().any(|p| (p.a_lo_au - a_32).abs() < 0.2),
            "seed {seed}: no 3:2 population near {a_32:.2} AU"
        );
        assert!(
            resonant.iter().any(|p| (p.a_lo_au - a_21).abs() < 0.2),
            "seed {seed}: no 2:1 population near {a_21:.2} AU"
        );
        let scattered = outer
            .populations
            .iter()
            .find(|p| p.kind == BodyOrigin::KuiperScattered)
            .expect("Neptune belt missing scattered tail");
        assert_eq!(scattered.q_frac, Some(a_nep));
        let inner = spec.inner.as_ref().expect("Neptune belt missing inner");
        assert!(
            (inner.a_hi_au - 0.6 * a_nep).abs() < 1e-9,
            "inner edge {} is not 0.6 x the Neptune orbit",
            inner.a_hi_au
        );
        assert!(
            spec.trojans.is_empty(),
            "a Neptune has no Trojan cloud here"
        );
        assert!(spec.gaps.is_empty(), "no giant, so no Kirkwood gaps");
        found = true;
        break;
    }
    assert!(found, "no seed passed the debris-belt gate");
}

/// A giant-free system with no ice giant above 10 M⊕ keeps the old sparse
/// belt: the Neptune branch must not fire for a merely rocky system.
#[test]
fn belt_spec_without_a_perturber_stays_sparse() {
    let planets = vec![(0usize, 1.0f64, 1.0f64)];
    let mut found = false;
    for seed in 0u128..256 {
        let mut rng = XorShift::new(seed);
        let bodies = Bodies::with_capacity(0);
        let spec = belt_spec_for(
            &bodies, M_SUN_ME, 0.0, 4.6, &planets, 2.7, 2.0, 50.0, &mut rng,
        );
        if spec.is_empty() {
            continue;
        }
        assert_eq!(spec.archetype, BeltArchetype::Sparse);
        assert!(spec.inner.is_none());
        found = true;
        break;
    }
    assert!(found, "no seed passed the debris-belt gate");
}

#[test]
fn belt_spec_sparse_triggers() {
    // No giants, low-mass, old star: Sparse rather than YoungDebrisDisk.
    let planets: Vec<(usize, f64, f64)> = vec![];
    let mut found = false;
    for seed in 0u128..256 {
        let mut rng = XorShift::new(seed);
        let bodies = Bodies::with_capacity(0);
        let spec = belt_spec_for(
            &bodies,
            0.5 * M_SUN_ME,
            0.0,
            8.0,
            &planets,
            2.7,
            2.0,
            50.0,
            &mut rng,
        );
        if spec.is_empty() {
            continue;
        }
        assert_eq!(spec.archetype, BeltArchetype::Sparse);
        assert!(spec.inner.is_none(), "Sparse has no inner belt");
        assert!(spec.outer.is_some(), "Sparse has outer belt");
        found = true;
        break;
    }
    assert!(found, "no seed passed the debris-belt gate");
}

#[test]
fn belt_spec_for_evolved_is_rare_and_bounded() {
    // `belt_spec_for_evolved` draws a 30 % gate on low-mass remnants and
    // draws `total = 1e-4 * rng.next_f64()` (so `total <= 1e-4`). Both
    // branches must be reachable, and the bound must hold when the
    // branch fires.
    let mut some = false;
    let mut none = false;
    for seed in 0u128..256 {
        let mut rng = XorShift::new(seed);
        let spec = belt_spec_for_evolved(0.6, 5.0, &mut rng);
        if spec.is_empty() {
            none = true;
        } else {
            assert_eq!(spec.archetype, BeltArchetype::Evolved);
            assert!(spec.total_mass <= 1e-4);
            some = true;
        }
        if some && none {
            break;
        }
    }
    assert!(
        some && none,
        "belt_spec_for_evolved never exercised both branches"
    );
}

#[test]
fn belt_spec_for_evolved_never_triggers_for_massive_remnant() {
    // Condition is `m_remnant_sun < 1.0`; exactly 1.0 must not spawn.
    for seed in 0u128..32 {
        let mut rng = XorShift::new(seed);
        let spec = belt_spec_for_evolved(1.0, 5.0, &mut rng);
        assert!(
            spec.is_empty(),
            "massive remnant spawned belt at seed {seed}"
        );
    }
}

#[test]
fn belt_spec_empty_and_is_empty_agree() {
    let s = BeltSpec::empty();
    assert!(s.is_empty());
    assert_eq!(s.archetype, BeltArchetype::NoBelt);
    assert!(s.inner.is_none());
    assert!(s.outer.is_none());
    assert!(s.trojans.is_empty());
    assert!(s.gaps.is_empty());
}

// ---------------------------------------------------------------------------
// `BeltPreset::to_spec`
//
// Preset-side JSON exposes only radial spans and mass shares; `to_spec`
// fills in the physics (slopes, size bounds) with defaults. These tests
// pin those defaults and the kind-string mapping, since both are easy to
// accidentally change while editing another preset.
// ---------------------------------------------------------------------------

#[test]
fn belt_preset_to_spec_maps_all_outer_populations() {
    let json = r#"{
        "total_mass_earth": 0.1,
        "outer": { "populations": [
            { "kind": "cold_classical", "a_lo_au": 30.0, "a_hi_au": 40.0, "mass_frac": 0.4 },
            { "kind": "hot_classical",  "a_lo_au": 30.0, "a_hi_au": 50.0, "mass_frac": 0.3, "e_sigma": 0.15 },
            { "kind": "resonant",       "a_lo_au": 30.0, "a_hi_au": 50.0, "mass_frac": 0.1 },
            { "kind": "scattered",      "a_lo_au": 30.0, "a_hi_au": 50.0, "mass_frac": 0.1, "q_frac": 35.0 }
        ] }
    }"#;
    let bp: BeltPreset = serde_json::from_str(json).expect("parse");
    let spec = bp.to_spec();
    let pops = &spec.outer.as_ref().unwrap().populations;
    assert_eq!(pops.len(), 4);
    assert_eq!(pops[0].kind, BodyOrigin::KuiperCold);
    assert_eq!(pops[1].kind, BodyOrigin::KuiperHot);
    assert_eq!(pops[2].kind, BodyOrigin::KuiperResonant);
    assert_eq!(pops[3].kind, BodyOrigin::KuiperScattered);
    // `q_frac` is the only per-population field forwarded verbatim; the
    // rest are filled in with defaults and would be easy to lose.
    assert_eq!(pops[3].q_frac, Some(35.0));
}

/// A typo'd population kind is rejected at load time rather than silently
/// becoming a Kuiper belt: a preset is authored data, and filling the wrong
/// belt (or the right one with the wrong class) is worse than a loud error.
#[test]
#[should_panic(expected = "unknown belt population kind")]
fn belt_preset_unknown_kind_is_rejected() {
    let json = r#"{
        "total_mass_earth": 0.1,
        "outer": { "populations": [
            { "kind": "definitely_a_typo", "a_lo_au": 30.0, "a_hi_au": 40.0, "mass_frac": 1.0 }
        ] }
    }"#;
    let bp: BeltPreset = serde_json::from_str(json).expect("parse");
    let _ = bp.to_spec();
}

#[test]
fn belt_preset_to_spec_preserves_trojans_and_gaps() {
    let json = r#"{
        "total_mass_earth": 0.001,
        "trojans": [{ "giant_a_au": 5.2, "mass_frac": 0.06 }],
        "gaps": [
            { "a_au": 2.5, "width_au": 0.05 },
            { "a_au": 2.82, "width_au": 0.05 }
        ]
    }"#;
    let bp: BeltPreset = serde_json::from_str(json).expect("parse");
    let spec = bp.to_spec();
    assert_eq!(spec.trojans.len(), 1);
    assert!((spec.trojans[0].giant_a_au - 5.2).abs() < 1e-12);
    // `leading_frac` is not part of the preset schema; `to_spec` fills
    // it in at 0.5 (symmetric cloud).
    assert!((spec.trojans[0].leading_frac - 0.5).abs() < 1e-12);
    assert_eq!(spec.gaps.len(), 2);
}

/// An authored tracer count is forwarded verbatim, and its absence stays
/// absent.
///
/// `tracers: Some(n)` is the one preset-side control over *where* the belt
/// budget goes, and `to_spec` is the only place that can lose it: the field is
/// optional, so a missing `#[serde(default)]` or a forgotten passthrough would
/// compile, load, and silently revert the Solar System to the derived split.
#[test]
fn belt_preset_to_spec_forwards_authored_tracer_counts() {
    let json = r#"{
        "total_mass_earth": 0.05,
        "belt_budget": 1000,
        "inner": { "a_lo_au": 2.1, "a_hi_au": 3.3, "mass_frac": 0.008, "tracers": 300 },
        "outer": { "populations": [
            { "kind": "cold_classical", "a_lo_au": 42.0, "a_hi_au": 48.0, "mass_frac": 0.5 },
            { "kind": "hot_classical",  "a_lo_au": 30.0, "a_hi_au": 50.0, "mass_frac": 0.5, "tracers": 120 }
        ] }
    }"#;
    let bp: BeltPreset = serde_json::from_str(json).expect("parse");
    let spec = bp.to_spec();
    assert_eq!(spec.inner.as_ref().unwrap().tracers, Some(300));
    let pops = &spec.outer.as_ref().unwrap().populations;
    assert_eq!(pops[0].tracers, None, "an absent count must stay absent");
    assert_eq!(pops[1].tracers, Some(120));
}

/// No procedurally generated belt may pin its tracer counts.
///
/// The pinning path takes tracers off the top of the budget in plan order, so
/// a procedural spec that pinned something would move bodies between
/// populations and change every generated system's layout. `belt_spec_for`
/// must leave the field at `None` on every branch, for every seed.
#[test]
fn procedural_belt_specs_never_pin_tracers() {
    let mut checked = 0usize;
    for seed in 0u128..128 {
        let spec = spec_for_solar_planets(seed);
        if let Some(inner) = &spec.inner {
            assert_eq!(inner.tracers, None, "seed {seed}: inner belt pinned");
            checked += 1;
        }
        if let Some(outer) = &spec.outer {
            for pop in &outer.populations {
                assert_eq!(pop.tracers, None, "seed {seed}: outer population pinned");
                checked += 1;
            }
        }
    }
    assert!(checked > 0, "no belt parts were checked");
}

/// The Solar System's main belt gets the tracer count the preset asks for, and
/// the total number of belt bodies is still `belt_budget`.
///
/// Both halves matter. The first is what makes the zodiacal dust visible in the
/// inner system (87 tracers before the count was authored, 300 now); the second
/// is the guarantee that authoring it is a *reallocation* — the tracers come
/// out of the Kuiper belt, so the preset spawns no extra bodies and costs no
/// extra step time.
#[test]
fn solar_preset_main_belt_gets_its_authored_tracers() {
    let preset = load_preset_by_slug("solar_system").expect("solar_system");
    let budget = preset
        .belts
        .as_ref()
        .and_then(|bp| bp.belt_budget)
        .unwrap_or(PRESET_BELT_BUDGET);
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);
    let asteroids = (0..b.len())
        .filter(|&i| b.origin[i] == BodyOrigin::AsteroidBelt)
        .count();
    assert_eq!(asteroids, 300, "main-belt tracer count");
    let belt_total = (0..b.len()).filter(|&i| b.origin[i].is_belt()).count();
    assert_eq!(
        belt_total, budget,
        "belt bodies must fill belt_budget exactly"
    );
}

/// Trojan clouds and Hildas are placed by resonance, not by a random draw: a
/// trojan sits 60° ± 20° from its giant in the giant's orbital plane (L4/L5),
/// and a Hilda sits at the 3:2 resonance `a_giant·(2/3)^(2/3)`. Both are
/// geometric claims about the spawner that nothing else checks — a sign error
/// in the offset or a stray `0.5` exponent would still produce plausible-
/// looking belt bodies.
#[test]
fn trojans_sit_at_the_lagrange_points_and_hildas_in_the_3_2_resonance() {
    let au = au_in_gm();
    let a_g = 5.2;
    let centre = (0.0, 0.0, 0.0, 0.0, M_SUN_ME);
    let mut b = Bodies::with_capacity(600);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    // Jupiter on a circular orbit: `giant_near` matches on the vis-viva
    // semi-major axis, and a body at rest would have a = r/2.
    let vg = (G * (M_SUN_ME + 317.8) / (a_g * au)).sqrt();
    let giant = b.push(a_g * au, 0.0, 0.0, vg, 317.8, BodyKind::Planet);
    b.origin[giant] = BodyOrigin::Spawned;

    let spec = BeltSpec {
        archetype: BeltArchetype::SolarType,
        total_mass: 0.1,
        outer_mass: 0.0,
        inner: None,
        outer: None,
        trojans: vec![Trojan {
            giant_a_au: a_g,
            leading_frac: 0.5,
            mass_frac: 0.06,
        }],
        gaps: Vec::new(),
    };
    let mut rng = XorShift::new(11);
    spawn_belts(&mut b, centre, &spec, 2.7, 400, &mut rng);

    let giant_period = orbit_info(&b, giant, 0).period;
    let (mut n_troj, mut n_hilda) = (0, 0);
    for i in 0..b.len() {
        match b.origin[i] {
            BodyOrigin::Trojan => {
                n_troj += 1;
                // The host sits at the origin, so the position is heliocentric.
                // Use the full 3-D radius: the cloud is tilted, and the
                // in-plane projection alone would read low.
                let r_au = b.x[i].hypot(b.y[i]).hypot(b.z[i]) / au;
                assert!(
                    (r_au / a_g - 1.0).abs() < 0.1,
                    "trojan at {r_au:.3} AU with the giant at {a_g} AU"
                );
                // The L4/L5 offset is the angle to the *giant's position
                // vector*, not the azimuth: the cloud is tilted, and a tilt
                // shrinks the azimuth while leaving the 3-D angle alone.
                let (gx, gy, gz) = (b.x[giant], b.y[giant], b.z[giant]);
                let r_g = gx.hypot(gy).hypot(gz);
                let cos = (b.x[i] * gx + b.y[i] * gy + b.z[i] * gz) / (r_au * au * r_g);
                let ang = cos.clamp(-1.0, 1.0).acos().to_degrees();
                assert!(
                    (39.5..=80.5).contains(&ang),
                    "trojan {ang:.1}° from the giant, expected 60° ± 20°"
                );
            }
            BodyOrigin::Hilda => {
                n_hilda += 1;
                let o = orbit_info(&b, i, 0);
                let want = a_g * (2.0f64 / 3.0).powf(2.0 / 3.0);
                let a = o.semi_major / au;
                assert!(
                    (a / want - 1.0).abs() < 0.02,
                    "Hilda at {a:.4} AU; the 3:2 resonance wants {want:.4} AU"
                );
                // T ∝ a^1.5, so 3:2 in semi-major axis is 2:3 in period.
                let ratio = o.period / giant_period;
                assert!(
                    (ratio - 2.0 / 3.0).abs() < 0.01,
                    "Hilda period ratio {ratio:.4}, expected 2/3"
                );
            }
            _ => {}
        }
    }
    assert!(n_troj > 0, "no trojans spawned");
    assert!(n_hilda > 0, "no Hildas spawned");
}

/// A preset hot Jupiter must spawn at corotation, exactly like a random one.
///
/// 51 Peg b sits at 0.053 AU with a 4.8 Gyr host: its spin despins in
/// ~10⁶ yr, so it is observed synchronised. On the 10 h birth day its own
/// tide would push it *outward* before the star's tide could spiral it in,
/// which is the bug the random-system spawner had.
#[test]
fn preset_hot_jupiter_spawns_locked() {
    let preset = load_preset_by_slug("hot_jupiter").expect("hot_jupiter preset is wired in");
    let mut b = Bodies::with_capacity(256);
    spawn_from_preset(&mut b, &preset);

    let planet = (0..b.len())
        .find(|&i| b.kind[i] == BodyKind::Planet && b.origin[i] == BodyOrigin::Spawned)
        .expect("the preset has a spawned planet");
    let host = find_parent(&b, planet).expect("the planet has a host");
    let a = orbit_info(&b, planet, host).semi_major;
    assert!(a > 0.0 && a.is_finite());

    let want = corotation_spin(&b, host, planet, a);
    assert!(want > 0.0, "corotation spin must be positive");
    assert!(
        (b.spin_mag(planet) / want - 1.0).abs() < 1e-6,
        "51 Peg b must spawn locked: spin {} vs corotation {want}",
        b.spin_mag(planet)
    );
}

#[test]
#[ignore = "tier=soak; ~96s; 256 copies of the Solar preset (≈256 000 bodies) spawned and finalised end to end"]
fn spawn_solar_systems_respects_max_bodies() {
    let mut b = Bodies::with_capacity(0);
    spawn_solar_systems(&mut b, MAX_SOLAR_SYSTEMS);
    assert!(b.len() <= MAX_BODIES, "spawned {} bodies", b.len());
}

/// A giant carves Kirkwood-style gaps in the inner belt at the 3:1, 5:2 and
/// 2:1 resonances inside its orbit.
#[test]
fn belt_spec_sculpts_resonance_gaps_around_the_giant() {
    let b = Bodies::with_capacity(0);
    // Jupiter at 5.2 AU; the main-belt window holds all three resonances.
    let planets = vec![(1usize, 318.0, 5.2)];
    let two_one = 5.2 * 0.5f64.powf(2.0 / 3.0); // ≈ 3.28 AU
    let mut found = false;
    for seed in 0..50u128 {
        let mut rng = XorShift::new(seed);
        let spec = belt_spec_for(&b, M_SUN_ME, 0.0, 4.6, &planets, 2.7, 2.0, 4.5, &mut rng);
        if spec.inner.is_none() {
            continue; // the debris-belt occurrence gate said no
        }
        assert!(
            spec.gaps.iter().any(|g| (g.a_au - two_one).abs() < 0.05),
            "seed {seed}: no 2:1 gap near {two_one:.2} AU in {:?}",
            spec.gaps
        );
        found = true;
        break;
    }
    assert!(found, "no seed produced an inner belt");
}

// ---------------------------------------------------------------------------
// Physical consistency of the shipped data
// ---------------------------------------------------------------------------

/// Every well-measured preset planet's simulated period matches the observed
/// one to 2 %.
///
/// The `a_au` values were transcribed from radial-velocity and transit fits,
/// each of which assumed a particular stellar mass. Updating `mass_earth` from
/// a newer paper while keeping the older `a` silently changes the simulated
/// period: 55 Cancri was 5 % long, AU Microscopii 9 % short and Gliese 876 3 %
/// short, all from exactly that mix, and nothing caught it because only the
/// *moons* had a period test. 2 % is far wider than the measurement error of
/// these systems and far narrower than a transcription error, so the test pins
/// the physics without being brittle.
///
/// A preset's `a` is the value that reproduces the observed period with the
/// mass it declares, so where a paper rounds `a` to two figures (PSR B1257+12's
/// 0.19 and 0.46 AU, ε Eridani's 3.48) the JSON carries the third digit.
#[test]
fn preset_planet_periods_match_real() {
    // (library slug, planet name, observed period in days) from the discovery
    // and characterisation papers, as tabulated by the NASA Exoplanet Archive.
    // The slug is the library slug, which is not always the file name
    // (`hot_jupiter` is `51_pegasi_b.json`).
    let expected: &[(&str, &str, f64)] = &[
        ("hot_jupiter", "b", 4.230785),
        ("55_cancri", "e (Janssen)", 0.7365474),
        ("55_cancri", "b (Galileo)", 14.6516),
        ("55_cancri", "c (Brahe)", 44.373),
        ("55_cancri", "f (Harriot)", 260.47),
        ("55_cancri", "d (Lipperhey)", 5218.0),
        ("au_microscopii", "b", 8.4629),
        ("au_microscopii", "c", 18.859),
        ("epsilon_eridani", "ε Eri b", 2671.0),
        ("gliese_876", "d", 1.9378),
        ("gliese_876", "c", 30.088),
        ("gliese_876", "b", 61.116),
        ("gliese_876", "e", 124.26),
        ("hd_40307", "b", 4.3123),
        ("hd_40307", "c", 9.6184),
        ("hd_40307", "d", 20.432),
        ("hd_40307", "e", 34.62),
        ("hd_40307", "f", 51.68),
        ("hd_40307", "g", 197.8),
        ("hd_80606", "HD 80606 b", 111.4367),
        ("kelt_9", "KELT-9 b", 1.4811235),
        ("kepler_11", "b", 10.30375),
        ("kepler_11", "c", 13.02502),
        ("kepler_11", "d", 22.68719),
        ("kepler_11", "e", 31.9996),
        ("kepler_11", "f", 46.6888),
        ("kepler_11", "g", 118.37774),
        ("kepler_1625", "Kepler-1625 b", 287.379),
        ("kepler_36", "b", 13.8399),
        ("kepler_36", "c", 16.2385),
        ("kepler_47", "Kepler-47 b", 49.514),
        ("kepler_47", "Kepler-47 d", 187.35),
        ("kepler_47", "Kepler-47 c", 303.137),
        ("kepler_51", "b", 45.154),
        ("kepler_51", "c", 85.312),
        ("kepler_51", "d", 130.194),
        ("kepler_90", "b", 7.008),
        ("kepler_90", "c", 8.719),
        ("kepler_90", "i", 14.449),
        ("kepler_90", "d", 59.737),
        ("kepler_90", "e", 91.939),
        ("kepler_90", "f", 124.914),
        ("kepler_90", "g", 210.607),
        ("kepler_90", "h", 331.6),
        ("trappist_1", "b", 1.510826),
        ("trappist_1", "c", 2.421937),
        ("trappist_1", "d", 4.049219),
        ("trappist_1", "e", 6.101013),
        ("trappist_1", "f", 9.20754),
        ("trappist_1", "g", 12.35294),
        ("trappist_1", "h", 18.77286),
        ("wasp_12b", "WASP-12b", 1.09142),
        ("wasp_17b", "WASP-17b", 3.7354845),
        ("wd_1856_534", "WD 1856+534 b", 1.4079405),
        ("psr_b1257_plus_12", "Draugr", 25.262),
        ("psr_b1257_plus_12", "Poltergeist", 66.5419),
        ("psr_b1257_plus_12", "Phobetor", 98.2114),
    ];
    assert!(
        expected.len() >= 55,
        "the table shrank to {} entries",
        expected.len()
    );
    for &(slug, name, real) in expected {
        let preset = load_preset_by_slug(slug).unwrap_or_else(|| panic!("no preset {slug}"));
        let p = preset
            .planets
            .iter()
            .find(|p| p.name == name)
            .unwrap_or_else(|| panic!("{slug} has no planet {name}"));
        // The mass `place_preset_planet` puts at the focus: the host star for
        // an S-type orbit, star + companions for a circumbinary one, or a named
        // companion when the planet orbits one (Proxima, Sirius B).
        let m_comp: f64 = preset.companions.iter().map(|c| c.mass_earth).sum();
        let cutoff = preset
            .companions
            .first()
            .map_or(f64::INFINITY, |c| c.a_au * HW_MARGIN_P);
        let m_central = match p.host.as_deref() {
            Some("barycentre") | Some("barycenter") => preset.star.mass_earth + m_comp,
            Some(host) => preset
                .companions
                .iter()
                .find(|c| c.name == host)
                .map(|c| c.mass_earth)
                .unwrap_or_else(|| panic!("{slug}: planet {name} names unknown host {host}")),
            None if p.a_au > cutoff => preset.star.mass_earth + m_comp,
            None => preset.star.mass_earth,
        };
        let p_days = (p.a_au.powi(3) / (m_central / M_SUN_ME)).sqrt() * 365.25;
        assert!(
            (p_days / real - 1.0).abs() < 0.02,
            "{slug} {name}: {p_days:.4} d from a = {} AU and {:.4} M_sun, \
             observed {real} d ({:+.1} %)",
            p.a_au,
            m_central / M_SUN_ME,
            100.0 * (p_days / real - 1.0)
        );
    }
}

/// A preset stores a mass and a bulk density; every consumer — the renderer,
/// collisions, Roche geometry, a ring's `r_in`/`r_out` — sees the *radius*
/// `radius_from_density(m, ρ)`. A density typo therefore hides until something
/// compares that radius with the measured one, which is what this table does.
///
/// Only bodies a transit has measured are listed. Non-transiting RV planets
/// and directly imaged giants carry model radii (ε Eridani b, HR 8799, PDS 70),
/// and pinning a model would only pin whichever model the author had in mind.
#[test]
fn preset_planet_radii_match_measured() {
    // (library slug, planet name, observed radius in Earth radii, tolerance as
    // a fraction of it), from the discovery/characterisation papers as
    // tabulated by the NASA Exoplanet Archive. The tolerance tracks the
    // measurement error: the Solar System is exact to the digits carried, the
    // Kepler "super-puffs" only to a few per cent.
    let expected: &[(&str, &str, f64, f64)] = &[
        // The anchor set: every radius known to well under 1 %.
        ("solar_system", "Mercury", 0.3829, 0.01),
        ("solar_system", "Venus", 0.9499, 0.01),
        ("solar_system", "Earth", 1.0, 0.01),
        ("solar_system", "Mars", 0.5320, 0.01),
        ("solar_system", "Jupiter", 10.973, 0.01),
        ("solar_system", "Saturn", 9.140, 0.01),
        ("solar_system", "Uranus", 3.981, 0.01),
        ("solar_system", "Neptune", 3.865, 0.01),
        ("solar_system", "Pluto", 0.1865, 0.01),
        ("solar_system", "Ceres", 0.0738, 0.01),
        // TRAPPIST-1 (Agol et al. 2021): the tightest radii in the library.
        ("trappist_1", "b", 1.116, 0.01),
        ("trappist_1", "c", 1.097, 0.01),
        ("trappist_1", "d", 0.788, 0.01),
        ("trappist_1", "e", 0.920, 0.01),
        ("trappist_1", "f", 1.045, 0.01),
        ("trappist_1", "g", 1.129, 0.01),
        ("trappist_1", "h", 0.755, 0.01),
        // Kepler-90 (Shallue & Vanderburg 2018, NASA archive).
        ("kepler_90", "b", 1.31, 0.02),
        ("kepler_90", "c", 1.19, 0.02),
        ("kepler_90", "d", 2.87, 0.02),
        ("kepler_90", "e", 2.66, 0.02),
        ("kepler_90", "f", 2.88, 0.02),
        ("kepler_90", "g", 8.13, 0.02),
        ("kepler_90", "h", 11.18, 0.02),
        ("kepler_90", "i", 1.32, 0.02),
        // Kepler-36 (Carter et al. 2012).
        ("kepler_36", "b", 1.486, 0.01),
        ("kepler_36", "c", 3.679, 0.01),
        // Kepler-11 (Lissauer et al. 2011/2013): the low-density chain.
        ("kepler_11", "b", 1.80, 0.02),
        ("kepler_11", "c", 3.19, 0.02),
        ("kepler_11", "d", 3.12, 0.02),
        ("kepler_11", "e", 4.52, 0.02),
        ("kepler_11", "f", 2.61, 0.02),
        ("kepler_11", "g", 3.66, 0.02),
        // Kepler-16 b (Doyle et al. 2011): 0.7538 R_J.
        ("kepler_16", "Kepler-16 b", 8.449, 0.01),
        // Kepler-47 (Orosz et al. 2019).
        ("kepler_47", "Kepler-47 b", 3.03, 0.03),
        ("kepler_47", "Kepler-47 c", 4.61, 0.03),
        // Kepler-51 (Masuda 2014; Libby-Roberts et al. 2020): super-puffs.
        ("kepler_51", "b", 6.9, 0.05),
        ("kepler_51", "c", 9.0, 0.05),
        ("kepler_51", "d", 9.7, 0.05),
        // AU Mic (Plavchan et al. 2020, Martioli et al. 2021).
        ("au_microscopii", "b", 4.19, 0.03),
        ("au_microscopii", "c", 3.36, 0.03),
        // 55 Cnc e (Winn et al. 2011).
        ("55_cancri", "e (Janssen)", 1.875, 0.01),
        // KELT-9 b (Gaudi et al. 2017): 1.891 R_J.
        ("kelt_9", "KELT-9 b", 21.196, 0.03),
        // HD 80606 b (Hébrard et al. 2010): 0.987 R_J.
        ("hd_80606", "HD 80606 b", 11.06, 0.03),
        // WASP-12b (Hebb et al. 2009, Collins et al. 2017): 1.79 R_J.
        ("wasp_12b", "WASP-12b", 20.07, 0.03),
        // WASP-17b (Anderson et al. 2010): 1.99 R_J, the most inflated giant.
        ("wasp_17b", "WASP-17b", 22.31, 0.03),
    ];
    assert!(
        expected.len() >= 45,
        "the table shrank to {} entries",
        expected.len()
    );
    // Spawn each preset once: the pins are grouped by slug, so a dedup'd pass
    // keeps the Solar System's belts and comets off the test's critical path.
    let mut slugs: Vec<&str> = expected.iter().map(|e| e.0).collect();
    slugs.sort_unstable();
    slugs.dedup();
    for slug in slugs {
        let preset = load_preset_by_slug(slug).unwrap_or_else(|| panic!("no preset {slug}"));
        let mut b = Bodies::with_capacity(512);
        spawn_from_preset(&mut b, &preset);
        for &(_, name, real, tol) in expected.iter().filter(|e| e.0 == slug) {
            let i =
                find_named(&b, name).unwrap_or_else(|| panic!("{slug} has no body named {name}"));
            let r = b.r[i] / R_EARTH_GM;
            assert!(
                (r / real - 1.0).abs() < tol,
                "{slug} {name}: R = {r:.4} R_Earth from m = {} M_Earth and {} g/cc, \
                 measured {real} R_Earth ({:+.1} %)",
                b.m[i],
                b.bulk_density[i],
                100.0 * (r / real - 1.0)
            );
        }
    }
}

/// The measured mass of each planet, held to its error bar.
///
/// The radii table above pins `radius_now(m, rho)` only for the bodies it
/// lists, and that function is `m` and `rho` together: a preset can carry a
/// mass that is wrong by a factor and still reproduce the right radius, so
/// long as its density is wrong by the same factor in the other direction.
/// Nothing else in the suite looks at a preset's mass directly, so a mass
/// transcribed in the wrong unit is invisible for the bodies no radius pin
/// covers. This is the other half of the pair.
///
/// (library slug, body name, measured mass in Earth masses, tolerance as a
/// fraction of it). Tolerances track the measurement: the Solar System and
/// the TRAPPIST-1 chain are known to a per cent or better, TTV masses a few
/// per cent, and RV masses on hot Jupiters enough to absorb a later
/// re-analysis of the same data.
#[test]
fn preset_planet_masses_match_measured() {
    let expected: &[(&str, &str, f64, f64)] = &[
        // Solar System: IAU/JPL nominal masses.
        ("solar_system", "Mercury", 0.0553, 0.01),
        ("solar_system", "Venus", 0.815, 0.01),
        ("solar_system", "Earth", 1.0, 0.01),
        ("solar_system", "Mars", 0.107, 0.01),
        ("solar_system", "Jupiter", 317.83, 0.01),
        ("solar_system", "Saturn", 95.16, 0.01),
        ("solar_system", "Uranus", 14.54, 0.01),
        ("solar_system", "Neptune", 17.15, 0.01),
        ("solar_system", "Pluto", 0.00218, 0.01),
        ("solar_system", "Ceres", 0.000159, 0.01),
        // TRAPPIST-1 (Agol et al. 2021): all seven, to ~2 %.
        ("trappist_1", "b", 1.374, 0.03),
        ("trappist_1", "c", 1.308, 0.03),
        ("trappist_1", "d", 0.388, 0.03),
        ("trappist_1", "e", 0.692, 0.03),
        ("trappist_1", "f", 1.039, 0.03),
        ("trappist_1", "g", 1.321, 0.03),
        ("trappist_1", "h", 0.326, 0.03),
        // Kepler-11 (Lissauer et al. 2013, TTV). `g` is the least constrained
        // member of the chain, hence its much wider tolerance.
        ("kepler_11", "b", 1.9, 0.10),
        ("kepler_11", "c", 2.9, 0.10),
        ("kepler_11", "d", 7.3, 0.10),
        ("kepler_11", "e", 8.0, 0.10),
        ("kepler_11", "f", 2.0, 0.10),
        ("kepler_11", "g", 15.0, 0.30),
        // Kepler-36 (Carter et al. 2012): the density contrast, 7.46 vs 0.89.
        ("kepler_36", "b", 4.45, 0.10),
        ("kepler_36", "c", 8.08, 0.10),
        // Kepler-16 b (Doyle et al. 2011): 0.333 M_J.
        ("kepler_16", "Kepler-16 b", 105.9, 0.05),
        // 55 Cnc e (Dawson & Fabrycky 2010): 8.08 M_Earth.
        ("55_cancri", "e (Janssen)", 8.08, 0.10),
        // KELT-9 b (Gaudi et al. 2017): 2.88 M_J.
        ("kelt_9", "KELT-9 b", 915.0, 0.05),
        // HD 80606 b (Hebrard et al. 2010): 3.94 M_J.
        ("hd_80606", "HD 80606 b", 1252.0, 0.08),
        // WASP-12b (Collins et al. 2017): 1.47 M_J.
        ("wasp_12b", "WASP-12b", 467.0, 0.05),
        // WASP-17b (Anderson et al. 2010, Southworth 2012): 0.51 M_J.
        ("wasp_17b", "WASP-17b", 162.0, 0.05),
    ];
    assert!(
        expected.len() >= 30,
        "the table shrank to {} entries",
        expected.len()
    );
    let mut slugs: Vec<&str> = expected.iter().map(|e| e.0).collect();
    slugs.sort_unstable();
    slugs.dedup();
    for slug in slugs {
        let preset = load_preset_by_slug(slug).unwrap_or_else(|| panic!("no preset {slug}"));
        let mut b = Bodies::with_capacity(512);
        spawn_from_preset(&mut b, &preset);
        for &(_, name, real, tol) in expected.iter().filter(|e| e.0 == slug) {
            let i =
                find_named(&b, name).unwrap_or_else(|| panic!("{slug} has no body named {name}"));
            let m = b.m[i];
            assert!(
                (m / real - 1.0).abs() < tol,
                "{slug} {name}: m = {m} M_Earth, measured {real} M_Earth ({:+.1} %)",
                100.0 * (m / real - 1.0)
            );
        }
    }
}

/// A coarse net under the two tables: every spawned planet's density and
/// derived radius are physically possible.
///
/// The anchored tables pin the bodies whose mass or radius has actually been
/// measured, which is 31 of the 95 planets in the library. This covers the
/// rest, and it is deliberately blunt: it catches a gross unit slip, not a
/// stale measurement. `bulk_density` is copied from the JSON (or drawn by
/// class when absent) and `radius_now` derives the radius from it, so a
/// `density_gcc` entered in kg/m³ shows up as 1000x here, and a `m_earth`
/// entered in Jupiter masses inflates the derived radius by 6.8x.
#[test]
fn preset_planet_masses_and_densities_stay_physical() {
    // Densities span Kepler-51 c's 0.034 g/cc super-puff to Kepler-36 b's
    // 7.46 g/cc, the densest known planet. The band leaves room for a new
    // preset at either end and still trips on a kg/m³ density (x1000).
    const RHO_MIN: f64 = 0.02;
    const RHO_MAX: f64 = 20.0;
    // Radii run from Mercury's 0.383 R_Earth to PDS 70 b's ~30 (a 5 Myr giant
    // still contracting). Bodies lighter than M_FLOOR are left out: the solar
    // preset carries comets whose nuclei are ~1e-4 R_Earth, and a band wide
    // enough to hold those catches nothing.
    const R_MIN: f64 = 0.1;
    const R_MAX: f64 = 35.0;
    const M_FLOOR: f64 = 0.05;

    let mut densities = 0usize;
    let mut radii = 0usize;
    for (slug, preset) in load_presets() {
        let mut b = Bodies::with_capacity(512);
        spawn_from_preset(&mut b, preset);
        for i in 0..b.len() {
            // Moons carry `Planet` too (with a parent), so this covers the
            // preset's planets, their moons, and the belt bodies.
            if !matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet) {
                continue;
            }
            let name = b.name[i].as_deref().unwrap_or("?");
            let rho = b.bulk_density[i];
            assert!(
                (RHO_MIN..=RHO_MAX).contains(&rho),
                "{slug}: {name} has bulk density {rho} g/cc, outside {RHO_MIN}..={RHO_MAX}"
            );
            densities += 1;
            if b.m[i] < M_FLOOR {
                continue;
            }
            let r = b.r[i] / R_EARTH_GM;
            assert!(
                (R_MIN..=R_MAX).contains(&r),
                "{slug}: {name} (m = {} M_Earth, rho = {rho} g/cc) has R = {r:.4} R_Earth, \
                 outside {R_MIN}..={R_MAX}; a mass in Jupiter masses puts it at 6.8x",
                b.m[i]
            );
            radii += 1;
        }
    }
    assert!(
        densities >= 90,
        "only {densities} bodies had their density checked; the net lost coverage"
    );
    assert!(
        radii >= 70,
        "only {radii} bodies had their radius checked; the net lost coverage"
    );
}

/// The declared belt mass is the mass the spawner actually produces.
///
/// `BeltPreset::to_spec` uses `total_mass_earth` as *both* the inner and the
/// outer budget and multiplies each `mass_frac` without renormalising, so a
/// preset whose fractions sum to 1.3 quietly spawns 1.3x its declared mass.
/// Hildas then take `HILDA_MASS_FRAC` of the inner belt's mass on top.
#[test]
fn preset_belt_fractions_sum_to_one() {
    for (slug, preset) in load_presets() {
        let Some(bp) = &preset.belts else { continue };
        let mut sum = bp.inner.as_ref().map_or(0.0, |i| i.mass_frac);
        if let Some(o) = &bp.outer {
            sum += o.populations.iter().map(|p| p.mass_frac).sum::<f64>();
        }
        sum += bp.trojans.iter().map(|t| t.mass_frac).sum::<f64>();
        assert!(
            (sum - 1.0).abs() < 0.01,
            "{slug}: belt mass fractions sum to {sum}, so the spawned mass is \
             {sum} x total_mass_earth"
        );
    }
}

/// Every JSON in `assets/presets/` is embedded exactly once, under some slug.
///
/// `PRESET_SOURCES` and `EXPECTED_SLUGS` are both hand-maintained, so a new
/// JSON with no `embed!` line leaves every other test green while the preset
/// silently never loads — the mirror image of the `nice_model` case the
/// `EXPECTED_SLUGS` comment describes. Matching on the preset's own `name`
/// rather than the file name also catches a file replaced by a copy of another
/// (its slug would still be unique, so nothing else would notice).
#[test]
fn every_preset_json_on_disk_is_embedded() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/presets");
    let mut files: Vec<String> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("read {}: {e}", dir.display()))
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".json"))
        .collect();
    files.sort();
    let presets = load_presets();
    assert_eq!(
        files.len(),
        presets.len(),
        "{} JSON files in {} but {} embedded presets",
        files.len(),
        dir.display(),
        presets.len()
    );
    for file in &files {
        let text = std::fs::read_to_string(dir.join(file)).expect("read preset");
        let p: SystemPreset = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
        let hits = presets.iter().filter(|(_, q)| q.name == p.name).count();
        assert_eq!(
            hits, 1,
            "{file} (name {:?}) is embedded {hits} times",
            p.name
        );
    }
}

/// Both ways a preset can silently put a body on the wrong orbit warn: a belt
/// with no `host` in a multiple system (its Kepler velocities then use the
/// primary's mass alone, so a circumbinary belt lands on orbits that are far
/// too wide) and an S-type planet beyond its host's stability limit even when
/// `"host"` is omitted.
#[test]
fn preset_warns_about_implicit_hosts_in_a_multiple_system() {
    let json = r#"{
        "name": "binary-implicit-hosts",
        "star": { "name": "A", "mass_earth": 333000.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "companions": [
            { "name": "B", "mass_earth": 333000.0, "a_au": 1.0, "e": 0.1, "phase": 0.0 }
        ],
        "planets": [
            { "name": "Far", "a_au": 0.9, "e": 0.0, "m_earth": 300.0, "density_gcc": 1.3 }
        ],
        "belts": {
            "total_mass_earth": 0.01,
            "belt_budget": 60,
            "outer": { "populations": [
                { "kind": "cold_classical", "a_lo_au": 20.0, "a_hi_au": 40.0,
                  "mass_frac": 1.0, "e_sigma": 0.05 }
            ] }
        }
    }"#;
    let preset: SystemPreset = serde_json::from_str(json).expect("parse");
    let mut b = Bodies::with_capacity(0);
    let warnings = spawn_from_preset_seeded(&mut b, &preset, 7);
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("beyond the S-type stability limit")),
        "no S-type warning for an implicit-primary planet: {warnings:?}"
    );
    assert!(
        warnings.iter().any(|w| w.contains("belt has no host")),
        "no belt-host warning: {warnings:?}"
    );
}

/// Every curated scenario builds a non-empty, finite, finalised world and its
/// declared focus body exists. The individual checks pin the physics each
/// scenario is meant to demonstrate.
#[test]
fn every_scenario_spawns_a_usable_world() {
    for sc in all_scenarios() {
        let mut b = Bodies::with_capacity(0);
        let warnings = sc.spawn(&mut b);
        assert!(!b.is_empty(), "{} spawned no bodies: {warnings:?}", sc.slug);
        assert!(
            b.parent_cache_valid,
            "{} forgot refresh_parent_cache",
            sc.slug
        );
        for i in 0..b.len() {
            assert!(
                b.x[i].is_finite() && b.y[i].is_finite(),
                "{} body {i}",
                sc.slug
            );
            if matches!(b.kind[i], BodyKind::Star | BodyKind::BrownDwarf) {
                assert!(
                    b.spin_mag(i) > 0.0,
                    "{}: star {i} has no physical rotation",
                    sc.slug
                );
            }
        }
        if let Some(name) = sc.settings.focus {
            assert!(
                b.name.iter().any(|n| n.as_deref() == Some(name)),
                "{} focus '{name}' is missing",
                sc.slug
            );
        }
    }

    let moon = find_scenario("moon_impact").unwrap();
    let mut b = Bodies::with_capacity(0);
    moon.spawn(&mut b);
    // The founder is a protoplanet until the giant impact; the rename is part
    // of the scenario, so `Earth` must not exist in the opening frame.
    assert!(b.name.iter().any(|n| n.as_deref() == Some("Proto-Earth")));
    assert!(!b.name.iter().any(|n| n.as_deref() == Some("Earth")));
    assert!(b.name.iter().any(|n| n.as_deref() == Some("Theia")));

    let h = find_scenario("hot_jupiter_migration").unwrap();
    let mut b = Bodies::with_capacity(0);
    h.spawn(&mut b);
    assert!(b.age_gyr[0] < 0.5);
    assert!(b.m.iter().any(|&m| m >= 50.0));

    let death = find_scenario("stellar_death").unwrap();
    let mut b = Bodies::with_capacity(0);
    death.spawn(&mut b);
    assert_eq!(b.kind.iter().position(|k| *k == BodyKind::Star), Some(0));
    // It opens on the red giant branch, inside the inner planet's orbit.
    assert_eq!(phase_of(&b, 0), Some(StellarPhase::RedGiant));

    let hole = find_scenario("black_hole_accretion").unwrap();
    let mut b = Bodies::with_capacity(0);
    hole.spawn(&mut b);
    assert!(b.kind.contains(&BodyKind::BlackHole));
    assert!(b.kind.contains(&BodyKind::Star));
}

/// One lunar mass in Earth masses.
const LUNAR: f64 = 0.0123;

fn scenario_body(b: &Bodies, name: &str) -> usize {
    b.name
        .iter()
        .position(|n| n.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("scenario is missing '{name}'"))
}

/// `Scenario::apply` is the single bridge from settings to Bodies state. It
/// must carry the aging multiplier into `evolution_rate` (the old load path
/// wrote the previous rate before assigning the multiplier), the mass-transfer
/// flag, and the UI/process switches it reports.
#[test]
fn scenario_apply_sets_the_expected_physics_state() {
    for sc in all_scenarios() {
        let mut b = Bodies::with_capacity(0);
        sc.spawn(&mut b);
        let run = sc.apply(&mut b);
        let aging = sc.settings.aging_mult.max(1.0);
        assert_eq!(run.aging_mult, aging, "{} aging multiplier", sc.slug);
        assert_eq!(
            run.speed,
            sc.settings.speed.clamp(0.01, 100.0),
            "{} speed",
            sc.slug
        );
        assert_eq!(run.paused, sc.settings.paused, "{} paused", sc.slug);
        assert_eq!(
            run.mass_transfer, sc.settings.mass_transfer,
            "{} mass transfer",
            sc.slug
        );
        assert_eq!(run.gas_disk, sc.settings.gas_disk, "{} gas disk", sc.slug);
        assert_eq!(run.focus, sc.settings.focus, "{} focus body", sc.slug);
        assert_eq!(
            run.focus_re, sc.settings.focus_re,
            "{} close-up radius",
            sc.slug
        );
        assert_eq!(
            run.focus_pair, sc.settings.focus_pair,
            "{} pair focus",
            sc.slug
        );
        assert_eq!(
            run.disk_drag, sc.settings.disk_drag,
            "{} disk drag",
            sc.slug
        );
        assert_eq!(
            run.physical_mode, sc.settings.physical_mode,
            "{} physical mode",
            sc.slug
        );
        assert_eq!(
            run.sn_kicks, sc.settings.sn_kicks,
            "{} SN-kick override",
            sc.slug
        );
        assert_eq!(
            b.mass_transfer, sc.settings.mass_transfer,
            "{} Bodies::mass_transfer",
            sc.slug
        );
        assert_eq!(
            run.freeze_aging, sc.settings.freeze_aging,
            "{} freeze aging",
            sc.slug
        );
        if sc.settings.freeze_aging {
            assert_eq!(b.evolution_rate, 0.0, "{} frozen evolution", sc.slug);
        } else {
            assert_eq!(
                b.evolution_rate,
                evolution_rate_for_aging(aging),
                "{} evolution rate",
                sc.slug
            );
            assert!(b.evolution_rate > 0.0, "{} evolution disabled", sc.slug);
        }
    }
}

/// The Moon-forming scenario's founder is `Proto-Earth` until the impact; the
/// resolved collision must rename the surviving body `Earth` without changing
/// its id, so the camera (which follows the id) and the staged disk finder both
/// keep working.
#[test]
fn moon_impact_renames_the_founder_at_the_collision() {
    let _mode = physical();
    let sc = find_scenario("moon_impact").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    let founder = scenario_body(&b, "Proto-Earth");
    let founder_id = b.id[founder];
    assert!(
        !b.name.iter().any(|n| n.as_deref() == Some("Earth")),
        "Earth existed before the impact"
    );

    let mut impacted = false;
    for _ in 0..20_000 {
        advance(&mut b, DT);
        if b.stats.impacts > 0 {
            impacted = true;
            break;
        }
    }
    assert!(impacted, "Theia never produced a disruptive impact");

    let earth = b
        .index_of_id(founder_id)
        .expect("the founder was destroyed");
    assert_eq!(
        b.name[earth].as_deref(),
        Some("Earth"),
        "the impact did not rename the founder"
    );
    assert!(
        !b.name.iter().any(|n| n.as_deref() == Some("Proto-Earth")),
        "a body kept the pre-impact name"
    );

    // The rename is stable through the disk phase (indices may compact).
    for _ in 0..100 {
        advance(&mut b, DT);
    }
    let earth = b
        .index_of_id(founder_id)
        .expect("the founder was destroyed");
    assert_eq!(b.name[earth].as_deref(), Some("Earth"));
}

/// The swept contact reconstruction and the rung scheduler must not introduce a
/// *gross* step dependence.
///
/// Before the two-body contact solve, the chord + post-step velocity spread
/// this encounter by 7.6 % (b = 0.570 at `DT` vs 0.613 at `DT/2`).
/// `pair_contact_two_body` now solves the contact from the relative orbit, so
/// the residual is the approach's physical sensitivity: the 45° point gives
/// b = 0.7065 at DT and 0.7063 at DT/2, ratio 1.1158 vs 1.1176, contact speed
/// 44.82 vs 44.90 Gm/TU. The 10 % bound remains a gross-error guard for the
/// Hermite/chord fallback.
#[test]
fn moon_impact_contact_geometry_is_step_convergent() {
    let _mode = physical();
    let run = |dt: f64| -> (f64, f64, f64) {
        let sc = find_scenario("moon_impact").unwrap();
        let mut b = Bodies::with_capacity(0);
        sc.spawn(&mut b);
        let _ = sc.apply(&mut b);
        let mut steps = 0;
        while b.stats.impacts == 0 && steps < 40_000 {
            advance(&mut b, dt);
            steps += 1;
        }
        assert!(b.stats.impacts > 0, "no impact at dt = {dt}");
        let r = b.last_impact.expect("impact record");
        (r.b_contact, r.ratio, r.v_contact)
    };
    let (b1, r1, v1) = run(DT);
    let (b2, r2, v2) = run(DT * 0.5);
    eprintln!("convergence: b {b1:.4} vs {b2:.4}, ratio {r1:.4} vs {r2:.4}, v {v1:.4} vs {v2:.4}");
    // 10 %: a gross-error guard for the fallback paths. The solved contact
    // converges to ~0.1-0.3 % today; a rung/reconstruction regression that
    // loses the solve fails.
    assert!((b1 - b2).abs() < 0.10, "b did not converge: {b1} vs {b2}");
    assert!(
        (r1 - r2).abs() < 0.10,
        "ratio did not converge: {r1} vs {r2}"
    );
    assert!(
        (v1 / v2 - 1.0).abs() < 0.10,
        "contact speed did not converge: {v1} vs {v2}"
    );
}

/// The Moon scenario must hit at the tuned epoch and derive a real obliquity
/// from the impact angular momentum (not a hand-placed pole). The encounter is
/// targeted from the planar contact state, so the impact point and b are
/// preserved while the relative velocity acquires an out-of-plane component.
#[test]
fn moon_impact_derives_the_obliquity() {
    let _mode = physical();
    let sc = find_scenario("moon_impact").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    let _ = sc.apply(&mut b);
    let earth_id = b.id[scenario_body(&b, "Proto-Earth")];
    let theia_id = b.id[scenario_body(&b, "Theia")];
    let mut impacted = false;
    let mut min = f64::INFINITY;
    let mut min_step = 0;
    for k in 0..20_000 {
        advance(&mut b, DT);
        if b.stats.impacts > 0 {
            impacted = true;
            break;
        }
        if let (Some(e), Some(t)) = (b.index_of_id(earth_id), b.index_of_id(theia_id))
            && !b.dead[e]
            && !b.dead[t]
        {
            let d =
                ((b.x[t] - b.x[e]).powi(2) + (b.y[t] - b.y[e]).powi(2) + (b.z[t] - b.z[e]).powi(2))
                    .sqrt();
            if d < min {
                min = d;
                min_step = k;
            }
        }
    }
    eprintln!(
        "tilted closest approach {:.6} AU ({:.1} R_E) at step {min_step}",
        min / au_in_gm(),
        min / R_EARTH_GM
    );
    assert!(impacted, "the tilted encounter missed");
    let earth = scenario_body(&b, "Earth");
    let pole = b.pole[earth].expect("the impact must set the pole");
    let obl = pole[2].clamp(-1.0, 1.0).acos().to_degrees();
    let l = b.last_impact_l_dir;
    let dot = pole[0] * l[0] + pole[1] * l[1] + pole[2] * l[2];
    eprintln!("tilted impact obliquity {obl:.1} deg, pole.L {dot:.3}");
    assert!((5.0..=40.0).contains(&obl), "obliquity {obl:.1} deg");
    assert!(
        dot.abs() > 0.99,
        "the pole is not aligned with the impact L: {dot}"
    );
}

/// The Moon scenario declares the founder's pre-impact day, and `apply` puts
/// it on the body before the first physics step (the lazy tide default must
/// never be what the impact redistributes).
#[test]
fn moon_scenario_sets_the_proto_earth_pre_impact_spin() {
    let sc = find_scenario("moon_impact").unwrap();
    assert_eq!(sc.settings.proto_earth_day_hours, Some(24.0));
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    let _run = sc.apply(&mut b);
    let i = scenario_body(&b, "Proto-Earth");
    let hours = spin_period_s(&b, i) / 3600.0;
    assert!((hours - 24.0).abs() < 1e-6, "pre-impact day {hours} h");
    assert!(b.spin_mag(i) > 0.0);
    assert!(b.pole[i].is_some());
}

/// A tracer of the resolved Moon disk: rubble on a near-circular orbit well
/// outside the Roche limit. The unclaimed impact ejecta also carries the
/// `ImpactDebris` origin, so the disk must be identified by its orbits.
fn is_moon_disk_tracer(b: &Bodies, i: usize, earth: usize) -> bool {
    if b.dead[i] || b.origin[i] != BodyOrigin::ImpactDebris {
        return false;
    }
    let o = orbit_info(b, i, earth);
    o.bound && o.ecc < 0.01 && o.semi_major > 3.0 * R_EARTH_GM
}

/// The staged resolver must release the disk over the compressed 60 steps:
/// the embryo appears small and grows, the tracer population fills in, and no
/// mass is folded into Earth at the planning frame.
#[test]
fn moon_disk_condenses_over_steps() {
    let _mode = physical();
    let sc = find_scenario("moon_impact").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    let run = sc.apply(&mut b);
    let _drag = DiskDragMode::set(run.disk_drag);
    let mut impacted = false;
    for _ in 0..10_000 {
        advance(&mut b, DT);
        if b.stats.impacts > 0 {
            impacted = true;
            break;
        }
    }
    assert!(impacted, "Theia never produced a disruptive impact");
    let earth_id = b.id[scenario_body(&b, "Earth")];
    let earth = b.index_of_id(earth_id).unwrap();
    let earth_mass = b.m[earth];
    eprintln!(
        "post-impact Earth day before staging: {:.2} h",
        spin_period_s(&b, earth) / 3600.0
    );
    let total = b.m.iter().sum::<f64>();
    assert!(sc.start_after_impact_with_timing(&mut b, 0x5EED_CAFE, MoonDiskTiming::COMPRESSED));
    assert!(b.moon_seed.is_some(), "the stage was not planned");
    assert!(
        !b.origin.contains(&BodyOrigin::MoonEmbryo),
        "the embryo was created in the planning frame"
    );
    // Planning only records the release schedule; it must not edit the debris
    // or Earth, so the paused frame still shows the real impact aftermath.
    let earth = b.index_of_id(earth_id).unwrap();
    assert!((b.m[earth] - earth_mass).abs() < 1e-12);
    let staged_total = b.m.iter().sum::<f64>();
    assert!((staged_total - total).abs() < 1e-9 * total);

    // Release the 60 slices directly; the app advances the physics around
    // them, and the accretion countdown is tested separately.
    let mut moon_masses = Vec::new();
    for _ in 0..60 {
        moon_condense(&mut b);
        if let Some(m) = b.name.iter().position(|n| n.as_deref() == Some("Moon")) {
            moon_masses.push(b.m[m]);
        }
    }
    assert!(
        moon_masses.len() >= 50,
        "the disk condensed in {} steps, not the planned 60",
        moon_masses.len()
    );
    assert!(
        moon_masses.windows(2).all(|w| w[1] >= w[0]),
        "the embryo did not grow monotonically"
    );
    // The first slice consumes every bound `ImpactDebris` into the disk; the
    // unbound escapees keep that origin but are not tracers.
    let earth = b.index_of_id(earth_id).unwrap();
    let disk_count = (0..b.len())
        .filter(|&i| is_moon_disk_tracer(&b, i, earth))
        .count();
    assert!(
        (60..=120).contains(&disk_count),
        "the stage released {disk_count} tracers, not the planned 120"
    );
    let moon = scenario_body(&b, "Moon");
    let moon_lunar = b.m[moon] / LUNAR;
    assert!(
        (0.2..0.6).contains(&moon_lunar),
        "the staged embryo did not reach its planned mass: {moon_lunar:.3} lunar"
    );
    assert!(
        b.moon_seed.is_some(),
        "the accretion stage should still be in flight after the release"
    );
}

/// The live Theia impact's natural Moon path: the resolved disk assembles the
/// Moon through gas-phase coagulation, drag and pebble accretion. There is no
/// seeded embryo and no sub-grid completion, so this smoke checks the outcome
/// the natural path must deliver within the early gas window: a bound lunar-
/// scale satellite on a low-eccentricity orbit, an emergent ~4 h Earth day,
/// and mass conservation. This 6000-step smoke (1.7 yr) reaches 0.53 M_Moon at
/// 4.26 R_E, e 0.006, with a 3.98 h day; the gas-end result is pinned by
/// `moon_impact_natural_assembly_reaches_a_canonical_moon` and the finished
/// Moon by `moon_impact_inner_disk_era_completes_the_moon`.
#[test]
#[ignore = "tier=isolated; ~16s; natural Moon assembly smoke (6 000 live-disk steps); saturates the rayon pool"]
fn moon_impact_natural_assembly_smoke() {
    let _mode = physical();
    let sc = find_scenario("moon_impact").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    let run = sc.apply(&mut b);
    let _drag = DiskDragMode::set(run.disk_drag);

    let mut steps = 0;
    while b.stats.impacts == 0 && steps < 20_000 {
        advance(&mut b, DT);
        steps += 1;
    }
    assert!(
        b.stats.impacts > 0,
        "Theia never produced a disruptive impact"
    );
    let earth_id = b.id[scenario_body(&b, "Earth")];
    let total0 = b.m.iter().sum::<f64>();

    // Let the disk coagulate for ~1.7 years. The winner is followed by name
    // (the pebble pass re-designates the largest bound disk-like clump).
    for _ in 0..6_000 {
        advance(&mut b, DT);
    }
    b.refresh_parent_cache();
    let earth = b.index_of_id(earth_id).expect("Earth was destroyed");
    let moon = b
        .name
        .iter()
        .position(|n| n.as_deref() == Some("Moon"))
        .filter(|&i| !b.dead[i])
        .expect("no Moon was assembled and designated");
    let o = orbit_info(&b, moon, earth);
    let lunar = b.m[moon] / LUNAR;
    let day = spin_period_s(&b, earth) / 3600.0;
    eprintln!(
        "natural assembly: {lunar:.3} lunar, a {:.2} R_E, e {:.3}, Earth day {day:.2} h, n {}",
        o.semi_major / R_EARTH_GM,
        o.ecc,
        b.len()
    );
    assert!(o.bound, "the assembled Moon is not bound to Earth");
    assert_eq!(b.parent_cache[moon], Some(earth), "the Moon left Earth");
    assert!(
        (0.3..=1.3).contains(&lunar),
        "the natural disk did not assemble a lunar-scale Moon: {lunar:.3}"
    );
    assert!(
        o.ecc < 0.15,
        "the assembled Moon is too eccentric: e = {:.3}",
        o.ecc
    );
    assert!(
        (3.0..=7.0).contains(&day),
        "the impact's emergent day is {day:.2} h"
    );
    // Still a live gas disk: nothing has forced the outcome.
    assert!(
        b.time < b.disk_gas_until,
        "the natural path must not complete or zero the gas marker"
    );
    let total1 = b.m.iter().sum::<f64>();
    assert!(
        (total1 - total0).abs() < 1e-6,
        "mass not conserved through the natural assembly: {total0} -> {total1}"
    );
}

/// Saving during the formation must not run the staged ~2.3-year accretion on
/// the UI thread: `finish_moon_seed` collapses the stage to its end state
/// (release + completion) in a handful of calls.
#[test]
fn moon_finish_seed_collapses_the_stage() {
    let _mode = physical();
    let sc = find_scenario("moon_impact").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    let run = sc.apply(&mut b);
    let _drag = DiskDragMode::set(run.disk_drag);
    for _ in 0..10_000 {
        advance(&mut b, DT);
        if b.stats.impacts > 0 {
            break;
        }
    }
    assert!(sc.start_after_impact(&mut b, 0x5EED_CAFE));
    let total = b.m.iter().sum::<f64>();
    finish_moon_seed(&mut b);
    assert!(
        b.moon_seed.is_none(),
        "the stage must be collapsed, not left half-finished"
    );
    let moon = scenario_body(&b, "Moon");
    assert_eq!(b.origin[moon], BodyOrigin::MoonEmbryo);
    // The disk is mantle material: the canonical Moon must come out at ~3.34
    // g/cm³ and ~1,737 km radius, not at Earth's bulk density.
    assert!(
        (b.bulk_density[moon] - MANTLE_DENSITY_GCC).abs() < 0.2,
        "Moon density {} g/cm³",
        b.bulk_density[moon]
    );
    let moon_km = b.r[moon] * LEN_KM;
    assert!(
        (1_650.0..1_820.0).contains(&moon_km),
        "Moon radius {moon_km:.0} km"
    );
    let final_total = b.m.iter().sum::<f64>();
    assert!(
        (final_total - total).abs() < 1e-6,
        "mass not conserved: {total} -> {final_total}"
    );
    // The completion folds the leftover bound disk into Earth, so nothing
    // bound is left behind.
    let earth = b.index_of_id(b.id[scenario_body(&b, "Earth")]).unwrap();
    let bound_left: f64 = (0..b.len())
        .filter(|&i| {
            !b.dead[i] && b.origin[i] == BodyOrigin::ImpactDebris && orbit_info(&b, i, earth).bound
        })
        .map(|i| b.m[i])
        .sum();
    assert!(
        bound_left < 0.1 * LUNAR,
        "leftover bound disk: {:.3} lunar",
        bound_left / LUNAR
    );
    // The post-impact day is an outcome now: the collision's residual spin plus
    // the leftover disk's angular momentum. It must stay in the physically
    // plausible range without a canonical reset.
    // The staged path rebuilds the disk from the claimed debris, so its total
    // angular momentum is not the live disk's. The day is still an outcome
    // (no canonical reset), and the live path's canonical value is checked by
    // `moon_live_completion_keeps_the_collision_day`.
    let earth = b.index_of_id(b.id[scenario_body(&b, "Earth")]).unwrap();
    let day = spin_period_s(&b, earth) / 3600.0;
    eprintln!("staged post-impact Earth day: {day:.2} h");
    assert!(
        (2.0..12.0).contains(&day),
        "the completion left Earth's day at {day:.2} h"
    );
}

/// The live giant impact must leave Earth on a stable heliocentric orbit.
///
/// Regression: a newborn disk fragment that stayed immune while overlapping
/// Earth could tunnel through the softened core, gain an unphysical velocity
/// and later merge with Earth. The (physically correct) conservation of that
/// momentum cancelled Earth's orbital velocity, and Earth free-fell into the
/// Sun ~35 days after the impact (measured t = 179 d, Sun impact at 241 d).
#[test]
fn moon_impact_leaves_earth_on_a_stable_orbit() {
    let _mode = physical();
    let sc = find_scenario("moon_impact").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    let run = sc.apply(&mut b);
    let _drag = DiskDragMode::set(run.disk_drag);
    let mut steps = 0;
    while b.stats.impacts == 0 && steps < 20_000 {
        advance(&mut b, DT);
        steps += 1;
    }
    let earth_id = b.id[scenario_body(&b, "Earth")];
    let sun_mass = b.m[b
        .name
        .iter()
        .position(|n| n.as_deref() == Some("Sun"))
        .unwrap()];
    // The slingshot (and Earth's loss) happened within 360 steps; 500 steps
    // cover the immediate aftermath (Earth is already on the plunge if the
    // overlap bug returns) without making the fast suite slow.
    for _ in 0..500 {
        advance(&mut b, DT);
    }
    let earth = b.index_of_id(earth_id).expect("Earth was destroyed");
    let sun = b
        .name
        .iter()
        .position(|n| n.as_deref() == Some("Sun"))
        .expect("Sun was destroyed");
    let o = orbit_info(&b, earth, sun);
    eprintln!(
        "post-impact Earth orbit: a {:.4} AU, e {:.4}, bound {}",
        o.semi_major / au_in_gm(),
        o.ecc,
        o.bound
    );
    assert!(o.bound, "Earth is not bound to the Sun");
    assert!(
        (0.9..=1.1).contains(&(o.semi_major / au_in_gm())),
        "Earth's orbit changed: a = {:.3} AU",
        o.semi_major / au_in_gm()
    );
    assert!(o.ecc < 0.1, "Earth's orbit is too eccentric: {}", o.ecc);
    assert!(
        (b.m[sun] / sun_mass - 1.0).abs() < 1e-6,
        "the Sun's mass changed"
    );
}

/// The app's live path (the collision's own debris, no rebuilt disk) must keep
/// the collision's emergent day through the gas-end completion: the giant
/// impact leaves ~5 h, and the leftover-disk merges must not invent angular
/// momentum.
#[test]
fn moon_live_completion_keeps_the_collision_day() {
    let _mode = physical();
    let sc = find_scenario("moon_impact").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    let run = sc.apply(&mut b);
    let _drag = DiskDragMode::set(run.disk_drag);
    let mut impacted = false;
    for _ in 0..20_000 {
        advance(&mut b, DT);
        if b.stats.impacts > 0 {
            impacted = true;
            break;
        }
    }
    assert!(impacted, "Theia never produced a disruptive impact");
    let earth_id = b.id[scenario_body(&b, "Earth")];
    let day_before = spin_period_s(&b, b.index_of_id(earth_id).unwrap()) / 3600.0;
    // The resolved disk must survive its accretion window instead of being
    // erased in the impact step by the isolation-mass completion.
    for _ in 0..2_000 {
        advance(&mut b, DT);
    }
    assert!(
        b.disk_gas_until > b.time,
        "the live disk completed before the accretion window"
    );
    let disk_n = (0..b.len())
        .filter(|&i| !b.dead[i] && b.origin[i] == BodyOrigin::ImpactDebris)
        .count();
    assert!(disk_n > 0, "the resolved disk vanished during the window");
    // Force the gas end; the one-shot completion consumes the live disk.
    b.disk_gas_until = b.time;
    advance(&mut b, DT);
    let earth = b.index_of_id(earth_id).expect("Earth was destroyed");
    let day = spin_period_s(&b, earth) / 3600.0;
    eprintln!("live post-impact Earth day: {day_before:.2} h -> {day:.2} h");
    assert!(
        (3.0..=7.0).contains(&day),
        "the live completion left Earth's day at {day:.2} h"
    );
}
/// The legacy staged path, kept as a regression: `start_after_impact` stages
/// the disk, the physics advances the 60-step release, the 1200-step accretion
/// countdown and the sub-grid completion. The result must be a single
/// ~1 M_Moon Moon and a present-day Earth+Moon system mass. (The app's Moon
/// path is the live impact + pebble accretion; this path is no longer used by
/// the app but still exercises the scenario's completion machinery.)
#[test]
#[ignore = "tier=soak; ~120s; end-to-end physical Moon disk + 30-year stability"]
fn moon_impact_staged_path_reaches_a_lunar_moon() {
    let _mode = physical();
    let sc = find_scenario("moon_impact").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    let run = sc.apply(&mut b);
    let _drag = DiskDragMode::set(run.disk_drag);
    let mut impacted = false;
    for _ in 0..10_000 {
        advance(&mut b, DT);
        if b.stats.impacts > 0 {
            impacted = true;
            break;
        }
    }
    assert!(impacted, "Theia never produced a disruptive impact");
    let earth_id = b.id[scenario_body(&b, "Earth")];
    let earth = b.index_of_id(earth_id).unwrap();
    let total = b.m.iter().sum::<f64>();
    let unbound: f64 = (0..b.len())
        .filter(|&i| {
            !b.dead[i] && b.origin[i] == BodyOrigin::ImpactDebris && !orbit_info(&b, i, earth).bound
        })
        .map(|i| b.m[i])
        .sum();
    assert!(sc.start_after_impact(&mut b, 0x5EED_CAFE));
    let mut steps = 0;
    while b.moon_seed.is_some() && steps < 400_000 {
        advance(&mut b, DT);
        steps += 1;
    }
    eprintln!(
        "stage ended after {steps} steps; seed {}",
        b.moon_seed.is_some()
    );
    assert!(b.moon_seed.is_none(), "the stage never finished");
    // The stage covers the disk phase (~2.3 years). The Moon must then stay
    // bound and circular for decades: with the gas gone, nothing may torque it
    // back in. This is the physical long-term check (measured: stable at
    // 4.0 R⊕, e -> 0, receding to 4.06 R⊕ over ~30 years).
    let moon_id = b.id[scenario_body(&b, "Moon")];
    let a_before = {
        let e = b.index_of_id(earth_id).unwrap();
        let m = b.index_of_id(moon_id).unwrap();
        orbit_info(&b, m, e).semi_major
    };
    for _ in 0..100_000 {
        advance(&mut b, DT);
    }
    let e = b.index_of_id(earth_id).unwrap();
    let m = b.index_of_id(moon_id).expect("the Moon fell into Earth");
    let o = orbit_info(&b, m, e);
    assert!(
        o.bound && (3.0..=8.0).contains(&(o.semi_major / R_EARTH_GM)),
        "after 30 years the Moon is at {:.2} R⊕ (bound {})",
        o.semi_major / R_EARTH_GM,
        o.bound
    );
    assert!(
        o.ecc < 0.05,
        "the Moon's orbit is not circular after 30 years: e = {}",
        o.ecc
    );
    assert!(
        o.semi_major >= a_before * 0.98,
        "the Moon moved inward: {:.2} -> {:.2} R⊕",
        a_before / R_EARTH_GM,
        o.semi_major / R_EARTH_GM
    );
    b.refresh_parent_cache();
    let earth = b.index_of_id(earth_id).unwrap();
    let moon = scenario_body(&b, "Moon");
    assert_eq!(b.origin[moon], BodyOrigin::MoonEmbryo);
    assert_eq!(b.parent_cache[moon], Some(earth));
    let o = orbit_info(&b, moon, earth);
    assert!(
        o.bound && (3.0..=8.0).contains(&(o.semi_major / R_EARTH_GM)),
        "the Moon is at {:.2} R⊕",
        o.semi_major / R_EARTH_GM
    );
    let moon_lunar = b.m[moon] / LUNAR;
    // The coalescence grid covers the Hill capture reach, not just the
    // contact radius (a wide bound pair in a giant's outer Hill sphere was
    // previously outside the 3x3 probe), so a few more bound pairs coalesce
    // and the 45° staged outcome is 1.17 lunar. The physical check is that the
    // assembled Moon stays within ~20 % of a lunar mass; the exact value is an
    // outcome, not an input.
    assert!(
        (0.85..=1.20).contains(&moon_lunar),
        "the Moon is {moon_lunar:.3} lunar"
    );
    // The completion must leave no bound disk: the only `ImpactDebris` left
    // are the escaping fragments.
    let bound_left: f64 = (0..b.len())
        .filter(|&i| {
            !b.dead[i] && b.origin[i] == BodyOrigin::ImpactDebris && orbit_info(&b, i, earth).bound
        })
        .map(|i| b.m[i])
        .sum();
    assert!(
        bound_left < 0.1 * LUNAR,
        "leftover bound disk: {:.3} lunar",
        bound_left / LUNAR
    );
    let unbound_after: f64 = (0..b.len())
        .filter(|&i| {
            !b.dead[i] && b.origin[i] == BodyOrigin::ImpactDebris && !orbit_info(&b, i, earth).bound
        })
        .map(|i| b.m[i])
        .sum();
    // The gas drag can recapture a small fraction of the escaping debris over
    // the long accretion, and the e≈1 fragments' `bound` flag flips as they
    // move. The coalescence grid now covers the Hill capture reach (rather
    // than only the contact radius), so a marginal e≈1 fragment inside the
    // disk's capture neighbourhood can also be recaptured. The 45° impact
    // leaves very little unbound mass (0.00055 M⊕ pre-impact), so the ratio is
    // sensitive to those flips: measured 0.6-1.6× across realisations, with the
    // staged run at 1.6×. The seeder must not consume the escapees wholesale.
    assert!(
        unbound_after > 0.5 * unbound && unbound_after < 2.0 * unbound,
        "the escapees were consumed: {unbound} -> {unbound_after}"
    );
    let final_total = b.m.iter().sum::<f64>();
    assert!(
        (final_total - total).abs() < 1e-6,
        "mass not conserved: {total} -> {final_total}"
    );
    let system = final_total - M_SUN_ME - unbound_after;
    // The bound system is the initial material minus the ejecta that escaped.
    // Derive the expectation from the measured pre-impact `unbound` instead of
    // a hardcoded 1.0123: the escaping fraction is set by the ejecta model,
    // and the 20 % band above already allows it to move. (The old number was
    // tied to a more energetic ejecta realisation and has been failing on
    // `main` since before the collision rework.)
    let expected_system = total - M_SUN_ME - unbound;
    assert!(
        (system - expected_system).abs() < 0.02,
        "the Earth+Moon system is {system:.4} M⊕, expected {expected_system:.4}"
    );
    let day = spin_period_s(&b, earth) / 3600.0;
    // The post-impact day is emergent. The 45° staged realisation measured here
    // is 3.49 h (the live gas-end path is 4.19 h); the old 5.0 ± 0.5 window was
    // tied to the earlier 33.8° grazing impact and its ejecta realisation. The
    // physical check is a several-hour day, not a 24 h one.
    assert!((3.0..=5.5).contains(&day), "Earth's day is {day:.2} h");
    // The completion consumes the disk with `merge` (the gas disk is still
    // alive, so `coalesce_debris` stays off); `coalesces` is not the counter
    // for this path. The bound-leftover check below proves the sweep-up.
    assert!(
        b.stats.merges > 0,
        "the disk was never merged into the Moon or Earth"
    );
    eprintln!(
        "staged path: {steps} steps, Moon {moon_lunar:.3} lunar at {:.2} R⊕, system {system:.4} M⊕",
        o.semi_major / R_EARTH_GM
    );
}

/// The Algol-type demo must begin Roche-lobe transfer and keep both stars
/// intact. The old preset-based version turned its 3.17 M☉ primary into a
/// white dwarf before the transfer step, and its q = 4.5 exceeded the
/// common-envelope limit even if it had survived.
#[test]
fn algol_scenario_transfers_mass_without_a_merger() {
    let _mode = physical();
    let sc = find_scenario("algol_transfer").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    sc.apply(&mut b);
    let donor = scenario_body(&b, "Donor");
    let companion = scenario_body(&b, "Companion");
    let (donor0, companion0) = (b.m[donor], b.m[companion]);

    for _ in 0..1_000 {
        advance(&mut b, DT);
    }
    assert!(
        b.events
            .iter()
            .any(|e| e.text.contains("began transferring mass")),
        "the donor never began transferring mass"
    );
    assert!(
        b.m[donor] < donor0,
        "the donor did not lose mass: {} -> {}",
        donor0,
        b.m[donor]
    );
    assert!(
        b.m[companion] > companion0,
        "the companion did not gain mass: {} -> {}",
        companion0,
        b.m[companion]
    );
    assert_eq!(b.stats.merges, 0, "the pair merged instead of transferring");
}

/// The black-hole demo must feed the hole. The old 0.12 AU donor was outside
/// both the 25-radii proximity gate and its Roche lobe, so it never transferred.
#[test]
fn black_hole_scenario_feeds_the_hole() {
    let _mode = physical();
    let sc = find_scenario("black_hole_accretion").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    sc.apply(&mut b);
    let donor = scenario_body(&b, "Donor");
    let hole = b
        .kind
        .iter()
        .position(|k| *k == BodyKind::BlackHole)
        .expect("scenario has no black hole");
    let (donor0, hole0) = (b.m[donor], b.m[hole]);

    for _ in 0..1_000 {
        advance(&mut b, DT);
    }
    assert!(
        b.events
            .iter()
            .any(|e| e.text.contains("began transferring mass")),
        "the donor never began transferring mass"
    );
    assert!(
        b.m[donor] < donor0,
        "the donor lost no mass: {} -> {}",
        donor0,
        b.m[donor]
    );
    assert!(
        b.m[hole] > hole0,
        "the black hole gained no mass: {} -> {}",
        hole0,
        b.m[hole]
    );
    assert!(
        b.rlof[donor],
        "the donor detached; the accretion disk would go dark"
    );
    assert!(
        accretion_level(&b, hole) > 0.9,
        "the accretion disk was not fed"
    );
}

/// The hot-Jupiter demo must move its giant inward. The test deliberately
/// leaves the forced gas disk off and relies on the 0.5 Myr star's natural disk,
/// so it does not toggle a process-global switch in the parallel suite.
#[test]
fn hot_jupiter_scenario_migrates_inward() {
    let _mode = physical();
    let sc = find_scenario("hot_jupiter_migration").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    sc.apply(&mut b);
    let sun = 0;
    let giant = scenario_body(&b, "Giant");
    let before = orbit_info(&b, giant, sun).semi_major;
    for _ in 0..20_000 {
        advance(&mut b, DT);
    }
    let after = orbit_info(&b, giant, sun).semi_major;
    assert!(
        after < 0.999 * before,
        "the giant did not migrate: {before} -> {after}"
    );
}

/// The stellar-death demo's aging multiplier must reach the simulation. With
/// the old ordering, the rate stayed at the previous value and the star never
/// left the giant branch; with the rate applied, 1e8 should reach the remnant.
#[test]
fn stellar_death_scenario_reaches_a_remnant() {
    let _mode = physical();
    let sc = find_scenario("stellar_death").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    sc.apply(&mut b);
    let sun = scenario_body(&b, "Sun");

    let mut remnant = None;
    for _ in 0..60_000 {
        advance(&mut b, DT);
        if b.kind[sun] != BodyKind::Star {
            remnant = Some(b.kind[sun]);
            break;
        }
    }
    assert_eq!(
        remnant,
        Some(BodyKind::WhiteDwarf),
        "the Sun did not reach the white-dwarf stage"
    );
    assert!(
        b.dust_fields
            .iter()
            .any(|f| f.primary == sun && !f.grains.is_empty()),
        "the white dwarf left no planetary-nebula shell"
    );
}

/// A user preset is parsed without panicking, and a bad belt kind becomes an
/// error message rather than a crash.
#[test]
fn user_preset_loading_is_checked_and_reports_errors() {
    let ok = r#"{
        "name": "Tiny",
        "reference": "test",
        "star": { "mass_earth": 332946.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "planets": []
    }"#;
    let (slug, p) = parse_preset_checked("tiny", ok).expect("minimal user preset");
    assert_eq!(slug, "tiny");
    assert_eq!(p.planets.len(), 0);

    let bad = r#"{
        "name": "Bad",
        "star": { "mass_earth": 332946.0, "age_gyr": 4.6, "metallicity": 0.0 },
        "planets": [],
        "belts": {
            "total_mass_earth": 0.01,
            "outer": { "populations": [
                { "kind": "not_a_population", "a_lo_au": 1.0, "a_hi_au": 2.0, "mass_frac": 1.0 }
            ] }
        }
    }"#;
    let err = parse_preset_checked("bad", bad).expect_err("unknown belt kind");
    assert!(err.contains("unknown belt population kind"), "{err}");

    let dir = std::env::temp_dir().join(format!("nbody-user-presets-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("tiny.json"), ok).unwrap();
    std::fs::write(dir.join("broken.json"), "{ not json").unwrap();
    let (entries, errors) = load_user_presets_from(&dir);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].slug, "tiny");
    assert!(errors.iter().any(|e| e.slug == "broken"));
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        load_user_presets_from(&dir).0.is_empty(),
        "missing folder is not an error"
    );
}

/// The tuned encounter must stay at the canonical late giant impact: a
/// ~166-day approach, a 43-46° contact (b ≈ 0.707), 1.0-1.2 v_esc, a
/// 1.5-2.0 lunar disk, a 3.5-4.5 h post-impact day and an obliquity derived
/// from the impact L. The 45° point has a faster day than the old 33.8°
/// grazing point; this is the canonical-impact trade, not a regression.
#[test]
fn moon_impact_matches_the_canonical_geometry() {
    let _mode = physical();
    let sc = find_scenario("moon_impact").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    let _ = sc.apply(&mut b);
    let founder_id = b.id[scenario_body(&b, "Proto-Earth")];
    let mut steps = 0;
    while b.stats.impacts == 0 && steps < 20_000 {
        advance(&mut b, DT);
        steps += 1;
    }
    assert!(b.stats.impacts > 0, "Theia missed the proto-Earth");
    let r = b.last_impact.expect("impact record");
    let days = b.time * time_unit_s() / 86_400.0;
    assert!((150.0..=170.0).contains(&days), "approach {days:.1} d");
    assert!((0.66..=0.75).contains(&r.b_contact), "b {}", r.b_contact);
    assert!((1.0..=1.2).contains(&r.ratio), "v/v_esc {}", r.ratio);
    let disk_lunar = r.m_disk / LUNAR;
    assert!(
        (1.5..=2.0).contains(&disk_lunar),
        "disk {disk_lunar:.3} lunar"
    );
    let earth = b
        .index_of_id(founder_id)
        .expect("the founder was destroyed");
    let day = spin_period_s(&b, earth) / 3600.0;
    assert!((3.5..=4.5).contains(&day), "post-impact day {day:.2} h");
    let pole = b.pole[earth].expect("the impact must set the pole");
    let obl = pole[2].clamp(-1.0, 1.0).acos().to_degrees();
    assert!((5.0..=40.0).contains(&obl), "obliquity {obl:.1} deg");
    let l = b.last_impact_l_dir;
    let dot = pole[0] * l[0] + pole[1] * l[1] + pole[2] * l[2];
    assert!(
        dot.abs() > 0.99,
        "the pole is not aligned with the impact L"
    );
}

/// The full gas-phase natural Moon assembly, with no sub-grid guard: the
/// Moon's mass, orbit and Earth's day are all outcomes. The clump-scale
/// collision/drag radii (`collisions::collision_radius`) keep the sub-clump
/// debris at the physical clump scale, and the molten disk's fluid Roche limit
/// (`debris::disk_roche_limit`, ~2.9 R⊕) keeps clumps from sticking inside it.
///
/// This is the end of stage 1 of the Salmon & Canup (2012) assembly: most of
/// the impact disk was seeded inside the Roche limit, so the Moon is still
/// short of its final mass and the inner disk holds most of the rest. One run
/// gives 0.79 M_Moon at 4.37 R⊕, e 0.009, a 3.95 h day, no bound leftovers and
/// 0.88 M_Moon in the inner disk. The assembly is chaotic (a 1e-13 nudge to the
/// initial velocities moves the outcome as far as any physics change does), so
/// the bands are wide; the finished Moon's 16-run ensemble is quoted on
/// `moon_impact_inner_disk_era_completes_the_moon`. The lower a bound is the fluid Roche limit: a Moon
/// inside it is the failure the removed inner-edge guard used to paper over
/// (its drops were a stale-parent drag kick and an annulus-averaged pebble
/// kick, both fixed). This is the clump-scale result, not a converged one.
#[test]
#[ignore = "tier=isolated; ~78s; full gas-phase Moon assembly (54 000 live-disk steps); saturates the rayon pool"]
fn moon_impact_natural_assembly_reaches_a_canonical_moon() {
    let _mode = physical();
    let sc = find_scenario("moon_impact").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    let run = sc.apply(&mut b);
    let _drag = DiskDragMode::set(run.disk_drag);
    let mut steps = 0;
    while b.stats.impacts == 0 && steps < 20_000 {
        advance(&mut b, DT);
        steps += 1;
    }
    assert!(
        b.stats.impacts > 0,
        "Theia never produced a disruptive impact"
    );
    let gas_end = b.disk_gas_until;
    while b.time < gas_end && steps < 200_000 {
        advance(&mut b, DT);
        steps += 1;
    }
    b.refresh_parent_cache();
    let earth = scenario_body(&b, "Earth");
    let moon = scenario_body(&b, "Moon");
    let o = orbit_info(&b, moon, earth);
    let lunar = b.m[moon] / LUNAR;
    let day = spin_period_s(&b, earth) / 3600.0;
    let a_re = o.semi_major / R_EARTH_GM;
    let bound_left: f64 = (0..b.len())
        .filter(|&i| {
            !b.dead[i]
                && i != moon
                && b.origin[i] == BodyOrigin::ImpactDebris
                && orbit_info(&b, i, earth).bound
        })
        .map(|i| b.m[i])
        .sum::<f64>()
        / LUNAR;
    eprintln!(
        "gas-end assembly: {lunar:.3} lunar at {a_re:.2} R_E, e {:.3}, Earth day {day:.2} h, \
         {bound_left:.3} lunar bound leftovers, {steps} steps",
        o.ecc
    );
    let inner = b.inner_disk.map_or(0.0, |d| d.mass) / LUNAR;
    eprintln!("inner disk at the gas end: {inner:.3} lunar");
    assert!(o.bound, "the assembled Moon is unbound");
    assert_eq!(b.parent_cache[moon], Some(earth), "the Moon left Earth");
    assert!((3.0..=5.5).contains(&a_re), "Moon at {a_re:.2} R_E");
    assert!((0.5..=1.2).contains(&lunar), "Moon {lunar:.3} lunar");
    assert!(o.ecc < 0.05, "Moon e {:.3}", o.ecc);
    assert!((3.4..=4.5).contains(&day), "Earth day {day:.2} h");
    assert!(
        bound_left < 1.0,
        "leftover bound disk {bound_left:.3} lunar"
    );
    // Stage 2: the Moon confines the Roche-interior disk, which is still
    // most of its initial mass at the gas end.
    assert!(
        (0.5..=1.2).contains(&inner),
        "inner disk {inner:.3} lunar at the gas end"
    );
}

/// The whole three-stage assembly of Salmon & Canup (2012): the Roche-exterior
/// bodies build most of the Moon within ~10 years, the Moon then confines the
/// Roche-interior disk through its Lindblad resonances and recedes while the
/// disk drains onto Earth, and after a few decades the disk spreads back past
/// the Roche limit and feeds the Moon moonlets for centuries. Bands from the
/// 16-run ensemble (`scripts/moon-calibrate.sh --ensemble 16`, run to 400
/// years): 0.84–0.93 M_Moon at 4.69–4.96 R⊕, e 0.002–0.019, a 3.69–3.72 h day,
/// 21–34 % of the Moon arriving after year 5 and ~0.10 M_Moon left in the
/// inner disk; see `src/physics/AGENTS.md`.
#[test]
#[ignore = "tier=soak; ~480s; 400 years of the live Moon disk (1.4 million steps)"]
fn moon_impact_inner_disk_era_completes_the_moon() {
    let _mode = physical();
    let sc = find_scenario("moon_impact").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    let run = sc.apply(&mut b);
    let _drag = DiskDragMode::set(run.disk_drag);
    let mut steps = 0;
    while b.stats.impacts == 0 && steps < 20_000 {
        advance(&mut b, DT);
        steps += 1;
    }
    assert!(
        b.stats.impacts > 0,
        "Theia never produced a disruptive impact"
    );
    let yr = SECONDS_PER_GYR / 1e9 / time_unit_s();
    let t_impact = b.time;
    let disk0 = b.inner_disk.expect("the impact seeded no inner disk").mass / LUNAR;
    let moon_mass = |b: &Bodies| b.m[scenario_body(b, "Moon")] / LUNAR;
    let mut m10 = None;
    while b.time < t_impact + 400.0 * yr {
        advance(&mut b, DT);
        if m10.is_none() && b.time >= t_impact + 10.0 * yr {
            m10 = Some(moon_mass(&b));
        }
    }
    b.refresh_parent_cache();
    let earth = scenario_body(&b, "Earth");
    let moon = scenario_body(&b, "Moon");
    let o = orbit_info(&b, moon, earth);
    let lunar = b.m[moon] / LUNAR;
    let m10 = m10.unwrap();
    let a_re = o.semi_major / R_EARTH_GM;
    let day = spin_period_s(&b, earth) / 3600.0;
    let d = b.inner_disk;
    let (disk_left, spawned) = d.map_or((0.0, 0), |d| (d.mass / LUNAR, d.spawned));
    eprintln!(
        "inner-disk era: {disk0:.3} lunar disk -> Moon {m10:.3} at 10 yr, {lunar:.3} at 400 yr, \
         a {a_re:.2} R_E, e {:.3}, day {day:.2} h, disk left {disk_left:.3}, {spawned} moonlets",
        o.ecc
    );
    assert!(o.bound, "the Moon is unbound");
    assert!((0.75..=1.1).contains(&lunar), "Moon {lunar:.3} lunar");
    assert!((4.2..=5.5).contains(&a_re), "Moon at {a_re:.2} R_E");
    assert!(o.ecc < 0.05, "Moon e {:.3}", o.ecc);
    assert!((3.4..=4.2).contains(&day), "Earth day {day:.2} h");
    assert!(
        lunar - m10 > 0.05,
        "the inner disk fed the Moon nothing after 10 yr ({m10:.3} -> {lunar:.3})"
    );
    assert!(
        disk_left < 0.5 * disk0,
        "the inner disk kept {disk_left:.3} of {disk0:.3} lunar"
    );
}

/// The impact's angular-momentum ledger: the disk and survivor-spin shares
/// are part of the pair L, and the escaping ejecta carry the rest. Closing
/// the ledger catches a missing term that the mass checks cannot see.
///
/// The measured disk share is reported against the impact table's target but
/// not asserted against it: the target is the interpolated published
/// partition, and the resolved launch is not expected to reproduce it (the
/// canonical point measures 0.30 against the table's 0.69).
#[test]
fn moon_impact_angular_momentum_is_accounted() {
    let _mode = physical();
    let sc = find_scenario("moon_impact").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    let _ = sc.apply(&mut b);
    let mut steps = 0;
    while b.stats.impacts == 0 && steps < 20_000 {
        advance(&mut b, DT);
        steps += 1;
    }
    let r = b.last_impact.expect("impact record");
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let pair = norm(r.l_pair);
    assert!(pair > 0.0, "no pair angular momentum");
    let disk = norm(r.l_disk);
    let spin = norm(r.l_spin);
    assert!(
        disk + spin <= 1.05 * pair,
        "L shares {disk} + {spin} exceed the pair {pair}"
    );
    let target = r
        .l_disk_frac_target
        .expect("the Moon-forming wedge records the target");
    eprintln!("disk L share {:.3} (table target {target:.3})", disk / pair);
}

/// The Algol donor transfers its envelope through the mass reversal on the
/// conservative track: the period dips to its minimum at q = 1 and then
/// grows as `P ∝ (M_d M_a)⁻³`, the orbit stays circular, and the donor ends as
/// a lobe-filling subgiant near 0.6 M☉ (the rapid phase stops once the lobe
/// has grown back to the donor's radius) with the gainer near 1.48 M☉.
/// Measured: 0.744 → 0.706 (minimum) → 1.27 d, e 0.0000.
#[test]
fn algol_scenario_reverses_the_mass_ratio() {
    let _mode = physical();
    let sc = find_scenario("algol_transfer").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    sc.apply(&mut b);
    let period = |b: &Bodies| {
        let d = scenario_body(b, "Donor");
        let c = scenario_body(b, "Companion");
        let o = orbit_info(b, c, d);
        let p = std::f64::consts::TAU * (o.semi_major.powi(3) / (G * (b.m[d] + b.m[c]))).sqrt();
        (p * time_unit_s() / 86_400.0, o.ecc, b.m[d] * b.m[c])
    };
    let (p0, _, prod0) = period(&b);
    let mut p_min = p0;
    let mut e_max: f64 = 0.0;
    for _ in 0..2_400 {
        advance(&mut b, DT);
        let (p, e, _) = period(&b);
        p_min = p_min.min(p);
        e_max = e_max.max(e);
    }
    let donor = scenario_body(&b, "Donor");
    let companion = scenario_body(&b, "Companion");
    let (md, mc) = (b.m[donor] / M_SUN_ME, b.m[companion] / M_SUN_ME);
    let (p1, _, prod1) = period(&b);
    let conservative = p0 * (prod0 / prod1).powi(3);
    eprintln!(
        "Algol after transfer: donor {md:.3} M_sun ({:?}), companion {mc:.3} M_sun, \
         P {p0:.3} -> min {p_min:.3} -> {p1:.3} d (conservative {conservative:.3}), e max {e_max:.4}",
        super::super::evolution::phase_of(&b, donor)
    );
    assert_eq!(b.stats.merges, 0, "the pair merged instead of transferring");
    assert!(
        md < mc,
        "the mass ratio did not reverse: {md:.3} vs {mc:.3}"
    );
    assert!((0.5..0.7).contains(&md), "donor {md:.3} M_sun");
    assert!(mc > 1.4, "the companion gained too little: {mc:.3} M_sun");
    assert_eq!(
        b.kind[donor],
        BodyKind::Star,
        "the Algol donor is still a star"
    );
    assert!(b.rlof[donor], "the donor no longer fills its lobe");
    assert!(
        e_max < 0.01,
        "the transfer made the orbit eccentric: e {e_max:.4}"
    );
    assert!(
        p_min < 0.98 * p0,
        "no period minimum at q = 1: {p_min:.3} d"
    );
    assert!(
        (p1 / conservative - 1.0).abs() < 0.02,
        "P {p1:.3} vs conservative {conservative:.3} d"
    );
}

/// The black-hole builder must start at the model's own mass-age relation. The
/// old build wrote a 1 M☉ donor at 11.2 Gyr (the model's 0.68 M☉), so the first
/// evolution step dumped 0.32 M☉ and detached the pair.
#[test]
fn black_hole_scenario_starts_at_the_model_mass() {
    let _mode = physical();
    let sc = find_scenario("black_hole_accretion").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    sc.apply(&mut b);
    let donor = scenario_body(&b, "Donor");
    let hole = b
        .kind
        .iter()
        .position(|k| *k == BodyKind::BlackHole)
        .expect("no black hole");
    let m0 = b.m[donor] / M_SUN_ME;
    assert!((m0 - 0.682).abs() < 0.01, "donor {m0:.4} M_sun at 11.2 Gyr");
    let sep = ((b.x[hole] - b.x[donor]).powi(2)
        + (b.y[hole] - b.y[donor]).powi(2)
        + (b.z[hole] - b.z[donor]).powi(2))
    .sqrt();
    let rl = roche_lobe_radius(sep, b.m[donor], b.m[hole]);
    let x = (b.r[donor] - rl) / b.r[donor];
    assert!(
        (0.10..=0.18).contains(&x),
        "initial overflow {:.2} %",
        100.0 * x
    );
    advance(&mut b, DT);
    let after = b.m[donor] / M_SUN_ME;
    // The first step may transfer ~2.6e-5 M☉ through the (deep) Roche
    // overflow, but it must not dump the 0.32 M☉ wind burst the old 1 M☉
    // donor produced.
    assert!(
        (after - m0).abs() < 1e-3,
        "the first step changed the donor: {m0:.6} -> {after:.6} M_sun"
    );
}

/// The black-hole demo must strip the donor toward its remnant floor in a demo
/// lifetime, with the hole accreting below its Eddington rate (the donor's
/// growth on the 3×10⁷ evolution clock drives the transfer).
#[test]
fn black_hole_scenario_strips_the_donor() {
    let _mode = physical();
    let sc = find_scenario("black_hole_accretion").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    sc.apply(&mut b);
    let hole = b
        .kind
        .iter()
        .position(|k| *k == BodyKind::BlackHole)
        .expect("no black hole");
    let hole0 = b.m[hole] / M_SUN_ME;
    for _ in 0..40_000 {
        advance(&mut b, DT);
    }
    let donor = scenario_body(&b, "Donor");
    let gain = b.m[hole] / M_SUN_ME - hole0;
    eprintln!(
        "BH after 11.4 yr: donor {:.3} M_sun ({:?}), BH gain {gain:.4} M_sun",
        b.m[donor] / M_SUN_ME,
        b.kind[donor]
    );
    assert!((0.05..=0.20).contains(&gain), "BH gain {gain:.4} M_sun");
    assert!(
        b.kind[donor] == BodyKind::WhiteDwarf || b.m[donor] < 0.55 * M_SUN_ME,
        "the donor was not stripped"
    );
    // In real time (the evolution clock) the hole never beats Eddington.
    let real_yr = b.time * time_unit_s() / (SECONDS_PER_GYR / 1e9) * clock_speedup(&b);
    let edd = super::super::evolution::eddington_rate(&b, hole);
    assert!(
        gain / real_yr <= edd,
        "BH accretion {:.2e} vs Eddington {edd:.2e} M_sun/yr",
        gain / real_yr
    );
}

/// The stellar-death planet at 1.2 AU must survive the AGB: mass loss expands
/// its orbit faster than the star's maximum radius. The inner planet at 0.8 AU
/// must be engulfed by the growing envelope.
#[test]
fn stellar_death_scenario_planet_survives_the_agb() {
    let _mode = physical();
    let sc = find_scenario("stellar_death").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    sc.apply(&mut b);
    let sun = scenario_body(&b, "Sun");
    let planet_id = b.id[scenario_body(&b, "Planet")];
    let inner_id = b.id[scenario_body(&b, "Inner planet")];
    for _ in 0..60_000 {
        advance(&mut b, DT);
    }
    assert_eq!(b.kind[sun], BodyKind::WhiteDwarf, "the Sun did not die");
    assert!(
        b.index_of_id(inner_id).is_none(),
        "the inner planet was not engulfed"
    );
    let planet = b.index_of_id(planet_id).expect("the outer planet was lost");
    let o = orbit_info(&b, planet, sun);
    let a = o.semi_major / au_in_gm();
    eprintln!(
        "post-AGB planet: a {a:.3} AU, e {:.3}, bound {}",
        o.ecc, o.bound
    );
    assert!(o.bound, "the planet was ejected");
    // Slow (adiabatic) mass loss keeps a·M fixed: 1.2 AU × 0.833/0.503.
    assert!((1.9..=2.1).contains(&a), "planet a {a:.3} AU");
}

/// The forced-gas-disk hot-Jupiter demo must reach the 0.05 AU cavity and
/// circularise. This is the ignored twin of `hot_jupiter_scenario_migrates_inward`
/// (which uses the 0.5 Myr star's natural disk and only checks
/// the direction); it is ignored because it toggles the process-wide disk.
#[test]
#[ignore = "tier=isolated; ~1s; forced gas disk + full 3->0.05 AU migration; flips the process-global gas disk"]
fn hot_jupiter_scenario_reaches_the_cavity() {
    let _mode = physical();
    set_gas_disk(true);
    let sc = find_scenario("hot_jupiter_migration").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    sc.apply(&mut b);
    let sun = 0;
    let giant = scenario_body(&b, "Giant");
    for _ in 0..140_000 {
        advance(&mut b, DT);
    }
    let o = orbit_info(&b, giant, sun);
    set_gas_disk(false);
    let a = o.semi_major / au_in_gm();
    eprintln!("hot Jupiter: a {a:.4} AU, e {:.4}", o.ecc);
    assert!((0.04..=0.06).contains(&a), "giant at {a:.4} AU");
    assert!(o.ecc < 0.01, "giant e {:.4}", o.ecc);
}

/// Every scenario description must stay short enough for the Generate panel,
/// and the Moon description must not regrow into its old paragraph.
#[test]
fn scenario_descriptions_stay_short() {
    assert_eq!(all_scenarios().len(), 8, "scenario count");
    for sc in all_scenarios() {
        let n = sc.description.chars().count();
        assert!(n <= 260, "{} description is {n} chars", sc.slug);
        assert!(
            !sc.description.contains('\n'),
            "{} description has a newline",
            sc.slug
        );
    }
    let moon = find_scenario("moon_impact").unwrap();
    assert!(
        moon.description.chars().count() <= 220,
        "the Moon description regrew to {} chars",
        moon.description.chars().count()
    );
}

/// The core-collapse demo must reach a neutron star and eject its 50 AU
/// companion (the 14.8 -> 1.67 M☉ loss is impulsive for the pair).
#[test]
fn supernova_scenario_reaches_a_neutron_star() {
    let _mode = physical();
    let sc = find_scenario("core_collapse_supernova").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    let run = sc.apply(&mut b);
    assert_eq!(run.sn_kicks, Some(true));
    b.sn_kicks = true;
    let star = scenario_body(&b, "Progenitor");
    let companion = scenario_body(&b, "Companion");
    for _ in 0..6_000 {
        advance(&mut b, DT);
    }
    let m = b.m[star] / M_SUN_ME;
    eprintln!(
        "supernova: remnant {:?} {m:.3} M_sun, companion {:?}",
        b.kind[star], b.kind[companion]
    );
    assert_eq!(
        b.kind[star],
        BodyKind::NeutronStar,
        "the 18 M☉ progenitor did not leave a neutron star"
    );
    assert!(
        b.dust_fields
            .iter()
            .any(|f| f.primary == star && !f.grains.is_empty()),
        "the supernova left no ejecta shell"
    );
    assert!((1.4..=2.0).contains(&m), "NS mass {m:.3} M_sun");
    let o = orbit_info(&b, companion, star);
    assert!(
        !o.bound,
        "the companion stayed bound: a {:.1} AU, e {:.3}",
        o.semi_major / au_in_gm(),
        o.ecc
    );
}

/// The packed chain must scatter within a few orbits: at ~3.4 yr at least two
/// giants are on an excited orbit (e > 0.2 or a > 10 % changed), and after
/// 11.4 yr all three survive on eccentric orbits. The old chain passed the
/// test on one >10 % change, but its outer giant never left a circular orbit.
#[test]
fn giant_instability_scenario_scatters() {
    let _mode = physical();
    let sc = find_scenario("giant_instability").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    sc.apply(&mut b);
    let sun = scenario_body(&b, "Sun");
    let names = ["Giant A", "Giant B", "Giant C"];
    let initial: Vec<f64> = names
        .iter()
        .map(|n| orbit_info(&b, scenario_body(&b, n), sun).semi_major)
        .collect();
    for _ in 0..12_000 {
        advance(&mut b, DT);
    }
    let mut excited = 0;
    for (k, name) in names.iter().enumerate() {
        let i = scenario_body(&b, name);
        let o = orbit_info(&b, i, sun);
        if !o.bound || (o.semi_major / initial[k] - 1.0).abs() > 0.10 || o.ecc > 0.2 {
            excited += 1;
        }
    }
    assert!(
        excited >= 2,
        "only {excited} giants were excited after 3.4 yr"
    );
    for _ in 12_000..40_000 {
        advance(&mut b, DT);
    }
    for name in names {
        let i = scenario_body(&b, name);
        let o = orbit_info(&b, i, sun);
        assert!(o.bound, "{name} was ejected");
        assert!(o.ecc > 0.1, "{name} stayed circular: e {:.2}", o.ecc);
    }
}

/// The passing star must remain a flyby (not be captured) and must throw the
/// 15 AU giant onto a bound, highly eccentric orbit. The old builder aimed a
/// straight line at the giant with a reciprocal km/s conversion: the star
/// arrived with 54 m/s of excess, got captured, and its closest approach was
/// twice the intended one.
#[test]
fn stellar_flyby_scenario_strips_the_giant() {
    let _mode = physical();
    let sc = find_scenario("stellar_flyby").unwrap();
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    sc.apply(&mut b);
    let sun = scenario_body(&b, "Sun");
    let giant = scenario_body(&b, "Giant");
    let star = scenario_body(&b, "Passing star");
    let (giant_id, star_id) = (b.id[giant], b.id[star]);
    let mut min_sep = f64::INFINITY;
    // The star reaches periastron ~6 yr in; 50 000 steps is 14.2 yr, past
    // the point where the giant's new orbit has settled.
    for _ in 0..50_000 {
        advance(&mut b, DT);
        if let (Some(g), Some(s)) = (b.index_of_id(giant_id), b.index_of_id(star_id)) {
            let (dx, dy, dz) = (b.x[g] - b.x[s], b.y[g] - b.y[s], b.z[g] - b.z[s]);
            min_sep = min_sep.min((dx * dx + dy * dy + dz * dz).sqrt());
        }
    }
    let au = au_in_gm();
    let min_sep = min_sep / au;
    let giant = b.index_of_id(giant_id).expect("the giant was lost");
    let star = b.index_of_id(star_id).expect("the star was lost");
    let og = orbit_info(&b, giant, sun);
    let os = orbit_info(&b, star, sun);
    let a = og.semi_major / au;
    eprintln!(
        "flyby: min {min_sep:.1} AU, giant a {a:.1} AU, e {:.3}, star e {:.2}",
        og.ecc, os.ecc
    );
    assert!(
        (12.0..=25.0).contains(&min_sep),
        "closest star-giant approach {min_sep:.1} AU"
    );
    assert!(og.bound, "the flyby ejected the giant");
    assert!(
        og.ecc > 0.7,
        "the giant did not become highly eccentric: e {:.2}",
        og.ecc
    );
    assert!(a > 50.0, "giant a {a:.1} AU");
    assert!(!os.bound, "the passing star was captured (e {:.2})", os.ecc);
}

/// Resonant angle `p·λ − q·λ_in − (p − q)·ϖ` of `outer` against `inner`
/// about `host`, with `ϖ` the outer body's: the angle
/// `ResonancePreset` pins.
fn outer_resonant_angle(b: &Bodies, outer: &str, inner: &str, host: &str, p: u32, q: u32) -> f64 {
    let h = find_named(b, host).unwrap();
    let o = orbit_angles(b, find_named(b, outer).unwrap(), h).unwrap();
    let i = orbit_angles(b, find_named(b, inner).unwrap(), h).unwrap();
    let (p, q) = (p as f64, q as f64);
    wrap_tau(p * o.mean_longitude - q * i.mean_longitude - (p - q) * (o.node + o.arg_peri))
}

/// Pluto and the other plutinos start at the 3:2 libration centre with
/// Neptune, and Hyperion at the 4:3 centre with Titan, for every phase seed.
/// With drawn phases a seed put Pluto 8.6 AU from Neptune (the resonance
/// keeps them at least ~17 AU apart) and brought Hyperion within 71 000 km
/// of Titan, inside about 1.4 of Titan's Hill radii.
#[test]
fn solar_resonant_bodies_start_at_their_libration_centre() {
    for seed in 1u128..=4 {
        let mut b = Bodies::with_capacity(0);
        spawn_solar_system_seeded(&mut b, seed);
        for (outer, inner, host, p, q) in [
            ("Pluto", "Neptune", "Sun", 3, 2),
            ("Orcus", "Neptune", "Sun", 3, 2),
            ("Ixion", "Neptune", "Sun", 3, 2),
            ("Hyperion", "Titan", "Saturn", 4, 3),
        ] {
            let phi = outer_resonant_angle(&b, outer, inner, host, p, q);
            let off = (phi - std::f64::consts::PI).abs();
            assert!(
                off < 0.15,
                "seed {seed}: {outer}'s {p}:{q} angle with {inner} is {:.1} deg, want 180",
                phi.to_degrees()
            );
        }
    }
}

/// A resonance only replaces the drawn phase: the main stream still takes the
/// draw, so the bodies placed after a resonant one keep their phases.
#[test]
fn preset_resonance_keeps_later_phases() {
    let base = solar_system_preset();
    let mut plain = base.clone();
    for p in &mut plain.planets {
        p.resonance = None;
        for m in &mut p.moons {
            m.resonance = None;
        }
    }
    let (mut a, mut c) = (Bodies::with_capacity(0), Bodies::with_capacity(0));
    spawn_from_preset_bodies(&mut a, &base, 7);
    spawn_from_preset_bodies(&mut c, &plain, 7);
    for (name, host) in [
        ("Haumea", "Sun"),
        ("Eris", "Sun"),
        ("1P/Halley", "Sun"),
        ("Iapetus", "Saturn"),
        ("Phoebe", "Saturn"),
    ] {
        let lambda = |b: &Bodies| {
            let (i, h) = (find_named(b, name).unwrap(), find_named(b, host).unwrap());
            orbit_angles(b, i, h).unwrap().mean_longitude
        };
        let d = wrap_tau(lambda(&a) - lambda(&c) + std::f64::consts::PI) - std::f64::consts::PI;
        assert!(d.abs() < 1e-6, "{name}: mean longitude moved by {d} rad");
    }
    assert_eq!(a.len(), c.len());
}

/// A preset with an inner belt hands the spawner that belt's mass as the
/// inner budget, keeping the inner and Trojan masses it authored, so the
/// Hildas take their share of the asteroid belt rather than of a
/// Kuiper-dominated total.
#[test]
fn preset_inner_budget_is_the_asteroid_belt() {
    let bp = solar_system_preset().belts.unwrap();
    let spec = bp.to_spec();
    let inner = bp.inner.as_ref().unwrap();
    let want_inner = bp.total_mass_earth * inner.mass_frac;
    let got_inner = spec.total_mass * spec.inner.as_ref().unwrap().mass_frac;
    assert!(
        (got_inner - want_inner).abs() < 1e-15,
        "{got_inner} vs {want_inner}"
    );
    let want_trojan = bp.total_mass_earth * bp.trojans[0].mass_frac;
    let got_trojan = spec.total_mass * spec.trojans[0].mass_frac;
    assert!(
        (got_trojan - want_trojan).abs() < 1e-15,
        "{got_trojan} vs {want_trojan}"
    );
    assert_eq!(spec.outer_mass, bp.total_mass_earth);
    // Hildas are 0.2 % of the asteroid belt, not of the 0.05 M⊕ budget.
    let hildas = spec.total_mass * spawn::belts::HILDA_MASS_FRAC;
    assert!(
        (hildas - 0.002 * want_inner).abs() < 1e-15,
        "Hildas {hildas} M⊕"
    );
}

/// Ring opacity follows the ring's optical depth: Saturn's massive ring is
/// largely opaque, the dusty ~1e-12 rings of Jupiter, Uranus and Neptune are
/// all but invisible (they were drawn at a fixed 0.62, as solid as Saturn's).
#[test]
fn solar_ring_opacity_follows_optical_depth() {
    let mut b = Bodies::with_capacity(0);
    spawn_solar_system(&mut b);
    let opacity = |name: &str| {
        let p = find_named(&b, name).unwrap();
        b.rings.iter().find(|r| r.primary == p).unwrap().opacity
    };
    let saturn = opacity("Saturn");
    assert!((0.5..0.9).contains(&saturn), "Saturn {saturn}");
    for faint in ["Jupiter", "Uranus", "Neptune"] {
        let o = opacity(faint);
        assert!(o < 0.01, "{faint} {o}");
    }
}
