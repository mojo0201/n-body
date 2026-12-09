//! Moon-impact calibration harness.
//!
//! The scenario's Moon point is a multi-objective calibration: the Earth phase
//! sets the contact b, Theia's a/e set the encounter speed, the tilt sets the
//! vertical component/obliquity, and the impactor mass sets the disk mass. The
//! baseline is the calibrated 45° point; this test runs one parameter vector
//! and prints a CSV row.
//!
//! `MOON_SEARCH=theia_a,theia_e,tilt_deg,theia_mass` runs an adaptive phase
//! search and prints the best 45°-ish tilted impact. `MOON_ASSEMBLY=1` also
//! runs the live gas-end assembly for the winning phase. With the env unset the
//! test is a no-op, so the normal unit suite is untouched.
//!
//! `MOON_PROTO` moves the proto-Earth, `MOON_PHASE` pins a known phase,
//! `MOON_RESOLUTION=2` halves the fragment mass and doubles the per-event
//! fragment cap, and `MOON_STOKES` overrides the pebble Stokes number.
//!
//! Driver: `scripts/moon-calibrate.sh --grid` (or `--case`/`--assembly`).

use super::super::*;
use super::shared::{DiskDragMode, DiskResolution, PebbleStokes, physical};

const LUNAR: f64 = 0.0123;

/// Apply the Moon scenario's per-run state: frozen stellar aging and the 24 h
/// proto-Earth day. The process-wide physical mode and disk drag are held by
/// the test's guards.
fn apply_moon_state(b: &mut Bodies) {
    b.mass_transfer = false;
    set_evolution_rate(b, 0.0);
    if let Some(i) = b
        .name
        .iter()
        .position(|n| matches!(n.as_deref(), Some("Proto-Earth" | "Earth")))
    {
        let spin = spin_for_period(BodyKind::Planet, b.m[i], b.r[i], 24.0 * 3600.0);
        let axis = b.pole[i].unwrap_or([0.0, 0.0, 1.0]);
        b.set_spin_vec(i, [spin * axis[0], spin * axis[1], spin * axis[2]]);
        b.pole[i] = Some(axis);
    }
}

/// Advance one pre-impact world until the first impact (or 20 000 steps).
/// Return `(closest Earth–Theia separation, impact record, time)`.
fn measure(b: &mut Bodies, max_steps: usize) -> (f64, Option<ImpactRecord>, f64) {
    let earth_id = b
        .name
        .iter()
        .position(|n| matches!(n.as_deref(), Some("Proto-Earth" | "Earth")))
        .map(|i| b.id[i]);
    let theia_id = b
        .name
        .iter()
        .position(|n| n.as_deref() == Some("Theia"))
        .map(|i| b.id[i]);
    let mut min = f64::INFINITY;
    let mut steps = 0;
    while b.stats.impacts == 0 && steps < max_steps {
        advance(b, DT);
        steps += 1;
        let (Some(e), Some(t)) = (
            earth_id.and_then(|id| b.index_of_id(id)),
            theia_id.and_then(|id| b.index_of_id(id)),
        ) else {
            break;
        };
        let d = ((b.x[e] - b.x[t]).powi(2) + (b.y[e] - b.y[t]).powi(2) + (b.z[e] - b.z[t]).powi(2))
            .sqrt();
        min = min.min(d);
    }
    (min, b.last_impact, b.time)
}

/// Steps covering the first Earth–Theia conjunction (150–170 days for the
/// calibrated 1.10 AU crossing), but not the next synodic conjunction (~2.2 yr).
const FIRST_CONJUNCTION_STEPS: usize = 5_000;

fn print_geometry(
    a: f64,
    e: f64,
    tilt: f64,
    m: f64,
    proto: f64,
    phase: f64,
    min: f64,
    rec: Option<&ImpactRecord>,
    time: f64,
) {
    let (bc, v, disk, branch) =
        rec.map_or((f64::NAN, f64::NAN, f64::NAN, "none".to_string()), |r| {
            (
                r.b_contact,
                r.ratio,
                r.m_disk / LUNAR,
                format!("{:?}", r.branch),
            )
        });
    println!(
        "MOON,tilted,{a:.4},{e:.4},{tilt:.2},{m:.4},{phase:.7},{min:.6},{bc:.4},{v:.4},{:.1},{disk:.4},{branch},{proto:.4}",
        time * time_unit_s() / 86_400.0
    );
}

#[test]
fn moon_calibration_search() {
    let Ok(spec) = std::env::var("MOON_SEARCH") else {
        return;
    };
    let parts: Vec<&str> = spec.split(',').collect();
    assert_eq!(
        parts.len(),
        4,
        "MOON_SEARCH=theia_a,theia_e,tilt_deg,theia_mass"
    );
    let parse = |s: &str| s.parse::<f64>().expect("calibration number");
    let (a, e, tilt, m) = (
        parse(parts[0]),
        parse(parts[1]),
        parse(parts[2]),
        parse(parts[3]),
    );
    let _mode = physical();
    let _drag = DiskDragMode::set(true);
    set_gas_disk(false);
    // C1/C2 test-only overrides: `MOON_RESOLUTION=2` halves the fragment mass
    // and doubles the per-event cap; `MOON_STOKES` sweeps the pebble Stokes
    // number. Both default to the production values and are restored on drop.
    let resolution = std::env::var("MOON_RESOLUTION")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(1.0)
        .max(0.25);
    let _res = if (resolution - 1.0).abs() > 1e-9 {
        Some(DiskResolution::set(
            DISK_FRAGMENT_MASS / resolution,
            ((FRAG_COUNT_MAX_PLANET as f64) * resolution).round() as usize,
        ))
    } else {
        None
    };
    let stokes = std::env::var("MOON_STOKES")
        .ok()
        .and_then(|s| s.parse::<f64>().ok());
    let _st = stokes.map(PebbleStokes::set);
    let st_used = stokes.unwrap_or(0.04);
    let base = scenarios::MoonImpactParams::BASELINE;
    // `MOON_PROTO` lets the calibration move the proto-Earth (the present
    // Earth+Moon total is 1.0123 M⊕, so the realistic proto is ~0.91).
    let proto = std::env::var("MOON_PROTO")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(base.proto_earth_m);
    let params = |phase: f64| scenarios::MoonImpactParams {
        earth_phase: phase,
        theia_a_au: a,
        theia_e: e,
        tilt_deg: tilt,
        proto_earth_m: proto,
        theia_m: m,
    };

    // The conjunction phase moves ~1.9 rad per unit e and ~7.7 rad per AU of
    // Theia a near the calibrated point, but that slope is only local: below
    // e ≈ 0.13 the conjunction sits well outside a ±0.1 rad window. Scan a
    // wide coarse grid to locate it, then refine densely around the coarse
    // winner (the closest-approach V is ~1e-4 rad wide). A golden section is
    // avoided because it can lock onto a secondary near-miss minimum.
    // `MOON_PHASE` pins the planar phase and skips the wide search, so a known
    // calibrated point can be re-checked after a mass change without the
    // planar→tilted chain drifting onto a different near-miss.
    let forced = std::env::var("MOON_PHASE")
        .ok()
        .and_then(|s| s.parse::<f64>().ok());
    let centre = 2.55422 + (0.16 - e) * 1.93 - (a - 1.10) * 7.7;
    let best = if let Some(p) = forced {
        (0.0, p)
    } else {
        let mut coarse = (f64::INFINITY, 0.0);
        for k in -250..=250 {
            let phase = centre + k as f64 * 0.002;
            let mut b = Bodies::with_capacity(0);
            let _ = scenarios::build_moon_impact_planar_params(&mut b, params(phase));
            let (d, _, _) = measure(&mut b, FIRST_CONJUNCTION_STEPS);
            if d < coarse.0 {
                coarse = (d, phase);
            }
        }
        let mut dense = coarse;
        for k in -100..=100 {
            let phase = coarse.1 + k as f64 * 0.00002;
            let mut b = Bodies::with_capacity(0);
            let _ = scenarios::build_moon_impact_planar_params(&mut b, params(phase));
            let (d, _, _) = measure(&mut b, FIRST_CONJUNCTION_STEPS);
            if d < dense.0 {
                dense = (d, phase);
            }
        }
        dense
    };
    let planar_phase = best.1;
    let mut planar_b = Bodies::with_capacity(0);
    let _ = scenarios::build_moon_impact_planar_params(&mut planar_b, params(planar_phase));
    let (planar_min, _, _) = measure(&mut planar_b, FIRST_CONJUNCTION_STEPS);

    // Tilted scan around the planar minimum. The builder refuses phases
    // outside its pre-impact window; the actual b/v/disk is the record.
    let mut winner: Option<(f64, f64, f64, f64, ImpactRecord)> = None;
    for k in -150..=150 {
        let phase = planar_phase + k as f64 * 0.00002;
        let mut b = Bodies::with_capacity(0);
        let warnings = scenarios::build_moon_impact_params(&mut b, params(phase));
        if !warnings.is_empty() {
            continue;
        }
        let (min, rec, time) = measure(&mut b, FIRST_CONJUNCTION_STEPS);
        let Some(rec) = rec else {
            continue;
        };
        let days = time * time_unit_s() / 86_400.0;
        if !(150.0..=170.0).contains(&days) {
            continue;
        }
        let score = ((rec.b_contact - 0.70) / 0.02).powi(2) + ((rec.ratio - 1.05) / 0.10).powi(2);
        if winner.as_ref().is_none_or(|w| score < w.0) {
            winner = Some((score, phase, min, time, rec));
        }
    }
    let Some((_, phase, min, time, rec)) = winner else {
        println!(
            "MOON,tilted,{a:.4},{e:.4},{tilt:.2},{m:.4},{planar_phase:.7},{:.6},none,none,0,0,none,{proto:.4}",
            planar_min
        );
        return;
    };

    if std::env::var("MOON_ASSEMBLY").ok().as_deref() != Some("1") {
        print_geometry(a, e, tilt, m, proto, phase, min, Some(&rec), time);
        return;
    }

    // Full live assembly for the winning phase.
    let mut b = Bodies::with_capacity(0);
    let warnings = scenarios::build_moon_impact_params(&mut b, params(phase));
    if !warnings.is_empty() {
        println!(
            "MOON,assembly,{a:.4},{e:.4},{tilt:.2},{m:.4},{phase:.7},0,none,none,0,0,none,{proto:.4},{resolution:.2},{st_used:.3}"
        );
        return;
    }
    apply_moon_state(&mut b);
    let mut steps = 0;
    while b.stats.impacts == 0 && steps < 20_000 {
        advance(&mut b, DT);
        steps += 1;
    }
    let Some(rec) = b.last_impact else {
        println!(
            "MOON,assembly,{a:.4},{e:.4},{tilt:.2},{m:.4},{phase:.7},0,none,none,0,0,none,{proto:.4},{resolution:.2},{st_used:.3}"
        );
        return;
    };
    let gas_end = b.disk_gas_until;
    let impact_days = b.time * time_unit_s() / 86_400.0;
    while b.time < gas_end && steps < 200_000 {
        advance(&mut b, DT);
        steps += 1;
    }
    b.refresh_parent_cache();
    let earth = (0..b.len())
        .find(|&i| !b.dead[i] && b.name[i].as_deref() == Some("Earth"))
        .map(|i| b.id[i]);
    let moon = (0..b.len())
        .find(|&i| !b.dead[i] && b.name[i].as_deref() == Some("Moon"))
        .map(|i| b.id[i]);
    let (lunar, a_re, ecc, day, obl, left) = match (earth, moon) {
        (Some(eid), Some(mid)) => {
            let e = b.index_of_id(eid).unwrap();
            let moon = b.index_of_id(mid).unwrap();
            let o = orbit_info(&b, moon, e);
            let left: f64 = (0..b.len())
                .filter(|&i| {
                    !b.dead[i]
                        && i != moon
                        && b.origin[i] == BodyOrigin::ImpactDebris
                        && orbit_info(&b, i, e).bound
                })
                .map(|i| b.m[i])
                .sum();
            let pole = b.pole[e].unwrap_or([0.0, 0.0, 1.0]);
            (
                b.m[moon] / LUNAR,
                o.semi_major / R_EARTH_GM,
                o.ecc,
                spin_period_s(&b, e) / 3600.0,
                pole[2].clamp(-1.0, 1.0).acos().to_degrees(),
                left / LUNAR,
            )
        }
        _ => (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN),
    };
    println!(
        "MOON,assembly,{a:.4},{e:.4},{tilt:.2},{m:.4},{phase:.7},{min:.6},{:.4},{:.4},{:.1},{:.4},{:?},{lunar:.4},{a_re:.3},{ecc:.4},{day:.2},{obl:.1},{left:.4},{proto:.4},{resolution:.2},{st_used:.3}",
        rec.b_contact,
        rec.ratio,
        impact_days,
        rec.m_disk / LUNAR,
        rec.branch
    );
}
