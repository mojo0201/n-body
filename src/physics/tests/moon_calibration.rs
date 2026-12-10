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
//! `MOON_ENSEMBLE=N` runs the production `moon_impact` scenario to the gas end
//! N times, run k with every initial vx scaled by `1 + k·MOON_EPS_STEP`
//! (default 1e-13). The live assembly is chaotic: a nudge that size moves the
//! outcome as far as any physics change, so a model change is judged on the
//! ensemble's median and spread, never on one run. It prints one row per run
//! and a summary; `MOON_JOBS` caps the concurrent runs. `MOON_RESOLUTION` and
//! `MOON_STOKES` apply here too. `MOON_GAS_YEARS` replaces the impact's gas
//! window (years from the impact), `MOON_RUN_YEARS` keeps integrating past the
//! gas end to that many years after the impact, and `MOON_TRACE=1` prints the Moon's mass
//! and orbit, the leftover debris and the Roche-interior disk's mass and
//! moonlet count every 500 steps after the impact, plus a `jump` row whenever its
//! orbit moves by more than 5 % inside 20 steps. `MOON_PROBE` replays one run
//! through a chosen interval with each disk pass switched off in turn.
//!
//! Driver: `scripts/moon-calibrate.sh --grid` (or `--case`/`--assembly`/
//! `--ensemble N`).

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

fn env_f64(key: &str) -> Option<f64> {
    std::env::var(key).ok().and_then(|s| s.parse::<f64>().ok())
}

/// The test-only disk overrides: `MOON_RESOLUTION=2` halves the fragment mass
/// and doubles the per-event cap; `MOON_STOKES` sweeps the pebble Stokes
/// number. Both default to the production values and are restored when the
/// returned guards drop. Returns `(resolution, Stokes number, guards)`.
fn overrides() -> (f64, f64, (Option<DiskResolution>, Option<PebbleStokes>)) {
    let resolution = env_f64("MOON_RESOLUTION").unwrap_or(1.0).max(0.25);
    let res = ((resolution - 1.0).abs() > 1e-9).then(|| {
        DiskResolution::set(
            DISK_FRAGMENT_MASS / resolution,
            ((FRAG_COUNT_MAX_PLANET as f64) * resolution).round() as usize,
        )
    });
    let stokes = env_f64("MOON_STOKES");
    let st = stokes.map(PebbleStokes::set);
    (resolution, stokes.unwrap_or(0.04), (res, st))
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
    let (resolution, st_used, _overrides) = overrides();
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

/// One gas-end outcome of the production scenario: `(Moon mass in M_Moon,
/// a in R⊕, e, Earth day in h, bound leftovers in M_Moon)`, or `None` when no
/// named Moon survives.
/// One ensemble run's result. Masses in lunar masses, `a` in Earth radii.
#[derive(Clone, Copy)]
struct Run {
    mass: f64,
    a: f64,
    ecc: f64,
    day_h: f64,
    /// Bound impact debris other than the Moon.
    left: f64,
    /// Moon mass gained after `LATE_AFTER_YEARS`, once the Roche-exterior
    /// bodies have assembled (Salmon & Canup's stage 1 takes ~1 yr): the
    /// growth the Roche-interior disk's moonlets drive.
    late: f64,
    /// Years from the impact to the first moonlet (NaN: none).
    first_spawn_yr: f64,
    /// Years from the impact to the end of the run.
    years: f64,
    /// Mass still in the inner disk at the end.
    disk_left: f64,
}

type Outcome = Option<Run>;

/// Default length of an ensemble run when `MOON_RUN_YEARS` is unset: the run
/// ends when the gas is gone and the Roche-interior disk is spent, or at this
/// many years after the impact.
const RUN_YEARS_CAP: f64 = 400.0;

/// The Moon's mass at this many years after the impact is the baseline for
/// [`Run::late`].
const LATE_AFTER_YEARS: f64 = 5.0;

/// Print a trace row every this many steps after the impact (`MOON_TRACE=1`).
const TRACE_EVERY: usize = 500;

fn ensemble_run(eps: f64, gas_years: Option<f64>, run_years: Option<f64>, trace: bool) -> Outcome {
    let sc = scenarios::find_scenario("moon_impact").expect("moon_impact scenario");
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    let _ = sc.apply(&mut b);
    for v in &mut b.vx {
        *v *= 1.0 + eps;
    }
    let mut steps = 0;
    while b.stats.impacts == 0 && steps < 20_000 {
        advance(&mut b, DT);
        steps += 1;
    }
    // `MOON_GAS_YEARS` replaces the impact's own gas window, measured from the
    // impact. Every gas-phase pass reads the same deadline.
    if let Some(y) = gas_years {
        b.disk_gas_until = b.time + y * SECONDS_PER_GYR / 1e9 / time_unit_s();
    }
    let t_impact = b.time;
    // `MOON_RUN_YEARS` keeps integrating past the gas end (years from the
    // impact), to follow the Moon and the leftover clumps once the gas is gone.
    let gas_end = b.disk_gas_until;
    let yr = SECONDS_PER_GYR / 1e9 / time_unit_s();
    let end = run_years.map_or(t_impact + RUN_YEARS_CAP * yr, |y| {
        gas_end.max(t_impact + y * yr)
    });
    // Without `MOON_RUN_YEARS` the run stops once the gas is gone and the
    // Roche-interior disk has nothing left to spawn.
    let done = |b: &Bodies| run_years.is_none() && b.time >= gas_end && b.inner_disk.is_none();
    let moon_mass = |b: &Bodies| {
        (0..b.len())
            .find(|&i| !b.dead[i] && b.name[i].as_deref() == Some("Moon"))
            .map_or(0.0, |i| b.m[i])
    };
    let mut first_spawn_yr = f64::NAN;
    let mut m_early: Option<f64> = None;
    let mut since = 0;
    // Windowed jump detector: the Moon's orbit is only ~3 base steps, so an
    // encounter spreads a drop over several steps. Compare a across
    // `JUMP_WINDOW` steps and follow the closest rubble body through it.
    let mut win: Option<Window> = None;
    while b.time < end && steps < 2_000_000 && !done(&b) {
        if first_spawn_yr.is_nan() && b.inner_disk.is_some_and(|d| d.spawned > 0) {
            first_spawn_yr = (b.time - t_impact) / yr;
        }
        if m_early.is_none() && b.time >= t_impact + LATE_AFTER_YEARS * yr {
            m_early = Some(moon_mass(&b));
        }
        if trace && win.is_none() {
            win = Window::open(&b);
        }
        advance(&mut b, DT);
        steps += 1;
        since += 1;
        if trace {
            if let Some(w) = win.as_mut() {
                w.observe(&b);
            }
            if since % JUMP_WINDOW == 0
                && let Some(w) = win.take()
            {
                w.close(&b, eps, t_impact);
            }
            if since % TRACE_EVERY == 0 {
                trace_row(&b, eps, t_impact);
            }
        }
    }
    b.refresh_parent_cache();
    let find =
        |name: &str| (0..b.len()).find(|&i| !b.dead[i] && b.name[i].as_deref() == Some(name));
    let (e, moon) = (find("Earth")?, find("Moon")?);
    let o = orbit_info(&b, moon, e);
    if !o.bound {
        return None;
    }
    let left: f64 = (0..b.len())
        .filter(|&i| {
            !b.dead[i]
                && i != moon
                && b.origin[i] == BodyOrigin::ImpactDebris
                && orbit_info(&b, i, e).bound
        })
        .map(|i| b.m[i])
        .sum();
    let m_first = m_early.unwrap_or(b.m[moon]);
    Some(Run {
        mass: b.m[moon] / LUNAR,
        a: o.semi_major / R_EARTH_GM,
        ecc: o.ecc,
        day_h: spin_period_s(&b, e) / 3600.0,
        // An empty f64 sum is -0.0; normalise it for the printed rows.
        left: left / LUNAR + 0.0,
        late: (b.m[moon] - m_first).max(0.0) / LUNAR,
        first_spawn_yr,
        years: (b.time - t_impact) / yr,
        disk_left: b.inner_disk.map_or(0.0, |d| d.mass) / LUNAR,
    })
}

/// One trace row (read-only: refreshing the parent cache here would perturb
/// the chaotic run being traced): years since the impact, the named Moon's id, mass, a, e and
/// spin/synchronous ratio, the bound debris mass inside and outside its orbit,
/// and the number of bound debris bodies.
fn trace_row(b: &Bodies, eps: f64, t_impact: f64) {
    let yr = (b.time - t_impact) * time_unit_s() / (SECONDS_PER_GYR / 1e9);
    let find =
        |name: &str| (0..b.len()).find(|&i| !b.dead[i] && b.name[i].as_deref() == Some(name));
    let (Some(e), Some(moon)) = (find("Earth"), find("Moon")) else {
        println!("MOON,trace,{eps:.3e},{yr:.3},none");
        return;
    };
    let o = orbit_info(b, moon, e);
    let (mut inner, mut outer, mut count) = (0.0, 0.0, 0usize);
    for i in 0..b.len() {
        if b.dead[i] || i == moon || b.origin[i] != BodyOrigin::ImpactDebris {
            continue;
        }
        let oi = orbit_info(b, i, e);
        if !oi.bound {
            continue;
        }
        count += 1;
        if oi.semi_major < o.semi_major {
            inner += b.m[i];
        } else {
            outer += b.m[i];
        }
    }
    let sync = b.spin_mag(moon) / super::super::tides::corotation_spin(b, e, moon, o.semi_major);
    let (disk_m, disk_n) = b.inner_disk.map_or((0.0, 0), |d| (d.mass, d.spawned));
    println!(
        "MOON,trace,{eps:.3e},{yr:.3},{},{:.4},{:.3},{:.4},{sync:.2},{:.4},{:.4},{count},{:.4},{disk_n}",
        b.id[moon],
        b.m[moon] / LUNAR,
        o.semi_major / R_EARTH_GM,
        o.ecc,
        inner / LUNAR,
        outer / LUNAR,
        disk_m / LUNAR,
    );
}

const JUMP_WINDOW: usize = 20;

/// One detector window: the Moon's id and a at its start, the collision
/// counters, and the closest rubble approach seen inside it.
struct Window {
    moon: u64,
    a0: f64,
    counters: (u64, u64, u64),
    /// `(distance in mutual Hill radii, partner id, partner a at the start)`.
    closest: Option<(f64, u64, f64)>,
}

fn earth_moon(b: &Bodies) -> Option<(usize, usize)> {
    let find =
        |name: &str| (0..b.len()).find(|&i| !b.dead[i] && b.name[i].as_deref() == Some(name));
    Some((find("Earth")?, find("Moon")?))
}

impl Window {
    fn open(b: &Bodies) -> Option<Self> {
        let (e, moon) = earth_moon(b)?;
        Some(Window {
            moon: b.id[moon],
            a0: orbit_info(b, moon, e).semi_major,
            counters: (b.stats.bounces, b.stats.merges, b.stats.coalesces),
            closest: None,
        })
    }

    fn observe(&mut self, b: &Bodies) {
        let (Some((e, _)), Some(moon)) = (earth_moon(b), b.index_of_id(self.moon)) else {
            return;
        };
        let rm = ((b.x[moon] - b.x[e]).powi(2)
            + (b.y[moon] - b.y[e]).powi(2)
            + (b.z[moon] - b.z[e]).powi(2))
        .sqrt();
        for i in 0..b.len() {
            if b.dead[i] || i == moon || !b.origin[i].is_rubble() {
                continue;
            }
            let d = ((b.x[i] - b.x[moon]).powi(2)
                + (b.y[i] - b.y[moon]).powi(2)
                + (b.z[i] - b.z[moon]).powi(2))
            .sqrt();
            let rh = rm * ((b.m[moon] + b.m[i]) / (3.0 * b.m[e])).cbrt();
            let k = d / rh;
            if self.closest.is_none_or(|c| k < c.0) {
                let a = orbit_info(b, i, e).semi_major;
                // Keep the partner's a from the first time it is the closest.
                let a_start = match self.closest {
                    Some((_, id, a0)) if id == b.id[i] => a0,
                    _ => a,
                };
                self.closest = Some((k, b.id[i], a_start));
            }
        }
    }

    fn close(self, b: &Bodies, eps: f64, t_impact: f64) {
        let Some((e, moon)) = earth_moon(b) else {
            return;
        };
        if b.id[moon] != self.moon {
            return;
        }
        let a1 = orbit_info(b, moon, e).semi_major;
        if !((a1 - self.a0).abs() > 0.05 * self.a0) {
            return;
        }
        let yr = (b.time - t_impact) * time_unit_s() / (SECONDS_PER_GYR / 1e9);
        let (bounces, merges, coalesces) = self.counters;
        let partner = self.closest.map_or("none".to_string(), |(k, id, pa0)| {
            b.index_of_id(id)
                .map_or(format!("{k:.2} r_H, partner gone"), |i| {
                    format!(
                        "{k:.2} r_H, partner {:.4} lunar a {:.3}->{:.3}",
                        b.m[i] / LUNAR,
                        pa0 / R_EARTH_GM,
                        orbit_info(b, i, e).semi_major / R_EARTH_GM
                    )
                })
        });
        println!(
            "MOON,jump,{eps:.3e},{yr:.4},a {:.3}->{:.3},m {:.4},bounces +{},merges +{},coalesces +{},closest {partner}",
            self.a0 / R_EARTH_GM,
            a1 / R_EARTH_GM,
            b.m[moon] / LUNAR,
            b.stats.bounces - bounces,
            b.stats.merges - merges,
            b.stats.coalesces - coalesces,
        );
    }
}

/// Clears the probe's per-pass switches if it panics part-way.
struct PassesOn;

impl Drop for PassesOn {
    fn drop(&mut self) {
        super::super::disk_drag::PASS_OFF.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

#[test]
fn moon_calibration_ensemble() {
    let Some(n) = std::env::var("MOON_ENSEMBLE")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
    else {
        return;
    };
    let step = env_f64("MOON_EPS_STEP").unwrap_or(1e-13);
    let jobs = std::env::var("MOON_JOBS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(4)
        .clamp(1, n.max(1));
    let _mode = physical();
    // The production scenario runs with disk drag on (`Scenario::apply`'s
    // `disk_drag`); `_drag` holds the process-wide switch for the batch.
    let _drag = DiskDragMode::set(true);
    let (resolution, st_used, _overrides) = overrides();
    let gas_years = env_f64("MOON_GAS_YEARS");
    let run_years = env_f64("MOON_RUN_YEARS");
    let trace = std::env::var("MOON_TRACE").ok().as_deref() == Some("1");
    let mut outcomes: Vec<(f64, Outcome)> = Vec::with_capacity(n);
    let eps: Vec<f64> = (0..n).map(|k| k as f64 * step).collect();
    for batch in eps.chunks(jobs) {
        let done: Vec<(f64, Outcome)> = std::thread::scope(|s| {
            let handles: Vec<_> = batch
                .iter()
                .map(|&e| s.spawn(move || (e, ensemble_run(e, gas_years, run_years, trace))))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("ensemble run panicked"))
                .collect()
        });
        for (e, o) in &done {
            match o {
                Some(r) => println!(
                    "MOON,ensemble,{e:.3e},{:.4},{:.3},{:.4},{:.2},{:.4},{resolution:.2},{st_used:.3},{:.4},{:.1},{:.1},{:.4}",
                    r.mass,
                    r.a,
                    r.ecc,
                    r.day_h,
                    r.left,
                    r.late,
                    r.first_spawn_yr,
                    r.years,
                    r.disk_left
                ),
                None => println!("MOON,ensemble,{e:.3e},none,,,,,{resolution:.2},{st_used:.3},,,,"),
            }
        }
        outcomes.extend(done);
    }
    let ok: Vec<_> = outcomes.iter().filter_map(|(_, o)| *o).collect();
    let col = |f: fn(&Run) -> f64| {
        let mut v: Vec<f64> = ok.iter().map(f).filter(|v| v.is_finite()).collect();
        v.sort_by(f64::total_cmp);
        v
    };
    let stat = |name: &str, v: Vec<f64>| {
        if v.is_empty() {
            return;
        }
        let med = if v.len() % 2 == 1 {
            v[v.len() / 2]
        } else {
            0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2])
        };
        println!(
            "MOON,summary,{name},median {med:.3},min {:.3},max {:.3}",
            v[0],
            v[v.len() - 1]
        );
    };
    println!(
        "MOON,summary,runs {n},moons {},resolution {resolution:.2},stokes {st_used:.3},eps step {step:.1e},gas years {}",
        ok.len(),
        gas_years.map_or("impact".to_string(), |y| format!("{y}"))
    );
    stat("mass_lunar", col(|o| o.mass));
    stat("a_re", col(|o| o.a));
    stat("a_over_roche", col(|o| o.a / 2.89));
    stat("ecc", col(|o| o.ecc));
    stat("day_h", col(|o| o.day_h));
    stat("left_lunar", col(|o| o.left));
    stat("moon_plus_left", col(|o| o.mass + o.left));
    stat("late_lunar", col(|o| o.late));
    stat("late_share", col(|o| o.late / o.mass.max(1e-12)));
    stat("first_moonlet_yr", col(|o| o.first_spawn_yr));
    stat("run_years", col(|o| o.years));
    stat("disk_left_lunar", col(|o| o.disk_left));
}

/// `MOON_PROBE=eps,years,steps`: run the production scenario to `years` after
/// the impact, then step `steps` more from that same state five times — as is,
/// with each of disk drag, the satellite torque and the pebble pass switched
/// off alone (`disk_drag::PASS_OFF`), and with the whole disk-drag family off —
/// printing the Moon's orbit, parent and cached children every step. This is
/// how the stale-parent drag kick and the annulus-averaged pebble kick were
/// isolated. Honours `MOON_GAS_YEARS`.
#[test]
fn moon_calibration_probe() {
    let Ok(spec) = std::env::var("MOON_PROBE") else {
        return;
    };
    let p: Vec<f64> = spec
        .split(',')
        .map(|s| s.parse().expect("probe number"))
        .collect();
    let (eps, years, n) = (p[0], p[1], p[2] as usize);
    let _mode = physical();
    let drag = DiskDragMode::set(true);
    let _passes = PassesOn;
    let sc = scenarios::find_scenario("moon_impact").expect("moon_impact scenario");
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    let _ = sc.apply(&mut b);
    for v in &mut b.vx {
        *v *= 1.0 + eps;
    }
    while b.stats.impacts == 0 {
        advance(&mut b, DT);
    }
    if let Some(y) = env_f64("MOON_GAS_YEARS") {
        b.disk_gas_until = b.time + y * SECONDS_PER_GYR / 1e9 / time_unit_s();
    }
    let yr_tu = SECONDS_PER_GYR / 1e9 / time_unit_s();
    let t_impact = b.time;
    while b.time < t_impact + years * yr_tu {
        advance(&mut b, DT);
    }
    let start = b.clone();
    let row = |b: &Bodies, tag: &str, k: usize| {
        let Some((e, moon)) = earth_moon(b) else {
            println!("MOON,probe,{tag},{k},none");
            return;
        };
        let o = orbit_info(b, moon, e);
        let par = b
            .parent_cache
            .get(moon)
            .copied()
            .flatten()
            .map_or("none".to_string(), |h| {
                format!("{}{}", b.id[h], if h == e { "(Earth)" } else { "" })
            });
        let kids: Vec<usize> = (0..b.len())
            .filter(|&i| !b.dead[i] && b.parent_cache.get(i).copied().flatten() == Some(moon))
            .collect();
        let kid = kids.iter().map(|&i| {
            let d = ((b.x[i] - b.x[moon]).powi(2)
                + (b.y[i] - b.y[moon]).powi(2)
                + (b.z[i] - b.z[moon]).powi(2))
            .sqrt();
            let ob = orbit_info(b, i, moon);
            let fresh = find_parent(b, i).map_or("none".to_string(), |p| {
                if p == moon {
                    "Moon".to_string()
                } else if p == e {
                    "Earth".to_string()
                } else {
                    format!("{:?}", b.kind[p])
                }
            });
            format!(
                "[{:.4} lunar d {:.1} R_moon bound {} e {:.2} fresh parent {fresh} cache valid {}]",
                b.m[i] / LUNAR,
                d / b.r[moon],
                ob.bound,
                ob.ecc,
                b.parent_cache_valid
            )
        });
        let kid: Vec<String> = kid.collect();
        println!(
            "MOON,probe,{tag},{k},a {:.4},e {:.4},r {:.3},m {:.4},parent {par},spin/sync {:.2},Earth day {:.2},children {} {}",
            o.semi_major / R_EARTH_GM,
            o.ecc,
            o.dist / R_EARTH_GM,
            b.m[moon] / LUNAR,
            b.spin_mag(moon) / super::super::tides::corotation_spin(b, e, moon, o.semi_major),
            spin_period_s(b, e) / 3600.0,
            kids.len(),
            kid.join(" "),
        );
    };
    let mut on = start.clone();
    for k in 0..n {
        advance(&mut on, DT);
        row(&on, "on", k);
    }
    // One variant per disk pass switched off (bit 0 drag, 1 torque, 2 pebbles).
    for (bit, tag) in [(1u8, "nodrag"), (2, "notorque"), (4, "nopebble")] {
        super::super::disk_drag::PASS_OFF.store(bit, std::sync::atomic::Ordering::Relaxed);
        let mut v = start.clone();
        for k in 0..n {
            advance(&mut v, DT);
            row(&v, tag, k);
        }
    }
    super::super::disk_drag::PASS_OFF.store(0, std::sync::atomic::Ordering::Relaxed);
    drop(drag);
    let _nodrag = DiskDragMode::set(false);
    let mut off = start;
    for k in 0..n {
        advance(&mut off, DT);
        row(&off, "dragoff", k);
    }
}
