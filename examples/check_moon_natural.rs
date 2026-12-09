//! Probe the app's natural Moon-formation path: the live Theia impact, then
//! the resolved disk's own coagulation, gas drag and (secondary) pebble
//! accretion until the gas disperses. There is no seeded embryo and no
//! scripted completion, so this probe is the calibration harness for the
//! natural assembly: it prints the dominant bound satellite's mass, orbit and
//! parent, the rubble inventory and Earth's day every 2 500 steps.
use nbody_rust::physics::scenarios::find_scenario;
use nbody_rust::physics::*;

fn years(t: f64) -> f64 {
    t * time_unit_s() / (365.25 * 86_400.0)
}

/// The Moon candidate: the named body if it still exists, otherwise the
/// largest rubble body bound to a planet (the pebble pass re-designates the
/// winner this way).
fn moon_candidate(b: &Bodies) -> Option<usize> {
    if let Some(i) = (0..b.len()).find(|&i| !b.dead[i] && b.name[i].as_deref() == Some("Moon")) {
        return Some(i);
    }
    let mut best: Option<(f64, usize)> = None;
    for i in 0..b.len() {
        if b.dead[i] || !b.origin[i].is_rubble() {
            continue;
        }
        let Some(host) = find_parent(b, i) else {
            continue;
        };
        if !matches!(b.kind[host], BodyKind::Planet | BodyKind::DwarfPlanet)
            || !orbit_info(b, i, host).bound
        {
            continue;
        }
        if best.is_none_or(|(m, _)| b.m[i] > m) {
            best = Some((b.m[i], i));
        }
    }
    best.map(|(_, i)| i)
}

fn main() {
    set_physical_mode(true);
    let sc = find_scenario("moon_impact").expect("moon_impact scenario");
    let mut b = Bodies::with_capacity(0);
    sc.spawn(&mut b);
    let run = sc.apply(&mut b);
    set_disk_drag(run.disk_drag);

    let mut steps = 0usize;
    while b.stats.impacts == 0 && steps < 20_000 {
        advance(&mut b, DT);
        steps += 1;
    }
    println!(
        "impact after {steps} steps: t {:.2} yr, gas until {:.1} yr, n {}, rubble {}",
        years(b.time),
        years(b.disk_gas_until),
        b.len(),
        (0..b.len())
            .filter(|&i| !b.dead[i] && b.origin[i].is_rubble())
            .count()
    );
    if let Some(r) = b.last_impact {
        println!(
            "record: b {:.3}, b_inf {:?}, v/v_esc {:.3}, Q/Q* {:.3}/{:.3}, {:?}, disk {:.4} M_E",
            r.b_contact, r.b_inf, r.ratio, r.x_big, r.x_small, r.branch, r.m_disk
        );
    }
    // Initial resolved-disk census: radial distribution and largest clumps.
    {
        let earth = b
            .name
            .iter()
            .position(|n| n.as_deref() == Some("Earth"))
            .filter(|&i| !b.dead[i]);
        let mut init: Vec<(f64, f64, f64)> = Vec::new();
        if let Some(e) = earth {
            for i in 0..b.len() {
                if b.dead[i] || b.origin[i] != BodyOrigin::ImpactDebris {
                    continue;
                }
                let o = orbit_info(&b, i, e);
                if o.bound {
                    init.push((b.m[i] / 0.0123, o.semi_major / R_EARTH_GM, o.ecc));
                }
            }
        }
        init.sort_by(|a, c| c.0.total_cmp(&a.0));
        let top = init
            .iter()
            .take(8)
            .map(|(m, a, e)| format!("{m:.3}L@{a:.1}Re(e{e:.2})"))
            .collect::<Vec<_>>()
            .join(" ");
        let disk: Vec<&(f64, f64, f64)> = init
            .iter()
            .filter(|(_, a, e)| *e < 0.3 && *a < 8.0)
            .collect();
        let disk_mass: f64 = disk.iter().map(|x| x.0).sum();
        let a_min = disk.iter().map(|x| x.1).fold(f64::INFINITY, f64::min);
        let a_max = disk.iter().map(|x| x.1).fold(0.0, f64::max);
        println!(
            "initial: {} disk-like fragments ({:.2} lunar, a {:.1}-{:.1} R_E) of {} bound ImpactDebris; top: {top}",
            disk.len(),
            disk_mass,
            a_min,
            a_max,
            init.len()
        );
        if let Some(e) = earth {
            let mut hist = [0usize; 5];
            let mut parents = [0usize; 2];
            let mut n_total = 0usize;
            for i in 0..b.len() {
                if b.dead[i] || b.origin[i] != BodyOrigin::ImpactDebris {
                    continue;
                }
                n_total += 1;
                match b.parent_cache.get(i).copied().flatten() {
                    Some(h) if h == e => parents[0] += 1,
                    Some(_) => parents[1] += 1,
                    None => {}
                }
                let o = orbit_info(&b, i, e);
                if o.ecc < 0.1 {
                    hist[0] += 1;
                } else if o.ecc < 0.3 {
                    hist[1] += 1;
                } else if o.ecc < 0.6 {
                    hist[2] += 1;
                } else if o.bound {
                    hist[3] += 1;
                } else {
                    hist[4] += 1;
                }
            }
            println!(
                "e histogram (<0.1/<0.3/<0.6/bound/hyper): {hist:?} of {n_total}; parent Earth {} other {}",
                parents[0], parents[1]
            );
        }
    }

    let gas_end = b.disk_gas_until;
    let t_end = gas_end + 5.0 * 366.0 * 86_400.0 / time_unit_s();
    let mut k = 0usize;
    loop {
        for _ in 0..2_500 {
            advance(&mut b, DT);
            steps += 1;
        }
        k += 1;
        let moon = moon_candidate(&b);
        let parent = moon
            .and_then(|i| find_parent(&b, i))
            .map(|h| (h, b.name[h].clone()));
        let tracers = (0..b.len())
            .filter(|&i| !b.dead[i] && b.origin[i].is_rubble())
            .count();
        let tracer_mass: f64 = (0..b.len())
            .filter(|&i| !b.dead[i] && b.origin[i].is_rubble())
            .map(|i| b.m[i])
            .sum();
        let earth = b
            .name
            .iter()
            .position(|n| n.as_deref() == Some("Earth"))
            .filter(|&i| !b.dead[i]);
        let (m, a_re, ecc) = match (moon, &parent) {
            (Some(i), Some((h, _))) => {
                let o = orbit_info(&b, i, *h);
                (b.m[i], o.semi_major / R_EARTH_GM, o.ecc)
            }
            _ => (0.0, 0.0, 0.0),
        };
        let bound_left: f64 = earth
            .map(|e| {
                (0..b.len())
                    .filter(|&i| {
                        !b.dead[i]
                            && Some(i) != moon
                            && b.origin[i] == BodyOrigin::ImpactDebris
                            && orbit_info(&b, i, e).bound
                    })
                    .map(|i| b.m[i])
                    .sum()
            })
            .unwrap_or(0.0);
        let day = earth.map(|e| spin_period_s(&b, e) / 3600.0).unwrap_or(0.0);
        let mut census: Vec<(f64, f64, f64)> = Vec::new();
        for i in 0..b.len() {
            if b.dead[i] || !b.origin[i].is_rubble() {
                continue;
            }
            let Some(h) = b.parent_cache.get(i).copied().flatten() else {
                continue;
            };
            if !matches!(b.kind[h], BodyKind::Planet | BodyKind::DwarfPlanet) {
                continue;
            }
            let o = orbit_info(&b, i, h);
            if o.bound {
                census.push((b.m[i] / 0.0123, o.semi_major / R_EARTH_GM, o.ecc));
            }
        }
        census.sort_by(|a, c| c.0.total_cmp(&a.0));
        let top = census
            .iter()
            .take(5)
            .map(|(m, a, e)| format!("{m:.2}L@{a:.1}Re(e{e:.2})"))
            .collect::<Vec<_>>()
            .join(" ");
        println!(
            "+{:>7} steps (k {k:>2}): t {:>6.2} yr (gas {:.1}), Moon {:.3} lunar at {:.2} R_E e {:.3}, parent {:?}, tracers {} ({:.2} lunar), bound left {:.3} lunar, Earth day {:.2} h, n {}",
            steps,
            years(b.time),
            years(gas_end),
            m / 0.0123,
            a_re,
            ecc,
            parent.map(|p| p.1.clone()),
            tracers,
            tracer_mass / 0.0123,
            bound_left / 0.0123,
            day,
            b.len()
        );
        println!("    clumps: {top}");
        if b.time >= t_end || steps >= 400_000 {
            break;
        }
    }
}
