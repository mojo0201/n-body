//! Probe the app's natural Moon path: the live Theia impact, then pebble
//! accretion from the resolved circumplanetary disk until the isolation-mass
//! completion. Prints the Moon mass, parent, tracer count and bound-leftover
//! mass every 5 000 steps so the timeline and the completion trigger stay
//! calibrated.
use nbody_rust::physics::scenarios::find_scenario;
use nbody_rust::physics::*;

fn years(t: f64) -> f64 {
    t * time_unit_s() / (365.25 * 86_400.0)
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
        "impact after {steps} steps: t {:.2} yr, gas until {:.1} yr, n {}, disk tracers {}",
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

    // Run through the whole gas era (the physical lifetime is now
    // mass/vapour-scaled, tens of years) and a little past it, so the natural
    // completion and its leftover budget are visible.
    for k in 0..40 {
        for _ in 0..5_000 {
            advance(&mut b, DT);
        }
        let moon = (0..b.len()).find(|&i| b.name[i].as_deref() == Some("Moon"));
        let parent = moon
            .and_then(|i| find_parent(&b, i))
            .map(|h| (b.name[h].clone(), b.m[h]));
        let tracers = (0..b.len())
            .filter(|&i| !b.dead[i] && b.origin[i].is_rubble())
            .count();
        let m = moon.map(|i| b.m[i]).unwrap_or(0.0);
        let earth = b
            .name
            .iter()
            .position(|n| n.as_deref() == Some("Earth"))
            .filter(|&i| !b.dead[i]);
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
        println!(
            "+{:>7} steps: t {:>7.1} yr (gas {:.1}), Moon {:.3} lunar, parent {:?}, tracers {}, bound left {:.4} lunar, n {}",
            (k + 1) * 5_000,
            years(b.time),
            years(b.disk_gas_until),
            m / 0.0123,
            parent,
            tracers,
            bound_left / 0.0123,
            b.len()
        );
        if b.disk_gas_until == 0.0 {
            break;
        }
    }
}
