//! Collision-outcome matrix: a deterministic sweep over mass ratio, approach
//! speed (in escape-speed units) and impact parameter. Prints one row per case
//! and an FNV fingerprint of the whole table, so a change to the impact model
//! shows up as a readable diff instead of a test failure without context.
//!
//! The same fixture is used by `physics::tests::collisions` to pin the matrix
//! in the fast suite; this example is the tool used to calibrate it.
//!
//! Usage:
//!   cargo run --example collision_matrix              # compact table
//!   cargo run --example collision_matrix -- --dense   # fine ratio/b grid
//!   cargo run --example collision_matrix -- --csv     # one CSV row per case
//!   cargo run --example collision_matrix -- --json    # one JSON object per case
//!
//! `b_inf` is the asymptotic impact parameter (`b_contact · ratio / sqrt(ratio²
//! − 1)` for an unbound encounter), which is the convention the published
//! outcome maps use. The compact table omits it when the encounter is bound.
use nbody_rust::physics::*;

/// Two overlapping planets with a given relative speed ratio and impact
/// parameter (same construction as the test fixture).
fn pair(m_big: f64, m_small: f64, ratio: f64, bb: f64) -> Bodies {
    let mut b = Bodies::with_capacity(8);
    let big = b.push(0.0, 0.0, 0.0, 0.0, m_big, BodyKind::Planet);
    let small = b.push(0.0, 0.0, 0.0, 0.0, m_small, BodyKind::Planet);
    let rr = b.contact_r(big) + b.contact_r(small);
    let v_esc = (2.0 * G * (m_big + m_small) / rr).sqrt();
    let d = bb * rr;
    let s = (rr * rr - d * d).sqrt();
    b.x[small] = -s * 0.999;
    b.y[small] = d * 0.999;
    b.vx[small] = ratio * v_esc;
    b._px[small] = b.x[small];
    b._py[small] = b.y[small];
    b._pvx[small] = b.vx[small];
    b._pvy[small] = b.vy[small];
    // The two bodies start inside each other's contact sphere, so their mutual
    // gravity over a full base step would kick them to an enormous relative
    // speed before the collision pass sees them. Give them a fine rung so the
    // first sub-step resolves the contact with the physical approach velocity.
    b.dtl[big] = DT / 256.0;
    b.dtl[small] = DT / 256.0;
    b
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dense = args.iter().any(|a| a == "--dense");
    let json = args.iter().any(|a| a == "--json");
    let csv = args.iter().any(|a| a == "--csv");
    let ratios: Vec<f64> = if dense {
        (2..=30).map(|k| k as f64 * 0.1).collect()
    } else {
        vec![0.3, 0.5, 0.7, 0.9, 1.1, 1.5, 2.5]
    };
    let bs: Vec<f64> = if dense {
        (0..=20).map(|k| k as f64 * 0.05).collect()
    } else {
        vec![0.0, 0.3, 0.6, 0.8, 0.95]
    };

    let mut hash: u64 = 1469598103934665603;
    let mut mix = |v: f64| {
        hash = (hash ^ v.to_bits()).wrapping_mul(1099511628211);
    };
    if !json && !csv {
        println!(
            "{:>6} {:>6} {:>6} {:>5} {:>6} {:>9} {:>9} {:>8} {:>8} {:>3} {:>4} {:>4}",
            "m_big",
            "m_sml",
            "ratio",
            "b",
            "b_inf",
            "ejected",
            "disk",
            "lr",
            "spin",
            "n",
            "imp",
            "hr"
        );
    }
    for &(m_big, m_small) in &[(1.0, 0.0123), (1.0, 0.107), (1.0, 1.0), (10.0, 1.0)] {
        for &ratio in &ratios {
            for &bb in &bs {
                let mut b = pair(m_big, m_small, ratio, bb);
                let pre_mass: f64 = b.m.iter().take(b.len()).sum();
                advance(&mut b, DT);
                let post_mass: f64 = (0..b.len()).map(|i| b.m[i]).sum();
                let mtot = m_big + m_small;
                let m_rem = b.m[0];
                let lr = m_rem / mtot;
                let spin = b.spin_mag(0);
                let cap = breakup_spin(b.m[0], b.r[0], b.bulk_density[0].max(1.0));
                let spin_frac = if cap > 0.0 { spin / cap } else { 0.0 };
                // The literature quotes the asymptotic impact parameter. For a
                // hyperbolic encounter h = b_contact · rr · v_contact is
                // conserved, so b∞ = b · v_contact / v∞ = b · ratio / sqrt(ratio²−1).
                let b_inf = if ratio > 1.0 {
                    bb * ratio / (ratio * ratio - 1.0).sqrt()
                } else {
                    f64::NAN
                };
                if json {
                    let b_inf_json = if b_inf.is_finite() {
                        b_inf.to_string()
                    } else {
                        "null".to_string()
                    };
                    println!(
                        "{{\"m_big\":{m_big},\"m_small\":{m_small},\"ratio\":{ratio},\
                         \"b\":{bb},\"b_inf\":{b_inf_json},\"n\":{},\"merges\":{},\"impacts\":{},\
                         \"hit_runs\":{},\"bounces\":{},\"ejected\":{},\"disk\":{},\
                         \"lr\":{lr},\"spin_frac\":{spin_frac}}}",
                        b.len(),
                        b.stats.merges,
                        b.stats.impacts,
                        b.stats.hit_runs,
                        b.stats.bounces,
                        b.stats.ejected_mass,
                        b.stats.disk_mass
                    );
                } else if csv {
                    println!(
                        "{m_big},{m_small},{ratio},{bb},{},{},{},{},{},{},{},{},{lr},{spin_frac}",
                        fmt(b_inf),
                        b.stats.ejected_mass,
                        b.stats.disk_mass,
                        b.len(),
                        b.stats.merges,
                        b.stats.impacts,
                        b.stats.hit_runs,
                        b.stats.bounces
                    );
                } else {
                    println!(
                        "{:>6} {:>6} {:>6.2} {:>5.2} {:>6} {:>9.3e} {:>9.3e} {:>8.4} {:>8.3} {:>3} {:>4} {:>4}",
                        m_big,
                        m_small,
                        ratio,
                        bb,
                        fmt(b_inf),
                        b.stats.ejected_mass,
                        b.stats.disk_mass,
                        lr,
                        spin_frac,
                        b.len(),
                        b.stats.impacts,
                        b.stats.hit_runs
                    );
                }
                for v in [
                    m_big,
                    m_small,
                    ratio,
                    bb,
                    b.len() as f64,
                    b.stats.merges as f64,
                    b.stats.impacts as f64,
                    b.stats.hit_runs as f64,
                    b.stats.bounces as f64,
                    b.stats.ejected_mass,
                    b.stats.disk_mass,
                    post_mass - pre_mass,
                    m_rem,
                    spin,
                ] {
                    mix(v);
                }
            }
        }
    }
    if json {
        println!("{{\"hash\":\"{hash:016x}\"}}");
    } else {
        println!("collision matrix hash = {hash:016x}");
    }
}

/// Compact fixed-point rendering for the optional columns (`-` for NaN).
fn fmt(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.3}")
    } else {
        "-".to_string()
    }
}
