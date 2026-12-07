//! Collision-outcome matrix: a deterministic sweep over mass ratio, approach
//! speed (in escape-speed units) and impact parameter. Prints one row per case
//! and an FNV fingerprint of the whole table, so a change to the impact model
//! shows up as a readable diff instead of a test failure without context.
//!
//! The same fixture is used by `physics::tests::collisions` to pin the matrix
//! in the fast suite; this example is the tool used to calibrate it.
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
    b
}

fn main() {
    let mut hash: u64 = 1469598103934665603;
    let mut mix = |v: f64| {
        hash = (hash ^ v.to_bits()).wrapping_mul(1099511628211);
    };
    println!(
        "{:>6} {:>6} {:>6} {:>5} {:>3} {:>4} {:>4} {:>9} {:>9} {:>8} {:>8}",
        "m_big", "m_sml", "ratio", "b", "n", "imp", "hr", "ejected", "disk", "m_rem", "spin"
    );
    for &(m_big, m_small) in &[(1.0, 0.0123), (1.0, 0.107), (1.0, 1.0), (10.0, 1.0)] {
        for &ratio in &[0.3, 0.5, 0.7, 0.9, 1.1, 1.5, 2.5] {
            for &bb in &[0.0, 0.3, 0.6, 0.8, 0.95] {
                let mut b = pair(m_big, m_small, ratio, bb);
                let pre_mass: f64 = b.m.iter().take(b.len()).sum();
                advance(&mut b, DT);
                let post_mass: f64 = (0..b.len()).map(|i| b.m[i]).sum();
                let m_rem = b.m[0];
                let spin = b.spin_mag(0);
                let cap = breakup_spin(b.m[0], b.r[0], b.bulk_density[0].max(1.0));
                println!(
                    "{:>6} {:>6} {:>6.2} {:>5.2} {:>3} {:>4} {:>4} {:>9.3e} {:>9.3e} {:>8.4} {:>8.3}",
                    m_big,
                    m_small,
                    ratio,
                    bb,
                    b.len(),
                    b.stats.impacts,
                    b.stats.hit_runs,
                    b.stats.ejected_mass,
                    b.stats.disk_mass,
                    m_rem,
                    if cap > 0.0 { spin / cap } else { 0.0 }
                );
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
    println!("collision matrix hash = {hash:016x}");
}
