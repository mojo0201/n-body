//! Collision-path throughput probe: a cold belt plus a fast crossing impactor.
//!
//! Usage:
//!   cargo run --release --example perf_collisions            # default 1 000 belt bodies
//!   cargo run --release --example perf_collisions -- 4000    # heavier belt
//!
//! Prints the mean wall time per `advance` step and the merged/ejected counts,
//! so a broad- or narrow-phase regression is visible as a number, not a vibe.
//! The body count includes the star and the impactor.
use nbody_rust::physics::*;
use std::time::Instant;

fn main() {
    let belt: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1000);
    let steps: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    let mut b = Bodies::with_capacity(belt + 3);
    b.push(0.0, 0.0, 0.0, 0.0, M_SUN_ME, BodyKind::Star);
    // A ring of small bodies on near-circular orbits.
    for k in 0..belt {
        let r = 0.8 + 0.6 * (k as f64) / (belt.max(1) as f64);
        let v = (G * M_SUN_ME / r).sqrt();
        b.push(r, 0.0, 0.0, v, 1e-6, BodyKind::Planet);
    }
    // A planet and a fast impactor crossing its orbit: the collision path
    // actually runs, and the impactor is heavy enough to reach contact.
    let rp = 1.1;
    let vp = (G * M_SUN_ME / rp).sqrt();
    b.push(rp, 0.0, 0.0, vp, 1.0, BodyKind::Planet);
    b.push(rp - 0.12, 0.0, 1.4 * vp, 0.3 * vp, 0.2, BodyKind::Planet);

    let t0 = Instant::now();
    for _ in 0..steps {
        advance(&mut b, DT);
    }
    let per = t0.elapsed().as_secs_f64() / steps as f64;
    println!(
        "bodies={} steps={} {:.3} ms/step {:.1} ns/body/step merges={} ejected={:.3} ME",
        b.len(),
        steps,
        per * 1e3,
        per * 1e9 / b.len().max(1) as f64,
        b.stats.merges,
        b.stats.ejected_mass
    );
}
