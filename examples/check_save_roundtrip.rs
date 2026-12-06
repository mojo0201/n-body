use nbody_rust::physics::*;
fn hash(b: &Bodies) -> u64 {
    let mut h: u64 = 1469598103934665603;
    for i in 0..b.len() {
        for v in [
            b.x[i],
            b.y[i],
            b.z[i],
            b.vx[i],
            b.vy[i],
            b.vz[i],
            b.m[i],
            b.r[i],
            b.spin[i],
            b.age_gyr[i],
        ] {
            h = (h ^ v.to_bits()).wrapping_mul(1099511628211);
        }
        h = (h ^ b.id[i] ^ ((b.rung[i] as u64) << 40)).wrapping_mul(1099511628211);
    }
    for f in &b.dust_fields {
        for g in &f.grains {
            for v in [g.x, g.y, g.z, g.vx, g.mass] {
                h = (h ^ v.to_bits()).wrapping_mul(1099511628211);
            }
        }
    }
    h = (h ^ b.time.to_bits() ^ b.stats.steps).wrapping_mul(1099511628211);
    h ^ (b.events.len() as u64) ^ ((b.dust_fields.len() as u64) << 32)
}
fn main() {
    nbody_rust::physics::set_early_evolution(false);
    let mut b = Bodies::with_capacity(5000);
    spawn_random_systems(&mut b, 80, 9, 3);
    for _ in 0..300 {
        advance(&mut b, DT);
    }
    let app = AppSave {
        cam: [1.0, 2.0],
        cam_z: 0.5,
        yaw: 0.3,
        pitch: 0.4,
        zoom: 2.0,
        speed: 1.0,
        paused: false,
        seed: "abc".into(),
        body_count: 80,
        preset: "random".into(),
        systems: 3,
        library_preset: None,
        scenario: None,
        selected: None,
        follow: false,
        show_orbits: true,
        show_debris_orbits: false,
        aging_mult: 1.0,
        physical_mode: None,
        gas_disk: None,
        disk_drag: None,
        early_evolution: None,
        inclination_scale: None,
    };
    let file = capture_save(&b, app).unwrap();
    let mut c = Bodies::with_capacity(10);
    restore_save(&mut c, &file).unwrap();
    println!(
        "n={} grains={} before={:016x} after={:016x} same_state={}",
        b.len(),
        b.dust_fields.iter().map(|f| f.grains.len()).sum::<usize>(),
        hash(&b),
        hash(&c),
        hash(&b) == hash(&c)
    );
    assert_eq!(hash(&b), hash(&c), "round trip changed the state");
    // Bad files must be refused and leave the target unchanged.
    let mut bad = file.clone();
    bad.format = "nope".into();
    let before = hash(&c);
    let refused = restore_save(&mut c, &bad).is_err();
    println!(
        "bad format refused={} unchanged={}",
        refused,
        hash(&c) == before
    );
    assert!(refused && hash(&c) == before, "bad format must be refused");
    let mut bad2 = file.clone();
    bad2.sim.bodies[0].x = f64::NAN;
    let refused = restore_save(&mut c, &bad2).is_err();
    println!("nan refused={} unchanged={}", refused, hash(&c) == before);
    assert!(refused && hash(&c) == before, "a NaN body must be refused");
    let mut bad3 = file.clone();
    if let Some(d) = bad3.sim.dust.get_mut(0) {
        d.primary = 1_000_000;
    }
    let refused = restore_save(&mut c, &bad3).is_err();
    println!("dust primary refused={}", refused);
    assert!(
        refused || bad3.sim.dust.is_empty(),
        "a bad dust primary must be refused"
    );
}
