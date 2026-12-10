//! Tidal dissipation via the equilibrium tide model.
//!
//! A close-in planet raises a tidal bulge on its host. Because the bulge
//! lags the planet's position (for a host rotating slower than the orbit),
//! the pair loses orbital energy to heat: the orbit shrinks, circularizes,
//! and the host's spin absorbs the shed orbital angular momentum. A host
//! rotating faster than the orbit reverses the sign and the planet spirals
//! outward instead.
//!
//! The friction rate for a star–planet pair is (Hut 1981)
//!
//! ```text
//! 1/t_f = (9/2) · (k₂/Q) · q(1+q) · (R/a)⁵ · n
//! ```
//!
//! with q = m_planet/m_host and n the mean motion. On a circular orbit the
//! semimajor axis evolves as
//!
//! ```text
//! da/dt = −a · (1/t_f) · (1 − Ω_host/n)
//! ```
//!
//! which is inward decay when Ω_host ≪ n and outward migration when
//! Ω_host > n. Total angular momentum is conserved: whatever the orbit
//! loses is added to the host's spin.
//!
//! Tides act in both directions on each bound pair: the bulge a body raises
//! on its parent (host or planet) and the bulge its parent raises on it.
//! The second one despins planets and moons toward synchronous rotation
//! (tidal locking), circularizes orbits, and — for star–star pairs —
//! circularizes close binaries during the run. Planet and moon spin is the
//! `spin` angular momentum, initialized lazily to a ~10 h (giants) or 24 h
//! (others) day the first time the body is seen. Spin transfer is capped at
//! the synchronous value so a light planet cannot overshoot corotation.
//! `tidal_heating_w` gives the Peale (1979) dissipation of an eccentric,
//! synchronously rotating body, for display.

use super::*;

/// Tidal Love number of a main-sequence star.
pub const TIDAL_K2_STAR: f64 = 0.03;

/// Physical tidal quality factor of a main-sequence star. The effective
/// rate uses `TIDAL_Q_STAR / TIDAL_BOOST`.
pub const TIDAL_Q_STAR: f64 = 1e6;

/// Multiplier on the tidal dissipation rate, analogous to `PR_DRAG_BOOST`.
///
/// At the default value the effective quality factor is 1 — i.e. tides
/// run 10⁶× faster than the physical value. That puts a hot Jupiter at
/// 0.02 AU on a decay timescale of a few ×10⁴ time units, which is
/// visible within a simulation session instead of the physical few ×10⁹
/// tu (~Gyr). Lower for physical rates, raise for a faster demo.
pub const TIDAL_BOOST: f64 = 1e6;

/// Maximum semimajor axis, in units of the host radius, at which tides
/// are applied. The rate scales as a⁻⁵, so beyond ~50 R∗ it is negligible;
/// this cap keeps the loop focused on the hot inner orbits.
pub const TIDAL_MAX_RADII: f64 = 50.0;

/// Ceiling on the fractional velocity change per step, so a single step
/// on a very tight orbit cannot destabilize the integrator.
const TIDAL_MAX_FRAC: f64 = 0.05;

/// Eccentricity tide (Hut 1981, small e): with `rate` the orbit's
/// `(1/a)|da/dt|` per unit `(1 − Ω/n)`, the eccentricity evolves as
/// `(1/e) de/dt = −(27/6) · rate · (1 − (11/18) Ω/n)`. The tide applies it by
/// damping the radial velocity, and damping `v_r` at a rate `g` gives
/// `(1/e) de/dt = −g/2`, so `g = 9 · rate · (1 − (11/18) Ω/n)`.
///
/// The orbit term's `(1 − Ω/n)` used to scale the radial damping as well, and
/// that is wrong both ways. A synchronously rotating satellite (Ω = n) got no
/// circularising tide at all, although its radial tide is what circularises
/// it. A host spinning faster than the orbit amplified `v_r` by `Ω/n − 1`
/// instead of `(11/18) Ω/n − 1`, with nothing to oppose it. Together they
/// pumped the newborn Moon from e ≈ 0.05 to 0.6 in a few centuries; Earth's
/// 3.7 h spin is ~4× the Moon's mean motion at 4.7 R⊕.
const TIDE_E_RATE: f64 = 9.0;
const TIDE_E_SPIN: f64 = 11.0 / 18.0;

/// Moment-of-inertia coefficient `k` in `I = k·M·R²`. A uniform sphere is
/// 0.4; real main-sequence stars are closer to 0.1 (radiative core plus
/// convective envelope). The remaining variants are rough but plausible.
#[inline]
fn inertia_factor(kind: BodyKind) -> f64 {
    match kind {
        BodyKind::Star => 0.1,
        BodyKind::BrownDwarf => 0.15,
        BodyKind::WhiteDwarf => 0.2,
        BodyKind::NeutronStar => 0.3,
        BodyKind::BlackHole => 0.5, // unphysical, but avoids div-by-zero
        BodyKind::Planet | BodyKind::DwarfPlanet => 0.3,
    }
}

/// Love number over quality factor for rocky / icy planets and moons in the
/// accelerated demo mode (and the spawner's despinning proxy).
pub const TIDAL_K2_Q_ROCKY: f64 = 0.3 / 100.0;

/// Effective `k2/Q` of a rocky planet in **physical** mode, calibrated to the
/// present lunar recession (3.8 cm/yr at the Moon's 60.3 R⊕ orbit with Earth's
/// 24 h spin). It is much smaller than the seismic `0.3/12` because the ocean's
/// response and the present lunar orbit make the effective dissipation lower;
/// the spawner's despinning proxy keeps [`TIDAL_K2_Q_ROCKY`] so seeded systems
/// do not change.
pub const TIDAL_K2_Q_ROCKY_PHYSICAL: f64 = 0.000_636;
/// Love number over quality factor for gas giants.
pub const TIDAL_K2_Q_GIANT: f64 = 0.5 / 1e5;
/// Extra boost, relative to `tidal_boost()`, for tides raised in planets
/// (1e-2 of the stellar boost: planets are far more dissipative than stars).
const PLANET_BOOST_REL: f64 = 1e-2;
/// Planets of at least this mass (M⊕) get the gas-giant k₂/Q.
const GIANT_M_MIN: f64 = 50.0;
/// Smallest body that is given a spin and tidally evolved.
const SPIN_M_MIN: f64 = 0.01;

/// Effective (boosted) `k₂/Q` of body `k`.
fn k2_over_q(b: &Bodies, k: usize) -> f64 {
    match b.kind[k] {
        BodyKind::Planet | BodyKind::DwarfPlanet => {
            let base = if b.m[k] >= GIANT_M_MIN {
                TIDAL_K2_Q_GIANT
            } else if physical_mode() {
                // Calibrated to the observed lunar recession; see the constant.
                TIDAL_K2_Q_ROCKY_PHYSICAL
            } else {
                TIDAL_K2_Q_ROCKY
            };
            base * if physical_mode() {
                1.0
            } else {
                TIDAL_BOOST * PLANET_BOOST_REL
            }
        }
        _ => TIDAL_K2_STAR / TIDAL_Q_STAR * tidal_boost(),
    }
}

/// Spin angular momentum of a rigid body of `kind`, mass `m` (internal units),
/// radius `r` (Gm) and rotation period `period_s`, in sim units.
///
/// Shared by the lazy planet birth day (`initial_planet_spin`) and the
/// neutron-star birth spin, so "a period" means the same thing for either.
/// Returns 0 for a non-positive or non-finite period.
pub fn spin_for_period(kind: BodyKind, m: f64, r: f64, period_s: f64) -> f64 {
    if !(period_s > 0.0) || !period_s.is_finite() {
        return 0.0;
    }
    let omega = std::f64::consts::TAU / (period_s / time_unit_s());
    inertia_factor(kind) * m * r * r * omega
}

/// Rotation period in seconds implied by body `i`'s spin: `P = 2π I / L`.
///
/// Inverse of `spin_for_period`. Returns `INFINITY` for a body that has never
/// been spun (spin zero, or a degenerate radius), which `class_name` reads as
/// "not a pulsar" without needing a separate guard.
pub fn spin_period_s(b: &Bodies, i: usize) -> f64 {
    let spin = b.spin_mag(i);
    let inertia = inertia_factor(b.kind[i]) * b.m[i] * b.r[i] * b.r[i];
    if !(spin > 0.0) || !spin.is_finite() || !(inertia > 0.0) {
        return f64::INFINITY;
    }
    std::f64::consts::TAU * inertia * time_unit_s() / spin
}

/// Spin angular momentum of a planet with a day of `hours`, in sim units.
fn initial_planet_spin(m: f64, r: f64, hours: f64) -> f64 {
    spin_for_period(BodyKind::Planet, m, r, hours * 3600.0)
}

/// Unit vector, or `None` for a zero/non-finite one.
fn unit_vec(v: [f64; 3]) -> Option<[f64; 3]> {
    let len = v[0].hypot(v[1]).hypot(v[2]);
    if len.is_finite() && len > 0.0 {
        Some([v[0] / len, v[1] / len, v[2] / len])
    } else {
        None
    }
}

/// A planet's birth spin vector: its stored pole when it has one, otherwise
/// the reference +z axis. The scalar `initial_planet_spin` remains the
/// magnitude, so a tilted planet now starts rotating about its true axis
/// instead of about +z.
fn initial_planet_spin_vec(b: &Bodies, i: usize, hours: f64) -> [f64; 3] {
    let mag = initial_planet_spin(b.m[i], b.r[i], hours);
    let axis = b.pole[i].and_then(unit_vec).unwrap_or([0.0, 0.0, 1.0]);
    [mag * axis[0], mag * axis[1], mag * axis[2]]
}

/// Unit orbital angular-momentum direction of `child` about `host`.
fn orbit_normal(b: &Bodies, host: usize, child: usize) -> [f64; 3] {
    let r = [
        b.x[child] - b.x[host],
        b.y[child] - b.y[host],
        b.z[child] - b.z[host],
    ];
    let v = [
        b.vx[child] - b.vx[host],
        b.vy[child] - b.vy[host],
        b.vz[child] - b.vz[host],
    ];
    unit_vec([
        r[1] * v[2] - r[2] * v[1],
        r[2] * v[0] - r[0] * v[2],
        r[0] * v[1] - r[1] * v[0],
    ])
    .unwrap_or([0.0, 0.0, 1.0])
}

/// Tidal dissipation in watts of body `j` raised by its parent `host`
/// (Peale 1979, synchronous rotation): Ė = (21/2)(k₂/Q) G M_h² R⁵ n e² / a⁶.
/// Uses the calibrated *physical* `k₂/Q` (no boost) and SI units, independent
/// of the simulation's G. Returns 0 for unbound or circular orbits.
pub fn tidal_heating_w(b: &Bodies, j: usize, host: usize) -> f64 {
    if !matches!(b.kind[j], BodyKind::Planet | BodyKind::DwarfPlanet) {
        return 0.0;
    }
    let o = orbit_info(b, j, host);
    if !o.bound || !o.semi_major.is_finite() || o.semi_major <= 0.0 {
        return 0.0;
    }
    let k2q = if b.m[j] >= GIANT_M_MIN {
        TIDAL_K2_Q_GIANT
    } else {
        TIDAL_K2_Q_ROCKY_PHYSICAL
    };
    let a = o.semi_major * LEN_KM * 1e3;
    let r = b.r[j] * LEN_KM * 1e3;
    let mh = b.m[host] * MASS_KG;
    let n = (G_SI * (mh + b.m[j] * MASS_KG) / (a * a * a)).sqrt();
    let e = o.ecc.clamp(0.0, 0.99);
    10.5 * k2q * G_SI * mh * mh * r.powi(5) * n * e * e / a.powi(6)
}

/// Seconds in a Julian gigayear.
const GYR_S: f64 = 3.155_76e16;

/// Despinning e-folds a body must have had for the spawner to call it locked:
/// after three e-folds the spin is within 5 % of corotation.
const LOCK_E_FOLDS: f64 = 3.0;

/// The spin a body is given if nobody sets one: a 10 h day for giants, 24 h
/// for everything else (the same lazy default `tidal_dissipation` applies).
fn default_spin(b: &Bodies, i: usize) -> f64 {
    let hours = if b.m[i] >= GIANT_M_MIN { 10.0 } else { 24.0 };
    initial_planet_spin(b.m[i], b.r[i], hours)
}

/// Spin angular momentum that puts `child` into corotation with its orbit
/// about `host` (Ω = n), in sim units. `a_gm` is the semi-major axis in Gm.
pub fn corotation_spin(b: &Bodies, host: usize, child: usize, a_gm: f64) -> f64 {
    let n = (G * (b.m[host] + b.m[child]) / (a_gm * a_gm * a_gm)).sqrt();
    inertia_factor(b.kind[child]) * b.m[child] * b.r[child] * b.r[child] * n
}

/// Put body `i` into synchronous rotation with its orbit about `host`.
///
/// A body assembled inside a circumplanetary disk is expected to be in (or
/// near) synchronous rotation. The lock is load-bearing for both Moon paths:
/// `tides` raises a tide on the child by the parent, and a *sub*-synchronous
/// child (the lazy 24 h day `tidal_dissipation` gives a zero-spin planet) makes
/// that term drag the orbit inward. The staged `MoonEmbryo` and the live path's
/// named rubble "Moon" both need this.
pub(super) fn set_synchronous_spin(b: &mut Bodies, i: usize, host: usize) {
    let (dx, dy, dz) = (b.x[i] - b.x[host], b.y[i] - b.y[host], b.z[i] - b.z[host]);
    let r = dx.hypot(dy).hypot(dz);
    if !(r > 0.0) {
        return;
    }
    let mu = G * (b.m[host] + b.m[i]);
    let period_s = std::f64::consts::TAU * (r * r * r / mu).sqrt() * time_unit_s();
    let spin = spin_for_period(b.kind[i], b.m[i], b.r[i], period_s);
    // Along the orbital angular momentum, so the rotation is prograde.
    let (hx, hy, hz) = (
        dy * b.vz[i] - dz * b.vy[i],
        dz * b.vx[i] - dx * b.vz[i],
        dx * b.vy[i] - dy * b.vx[i],
    );
    let hn = hx.hypot(hy).hypot(hz);
    if hn > 0.0 {
        b.set_spin_vec(i, [spin * hx / hn, spin * hy / hn, spin * hz / hn]);
    }
}

/// Put body `sat` on a circular, prograde orbit about `host` in its current
/// orbital plane, optionally re-placing it at `target_r` (Gm).
///
/// This is the sub-grid "the gas disk delivers the Moon at its inner edge"
/// operation shared by the staged Moon completion and the live-path guard.
/// Conservation and bookkeeping:
///
/// * the relative velocity is set to the circular value and the host takes the
///   opposite momentum, so linear momentum is kept;
/// * a position move is shared by the pair in proportion to mass, so the pair's
///   centre of mass is kept (the host's own orbit shifts only by
///   `m_sat/m_host` of the move);
/// * the pair-relative angular momentum difference is handed to the host's
///   spin, the sub-grid stand-in for the disk's torque (the same convention as
///   `circularise_moon` in `scenarios.rs`);
/// * the satellite is put into synchronous rotation.
///
/// The caller owns the energy ledger (`mark_energy`/`settle_energy`).
pub(super) fn circularise_about(
    b: &mut Bodies,
    host: usize,
    sat: usize,
    target_r: Option<f64>,
) -> bool {
    if host >= b.len() || sat >= b.len() || host == sat || b.dead[host] || b.dead[sat] {
        return false;
    }
    let (mx, my, mz) = (
        b.x[sat] - b.x[host],
        b.y[sat] - b.y[host],
        b.z[sat] - b.z[host],
    );
    let r0 = mx.hypot(my).hypot(mz);
    if !(r0 > 0.0) {
        return false;
    }
    let (dvx, dvy, dvz) = (
        b.vx[sat] - b.vx[host],
        b.vy[sat] - b.vy[host],
        b.vz[sat] - b.vz[host],
    );
    // Prograde circular direction in the satellite's current orbital plane.
    let (hx, hy, hz) = (
        my * dvz - mz * dvy,
        mz * dvx - mx * dvz,
        mx * dvy - my * dvx,
    );
    let hn = hx.hypot(hy).hypot(hz);
    if !(hn > 0.0) {
        return false;
    }
    let (uhx, uhy, uhz) = (hx / hn, hy / hn, hz / hn);
    let (rx, ry, rz) = (mx / r0, my / r0, mz / r0);
    let (cx, cy, cz) = (
        uhy * rz - uhz * ry,
        uhz * rx - uhx * rz,
        uhx * ry - uhy * rx,
    );
    let cn = cx.hypot(cy).hypot(cz);
    if !(cn > 0.0) {
        return false;
    }
    let l_before = super::collisions::pair_rel_l_vec(b, host, sat);
    // Re-place the satellite (and only the mass-ratio part of the host) so the
    // pair's centre of mass is preserved.
    let r1 = match target_r {
        Some(t) if t.is_finite() && t > r0 => t,
        _ => r0,
    };
    if r1 > r0 {
        let s = r1 / r0 - 1.0;
        let (sx, sy, sz) = (mx * s, my * s, mz * s);
        let ratio = b.m[sat] / b.m[host].max(1e-30);
        b.x[sat] += sx;
        b.y[sat] += sy;
        b.z[sat] += sz;
        b._px[sat] = b.x[sat];
        b._py[sat] = b.y[sat];
        b._pz[sat] = b.z[sat];
        b.x[host] -= sx * ratio;
        b.y[host] -= sy * ratio;
        b.z[host] -= sz * ratio;
        b._px[host] = b.x[host];
        b._py[host] = b.y[host];
        b._pz[host] = b.z[host];
    }
    let v_circ = (G * (b.m[host] + b.m[sat]) / r1).sqrt();
    let (tx, ty, tz) = (v_circ * cx / cn, v_circ * cy / cn, v_circ * cz / cn);
    let (kx, ky, kz) = (tx - dvx, ty - dvy, tz - dvz);
    b.vx[sat] += kx;
    b.vy[sat] += ky;
    b.vz[sat] += kz;
    let ratio = b.m[sat] / b.m[host].max(1e-30);
    b.vx[host] -= kx * ratio;
    b.vy[host] -= ky * ratio;
    b.vz[host] -= kz * ratio;
    set_synchronous_spin(b, sat, host);
    let l_after = super::collisions::pair_rel_l_vec(b, host, sat);
    b.add_spin_vec(
        host,
        [
            l_before[0] - l_after[0],
            l_before[1] - l_after[1],
            l_before[2] - l_after[2],
        ],
    );
    true
}

/// Tidal despinning time of `child` by `host`, in Gyr.
///
/// The equilibrium tide exerts the torque `N = (3/2)(k₂/Q) G M_h² R⁵ / a⁶`
/// (Goldreich & Soter 1966), so with `L = kM R²Ω` the spin decays on
/// `τ = L/N` = `Ω k M a⁶ / ((3/2)(k₂/Q) G M_h² R³)`. Both are evaluated in
/// simulation units, which is why only `G` (not `G_SI`) appears.
///
/// Uses the spawner's conservative proxy [`TIDAL_K2_Q_ROCKY`] (no
/// `TIDAL_BOOST`), so the answer does not depend on the physical/accelerated
/// switch: a system must spawn the same in both modes. The *live* physical
/// tide uses [`TIDAL_K2_Q_ROCKY_PHYSICAL`], which is calibrated separately to
/// the lunar recession.
pub fn despin_time_gyr(b: &Bodies, host: usize, child: usize, a_gm: f64) -> f64 {
    if a_gm <= 0.0 || !a_gm.is_finite() || b.r[child] <= 0.0 {
        return f64::INFINITY;
    }
    let spin = b.spin_mag(child);
    let l_spin = if spin > 0.0 {
        spin
    } else {
        default_spin(b, child)
    };
    let k2q = if b.m[child] >= GIANT_M_MIN {
        TIDAL_K2_Q_GIANT
    } else {
        TIDAL_K2_Q_ROCKY
    };
    let mh = b.m[host];
    let r = b.r[child];
    // Torque in M⊕·Gm²/tu²; L/N is then a time in tu.
    let torque = 1.5 * k2q * G * mh * mh * r.powi(5) / a_gm.powi(6);
    if !(torque > 0.0) || !l_spin.is_finite() {
        return f64::INFINITY;
    }
    l_spin / torque * time_unit_s() / GYR_S
}

/// Age (Gyr) of the system `i` belongs to: the first ancestor with a known
/// age. A moon's own `age_gyr` is 0, so walking up to the star is what gives
/// it one.
fn system_age_gyr(b: &Bodies, mut i: usize) -> f64 {
    for _ in 0..8 {
        if b.age_gyr[i] > 0.0 {
            return b.age_gyr[i];
        }
        match find_parent(b, i) {
            Some(p) if p != i => i = p,
            _ => break,
        }
    }
    0.0
}

/// Start every planet and moon that its host's tide has had time to despin at
/// corotation (Ω = n), instead of leaving it on the 10 h / 24 h birth day.
///
/// A hot Jupiter is observed to be (pseudo)synchronously rotating: its own
/// tide despins it in years, long before we see it. Leaving it at a 10 h day
/// gives Ω_p ≫ n, and the planet's own tide then pushes the orbit **outward**
/// — under the accelerated planet-tide boost that outward term is of the same
/// order as the stellar tide pulling it in, so the hot Jupiter recedes until
/// it locks and never migrates. Locking it here lets the host's tide do the
/// work it does in reality. The same criterion locks moons (all of which are
/// synchronous) and leaves distant planets supersynchronous, as they are.
///
/// Only `spin == 0.0` bodies are touched: that is the "not initialised yet"
/// sentinel `tidal_dissipation` uses, so a spawner that set a spin itself
/// keeps it. Only spawned bodies are considered (`BodyOrigin::Spawned`):
/// belt, Kuiper and debris bodies never read their spin. No RNG is drawn, so
/// seeded systems stay bit-identical.
pub fn lock_despun_planets(b: &mut Bodies) {
    let n = b.len();
    for j in 0..n {
        if b.spin_mag(j) != 0.0 || b.dead[j] {
            continue;
        }
        if !matches!(b.kind[j], BodyKind::Planet | BodyKind::DwarfPlanet) {
            continue;
        }
        if b.m[j] < SPIN_M_MIN || !(b.r[j] > 0.0) {
            continue;
        }
        // Belt, Kuiper and debris bodies never use their spin (Yarkovsky's
        // sense comes from the body id), so only spawned planets and moons are
        // worth the parent lookup. This keeps a 200 000-body cluster spawn to
        // O(planets) rather than O(n).
        if b.origin[j] != BodyOrigin::Spawned {
            continue;
        }
        let Some(host) = find_parent(b, j) else {
            continue;
        };
        if host >= n || host == j || b.dead[host] {
            continue;
        }
        // A moon's own age is 0, so the walk starts at the host and climbs to
        // the star that way.
        let age = system_age_gyr(b, host);
        if !(age > 0.0) {
            continue;
        }
        let o = orbit_info(b, j, host);
        if !o.bound || !(o.semi_major > 0.0) || !o.semi_major.is_finite() {
            continue;
        }
        if despin_time_gyr(b, host, j, o.semi_major) * LOCK_E_FOLDS < age {
            let n_hat = orbit_normal(b, host, j);
            let mag = corotation_spin(b, host, j, o.semi_major);
            b.set_spin_vec(j, [mag * n_hat[0], mag * n_hat[1], mag * n_hat[2]]);
            if b.pole[j].is_some() {
                b.pole[j] = Some(n_hat);
            }
        }
    }
}

/// Apply equilibrium tides to every bound pair (child `j`, parent `host`):
/// planets and moons about stars or planets, and companion stars or brown
/// dwarfs about their primaries.
pub(super) fn tidal_dissipation(b: &mut Bodies, dt: f64) {
    let n = b.len();
    if n < 2 {
        return;
    }
    // Give every planet a day the first time we see it.
    for j in 0..n {
        if b.spin_mag(j) == 0.0
            && !b.dead[j]
            && matches!(b.kind[j], BodyKind::Planet | BodyKind::DwarfPlanet)
            && b.m[j] >= SPIN_M_MIN
            && b.r[j] > 0.0
        {
            let hours = if b.m[j] >= GIANT_M_MIN { 10.0 } else { 24.0 };
            b.set_spin_vec(j, initial_planet_spin_vec(b, j, hours));
        }
    }

    // A bound orbit satisfies r ≤ 2a, hence a ≥ r/2. So if r exceeds
    // 2·TIDAL_MAX_RADII·R∗, the later `a > TIDAL_MAX_RADII·R∗` test is
    // guaranteed to fire. We compare squared radii to skip the sqrt and
    // vis-viva entirely for the (common) far-out planets.
    const R_EARLY_OUT: f64 = 2.0 * TIDAL_MAX_RADII;
    const R_EARLY_OUT2: f64 = R_EARLY_OUT * R_EARLY_OUT;

    for j in 0..n {
        if b.dead[j]
            || !matches!(
                b.kind[j],
                BodyKind::Planet | BodyKind::Star | BodyKind::BrownDwarf
            )
        {
            continue;
        }
        let Some(host) = b.parent_cache.get(j).copied().flatten() else {
            continue;
        };
        if host >= n || b.dead[host] || host == j {
            continue;
        }
        let host_ok = is_host_kind(b.kind[host])
            || (b.kind[host] == BodyKind::Planet && b.kind[j] == BodyKind::Planet);
        if !host_ok {
            continue;
        }
        let r_host = b.r[host];
        if !(r_host > 0.0) || !r_host.is_finite() {
            continue;
        }
        let dx = b.x[j] - b.x[host];
        let dy = b.y[j] - b.y[host];
        let dz = b.z[j] - b.z[host];
        if dx * dx + dy * dy + dz * dz > R_EARLY_OUT2 * r_host * r_host {
            continue;
        }
        // Tide raised on the parent by the child (the original model)...
        tide_pair(b, dt, j, host, host);
        // ...and the tide raised on the child by the parent: despins and
        // locks planets, circularizes binaries. Not for degenerate parents'
        // children that have no meaningful radius.
        if b.r[j] > 0.0 && b.m[j] >= SPIN_M_MIN {
            tide_pair(b, dt, j, host, j);
        }
    }
}

/// One tidal interaction for the pair (`j` child, `host` parent) where the
/// bulge is raised on body `raised` ∈ {j, host}.
fn tide_pair(b: &mut Bodies, dt: f64, j: usize, host: usize, raised: usize) {
    let r_host = b.r[host];
    let dx = b.x[j] - b.x[host];
    let dy = b.y[j] - b.y[host];
    let dz = b.z[j] - b.z[host];
    let r2 = dx * dx + dy * dy + dz * dz;
    let r = r2.sqrt();
    if r <= r_host {
        return; // already inside the host; collision logic owns this
    }
    let dvx = b.vx[j] - b.vx[host];
    let dvy = b.vy[j] - b.vy[host];
    let dvz = b.vz[j] - b.vz[host];
    let m_host = b.m[host];
    let v2 = dvx * dvx + dvy * dvy + dvz * dvz;
    let Some((a_sma, n_mean)) = tidal_orbit(b, j, host, r, v2) else {
        return;
    };
    let Some(rate) = tidal_rate(b, j, host, raised, a_sma, n_mean) else {
        return;
    };
    let r_raised = if raised == host { r_host } else { b.r[j] };

    // Spin angular velocity of the raised body about its own spin vector.
    let inertia = inertia_factor(b.kind[raised]) * b.m[raised] * r_raised * r_raised;
    let inv_r = 1.0 / r;
    let ux = dx * inv_r;
    let uy = dy * inv_r;
    let uz = dz * inv_r;
    let vr = dvx * ux + dvy * uy + dvz * uz;
    let mu_red = m_host * b.m[j] / (m_host + b.m[j]);
    // Planar pairs keep the original 2D arithmetic so z = 0 runs stay
    // bit-identical. A tilted spin vector forces the 3D branch even when the
    // orbit itself is planar.
    let planar = dz == 0.0 && dvz == 0.0 && b.spin_x[raised] == 0.0 && b.spin_y[raised] == 0.0;
    if planar {
        let omega = if inertia > 0.0 {
            b.spin[raised] / inertia
        } else {
            0.0
        };
        // `b.spin` is signed (positive = counter-clockwise), so the mean motion
        // must be signed too: the sign of the orbital angular momentum gives
        // the sense of the orbit.
        let n_signed = if dx * dvy - dy * dvx >= 0.0 {
            n_mean
        } else {
            -n_mean
        };
        // Decay factor 1 − Ω/n: slow spin → inward, fast spin → outward.
        let mut frac =
            (rate * (1.0 - omega / n_signed) * dt).clamp(-TIDAL_MAX_FRAC, TIDAL_MAX_FRAC);
        let g = (TIDE_E_RATE * rate * (1.0 - TIDE_E_SPIN * omega / n_signed) * dt)
            .clamp(-TIDAL_MAX_FRAC, TIDAL_MAX_FRAC);
        if frac == 0.0 && g == 0.0 {
            return;
        }
        let vt = dvy * ux - dvx * uy;
        // Spin takes the orbit's lost angular momentum,
        // ΔL = ½·frac·μ_red·r·v_t. Cap it so the spin stops at corotation
        // (I·n) instead of overshooting; a light planet has far less spin L
        // than the orbit exchanges per step.
        let mut dl = 0.5 * frac * mu_red * r * vt;
        if inertia > 0.0 && vt.abs() > 1e-30 {
            let l_sync = inertia * n_signed;
            let gap = l_sync - b.spin[raised];
            if dl.abs() > gap.abs() || dl * gap < 0.0 {
                let allowed = if dl * gap > 0.0 { gap } else { 0.0 };
                dl = allowed;
                frac = dl / (0.5 * mu_red * r * vt);
            }
        }
        if frac == 0.0 && g == 0.0 {
            return;
        }
        let new_vr = vr * (1.0 - g);
        let new_vt = vt * (1.0 - 0.5 * frac);
        let (new_dvx, new_dvy, new_dvz) =
            (new_vr * ux - new_vt * uy, new_vr * uy + new_vt * ux, 0.0);
        share_relative_kick(b, j, host, (new_dvx - dvx, new_dvy - dvy, new_dvz - dvz));
        b.spin[raised] += dl;
        return;
    }

    // 3D branch: the orbital angular momentum defines the spin axis. The
    // torque is along `h_hat`, and Ω is the spin component projected on it.
    let h_hat = unit_vec([
        dy * dvz - dz * dvy,
        dz * dvx - dx * dvz,
        dx * dvy - dy * dvx,
    ])
    .unwrap_or([0.0, 0.0, 1.0]);
    let spin = b.spin_vec(raised);
    let omega = if inertia > 0.0 {
        (spin[0] * h_hat[0] + spin[1] * h_hat[1] + spin[2] * h_hat[2]) / inertia
    } else {
        0.0
    };
    let mut frac = (rate * (1.0 - omega / n_mean) * dt).clamp(-TIDAL_MAX_FRAC, TIDAL_MAX_FRAC);
    let g = (TIDE_E_RATE * rate * (1.0 - TIDE_E_SPIN * omega / n_mean) * dt)
        .clamp(-TIDAL_MAX_FRAC, TIDAL_MAX_FRAC);
    if frac == 0.0 && g == 0.0 {
        return;
    }
    let t = [dvx - vr * ux, dvy - vr * uy, dvz - vr * uz];
    let t_mag = t[0].hypot(t[1]).hypot(t[2]);
    let mut dl = 0.5 * frac * mu_red * r * t_mag;
    if inertia > 0.0 && t_mag > 1e-30 {
        let l_sync = inertia * n_mean;
        let along = spin[0] * h_hat[0] + spin[1] * h_hat[1] + spin[2] * h_hat[2];
        let gap = l_sync - along;
        if dl.abs() > gap.abs() || dl * gap < 0.0 {
            let allowed = if dl * gap > 0.0 { gap } else { 0.0 };
            dl = allowed;
            frac = dl / (0.5 * mu_red * r * t_mag);
        }
    }
    if frac == 0.0 && g == 0.0 {
        return;
    }
    let new_vr = vr * (1.0 - g);
    let s = 1.0 - 0.5 * frac;
    let new_dv = [
        new_vr * ux + s * t[0],
        new_vr * uy + s * t[1],
        new_vr * uz + s * t[2],
    ];
    share_relative_kick(
        b,
        j,
        host,
        (new_dv[0] - dvx, new_dv[1] - dvy, new_dv[2] - dvz),
    );
    let new_spin = [
        spin[0] + dl * h_hat[0],
        spin[1] + dl * h_hat[1],
        spin[2] + dl * h_hat[2],
    ];
    b.set_spin_vec(raised, new_spin);
    if b.pole[raised].is_some()
        && let Some(axis) = unit_vec(new_spin)
    {
        b.pole[raised] = Some(axis);
    }
}

/// Semi-major axis and mean motion of a bound orbit worth applying tides to,
/// or `None` for fly-bys and orbits outside the tidal range.
fn tidal_orbit(b: &Bodies, j: usize, host: usize, r: f64, v2: f64) -> Option<(f64, f64)> {
    let r_host = b.r[host];
    let mu = G * (b.m[host] + b.m[j]);
    // Tides on a fly-by are meaningless, so skip hyperbolic passes.
    let energy = 0.5 * v2 - mu / r;
    if energy >= 0.0 {
        return None;
    }
    let a_sma = -mu / (2.0 * energy);
    if !a_sma.is_finite() || a_sma > TIDAL_MAX_RADII * r_host || a_sma < r_host {
        return None;
    }
    let n_mean = (mu / (a_sma * a_sma * a_sma)).sqrt();
    if !n_mean.is_finite() || !(n_mean > 0.0) {
        return None;
    }
    Some((a_sma, n_mean))
}

/// Tidal rate 1/t_f = (9/2)·(k₂/Q)·q(1+q)·(R/a)⁵·n for the bulge on `raised`.
fn tidal_rate(
    b: &Bodies,
    j: usize,
    host: usize,
    raised: usize,
    a_sma: f64,
    n_mean: f64,
) -> Option<f64> {
    let m_host = b.m[host];
    // Body carrying the bulge, and the perturbing body's mass ratio.
    let (r_raised, q) = if raised == host {
        (b.r[host], b.m[j] / m_host)
    } else {
        (b.r[j], m_host / b.m[j])
    };
    let k2q_45 = 4.5 * k2_over_q(b, raised);
    let ratio = r_raised / a_sma;
    let ratio5 = ratio * ratio * ratio * ratio * ratio;
    let rate = k2q_45 * q * (1.0 + q) * ratio5 * n_mean;
    if !(rate > 0.0) || !rate.is_finite() {
        return None;
    }
    Some(rate)
}

/// Apply a change `ddv` of the relative velocity, shared by mass so the pair's
/// linear momentum does not change, and book the kinetic-energy change.
fn share_relative_kick(b: &mut Bodies, j: usize, host: usize, ddv: (f64, f64, f64)) {
    let m_host = b.m[host];
    let m_pair = m_host + b.m[j];
    let share_planet = m_host / m_pair;
    let share_host = b.m[j] / m_pair;
    let ke = |b: &Bodies| kinetic_of(b, j) + kinetic_of(b, host);
    let ke0 = ke(b);
    b.vx[j] += share_planet * ddv.0;
    b.vy[j] += share_planet * ddv.1;
    b.vz[j] += share_planet * ddv.2;
    b.vx[host] -= share_host * ddv.0;
    b.vy[host] -= share_host * ddv.1;
    b.vz[host] -= share_host * ddv.2;
    // If a snapshot is pending, `settle_energy` already counts the change.
    if b.e_pre.is_none() {
        b.stats.energy_offset += ke(b) - ke0;
    }
}
