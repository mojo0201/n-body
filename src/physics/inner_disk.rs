//! The Roche-interior fluid disk of a giant impact (Salmon & Canup 2012).
//!
//! Inside the fluid Roche limit `a_R` (~2.9 R⊕ for Earth) the protolunar disk
//! cannot form moonlets: it is a two-phase silicate melt/vapour disk that
//! spreads viscously. The resolved N-body disk cannot represent it, so the
//! rubble that drifts inside `a_R` while the gas lives
//! (`debris::roche_infall`) is handed to a single analytic reservoir instead of
//! being dropped on the planet. The reservoir follows the Ward & Canup (2000)
//! model that Salmon & Canup use:
//!
//! * **Uniform surface density** between the planet's surface `R` and an outer
//!   edge `r_d`. Its mass `M_d` and angular momentum `L_d` fix `r_d`
//!   (eq. A3): `L_d = (4/5) M_d √(G M R) (x^{5/2} − 1) / (x² − 1)`, `x = r_d/R`.
//! * **Viscous spreading** (eqs. A5–A8): the inner edge feeds the planet at
//!   `Ṁ = 2π R Ṙ Σ`, carrying `√(G M R)` per unit mass into the planet's spin,
//!   and the outer edge expands because the disk keeps its angular momentum.
//! * **Viscosity** (eqs. 1, 4–5): the smaller of the instability viscosity
//!   `ν_WC = G² Σ² / Ω³` and the radiation-limited `ν_TS = 8 σ T_p⁴ / (9 Σ Ω²)`
//!   of a 2000 K vapour photosphere (Thompson & Stevenson 1988). A lunar-mass
//!   disk spreads in decades.
//! * **Moonlet spawning** (eq. 9, App. B): when `r_d` passes `a_R` a fragment of
//!   the local Toomre mass `16 π⁴ ε² Σ³ r_d⁶ / M²` (ε = 0.3), but no smaller
//!   than one resolved disk clump, is placed on a circular orbit at `r_d`, and
//!   the edge is re-solved so the disk plus fragment keep their angular
//!   momentum.
//! * **Lindblad torques** (eqs. 10, C7–C9): every exterior satellite whose
//!   0th-order inner Lindblad resonances `(m:m−1)` fall in the disk is pushed
//!   outward by `T/M_s = (π²/3) μ_s Σ G a_s C(m*)`, `C = Σ 2.55 m² (1 − 1/m)`,
//!   and the disk loses the same angular momentum (its edge contracts).
//!
//! The reservoir's mass is part of its host's `m` (it is interior to every
//! satellite orbit, so the host's monopole is the planet plus the disk), and it
//! co-moves with the host: spawning a moonlet takes mass and momentum out of
//! the host, and mass spreading onto the planet only moves angular momentum
//! from the reservoir into the planet's spin.

use super::*;
use serde::{Deserialize, Serialize};

/// Photosphere temperature that regulates the vapour disk's viscosity
/// (Thompson & Stevenson 1988; Salmon & Canup 2012 §2.1).
pub const INNER_DISK_T_PHOTOSPHERE: f64 = 2000.0;

/// Order-unity factor in the Toomre fragment mass (Salmon & Canup 2012, eq. 9).
const FRAGMENT_EPSILON: f64 = 0.3;

/// Smallest spawned moonlet: one resolved disk clump. Salmon & Canup use
/// 1e-5 M_Moon for efficiency; the resolved disk here is made of
/// `MOON_CLUMP_MASS` fragments, and a finer moonlet would only add bodies the
/// rest of the disk is not resolved enough to interact with.
const SPAWN_FLOOR: f64 = MOON_CLUMP_MASS;

/// Outer-edge cap in planet radii. A disk spreading past this has long since
/// spawned its mass; the cap only keeps the edge solver bracketed.
const X_MAX: f64 = 20.0;

/// Upper bound on spawned moonlets per step, so one step cannot flood the body
/// list after a large infall.
const SPAWN_PER_STEP: usize = 4;

/// Golden angle: each moonlet is placed this far around the disk from the
/// previous one. Deterministic, with no random draw (AGENTS.md).
const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;

/// When and where a giant impact seeded the inner disk. The renderer draws the
/// debris leaving the impact site and shearing around the planet at the
/// Keplerian rate, so the ring closes after one orbital period at each radius
/// (~1.4 h at the surface, ~7 h at the Roche limit) instead of appearing whole.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiskBirth {
    /// Simulation time of the impact.
    pub time: f64,
    /// Direction from the planet's centre to the impactor at contact (not
    /// normalised; the renderer projects it into the disk plane).
    pub site: [f64; 3],
}

/// The Roche-interior fluid disk of one host.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct InnerDisk {
    /// Stable id of the planet the disk orbits.
    pub host: u64,
    /// Disk mass, Earth masses. Already included in the host's `m`.
    pub mass: f64,
    /// Angular momentum about the host, simulation units.
    pub l: [f64; 3],
    /// Moonlets spawned so far (sets the next one's azimuth).
    pub spawned: u32,
}

/// `L / (M √(G M_p R))` of a uniform-Σ disk from `R` to `x R` (eq. A3); 1 at
/// `x = 1`, increasing in `x`.
fn specific_l(x: f64) -> f64 {
    if !(x > 1.0 + 1e-9) {
        return 1.0;
    }
    0.8 * (x.powf(2.5) - 1.0) / (x * x - 1.0)
}

/// Outer edge `x = r_d / R` of a disk with normalised specific angular
/// momentum `j` (the inverse of [`specific_l`]).
fn edge_for(j: f64) -> f64 {
    if !(j > 1.0) {
        return 1.0;
    }
    let (mut lo, mut hi) = (1.0, X_MAX);
    if specific_l(hi) <= j {
        return hi;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if specific_l(mid) < j {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// `f(x) = Ṙ / ṙ_d` of a spreading uniform-Σ disk (eq. A5); negative, so the
/// inner edge moves onto the planet as the outer edge moves out.
fn edge_ratio(x: f64) -> f64 {
    let x = x.max(1.0 + 1e-3);
    let p = x.powf(2.5) - 1.0;
    let q = x * x - 1.0;
    (4.0 * x * p - 5.0 * q * x.powf(1.5)) / (4.0 * p - 5.0 * q)
}

/// Stefan–Boltzmann constant in simulation units (M⊕ TU⁻³ K⁻⁴).
fn sigma_sb() -> f64 {
    5.670_374e-8 * time_unit_s().powi(3) / MASS_KG
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// The fluid Roche limit of a host of mass `m` for mantle-density melt.
pub(super) fn fluid_roche(m: f64) -> f64 {
    ROCHE_FLUID * radius_from_density(m, MANTLE_DENSITY_GCC)
}

/// Largest share of an impact disk placed inside the Roche limit. Salmon &
/// Canup's hybrid runs start with 50–83 % of the disk Roche-interior; the cap
/// keeps a resolved outer disk to assemble the first Moon from.
const MAX_INTERIOR_FRAC: f64 = 0.9;

/// `∫ s^p ds` over `[a, c]`.
fn power_integral(a: f64, c: f64, p: f64) -> f64 {
    if (p + 1.0).abs() < 1e-9 {
        (c / a).ln()
    } else {
        (c.powf(p + 1.0) - a.powf(p + 1.0)) / (p + 1.0)
    }
}

/// How much of a giant-impact disk of mass `m_disk` starts inside the fluid
/// Roche limit of a planet of mass `m_planet` and radius `r_planet`.
///
/// SPH impact disks are centrally concentrated: most of their mass orbits
/// inside the Roche limit (Canup 2004; Salmon & Canup 2012 start their hybrid
/// runs with 50–83 % of it there). The impact table gives the disk's
/// published share of the pair angular momentum, `l_target` (an absolute
/// angular momentum here), and that fixes the split: the resolved outer disk
/// (Σ ∝ r^-`DISK_SIGMA_SLOPE` on `DISK_R_MIN`–`DISK_R_MAX` planet radii, as
/// `collisions::eject_debris` places it) carries more angular momentum per
/// unit mass than the published disk, the uniform inner disk out to the Roche
/// limit carries less, and the fraction `f` is the mix of the two that has the
/// published total. Outside the table's wedge there is no target and the
/// fraction is the part of the same Σ profile, extended down to the surface,
/// that lies inside the limit.
pub(super) fn roche_interior_fraction(
    m_disk: f64,
    l_target: Option<f64>,
    m_planet: f64,
    r_planet: f64,
) -> f64 {
    if !(m_disk > 0.0) || !(m_planet > 0.0) || !(r_planet > 0.0) {
        return 0.0;
    }
    let x_r = fluid_roche(m_planet) / r_planet;
    if !(x_r > 1.0) {
        return 0.0;
    }
    let n = DISK_SIGMA_SLOPE;
    let f = match l_target {
        Some(l) if l > 0.0 => {
            // Mass-weighted ⟨√s⟩ of the resolved disk: dm ∝ Σ s ds.
            let mean_sqrt = power_integral(DISK_R_MIN, DISK_R_MAX, 1.5 - n)
                / power_integral(DISK_R_MIN, DISK_R_MAX, 1.0 - n);
            let unit = (G * m_planet * r_planet).sqrt();
            let j_out = mean_sqrt * unit;
            let j_in = specific_l(x_r) * unit;
            let j_t = l / m_disk;
            if !(j_out > j_in) {
                return 0.0;
            }
            (j_out - j_t) / (j_out - j_in)
        }
        _ => power_integral(1.0, x_r, 1.0 - n) / power_integral(1.0, DISK_R_MAX, 1.0 - n),
    };
    if f.is_finite() {
        f.clamp(0.0, MAX_INTERIOR_FRAC)
    } else {
        0.0
    }
}

/// Start a Roche-interior disk of `mass` around `h` at an impact: a uniform
/// disk from the surface to the fluid Roche limit (Salmon & Canup's initial
/// condition), in the plane normal to `normal`. The mass is already part of
/// the host's `m`; its angular momentum is taken out of the host's spin, so
/// the total is unchanged. Returns the angular momentum the disk took. A
/// world keeps one inner disk: an existing disk of the same host is added to,
/// one of another host is left alone and the new material stays in the planet.
pub(super) fn seed(b: &mut Bodies, h: usize, mass: f64, normal: [f64; 3]) -> [f64; 3] {
    let n = norm(normal);
    if !(mass > 0.0) || !(n > 0.0) || b.inner_disk.is_some_and(|d| d.host != b.id[h]) {
        return [0.0; 3];
    }
    let mp = b.m[h] - mass - b.inner_disk.map_or(0.0, |d| d.mass);
    let rr = b.r[h];
    if !(mp > 0.0) || !(rr > 0.0) {
        return [0.0; 3];
    }
    let x = (fluid_roche(b.m[h]) / rr).max(1.0);
    let lm = specific_l(x) * mass * (G * mp * rr).sqrt();
    let l = [lm * normal[0] / n, lm * normal[1] / n, lm * normal[2] / n];
    b.add_spin_vec(h, [-l[0], -l[1], -l[2]]);
    let d = b.inner_disk.get_or_insert(InnerDisk {
        host: b.id[h],
        mass: 0.0,
        l: [0.0; 3],
        spawned: 0,
    });
    d.mass += mass;
    for k in 0..3 {
        d.l[k] += l[k];
    }
    l
}

/// Fold the inner disk back into its host (its angular momentum into the
/// host's spin). The staged test path, which rebuilds the disk from the
/// resolved debris alone, uses it.
pub(super) fn release_to_planet(b: &mut Bodies) {
    if let Some(d) = b.inner_disk {
        match b.index_of_id(d.host).filter(|&h| !b.dead[h]) {
            Some(h) => dump(b, h, &d),
            None => b.inner_disk = None,
        }
    }
}

/// Where to draw the inner disk: host index, inner and outer edge (Gm), unit
/// normal and mass (M⊕). `None` when there is no disk.
pub fn render_geometry(b: &Bodies) -> Option<(usize, f64, f64, [f64; 3], f64)> {
    let d = b.inner_disk?;
    let h = b.index_of_id(d.host).filter(|&h| !b.dead[h])?;
    let st = state(b, h, &d)?;
    let n = norm(d.l);
    if !(n > 0.0) {
        return None;
    }
    let normal = [d.l[0] / n, d.l[1] / n, d.l[2] / n];
    Some((h, st.rr, st.x * st.rr, normal, d.mass))
}

/// Geometry of the disk this step.
struct State {
    /// Planet mass (host mass less the disk).
    mp: f64,
    /// Planet radius.
    rr: f64,
    /// `r_d / R`.
    x: f64,
    /// Surface density.
    sigma: f64,
}

fn state(b: &Bodies, h: usize, d: &InnerDisk) -> Option<State> {
    let mp = b.m[h] - d.mass;
    let rr = b.r[h];
    if !(mp > 0.0) || !(rr > 0.0) || !(d.mass > 0.0) {
        return None;
    }
    let j = norm(d.l) / (d.mass * (G * mp * rr).sqrt());
    let x = edge_for(j);
    let area = std::f64::consts::PI * rr * rr * (x * x - 1.0);
    let sigma = if area > 0.0 { d.mass / area } else { 0.0 };
    Some(State { mp, rr, x, sigma })
}

/// Hand rubble at index `i`, inside the fluid Roche limit of host `h`, to the
/// host's inner disk. The merge itself (mass, momentum, composition) is the
/// ordinary `merge_impl`; the orbital angular momentum it would have put into
/// the planet's spin goes into the disk instead. Returns false (and does
/// nothing) when the host already carries another host's disk record.
pub(super) fn absorb(b: &mut Bodies, h: usize, i: usize) -> bool {
    if b.inner_disk.is_some_and(|d| d.host != b.id[h]) {
        return false;
    }
    let host_id = b.id[h];
    let m = b.m[i];
    let s0 = b.spin_vec(h);
    let keep = super::collisions::merge_impl(b, h, i, /*silent=*/ true);
    if b.id[keep] != host_id {
        // The rubble outweighed the "host": not a disk infall at all.
        return true;
    }
    let s1 = b.spin_vec(keep);
    let dl = [s1[0] - s0[0], s1[1] - s0[1], s1[2] - s0[2]];
    b.set_spin_vec(keep, s0);
    let d = b.inner_disk.get_or_insert(InnerDisk {
        host: host_id,
        mass: 0.0,
        l: [0.0; 3],
        spawned: 0,
    });
    d.mass += m;
    for k in 0..3 {
        d.l[k] += dl[k];
    }
    true
}

/// Advance the inner disk by `dt`: viscous spreading onto the planet,
/// Lindblad torques on exterior satellites, and moonlet spawning at the Roche
/// limit.
pub(super) fn evolve(b: &mut Bodies, dt: f64) {
    let Some(mut d) = b.inner_disk else {
        return;
    };
    if !(dt > 0.0) || !disk_drag_enabled() {
        return;
    }
    let Some(h) = b.index_of_id(d.host).filter(|&h| !b.dead[h]) else {
        b.inner_disk = None;
        return;
    };
    let Some(st) = state(b, h, &d) else {
        b.inner_disk = None;
        return;
    };
    let gm = G * st.mp;
    let l_hat = {
        let n = norm(d.l);
        if !(n > 0.0) {
            dump(b, h, &d);
            return;
        }
        [d.l[0] / n, d.l[1] / n, d.l[2] / n]
    };

    // Viscous spreading onto the planet (eqs. A6–A8).
    let rd = st.x * st.rr;
    let omega = (gm / (rd * rd * rd)).sqrt();
    let t4 = INNER_DISK_T_PHOTOSPHERE.powi(4);
    let nu_ts = 8.0 * sigma_sb() * t4 / (9.0 * st.sigma * omega * omega);
    let nu_wc = G * G * st.sigma * st.sigma / (omega * omega * omega);
    let nu = nu_ts.min(nu_wc);
    let f = edge_ratio(st.x);
    if nu > 0.0 && st.x > 1.0 {
        let rd_dot = nu / (2.0 * st.rr * (st.x - 1.0).max(1e-3) * (1.0 - f));
        let r_dot = f * rd_dot;
        let dm = (2.0 * std::f64::consts::PI * st.rr * st.sigma * (-r_dot) * dt)
            .clamp(0.0, 0.5 * d.mass);
        if dm > 0.0 {
            // Mass at the inner edge carries the Keplerian angular momentum of
            // the planet's surface into its spin. The mass is already in `m`.
            let dl = dm * (gm * st.rr).sqrt();
            d.mass -= dm;
            for k in 0..3 {
                d.l[k] -= dl * l_hat[k];
            }
            b.add_spin_vec(h, [dl * l_hat[0], dl * l_hat[1], dl * l_hat[2]]);
        }
    }

    // Lindblad torques on the exterior satellites (eqs. 10, C7–C9).
    let dl_torque = lindblad(b, h, &st, gm, dt);
    if dl_torque > 0.0 {
        let n = norm(d.l);
        let keep = ((n - dl_torque) / n).max(0.0);
        for k in 0..3 {
            d.l[k] *= keep;
        }
    }

    // Moonlet spawning at the fluid Roche limit (eq. 9, App. B).
    // The total host mass, as `debris::disk_roche_limit` uses: a moonlet
    // spawned outside this is not caught by the Roche infall again.
    let a_r = fluid_roche(b.m[h]);
    for _ in 0..SPAWN_PER_STEP {
        if !(d.mass >= SPAWN_FLOOR) {
            break;
        }
        let Some(st) = state(b, h, &d) else {
            break;
        };
        let rd = st.x * st.rr;
        if !(rd > a_r) {
            break;
        }
        let mut mf = 16.0
            * std::f64::consts::PI.powi(4)
            * FRAGMENT_EPSILON.powi(2)
            * st.sigma.powi(3)
            * rd.powi(6)
            / (st.mp * st.mp);
        mf = mf.max(SPAWN_FLOOR).min(d.mass);
        if d.mass - mf < SPAWN_FLOOR {
            mf = d.mass;
        }
        let lf = mf * (gm * rd).sqrt();
        let n = norm(d.l);
        if !(lf <= n) {
            break;
        }
        spawn(b, h, &d, mf, rd, l_hat);
        d.mass -= mf;
        d.spawned = d.spawned.wrapping_add(1);
        let keep = if n > 0.0 { (n - lf) / n } else { 0.0 };
        for k in 0..3 {
            d.l[k] *= keep;
        }
    }

    if !(d.mass >= SPAWN_FLOOR) {
        dump(b, h, &d);
        return;
    }
    b.inner_disk = Some(d);
}

/// Drop what is left of the disk onto the planet: its angular momentum joins
/// the planet's spin (its mass is already part of the planet).
fn dump(b: &mut Bodies, h: usize, d: &InnerDisk) {
    b.add_spin_vec(h, d.l);
    b.inner_disk = None;
}

/// Place a moonlet of mass `mf` on a circular orbit of radius `rd` in the disk
/// plane, taking its mass and momentum out of the host.
fn spawn(b: &mut Bodies, h: usize, d: &InnerDisk, mf: f64, rd: f64, l_hat: [f64; 3]) {
    mark_energy(b);
    // In-plane basis: û ⟂ l̂, ŵ = l̂ × û.
    let seed = if l_hat[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let mut u = [
        seed[1] * l_hat[2] - seed[2] * l_hat[1],
        seed[2] * l_hat[0] - seed[0] * l_hat[2],
        seed[0] * l_hat[1] - seed[1] * l_hat[0],
    ];
    let un = norm(u);
    for c in &mut u {
        *c /= un;
    }
    let w = [
        l_hat[1] * u[2] - l_hat[2] * u[1],
        l_hat[2] * u[0] - l_hat[0] * u[2],
        l_hat[0] * u[1] - l_hat[1] * u[0],
    ];
    let phi = f64::from(d.spawned) * GOLDEN_ANGLE;
    let (s, c) = phi.sin_cos();
    let mh = b.m[h];
    let vc = (G * mh / rd).sqrt();
    let rel_x = [
        rd * (c * u[0] + s * w[0]),
        rd * (c * u[1] + s * w[1]),
        rd * (c * u[2] + s * w[2]),
    ];
    let rel_v = [
        vc * (c * w[0] - s * u[0]),
        vc * (c * w[1] - s * u[1]),
        vc * (c * w[2] - s * u[2]),
    ];
    // Split the relative state about the host+moonlet centre of mass, so both
    // the momentum and the centre of mass are unchanged.
    let fm = mf / mh;
    let fh = 1.0 - fm;
    let k = b.push(
        b.x[h] + fh * rel_x[0],
        b.y[h] + fh * rel_x[1],
        b.vx[h] + fh * rel_v[0],
        b.vy[h] + fh * rel_v[1],
        mf,
        BodyKind::Planet,
    );
    b.z[k] = b.z[h] + fh * rel_x[2];
    b._pz[k] = b.z[k];
    b.vz[k] = b.vz[h] + fh * rel_v[2];
    b._pvz[k] = b.vz[k];
    b.origin[k] = BodyOrigin::ImpactDebris;
    b.bulk_density[k] = MANTLE_DENSITY_GCC;
    b.temp_k[k] = INNER_DISK_T_PHOTOSPHERE;
    b.imm[k] = b.time + IMMUNITY_TIME;
    b.r[k] = b.radius_now(k);
    b.x[h] -= fm * rel_x[0];
    b.y[h] -= fm * rel_x[1];
    b.z[h] -= fm * rel_x[2];
    b.vx[h] -= fm * rel_v[0];
    b.vy[h] -= fm * rel_v[1];
    b.vz[h] -= fm * rel_v[2];
    b._px[h] = b.x[h];
    b._py[h] = b.y[h];
    b._pz[h] = b.z[h];
    b.set_mass(h, mh - mf);
    if let Some(slot) = b.parent_cache.get_mut(k) {
        *slot = Some(h);
    }
}

/// Largest fractional change of a satellite's angular momentum per step.
const TORQUE_MAX_FRAC: f64 = 0.01;

/// Apply the disk's resonant torques to every satellite of `h` outside the
/// disk and return the angular momentum the disk lost.
///
/// The torque changes the satellite's orbit at fixed eccentricity, as Salmon
/// & Canup apply it: with `e`, the orientation and the true anomaly held,
/// `a ∝ L²`, so the relative position scales by `s = (1 + ΔL/L)²` and the
/// relative velocity by `1/√s`. A tangential kick weighted by `1/r` instead
/// lands mostly near pericentre and pumps the eccentricity: it drove 2 of 16
/// ensemble Moons to e ≈ 0.6 over 400 years. The pair is rescaled about its
/// centre of mass, so momentum and the centre of mass are kept, and the
/// pair's energy change is booked directly.
fn lindblad(b: &mut Bodies, h: usize, st: &State, gm: f64, dt: f64) -> f64 {
    if !b.parent_cache_valid || !(st.sigma > 0.0) {
        return 0.0;
    }
    let rd = st.x * st.rr;
    let n = b.len();
    let mut lost = 0.0;
    for i in 0..n {
        if i == h || b.dead[i] || b.parent_cache.get(i).copied().flatten() != Some(h) {
            continue;
        }
        let (dx, dy, dz) = (b.x[i] - b.x[h], b.y[i] - b.y[h], b.z[i] - b.z[h]);
        let (dvx, dvy, dvz) = (b.vx[i] - b.vx[h], b.vy[i] - b.vy[h], b.vz[i] - b.vz[h]);
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        let v2 = dvx * dvx + dvy * dvy + dvz * dvz;
        let inv_a = 2.0 / r - v2 / gm;
        if !(r > 0.0) || !(inv_a > 0.0) {
            continue;
        }
        let a = 1.0 / inv_a;
        if !(a > rd) {
            continue;
        }
        // Highest resonance in the disk (C9), capped one Hill radius from the
        // satellite.
        let m_star = (1.0 / (1.0 - (rd / a).powf(1.5))).floor();
        if !(m_star >= 2.0) {
            continue;
        }
        let r_hill = a * (b.m[i] / (3.0 * st.mp)).cbrt();
        let mut c_sum = 0.0;
        let mut m = 2.0;
        while m <= m_star.min(1e4) {
            let r_m = a * (1.0 - 1.0 / m).powf(2.0 / 3.0);
            if !(a - r_m > r_hill) {
                break;
            }
            c_sum += 2.55 * m * m * (1.0 - 1.0 / m);
            m += 1.0;
        }
        if !(c_sum > 0.0) {
            continue;
        }
        let mu = b.m[i] / st.mp;
        let torque_per_mass = std::f64::consts::PI.powi(2) / 3.0 * mu * st.sigma * G * a * c_sum;
        let hn = (dy * dvz - dz * dvy)
            .hypot(dz * dvx - dx * dvz)
            .hypot(dx * dvy - dy * dvx);
        if !(hn > 0.0) {
            continue;
        }
        // Fractional change of the satellite's specific angular momentum.
        let frac = (torque_per_mass * dt / hn).min(TORQUE_MAX_FRAC);
        let s = (1.0 + frac) * (1.0 + frac);
        let (kx, kv) = (s - 1.0, 1.0 / s.sqrt() - 1.0);
        let (mi, mh) = (b.m[i], b.m[h]);
        let (fi, fh) = (mh / (mi + mh), mi / (mi + mh));
        let red = mi * mh / (mi + mh);
        let e0 = kinetic_of(b, i) + kinetic_of(b, h) - G * mi * mh / r;
        let dpos = [kx * dx, kx * dy, kx * dz];
        let dvel = [kv * dvx, kv * dvy, kv * dvz];
        b.x[i] += fi * dpos[0];
        b.y[i] += fi * dpos[1];
        b.z[i] += fi * dpos[2];
        b.x[h] -= fh * dpos[0];
        b.y[h] -= fh * dpos[1];
        b.z[h] -= fh * dpos[2];
        b.vx[i] += fi * dvel[0];
        b.vy[i] += fi * dvel[1];
        b.vz[i] += fi * dvel[2];
        b.vx[h] -= fh * dvel[0];
        b.vy[h] -= fh * dvel[1];
        b.vz[h] -= fh * dvel[2];
        for k in [i, h] {
            b._px[k] = b.x[k];
            b._py[k] = b.y[k];
            b._pz[k] = b.z[k];
        }
        if b.e_pre.is_none() {
            let e1 = kinetic_of(b, i) + kinetic_of(b, h) - G * mi * mh / (s * r);
            b.stats.energy_offset += e1 - e0;
        }
        lost += red * hn * frac;
    }
    lost
}
