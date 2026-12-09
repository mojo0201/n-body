//! Collisionless dust as tracer grains.
//!
//! Loaded as `physics::dust` via `mod dust;` in `physics.rs`, so
//! `use super::*;` sees the private helpers (`kepler_state`, `host_list`...).
//!
//! Each grain is a test particle with a mass weight and a size. It feels the
//! primary (reduced by radiation pressure beta), Poynting-Robertson drag, and
//! the gravity of the other hosts and the massive planets. Grains are removed
//! when they hit the star or a planet, or leave the cull radius (blow-out).
//!
//! Approximations (all documented, none hidden):
//!  * Perturbers move on straight lines inside one dust step (dt ~ 0.033 tu).
//!  * Only the primary radiates; a companion star only gravitates.
//!  * PR drag is sped up by `PR_DRAG_BOOST` (c_eff = c / boost), like before.
//!  * Tracers are not number-faithful: sizes are log-uniform, `mass` is the
//!    mass each tracer stands for. The masses follow a collisional cascade
//!    (dn/ds ~ s^-3.5, Dohnanyi 1969): a tracer of size s stands for
//!    s^0.5 of the mass, because the tracers are log-uniform in size.

use super::*;

/// Euclidean length of a 3-vector. Cheaper than chained `hypot` (a libm call per
/// term), and the values here never come near overflow.
#[inline(always)]
fn norm3(x: f64, y: f64, z: f64) -> f64 {
    (x * x + y * y + z * z).sqrt()
}

/// Tracers released per belt/rubble body at start-up (capped by the budget).
pub const DUST_GRAINS_PER_BODY: usize = 60;
/// Hard cap per field.
pub const DUST_MAX_GRAINS: usize = 256_000;
/// Keep the field list inside the renderer's per-frame centre uniform
/// (`render::MAX_DUST_FIELDS`). Must match it or the extra field's centre is
/// silently dropped.
const DUST_FIELD_CAP: usize = 256;
/// Tracers emitted by one collision.
pub const DUST_EMIT_GRAINS: usize = 80;
/// Tracers in a stellar ejecta shell (planetary nebula or supernova). Large
/// enough to read as a shell rather than a handful of points; small enough to
/// stay well inside the per-field budget.
pub const DUST_SHELL_GRAINS: usize = 800;
/// Ejection speed of collision dust, as a fraction of local circular speed.
pub const DUST_EJECT_FRAC: f64 = 0.15;
/// Grain size range in micrometres (log-uniform). The blow-out size for the
/// Sun is ~0.5 um (beta = 0.57 L/M / (rho s)); for Vega it is ~9 um.
pub const DUST_SIZE_UM: (f64, f64) = (0.3, 1000.0);
pub const DUST_GRAIN_RHO: f64 = 2.5;
/// Cull radius as a multiple of the field extent.
const CULL_FACTOR: f64 = 4.0;
const SUB_PER_ORBIT: f64 = 48.0;
const MAX_SUBSTEPS: u32 = 64;
const MAX_PERTURBERS: usize = 24;
/// Below this many grains, plain sequential iteration is faster than the
/// rayon + `Vec<bool>` compaction path: for small fields the parallel
/// dispatch and the bitset allocation cost more than the per-grain work.
pub const SEQUENTIAL_GRAIN_THRESHOLD: usize = 2048;
/// Fraction of a belt body's mass ground to dust per orbit, for a belt of
/// mass `BELT_GRIND_M_REF`. Real belts lose far less per orbit; this is
/// boosted (like `PR_DRAG_BOOST`) so the grinding shows in a run. The rate
/// scales with the mass of the belt (collision rate ~ number density), clamped
/// to 0.01-100 times the reference.
pub const BELT_GRIND_PER_ORBIT: f64 = 1e-5;
/// Reference belt mass (Earth masses): the Kuiper belt.
pub const BELT_GRIND_M_REF: f64 = 0.03;
/// A grinding event removes this fraction of the body's mass.
const BELT_GRIND_CHUNK: f64 = 0.02;
/// Bodies lighter than this (Earth masses) are not ground further.
pub const BELT_GRIND_MIN_M: f64 = 1e-9;
/// Planets lighter than this (Earth masses) do not perturb grains.
const PERT_MIN_M: f64 = 0.01;
/// Mean lifetime of a comet-tail tracer, in time units (1 tu is about 50
/// days, so 12 tu is about 1.6 yr). Each grain draws 0.5-1.5 times this, so
/// the tail thins out gradually instead of vanishing at once.
pub const COMET_DUST_LIFE_TU: f64 = 12.0;
/// Lifetime of belt-grinding and collision dust. Infinite: the belts keep
/// feeding it, and it still leaves by hitting a body or crossing the cull radius.
pub const NONCOMET_DUST_LIFE_TU: f64 = f64::INFINITY;
/// Comets stop emitting tracers while a field already holds this many, which
/// bounds the per-step cost no matter how many comets are active.
pub const DUST_COMET_FIELD_CAP: usize = 100_000;

#[derive(Clone, Copy, Debug)]
pub struct Grain {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    /// Earth masses this tracer represents.
    pub mass: f64,
    pub size_um: f64,
    /// Remaining lifetime in time units. `f32::INFINITY` never expires.
    pub ttl: f32,
}

#[derive(Debug)]
pub struct DustField {
    pub primary: usize,
    pub extent_gm: f64,
    pub grains: Vec<Grain>,
    /// Bumped on every change, for the renderer.
    pub version: u64,
}

/// `Clone` is hand-written so `clone_from` can refill the grain vector in
/// place. `Grain` is `Copy`, so the refill is a plain memcpy into the
/// existing allocation — which matters because the grain vector is the
/// largest per-snapshot allocation in a dust-heavy scene (tens of thousands
/// of grains), and `Bodies::copy_from` recopies every recorded frame.
impl Clone for DustField {
    fn clone(&self) -> Self {
        Self {
            primary: self.primary,
            extent_gm: self.extent_gm,
            grains: self.grains.clone(),
            version: self.version,
        }
    }

    fn clone_from(&mut self, src: &Self) {
        self.primary = src.primary;
        self.extent_gm = src.extent_gm;
        self.grains.clone_from(&src.grains);
        self.version = src.version;
    }
}

/// One point for the renderer: camera-relative position and mass weight.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DustPoint {
    pub pos: [f32; 2],
    pub weight: f32,
}

#[derive(Clone, Copy)]
struct Pert {
    x: f64,
    y: f64,
    z: f64,
    vx: f64,
    vy: f64,
    vz: f64,
    gm: f64,
    rc: f64,
}

#[derive(Clone, Copy)]
struct Star {
    x: f64,
    y: f64,
    z: f64,
    vx: f64,
    vy: f64,
    vz: f64,
    gm: f64,
    r: f64,
    /// (L / L_sun) / (M / M_sun), for beta.
    l_over_m: f64,
}

/// Relative mass of a tracer of size `size_um`. In a collisional cascade
/// (dn/ds ~ s^-3.5) the mass per logarithmic size bin goes as s^0.5, and the
/// tracer sizes are log-uniform, so each tracer carries a weight of s^0.5.
fn size_weight(size_um: f64) -> f64 {
    size_um.sqrt()
}

fn draw_size(rng: &mut XorShift) -> f64 {
    let (lo, hi) = DUST_SIZE_UM;
    lo * (hi / lo).powf(rng.next_f64())
}

/// Radiation-pressure ratio beta = F_rad / F_grav (Q_pr = 1).
pub fn beta_of(l_over_m: f64, size_um: f64) -> f64 {
    0.57 * l_over_m / (DUST_GRAIN_RHO * size_um)
}

fn collect_perturbers(b: &Bodies, pri: usize, reach: f64) -> Vec<Pert> {
    let mut v: Vec<Pert> = (0..b.len())
        .filter(|&i| i != pri && !b.dead[i])
        .filter(|&i| {
            is_host_kind(b.kind[i])
                || (matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet)
                    && !b.origin[i].is_belt()
                    && !b.origin[i].is_rubble()
                    && b.m[i] >= PERT_MIN_M)
        })
        .filter(|&i| norm3(b.x[i] - b.x[pri], b.y[i] - b.y[pri], b.z[i] - b.z[pri]) < reach)
        .map(|i| Pert {
            x: b.x[i],
            y: b.y[i],
            z: b.z[i],
            vx: b.vx[i],
            vy: b.vy[i],
            vz: b.vz[i],
            gm: G * b.m[i],
            rc: b.contact_r(i),
        })
        .collect();
    v.sort_by(|a, c| c.gm.total_cmp(&a.gm));
    v.truncate(MAX_PERTURBERS);
    v
}

/// Acceleration of a grain at time `tau` into the step. Star term follows
/// Burns et al. (1979): a = beta GM/r^2 [(1 - rdot/c) rhat - v/c] - GM/r^2 rhat.
#[inline]
fn accel(g: &Grain, beta: f64, st: &Star, pert: &[Pert], tau: f64, c: f64) -> (f64, f64, f64) {
    let (sx, sy, sz) = (st.x + st.vx * tau, st.y + st.vy * tau, st.z + st.vz * tau);
    let (rx, ry, rz) = (g.x - sx, g.y - sy, g.z - sz);
    let r2 = rx * rx + ry * ry + rz * rz + SOFT2;
    let inv_r = r2.sqrt().recip();
    let (hx, hy, hz) = (rx * inv_r, ry * inv_r, rz * inv_r);
    let (dvx, dvy, dvz) = (g.vx - st.vx, g.vy - st.vy, g.vz - st.vz);
    let rdot = hx * dvx + hy * dvy + hz * dvz;
    let f = st.gm / r2;
    let bf = beta * f; // shared by all components below
    let mut ax = -f * hx + bf * ((1.0 - rdot / c) * hx - dvx / c);
    let mut ay = -f * hy + bf * ((1.0 - rdot / c) * hy - dvy / c);
    let mut az = -f * hz + bf * ((1.0 - rdot / c) * hz - dvz / c);
    for p in pert {
        let dx = g.x - (p.x + p.vx * tau);
        let dy = g.y - (p.y + p.vy * tau);
        let dz = g.z - (p.z + p.vz * tau);
        let d2 = dx * dx + dy * dy + dz * dz + SOFT2;
        let k = p.gm / (d2 * d2.sqrt());
        ax -= k * dx;
        ay -= k * dy;
        az -= k * dz;
    }
    (ax, ay, az)
}

/// Advance one grain by `dt` with adaptive sub-steps (kick-drift-kick).
/// Returns false if the grain was removed.
fn step_grain(g: &mut Grain, st: &Star, pert: &[Pert], dt: f64, c: f64, cull2: f64) -> bool {
    g.ttl -= dt as f32; // INFINITY stays INFINITY
    if g.ttl <= 0.0 {
        return false;
    }
    let beta = beta_of(st.l_over_m, g.size_um);
    let r = norm3(g.x - st.x, g.y - st.y, g.z - st.z).max(1e-6);
    let mut t_dyn = (r.powi(3) / st.gm).sqrt();
    for p in pert {
        let d = norm3(g.x - p.x, g.y - p.y, g.z - p.z).max(p.rc);
        t_dyn = t_dyn.min((d.powi(3) / p.gm).sqrt());
    }
    let n = ((dt * SUB_PER_ORBIT / (std::f64::consts::TAU * t_dyn)).ceil() as u32)
        .clamp(1, MAX_SUBSTEPS);
    let h = dt / n as f64;

    // KDK leapfrog: the accel evaluated at the end of one sub-step is exactly
    // the accel the next sub-step would recompute at its start, so carry it
    // forward and halve the number of `accel` calls.
    let (mut ax, mut ay, mut az) = accel(g, beta, st, pert, 0.0, c);
    for k in 0..n {
        let t1 = (k + 1) as f64 * h;
        g.vx += 0.5 * h * ax;
        g.vy += 0.5 * h * ay;
        g.vz += 0.5 * h * az;
        g.x += h * g.vx;
        g.y += h * g.vy;
        g.z += h * g.vz;
        let (ax2, ay2, az2) = accel(g, beta, st, pert, t1, c);
        g.vx += 0.5 * h * ax2;
        g.vy += 0.5 * h * ay2;
        g.vz += 0.5 * h * az2;
        ax = ax2;
        ay = ay2;
        az = az2;

        let (rx, ry, rz) = (
            g.x - (st.x + st.vx * t1),
            g.y - (st.y + st.vy * t1),
            g.z - (st.z + st.vz * t1),
        );
        let r2 = rx * rx + ry * ry + rz * rz;
        if r2 < st.r * st.r || r2 > cull2 {
            return false;
        }
        for p in pert {
            let (dx, dy, dz) = (
                g.x - (p.x + p.vx * t1),
                g.y - (p.y + p.vy * t1),
                g.z - (p.z + p.vz * t1),
            );
            if dx * dx + dy * dy + dz * dz < p.rc * p.rc {
                return false;
            }
        }
    }
    true
}

impl DustField {
    /// Advance every grain by `dt` (time units).
    ///
    /// Small fields stay sequential: the rayon dispatch + the `Vec<bool>`
    /// compaction cost more than the work they parallelise. Large fields
    /// keep the parallel integrator and one compaction pass.
    pub fn step(&mut self, b: &Bodies, dt: f64) {
        let pri = self.primary;
        if pri >= b.len() {
            return;
        }
        let m_sun = (b.m[pri] / M_SUN_ME).max(1e-9);
        let st = Star {
            x: b.x[pri],
            y: b.y[pri],
            z: b.z[pri],
            vx: b.vx[pri],
            vy: b.vy[pri],
            vz: b.vz[pri],
            gm: G * b.m[pri],
            r: b.contact_r(pri),
            l_over_m: luminosity_of(b, pri) / m_sun,
        };
        let cull = CULL_FACTOR * self.extent_gm;
        let pert = collect_perturbers(b, pri, cull);
        let c = c_sim() / pr_drag_boost();
        let cull2 = cull * cull;

        if self.grains.len() < SEQUENTIAL_GRAIN_THRESHOLD {
            self.grains
                .retain_mut(|g| step_grain(g, &st, &pert, dt, c, cull2));
        } else {
            let alive: Vec<bool> = self
                .grains
                .par_iter_mut()
                .map(|g| step_grain(g, &st, &pert, dt, c, cull2))
                .collect();
            let mut it = alive.into_iter();
            self.grains.retain(|_| it.next().unwrap_or(true));
        }
        self.version = self.version.wrapping_add(1);
    }

    fn emit_dir(
        &mut self,
        p: (f64, f64, f64, f64, f64, f64),
        mass: f64,
        kick: f64,
        dir: Option<(f64, f64, f64)>,
        rng: &mut XorShift,
    ) -> usize {
        // `n` is a const, so the scratch arrays live on the stack.
        let n = DUST_EMIT_GRAINS;
        if self.grains.len() + n > DUST_MAX_GRAINS || mass <= 0.0 {
            return 0;
        }
        // `dir` is set only for comet tails. Cap them lower than the rest.
        if dir.is_some() && self.grains.len() + n > DUST_COMET_FIELD_CAP {
            return 0;
        }
        let mut sizes = [0.0f64; DUST_EMIT_GRAINS];
        let mut weights = [0.0f64; DUST_EMIT_GRAINS];
        let mut wsum = 0.0f64;
        for k in 0..n {
            let s = draw_size(rng);
            let w = size_weight(s);
            sizes[k] = s;
            weights[k] = w;
            wsum += w;
        }

        for k in 0..n {
            let size = sizes[k];
            let weight = weights[k];
            let (dvx, dvy, dvz) = if let Some((ux, uy, uz)) = dir {
                // 1. Unit vector along the comet's current velocity.
                let speed = norm3(p.3, p.4, p.5).max(1e-9);
                let (vx_hat, vy_hat, vz_hat) = (p.3 / speed, p.4 / speed, p.5 / speed);

                // 2. Blend the anti-sunward direction with the backward
                // velocity. A higher sweep strongly tilts the cone backward.
                let sweep = 1.5;
                let base_x = ux - vx_hat * sweep;
                let base_y = uy - vy_hat * sweep;
                let base_z = uz - vz_hat * sweep;
                let base_len = norm3(base_x, base_y, base_z).max(1e-9);
                let (bx, by, bz) = (base_x / base_len, base_y / base_len, base_z / base_len);

                // 3. Random cone spread makes the tail fan out. The fan
                // rotates about the orbit normal (+z for a planar orbit).
                let spread = 0.8;
                let ang = sample_normal(rng, 0.0, spread * 0.5);
                let (sa, ca) = ang.sin_cos();
                let (kx, ky, kz) = {
                    let (cx, cy, cz) = (
                        uy * vz_hat - uz * vy_hat,
                        uz * vx_hat - ux * vz_hat,
                        ux * vy_hat - uy * vx_hat,
                    );
                    let cn = (cx * cx + cy * cy + cz * cz).sqrt();
                    if uz == 0.0 && vz_hat == 0.0 || cn < 1e-9 {
                        (0.0, 0.0, 1.0)
                    } else {
                        (cx / cn, cy / cn, cz / cn)
                    }
                };
                // Rodrigues rotation of b about k (b is perpendicular to k
                // for a real tail; the k·b term covers the rest).
                let kb = kx * bx + ky * by + kz * bz;
                let (cxb, cyb, czb) = (ky * bz - kz * by, kz * bx - kx * bz, kx * by - ky * bx);
                let tx = bx * ca + cxb * sa + kx * kb * (1.0 - ca);
                let ty = by * ca + cyb * sa + ky * kb * (1.0 - ca);
                let tz = bz * ca + czb * sa + kz * kb * (1.0 - ca);

                // 4. Small ejection speed: radiation pressure (beta) does
                // most of the work, so the dust lags behind and curves.
                let v_kick = kick * (0.01 + 0.05 * rng.next_f64());
                (tx * v_kick, ty * v_kick, tz * v_kick)
            } else {
                // Isotropic in the orbital plane (collisions); the vertical
                // velocity is inherited from the source.
                (
                    sample_normal(rng, 0.0, kick),
                    sample_normal(rng, 0.0, kick),
                    0.0,
                )
            };

            // Offset the initial position along the tail direction.
            // Dust is only stepped every `DUST_STEP_INTERVAL`, so without
            // this offset the un-stepped dust forms a flat wall at the
            // source position; spreading it out along the tail makes the
            // leading edge pointy instead of squared-off.
            let (px, py, pz) = if let Some((ux, uy, uz)) = dir {
                let spread_dist = rng.next_f64() * 0.05;
                (
                    p.0 + ux * spread_dist,
                    p.1 + uy * spread_dist,
                    p.2 + uz * spread_dist,
                )
            } else {
                (p.0, p.1, p.2)
            };

            self.grains.push(Grain {
                x: px,
                y: py,
                z: pz,
                vx: p.3 + dvx,
                vy: p.4 + dvy,
                vz: p.5 + dvz,
                mass: mass * weight / wsum,
                size_um: size,
                ttl: if dir.is_some() {
                    (COMET_DUST_LIFE_TU * (0.5 + rng.next_f64())) as f32
                } else {
                    NONCOMET_DUST_LIFE_TU as f32
                },
            });
        }
        self.version = self.version.wrapping_add(1);
        n
    }

    fn emit(
        &mut self,
        p: (f64, f64, f64, f64, f64, f64),
        mass: f64,
        kick: f64,
        rng: &mut XorShift,
    ) -> usize {
        self.emit_dir(p, mass, kick, None, rng)
    }
}

/// Deterministic private stream for one dust emission.
///
/// Dust is cosmetic, so the stream is keyed on the field's own state (primary
/// id, version, grain count) and the emitted mass — never on `b.rng`, whose
/// draws are the spawn/event contract. `deposit` used to consume the system
/// stream, so a collision's dust output renumbered every later draw and a full
/// field (which returns before drawing) changed the stream relative to an
/// empty one.
fn dust_rng(primary_id: u64, version: u64, grains: usize, salt: u64) -> XorShift {
    let key = primary_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ version.wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ (grains as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ salt;
    let mut rng = XorShift::new(super::rng::mix64(key) as u128);
    rng.next_u32();
    rng
}

pub fn deposit(
    b: &mut Bodies,
    x: f64,
    y: f64,
    z: f64,
    vx: f64,
    vy: f64,
    vz: f64,
    mass: f64,
    dir: Option<(f64, f64, f64)>,
    kick_scale: f64,
) -> usize {
    let mut fields = std::mem::take(&mut b.dust_fields);
    let mut added = 0usize;
    for f in fields.iter_mut() {
        let p = f.primary;
        if p >= b.len() {
            continue;
        }
        let r = norm3(x - b.x[p], y - b.y[p], z - b.z[p]);
        if r < f.extent_gm {
            let vc = (G * b.m[p] / r.max(1e-6)).sqrt();
            let kick = DUST_EJECT_FRAC * vc * kick_scale;
            // Private, field-keyed stream: `b.rng` is never touched here.
            let mut rng = dust_rng(b.id[p], f.version, f.grains.len(), mass.to_bits());
            added = f.emit_dir((x, y, z, vx, vy, vz), mass, kick, dir, &mut rng);
            break;
        }
    }
    b.dust_fields = fields;
    added
}

/// Add an expanding spherical shell of tracer grains around `primary`.
///
/// This is the visible ejecta of a star that has just shed its envelope (a
/// planetary nebula) or exploded (a supernova). The grains are ordinary dust
/// tracers: massless statistically, stepped by the same `DustField::step`, and
/// rendered as the same soft points. `lost_mass` is the ejected mass in Earth
/// masses (the star's pre-remnant mass minus the remnant); it only scales the
/// per-tracer weight. `speed` is the radial expansion speed in simulation
/// units (Gm/TU); the caller picks it from the remnant's escape speed and a
/// per-kind visual factor.
///
/// The shell gets its own field when the primary has none (a companion star in
/// a multi-star system), and otherwise joins the primary's existing field.
pub fn eject_shell(
    b: &mut Bodies,
    primary: usize,
    lost_mass: f64,
    launch_r: f64,
    speed: f64,
    n: usize,
) {
    if b.is_empty()
        || primary >= b.len()
        || !(lost_mass > 0.0)
        || !(launch_r > 0.0 && launch_r.is_finite())
        || !(speed > 0.0 && speed.is_finite())
        || n == 0
    {
        return;
    }
    let mut fields = std::mem::take(&mut b.dust_fields);
    let idx = if let Some(i) = fields.iter().position(|f| f.primary == primary) {
        i
    } else {
        if fields.len() >= DUST_FIELD_CAP {
            b.dust_fields = fields;
            return;
        }
        fields.push(DustField {
            primary,
            extent_gm: (2.0 * launch_r).max(200.0),
            grains: Vec::new(),
            version: 0,
        });
        fields.len() - 1
    };
    let f = &mut fields[idx];
    // Keep the shell inside the field's cull radius. The shell expands, so a
    // field that previously only held a tight belt must grow.
    f.extent_gm = f.extent_gm.max(2.0 * launch_r);
    let n = n.min(DUST_MAX_GRAINS.saturating_sub(f.grains.len()));
    if n == 0 {
        b.dust_fields = fields;
        return;
    }
    let mut rng = dust_rng(
        b.id[primary],
        f.version,
        f.grains.len(),
        lost_mass.to_bits() ^ n as u64,
    );
    let m_grain = lost_mass / n as f64;
    let (px, py, pz) = (b.x[primary], b.y[primary], b.z[primary]);
    let (pvx, pvy, pvz) = (b.vx[primary], b.vy[primary], b.vz[primary]);
    for _ in 0..n {
        // Uniform direction on the sphere: z uniform in [-1, 1], azimuth
        // uniform. No shared RNG stream is touched.
        let z = 2.0 * rng.next_f64() - 1.0;
        let phi = rng.next_f64() * std::f64::consts::TAU;
        let s = (1.0 - z * z).max(0.0).sqrt();
        let (sx, sy, sz) = (s * phi.cos(), s * phi.sin(), z);
        f.grains.push(Grain {
            x: px + sx * launch_r,
            y: py + sy * launch_r,
            z: pz + sz * launch_r,
            vx: pvx + sx * speed,
            vy: pvy + sy * speed,
            vz: pvz + sz * speed,
            mass: m_grain,
            size_um: draw_size(&mut rng),
            ttl: f32::INFINITY,
        });
    }
    f.version = f.version.wrapping_add(1);
    b.dust_fields = fields;
}

/// (a, e, periapsis angle) of body `i` about `p`, or `None` if unbound.
/// Also returns the inclination and longitude of the ascending node (both 0
/// for a planar orbit); then the periapsis angle is measured from the node.
fn elements(b: &Bodies, i: usize, p: usize) -> Option<(f64, f64, f64, f64, f64)> {
    let (dx, dy, dz) = (b.x[i] - b.x[p], b.y[i] - b.y[p], b.z[i] - b.z[p]);
    let (dvx, dvy, dvz) = (b.vx[i] - b.vx[p], b.vy[i] - b.vy[p], b.vz[i] - b.vz[p]);
    let r = norm3(dx, dy, dz).max(1e-12);
    let v2 = dvx * dvx + dvy * dvy + dvz * dvz;
    let mu = G * (b.m[p] + b.m[i]);
    let rv = dx * dvx + dy * dvy + dz * dvz;
    let ex = ((v2 - mu / r) * dx - rv * dvx) / mu;
    let ey = ((v2 - mu / r) * dy - rv * dvy) / mu;
    let ez = ((v2 - mu / r) * dz - rv * dvz) / mu;
    let inv = 2.0 / r - v2 / mu;
    if !(inv > 1e-12) {
        return None;
    }
    let ecc = norm3(ex, ey, ez).min(0.95);
    let (hx, hy, hz) = (
        dy * dvz - dz * dvy,
        dz * dvx - dx * dvz,
        dx * dvy - dy * dvx,
    );
    let hn = (hx * hx + hy * hy + hz * hz).sqrt();
    // Planar orbits (h along ±z) keep the original 2D periapsis angle.
    if hx == 0.0 && hy == 0.0 || hn == 0.0 {
        return Some((1.0 / inv, ecc, ey.atan2(ex), 0.0, 0.0));
    }
    let inc = (hz / hn).clamp(-1.0, 1.0).acos();
    let node = hx.atan2(-hy); // node vector = ẑ × h = (-hy, hx, 0)
    let (sn, cn) = node.sin_cos();
    // Periapsis angle in the orbital plane, from the ascending node.
    let e_par = ex * cn + ey * sn;
    let e_perp = (-ex * sn + ey * cn) * inc.cos() + ez * inc.sin();
    Some((1.0 / inv, ecc, e_perp.atan2(e_par), inc, node))
}

/// Just the semi-major axis (no eccentricity / periapsis needed for grinding).
/// Returns `None` if unbound, matching `elements`.
fn semi_major_axis(b: &Bodies, i: usize, p: usize) -> Option<f64> {
    let dx = b.x[i] - b.x[p];
    let dy = b.y[i] - b.y[p];
    let dz = b.z[i] - b.z[p];
    let dvx = b.vx[i] - b.vx[p];
    let dvy = b.vy[i] - b.vy[p];
    let dvz = b.vz[i] - b.vz[p];
    let r = norm3(dx, dy, dz).max(1e-12);
    let v2 = dvx * dvx + dvy * dvy + dvz * dvz;
    let mu = G * (b.m[p] + b.m[i]);
    let inv = 2.0 / r - v2 / mu;
    (inv > 1e-12).then(|| 1.0 / inv)
}

/// One dust field per system from its belt and rubble bodies. Each source
/// body releases grains on its own orbit, with the phase uniform in mean
/// anomaly and small scatter in a, e and the periapsis angle (a steady ring).
/// `None` means one system covering all bodies.
pub fn init_fields(b: &mut Bodies, ranges: Option<&[(usize, usize)]>) {
    let ranges: Vec<(usize, usize)> = ranges
        .map(|r| r.to_vec())
        .unwrap_or_else(|| vec![(0, b.len())]);
    let mut rng = std::mem::replace(&mut b.rng, XorShift::new(1));
    for (start, end) in ranges {
        let Some(pri) = (start..end)
            .filter(|&i| is_host_kind(b.kind[i]))
            .max_by(|&i, &j| b.m[i].total_cmp(&b.m[j]))
        else {
            continue;
        };
        let mut extent = 100.0f64;
        for i in start..end {
            if i == pri {
                continue;
            }
            let d = norm3(b.x[i] - b.x[pri], b.y[i] - b.y[pri], b.z[i] - b.z[pri]);
            let apo = orbit_info(b, i, pri).apo;
            extent = extent.max(if apo.is_finite() { apo.min(d * 3.0) } else { d });
        }
        let extent = (extent * 1.2).max(200.0);

        let sources: Vec<usize> = (start..end)
            .filter(|&i| i != pri && (b.origin[i].is_belt() || b.origin[i].is_rubble()))
            .collect();
        let per = (DUST_MAX_GRAINS / sources.len().max(1)).clamp(4, DUST_GRAINS_PER_BODY);
        let mut grains = Vec::with_capacity(sources.len() * per);
        for &i in &sources {
            let Some((a0, e0, w0, inc0, node0)) = elements(b, i, pri) else {
                continue;
            };
            let total = DUST_TO_BELT_MASS * b.m[i];
            let sizes: Vec<f64> = (0..per).map(|_| draw_size(&mut rng)).collect();
            let wsum: f64 = sizes.iter().map(|&s| size_weight(s)).sum();
            for &size in &sizes {
                let a = a0 * (1.0 + 0.03 * sample_normal(&mut rng, 0.0, 1.0)).max(0.5);
                let e = (e0 + 0.02 * sample_normal(&mut rng, 0.0, 1.0)).clamp(0.0, 0.95);
                let w = w0 + 0.05 * sample_normal(&mut rng, 0.0, 1.0);
                let ma = rng.next_f64() * std::f64::consts::TAU;
                let nu = true_anomaly(solve_kepler(ma, e), e);
                let (x, y, z, vx, vy, vz) =
                    kepler_state_incl(G * b.m[pri], a, e, nu, w, inc0, node0);
                grains.push(Grain {
                    x: b.x[pri] + x,
                    y: b.y[pri] + y,
                    z: b.z[pri] + z,
                    vx: b.vx[pri] + vx,
                    vy: b.vy[pri] + vy,
                    vz: b.vz[pri] + vz,
                    mass: total * size_weight(size) / wsum,
                    size_um: size,
                    ttl: f32::INFINITY,
                });
            }
        }
        b.dust_fields.push(DustField {
            primary: pri,
            extent_gm: extent,
            grains,
            version: DUST_VERSION_COUNTER.fetch_add(1_000_000, AtomicOrdering::Relaxed),
        });
    }
    b.rng = rng;
}

/// Diagnostics for `NBODY_TIMING`: nanoseconds spent in `evolve` since the
/// last reset (the reader swaps it to 0), and the total grain count after the
/// most recent step. Relaxed atomics, so the cost is negligible.
pub static DUST_STAT_NS: AtomicU64 = AtomicU64::new(0);
pub static DUST_STAT_GRAINS: AtomicU64 = AtomicU64::new(0);

/// Grains per extra stride of dust update interval, and its cap.
const DUST_LOD_GRAINS: usize = 30_000;
const DUST_LOD_MAX_STRIDE: usize = 4;

/// A dust update in progress. Fields are advanced one at a time so the caller
/// can release the bodies lock between fields (see `evolve_run`).
pub struct DustPass {
    dt_field: f64,
    next: usize,
    ns: u64,
}

/// Decide whether this step updates dust, and set up the pass. Runs every
/// `DUST_STEP_INTERVAL` physics steps (more rarely with many grains).
pub fn evolve_begin(b: &Bodies, dt: f64) -> Option<DustPass> {
    if b.dust_fields.is_empty() {
        return None;
    }
    // Level of detail: dust is visual-only, so with many grains (many
    // systems) update it less often, in proportion to the grain count.
    let total: usize = b.dust_fields.iter().map(|f| f.grains.len()).sum();
    let stride = (total / DUST_LOD_GRAINS).clamp(1, DUST_LOD_MAX_STRIDE) as u64;
    let interval = DUST_STEP_INTERVAL * stride;
    if !b.stats.steps.is_multiple_of(interval) {
        return None;
    }
    Some(DustPass {
        dt_field: dt * interval as f64,
        next: 0,
        ns: 0,
    })
}

/// Advance fields until done (true) or `keep_going` says stop between fields
/// (false; call again to resume). The result is identical to advancing all
/// fields in one go: same order, same RNG stream.
pub fn evolve_run(
    b: &mut Bodies,
    pass: &mut DustPass,
    mut keep_going: impl FnMut() -> bool,
) -> bool {
    while pass.next < b.dust_fields.len() {
        let t0 = std::time::Instant::now();
        let i = pass.next;
        let placeholder = DustField {
            primary: 0,
            extent_gm: 0.0,
            grains: Vec::new(),
            version: 0,
        };
        let mut f = std::mem::replace(&mut b.dust_fields[i], placeholder);
        f.step(b, pass.dt_field);
        // Belt grinding draws from a private, field-keyed stream, so a dust
        // update cannot renumber the system RNG (and the old take/restore of
        // `b.rng` could not lose it on a panic).
        let key_id = b.id.get(f.primary).copied().unwrap_or(f.primary as u64);
        let mut rng = dust_rng(key_id, f.version, f.grains.len(), 0);
        grind_belts(b, &mut f, pass.dt_field, &mut rng);
        b.dust_fields[i] = f;
        pass.next += 1;
        pass.ns += t0.elapsed().as_nanos() as u64;
        if pass.next < b.dust_fields.len() && !keep_going() {
            return false;
        }
    }
    DUST_STAT_NS.fetch_add(pass.ns, AtomicOrdering::Relaxed);
    let total: u64 = b.dust_fields.iter().map(|f| f.grains.len() as u64).sum();
    DUST_STAT_GRAINS.store(total, AtomicOrdering::Relaxed);
    true
}

/// Advance every field in one call.
pub fn evolve(b: &mut Bodies, dt: f64) {
    if let Some(mut p) = evolve_begin(b, dt) {
        evolve_run(b, &mut p, || true);
    }
}

/// Collisional evolution of the belt bodies about the field's primary.
///
/// Each belt body sheds mass to dust at a rate that follows the belt mass
/// and the orbital period: heavier belts collide more, inner bodies orbit
/// faster. A shedding event removes `BELT_GRIND_CHUNK` of the body's mass,
/// and the mass goes to the field as dust at the body's position and velocity
/// plus an ejection kick. The body's velocity is left unchanged while its mass
/// drops, so the resolved system loses `dm·v` of momentum at the event; the
/// dust field is a statistical overlay, not a momentum sink. A future recoil
/// would subtract `dm·v_gas` from the body and give it to the grains. The
/// energy ledger books the mass loss.
pub fn grind_belts(b: &mut Bodies, f: &mut DustField, dt: f64, rng: &mut XorShift) {
    let pri = f.primary;
    if pri >= b.len() {
        return;
    }
    // Physical mode disables the demo grinding entirely; skip the population
    // scan and the per-body orbital elements in that case (the default).
    let rate_per_orbit = belt_grind_per_orbit();
    if !(rate_per_orbit > 0.0) {
        return;
    }
    let mu = G * b.m[pri];
    let members: Vec<(usize, f64)> = (0..b.len())
        .filter(|&i| i != pri && !b.dead[i] && b.origin[i].is_belt())
        .filter(|&i| norm3(b.x[i] - b.x[pri], b.y[i] - b.y[pri], b.z[i] - b.z[pri]) < f.extent_gm)
        .filter_map(|i| semi_major_axis(b, i, pri).map(|a| (i, a)))
        .collect();
    let belt_mass: f64 = members.iter().map(|&(i, _)| b.m[i]).sum();
    let rate = rate_per_orbit * (belt_mass / BELT_GRIND_M_REF).clamp(0.01, 100.0);
    for (i, a) in members {
        let m = b.m[i];
        if m < BELT_GRIND_MIN_M || f.grains.len() + DUST_EMIT_GRAINS > DUST_MAX_GRAINS {
            continue;
        }
        let period = std::f64::consts::TAU * (a.powi(3) / mu).sqrt();
        let p_event = (rate * dt / period / BELT_GRIND_CHUNK).min(1.0);
        if rng.next_f64() >= p_event {
            continue;
        }
        let dm = BELT_GRIND_CHUNK * m;
        let r = norm3(b.x[i] - b.x[pri], b.y[i] - b.y[pri], b.z[i] - b.z[pri]).max(1e-6);
        let vc = (mu / r).sqrt();
        mark_energy(b);
        b.set_mass(i, m - dm);
        f.emit(
            (b.x[i], b.y[i], b.z[i], b.vx[i], b.vy[i], b.vz[i]),
            dm,
            DUST_EJECT_FRAC * vc,
            rng,
        );
    }
}
