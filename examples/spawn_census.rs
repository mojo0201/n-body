//! Spawn-population census: what `spawn_system` actually generates, printed
//! beside the observed rate each channel is calibrated against.
//!
//!     cargo run --release --example spawn_census -- [--seeds N] [--count N] [--relax]
//!
//! Early evolution is off by default so the numbers describe what the *spawner*
//! produces; `--relax` runs the full relaxation pass (an order of magnitude
//! slower, and that pass itself thins planet counts).
use nbody_rust::physics::*;

fn arg(name: &str, default: usize) -> usize {
    let args: Vec<String> = std::env::args().collect();
    args.windows(2)
        .find(|w| w[0] == name)
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(default)
}

fn has_flag(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}

/// Semi-major axis (AU) and eccentricity of body `i` about its parent, from
/// vis-viva and the eccentricity vector in 3D.
fn elements(b: &Bodies, i: usize) -> Option<(f64, f64)> {
    let p = find_parent(b, i)?;
    if p == i {
        return None;
    }
    let (dx, dy, dz) = (b.x[i] - b.x[p], b.y[i] - b.y[p], b.z[i] - b.z[p]);
    let (vx, vy, vz) = (b.vx[i] - b.vx[p], b.vy[i] - b.vy[p], b.vz[i] - b.vz[p]);
    let r = (dx * dx + dy * dy + dz * dz).sqrt();
    let v2 = vx * vx + vy * vy + vz * vz;
    let mu = G * (b.m[p] + b.m[i]);
    if !r.is_finite() || r <= 0.0 || !mu.is_finite() || mu <= 0.0 {
        return None;
    }
    let a = 1.0 / (2.0 / r - v2 / mu);
    let rv = dx * vx + dy * vy + dz * vz;
    let c = v2 - mu / r;
    let (ex, ey, ez) = (c * dx - rv * vx, c * dy - rv * vy, c * dz - rv * vz);
    let e = (ex * ex + ey * ey + ez * ez).sqrt() / mu;
    Some((a / au_in_gm(), e))
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn pct(part: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        100.0 * part as f64 / total as f64
    }
}

#[derive(Default)]
struct Census {
    n: usize,
    kind: [usize; 5], // MS, BD, WD, NS, BH
    m_star: Vec<f64>,
    n_bin: usize,
    n_s: usize,
    n_p: usize,
    bin_period: Vec<f64>,
    bin_q: Vec<f64>,
    n_hosts_with_planet: usize,
    n_terr: usize,
    n_nep: usize,
    n_giant: usize,
    a_all: Vec<f64>,
    e_terr: Vec<f64>,
    e_nep: Vec<f64>,
    e_giant: Vec<f64>,
    n_hj: usize,
    n_fgk_hosts: usize,
    n_hj_companion: usize,
    n_hot_nep: usize,
    n_cbp: usize,
    n_moons: usize,
    n_belt_systems: usize,
    belt_bodies: usize,
    n_comets: usize,
    n_bodies: Vec<usize>,
    n_multi: usize,
    n_multi_populated: usize,
    n_outer: usize,
    n_outer_planet: usize,
    n_single: usize,
    n_chain: usize,
    n_giant_host: usize,
    n_chain_giant: usize,
    n_multi_giant: usize,
    n_chain_multi: usize,
    n_warm: usize,
    n_joint_hj: usize,
    n_belt_both: usize,
    n_belt_chain: usize,
    n_belt_giant: usize,
    n_belt_neither: usize,
    belt_ir_expected: f64,
    n_single_old: usize,
    belt_ir_old: f64,
    n_usp: usize,
    n_jfc: usize,
    n_lpc: usize,
    n_bd_comp: usize,
    ages: Vec<f64>,
    spins_days: Vec<f64>,
}

impl Census {
    fn add(&mut self, b: &Bodies, info: SystemInfo) {
        let au = au_in_gm();
        self.n += 1;
        self.n_bodies.push(b.len());
        let k = match b.kind[0] {
            BodyKind::Star => 0,
            BodyKind::BrownDwarf => 1,
            BodyKind::WhiteDwarf => 2,
            BodyKind::NeutronStar => 3,
            _ => 4,
        };
        self.kind[k] += 1;
        if k == 0 {
            self.m_star.push(b.m[0] / M_SUN_ME);
        }
        if let Some(bi) = info.binary {
            self.n_bin += 1;
            self.bin_period.push(bi.period_days);
            self.bin_q.push(bi.mass_ratio);
            if b.kind[bi.companion] == BodyKind::BrownDwarf {
                self.n_bd_comp += 1;
            }
            match bi.arch {
                BinaryArch::PType => self.n_p += 1,
                _ => self.n_s += 1,
            }
        }
        if b.kind[0] == BodyKind::Star {
            let age = b.age_gyr[0];
            self.ages.push(age);
            let p_days = spin_period_s(b, 0) / 86_400.0;
            if p_days.is_finite() && p_days > 0.0 {
                self.spins_days.push(p_days);
            }
        }
        let m_sun = b.m[0] / M_SUN_ME;
        let fgk = b.kind[0] == BodyKind::Star && (0.5..=2.0).contains(&m_sun);
        if fgk {
            self.n_fgk_hosts += 1;
        }
        let mut planets = 0usize;
        for i in 1..b.len() {
            if b.origin[i].is_belt() {
                self.belt_bodies += 1;
                continue;
            }
            if b.origin[i] == BodyOrigin::Comet {
                self.n_comets += 1;
                // Jupiter-family comets are the short-period tail (a < 10 AU);
                // the rest are the Oort-cloud population.
                if elements(b, i).is_some_and(|(a, e)| a < 10.0 && e < 0.8) {
                    self.n_jfc += 1;
                } else {
                    self.n_lpc += 1;
                }
                continue;
            }
            if b.origin[i] != BodyOrigin::Spawned {
                continue;
            }
            if !matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet) {
                continue;
            }
            let Some(parent) = find_parent(b, i) else {
                continue;
            };
            if matches!(b.kind[parent], BodyKind::Planet | BodyKind::DwarfPlanet) {
                self.n_moons += 1;
                continue;
            }
            planets += 1;
            let Some((a, e)) = elements(b, i) else {
                continue;
            };
            self.a_all.push(a);
            let m = b.m[i];
            let m_host = b.m[parent].max(1.0) / M_SUN_ME;
            let p_days = 365.25 * (a * a * a / m_host).sqrt();
            if m < 5.0 {
                self.n_terr += 1;
                self.e_terr.push(e);
                // A USP is defined by period, not by an absolute semi-major
                // axis: a 2-day chain planet around a 0.1 M☉ star sits inside
                // 0.02 AU without being an ultra-short-period planet.
                if p_days < 1.05 {
                    self.n_usp += 1;
                }
            } else if m < 50.0 {
                self.n_nep += 1;
                self.e_nep.push(e);
                if a < 0.15 {
                    self.n_hot_nep += 1;
                }
            } else {
                self.n_giant += 1;
                self.e_giant.push(e);
                if fgk && a < 0.1 {
                    self.n_hj += 1;
                    let outer = (1..b.len()).any(|j| {
                        j != i
                            && b.kind[j] == BodyKind::Planet
                            && b.origin[j] == BodyOrigin::Spawned
                            && b.m[j] > 50.0
                            && ((b.x[j] - b.x[0]).powi(2) + (b.y[j] - b.y[0]).powi(2)).sqrt() / au
                                > 1.0
                    });
                    self.n_hj_companion += outer as usize;
                }
            }
            if info.binary.is_some_and(|bi| bi.arch == BinaryArch::PType) {
                self.n_cbp += 1;
            }
        }
        if planets > 0 {
            self.n_hosts_with_planet += 1;
        }
        if (1..b.len()).any(|i| b.origin[i].is_belt()) {
            self.n_belt_systems += 1;
        }
        // Every component of a multiple keeps its own disc, so each star should
        // have bodies of its own. Attribution by nearest star, which is
        // unambiguous inside a system (a frame's bodies stay within its
        // stability zone, well inside the halfway point between the stars).
        let hosts: Vec<usize> = (0..b.len()).filter(|&i| is_host_kind(b.kind[i])).collect();
        if hosts.len() > 1 {
            self.n_multi += 1;
            let mut count = vec![0usize; hosts.len()];
            for i in 0..b.len() {
                if is_host_kind(b.kind[i]) {
                    continue;
                }
                let mut nearest = 0usize;
                let mut best = f64::INFINITY;
                for (k, &h) in hosts.iter().enumerate() {
                    let d = (b.x[i] - b.x[h]).powi(2)
                        + (b.y[i] - b.y[h]).powi(2)
                        + (b.z[i] - b.z[h]).powi(2);
                    if d < best {
                        best = d;
                        nearest = k;
                    }
                }
                // A parented planet belongs to its host even when a very wide
                // hierarchy makes raw distance marginally favour another star;
                // parentless debris uses the nearest star.
                if let Some(p) = find_parent(b, i)
                    && is_host_kind(b.kind[p])
                    && let Some(k) = hosts.iter().position(|&h| h == p)
                {
                    count[k] += 1;
                    continue;
                }
                count[nearest] += 1;
            }
            self.n_multi_populated += count.iter().all(|&c| c > 0) as usize;
        }
        // Each outer star of a hierarchy carries a system of its own, not only
        // a ring. Attribution is `find_parent`'s (mass-weighted nearest host),
        // the same call the renderer and the early-evolution pass use.
        for &s in hosts.iter().skip(2) {
            self.n_outer += 1;
            let has = (0..b.len()).any(|i| {
                b.origin[i] == BodyOrigin::Spawned
                    && matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet)
                    && find_parent(b, i) == Some(s)
            });
            self.n_outer_planet += has as usize;
        }
        // Joint architecture of single-star systems. The channels are drawn
        // independently, so this matrix is where a wrong joint prior shows.
        if hosts.len() == 1 {
            let host = hosts[0];
            let (mut n_chain, mut n_giant) = (0usize, 0usize);
            let (mut warm, mut hj) = (false, false);
            for i in 1..b.len() {
                if b.origin[i] != BodyOrigin::Spawned
                    || !matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet)
                {
                    continue;
                }
                if find_parent(b, i) != Some(host) {
                    continue;
                }
                let Some((a_au, _)) = elements(b, i) else {
                    continue;
                };
                let m = b.m[i];
                if m > 50.0 {
                    n_giant += 1;
                    if a_au < 0.1 {
                        hj = true;
                    } else if a_au < 1.0 {
                        warm = true;
                    }
                } else if m <= 30.0 && a_au < 1.0 {
                    n_chain += 1;
                }
            }
            let has_chain = n_chain >= 2;
            let has_giant = n_giant > 0;
            self.n_single += 1;
            self.n_chain += has_chain as usize;
            self.n_giant_host += has_giant as usize;
            self.n_chain_giant += (has_chain && has_giant) as usize;
            self.n_multi_giant += (n_giant >= 2) as usize;
            self.n_chain_multi += (has_chain && n_giant >= 2) as usize;
            self.n_warm += (warm && has_giant) as usize;
            self.n_joint_hj += (hj && has_giant) as usize;
            let has_belt = (1..b.len()).any(|i| b.origin[i].is_belt());
            if has_chain && has_giant {
                self.n_belt_both += has_belt as usize;
            } else if has_chain {
                self.n_belt_chain += has_belt as usize;
            } else if has_giant {
                self.n_belt_giant += has_belt as usize;
            } else {
                self.n_belt_neither += has_belt as usize;
            }
            // Intrinsic belts vs what a 24-μm excess survey would detect.
            // The spawner carries the belt model mass out in `SystemInfo`, so
            // this does not depend on the body-count slider (the tracers in
            // `Bodies` are a budget-dependent display sample).
            self.belt_ir_expected += info.belt_ir_expected;
            // The survey comparison is for old solar-type stars; young systems
            // still have their bright birth disk and are reported separately.
            let m_host = b.m[host] / M_SUN_ME;
            if b.age_gyr[host] > EARLY_MAX_AGE_GYR && (0.5..=1.5).contains(&m_host) {
                self.n_single_old += 1;
                self.belt_ir_old += info.belt_ir_expected;
            }
        }
    }
}

fn median_usize(v: &mut [usize]) -> usize {
    v.sort_unstable();
    v[v.len() / 2]
}

fn main() {
    let seeds = arg("--seeds", 200) as u128;
    let count = arg("--count", 600);
    let relax = has_flag("--relax");
    set_early_evolution(relax);
    let mut c = Census::default();
    for seed in 0..seeds {
        let mut b = Bodies::with_capacity(count);
        let info = spawn_system_with_info(&mut b, count, seed);
        b.refresh_parent_cache();
        c.add(&b, info);
    }
    let n = c.n;
    let planets = c.n_terr + c.n_nep + c.n_giant;

    let (mut nb, mut ms) = (c.n_bodies.clone(), c.m_star.clone());
    let (mut bp, mut bq) = (c.bin_period.clone(), c.bin_q.clone());
    let (mut et, mut en, mut eg) = (c.e_terr.clone(), c.e_nep.clone(), c.e_giant.clone());
    let (mut ages, mut spins) = (c.ages.clone(), c.spins_days.clone());
    let (med_age, med_spin) = (median(&mut ages), median(&mut spins));
    let young_age = c.ages.iter().filter(|&&a| a < 0.5).count();
    let thick_age = c.ages.iter().filter(|&&a| a > 10.0).count();
    let below = ms.iter().filter(|&&m| m < 0.5).count();
    let above = ms.iter().filter(|&&m| m > 1.0).count();
    let med_bodies = median_usize(&mut nb);
    let (med_m, med_p, med_q) = (median(&mut ms), median(&mut bp), median(&mut bq));
    let (med_et, med_en, med_eg) = (median(&mut et), median(&mut en), median(&mut eg));
    let a_n = c.a_all.len();
    let (a1, a2, a3, a4) = (
        c.a_all.iter().filter(|&&x| x < 0.1).count(),
        c.a_all.iter().filter(|&&x| (0.1..1.0).contains(&x)).count(),
        c.a_all
            .iter()
            .filter(|&&x| (1.0..10.0).contains(&x))
            .count(),
        c.a_all.iter().filter(|&&x| x >= 10.0).count(),
    );

    println!(
        "seeds {n}  bodies/system requested {count}  early evolution {relax}\n\
         produced median {med_bodies}  (min {} max {})",
        *c.n_bodies.iter().min().unwrap(),
        *c.n_bodies.iter().max().unwrap()
    );
    println!(
        "\nprimary   MS {:.1}%  BD {:.1}%  WD {:.1}%  NS {:.1}%  BH {:.1}%   (birth mix 86% star / 14% BD)",
        pct(c.kind[0], n),
        pct(c.kind[1], n),
        pct(c.kind[2], n),
        pct(c.kind[3], n),
        pct(c.kind[4], n)
    );
    println!(
        "M*        median {med_m:.2} Msun  <0.5: {:.1}%  >1.0: {:.1}%   (birth draws: median 0.33, 61% below 0.5; massive hosts are already remnants)",
        pct(below, ms.len()),
        pct(above, ms.len())
    );
    println!(
        "binary    {:.1}% of systems  S {} P {}  BD companions {}  median P {med_p:.3e} d  median q {med_q:.2}",
        pct(c.n_bin, n),
        c.n_s,
        c.n_p,
        c.n_bd_comp
    );
    println!(
        "age       median {med_age:.1} Gyr  <0.5: {:.0}%  >10: {:.0}%   median spin {med_spin:.1} d",
        pct(young_age, c.ages.len()),
        pct(thick_age, c.ages.len())
    );
    println!(
        "multiple  every star carries bodies in {:.0}% of them ({}/{})   (each component keeps its own disc)",
        pct(c.n_multi_populated, c.n_multi),
        c.n_multi_populated,
        c.n_multi
    );
    println!(
        "outer     {:.0}% of outer stars have planets ({}/{})   (each component keeps its own system)",
        pct(c.n_outer_planet, c.n_outer),
        c.n_outer_planet,
        c.n_outer
    );
    let neither = c
        .n_single
        .saturating_sub(c.n_chain + c.n_giant_host)
        .saturating_add(c.n_chain_giant);
    println!(
        "joint     singles {}: chain {:.0}%  giant {:.0}%  both {:.0}%  P(chain|giant) {:.0}%  P(giant|chain) {:.0}%",
        c.n_single,
        pct(c.n_chain, c.n_single),
        pct(c.n_giant_host, c.n_single),
        pct(c.n_chain_giant, c.n_single),
        pct(c.n_chain_giant, c.n_giant_host),
        pct(c.n_chain_giant, c.n_chain)
    );
    println!(
        "          warm {:.0}% of giants  HJ {:.0}%  multi-giant {:.0}% (chain+multi {})  \
         belt | chain {:.0}% | giant {:.0}% | neither {:.0}%",
        pct(c.n_warm, c.n_giant_host),
        pct(c.n_joint_hj, c.n_giant_host),
        pct(c.n_multi_giant, c.n_giant_host),
        c.n_chain_multi,
        pct(c.n_belt_both + c.n_belt_chain, c.n_chain),
        pct(c.n_belt_both + c.n_belt_giant, c.n_giant_host),
        pct(c.n_belt_neither, neither)
    );
    println!(
        "IR excess {:.0}% of old solar-type singles (proxy for a 24-μm excess survey; {:.0}% of all singles); belts intrinsic in {:.0}% of systems",
        100.0 * c.belt_ir_old / c.n_single_old.max(1) as f64,
        100.0 * c.belt_ir_expected / c.n_single.max(1) as f64,
        pct(c.n_belt_systems, n)
    );
    println!(
        "planets   {:.2}/system  hosts with >=1: {:.1}%   terrestrial {:.2}  neptune {:.2}  giant {:.2}",
        planets as f64 / n as f64,
        pct(c.n_hosts_with_planet, n),
        c.n_terr as f64 / n as f64,
        c.n_nep as f64 / n as f64,
        c.n_giant as f64 / n as f64
    );
    println!(
        "a (AU)    <0.1 {:.0}%  0.1-1 {:.0}%  1-10 {:.0}%  >10 {:.0}%",
        pct(a1, a_n),
        pct(a2, a_n),
        pct(a3, a_n),
        pct(a4, a_n)
    );
    println!(
        "e         terrestrial {med_et:.2}  neptune {med_en:.2}  giant {med_eg:.2}   (observed ~0.05 / ~0.10 / ~0.20)"
    );
    println!(
        "hot       HJ {:.2}% of FGK, {:.0}% with a distant giant   Neptunes <0.15 AU {:.1}% of hosts (chains + channel)   USPs {:.2}% of hosts   CBP systems {}/{}",
        pct(c.n_hj, c.n_fgk_hosts),
        pct(c.n_hj_companion, c.n_hj),
        pct(c.n_hot_nep, n),
        pct(c.n_usp, n),
        c.n_p,
        c.n_bin
    );
    println!(
        "moons     {:.2} per system   {:.1} per giant planet",
        c.n_moons as f64 / n as f64,
        c.n_moons as f64 / c.n_giant.max(1) as f64
    );
    println!(
        "belts     {:.0}% of systems   {:.0} belt bodies/system   comets {:.2}/system (JFC {:.2}, LPC {:.2})",
        pct(c.n_belt_systems, n),
        c.belt_bodies as f64 / n as f64,
        c.n_comets as f64 / n as f64,
        c.n_jfc as f64 / n as f64,
        c.n_lpc as f64 / n as f64
    );
}
