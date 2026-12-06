//! Presentation-only interpolation between completed physics steps.
//!
//! The physics pacer advances one `DT` at a time. At the slowest slider
//! setting (0.01x) that is only a couple of steps per second, so a renderer
//! that draws the raw state freezes for several frames and then jumps. This
//! module keeps the last two completed states and exposes an interpolated
//! position overlay for the renderer. It never mutates `Bodies` and has no
//! effect on collisions, energy, or determinism.
//!
//! Two things make a naive "mix the two snapshots" overlay jitter, and both
//! are fixed here:
//!
//! * **A chord is not an orbit.** At the Moon-forming impact the impactor
//!   travels ≈19 R⊕ per step and turns by ≈65 R⊕ inside it; a disk tracer at
//!   4 R⊕ turns 82° per step. A straight chord between snapshots sags by
//!   `1 - cos(θ/2)` (25 % of the radius at 82°) once per step and kinks
//!   wherever the trajectory curves. Cubic Hermite over position *and*
//!   velocity at both ends follows the arc instead.
//! * **The target is the completed state, never the live columns.** A base
//!   step is split across 4 ms physics slices, so the live state is often
//!   part-way into the *next* step; drawing it makes the picture jump forward
//!   and back every time a slice ends. The snapshot pair therefore refreshes
//!   only on a completed step, and the step's wall interval is measured
//!   instead of assumed.

use std::sync::Arc;
use std::time::Instant;

use crate::physics::{Bodies, DT};

/// Interpolation is only useful when a physics step is slower than a frame.
/// Above this many wall seconds per step, bypass it: the normal render path
/// already sees a new state every frame.
pub const MIN_INTERP_STEP_S: f64 = 1.0 / 120.0;

/// How far the measured wall interval may drift from `DT / sim_speed` before
/// it is distrusted. The pacer's real cadence includes lock waits, idle
/// sleeps and catch-up bursts, so the drawn state otherwise reaches its
/// target early (jumping forward) or late (freezing).
const CADENCE_CLAMP: f64 = 2.0;

/// Weight of one measurement in the cadence average.
const CADENCE_BLEND: f64 = 0.2;

/// Relative speed change that invalidates the measured cadence.
const CADENCE_SPEED_EPS: f64 = 0.05;

/// One body's presentation state at a completed step.
#[derive(Clone, Copy, Debug)]
struct Pose {
    id: u64,
    p: [f64; 3],
    /// Velocity at the same instant, in Gm per time unit. It is the Hermite
    /// tangent; without it the interpolation cuts across the orbit.
    v: [f64; 3],
}

/// A borrowed view of the interpolated body positions for one frame.
pub struct RenderPositions<'a> {
    bodies: &'a Bodies,
    from: Option<Arc<Vec<Pose>>>,
    to: Arc<Vec<Pose>>,
    alpha: f64,
}

impl RenderPositions<'_> {
    /// Position of body `i` at the presentation time.
    ///
    /// A body that is missing from the snapshot pair (spawned since it was
    /// taken) falls back to its live position rather than disappearing.
    pub fn get(&self, i: usize) -> [f64; 3] {
        let live = [self.bodies.x[i], self.bodies.y[i], self.bodies.z[i]];
        let id = self.bodies.id[i];
        let Ok(j) = self.to.binary_search_by_key(&id, |p| p.id) else {
            return live;
        };
        let Some(from) = self.from.as_deref() else {
            return live;
        };
        let Ok(k) = from.binary_search_by_key(&id, |p| p.id) else {
            return live;
        };
        let a = self.alpha.clamp(0.0, 1.0);
        hermite(from[k].p, from[k].v, self.to[j].p, self.to[j].v, a)
    }
}

/// Cubic Hermite between two states one `DT` apart. It matches both positions
/// and both velocities, so a body moving on a curve is drawn *on* that curve
/// instead of on the chord between the endpoints.
fn hermite(x0: [f64; 3], v0: [f64; 3], x1: [f64; 3], v1: [f64; 3], u: f64) -> [f64; 3] {
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    let h = DT;
    std::array::from_fn(|k| h00 * x0[k] + h10 * h * v0[k] + h01 * x1[k] + h11 * h * v1[k])
}

/// Tracks the previous and current completed physics states.
pub struct PresentationClock {
    last_step: u64,
    from: Option<Arc<Vec<Pose>>>,
    to: Option<Arc<Vec<Pose>>>,
    step_at: Instant,
    alpha: f64,
    active: bool,
    /// Exponential average of the wall time one completed step takes. `None`
    /// until a second step is seen, or right after a speed change.
    cadence: Option<f64>,
    /// The `DT / sim_speed` the cadence was measured under.
    cadence_speed: f64,
}

impl Default for PresentationClock {
    fn default() -> Self {
        Self::new()
    }
}

impl PresentationClock {
    pub fn new() -> Self {
        Self {
            last_step: u64::MAX,
            from: None,
            to: None,
            step_at: Instant::now(),
            alpha: 1.0,
            active: false,
            cadence: None,
            cadence_speed: 0.0,
        }
    }

    /// Drop the cached states after a world replacement, reset, load, or a
    /// body-changing edit.
    pub fn reset(&mut self) {
        self.last_step = u64::MAX;
        self.from = None;
        self.to = None;
        self.step_at = Instant::now();
        self.alpha = 1.0;
        self.active = false;
        self.cadence = None;
        self.cadence_speed = 0.0;
    }

    /// Refresh the clock from the live state. `sim_speed` is in simulation
    /// time units per wall second, i.e. the displayed speed multiplied by the
    /// app's `SPEED_SCALE`.
    pub fn update(
        &mut self,
        b: &Bodies,
        sim_speed: f64,
        paused: bool,
        replaying: bool,
        mid_step: bool,
    ) {
        self.update_at(b, sim_speed, paused, replaying, mid_step, Instant::now());
    }

    /// Testable form of [`PresentationClock::update`].
    pub fn update_at(
        &mut self,
        b: &Bodies,
        sim_speed: f64,
        paused: bool,
        replaying: bool,
        mid_step: bool,
        now: Instant,
    ) {
        let step = b.stats.steps;
        let theory = if sim_speed > 0.0 {
            DT / sim_speed
        } else {
            f64::INFINITY
        };
        // `mid_step` is deliberately absent: a step split across physics
        // slices is exactly the case this overlay exists for.
        let want = !(paused || replaying) && theory.is_finite() && theory > MIN_INTERP_STEP_S;
        if !want {
            self.from = None;
            self.to = None;
            self.alpha = 1.0;
            self.active = false;
            self.cadence = None;
            return;
        }
        // A speed change makes the measured cadence meaningless.
        if !(self.cadence_speed > 0.0)
            || (theory / self.cadence_speed - 1.0).abs() > CADENCE_SPEED_EPS
        {
            self.cadence = None;
            self.cadence_speed = theory;
        }
        // Refresh on a *completed* step only: mid-step the live columns are
        // part-way into the next step, and snapshotting them would make the
        // overlay jump every time a physics slice ends.
        if !mid_step && step != self.last_step {
            let delta = step.wrapping_sub(self.last_step);
            let first = self.last_step == u64::MAX;
            let next = collect_poses(b);
            let same_bodies = self.to.as_deref().is_some_and(|old| same_ids(old, &next));
            let old = self.to.take();
            self.from = if same_bodies { old } else { None };
            self.to = Some(Arc::new(next));
            self.last_step = step;
            // Only a single-step interval measures one step's wall time; a
            // catch-up burst between two frames does not.
            if delta == 1 && !first {
                let dt = now.saturating_duration_since(self.step_at).as_secs_f64();
                if dt > 0.0 && dt.is_finite() {
                    self.cadence = Some(match self.cadence {
                        Some(c) => c + (dt - c) * CADENCE_BLEND,
                        None => dt,
                    });
                }
            }
            self.step_at = now;
        }

        if self.from.is_none() || self.to.is_none() {
            self.alpha = 1.0;
            self.active = false;
            return;
        }
        let expected = self
            .cadence
            .map(|c| c.clamp(theory / CADENCE_CLAMP, theory * CADENCE_CLAMP))
            .unwrap_or(theory);
        let elapsed = now.saturating_duration_since(self.step_at).as_secs_f64();
        self.alpha = if expected > 0.0 {
            (elapsed / expected).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.active = self.alpha < 1.0;
    }

    /// Overlay for this frame, or `None` when the raw current state is the
    /// right thing to draw.
    pub fn view<'a>(&self, b: &'a Bodies) -> Option<RenderPositions<'a>> {
        if !self.active {
            return None;
        }
        let to = self.to.clone()?;
        Some(RenderPositions {
            bodies: b,
            from: self.from.clone(),
            to,
            alpha: self.alpha,
        })
    }
}

fn collect_poses(b: &Bodies) -> Vec<Pose> {
    let mut out = Vec::with_capacity(b.len());
    for i in 0..b.len() {
        if b.dead[i] {
            continue;
        }
        out.push(Pose {
            id: b.id[i],
            p: [b.x[i], b.y[i], b.z[i]],
            v: [b.vx[i], b.vy[i], b.vz[i]],
        });
    }
    out.sort_unstable_by_key(|p| p.id);
    out
}

fn same_ids(a: &[Pose], b: &[Pose]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.id == y.id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::BodyKind;
    use crate::physics::{G, R_EARTH_GM};
    use std::time::Duration;

    /// 0.01x: one physics step is `DT / 0.005` ≈ 417 ms of wall clock.
    const SLOW: f64 = 0.005;
    const STEP_S: f64 = DT / SLOW;

    fn at(t0: Instant, seconds: f64) -> Instant {
        t0 + Duration::from_secs_f64(seconds)
    }

    fn one_body() -> Bodies {
        let mut b = Bodies::with_capacity(1);
        b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
        b
    }

    /// Advance the body one step along +x at a constant velocity, so the
    /// Hermite tangents describe exactly the motion that took place.
    fn step_along_x(b: &mut Bodies, dx: f64) {
        b.x[0] += dx;
        b.vx[0] = dx / DT;
        b.stats.steps += 1;
    }

    /// A quarter of a step should place the body a quarter of the way from
    /// its old position to the new one, not at either endpoint. (Uniform
    /// motion: `v` is the same at both ends, so the Hermite is exact.)
    #[test]
    fn presents_between_two_completed_steps() {
        let mut b = one_body();
        b.vx[0] = 4.0 / DT;
        let mut clock = PresentationClock::new();
        let t0 = Instant::now();
        clock.update_at(&b, SLOW, false, false, false, t0);
        assert!(clock.view(&b).is_none(), "the first step has no history");

        step_along_x(&mut b, 4.0);
        let t1 = at(t0, STEP_S);
        clock.update_at(&b, SLOW, false, false, false, t1);
        let view = clock.view(&b).expect("interpolation should be active");
        assert_eq!(view.get(0)[0], 0.0, "a new step starts at its old state");

        clock.update_at(&b, SLOW, false, false, false, at(t1, 0.24 * STEP_S));
        let view = clock
            .view(&b)
            .expect("interpolation should still be active");
        let p = view.get(0);
        assert!((p[0] - 0.96).abs() < 0.02, "got {}", p[0]);
        assert_eq!(p[1], 0.0);
    }

    /// A disk tracer at 4 R⊕ turns ~80° per step. Blending the two snapshots
    /// linearly would cut the chord and sag to 77 % of the radius half-way
    /// through; the Hermite path has to stay on the orbit.
    #[test]
    fn hermite_follows_a_curved_orbit() {
        let mut b = one_body();
        let a = 4.0 * R_EARTH_GM;
        let vc = (G * b.m[0] / a).sqrt();
        let period = std::f64::consts::TAU * (a * a * a / (G * b.m[0])).sqrt();
        let theta = std::f64::consts::TAU * DT / period;
        let (s, c) = theta.sin_cos();
        let mut clock = PresentationClock::new();
        let t0 = Instant::now();

        b.x[0] = a;
        b.vy[0] = vc;
        clock.update_at(&b, SLOW, false, false, false, t0);

        b.x[0] = a * c;
        b.y[0] = a * s;
        b.vx[0] = -vc * s;
        b.vy[0] = vc * c;
        b.stats.steps = 1;
        let t1 = at(t0, STEP_S);
        clock.update_at(&b, SLOW, false, false, false, t1);
        clock.update_at(&b, SLOW, false, false, false, at(t1, 0.5 * STEP_S));

        let p = clock
            .view(&b)
            .expect("interpolation should be active")
            .get(0);
        let r = p[0].hypot(p[1]);
        assert!(
            (r / a - 1.0).abs() < 0.02,
            "drawn radius is {:.3} a (a chord would give 0.77)",
            r / a
        );
    }

    /// A base step split across 4 ms physics slices is exactly the case the
    /// overlay exists for: while `mid_step` is set the live columns are
    /// part-way into the *next* step, and drawing them made the picture jump
    /// forward and back once per slice.
    #[test]
    fn mid_step_keeps_the_completed_state() {
        let mut b = one_body();
        b.vx[0] = 4.0 / DT;
        let mut clock = PresentationClock::new();
        let t0 = Instant::now();
        clock.update_at(&b, SLOW, false, false, false, t0);
        step_along_x(&mut b, 4.0);
        let t1 = at(t0, STEP_S);
        clock.update_at(&b, SLOW, false, false, false, t1);

        // The next step is part-way through: its live position is ahead of
        // the completed state and must not be drawn.
        b.x[0] += 3.0;
        clock.update_at(&b, SLOW, false, false, true, at(t1, 0.24 * STEP_S));
        let p = clock
            .view(&b)
            .expect("mid-step must not disable the overlay")
            .get(0);
        assert!((p[0] - 0.96).abs() < 0.02, "got {}", p[0]);
    }

    /// The pacer's real cadence differs from `DT / speed` (lock waits, 4 ms
    /// slices, catch-up bursts). Using the theoretical interval makes the
    /// drawn state jump forward when a step lands early and freeze when it
    /// lands late, so the measured interval has to win.
    #[test]
    fn measured_cadence_sets_the_step_duration() {
        let mut b = one_body();
        let mut clock = PresentationClock::new();
        let mut t = Instant::now();
        clock.update_at(&b, SLOW, false, false, false, t);
        for _ in 0..8 {
            step_along_x(&mut b, 1.0);
            t = at(t, 0.3); // steps land 28 % earlier than the theory says
            clock.update_at(&b, SLOW, false, false, false, t);
        }
        clock.update_at(&b, SLOW, false, false, false, at(t, 0.3));
        assert!(
            (clock.alpha - 1.0).abs() < 1e-9,
            "alpha {} (the theoretical cadence would leave it near 0.72)",
            clock.alpha
        );
        assert!(clock.view(&b).is_none());
    }

    #[test]
    fn pause_snaps_to_current() {
        let mut b = one_body();
        b.x[0] = 2.0;
        b.stats.steps = 2;
        let mut clock = PresentationClock::new();
        clock.update_at(&b, SLOW, true, false, false, Instant::now());
        assert!(clock.view(&b).is_none());
    }

    #[test]
    fn new_body_does_not_inherit_an_old_position() {
        let mut b = one_body();
        b.stats.steps = 1;
        let mut clock = PresentationClock::new();
        let t0 = Instant::now();
        clock.update_at(&b, 0.005, false, false, false, t0);
        b.push(3.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
        b.stats.steps = 2;
        clock.update_at(&b, 0.005, false, false, false, t0);
        assert!(clock.view(&b).is_none(), "body set changed; must snap");
    }

    #[test]
    fn fast_steps_bypass_interpolation() {
        let mut b = one_body();
        b.stats.steps = 1;
        let mut clock = PresentationClock::new();
        clock.update_at(&b, 0.42, false, false, false, Instant::now());
        b.x[0] = 1.0;
        b.stats.steps = 2;
        clock.update_at(&b, 0.42, false, false, false, Instant::now());
        assert!(clock.view(&b).is_none());
    }

    /// A body missing from the snapshot pair (spawned after it was taken) is
    /// drawn live rather than at the origin.
    #[test]
    fn body_missing_from_the_pair_draws_live() {
        let mut b = one_body();
        b.push(7.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
        let to = Arc::new(vec![Pose {
            id: b.id[0],
            p: [1.0, 0.0, 0.0],
            v: [0.0; 3],
        }]);
        let from = Arc::new(vec![Pose {
            id: b.id[0],
            p: [0.0, 0.0, 0.0],
            v: [0.0; 3],
        }]);
        let view = RenderPositions {
            bodies: &b,
            from: Some(from),
            to,
            alpha: 0.5,
        };
        assert_eq!(view.get(1)[0], 7.0);
    }

    /// The interpolant must reproduce both snapshots exactly.
    #[test]
    fn hermite_hits_both_endpoints() {
        let x0 = [1.0, 2.0, 3.0];
        let x1 = [-4.0, 5.0, 0.5];
        let v0 = [0.1, -0.2, 0.3];
        let v1 = [0.4, 0.5, -0.6];
        assert_eq!(hermite(x0, v0, x1, v1, 0.0), x0);
        assert_eq!(hermite(x0, v0, x1, v1, 1.0), x1);
    }
}
