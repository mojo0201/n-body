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
use std::time::{Duration, Instant};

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
    /// Radius at the same instant. The Moon embryo's mass grows every release
    /// slice; without this the drawn size steps once per slice.
    r: f64,
}

/// A borrowed view of the interpolated body positions for one frame.
pub struct RenderPositions<'a> {
    bodies: &'a Bodies,
    from: Option<Arc<Vec<Pose>>>,
    to: Arc<Vec<Pose>>,
    alpha: f64,
    /// Simulation-time interval between the snapshot pair.
    dt: f64,
}

impl RenderPositions<'_> {
    /// Simulation time the overlay draws: the last completed state's, less
    /// the part of the step still being interpolated toward it.
    pub fn time(&self) -> f64 {
        self.bodies.time - (1.0 - self.alpha.clamp(0.0, 1.0)) * self.dt
    }

    /// Radius of body `i` at the presentation time.
    ///
    /// A body that is only in the `to` snapshot (a tracer released by the
    /// staged Moon disk) scales in from zero over the step instead of popping
    /// in at full size. Everything else interpolates between the two radii.
    pub fn radius(&self, i: usize) -> f64 {
        let live = self.bodies.r[i];
        let id = self.bodies.id[i];
        let Ok(j) = self.to.binary_search_by_key(&id, |p| p.id) else {
            return live;
        };
        let Some(from) = self.from.as_deref() else {
            return live;
        };
        let a = self.alpha.clamp(0.0, 1.0);
        let Ok(k) = from.binary_search_by_key(&id, |p| p.id) else {
            return live * a;
        };
        from[k].r + (self.to[j].r - from[k].r) * a
    }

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
        hermite(from[k].p, from[k].v, self.to[j].p, self.to[j].v, self.dt, a)
    }
}

/// Cubic Hermite between two states `h` apart in simulation time. It matches
/// both positions and both velocities, so a body moving on a curve is drawn
/// *on* that curve instead of on the chord between the endpoints. `h` is the
/// measured interval between the snapshots, not `DT`: a pause or a catch-up
/// burst can leave them more than one step apart.
fn hermite(x0: [f64; 3], v0: [f64; 3], x1: [f64; 3], v1: [f64; 3], h: f64, u: f64) -> [f64; 3] {
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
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
    /// The overlay was frozen by a pause, so resuming has to pick up where the
    /// picture stopped instead of jumping to the end of the step.
    was_paused: bool,
    /// When the last completed step was *measured*, kept apart from `step_at`
    /// because the latter is rebased on a pause or a speed change.
    measured_at: Instant,
    /// Simulation time of the `to` snapshot, for the interval between the pair.
    last_time: f64,
    /// Simulation-time interval between the `from` and `to` snapshots.
    dt: f64,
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
            was_paused: false,
            measured_at: Instant::now(),
            last_time: f64::NEG_INFINITY,
            dt: DT,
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
        self.was_paused = false;
        self.measured_at = Instant::now();
        self.last_time = f64::NEG_INFINITY;
        self.dt = DT;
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
        // Interpolation is a slow-playback feature. `mid_step` and `paused` are
        // deliberately absent: a step split across physics slices, or paused
        // mid-step, is exactly the case this overlay exists for.
        let interp = !replaying && theory.is_finite() && theory > MIN_INTERP_STEP_S;
        if !interp {
            self.from = None;
            self.to = None;
            self.alpha = 1.0;
            self.active = false;
            self.cadence = None;
            self.cadence_speed = 0.0;
            return;
        }
        // A speed change invalidates the measured cadence, and `alpha` is a
        // fraction of `DT / speed`: rebase the clock so the picture stays at the
        // same point of the step instead of jumping when the slider moves.
        if !(self.cadence_speed > 0.0)
            || (theory / self.cadence_speed - 1.0).abs() > CADENCE_SPEED_EPS
        {
            if self.cadence_speed > 0.0 {
                let keep = Duration::from_secs_f64(self.alpha.clamp(0.0, 1.0) * theory);
                self.step_at = now.checked_sub(keep).unwrap_or(now);
            }
            self.cadence = None;
            self.cadence_speed = theory;
        }
        // Refresh on a *completed* step only, and not while paused: mid-step the
        // live columns are part-way into the next step, and snapshotting them
        // would make the overlay jump every time a physics slice ends.
        let mut refreshed = false;
        if !mid_step && !paused && step != self.last_step {
            let delta = step.wrapping_sub(self.last_step);
            let first = self.last_step == u64::MAX;
            // Measure before rebasing the clock. Only a single-step interval
            // measures one step's wall time; a catch-up burst between two
            // frames does not.
            if delta == 1 && !first {
                let dt = now
                    .saturating_duration_since(self.measured_at)
                    .as_secs_f64();
                if dt > 0.0 && dt.is_finite() {
                    self.cadence = Some(match self.cadence {
                        Some(c) => c + (dt - c) * CADENCE_BLEND,
                        None => dt,
                    });
                }
            }
            self.measured_at = now;
            // Recycle the oldest pose buffer: `from` is about to be dropped and
            // its `Arc` is unique once the previous frame has finished, so it is
            // refilled in place (Vec and Arc allocation both kept). The
            // allocator would otherwise see a body-sized Vec per completed step.
            let mut next = match self.from.take() {
                Some(arc) if Arc::strong_count(&arc) == 1 => arc,
                // Absent, or still borrowed by a live frame's `RenderPositions`:
                // that frame keeps its copy and this step gets a fresh buffer.
                _ => Arc::new(Vec::with_capacity(b.len())),
            };
            // Unique in both arms (no `Weak` is ever made), so this never clones.
            fill_poses(b, Arc::make_mut(&mut next));
            // The interval the pair actually spans, not an assumed `DT`: a
            // pause/resume or a catch-up burst can leave the two completed
            // states more than one step apart, and scaling the Hermite
            // tangents by `DT` then undershoots the arc.
            self.dt = if first {
                DT
            } else {
                (b.time - self.last_time).max(1e-12)
            };
            self.last_time = b.time;
            // The previous completed state stays the "from" side even when the
            // body set changed: a merge or a birth must not snap the rest of
            // the scene, and the id lookup already handles a body that only
            // exists on one side.
            self.from = self.to.take();
            self.to = Some(next);
            self.last_step = step;
            self.step_at = now;
            self.alpha = 0.0;
            refreshed = true;
        }

        if self.from.is_none() || self.to.is_none() {
            self.alpha = 1.0;
            self.active = false;
            self.was_paused = false;
            return;
        }
        if paused {
            // Frozen where it is: the physics is not advancing, so there is
            // nothing to move toward — and switching to the live columns here
            // would show a half-finished step.
            self.was_paused = true;
            self.active = true;
            return;
        }
        let expected = self
            .cadence
            .map(|c| c.clamp(theory / CADENCE_CLAMP, theory * CADENCE_CLAMP))
            .unwrap_or(theory);
        if self.was_paused {
            self.was_paused = false;
            // Resume from the frozen fraction instead of jumping to the end of
            // the step: at 0.01x a step is most of a disk orbit.
            if !refreshed {
                let keep = Duration::from_secs_f64(self.alpha.clamp(0.0, 1.0) * expected);
                self.step_at = now.checked_sub(keep).unwrap_or(now);
            }
        }
        let elapsed = now.saturating_duration_since(self.step_at).as_secs_f64();
        self.alpha = if expected > 0.0 {
            (elapsed / expected).clamp(0.0, 1.0)
        } else {
            1.0
        };
        // Stay active at `alpha = 1`: that draws the last *completed* state,
        // which is all we know while the next step is still in flight. Falling
        // back to the live columns there is what made 0.01x playback jump — the
        // picture ran one step ahead of the snapshot pair, so every completed
        // step snapped it backwards.
        self.active = true;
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
            dt: self.dt,
        })
    }
}

fn fill_poses(b: &Bodies, out: &mut Vec<Pose>) {
    out.clear();
    out.reserve(b.len().saturating_sub(out.capacity()));
    for i in 0..b.len() {
        if b.dead[i] {
            continue;
        }
        out.push(Pose {
            id: b.id[i],
            p: [b.x[i], b.y[i], b.z[i]],
            v: [b.vx[i], b.vy[i], b.vz[i]],
            r: b.r[i],
        });
    }
    out.sort_unstable_by_key(|p| p.id);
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
    /// Hermite tangents describe exactly the motion that took place. `b.time`
    /// advances by one base step, as a completed physics step does.
    fn step_along_x(b: &mut Bodies, dx: f64) {
        b.x[0] += dx;
        b.vx[0] = dx / DT;
        b.time += DT;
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
        b.time += DT;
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
    }

    /// Pausing must not hand the renderer the live columns: a step in flight is
    /// half-integrated, and the frame would freeze mid-step. Freeze the overlay
    /// where it is instead.
    #[test]
    fn pause_freezes_the_overlay() {
        let mut b = one_body();
        b.vx[0] = 4.0 / DT;
        let mut clock = PresentationClock::new();
        let t0 = Instant::now();
        clock.update_at(&b, SLOW, false, false, false, t0);
        step_along_x(&mut b, 4.0);
        let t1 = at(t0, STEP_S);
        clock.update_at(&b, SLOW, false, false, false, t1);
        clock.update_at(&b, SLOW, false, false, false, at(t1, 0.24 * STEP_S));
        let before = clock.view(&b).expect("active").get(0)[0];

        // The user pauses: the picture must stop where it is, and the live
        // column (part-way into the next step) must not appear.
        b.x[0] += 3.0;
        clock.update_at(&b, SLOW, true, false, true, at(t1, 0.6 * STEP_S));
        let paused = clock.view(&b).expect("paused keeps the overlay").get(0)[0];
        assert!(
            (paused - before).abs() < 1e-9,
            "the picture moved on pause: {before} -> {paused}"
        );
    }

    /// Changing speed mid-step must keep the picture where it is: `alpha` is a
    /// fraction of `DT / speed`, so scaling the speed would otherwise jump the
    /// draw to another point of the same step.
    #[test]
    fn speed_change_keeps_the_drawn_fraction() {
        let mut b = one_body();
        b.vx[0] = 4.0 / DT;
        let mut clock = PresentationClock::new();
        let t0 = Instant::now();
        clock.update_at(&b, SLOW, false, false, false, t0);
        step_along_x(&mut b, 4.0);
        let t1 = at(t0, STEP_S);
        clock.update_at(&b, SLOW, false, false, false, t1);
        clock.update_at(&b, SLOW, false, false, false, at(t1, 0.48 * STEP_S));
        let before = clock.view(&b).expect("active").get(0)[0];
        assert!((before - 1.92).abs() < 0.03, "got {before}");

        // Ten times faster: the step interval is a tenth of what it was.
        clock.update_at(&b, SLOW * 10.0, false, false, false, at(t1, 0.5 * STEP_S));
        let after = clock.view(&b).expect("still active").get(0)[0];
        assert!(
            (after - before).abs() < 0.05,
            "a speed change jumped the picture: {before} -> {after}"
        );
    }

    /// Resuming after a pause must continue from where the picture stopped: a
    /// step is most of a disk orbit at 0.01x, so snapping to its end is a
    /// visible jump right when the user presses play.
    #[test]
    fn resume_continues_where_the_picture_froze() {
        let mut b = one_body();
        b.vx[0] = 4.0 / DT;
        let mut clock = PresentationClock::new();
        let t0 = Instant::now();
        clock.update_at(&b, SLOW, false, false, false, t0);
        step_along_x(&mut b, 4.0);
        let t1 = at(t0, STEP_S);
        clock.update_at(&b, SLOW, false, false, false, t1);
        clock.update_at(&b, SLOW, false, false, false, at(t1, 0.24 * STEP_S));
        let frozen = clock.view(&b).expect("active").get(0)[0];
        assert!((frozen - 0.96).abs() < 0.02, "got {frozen}");

        clock.update_at(&b, SLOW, true, false, false, at(t1, 3.0 * STEP_S));
        clock.update_at(&b, SLOW, false, false, false, at(t1, 3.1 * STEP_S));
        let resumed = clock.view(&b).expect("active after resume").get(0)[0];
        assert!(
            (resumed - frozen).abs() < 0.02,
            "resume jumped: {frozen} -> {resumed}"
        );
    }

    /// Every completed step must leave the overlay drawing the *completed*
    /// state. Dropping it there is what made 0.01x playback snap forward to the
    /// half-integrated live state and then back when the next step landed.
    #[test]
    fn overlay_holds_the_completed_state_at_the_end_of_a_step() {
        let mut b = one_body();
        b.vx[0] = 4.0 / DT;
        let mut clock = PresentationClock::new();
        let t0 = Instant::now();
        clock.update_at(&b, SLOW, false, false, false, t0);
        step_along_x(&mut b, 4.0);
        let t1 = at(t0, STEP_S);
        clock.update_at(&b, SLOW, false, false, false, t1);

        // Well past the step interval, with the next step in flight.
        b.x[0] += 2.0;
        clock.update_at(&b, SLOW, false, false, true, at(t1, 2.0 * STEP_S));
        let view = clock.view(&b).expect("the overlay must stay active");
        assert_eq!(
            view.get(0)[0],
            4.0,
            "drew the live mid-step state instead of the completed step"
        );
    }

    /// A body added between two snapshots is drawn live, and the rest of the
    /// scene keeps interpolating instead of snapping.
    #[test]
    fn body_added_mid_run_does_not_snap_the_others() {
        let mut b = one_body();
        b.vx[0] = 4.0 / DT;
        let mut clock = PresentationClock::new();
        let t0 = Instant::now();
        clock.update_at(&b, SLOW, false, false, false, t0);
        step_along_x(&mut b, 4.0);
        let t1 = at(t0, STEP_S);
        clock.update_at(&b, SLOW, false, false, false, t1);

        b.push(7.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
        step_along_x(&mut b, 4.0);
        clock.update_at(&b, SLOW, false, false, false, at(t1, STEP_S));
        let view = clock.view(&b).expect("the overlay must stay active");
        assert_eq!(view.get(0)[0], 4.0, "the old body snapped");
        assert_eq!(view.get(1)[0], 7.0, "the new body draws live");
        assert_eq!(view.radius(0), b.r[0], "the old body's radius changed");
        assert_eq!(view.radius(1), 0.0, "the new body must scale in, not pop");

        clock.update_at(&b, SLOW, false, false, false, at(t1, 1.5 * STEP_S));
        let view = clock.view(&b).expect("still active");
        assert!(
            (view.get(0)[0] - 6.0).abs() < 0.02,
            "got {}",
            view.get(0)[0]
        );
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
            r: 1.0,
        }]);
        let from = Arc::new(vec![Pose {
            id: b.id[0],
            p: [0.0, 0.0, 0.0],
            v: [0.0; 3],
            r: 1.0,
        }]);
        let view = RenderPositions {
            bodies: &b,
            from: Some(from),
            to,
            alpha: 0.5,
            dt: DT,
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
        assert_eq!(hermite(x0, v0, x1, v1, DT, 0.0), x0);
        assert_eq!(hermite(x0, v0, x1, v1, DT, 1.0), x1);
    }

    /// The tangent scale is the interval the snapshot pair actually spans.
    ///
    /// A pause/resume or a catch-up burst can leave `from` and `to` more than
    /// one step apart. On `x(t) = t²` over t ∈ [0, 2] the Hermite with h = 2
    /// reproduces the parabola exactly at its midpoint; assuming a one-step
    /// interval (h = 1) gives 1.5 instead of 1.0.
    #[test]
    fn hermite_uses_the_snapshot_interval() {
        let x = hermite([0.0; 3], [0.0; 3], [4.0; 3], [4.0; 3], 2.0, 0.5);
        assert!(
            (x[0] - 1.0).abs() < 1e-12,
            "h = 2 should follow x = t²: got {}",
            x[0]
        );
        assert!(
            (hermite([0.0; 3], [0.0; 3], [4.0; 3], [4.0; 3], 1.0, 0.5)[0] - 1.5).abs() < 1e-12,
            "the h = 1 form is the regression this pins"
        );
    }

    /// The oldest pose buffer is recycled into the next `to`, so a completed
    /// step does not allocate a body-sized Vec (the history ring and the pacer
    /// recopy snapshots every frame at slow playback).
    #[test]
    fn pose_buffers_are_recycled() {
        let mut b = one_body();
        b.vx[0] = 4.0 / DT;
        let mut clock = PresentationClock::new();
        let t0 = Instant::now();
        clock.update_at(&b, SLOW, false, false, false, t0);
        // First completed state: `to` = A, `from` = None.
        let first_to = std::sync::Arc::as_ptr(clock.to.as_ref().unwrap()) as usize;
        step_along_x(&mut b, 4.0);
        let t1 = at(t0, STEP_S);
        clock.update_at(&b, SLOW, false, false, false, t1);
        // Second: `to` = B, `from` = A.
        step_along_x(&mut b, 4.0);
        clock.update_at(&b, SLOW, false, false, false, at(t1, STEP_S));
        // Third: the oldest buffer A is refilled in place and becomes `to`.
        let final_to = std::sync::Arc::as_ptr(clock.to.as_ref().unwrap()) as usize;
        assert_eq!(
            final_to, first_to,
            "the oldest pose buffer was not recycled"
        );
        assert_eq!(clock.to.as_ref().unwrap()[0].p[0], b.x[0]);

        // A frame still holding the oldest buffer must keep its contents: the
        // next step gets a fresh buffer instead of overwriting it.
        let held = clock.from.clone().unwrap();
        let held_x = held[0].p[0];
        step_along_x(&mut b, 4.0);
        clock.update_at(&b, SLOW, false, false, false, at(t1, 2.0 * STEP_S));
        assert!(!std::sync::Arc::ptr_eq(clock.to.as_ref().unwrap(), &held));
        assert_eq!(
            held[0].p[0], held_x,
            "a borrowed pose buffer was overwritten"
        );
        assert_eq!(clock.to.as_ref().unwrap()[0].p[0], b.x[0]);
    }
}
