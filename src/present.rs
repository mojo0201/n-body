//! Presentation-only interpolation between completed physics steps.
//!
//! The physics pacer advances one `DT` at a time. At the slowest slider
//! setting (0.01x) that is only a couple of steps per second, so a renderer
//! that draws the raw state freezes for several frames and then jumps. This
//! module keeps the last two completed states and exposes an interpolated
//! position overlay for the renderer. It never mutates `Bodies` and has no
//! effect on collisions, energy, or determinism.

use std::sync::Arc;
use std::time::Instant;

use crate::physics::{Bodies, DT};

/// Interpolation is only useful when a physics step is slower than a frame.
/// Above this many wall seconds per step, bypass it: the normal render path
/// already sees a new state every frame.
pub const MIN_INTERP_STEP_S: f64 = 1.0 / 120.0;

/// A borrowed view of the interpolated body positions for one frame.
pub struct RenderPositions<'a> {
    bodies: &'a Bodies,
    from: Option<Arc<Vec<(u64, [f64; 3])>>>,
    alpha: f64,
}

impl RenderPositions<'_> {
    /// Position of body `i` at the presentation time. Bodies that were added
    /// since the previous step, or whose id is missing from the old snapshot,
    /// fall back to their current position rather than disappearing.
    pub fn get(&self, i: usize) -> [f64; 3] {
        let current = [self.bodies.x[i], self.bodies.y[i], self.bodies.z[i]];
        let Some(from) = self.from.as_deref() else {
            return current;
        };
        if self.alpha <= 0.0 {
            return match from.binary_search_by_key(&self.bodies.id[i], |v| v.0) {
                Ok(k) => from[k].1,
                Err(_) => current,
            };
        }
        let Ok(k) = from.binary_search_by_key(&self.bodies.id[i], |v| v.0) else {
            return current;
        };
        let old = from[k].1;
        let a = self.alpha.clamp(0.0, 1.0);
        [
            old[0] + (current[0] - old[0]) * a,
            old[1] + (current[1] - old[1]) * a,
            old[2] + (current[2] - old[2]) * a,
        ]
    }
}

/// Tracks the previous and current completed physics states.
pub struct PresentationClock {
    last_step: u64,
    from: Option<Arc<Vec<(u64, [f64; 3])>>>,
    to: Option<Arc<Vec<(u64, [f64; 3])>>>,
    step_at: Instant,
    alpha: f64,
    active: bool,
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
        let want = if paused || replaying || mid_step || !(sim_speed > 0.0) {
            false
        } else {
            let expected = DT / sim_speed;
            expected.is_finite() && expected > MIN_INTERP_STEP_S
        };
        if step != self.last_step && want {
            let next = collect_positions(b);
            let same_bodies = self.to.as_deref().is_some_and(|old| same_ids(old, &next));
            let old = self.to.take();
            self.from = if same_bodies { old } else { None };
            self.to = Some(Arc::new(next));
            self.last_step = step;
            self.step_at = now;
        }

        if !want {
            self.from = None;
            self.alpha = 1.0;
            self.active = false;
            return;
        }
        let expected = DT / sim_speed;
        if self.from.is_none() {
            self.alpha = 1.0;
            self.active = false;
            return;
        }
        let elapsed = now.saturating_duration_since(self.step_at).as_secs_f64();
        self.alpha = (elapsed / expected).clamp(0.0, 1.0);
        self.active = self.alpha < 1.0;
    }

    /// Overlay for this frame, or `None` when the raw current state is the
    /// right thing to draw.
    pub fn view<'a>(&self, b: &'a Bodies) -> Option<RenderPositions<'a>> {
        if !self.active {
            return None;
        }
        Some(RenderPositions {
            bodies: b,
            from: self.from.clone(),
            alpha: self.alpha,
        })
    }
}

fn collect_positions(b: &Bodies) -> Vec<(u64, [f64; 3])> {
    let mut out = Vec::with_capacity(b.len());
    for i in 0..b.len() {
        if b.dead[i] {
            continue;
        }
        out.push((b.id[i], [b.x[i], b.y[i], b.z[i]]));
    }
    out.sort_unstable_by_key(|v| v.0);
    out
}

fn same_ids(a: &[(u64, [f64; 3])], b: &[(u64, [f64; 3])]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|((ida, _), (idb, _))| ida == idb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::BodyKind;
    use std::time::Duration;

    fn one_body() -> Bodies {
        let mut b = Bodies::with_capacity(1);
        b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
        b
    }

    /// At 0.01x the physics step is ~0.417 s. A quarter of that interval
    /// should place the body a quarter of the way from its old position to
    /// the new one, not at either endpoint.
    #[test]
    fn presents_between_two_completed_steps() {
        let mut b = one_body();
        let mut clock = PresentationClock::new();
        let t0 = Instant::now();
        b.stats.steps = 1;
        clock.update_at(&b, 0.005, false, false, false, t0);
        assert!(clock.view(&b).is_none(), "the first step has no history");

        b.x[0] = 4.0;
        b.stats.steps = 2;
        let t1 = t0 + Duration::from_millis(100);
        clock.update_at(&b, 0.005, false, false, false, t1);
        let view = clock.view(&b).expect("interpolation should be active");
        assert_eq!(view.get(0)[0], 0.0, "a new step starts at its old state");

        let t2 = t1 + Duration::from_millis(100);
        clock.update_at(&b, 0.005, false, false, false, t2);
        let view = clock
            .view(&b)
            .expect("interpolation should still be active");
        let p = view.get(0);
        assert!((p[0] - 0.96).abs() < 0.02, "got {}", p[0]);
        assert_eq!(p[1], 0.0);
    }

    #[test]
    fn pause_and_mid_step_snap_to_current() {
        let mut b = one_body();
        b.x[0] = 2.0;
        b.stats.steps = 2;
        let mut clock = PresentationClock::new();
        let t = Instant::now();
        clock.update_at(&b, 0.005, true, false, false, t);
        assert!(clock.view(&b).is_none());
        b.stats.steps = 3;
        clock.update_at(&b, 0.005, false, false, true, t);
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
}
