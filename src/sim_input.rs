//! Methods of `SimState` (input), split out of `main.rs`.

use super::*;

impl SimState {
    /// Left button: press starts a canvas drag; a release without movement is
    /// a click that picks the body under the cursor (or clears the selection).
    pub(super) fn on_left_button(&mut self, pressed: bool, vp: [f32; 2], shared: &Shared) {
        if pressed {
            self.dragging = true;
            self.press_pos = self.cursor;
            self.moved_px = 0.0;
            return;
        }
        if !self.dragging {
            return;
        }
        self.dragging = false;
        if self.moved_px >= CLICK_SLOP_PX {
            return;
        }
        let hit = match &self.replay_cache {
            Some((_, rb)) if self.replay.is_some() => self.pick(rb, self.cursor, vp),
            _ => {
                let b = shared.lock_for_render();
                self.pick(&b, self.cursor, vp)
            }
        };
        self.selected = hit;
        if hit.is_none() {
            self.follow = false;
        }
    }

    /// Right button: press starts turning the camera about the point under
    /// the cursor, not the screen centre. Zoomed in on one system among many,
    /// the centre can be far from it and the system would sweep away.
    ///
    /// A horizontal drag turns the system as if it were grabbed: its near
    /// side (the bottom of the screen) moves with the cursor, as in most 3D
    /// viewers. Seen from underneath (past edge-on) the same yaw turns the
    /// picture the other way on screen, so the yaw's sign is flipped there.
    /// The side is chosen once per drag: flipping it as the drag passes
    /// edge-on would reverse the turn under the user's hand.
    pub(super) fn on_right_button(&mut self, pressed: bool, vp: [f32; 2]) {
        if !pressed {
            self.rotating = false;
            self.rot_anchor = None;
            return;
        }
        self.rotating = true;
        self.rot_yaw_sign = if self.pitch.cos() < 0.0 { 1.0 } else { -1.0 };
        let p = self.cursor;
        self.rot_anchor = if self.follow {
            None // following already pivots about the body
        } else {
            Some((self.view().pivot_under(p, vp), p))
        };
    }

    /// End any pan or turn without treating it as a click: the window lost
    /// focus, and the button release will not arrive here.
    pub(super) fn release_drags(&mut self) {
        self.dragging = false;
        self.rotating = false;
        self.rot_anchor = None;
    }

    /// Cursor motion: turns the camera while the right button is held, pans
    /// while the left is dragged past the click slop.
    pub(super) fn on_cursor_moved(&mut self, pos: [f32; 2], vp: [f32; 2]) {
        if self.rotating {
            let mut v = self.view();
            v.orbit_px(
                self.rot_yaw_sign * (pos[0] - self.cursor[0]) as f64,
                (pos[1] - self.cursor[1]) as f64,
            );
            if let Some((world, screen)) = self.rot_anchor {
                // Slide the focus so the anchor stays where it was.
                let s = v.to_screen(world, vp);
                v.pan_px(screen[0] as f64 - s[0], screen[1] as f64 - s[1]);
            }
            self.set_view(&v);
            self.orbit_buf_valid = false;
        }
        if self.dragging {
            let dx = pos[0] - self.cursor[0];
            let dy = pos[1] - self.cursor[1];
            self.moved_px += dx.abs() + dy.abs();
            if self.moved_px >= CLICK_SLOP_PX {
                self.pan_by_pixels(dx, dy);
            }
        }
        self.cursor = pos;
    }

    /// Pan by a screen-space drag. Always leaves follow mode and clears the
    /// stale smoothed position.
    pub(super) fn pan_by_pixels(&mut self, dx: f32, dy: f32) {
        self.pan_gm(-dx as f64 / self.zoom as f64, -dy as f64 / self.zoom as f64);
        self.follow = false;
        self.follow_smooth = None;
    }

    /// Scroll: a mouse wheel (or Ctrl/Cmd + scroll, a pinch on Windows and
    /// Linux) zooms at the cursor; a two-finger touchpad scroll pans.
    pub(super) fn on_scroll(&mut self, delta: MouseScrollDelta, zoom_modifier: bool, vp: [f32; 2]) {
        // Convert to pixels. A mouse wheel sends whole lines on the y axis
        // only. A touchpad sends fractions or sideways motion.
        let (dx, dy, touchpad) = match delta {
            MouseScrollDelta::LineDelta(x, y) => (x * 30.0, y * 30.0, x != 0.0 || y.fract() != 0.0),
            MouseScrollDelta::PixelDelta(p) => (p.x as f32, p.y as f32, true),
        };
        if zoom_modifier || !touchpad {
            let cursor = self.cursor;
            let dz = if dy.abs() >= dx.abs() { dy } else { dx };
            self.zoom_at((dz / 30.0 * 0.15).exp(), cursor, vp);
        } else {
            self.pan_by_pixels(dx, dy);
        }
    }

    /// The current camera as a `View3`.
    pub(super) fn view(&self) -> View3 {
        View3::new(
            [self.cam[0], self.cam[1], self.cam_z],
            self.yaw,
            self.pitch,
            self.zoom as f64,
        )
    }

    pub(super) fn set_view(&mut self, v: &View3) {
        self.cam = [v.cam[0], v.cam[1]];
        self.cam_z = v.cam[2];
        self.yaw = v.yaw;
        self.pitch = v.pitch;
    }

    /// Slide the focus along the screen axes by `(vx, vy)` Gm.
    pub(super) fn pan_gm(&mut self, vx: f64, vy: f64) {
        let d = self.view().unrotate([vx, vy, 0.0]);
        self.cam[0] += d[0];
        self.cam[1] += d[1];
        self.cam_z += d[2];
    }

    /// Zoom about a screen point: the world point under the cursor stays put.
    pub(super) fn zoom_at(&mut self, factor: f32, p: [f32; 2], vp: [f32; 2]) {
        let before = self.view().screen_to_world(p, vp);
        self.zoom = (self.zoom * factor).clamp(ZOOM_MIN, ZOOM_MAX);
        let mut v = self.view();
        let s = v.to_screen(before, vp);
        v.pan_px(p[0] as f64 - s[0], p[1] as f64 - s[1]);
        self.set_view(&v);
        self.orbit_buf_valid = false;
    }

    pub(super) fn fit(&mut self, b: &Bodies, vp: [f32; 2]) {
        // Multi-system ring: only Random, and not while a library preset is
        // active. Presets are always single-system.
        if self.preset == Preset::Random && self.last_loaded_preset.is_none() && self.systems > 1 {
            let mut max_r2: f64 = 0.0;
            for i in 0..b.len() {
                let r2 = b.x[i] * b.x[i] + b.y[i] * b.y[i] + b.z[i] * b.z[i];
                if r2 > max_r2 {
                    max_r2 = r2;
                }
            }
            let radius = (max_r2.sqrt() * 1.15).max(50.0);
            self.cam = [0.0, 0.0];
            self.cam_z = 0.0;
            let half = 0.5 * vp[0].min(vp[1]) as f64;
            self.zoom = ((half / radius) as f32).clamp(ZOOM_MIN, ZOOM_MAX);
            self.orbit_buf_valid = false;
            return;
        }

        // Single Solar System preset: frame the whole extent (Neptune at
        // ~30 AU ≈ 4500 Gm), matching "fit the whole system".
        if self.preset == Preset::SolarSystem && self.last_loaded_preset.is_none() {
            let radius = physics::solar_extent_gm(1);
            let half = 0.5 * vp[0].min(vp[1]) as f64;
            self.cam = [0.0, 0.0];
            self.cam_z = 0.0;
            self.zoom = ((half / radius) as f32).clamp(ZOOM_MIN, ZOOM_MAX);
            self.orbit_buf_valid = false;
            return;
        }

        // Single Random, or a library preset: fit to body distances from the
        // primary.
        let Some(prim) = physics::primary_index(b) else {
            return;
        };
        let mut d: Vec<f64> = (0..b.len())
            .filter(|&i| i != prim)
            .map(|i| {
                ((b.x[i] - b.x[prim]).powi(2)
                    + (b.y[i] - b.y[prim]).powi(2)
                    + (b.z[i] - b.z[prim]).powi(2))
                .sqrt()
            })
            .collect();
        let radius = if d.is_empty() {
            50.0
        } else {
            d.sort_by(|a, c| a.partial_cmp(c).unwrap_or(std::cmp::Ordering::Equal));
            let k = ((d.len() as f64 * 0.92) as usize).min(d.len() - 1);
            (d[k] * 1.15).max(5.0)
        };
        self.cam = [b.x[prim], b.y[prim]];
        self.cam_z = b.z[prim];
        let half = 0.5 * vp[0].min(vp[1]) as f64;
        self.zoom = ((half / radius) as f32).clamp(ZOOM_MIN, ZOOM_MAX);
        self.orbit_buf_valid = false;
    }

    /// Frame the named body at `re` Earth radii.
    ///
    /// `fit` frames the whole system, which is right for a scenario about the
    /// system: at 1 AU a planet is a sub-pixel dot, so an encounter the user
    /// is meant to watch needs its own close-up. Falls back to `fit` when the
    /// scenario's focus body is missing. Uses the last viewport size, so a
    /// caller without a draw call (Reset) can still frame the scenario.
    pub(super) fn frame_around(&mut self, b: &Bodies, name: Option<&str>, re: f64) {
        let vp = self.last_vp;
        let Some(i) = name.and_then(|n| b.name.iter().position(|x| x.as_deref() == Some(n))) else {
            self.fit(b, vp);
            return;
        };
        let half = 0.5 * vp[0].min(vp[1]) as f64;
        let radius = (re * physics::R_EARTH_GM).max(1e-9);
        self.cam = [b.x[i], b.y[i]];
        self.cam_z = b.z[i];
        self.zoom = ((half / radius) as f32).clamp(ZOOM_MIN, ZOOM_MAX);
        self.orbit_buf_valid = false;
    }

    /// Frame two named bodies together, centred on the first (the scenario's
    /// focus body) and zoomed so both stay in view with a margin.
    ///
    /// The Moon-forming scenario opens with the Proto-Earth and Theia ~0.26 AU
    /// apart; `frame_around`'s close-up would show the founder alone for the
    /// entire approach. This is the only automatic camera action the scenario takes:
    /// the zoom and the speed stay under the user's control afterwards. Falls
    /// back to the single-body close-up if either name is missing.
    pub(super) fn frame_pair(&mut self, b: &Bodies, pair: (&'static str, &'static str)) {
        let find = |name: &str| b.name.iter().position(|n| n.as_deref() == Some(name));
        let (Some(i), Some(j)) = (find(pair.0), find(pair.1)) else {
            self.frame_around(b, Some(pair.0), 20.0);
            return;
        };
        let (dx, dy, dz) = (b.x[j] - b.x[i], b.y[j] - b.y[i], b.z[j] - b.z[i]);
        let sep = (dx * dx + dy * dy + dz * dz).sqrt();
        let vp = self.last_vp;
        let half = 0.5 * vp[0].min(vp[1]) as f64;
        // 1.25× the separation keeps the second body at 80 % of the half-view;
        // the 20 R⊕ floor keeps a contact frame from collapsing onto the
        // primary.
        let radius = (1.25 * sep).max(20.0 * physics::R_EARTH_GM);
        self.cam = [b.x[i], b.y[i]];
        self.cam_z = b.z[i];
        self.zoom = ((half / radius) as f32).clamp(ZOOM_MIN, ZOOM_MAX);
        self.orbit_buf_valid = false;
    }

    pub(super) fn pick(&self, b: &Bodies, p: [f32; 2], vp: [f32; 2]) -> Option<u64> {
        let view = self.view();
        // The renderer draws from the presentation overlay whenever it is
        // active; pick must project the same position or a body drawn at A is
        // clicked at its live mid-step position B.
        let overlay = self.presentation.view(b);
        // Nearest to the cursor wins; on a near tie the body closer to the
        // viewer (smaller view-space depth) wins, as it is drawn on top.
        let mut best: Option<(f64, f64, usize)> = None;
        for i in 0..b.len() {
            let pos = match overlay.as_ref() {
                Some(o) => o.get(i),
                None => [b.x[i], b.y[i], b.z[i]],
            };
            let v = view.project(pos);
            let sx = vp[0] as f64 * 0.5 + v[0] * self.zoom as f64;
            let sy = vp[1] as f64 * 0.5 + v[1] * self.zoom as f64;
            let dx = sx - p[0] as f64;
            let dy = sy - p[1] as f64;
            let d = (dx * dx + dy * dy).sqrt();

            // Black holes are drawn with an accretion disk 6x the event horizon.
            // The minimum pick radius must match the visual size (24px).
            let rpx = match b.kind[i] {
                BodyKind::BlackHole => (b.r[i] * self.zoom as f64).max(24.0),
                _ => (b.r[i] * self.zoom as f64).max(8.0),
            };

            if d <= rpx
                && best.is_none_or(|(s, depth, _)| d < s - 1.0 || (d <= s + 1.0 && v[2] < depth))
            {
                best = Some((d, v[2], i));
            }
        }
        best.map(|(_, _, i)| b.id[i])
    }

    pub(super) fn cycle_selection(&mut self, b: &Bodies, dir: i32) {
        let prim = physics::primary_index(b);
        let mut list: Vec<(f64, u64)> = (0..b.len())
            .filter(|&i| {
                matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet)
                    && matches!(b.origin[i], BodyOrigin::Spawned | BodyOrigin::MoonEmbryo)
            })
            .map(|i| {
                let d = match prim {
                    Some(p) => ((b.x[i] - b.x[p]).powi(2)
                        + (b.y[i] - b.y[p]).powi(2)
                        + (b.z[i] - b.z[p]).powi(2))
                    .sqrt(),
                    None => 0.0,
                };
                (d, b.id[i])
            })
            .collect();
        if list.is_empty() {
            return;
        }
        list.sort_by(|a, c| a.0.partial_cmp(&c.0).unwrap_or(std::cmp::Ordering::Equal));
        let cur = self
            .selected
            .and_then(|id| list.iter().position(|e| e.1 == id));
        let n = list.len() as i32;
        let next = match cur {
            Some(k) => (k as i32 + dir).rem_euclid(n),
            None => {
                if dir >= 0 {
                    0
                } else {
                    n - 1
                }
            }
        };
        self.selected = Some(list[next as usize].1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Losing focus mid-drag must not leave the view turning or panning.
    #[test]
    fn p_focus_loss_ends_a_drag() {
        let mut sim = SimState::new();
        let vp = [800.0, 600.0];
        sim.cursor = [400.0, 300.0];
        sim.on_right_button(true, vp);
        sim.on_left_button(true, vp, &Shared::new(Bodies::with_capacity(0), true, 1.0));
        sim.release_drags();
        let before = (sim.yaw, sim.pitch, sim.cam, sim.cam_z);
        sim.on_cursor_moved([600.0, 450.0], vp);
        assert_eq!(before, (sim.yaw, sim.pitch, sim.cam, sim.cam_z));
    }

    /// A rightward drag moves the near side of the system right, with the
    /// cursor, whether the camera is above the plane or underneath it.
    #[test]
    fn p_turning_from_underneath_follows_the_drag() {
        let vp = [800.0, 600.0];
        let near_side_dx = |pitch: f64| {
            let mut sim = SimState::new();
            sim.zoom = 1.0;
            sim.pitch = pitch;
            sim.cursor = [400.0, 300.0];
            // A point on the plane, below the centre of the screen.
            let q = sim.view().screen_to_world([400.0, 450.0], vp);
            let before = sim.view().to_screen(q, vp)[0];
            sim.on_right_button(true, vp);
            sim.on_cursor_moved([430.0, 300.0], vp);
            sim.on_right_button(false, vp);
            sim.view().to_screen(q, vp)[0] - before
        };
        let above = near_side_dx(0.6);
        let below = near_side_dx(std::f64::consts::PI - 0.6);
        assert!(
            above > 1.0 && below > 1.0,
            "a rightward drag moved the near side {above} px from above and \
             {below} px from below; both should follow the cursor right"
        );
    }

    /// Picking must hit the body drawn under the cursor: it projects the same
    /// position the renderer uses, applies the per-kind pixel radius, and
    /// resolves overlaps to the nearest (then the front-most) body.
    #[test]
    fn p_pick_resolves_the_body_under_the_cursor() {
        let sim = SimState::new();
        let vp = [800.0, 600.0];
        let mut b = Bodies::with_capacity(2);
        b.push(0.0, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
        // 5 px to the right at the default zoom (0.7), inside both pick radii.
        b.push(5.0 / 0.7, 0.0, 0.0, 0.0, 1.0, BodyKind::Planet);
        assert_eq!(
            sim.pick(&b, [400.0, 300.0], vp),
            Some(b.id[0]),
            "the body at the centre was not picked"
        );
        assert_eq!(
            sim.pick(&b, [405.0, 300.0], vp),
            Some(b.id[1]),
            "the closer body lost the pick"
        );
        assert_eq!(
            sim.pick(&b, [50.0, 50.0], vp),
            None,
            "empty space picked a body"
        );
    }
}
