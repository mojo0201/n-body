//! wgpu renderer for the 2D scene: instanced quads for bodies, a line-list
//! for orbit and trail vertices, instanced soft points for dust grains,
//! additive glow halos around luminous bodies, and a ray-traced quad per
//! black hole.
//!
//! Layout contract
//! ---------------
//! Every vertex/instance struct is `#[repr(C)] + Pod + Zeroable` and mirrored
//! by the `VertexAttribute` offsets below and the `@location`s in
//! `render.wgsl`. The `_pad` fields keep WGSL's 16-byte alignment; do not
//! remove them.
//!
//! Pipelines
//! ---------
//!   * `body_pipeline`  - instanced triangle strip, one quad per body.
//!   * `orbit_pipeline` - line list, used for orbit lines and trails.
//!   * `dust_pipeline`  - instanced triangle strip, one ~1 px soft point per
//!     tracer grain, additive blending.
//!   * `glow_pipeline`  - instanced triangle strip, one additive halo per
//!     luminous body (stars, brown/white dwarfs, neutron stars).
//!   * `blackhole_pipeline` - instanced triangle strip, one quad per black
//!     hole; the fragment shader traces rays through Schwarzschild spacetime.
//!   * `comet_pipeline` - additive triangle list, a feathered ribbon per comet
//!     tail (ion and dust); the coma rides the glow pipeline.
//!   * `hz_pipeline` - additive triangle strip, one billboard per star's
//!     habitable zone; the fragment shader integrates the view ray through the
//!     spherical shell, so it reads as a translucent bubble rather than a set
//!     of coplanar rings.
//!   * `ring_pipeline` - instanced triangle strip, one annulus per ring group;
//!     the far and near halves are drawn on either side of the planet.
//!
//! Cameras
//! -------
//! `camera_bg` is the *relative* camera (pos = 0): bodies, dust, glow, black
//! holes, habitable-zone shells and trails are pre-subtracted by the camera on
//! the CPU in f64, which keeps f32 precision when zoomed in.
//! `orbit_camera_bg` is the *world* camera, used only by orbit lines and comet
//! tails (their vertices are built elsewhere in absolute f32 coordinates).

use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};

use crate::physics::{self, Bodies, BodyClass, BodyKind, BodyOrigin};
use crate::present::RenderPositions;
use crate::view::View3;

/// Fields the dust centre uniform can hold. Must match `DustFields` in the WGSL.
pub const MAX_DUST_FIELDS: usize = 256;
/// Cap on grains drawn per frame, summed over fields (subsampled above it).
const MAX_DUST_POINTS: usize = 2_000_000;
/// A field whose extent is smaller than this on screen is not drawn.
const DUST_MIN_PX: f64 = 6.0;
/// Minimum time between point-buffer rebuilds.
/// New fields start a million versions apart (see `init_fields`); a step adds one.
const DUST_NEW_FIELD_VERSION_STEP: u64 = 1_000_000;
const DUST_UPLOAD_MIN: Duration = Duration::from_millis(100);

// ---------------------------------------------------------------------------
// GPU structs
// ---------------------------------------------------------------------------

/// Mirrors `struct Camera` in `render.wgsl` (80 bytes, 16-aligned).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct CameraUniform {
    /// Focus point (zero for the relative camera).
    pub pos: [f32; 3],
    pub zoom: f32,
    pub viewport: [f32; 2],
    _pad1: [f32; 2],
    /// Rows of the world -> view rotation, each padded to a `vec4`.
    pub rot: [[f32; 4]; 3],
}

/// One body as an instanced quad. Offsets: pos 0, radius 12, color 16,
/// lit 28, light 32; stride 48.
///
/// `lit` is 1 for a body that a star lights (planets) and 0 for a body that
/// shines or is not shaded. `light` is the unit direction from the body to
/// its star, in world axes.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct BodyInstance {
    pub pos: [f32; 3],
    pub radius: f32,
    /// Flat colour: what a body too small to show its surface is drawn as.
    pub color: [f32; 3],
    pub lit: f32,
    pub light: [f32; 3],
    pub _pad: f32,
    /// Spin pole (world axes, unit) and the body's surface seed.
    pub pole_seed: [f32; 4],
    /// A body-fixed equatorial axis (world, unit, perpendicular to the pole)
    /// that turns with the body, and the `surface::Surface` code.
    pub axis_kind: [f32; 4],
    /// Surface albedo and thermal glow (0..1).
    pub albedo_emissive: [f32; 4],
    /// Atmosphere colour and strength.
    pub atm: [f32; 4],
    /// Colour of the light that falls on the body, and the quad's extent in
    /// body radii (above 1 when an atmosphere's halo shows past the limb).
    pub sun: [f32; 4],
    /// Per-surface parameters (`surface::SurfaceLook::params`).
    pub params: [f32; 4],
}

/// One endpoint of an orbit or trail segment (`Unorm8x4` colour), stride 16.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct OrbitVertex {
    pub pos: [f32; 3],
    pub color: [u8; 4],
}

/// One dust grain. `pos` is relative to the field's primary at upload time,
/// `weight` is the tracer mass in Earth masses, `field` indexes the centre
/// uniform. Offsets: pos 0, weight 12, field 16; stride 20.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct DustVertex {
    pub pos: [f32; 3],
    pub weight: f32,
    pub field: u32,
}

/// Everything needed to build the orbit lines for one frame. Sent to the
/// physics thread, where `compute_orbit_segments` runs.
#[derive(Clone, Copy, Debug)]
pub struct OrbitReq {
    pub zoom: f64,
    pub planets: bool,
    pub debris: bool,
    // Reserved for future culling. Currently unused by the builder.
    #[allow(dead_code)]
    pub cam: [f64; 3],
    #[allow(dead_code)]
    pub viewport: [f32; 2],
}

/// One glow halo around a luminous body. `pos` is camera-relative (same
/// convention as `BodyInstance`), `radius` is the outer edge of the halo
/// (not the body radius), `intensity` scales the peak alpha, and `color`
/// is the body's blackbody tint.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct GlowInstance {
    pub pos: [f32; 3],
    pub radius: f32,
    pub intensity: f32,
    pub color: [f32; 3],
    pub _pad: f32,
}

/// One star's habitable zone, as a screen-facing billboard.
///
/// `center` is camera-relative (same convention as `BodyInstance`), and the
/// radii are in Gm. The fragment shader computes the view ray's chord through
/// the spherical shell, so no tessellated sphere is needed. Offsets: center 0,
/// r_outer 12, r_inner 16, strength 20, color 24; stride 36.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct HzInstance {
    pub center: [f32; 3],
    pub r_outer: f32,
    pub r_inner: f32,
    pub strength: f32,
    pub color: [f32; 3],
}

/// One black hole. `pos` is camera-relative. `radius` is the event horizon.
///
/// Offsets: pos 0, radius 12, accretion 16, normal 20, t_peak 32, phase 36;
/// stride 40.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct BlackHoleInstance {
    pub pos: [f32; 3],
    pub radius: f32,
    /// 0..1 how strongly the disk is fed; the shader adds a faint floor so a
    /// lone hole still shows a thin inner flow instead of nothing.
    pub accretion: f32,
    /// Unit normal of the disk plane, world axes. The gas settles into the
    /// plane of its own angular momentum (`physics::disk_normal`), so the
    /// disk turns with the camera instead of being welded to the screen.
    pub normal: [f32; 3],
    /// Colour temperature of the brightest part of the disk, in kelvin.
    pub t_peak: f32,
    /// Angle of the disk's azimuthal pattern, radians. Advances with the
    /// simulation so the spiral shears as the gas orbits; wrapped on the CPU
    /// in f64, so it never loses f32 precision however old the system is.
    pub phase: f32,
}

/// One ring annulus. `center` is camera-relative world (the shader rotates it
/// into view space), `normal` is world-space, and `near` selects the half in
/// front of the planet (`1`) or behind it (`0`). Offsets: center 0, r_in 12,
/// r_out 16, opacity 20, near 24, normal 28, color 40, light 52, extra 64;
/// stride 80.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct RingInstance {
    pub center: [f32; 3],
    pub r_in: f32,
    pub r_out: f32,
    /// Face-on opacity, `1 − exp(−τ)` (`physics::Ring::opacity`).
    pub opacity: f32,
    pub near: f32,
    pub normal: [f32; 3],
    pub color: [f32; 3],
    /// Unit direction from the planet to its lighting star (world axes).
    pub light: [f32; 3],
    /// Planet radius (its shadow falls on the ring), structure seed, glow
    /// flag (1 = a self-luminous melt disk) and lit flag.
    pub extra: [f32; 4],
    /// In-plane axes (world): azimuth is measured from `axis_u` toward
    /// `axis_v`, the sense the ring material orbits in.
    pub axis_u: [f32; 3],
    /// Orbital angle of the material at the outer edge (radians); a ringlet
    /// at radius `r` has turned `turn · (r_out / r)^1.5`.
    pub turn: f32,
    pub axis_v: [f32; 3],
    pub _pad: f32,
}

/// One vertex of a comet tail ribbon. `pos` is world space (the comet
/// pipeline uses the world camera, like orbit lines).
///
/// `along` runs 0 at the nucleus to 1 at the tip and `side` runs -1..1 across
/// the ribbon, so the fragment shader can feather both edges analytically
/// instead of relying on vertex colour interpolation alone. Tint and base
/// alpha ride in `color`. Stride 24.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct CometVertex {
    pub pos: [f32; 3],
    pub along: f32,
    pub side: f32,
    pub color: [u8; 4],
}

// ---------------------------------------------------------------------------
// Vertex attribute tables
// ---------------------------------------------------------------------------

// The single source of truth for the CPU/GPU buffer layout. The pipelines
// below use these instead of inline `&[...]` arrays, because an offset typo
// in an inline array is invisible: the pipeline still validates, the draw
// still runs, and the shader reads each attribute out of the wrong bytes.
// `vertex_layouts_match_the_shader` checks every entry against
// `offset_of!`/`size_of` on the struct above and against the `@location`s in
// `render.wgsl`, so the three representations cannot drift apart.

/// `BodyInstance`: pos, radius, color, lit, light, then the six surface
/// `vec4`s. `_pad` has no attribute.
const BODY_ATTRIBUTES: &[wgpu::VertexAttribute] = &[
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 12,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 16,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 28,
        shader_location: 3,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 32,
        shader_location: 4,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 48,
        shader_location: 5,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 64,
        shader_location: 6,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 80,
        shader_location: 7,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 96,
        shader_location: 8,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 112,
        shader_location: 9,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 128,
        shader_location: 10,
    },
];

/// `OrbitVertex`: pos, `Unorm8x4` color.
const ORBIT_ATTRIBUTES: &[wgpu::VertexAttribute] = &[
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Unorm8x4,
        offset: 12,
        shader_location: 1,
    },
];

/// `DustVertex`: pos, weight, field index.
const DUST_ATTRIBUTES: &[wgpu::VertexAttribute] = &[
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 12,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Uint32,
        offset: 16,
        shader_location: 2,
    },
];

/// `GlowInstance`: pos, radius, intensity, color. `_pad` has no attribute.
const GLOW_ATTRIBUTES: &[wgpu::VertexAttribute] = &[
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 12,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 16,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 20,
        shader_location: 3,
    },
];

/// `HzInstance`: center, outer radius, inner radius, strength, color.
const HZ_ATTRIBUTES: &[wgpu::VertexAttribute] = &[
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 12,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 16,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 20,
        shader_location: 3,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 24,
        shader_location: 4,
    },
];

/// `RingInstance`: center, inner/outer radius, opacity, near flag, normal,
/// colour, light direction, extra, in-plane axes and orbital angle.
const RING_ATTRIBUTES: &[wgpu::VertexAttribute] = &[
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 12,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 16,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 20,
        shader_location: 3,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 24,
        shader_location: 4,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 28,
        shader_location: 5,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 40,
        shader_location: 6,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 52,
        shader_location: 7,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 64,
        shader_location: 8,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 80,
        shader_location: 9,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 92,
        shader_location: 10,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 96,
        shader_location: 11,
    },
];

/// `BlackHoleInstance`: pos, horizon radius, accretion, disk normal, peak
/// temperature, pattern phase.
const BLACKHOLE_ATTRIBUTES: &[wgpu::VertexAttribute] = &[
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 12,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 16,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 20,
        shader_location: 3,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 32,
        shader_location: 4,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 36,
        shader_location: 5,
    },
];

/// `CometVertex`: pos, along, side, `Unorm8x4` colour.
const COMET_ATTRIBUTES: &[wgpu::VertexAttribute] = &[
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 12,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 16,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Unorm8x4,
        offset: 20,
        shader_location: 3,
    },
];

/// Radius of the black shadow in horizon radii: 3·sqrt(3)/2. A distant
/// observer sees this disc, not the horizon itself, because light bends.
/// The shader traces rays and uses the same number (`BH_B_CRIT`).
const BH_SHADOW_IN_RS: f64 = 2.598_076;

/// Peak opacity of a habitable-zone shell (the centre of the disc, where the
/// view ray crosses the shell twice). The limb gets brighter analytically from
/// the longer chord, so this stays low enough to see planets through it.
const HZ_STRENGTH: f32 = 0.16;
/// The old ring band's green, kept for continuity.
const HZ_COLOR: [f32; 3] = [60.0 / 255.0, 210.0 / 255.0, 90.0 / 255.0];

/// Length of the view ray's chord through a sphere of radius `r` centred at
/// view-space depth `z`, in front of the camera.
///
/// The camera is orthographic, so every fragment's ray is the line
/// `(x, y, t)` with `t >= 0`; the visible part of the sphere is
/// `max(0, z + h) - max(0, z - h)` where `h² = r² - b²` and `b` is the
/// impact parameter. This handles the camera inside the sphere (`z - h < 0`)
/// and a sphere entirely behind it (both terms zero). The WGSL fragment
/// shader mirrors this function; it is compiled only for the unit test that
/// pins the math.
#[cfg(test)]
fn shell_chord(b: f64, z: f64, r: f64) -> f64 {
    if !(b < r) {
        return 0.0; // outside the disc, or a non-finite impact parameter
    }
    let h = (r * r - b * b).sqrt();
    (z + h).max(0.0) - (z - h).max(0.0)
}

/// How fast the accretion disk's azimuthal pattern turns, in radians per
/// simulation time unit.
///
/// The real inner disk orbits in milliseconds around a stellar-mass hole and
/// in hours around a supermassive one; at any watchable frame rate both are a
/// strobe. This is an artistic rate — roughly one turn per 25 s at the Solar
/// preset's ~10 steps/s. Tying it to simulated time rather than wall time
/// keeps the pattern frozen while the simulation is paused, like everything
/// else in the scene.
const BH_PATTERN_RATE: f64 = 12.0;

/// Glow strength factor from luminosity `l` in L☉. A log scale: 1 at the
/// Sun, about 0.6 at 0.01 L☉, about 1.4 at 100 L☉. Clamped so a very dim
/// body keeps a faint halo and a very bright one does not wash out.
fn glow_luminosity_factor(l: f64) -> f64 {
    if !l.is_finite() || l <= 0.0 {
        return 0.25;
    }
    (1.0 + 0.2 * l.log10()).clamp(0.25, 1.8)
}

// ---------------------------------------------------------------------------
// Colors
// ---------------------------------------------------------------------------

/// Approximate sRGB color of a blackbody at `t_kelvin`, normalized to
/// [0, 1]. Tanner Helland's fit, accurate to a few percent over 1000 K
/// .. 40,000 K. Outside that range the endpoints are clamped — deeper
/// red than 1000 K can't be expressed in sRGB, and above 40,000 K the
/// eye can't distinguish further blue-shift.
fn blackbody_to_rgb(t_kelvin: f64) -> [f32; 3] {
    let t = (t_kelvin / 100.0).clamp(10.0, 400.0);
    let (r, g, b) = if t <= 66.0 {
        let r = 255.0;
        let g = 99.4708025861 * t.ln() - 161.1195681661;
        let b = if t <= 19.0 {
            0.0
        } else {
            138.5177312231 * (t - 10.0).ln() - 305.0447927307
        };
        (r, g, b)
    } else {
        let r = 329.698727446 * (t - 60.0).powf(-0.1332047592);
        let g = 288.1221695283 * (t - 60.0).powf(-0.0755148492);
        let b = 255.0;
        (r, g, b)
    };
    [
        (r.clamp(0.0, 255.0) / 255.0) as f32,
        (g.clamp(0.0, 255.0) / 255.0) as f32,
        (b.clamp(0.0, 255.0) / 255.0) as f32,
    ]
}

/// Hermite step from 0 at `e0` to 1 at `e1` (either order).
fn smoothstep_f64(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Piecewise-linear colour ramp over `ln T`.
fn ramp(t: f64, stops: &[(f64, [f32; 3])]) -> [f32; 3] {
    if t <= stops[0].0 {
        return stops[0].1;
    }
    for w in stops.windows(2) {
        if t <= w[1].0 {
            let f = ((t / w[0].0).ln() / (w[1].0 / w[0].0).ln()) as f32;
            let (a, c) = (w[0].1, w[1].1);
            return [
                a[0] + (c[0] - a[0]) * f,
                a[1] + (c[1] - a[1]) * f,
                a[2] + (c[2] - a[2]) * f,
            ];
        }
    }
    stops[stops.len() - 1].1
}

/// Colour of a spawned planet at equilibrium temperature `t` (K).
///
/// Giants (≥ 50 M⊕) follow the Sudarsky classes: cream ammonia clouds below
/// ~150 K, white water clouds to ~250 K, clear blue-ish to ~1400 K, then dark
/// alkali-metal absorbers glowing red-orange above ~2000 K. Rocky worlds go
/// from frozen blue-white through temperate blue-green and scorched brown to
/// glowing lava. Ice giants and icy worlds keep their class colour.
fn planet_color_for_temp(t: f64, m: f64, class: BodyClass) -> Option<[f32; 3]> {
    if m >= 50.0 {
        let glow = smoothstep_f64(1300.0, 2200.0, t) as f32;
        let z = giant_zone_color(t);
        return Some([
            z[0] + (HOT_GIANT_GLOW[0] - z[0]) * 0.8 * glow,
            z[1] + (HOT_GIANT_GLOW[1] - z[1]) * 0.8 * glow,
            z[2] + (HOT_GIANT_GLOW[2] - z[2]) * 0.8 * glow,
        ]);
    }
    if class == BodyClass::Rocky {
        return Some(ramp(
            t,
            &[
                (120.0, [0.80, 0.85, 0.92]),
                (230.0, [0.62, 0.74, 0.88]),
                (300.0, [0.32, 0.52, 0.72]),
                (400.0, [0.62, 0.55, 0.42]),
                (900.0, [0.55, 0.40, 0.32]),
                (1500.0, [0.85, 0.42, 0.18]),
                (2200.0, [1.00, 0.55, 0.20]),
            ],
        ));
    }
    None
}

/// Thermal glow of an ultra-hot giant's ~2000–2500 K photosphere, which is
/// what one is seen by (`surface::giant_look`).
pub(crate) const HOT_GIANT_GLOW: [f32; 3] = [1.0, 0.42, 0.16];

/// Reflected cloud-top colour of a giant at equilibrium temperature `t` (K),
/// by Sudarsky class (see `planet_color_for_temp`). `surface` draws the
/// bands from it. Past ~1800 K the dayside reflects almost nothing (WASP-12 b's
/// geometric albedo is < 0.1): the glow is emission, added separately.
pub(crate) fn giant_zone_color(t: f64) -> [f32; 3] {
    ramp(
        t,
        &[
            (60.0, [0.80, 0.72, 0.58]),
            (150.0, [0.86, 0.78, 0.62]),
            (250.0, [0.93, 0.93, 0.90]),
            (800.0, [0.60, 0.68, 0.82]),
            (1400.0, [0.30, 0.42, 0.72]),
            (1800.0, [0.20, 0.17, 0.17]),
            (2500.0, [0.14, 0.11, 0.10]),
        ],
    )
}

/// How active a comet is at heliocentric distance `r_au`, as a fraction of its
/// peak (which is normalised to 1 at 1 AU, near perihelion for a typical
/// Jupiter-family comet).
///
/// Water-ice sublimation turns on inside ~3–4 AU, so `onset` is a smooth
/// step over that band; past it the production rate falls as the inverse
/// square of the distance, the way the sublimation rate follows the incident
/// flux. The old curve (`smoothstep` over 1.5–4 AU) stayed bright out to 3 AU
/// and then died abruptly, which made distant comets grow tails they should
/// not have had.
pub(crate) fn comet_activity_from_au(r_au: f64) -> f64 {
    if !r_au.is_finite() || !(r_au > 0.0) {
        return 0.0;
    }
    let onset = ((4.0 - r_au) / 1.5).clamp(0.0, 1.0);
    let onset = onset * onset * (3.0 - 2.0 * onset);
    onset * (1.0 / (r_au * r_au)).min(1.0)
}

/// `comet_activity_from_au` for body `i`, using the distance to its host
/// star (the same distance `body_color` shades by).
pub(crate) fn comet_activity(b: &Bodies, i: usize) -> f64 {
    comet_activity_from_au(physics::host_distance(b, i) / physics::au_in_gm())
}

/// Colour temperature at the brightest part of an accretion disk, in kelvin.
///
/// A thin disk at a fixed Eddington ratio peaks at `T ∝ M^(-1/4)`: a 10 M☉
/// remnant radiates in the X-rays, a supermassive hole in the optical. The
/// shader cannot show 10^7 K (everything past 40,000 K is the same blue), and
/// a blue-white disk reads as grey haze at partial opacity, so the mapping is
/// anchored at 9000 K for a 10 M☉ hole — white-hot, with a blue cast — and
/// falls to deep orange for a billion-solar-mass one.
fn bh_peak_temp(m_sun: f64) -> f64 {
    if !m_sun.is_finite() || !(m_sun > 0.0) {
        return 6000.0;
    }
    (9_000.0 * (m_sun / 10.0).powf(-0.25)).clamp(3000.0, 20_000.0)
}

/// Brightness of the disk for a given feed level (`physics::accretion_level`).
///
/// Even a hole with nothing falling in keeps a faint inner flow: the ISCO of
/// a gas-rich galaxy is never perfectly empty, and, more to the point, a shadow
/// with no light around it is invisible. The floor is what lets the white
/// outline that used to draw attention to a hole be deleted.
fn bh_disk_fill(level: f64) -> f64 {
    0.35 + 0.65 * level.clamp(0.0, 1.0)
}

/// Color for a body, by kind + subclass. Stars use spectral class (giants are
/// red), brown dwarfs their temperature class, remnants fixed colours.
/// A planet is the disc-averaged colour of its surface (`surface::surface_look`),
/// so a body too small to show its surface reads as the colour it averages to;
/// belt and debris bodies have a fixed colour per class. A planet-class body
/// still hot from an impact glows on top of that colour (`incandescent`).
pub fn body_color(b: &Bodies, i: usize) -> [f32; 3] {
    if matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet) {
        planet_color(b, i, &crate::surface::surface_look(b, i))
    } else {
        base_color(b, i)
    }
}

/// `body_color` of a planet whose look is already known.
fn planet_color(b: &Bodies, i: usize, look: &crate::surface::SurfaceLook) -> [f32; 3] {
    incandescent(look.mean, b.temp_k[i])
}

/// Grey-brown basalt: impact rubble is shocked, partly melted mantle rock.
const BASALT: [f32; 3] = [0.50, 0.47, 0.44];

/// Below this a surface does not visibly glow (the Draper point is ~800 K).
const GLOW_START_K: f64 = 700.0;
/// Above this the glow hides the rock colour completely.
const GLOW_FULL_K: f64 = 1500.0;

/// Blend `base` toward the incandescent colour of rock at `t_k`. The hue is
/// that of a blackbody at no more than the melt's photosphere temperature
/// (`physics::MELT_PHOTOSPHERE_K`): a shocked mantle can be 5000 K inside, but
/// a molten body radiates through a ~2300 K silicate-vapour photosphere, so it
/// glows orange, not white. 0 K (no impact heat recorded) leaves `base` alone.
fn incandescent(base: [f32; 3], t_k: f64) -> [f32; 3] {
    if !(t_k > GLOW_START_K) {
        return base;
    }
    let s = ((t_k - GLOW_START_K) / (GLOW_FULL_K - GLOW_START_K)).clamp(0.0, 1.0);
    let w = (s * s * (3.0 - 2.0 * s)) as f32;
    let glow = blackbody_to_rgb(t_k.min(physics::MELT_PHOTOSPHERE_K));
    [
        base[0] + (glow[0] - base[0]) * w,
        base[1] + (glow[1] - base[1]) * w,
        base[2] + (glow[2] - base[2]) * w,
    ]
}

/// The class colour of a body before any surface model: what a star,
/// remnant or small body is drawn with, and the palette `surface` starts from.
pub(crate) fn base_color(b: &Bodies, i: usize) -> [f32; 3] {
    match b.kind[i] {
        BodyKind::Star => {
            if let Some(phase) = physics::phase_of(b, i) {
                match phase {
                    physics::StellarPhase::RedGiant => return [1.00, 0.55, 0.35],
                    physics::StellarPhase::AsymptoticGiant => return [1.00, 0.42, 0.28],
                    physics::StellarPhase::RedSupergiant => return [1.00, 0.40, 0.25],
                    physics::StellarPhase::WolfRayet => return [0.72, 0.82, 1.00],
                    _ => {}
                }
            }

            let t = physics::temperature_of(b, i);
            if t.is_finite() && t > 0.0 {
                blackbody_to_rgb(t)
            } else {
                // Fallback for degenerate cases (temperature not
                // available for this body).
                match physics::star_class(b.m[i]) {
                    'M' => [1.0, 0.62, 0.45],
                    'K' => [1.0, 0.78, 0.55],
                    'G' => [1.0, 0.95, 0.75],
                    'F' => [1.0, 1.0, 0.92],
                    'A' => [0.85, 0.9, 1.0],
                    'B' => [0.65, 0.75, 1.0],
                    // O stars: the bluest main-sequence class there is.
                    _ => [0.55, 0.65, 1.0],
                }
            }
        }
        BodyKind::BrownDwarf => {
            let t = physics::bd_state(b.m[i], b.age_gyr[i]).temperature;
            if t.is_finite() && t > 0.0 {
                // Below ~1300 K (the T dwarfs) the sodium and potassium
                // lines eat the yellow and green out of the spectrum, so a
                // cool brown dwarf looks magenta, not the deep red of a
                // blackbody (Burrows, Marley & Sharp 2000).
                let magenta = smoothstep_f64(1300.0, 900.0, t) as f32;
                let c = blackbody_to_rgb(t);
                let m = [0.80, 0.22, 0.45];
                [
                    c[0] + (m[0] - c[0]) * magenta,
                    c[1] + (m[1] - c[1]) * magenta,
                    c[2] + (m[2] - c[2]) * magenta,
                ]
            } else {
                match physics::bd_class_for_temp(t) {
                    'M' => [0.85, 0.35, 0.15],
                    'L' => [0.75, 0.25, 0.10],
                    'T' => [0.55, 0.15, 0.08],
                    'Y' => [0.35, 0.10, 0.05],
                    _ => [0.6, 0.2, 0.1],
                }
            }
        }
        // A white dwarf cools from blue-white through white to the orange
        // of the oldest ones (~4000 K after ~10 Gyr).
        BodyKind::WhiteDwarf => {
            let t = physics::temperature_of(b, i);
            if t.is_finite() && t > 0.0 {
                blackbody_to_rgb(t)
            } else {
                [0.90, 0.92, 1.0]
            }
        }
        BodyKind::NeutronStar => [1.0, 0.95, 0.85],
        BodyKind::BlackHole => [1.0, 0.35, 0.35],
        BodyKind::Planet | BodyKind::DwarfPlanet => {
            // Interstellar comets get a cyan-white coma, distinct from both the
            // dormant violet ISO and a solar-system comet's warmer nucleus.
            if b.origin[i] == BodyOrigin::InterstellarComet {
                return [0.72, 0.88, 1.00];
            }
            // Comets and active asteroids share the activity-driven ramp:
            // dark, tar-like far out, bright when the coma is on.
            if b.origin[i].has_coma() {
                // Smooth blend: dark, tar-like nucleus far out, bright
                // point (coma core) when active. The square root of the
                // production rate, because the visible brightness of a coma
                // grows far more slowly than the gas output.
                let t = comet_activity(b, i).sqrt() as f32;
                let (dark, lit) = ([0.30f32, 0.31, 0.34], [0.95f32, 0.97, 1.00]);
                return [
                    dark[0] + (lit[0] - dark[0]) * t,
                    dark[1] + (lit[1] - dark[1]) * t,
                    dark[2] + (lit[2] - dark[2]) * t,
                ];
            }
            // Interstellar objects get a violet tint, distinct from
            // both comets (cyan-white) and debris (grey), so an ISO
            // visually reads as "not from around here".
            if b.origin[i] == BodyOrigin::Interstellar {
                return [0.85, 0.65, 1.00];
            }
            // Rogues get red-orange (hot, dark, radiogenic) — distinct
            // from both comets (cyan) and ISOs (violet). Readily
            // identifiable at a glance.
            if b.origin[i] == BodyOrigin::RoguePlanet {
                return [0.90, 0.42, 0.25];
            }
            // Damocloids are extinct comet nuclei: darker and browner than a
            // main-belt asteroid, but not the active cyan of a comet.
            if b.origin[i] == BodyOrigin::Damocloid {
                return [0.42, 0.36, 0.30];
            }
            // Spawned planets are coloured from their equilibrium temperature
            // (gas giants by Sudarsky class, rocky worlds from lava to ice).
            if b.origin[i] == BodyOrigin::Spawned
                && let Some(t) = physics::planet_equilibrium_temp(b, i)
                && let Some(c) = planet_color_for_temp(t, b.m[i], b.class[i])
            {
                return c;
            }
            // A spawned body past 50 M⊕ is a gas giant — keep the tan
            // look instead of the pale-blue Icy class colour.
            if b.m[i] >= 50.0 && b.origin[i] == BodyOrigin::Spawned {
                return [0.85, 0.75, 0.60];
            }
            match b.class[i] {
                BodyClass::C => [0.30, 0.28, 0.26],   // carbonaceous: dark gray
                BodyClass::S => [0.55, 0.50, 0.42],   // silicaceous: tan-gray
                BodyClass::M => [0.60, 0.60, 0.62],   // metallic: silvery
                BodyClass::V => [0.55, 0.45, 0.35],   // basaltic: brown
                BodyClass::Icy => [0.68, 0.78, 0.88], // ice: pale blue-white
                // Impact and tidal rubble is rock, not a planet: the distance
                // tint below made a fresh protolunar disk pale blue.
                BodyClass::Rocky if b.origin[i].is_rubble() => BASALT,
                BodyClass::Rocky => {
                    // Inner planets keep the existing distance tint.
                    let d = physics::host_distance(b, i) as f32;
                    let t = (d / 800.0).clamp(0.0, 1.0);
                    [0.4 + 0.4 * t, 0.6, 1.0 - 0.5 * t]
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Body instance construction
// ---------------------------------------------------------------------------

/// One tail of a comet, in the shape `comet_ribbon` needs.
struct TailSpec {
    /// Unit direction of the tail (anti-sunward for both tails).
    dir: [f64; 3],
    /// Unit direction the tail curls away from as it lengthens: the
    /// direction the nucleus is moving, so the dust is left behind.
    lag: [f64; 3],
    /// How far the tip is pulled back, as a fraction of the length.
    bend: f64,
    /// Length in world units.
    len: f64,
    /// Half-width at the nucleus and at the tip, in world units.
    w0: f64,
    w1: f64,
    tint: [u8; 3],
    /// Base opacity at the nucleus, before the shader's falloff.
    alpha: f64,
}

/// Append one feathered ribbon to `out`: ten segments from `centre` along
/// `spec.dir`, curling `spec.bend` of its length toward `-spec.lag` and
/// widening from `w0` to `w1`.
///
/// The cross-section runs along `dir x view_dir`, i.e. across the line of
/// sight, so the ribbon always faces the camera. A tail pointing straight at
/// the camera has no such direction: the fallback is any axis across the view,
/// which makes a head-on tail a small round blob instead of a sliver at a
/// random screen angle (what the old single-triangle builder produced).
fn comet_ribbon(out: &mut Vec<CometVertex>, centre: [f64; 3], spec: &TailSpec, vd: [f64; 3]) {
    const COMET_SEGMENTS: usize = 10;
    let cross = |a: [f64; 3], c: [f64; 3]| {
        [
            a[1] * c[2] - a[2] * c[1],
            a[2] * c[0] - a[0] * c[2],
            a[0] * c[1] - a[1] * c[0],
        ]
    };
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let mut n = cross(spec.dir, vd);
    let mut nl = norm(n);
    if !(nl > 1e-9) {
        let up = if vd[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        n = cross(vd, up);
        nl = norm(n);
    }
    if !(nl > 1e-9) || !nl.is_finite() {
        return; // view_dir is degenerate; nothing sensible to draw
    }
    n = [n[0] / nl, n[1] / nl, n[2] / nl];

    let base = [
        spec.tint[0],
        spec.tint[1],
        spec.tint[2],
        (spec.alpha * 255.0).clamp(0.0, 255.0) as u8,
    ];
    // Point at fraction `s` along the tail.
    let at = |s: f64| -> [f64; 3] {
        let b = spec.bend * spec.len * s * s;
        [
            centre[0] + spec.dir[0] * spec.len * s - spec.lag[0] * b,
            centre[1] + spec.dir[1] * spec.len * s - spec.lag[1] * b,
            centre[2] + spec.dir[2] * spec.len * s - spec.lag[2] * b,
        ]
    };
    let mut prev = at(0.0);
    let mut prev_w = spec.w0;
    for seg in 0..COMET_SEGMENTS {
        let s0 = seg as f64 / COMET_SEGMENTS as f64;
        let s = (seg + 1) as f64 / COMET_SEGMENTS as f64;
        let cur = at(s);
        let cur_w = spec.w0 + (spec.w1 - spec.w0) * s;
        let edge = |p: [f64; 3], w: f64, k: f64| -> [f64; 3] {
            [
                p[0] + n[0] * w * k,
                p[1] + n[1] * w * k,
                p[2] + n[2] * w * k,
            ]
        };
        let a = edge(prev, prev_w, -1.0);
        let b = edge(prev, prev_w, 1.0);
        let c = edge(cur, cur_w, 1.0);
        let d = edge(cur, cur_w, -1.0);
        let push = |out: &mut Vec<CometVertex>, p: [f64; 3], along: f64, side: f64| {
            out.push(CometVertex {
                pos: [p[0] as f32, p[1] as f32, p[2] as f32],
                along: along as f32,
                side: side as f32,
                color: base,
            });
        };
        // Two triangles per segment, wound independently.
        push(out, a, s0, -1.0);
        push(out, b, s0, 1.0);
        push(out, c, s, 1.0);
        push(out, a, s0, -1.0);
        push(out, c, s, 1.0);
        push(out, d, s, -1.0);
        prev = cur;
        prev_w = cur_w;
    }
}

/// Comet tails: for each active comet a blue ion tail pointing straight away
/// from the host and a shorter, curved, yellowish dust tail bent back along
/// the orbit.
///
/// Both are feathered ribbons in world coordinates for the additive comet
/// pipeline (`comet_ribbon`): `along` and `side` ride on the vertices so the
/// fragment shader softens the cross-section and the tip analytically. Length
/// follows the production rate (`comet_activity_from_au`), and a tail shorter
/// than a couple of pixels is dropped entirely — the coma (a glow sprite, see
/// `build_glow_instances`) keeps the comet visible at wide zoom, instead of
/// the old 12-pixel minimum length that turned distant comets into lamps.
pub fn build_comet_tails(b: &Bodies, view: &View3) -> Vec<CometVertex> {
    build_comet_tails_with_positions(b, view, None)
}

/// Comet tails using a presentation position overlay for the nucleus and its
/// host. The live velocities still orient the dust tail; only the drawn
/// centre is interpolated.
pub fn build_comet_tails_with_positions(
    b: &Bodies,
    view: &View3,
    positions: Option<&RenderPositions<'_>>,
) -> Vec<CometVertex> {
    let mut out = Vec::new();
    if !b.parent_cache_valid {
        return out;
    }
    let au = physics::au_in_gm();
    let z = view.zoom.max(1e-6);
    let vd = view.view_dir();
    for i in 0..b.len() {
        if b.dead[i] {
            continue;
        }
        if !b.origin[i].has_coma() {
            if b.origin[i] == BodyOrigin::Spawned
                && let Some(f) = crate::surface::outflow(b, i)
            {
                outflow_tail(&mut out, b, i, f, z, vd, positions);
            }
            continue;
        }
        // A bound comet/active asteroid has a parent from the cache. An
        // interstellar comet is unbound and has no parent by design, so its
        // tail is referenced to the primary star; otherwise 2I/Borisov would
        // never show a coma as it crossed the inner system.
        let h = match b.parent_cache.get(i).copied().flatten() {
            Some(h) => h,
            None if b.origin[i] == BodyOrigin::InterstellarComet => {
                let Some(p) = physics::primary_index(b) else {
                    continue;
                };
                p
            }
            None => continue,
        };
        if h >= b.len() || !physics::is_host_kind(b.kind[h]) {
            continue;
        }
        let (xi, yi, zi) = position_of(b, i, positions);
        let (xh, yh, zh) = position_of(b, h, positions);
        let dx = xi - xh;
        let dy = yi - yh;
        let dz = zi - zh;
        let d = dx.hypot(dy).hypot(dz);
        if !(d > 0.0) || !d.is_finite() {
            continue;
        }
        let act = comet_activity_from_au(d / au);
        if act < 0.02 {
            continue;
        }
        let len = 0.6 * au * act.sqrt();
        if len * z < 2.0 {
            continue; // sub-pixel: the coma carries it
        }
        let centre = [xi, yi, zi];
        let (ux, uy, uz) = (dx / d, dy / d, dz / d); // away from the host
        // Velocity direction relative to the host, for the curved dust tail.
        let (vx, vy, vz) = (b.vx[i] - b.vx[h], b.vy[i] - b.vy[h], b.vz[i] - b.vz[h]);
        let v = vx.hypot(vy).hypot(vz);
        let lag = if v > 0.0 {
            [vx / v, vy / v, vz / v]
        } else {
            [0.0; 3]
        };
        // One pixel of width in world units, so a tail never collapses into a
        // hairline however far the camera is.
        let w_px = 1.2 / z;
        // Ion tail: straight, narrow, nearly parallel-sided. The gas is swept
        // out along the field lines, so it does not lag.
        comet_ribbon(
            &mut out,
            centre,
            &TailSpec {
                dir: [ux, uy, uz],
                lag: [0.0; 3],
                bend: 0.0,
                len,
                w0: (0.03 * len).max(w_px),
                w1: (0.05 * len).max(w_px),
                tint: [120, 170, 255],
                alpha: 0.55 * act,
            },
            vd,
        );
        // Dust tail: shorter and brighter, a curved fan. Grains of different
        // beta lag by different amounts, which is what fans it out.
        comet_ribbon(
            &mut out,
            centre,
            &TailSpec {
                dir: [ux, uy, uz],
                lag,
                bend: 0.5,
                len: 0.8 * len,
                w0: (0.04 * len).max(1.2 * w_px),
                w1: (0.16 * len).max(1.2 * w_px),
                tint: [255, 242, 215],
                alpha: 0.50 * act,
            },
            vd,
        );
    }
    out
}

/// The tail of a planet losing material (`surface::outflow`), pointed away
/// from its star and trailing its orbit.
fn outflow_tail(
    out: &mut Vec<CometVertex>,
    b: &Bodies,
    i: usize,
    f: crate::surface::Outflow,
    z: f64,
    vd: [f64; 3],
    positions: Option<&RenderPositions<'_>>,
) {
    let Some(h) = b.parent_cache.get(i).copied().flatten() else {
        return;
    };
    if h >= b.len() || !physics::is_host_kind(b.kind[h]) {
        return;
    }
    let (xi, yi, zi) = position_of(b, i, positions);
    let (xh, yh, zh) = position_of(b, h, positions);
    let (dx, dy, dz) = (xi - xh, yi - yh, zi - zh);
    let d = dx.hypot(dy).hypot(dz);
    if !(d > 0.0) || !d.is_finite() {
        return;
    }
    let (vx, vy, vz) = (b.vx[i] - b.vx[h], b.vy[i] - b.vy[h], b.vz[i] - b.vz[h]);
    let v = vx.hypot(vy).hypot(vz);
    let lag = if v > 0.0 {
        [vx / v, vy / v, vz / v]
    } else {
        [0.0; 3]
    };
    let r = positions.map(|p| p.radius(i)).unwrap_or(b.r[i]);
    let w_px = 1.0 / z;
    let spec = match f.kind {
        // The escaping cloud: tens of planet radii, swept back by the stellar
        // wind and the orbit (GJ 436 b's extends ~50 R_p).
        crate::surface::OutflowKind::Gas => {
            let len = r * (8.0 + 40.0 * f.strength);
            TailSpec {
                dir: [dx / d, dy / d, dz / d],
                lag,
                bend: 0.6,
                len,
                w0: r.max(w_px),
                w1: (3.0 * r).max(w_px),
                tint: [150, 205, 255],
                alpha: 0.22 * f.strength,
            }
        }
        // Dust: a long, strongly trailing tail, a good fraction of the orbit
        // for the fastest-disintegrating planets (KIC 12557548 b).
        crate::surface::OutflowKind::Dust => {
            let len = 0.08 * d * f.strength.sqrt();
            TailSpec {
                dir: [dx / d, dy / d, dz / d],
                lag,
                bend: 1.2,
                len,
                w0: (1.5 * r).max(w_px),
                w1: (0.012 * d).max(w_px),
                tint: [255, 226, 190],
                alpha: 0.45 * f.strength,
            }
        }
    };
    if spec.len * z < 2.0 {
        return;
    }
    comet_ribbon(out, [xi, yi, zi], &spec, vd);
}

/// Minimum on-screen radius, in **pixels**, that the renderer guarantees for
/// a body of this kind and origin. Shared with the UI overlays (the selection
/// ring and label anchor) so they measure the same disc the sphere pipeline
/// draws instead of the raw physical radius.
pub fn min_screen_radius(kind: BodyKind, origin: BodyOrigin) -> f64 {
    let rubble = origin != BodyOrigin::Spawned
        && origin != BodyOrigin::IrregularMoon
        && origin != BodyOrigin::MoonEmbryo;
    match kind {
        BodyKind::Star => 3.0,
        BodyKind::BrownDwarf => 2.5,
        BodyKind::WhiteDwarf => 2.0,
        BodyKind::NeutronStar => 1.5,
        BodyKind::BlackHole => 4.0,
        BodyKind::Planet => {
            if origin.has_coma() {
                // A real nucleus is < 10 km across — sub-pixel at any
                // zoom that also shows the tail. Keep it at 0.7 px so
                // it reads as a bright point source, not an asteroid.
                0.7
            } else if rubble {
                1.0
            } else {
                1.6
            }
        }
        BodyKind::DwarfPlanet => {
            if rubble {
                1.0
            } else {
                1.2
            }
        }
    }
}

/// Screen radius in pixels the sphere pipeline draws for a body of physical
/// radius `r` at `zoom` (world → pixels): the physical radius, floored at
/// [`min_screen_radius`]. `r` may be the interpolated presentation radius.
pub fn displayed_screen_radius(kind: BodyKind, origin: BodyOrigin, r: f64, zoom: f64) -> f64 {
    (r * zoom).max(min_screen_radius(kind, origin))
}

impl BodyInstance {
    /// Build a `BodyInstance`. The displayed radius is floored at a per-kind
    /// minimum in screen pixels so every body stays visible (black holes 4 px,
    /// stars 3, spawned planets 1.6, belt/debris 1). Non-finite inputs go
    /// off-screen with radius 0.
    pub fn new(
        kind: BodyKind,
        origin: BodyOrigin,
        color: [f32; 3],
        x: f64,
        y: f64,
        z: f64,
        r: f64,
        zoom: f32,
    ) -> Self {
        if !x.is_finite() || !y.is_finite() || !z.is_finite() || !r.is_finite() {
            return Self {
                pos: [1e12, 1e12, 0.0],
                radius: 0.0,
                color: [0.0; 3],
                ..Self::flat_defaults(color)
            };
        }
        let zf = zoom.max(1e-6) as f64;
        let disp_r = (displayed_screen_radius(kind, origin, r, zf) / zf) as f32;
        Self {
            pos: [x as f32, y as f32, z as f32],
            radius: disp_r,
            ..Self::flat_defaults(color)
        }
    }

    /// A flat disc of `color`: no surface, no atmosphere, white light.
    fn flat_defaults(color: [f32; 3]) -> Self {
        Self {
            pos: [0.0; 3],
            radius: 0.0,
            color,
            lit: 0.0,
            light: [0.0; 3],
            _pad: 0.0,
            pole_seed: [0.0, 0.0, 1.0, 0.0],
            axis_kind: [1.0, 0.0, 0.0, crate::surface::Surface::Flat as u32 as f32],
            albedo_emissive: [color[0], color[1], color[2], 0.0],
            atm: [0.0; 4],
            sun: [1.0, 1.0, 1.0, 1.0],
            params: [0.0; 4],
        }
    }

    /// Draw this body with the surface `look`, turned so that `axis` (a unit
    /// equatorial vector fixed to the body) points where it does now about
    /// the unit `pole`.
    pub fn with_surface(
        mut self,
        look: &crate::surface::SurfaceLook,
        seed: f32,
        pole: [f64; 3],
        axis: [f64; 3],
    ) -> Self {
        let f = |v: [f64; 3]| [v[0] as f32, v[1] as f32, v[2] as f32];
        let (p, a) = (f(pole), f(axis));
        self.pole_seed = [p[0], p[1], p[2], seed];
        let code = look.surface as u32
            + if look.locked {
                crate::surface::LOCKED_CODE
            } else {
                0
            };
        self.axis_kind = [a[0], a[1], a[2], code as f32];
        let al = look.albedo;
        self.albedo_emissive = [al[0], al[1], al[2], look.emissive];
        self.atm = look.atm;
        self.params = look.params;
        self.sun[3] = 1.0 + look.atm_height.max(0.0);
        self
    }

    /// The colour of the light falling on the body.
    #[inline]
    pub fn with_light_color(mut self, c: [f32; 3]) -> Self {
        self.sun = [c[0], c[1], c[2], self.sun[3]];
        self
    }

    /// Shade this body as a sphere lit from direction `dir` (world axes, unit
    /// vector from the body to the star). Planets use this.
    #[inline]
    pub fn with_light(mut self, dir: [f64; 3]) -> Self {
        if dir.iter().all(|c| c.is_finite()) {
            self.lit = 1.0;
            self.light = [dir[0] as f32, dir[1] as f32, dir[2] as f32];
        }
        self
    }
}

// ---------------------------------------------------------------------------
// Orbit line builder (runs on the physics thread)
// ---------------------------------------------------------------------------

/// Flatten `(start, end, color)` segments into a line-list vertex buffer.
pub fn segments_to_vertices(segs: &[([f32; 3], [f32; 3], [u8; 4])]) -> Vec<OrbitVertex> {
    let mut verts = Vec::with_capacity(segs.len() * 2);
    for (p0, p1, color) in segs {
        verts.push(OrbitVertex {
            pos: *p0,
            color: *color,
        });
        verts.push(OrbitVertex {
            pos: *p1,
            color: *color,
        });
    }
    verts
}

// ---------------------------------------------------------------------------
// Renderer
// ---------------------------------------------------------------------------

/// Smallest on-screen radius, in pixels, at which a body is drawn with its
/// surface. Below it the shader shows the flat colour anyway.
const SURFACE_MIN_PX: f64 = 2.5;

/// Fastest a surface is shown turning, in radians per real second (one turn
/// in ~13 s).
///
/// One base step is ~2.5 hours, so at ordinary playback Earth turns ~36° a
/// step and a few times a second: drawn at its true rate it would strobe.
/// A body turns at its real rate whenever that is slower than this (slow
/// playback, or a slow rotator such as Venus) and at this rate otherwise, so
/// it always reads as a rotating world, never as a flicker.
const VISUAL_SPIN_MAX: f64 = 0.5;

/// The colour a star's light gives a lit surface: its colour with the peak
/// channel at 1, softened toward white because the eye adapts to the light
/// it sees by (a red dwarf's planet looks orange, not blood-red).
fn light_tint(c: [f32; 3]) -> [f32; 3] {
    let peak = c[0].max(c[1]).max(c[2]).max(1e-3);
    let n = [c[0] / peak, c[1] / peak, c[2] / peak];
    [0.35 + 0.65 * n[0], 0.35 + 0.65 * n[1], 0.35 + 0.65 * n[2]]
}

/// The step every surface turns by this frame (`SpinClock::begin_frame`).
#[derive(Clone, Copy, Debug)]
struct SpinStep {
    /// Simulation time since the last frame (0 while paused).
    dt_sim: f64,
    /// Real time since the last frame.
    dt_real: f64,
    frame: u64,
}

/// Rotation angles of the bodies on screen, carried between frames.
///
/// The angle is integrated rather than computed from `time · ω`: a body's
/// turn rate is capped at `VISUAL_SPIN_MAX` whenever the true rate would
/// strobe, and a rate that changes with playback speed would make an angle
/// computed from time jump. Entries unseen for a few seconds are dropped.
#[derive(Default)]
struct SpinClock {
    angle: std::collections::HashMap<u64, (f64, u64)>,
    /// Orbital angle of each ring's outer edge, by `ring_key`.
    orbit: std::collections::HashMap<u64, (f64, u64)>,
    last: Option<(Instant, f64)>,
    frame: u64,
    step: Option<SpinStep>,
}

impl SpinClock {
    fn begin_frame(&mut self, t_sim: f64) -> SpinStep {
        let now = Instant::now();
        let (dt_real, dt_sim) = match self.last {
            Some((at, t0)) => (
                now.duration_since(at).as_secs_f64().min(0.25),
                // A rewind (replay, a loaded world) turns nothing.
                (t_sim - t0).max(0.0),
            ),
            None => (0.0, 0.0),
        };
        self.last = Some((now, t_sim));
        self.frame += 1;
        let step = SpinStep {
            dt_sim,
            dt_real,
            frame: self.frame,
        };
        self.step = Some(step);
        step
    }

    fn end_frame(&mut self) {
        if self.frame.is_multiple_of(120) {
            let f = self.frame;
            self.angle.retain(|_, (_, seen)| f - *seen < 600);
            self.orbit.retain(|_, (_, seen)| f - *seen < 600);
        }
    }

    /// The orbital angle of a ring's outer edge after this frame. The
    /// material orbits at `omega_out` there (rad per time unit) and
    /// `inner_ratio` = (r_out / r_in)^1.5 times faster at the inner edge;
    /// like a spin, the inner edge is held to `VISUAL_SPIN_MAX` of real time,
    /// so a ring orbiting many times per frame still visibly turns the right
    /// way instead of strobing.
    fn ring_turn(&mut self, key: u64, omega_out: f64, inner_ratio: f64) -> f64 {
        let Some(step) = self.step else {
            return 0.0;
        };
        let cap = VISUAL_SPIN_MAX * step.dt_real / inner_ratio.max(1.0);
        let turn = (omega_out * step.dt_sim).clamp(0.0, cap);
        let e = self.orbit.entry(key).or_insert((0.0, step.frame));
        if e.1 != step.frame {
            // The shader scales this by a non-integer per ringlet, so it
            // cannot wrap at 2π; wrapping at a large multiple keeps f32
            // precision (~0.002 rad) at the cost of a jump every few hours.
            e.0 = (e.0 + turn).rem_euclid(std::f64::consts::TAU * 4096.0);
            e.1 = step.frame;
        }
        e.0
    }

    /// The pole of body `i` and its body-fixed equatorial axis, turned by
    /// this frame's step.
    fn orient(&mut self, b: &Bodies, i: usize, step: SpinStep) -> ([f64; 3], [f64; 3]) {
        let spin = [b.spin_x[i], b.spin_y[i], b.spin[i]];
        let pole = spin_pole(b, i);
        // Turn rate about the pole: negative when the spin is retrograde to it.
        let period = physics::spin_period_s(b, i);
        let mut omega = if period.is_finite() && period > 0.0 {
            std::f64::consts::TAU * physics::time_unit_s() / period
        } else {
            0.0
        };
        if spin[0] * pole[0] + spin[1] * pole[1] + spin[2] * pole[2] < 0.0 {
            omega = -omega;
        }
        let cap = VISUAL_SPIN_MAX * step.dt_real;
        let turn = (omega * step.dt_sim).clamp(-cap, cap);
        let e = self.angle.entry(b.id[i]).or_insert((0.0, step.frame));
        if e.1 != step.frame {
            e.0 = (e.0 + turn).rem_euclid(std::f64::consts::TAU);
            e.1 = step.frame;
        }
        let theta = e.0;
        // A fixed equatorial reference, then turned by the angle.
        let (e1, e2) = plane_axes(pole);
        let (s, c) = theta.sin_cos();
        let axis = [
            c * e1[0] + s * e2[0],
            c * e1[1] + s * e2[1],
            c * e1[2] + s * e2[2],
        ];
        (pole, axis)
    }
}

/// The unit axis body `i` is drawn turning about: its stored pole, else its
/// spin direction, else +z.
fn spin_pole(b: &Bodies, i: usize) -> [f64; 3] {
    let unit = |v: [f64; 3]| {
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        (n > 0.0 && n.is_finite()).then(|| [v[0] / n, v[1] / n, v[2] / n])
    };
    b.pole[i]
        .and_then(unit)
        .or_else(|| unit([b.spin_x[i], b.spin_y[i], b.spin[i]]))
        .unwrap_or([0.0, 0.0, 1.0])
}

/// Two unit axes spanning the plane normal to the unit vector `n`, with
/// `e1 × e2 = n`: a fixed reference for azimuths about `n`.
fn plane_axes(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let r = if n[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let cross = |a: [f64; 3], c: [f64; 3]| {
        [
            a[1] * c[2] - a[2] * c[1],
            a[2] * c[0] - a[0] * c[2],
            a[0] * c[1] - a[1] * c[0],
        ]
    };
    let e = cross(n, r);
    let len = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt();
    let e1 = if len > 0.0 && len.is_finite() {
        [e[0] / len, e[1] / len, e[2] / len]
    } else {
        [1.0, 0.0, 0.0]
    };
    (e1, cross(n, e1))
}

/// All GPU resources for the scene. Buffers grow by `next_power_of_two()` and
/// are never shrunk.
pub struct Renderer {
    // Bodies.
    body_pipeline: wgpu::RenderPipeline,
    instance_buf: wgpu::Buffer,
    instance_capacity: u64,
    body_count: u32,
    instance_scratch: Vec<BodyInstance>,
    /// Reused per-frame scratch for the far-to-near sort: unsorted depths, the
    /// index permutation, the sorted instance buffer and the sorted depths.
    /// Without these, a frame allocated ~n-sized buffers and threw away the
    /// `instance_scratch` capacity on every sort.
    depth_scratch: Vec<f64>,
    order_scratch: Vec<usize>,
    by_depth_scratch: Vec<BodyInstance>,
    /// View-space depth of each instance in `instance_scratch`, descending
    /// (far to near). `body_split` uses it to slot the black-hole shadow into
    /// the painter's order.
    body_depth: Vec<f64>,
    /// How many body instances sit farther than the (single) black hole.
    /// Instances `0..body_split` draw before the hole, the rest after it.
    body_split: u32,
    // Per-frame light sources (x, y, luminosity in L☉) and per-body
    // luminosity. Kept between frames to avoid new allocations.
    light_scratch: Vec<(f64, f64, f64, f64)>,
    /// Colour of each light in `light_scratch`, normalised to a peak of 1.
    light_color_scratch: Vec<[f32; 3]>,
    lum_scratch: Vec<f64>,
    /// Rotation of each resolved body about its pole, by id: the angle and
    /// the frame it was last drawn in (`SpinClock`).
    spin: SpinClock,
    // Body colour computed once per frame (shared by bodies and glow).
    color_scratch: Vec<[f32; 3]>,

    // Orbit lines.
    orbit_pipeline: wgpu::RenderPipeline,
    orbit_buf: wgpu::Buffer,
    orbit_capacity: u64,
    orbit_vert_count: u32,

    // Habitable-zone shells: one billboard per star, additive and depthless.
    hz_pipeline: wgpu::RenderPipeline,
    hz_buf: wgpu::Buffer,
    hz_capacity: u64,
    hz_count: u32,
    hz_scratch: Vec<HzInstance>,

    // Ring annuli: far halves draw before the bodies, near halves after.
    ring_pipeline: wgpu::RenderPipeline,
    ring_buf: wgpu::Buffer,
    ring_capacity: u64,
    ring_count: u32,
    /// Instances `0..ring_far_count` are far halves; the rest are near.
    ring_far_count: u32,
    ring_scratch: Vec<RingInstance>,

    // Trails (same vertex format, own buffer).
    trail_buf: wgpu::Buffer,
    trail_capacity: u64,
    trail_vert_count: u32,

    // Comet tails and comas. World-space vertices (like trails). Soft
    // triangles with additive blending, so overlaps add up like light.
    comet_pipeline: wgpu::RenderPipeline,
    comet_tail_buf: wgpu::Buffer,
    comet_tail_capacity: u64,
    comet_tail_vert_count: u32,

    glow_pipeline: wgpu::RenderPipeline,
    glow_buf: wgpu::Buffer,
    glow_capacity: u64,
    glow_count: u32,
    glow_scratch: Vec<GlowInstance>,

    // Cameras: relative (bodies, dust) and world (orbits, trails).
    camera_buf: wgpu::Buffer,
    camera_bg: wgpu::BindGroup,
    orbit_camera_buf: wgpu::Buffer,
    orbit_camera_bg: wgpu::BindGroup,

    // Dust grains.
    dust_pipeline: wgpu::RenderPipeline,
    dust_fields_buf: wgpu::Buffer,
    dust_fields_bg: wgpu::BindGroup,
    dust_buf: wgpu::Buffer,
    dust_capacity: u64,
    dust_count: u32,
    /// Points waiting for upload (filled under the lock).
    dust_scratch: Vec<DustVertex>,
    dust_upload_pending: bool,
    /// Slot -> index into `Bodies::dust_fields`, as of the last rebuild.
    dust_slots: Vec<usize>,
    /// (field index, version) of every field in the last rebuild.
    dust_sig: Vec<(usize, u64)>,
    dust_prev_field_count: usize,
    dust_last_upload: Instant,
    /// Camera-relative centre per slot, uploaded every frame.
    dust_centres: Vec<[f32; 4]>,

    // Black holes (event horizon + accretion disk).
    blackhole_pipeline: wgpu::RenderPipeline,
    blackhole_buf: wgpu::Buffer,
    blackhole_capacity: u64,
    blackhole_count: u32,
    blackhole_scratch: Vec<BlackHoleInstance>,
}

/// MSAA sample count used by every pipeline (must match the render target).
const MSAA_SAMPLES: u32 = 4;
const INITIAL_DUST_GRAINS: u64 = 65_536;
const INITIAL_BODY_INSTANCES: u64 = 1024 * 16;
const INITIAL_ORBIT_BYTES: u64 = 1024 * 1024;
const INITIAL_TRAIL_BYTES: u64 = 1024 * 16;
const INITIAL_COMET_TAIL_BYTES: u64 = 1024 * 16;
const INITIAL_GLOW_INSTANCES: u64 = 256;
const INITIAL_HZ_INSTANCES: u64 = 64;
const INITIAL_RING_INSTANCES: u64 = 64;
const INITIAL_BLACKHOLE_INSTANCES: u64 = 64;

/// What every pipeline constructor needs.
struct PipelineContext<'a> {
    device: &'a wgpu::Device,
    camera_layout: &'a wgpu::BindGroupLayout,
    shader: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    msaa: wgpu::MultisampleState,
    format: wgpu::TextureFormat,
}

/// Standard alpha blending.
fn blend_target(format: wgpu::TextureFormat) -> Option<wgpu::ColorTargetState> {
    Some(wgpu::ColorTargetState {
        format,
        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
        write_mask: wgpu::ColorWrites::ALL,
    })
}

// Additive: colour = src.rgb * src.a + dst, so overlapping grains
// brighten. Destination alpha is left alone.
fn additive_blend() -> wgpu::BlendState {
    wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::SrcAlpha,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
    }
}

/// The two camera uniform buffers and the bind group layout / groups that
/// every pipeline shares (group 0).
struct CameraResources {
    camera_buf: wgpu::Buffer,
    orbit_camera_buf: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    camera_bg: wgpu::BindGroup,
    orbit_camera_bg: wgpu::BindGroup,
}

fn create_camera_resources(device: &wgpu::Device) -> CameraResources {
    // ---- Camera bind group layout (group 0, shared by all pipelines) ----
    let cam_size = std::mem::size_of::<CameraUniform>() as u64;
    let mk_cam_buf = |label| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: cam_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };
    let camera_buf = mk_cam_buf("camera");
    let orbit_camera_buf = mk_cam_buf("orbit-camera");
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("camera-layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let mk_bg = |label, buf: &wgpu::Buffer| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buf.as_entire_binding(),
            }],
        })
    };
    let camera_bg = mk_bg("camera-bg", &camera_buf);
    let orbit_camera_bg = mk_bg("orbit-camera-bg", &orbit_camera_buf);
    CameraResources {
        camera_buf,
        orbit_camera_buf,
        layout,
        camera_bg,
        orbit_camera_bg,
    }
}

/// Instanced body discs.
fn create_body_pipeline(ctx: &PipelineContext) -> wgpu::RenderPipeline {
    let device = ctx.device;
    let shader = &ctx.shader;
    let pipeline_layout = &ctx.layout;
    let msaa_state = ctx.msaa;
    let format = ctx.format;
    // ---- Body pipeline ----
    let body_instance_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<BodyInstance>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: BODY_ATTRIBUTES,
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("body-pipeline"),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(body_instance_layout)],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            targets: &[blend_target(format)],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: msaa_state,
        multiview_mask: None,
        cache: None,
    })
}

/// Vertex layout shared by the orbit, trail and comet-tail pipelines.
fn orbit_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<OrbitVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: ORBIT_ATTRIBUTES,
    }
}

/// Orbit and trail lines.
fn create_orbit_pipeline(ctx: &PipelineContext) -> wgpu::RenderPipeline {
    let device = ctx.device;
    let shader = &ctx.shader;
    let pipeline_layout = &ctx.layout;
    let msaa_state = ctx.msaa;
    let format = ctx.format;
    let orbit_layout = orbit_vertex_layout();

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("orbit-pipeline"),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_orbit"),
            buffers: &[Some(orbit_layout.clone())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_orbit"),
            targets: &[blend_target(format)],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::LineList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: msaa_state,
        multiview_mask: None,
        cache: None,
    })
}

/// Ring annuli: a screen-facing billboard whose fragment shader intersects the
/// view ray with the ring plane. Alpha blended; the far/near halves are split
/// on the CPU so the planet can sit between them without a depth buffer.
fn create_ring_pipeline(ctx: &PipelineContext) -> wgpu::RenderPipeline {
    let device = ctx.device;
    let shader = &ctx.shader;
    let pipeline_layout = &ctx.layout;
    let msaa_state = ctx.msaa;
    let format = ctx.format;
    let ring_instance_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<RingInstance>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: RING_ATTRIBUTES,
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ring-pipeline"),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_ring"),
            buffers: &[Some(ring_instance_layout)],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_ring"),
            targets: &[blend_target(format)],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: msaa_state,
        multiview_mask: None,
        cache: None,
    })
}

/// Dust grains: the pipeline plus the per-field centre buffer and its bind group.
fn create_dust_resources(
    ctx: &PipelineContext,
) -> (wgpu::RenderPipeline, wgpu::Buffer, wgpu::BindGroup) {
    let device = ctx.device;
    let shader = &ctx.shader;
    let msaa_state = ctx.msaa;
    let format = ctx.format;
    let camera_layout = ctx.camera_layout;
    // ---- Dust pipeline ----
    // Group 1: the per-field centres, one vec4 per field.
    let fields_size = (MAX_DUST_FIELDS * std::mem::size_of::<[f32; 4]>()) as u64;
    let dust_fields_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("dust-fields"),
        size: fields_size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let dust_fields_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("dust-fields-layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let dust_fields_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dust-fields-bg"),
        layout: &dust_fields_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: dust_fields_buf.as_entire_binding(),
        }],
    });
    let dust_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("dust-pipeline-layout"),
        bind_group_layouts: &[Some(camera_layout), Some(&dust_fields_layout)],
        immediate_size: 0,
    });
    let dust_vertex_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<DustVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: DUST_ATTRIBUTES,
    };
    let additive = additive_blend();
    let dust_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("dust-pipeline"),
        layout: Some(&dust_pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_dust"),
            buffers: &[Some(dust_vertex_layout)],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_dust"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(additive),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: msaa_state,
        multiview_mask: None,
        cache: None,
    });
    (dust_pipeline, dust_fields_buf, dust_fields_bg)
}

/// Vertex layout of the comet-tail ribbons.
fn comet_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<CometVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: COMET_ATTRIBUTES,
    }
}

/// Comet tails (feathered ribbons, additive triangles).
fn create_comet_pipeline(ctx: &PipelineContext) -> wgpu::RenderPipeline {
    let device = ctx.device;
    let shader = &ctx.shader;
    let pipeline_layout = &ctx.layout;
    let msaa_state = ctx.msaa;
    let format = ctx.format;
    let additive = additive_blend();
    // ---- Comet pipeline: own vertex layout, triangles, additive ----

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("comet-pipeline"),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_comet"),
            buffers: &[Some(comet_vertex_layout())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_comet"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(additive),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: msaa_state,
        multiview_mask: None,
        cache: None,
    })
}

/// Soft additive halos behind luminous bodies.
fn create_glow_pipeline(ctx: &PipelineContext) -> wgpu::RenderPipeline {
    let device = ctx.device;
    let shader = &ctx.shader;
    let pipeline_layout = &ctx.layout;
    let msaa_state = ctx.msaa;
    let format = ctx.format;
    let additive = additive_blend();
    // ---- Glow pipeline: additive soft quads behind bodies ----
    let glow_instance_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<GlowInstance>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: GLOW_ATTRIBUTES,
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("glow-pipeline"),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_glow"),
            buffers: &[Some(glow_instance_layout)],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_glow"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(additive),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: msaa_state,
        multiview_mask: None,
        cache: None,
    })
}

/// Habitable-zone shells: one additive billboard per star.
fn create_hz_pipeline(ctx: &PipelineContext) -> wgpu::RenderPipeline {
    let device = ctx.device;
    let shader = &ctx.shader;
    let pipeline_layout = &ctx.layout;
    let msaa_state = ctx.msaa;
    let format = ctx.format;
    let hz_instance_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<HzInstance>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: HZ_ATTRIBUTES,
    };
    let additive = additive_blend();

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("hz-pipeline"),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_hz"),
            buffers: &[Some(hz_instance_layout)],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_hz"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(additive),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: msaa_state,
        multiview_mask: None,
        cache: None,
    })
}

/// Black-hole discs.
fn create_blackhole_pipeline(ctx: &PipelineContext) -> wgpu::RenderPipeline {
    let device = ctx.device;
    let shader = &ctx.shader;
    let pipeline_layout = &ctx.layout;
    let msaa_state = ctx.msaa;
    let format = ctx.format;
    let blackhole_instance_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<BlackHoleInstance>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: BLACKHOLE_ATTRIBUTES,
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("blackhole-pipeline"),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_blackhole"),
            buffers: &[Some(blackhole_instance_layout)],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_blackhole"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: msaa_state,
        multiview_mask: None,
        cache: None,
    })
}

/// An empty, growable vertex buffer of `size` bytes.
fn create_vertex_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Where body `i` is drawn: the presentation overlay when it is active, its
/// live position otherwise.
///
/// Every body goes through here, and the camera is put exactly on the followed
/// body's result, so nothing on screen is positioned from a different source
/// than the thing next to it. (Drawing the followed body at the *camera* used
/// to leave it glued to a lagging frame while everything else moved past it —
/// at 1 AU the lag was over a thousand planet radii.)
fn position_of(b: &Bodies, i: usize, positions: Option<&RenderPositions<'_>>) -> (f64, f64, f64) {
    match positions {
        Some(p) => {
            let v = p.get(i);
            (v[0], v[1], v[2])
        }
        None => (b.x[i], b.y[i], b.z[i]),
    }
}

/// Painter's order: far instances first, writing the permuted instances and
/// their depths into the caller's scratch. `depth` is indexed like `instances`.
fn sort_far_to_near(
    instances: &mut Vec<BodyInstance>,
    depth: &[f64],
    order: &mut Vec<usize>,
    sorted: &mut Vec<BodyInstance>,
    sorted_depth: &mut Vec<f64>,
) {
    order.clear();
    order.extend(0..instances.len());
    order.sort_by(|&a, &c| depth[c].total_cmp(&depth[a]));
    sorted.clear();
    sorted.extend(order.iter().map(|&k| instances[k]));
    std::mem::swap(instances, sorted);
    sorted_depth.clear();
    sorted_depth.extend(order.iter().map(|&k| depth[k]));
}

impl Renderer {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let cameras = create_camera_resources(device);
        let ctx = PipelineContext {
            device,
            camera_layout: &cameras.layout,
            shader: device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("nbody-shader"),
                source: wgpu::ShaderSource::Wgsl(include_str!("render.wgsl").into()),
            }),
            layout: device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("pipeline-layout"),
                bind_group_layouts: &[Some(&cameras.layout)],
                immediate_size: 0,
            }),
            msaa: wgpu::MultisampleState {
                count: MSAA_SAMPLES,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            format,
        };
        let body_pipeline = create_body_pipeline(&ctx);
        let orbit_pipeline = create_orbit_pipeline(&ctx);
        let hz_pipeline = create_hz_pipeline(&ctx);
        let ring_pipeline = create_ring_pipeline(&ctx);
        let (dust_pipeline, dust_fields_buf, dust_fields_bg) = create_dust_resources(&ctx);
        let comet_pipeline = create_comet_pipeline(&ctx);
        let glow_pipeline = create_glow_pipeline(&ctx);
        let blackhole_pipeline = create_blackhole_pipeline(&ctx);
        let CameraResources {
            camera_buf,
            orbit_camera_buf,
            camera_bg,
            orbit_camera_bg,
            ..
        } = cameras;

        // Initial buffer sizes. Each grows on demand when a frame needs more.
        let dust_capacity = INITIAL_DUST_GRAINS * std::mem::size_of::<DustVertex>() as u64;
        let dust_buf = create_vertex_buffer(device, "dust", dust_capacity);
        let instance_capacity = INITIAL_BODY_INSTANCES;
        let instance_buf = create_vertex_buffer(
            device,
            "instance",
            instance_capacity * std::mem::size_of::<BodyInstance>() as u64,
        );
        let orbit_capacity = INITIAL_ORBIT_BYTES;
        let orbit_buf = create_vertex_buffer(device, "orbit", orbit_capacity);
        let hz_capacity = INITIAL_HZ_INSTANCES * std::mem::size_of::<HzInstance>() as u64;
        let hz_buf = create_vertex_buffer(device, "hz", hz_capacity);
        let ring_capacity = INITIAL_RING_INSTANCES * std::mem::size_of::<RingInstance>() as u64;
        let ring_buf = create_vertex_buffer(device, "ring", ring_capacity);
        let trail_capacity = INITIAL_TRAIL_BYTES;
        let trail_buf = create_vertex_buffer(device, "trail", trail_capacity);
        let comet_tail_capacity = INITIAL_COMET_TAIL_BYTES;
        let comet_tail_buf = create_vertex_buffer(device, "comet-tail", comet_tail_capacity);
        // Glow is one instance per luminous body, so a few hundred slots
        // is plenty at every realistic n.
        let glow_capacity: u64 =
            INITIAL_GLOW_INSTANCES * std::mem::size_of::<GlowInstance>() as u64;
        let glow_buf = create_vertex_buffer(device, "glow", glow_capacity);
        let blackhole_capacity: u64 =
            INITIAL_BLACKHOLE_INSTANCES * std::mem::size_of::<BlackHoleInstance>() as u64;
        let blackhole_buf = create_vertex_buffer(device, "blackhole", blackhole_capacity);

        Self {
            body_pipeline,
            instance_buf,
            instance_capacity,
            body_count: 0,
            instance_scratch: Vec::new(),
            depth_scratch: Vec::new(),
            order_scratch: Vec::new(),
            by_depth_scratch: Vec::new(),
            body_depth: Vec::new(),
            body_split: 0,
            light_scratch: Vec::new(),
            light_color_scratch: Vec::new(),
            spin: SpinClock::default(),
            lum_scratch: Vec::new(),
            color_scratch: Vec::new(),
            orbit_pipeline,
            orbit_buf,
            orbit_capacity,
            orbit_vert_count: 0,
            hz_pipeline,
            hz_buf,
            hz_capacity,
            hz_count: 0,
            hz_scratch: Vec::new(),
            ring_pipeline,
            ring_buf,
            ring_capacity,
            ring_count: 0,
            ring_far_count: 0,
            ring_scratch: Vec::new(),
            trail_buf,
            trail_capacity,
            trail_vert_count: 0,
            comet_pipeline,
            comet_tail_buf,
            comet_tail_capacity,
            comet_tail_vert_count: 0,
            glow_pipeline,
            glow_buf,
            glow_capacity,
            glow_count: 0,
            glow_scratch: Vec::new(),
            blackhole_pipeline,
            blackhole_buf,
            blackhole_capacity,
            blackhole_count: 0,
            blackhole_scratch: Vec::new(),
            camera_buf,
            camera_bg,
            orbit_camera_buf,
            orbit_camera_bg,
            dust_pipeline,
            dust_fields_buf,
            dust_fields_bg,
            dust_buf,
            dust_capacity,
            dust_count: 0,
            dust_scratch: Vec::new(),
            dust_upload_pending: false,
            dust_slots: Vec::new(),
            dust_sig: Vec::new(),
            dust_prev_field_count: 0,
            dust_last_upload: Instant::now(),
            dust_centres: vec![[1e12, 1e12, 0.0, 0.0]; MAX_DUST_FIELDS],
        }
    }

    /// Upload both camera uniforms: relative (pos = 0) for bodies, dust, glow,
    /// black holes and trails; world (pos = cam) for orbit lines.
    pub fn update_camera(&self, queue: &wgpu::Queue, view: &View3, viewport: [f32; 2]) {
        let r = view.rot();
        let row = |k: usize| [r[k][0] as f32, r[k][1] as f32, r[k][2] as f32, 0.0];
        let rel = CameraUniform {
            pos: [0.0; 3],
            zoom: view.zoom as f32,
            viewport,
            _pad1: [0.0; 2],
            rot: [row(0), row(1), row(2)],
        };
        let world = CameraUniform {
            pos: [view.cam[0] as f32, view.cam[1] as f32, view.cam[2] as f32],
            ..rel
        };
        queue.write_buffer(&self.camera_buf, 0, bytemuck::bytes_of(&rel));
        queue.write_buffer(&self.orbit_camera_buf, 0, bytemuck::bytes_of(&world));
    }

    pub fn build_instances(
        &mut self,
        b: &Bodies,
        view: &View3,
        vp: [f32; 2],
        positions: Option<&RenderPositions<'_>>,
    ) {
        let zoom = view.zoom as f32;
        self.collect_light_sources(b, positions);
        self.build_body_instances(b, view, positions);
        self.build_hz_instances(b, view, positions);
        self.build_ring_instances(b, view, positions);
        self.build_glow_instances(b, view, zoom, positions);
        self.build_black_hole_instances(b, view, zoom, positions);
        self.update_dust(b, view, vp, positions);
    }

    /// One pass computes each luminous body's luminosity (used for the glow
    /// strength) and lists the bodies that light planets.
    fn collect_light_sources(&mut self, b: &Bodies, positions: Option<&RenderPositions<'_>>) {
        let n = b.len();
        self.lum_scratch.clear();
        self.lum_scratch.resize(n, 0.0);
        self.light_scratch.clear();
        self.light_color_scratch.clear();
        self.color_scratch.clear();
        self.color_scratch.resize(n, [0.0; 3]);
        for i in 0..n {
            if !matches!(
                b.kind[i],
                BodyKind::Star
                    | BodyKind::BrownDwarf
                    | BodyKind::WhiteDwarf
                    | BodyKind::NeutronStar
            ) {
                continue;
            }
            let l = physics::luminosity_of(b, i);
            if !(l.is_finite() && l > 0.0) {
                continue;
            }
            self.lum_scratch[i] = l;
            let (lx, ly, lz) = position_of(b, i, positions);
            self.light_scratch.push((lx, ly, lz, l));
            self.light_color_scratch.push(light_tint(base_color(b, i)));
        }
    }

    /// Unit direction from `at` to the light source that gives it the most
    /// flux (luminosity / distance²), and that light's tint.
    fn brightest_light(
        lights: &[(f64, f64, f64, f64)],
        tints: &[[f32; 3]],
        at: [f64; 3],
    ) -> Option<([f64; 3], [f32; 3])> {
        let mut best: Option<(f64, [f64; 3], [f32; 3])> = None;
        for (k, &(lx, ly, lz, l)) in lights.iter().enumerate() {
            let (dx, dy, dz) = (lx - at[0], ly - at[1], lz - at[2]);
            let d2 = dx * dx + dy * dy + dz * dz;
            if !(d2 > 0.0) {
                continue;
            }
            let flux = l / d2;
            if best.is_none_or(|(f, _, _)| flux > f) {
                let d = d2.sqrt();
                best = Some((flux, [dx / d, dy / d, dz / d], tints[k]));
            }
        }
        best.map(|(_, d, c)| (d, c))
    }

    /// Body discs, lit by the brightest star and sorted far to near.
    fn build_body_instances(
        &mut self,
        b: &Bodies,
        view: &View3,
        positions: Option<&RenderPositions<'_>>,
    ) {
        let zoom = view.zoom as f32;
        let cam = view.cam;
        let n = b.len();
        // Shading a planet costs one loop over the light sources. In a
        // dense cluster that would be too slow, so planets stay flat there.
        let shade_planets = self.light_scratch.len() as u64 * n as u64 <= 4_000_000;
        let t_sim = positions.map(|p| p.time()).unwrap_or(b.time);
        let spin_step = self.spin.begin_frame(t_sim);

        self.instance_scratch.clear();
        if self.instance_scratch.capacity() < n {
            self.instance_scratch
                .reserve(n - self.instance_scratch.capacity());
        }
        // View-space depth of each instance, for far-to-near drawing. Reused
        // between frames; the old `Vec::with_capacity(n)` allocated one buffer
        // per frame and the sorted permute reallocated `instance_scratch`.
        let depth = &mut self.depth_scratch;
        depth.clear();
        if depth.capacity() < n {
            depth.reserve(n - depth.capacity());
        }
        for i in 0..n {
            if b.kind[i] == BodyKind::BlackHole {
                continue; // Handled by the dedicated pipeline
            }
            let (bx, by, bz) = position_of(b, i, positions);
            let look = crate::surface::surface_look(b, i);
            let color = if matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet) {
                planet_color(b, i, &look)
            } else {
                base_color(b, i)
            };
            self.color_scratch[i] = color;
            depth.push(view.project([bx, by, bz])[2]);
            let r_draw = positions.map(|p| p.radius(i)).unwrap_or(b.r[i]);
            let mut inst = BodyInstance::new(
                b.kind[i],
                b.origin[i],
                color,
                bx - cam[0],
                by - cam[1],
                bz - cam[2],
                r_draw,
                zoom,
            );
            // Only a body big enough to show its surface needs it turned;
            // everything else is a dot and keeps the flat defaults.
            if look.surface != crate::surface::Surface::Flat && r_draw * view.zoom >= SURFACE_MIN_PX
            {
                let (pole, axis) = self.spin.orient(b, i, spin_step);
                let seed = crate::surface::seed_of(b.id[i]);
                inst = inst.with_surface(&look, seed, pole, axis);
            }
            // A planet is lit from the side of the star that gives it the
            // most light (luminosity / distance²).
            if shade_planets && matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet) {
                let (dir, tint) = Self::brightest_light(
                    &self.light_scratch,
                    &self.light_color_scratch,
                    [bx, by, bz],
                )
                .unwrap_or(([f64::NAN; 3], [1.0; 3]));
                inst = inst.with_light(dir).with_light_color(tint);
            }
            self.instance_scratch.push(inst);
        }
        // Painter's order: far bodies first. A stable sort leaves a top-down
        // (all depths equal) scene in its old index order. The sorted depths
        // are kept so a black hole can be slotted into the same order.
        if !view.is_top_down() || depth.iter().any(|&d| d != 0.0) {
            sort_far_to_near(
                &mut self.instance_scratch,
                depth,
                &mut self.order_scratch,
                &mut self.by_depth_scratch,
                &mut self.body_depth,
            );
        } else {
            std::mem::swap(&mut self.body_depth, depth);
        }
        self.body_count = self.instance_scratch.len() as u32;
        self.spin.end_frame();
    }

    /// One habitable-zone billboard per live star.
    ///
    /// The shell is a sphere in world space; the shader's fragment stage sees
    /// the view ray through it, so the billboard only needs to cover the
    /// sphere's screen-space disc. Centres are pre-subtracted from the camera
    /// in f64, like every other relative-camera primitive.
    fn build_hz_instances(
        &mut self,
        b: &Bodies,
        view: &View3,
        positions: Option<&RenderPositions<'_>>,
    ) {
        self.hz_scratch.clear();
        if !physics::hz_shell() {
            self.hz_count = 0;
            return;
        }
        let zoom = view.zoom;
        let cam = view.cam;
        let au = physics::au_in_gm();
        for i in 0..b.len() {
            if b.dead[i] || b.kind[i] != BodyKind::Star {
                continue;
            }
            let (r0_au, r1_au) = physics::habitable_zone_of(b, i);
            if !(r0_au.is_finite() && r1_au.is_finite()) || r1_au <= r0_au {
                continue;
            }
            let (r0, r1) = (r0_au * au, r1_au * au);
            if !(r1 * zoom >= 3.0) {
                continue;
            }
            let (bx, by, bz) = position_of(b, i, positions);
            self.hz_scratch.push(HzInstance {
                center: [
                    (bx - cam[0]) as f32,
                    (by - cam[1]) as f32,
                    (bz - cam[2]) as f32,
                ],
                r_outer: r1 as f32,
                r_inner: r0 as f32,
                strength: HZ_STRENGTH,
                color: HZ_COLOR,
            });
        }
        self.hz_count = self.hz_scratch.len() as u32;
    }

    /// Ring annuli, split into far and near halves. The far halves are stored
    /// first so the caller can draw `0..ring_far_count` before the bodies and
    /// the rest after them without a depth buffer.
    fn build_ring_instances(
        &mut self,
        b: &Bodies,
        view: &View3,
        positions: Option<&RenderPositions<'_>>,
    ) {
        self.ring_scratch.clear();
        self.ring_far_count = 0;
        let zoom = view.zoom;
        let cam = view.cam;
        for (k, r) in b.rings.iter().enumerate() {
            let p = r.primary;
            if p >= b.len() || b.dead[p] || !(r.r_out > 0.0) || !(r.r_in >= 0.0) {
                continue;
            }
            if r.r_out * zoom < 3.0 {
                continue; // too small to be worth a quad
            }
            let (bx, by, bz) = position_of(b, p, positions);
            let light =
                Self::brightest_light(&self.light_scratch, &self.light_color_scratch, [bx, by, bz]);
            let r_planet = positions.map(|q| q.radius(p)).unwrap_or(b.r[p]);
            // Keplerian rate at the outer edge, in radians per time unit.
            let omega_out = (physics::G * b.m[p].max(0.0) / r.r_out.powi(3)).sqrt();
            let inner_ratio = if r.r_in > 0.0 {
                (r.r_out / r.r_in).powf(1.5)
            } else {
                1.0
            };
            let key = b.id[p] ^ (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let turn = self.spin.ring_turn(key, omega_out, inner_ratio);
            let (au, av) = plane_axes(r.normal);
            let f3 = |v: [f64; 3]| v.map(|c| c as f32);
            let inst = RingInstance {
                center: [
                    (bx - cam[0]) as f32,
                    (by - cam[1]) as f32,
                    (bz - cam[2]) as f32,
                ],
                r_in: r.r_in as f32,
                r_out: r.r_out as f32,
                opacity: r.opacity,
                near: 0.0,
                normal: [r.normal[0] as f32, r.normal[1] as f32, r.normal[2] as f32],
                color: r.color,
                light: light.map_or([0.0; 3], |(d, _)| d.map(|c| c as f32)),
                extra: [
                    r_planet as f32,
                    crate::surface::seed_of(b.id[p]),
                    0.0,
                    if light.is_some() { 1.0 } else { 0.0 },
                ],
                axis_u: f3(au),
                turn: turn as f32,
                axis_v: f3(av),
                _pad: 0.0,
            };
            // Far halves first; the near halves are appended below, so the
            // caller can draw `0..ring_far_count` before the bodies and the
            // rest after them without a depth buffer. Reusing the vector
            // keeps this allocation-free in the steady state.
            self.ring_scratch.push(inst);
        }
        // Generated (unnamed) giants the simulation gave no ring get the faint (or,
        // when cold, occasionally bright) ring a real giant has
        // (`surface::natural_ring`). Presentation only: no body, no save.
        for p in 0..b.len() {
            if b.dead[p] || b.origin[p] != BodyOrigin::Spawned || !(b.m[p] > 10.0) {
                continue;
            }
            let Some((k_in, k_out, opacity, color)) = crate::surface::natural_ring(b, p) else {
                continue;
            };
            let r_planet = positions.map(|q| q.radius(p)).unwrap_or(b.r[p]);
            let (r_in, r_out) = (k_in * b.r[p], k_out * b.r[p]);
            if r_out * zoom < 3.0 {
                continue;
            }
            let (bx, by, bz) = position_of(b, p, positions);
            let light =
                Self::brightest_light(&self.light_scratch, &self.light_color_scratch, [bx, by, bz]);
            let omega_out = (physics::G * b.m[p].max(0.0) / r_out.powi(3)).sqrt();
            let key = b.id[p] ^ 0x5EED_0FA1_2A6E;
            let turn = self
                .spin
                .ring_turn(key, omega_out, (r_out / r_in).powf(1.5));
            let normal = spin_pole(b, p);
            let (au, av) = plane_axes(normal);
            let f3 = |v: [f64; 3]| v.map(|c| c as f32);
            self.ring_scratch.push(RingInstance {
                center: [
                    (bx - cam[0]) as f32,
                    (by - cam[1]) as f32,
                    (bz - cam[2]) as f32,
                ],
                r_in: r_in as f32,
                r_out: r_out as f32,
                opacity,
                near: 0.0,
                normal: f3(normal),
                color,
                light: light.map_or([0.0; 3], |(d, _)| d.map(|c| c as f32)),
                extra: [
                    r_planet as f32,
                    crate::surface::seed_of(b.id[p]),
                    0.0,
                    if light.is_some() { 1.0 } else { 0.0 },
                ],
                axis_u: f3(au),
                turn: turn as f32,
                axis_v: f3(av),
                _pad: 0.0,
            });
        }
        // The Roche-interior melt disk of a giant impact is an analytic
        // reservoir, not bodies: draw it as a glowing annulus from the
        // planet's surface to its current outer edge, in the colour of its
        // ~2000 K photosphere, more opaque while it holds more mass.
        if let Some((p, r_in, r_out, normal, mass)) = physics::inner_disk::render_geometry(b)
            && r_out * zoom >= 3.0
        {
            let (bx, by, bz) = position_of(b, p, positions);
            let lunar = (mass / 0.0123).max(0.0);
            let omega_out = (physics::G * b.m[p].max(0.0) / r_out.powi(3)).sqrt();
            let inner_ratio = if r_in > 0.0 {
                (r_out / r_in).powf(1.5)
            } else {
                1.0
            };
            let turn = self.spin.ring_turn(!b.id[p], omega_out, inner_ratio);
            let (au, av) = plane_axes(normal);
            self.ring_scratch.push(RingInstance {
                center: [
                    (bx - cam[0]) as f32,
                    (by - cam[1]) as f32,
                    (bz - cam[2]) as f32,
                ],
                r_in: r_in as f32,
                r_out: r_out as f32,
                opacity: (0.15 + 0.55 * lunar.sqrt()).min(0.8) as f32,
                near: 0.0,
                normal: [normal[0] as f32, normal[1] as f32, normal[2] as f32],
                color: blackbody_to_rgb(physics::inner_disk::INNER_DISK_T_PHOTOSPHERE),
                light: [0.0; 3],
                extra: [b.r[p] as f32, 0.0, 1.0, 0.0],
                axis_u: au.map(|c| c as f32),
                turn: turn as f32,
                axis_v: av.map(|c| c as f32),
                _pad: 0.0,
            });
        }
        let far_count = self.ring_scratch.len();
        for k in 0..far_count {
            let mut inst = self.ring_scratch[k];
            inst.near = 1.0;
            self.ring_scratch.push(inst);
        }
        self.ring_far_count = far_count as u32;
        self.ring_count = self.ring_scratch.len() as u32;
    }

    /// One halo per luminous body. Radius and intensity are per-kind: stars
    /// get a big soft halo, brown dwarfs a modest one, white dwarfs a tight
    /// cool halo, neutron stars a pinprick of intense blue-white. Active
    /// comets get their coma from here. Black holes are skipped (they would
    /// read as a spurious emission ring).
    fn build_glow_instances(
        &mut self,
        b: &Bodies,
        view: &View3,
        zoom: f32,
        positions: Option<&RenderPositions<'_>>,
    ) {
        let cam = view.cam;
        let n = b.len();
        self.glow_scratch.clear();
        for i in 0..n {
            // A comet gets a coma rather than a blackbody halo: the gas cloud
            // around the nucleus, which is what makes a comet visible at all
            // once its tail is too short to draw (see `build_comet_tails`).
            // It is far larger than the (sub-pixel) nucleus and brightens with
            // the production rate.
            if b.origin[i].has_coma()
                && matches!(b.kind[i], BodyKind::Planet | BodyKind::DwarfPlanet)
            {
                let act = comet_activity(b, i);
                if act < 0.02 {
                    continue;
                }
                let (cx, cy, cz) = position_of(b, i, positions);
                let coma_px = 1.5 + 5.0 * act.sqrt();
                self.glow_scratch.push(GlowInstance {
                    pos: [
                        (cx - cam[0]) as f32,
                        (cy - cam[1]) as f32,
                        (cz - cam[2]) as f32,
                    ],
                    radius: (coma_px / zoom.max(1e-6) as f64) as f32,
                    intensity: (0.20 + 0.45 * act.sqrt()) as f32,
                    color: self.color_scratch[i],
                    _pad: 0.0,
                });
                continue;
            }
            // Stars, brown dwarfs and white dwarfs glow in proportion to their
            // luminosity. A neutron star keeps a fixed pinprick: most of its
            // light is X-rays.
            let (halo_mult, base_intensity, uses_lum) = match b.kind[i] {
                BodyKind::Star => (3.0, 0.55, true),
                BodyKind::BrownDwarf => (2.5, 0.30, true),
                BodyKind::WhiteDwarf => (2.0, 0.45, true),
                BodyKind::NeutronStar => (2.5, 0.90, false),
                _ => continue,
            };
            let lum_factor = if uses_lum {
                glow_luminosity_factor(self.lum_scratch[i])
            } else {
                1.0
            };
            let intensity = (base_intensity * lum_factor) as f32;
            let (bx, by, bz) = position_of(b, i, positions);
            // Halo radius in world units. The floor is 6 screen pixels for a
            // Sun-like body, smaller for a dim one and larger for a bright
            // one, so a luminous star at wide zoom has a bigger glare.
            let floor_px = 6.0 * lum_factor.sqrt();
            let r_world = (b.r[i] * halo_mult).max(floor_px / zoom.max(1e-6) as f64);
            let color = self.color_scratch[i];
            self.glow_scratch.push(GlowInstance {
                pos: [
                    (bx - cam[0]) as f32,
                    (by - cam[1]) as f32,
                    (bz - cam[2]) as f32,
                ],
                radius: r_world as f32,
                intensity,
                color,
                _pad: 0.0,
            });
        }
        self.glow_count = self.glow_scratch.len() as u32;
    }

    fn build_black_hole_instances(
        &mut self,
        b: &Bodies,
        view: &View3,
        zoom: f32,
        positions: Option<&RenderPositions<'_>>,
    ) {
        let cam = view.cam;
        let n = b.len();
        self.blackhole_scratch.clear();
        // View depth of the single hole, for `body_split`. `None` when there is
        // no hole, or more than one.
        let mut bh_depth: Option<f64> = None;
        for i in 0..n {
            if b.kind[i] != BodyKind::BlackHole {
                continue;
            }
            let (bx, by, bz) = position_of(b, i, positions);
            // `r` is the event horizon (Schwarzschild radius). The shader draws
            // the shadow at BH_SHADOW_IN_RS times this, and the disk beyond it.
            // The floor keeps the shadow at least 4 px in radius, so a hole
            // does not vanish at wide zoom.
            let r_world = b.r[i].max(4.0 / (BH_SHADOW_IN_RS * zoom.max(1e-6) as f64));
            // The gas settles into the plane of its own angular momentum, so
            // the disk belongs to this system and turns with the camera
            // instead of keeping one fixed pose in view space.
            let nrm = physics::disk_normal(b, i);
            self.blackhole_scratch.push(BlackHoleInstance {
                pos: [
                    (bx - cam[0]) as f32,
                    (by - cam[1]) as f32,
                    (bz - cam[2]) as f32,
                ],
                radius: r_world as f32,
                accretion: bh_disk_fill(physics::accretion_level(b, i)) as f32,
                normal: [nrm[0] as f32, nrm[1] as f32, nrm[2] as f32],
                t_peak: bh_peak_temp(b.m[i] / physics::M_SUN_ME) as f32,
                phase: (b.time * BH_PATTERN_RATE).rem_euclid(std::f64::consts::TAU) as f32,
            });
            bh_depth = Some(view.project([bx, by, bz])[2]);
        }
        self.blackhole_count = self.blackhole_scratch.len() as u32;

        // Painter's order covers the hole and the bodies together: bodies are
        // sorted far to near, so the shadow has to be painted after the bodies
        // behind it and before the bodies in front. With a single hole that
        // split is exact; with several, every body is painted first and the
        // holes go on top (a hole in front of a hole is a rare enough
        // configuration not to justify sorting quads against each other).
        self.body_split = self.body_count;
        if self.blackhole_count == 1
            && self.body_depth.len() == self.body_count as usize
            && let Some(d) = bh_depth
        {
            // `body_depth` is descending, so "farther than the hole" is a
            // prefix of the instance buffer.
            self.body_split = self.body_depth.partition_point(|&dd| dd > d) as u32;
        }
    }

    /// Choose which dust fields are visible, rebuild their point list when the
    /// set (or, throttled, the grains) changed, and refresh the field centres.
    fn update_dust(
        &mut self,
        b: &Bodies,
        view: &View3,
        vp: [f32; 2],
        positions: Option<&RenderPositions<'_>>,
    ) {
        let zoom = view.zoom as f32;
        let cam = view.cam;
        let n = b.len();
        // Visible fields: big enough on screen and overlapping the view.
        let z = zoom.max(1e-6) as f64;
        let (hw, hh) = (0.5 * vp[0] as f64 / z, 0.5 * vp[1] as f64 / z);
        let mut visible: Vec<usize> = Vec::new();
        for (i, f) in b.dust_fields.iter().enumerate() {
            if visible.len() >= MAX_DUST_FIELDS {
                break;
            }
            if f.primary >= n || f.grains.is_empty() {
                continue;
            }
            let (cx, cy, cz) = position_of(b, f.primary, positions);
            let c = view.project([cx, cy, cz]);
            let (dx, dy) = (c[0], c[1]);
            let ext = f.extent_gm;
            if ext * z >= DUST_MIN_PX && dx.abs() - ext < hw && dy.abs() - ext < hh {
                visible.push(i);
            }
        }
        let sig: Vec<(usize, u64)> = visible
            .iter()
            .map(|&i| (i, b.dust_fields[i].version))
            .collect();
        // The same set means the same slots with grains that only moved on. A new
        // system, or a loaded save, gives its fields a version far from the old one,
        // and must replace the old grains at once, not after the upload throttle.
        let same_set = sig.len() == self.dust_sig.len()
            && sig
                .iter()
                .zip(&self.dust_sig)
                .all(|(a, c)| a.0 == c.0 && a.1.wrapping_sub(c.1) < DUST_NEW_FIELD_VERSION_STEP)
            && b.dust_fields.len() == self.dust_prev_field_count;
        let changed = sig != self.dust_sig || b.dust_fields.len() != self.dust_prev_field_count;
        // A different set of fields rebuilds at once; plain grain motion is
        // throttled to DUST_UPLOAD_MIN.
        if changed && (!same_set || self.dust_last_upload.elapsed() >= DUST_UPLOAD_MIN) {
            let total: usize = visible.iter().map(|&i| b.dust_fields[i].grains.len()).sum();
            let stride = total.div_ceil(MAX_DUST_POINTS).max(1);
            self.dust_scratch.clear();
            self.dust_scratch.reserve(total / stride + 1);
            for (slot, &i) in visible.iter().enumerate() {
                let f = &b.dust_fields[i];
                let (px, py, pz) = (b.x[f.primary], b.y[f.primary], b.z[f.primary]);
                self.dust_scratch
                    .extend(f.grains.iter().step_by(stride).map(|g| DustVertex {
                        pos: [(g.x - px) as f32, (g.y - py) as f32, (g.z - pz) as f32],
                        weight: g.mass as f32,
                        field: slot as u32,
                    }));
            }
            self.dust_slots = visible;
            self.dust_sig = sig;
            self.dust_prev_field_count = b.dust_fields.len();
            self.dust_last_upload = Instant::now();
            self.dust_upload_pending = true;
        }
        // Centres follow the primaries every frame (cheap, one small uniform).
        for c in self.dust_centres.iter_mut() {
            *c = [1e12, 1e12, 0.0, 0.0];
        }
        for (slot, &i) in self.dust_slots.iter().enumerate() {
            if let Some(f) = b.dust_fields.get(i)
                && f.primary < n
            {
                // The primary's *drawn* position: anchoring the field to the
                // live column leaves it a whole step away from its planet at
                // slow playback.
                let (px, py, pz) = position_of(b, f.primary, positions);
                self.dust_centres[slot] = [
                    (px - cam[0]) as f32,
                    (py - cam[1]) as f32,
                    (pz - cam[2]) as f32,
                    0.0,
                ];
            }
        }
    }

    /// Upload the scratch buffers to the GPU. Does not read `Bodies`.
    pub fn upload_instances(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        // ---- Bodies ----
        let n = self.body_count as u64;
        if n > self.instance_capacity {
            self.instance_capacity = n.next_power_of_two();
            self.instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instance"),
                size: self.instance_capacity * std::mem::size_of::<BodyInstance>() as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if n > 0 {
            queue.write_buffer(
                &self.instance_buf,
                0,
                bytemuck::cast_slice(&self.instance_scratch),
            );
        }

        // ---- Habitable-zone shells ----
        let nh = self.hz_count as u64;
        if nh > 0 {
            let byte_len = nh * std::mem::size_of::<HzInstance>() as u64;
            if byte_len > self.hz_capacity {
                self.hz_capacity = byte_len.next_power_of_two();
                self.hz_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("hz"),
                    size: self.hz_capacity,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            queue.write_buffer(&self.hz_buf, 0, bytemuck::cast_slice(&self.hz_scratch));
        }

        // ---- Rings ----
        let nr = self.ring_count as u64;
        if nr > 0 {
            let byte_len = nr * std::mem::size_of::<RingInstance>() as u64;
            if byte_len > self.ring_capacity {
                self.ring_capacity = byte_len.next_power_of_two();
                self.ring_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ring"),
                    size: self.ring_capacity,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            queue.write_buffer(&self.ring_buf, 0, bytemuck::cast_slice(&self.ring_scratch));
        }

        // ---- Glow ----
        let ng = self.glow_count as u64;
        if ng > 0 {
            let byte_len = ng * std::mem::size_of::<GlowInstance>() as u64;
            if byte_len > self.glow_capacity {
                self.glow_capacity = byte_len.next_power_of_two();
                self.glow_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("glow"),
                    size: self.glow_capacity,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            queue.write_buffer(&self.glow_buf, 0, bytemuck::cast_slice(&self.glow_scratch));
        }

        // ---- Black Holes ----
        let nb = self.blackhole_count as u64;
        if nb > 0 {
            let byte_len = nb * std::mem::size_of::<BlackHoleInstance>() as u64;
            if byte_len > self.blackhole_capacity {
                self.blackhole_capacity = byte_len.next_power_of_two();
                self.blackhole_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("blackhole"),
                    size: self.blackhole_capacity,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            queue.write_buffer(
                &self.blackhole_buf,
                0,
                bytemuck::cast_slice(&self.blackhole_scratch),
            );
        }

        // ---- Dust ----
        if self.dust_upload_pending {
            self.dust_upload_pending = false;
            let nd = self.dust_scratch.len() as u64;
            self.dust_count = nd as u32;
            if nd > 0 {
                let bytes = nd * std::mem::size_of::<DustVertex>() as u64;
                if bytes > self.dust_capacity {
                    self.dust_capacity = bytes.next_power_of_two();
                    self.dust_buf = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("dust"),
                        size: self.dust_capacity,
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                }
                queue.write_buffer(&self.dust_buf, 0, bytemuck::cast_slice(&self.dust_scratch));
            }
        }
        queue.write_buffer(
            &self.dust_fields_buf,
            0,
            bytemuck::cast_slice(&self.dust_centres),
        );
    }

    /// Upload a pre-built orbit-vertex buffer. Empty input clears the orbits.
    pub fn set_orbit_vertices(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        verts: &[OrbitVertex],
    ) {
        if verts.is_empty() {
            self.orbit_vert_count = 0;
            return;
        }
        let byte_len = std::mem::size_of_val(verts) as u64;
        if byte_len > self.orbit_capacity {
            self.orbit_capacity = byte_len.next_power_of_two();
            self.orbit_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("orbit"),
                size: self.orbit_capacity,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(&self.orbit_buf, 0, bytemuck::cast_slice(verts));
        self.orbit_vert_count = verts.len() as u32;
    }

    /// Upload a pre-built trail-vertex buffer (same pipeline as orbits, own
    /// buffer so the two update cadences do not interfere). Positions must be
    /// camera-relative: trails are drawn with the relative camera.
    pub fn set_trail_vertices(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        verts: &[OrbitVertex],
    ) {
        if verts.is_empty() {
            self.trail_vert_count = 0;
            return;
        }
        let byte_len = std::mem::size_of_val(verts) as u64;
        if byte_len > self.trail_capacity {
            self.trail_capacity = byte_len.next_power_of_two();
            self.trail_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("trail"),
                size: self.trail_capacity,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(&self.trail_buf, 0, bytemuck::cast_slice(verts));
        self.trail_vert_count = verts.len() as u32;
    }

    /// Upload comet tail vertices. World-space coordinates with their own
    /// vertex layout (`CometVertex`), additive like the dust and glow.
    pub fn set_comet_tail_vertices(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        verts: &[CometVertex],
    ) {
        if verts.is_empty() {
            self.comet_tail_vert_count = 0;
            return;
        }
        let byte_len = std::mem::size_of_val(verts) as u64;
        if byte_len > self.comet_tail_capacity {
            self.comet_tail_capacity = byte_len.next_power_of_two();
            self.comet_tail_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("comet-tail"),
                size: self.comet_tail_capacity,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(&self.comet_tail_buf, 0, bytemuck::cast_slice(verts));
        self.comet_tail_vert_count = verts.len() as u32;
    }
    /// Number of vertices in the trail buffer (`main.rs` uses it to detect
    /// "trails were just turned off").
    pub fn trail_count(&self) -> u32 {
        self.trail_vert_count
    }

    /// Draw a range of body instances (instanced quads, `draw(0..4, range)`).
    fn draw_bodies(&self, pass: &mut wgpu::RenderPass<'static>, range: std::ops::Range<u32>) {
        pass.set_pipeline(&self.body_pipeline);
        pass.set_bind_group(0, &self.camera_bg, &[]);
        pass.set_vertex_buffer(0, self.instance_buf.slice(..));
        pass.draw(0..4, range);
    }

    /// Draw a range of ring instances.
    fn draw_rings(&self, pass: &mut wgpu::RenderPass<'static>, range: std::ops::Range<u32>) {
        pass.set_pipeline(&self.ring_pipeline);
        pass.set_bind_group(0, &self.camera_bg, &[]);
        pass.set_vertex_buffer(0, self.ring_buf.slice(..));
        pass.draw(0..4, range);
    }

    /// Record the draw calls. Order, bottom to top: glow, dust, trails,
    /// comet tails, orbits, habitable-zone shells, the bodies behind a black
    /// hole, the hole, the bodies in front of it. `pass` is `'static`
    /// because the caller erased the encoder borrow with `forget_lifetime()`.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'static>) {
        // Glow first: halos read as background scatter, so bodies, trails
        // and bodies all draw on top of them. Additive blending means
        // order among glow-quads is irrelevant, but this placement keeps
        // trails and orbits crisp.
        if self.glow_count > 0 {
            pass.set_pipeline(&self.glow_pipeline);
            pass.set_bind_group(0, &self.camera_bg, &[]);
            pass.set_vertex_buffer(0, self.glow_buf.slice(..));
            pass.draw(0..4, 0..self.glow_count);
        }
        if self.dust_count > 0 {
            pass.set_pipeline(&self.dust_pipeline);
            pass.set_bind_group(0, &self.camera_bg, &[]);
            pass.set_bind_group(1, &self.dust_fields_bg, &[]);
            pass.set_vertex_buffer(0, self.dust_buf.slice(..));
            pass.draw(0..4, 0..self.dust_count);
        }
        if self.trail_vert_count > 0 {
            // Trail vertices are camera-relative (see `TrailState::build_vertices`).
            pass.set_pipeline(&self.orbit_pipeline);
            pass.set_bind_group(0, &self.camera_bg, &[]);
            pass.set_vertex_buffer(0, self.trail_buf.slice(..));
            pass.draw(0..self.trail_vert_count, 0..1);
        }
        if self.comet_tail_vert_count > 0 {
            pass.set_pipeline(&self.comet_pipeline);
            pass.set_bind_group(0, &self.orbit_camera_bg, &[]);
            pass.set_vertex_buffer(0, self.comet_tail_buf.slice(..));
            pass.draw(0..self.comet_tail_vert_count, 0..1);
        }
        if self.orbit_vert_count > 0 {
            pass.set_pipeline(&self.orbit_pipeline);
            pass.set_bind_group(0, &self.orbit_camera_bg, &[]);
            pass.set_vertex_buffer(0, self.orbit_buf.slice(..));
            pass.draw(0..self.orbit_vert_count, 0..1);
        }
        // Low-alpha additive shells sit over the orbit lines but under the
        // bodies: the star and planets stay crisp, which matters because this
        // renderer has no depth buffer to sort a second (front) hemisphere.
        if self.hz_count > 0 {
            pass.set_pipeline(&self.hz_pipeline);
            pass.set_bind_group(0, &self.camera_bg, &[]);
            pass.set_vertex_buffer(0, self.hz_buf.slice(..));
            pass.draw(0..4, 0..self.hz_count);
        }
        // Far halves of the ring annuli sit behind the planet; the near halves
        // are drawn after the body pass so the planet occludes them naturally.
        if self.ring_far_count > 0 {
            self.draw_rings(pass, 0..self.ring_far_count);
        }
        // Bodies farther than the hole, the shadow (which hides them), then the
        // bodies in front of it. Without the split either every body is
        // swallowed by the shadow or every body paints over it.
        let split = self.body_split.min(self.body_count);
        if split > 0 {
            self.draw_bodies(pass, 0..split);
        }
        if self.blackhole_count > 0 {
            pass.set_pipeline(&self.blackhole_pipeline);
            pass.set_bind_group(0, &self.camera_bg, &[]);
            pass.set_vertex_buffer(0, self.blackhole_buf.slice(..));
            pass.draw(0..4, 0..self.blackhole_count);
        }
        if split < self.body_count {
            self.draw_bodies(pass, split..self.body_count);
        }
        if self.ring_far_count < self.ring_count {
            self.draw_rings(pass, self.ring_far_count..self.ring_count);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    /// Bytes a vertex format occupies in the buffer.
    fn format_size(f: wgpu::VertexFormat) -> usize {
        match f {
            wgpu::VertexFormat::Float32 => 4,
            wgpu::VertexFormat::Float32x3 => 12,
            wgpu::VertexFormat::Float32x4 => 16,
            wgpu::VertexFormat::Unorm8x4 => 4,
            wgpu::VertexFormat::Uint32 => 4,
            other => panic!("layout test does not know {other:?}; teach it the size"),
        }
    }

    /// The WGSL type a format has to be declared as in the shader.
    fn wgsl_type(f: wgpu::VertexFormat) -> &'static str {
        match f {
            wgpu::VertexFormat::Float32 => "f32",
            wgpu::VertexFormat::Float32x3 => "vec3<f32>",
            wgpu::VertexFormat::Float32x4 => "vec4<f32>",
            wgpu::VertexFormat::Unorm8x4 => "vec4<f32>",
            wgpu::VertexFormat::Uint32 => "u32",
            other => panic!("layout test does not know {other:?}; teach it the type"),
        }
    }

    /// `(location, type)` of every `@location` member of a WGSL struct, in
    /// declaration order.
    fn wgsl_locations(shader: &str, name: &str) -> Vec<(u32, String)> {
        let open = format!("struct {name} {{");
        let start = shader
            .find(&open)
            .unwrap_or_else(|| panic!("render.wgsl has no `{open}`"));
        let body = &shader[start..];
        let end = body.find('}').expect("unterminated struct");
        let mut out = Vec::new();
        for line in body[..end].lines() {
            let Some(rest) = line.trim().strip_prefix("@location(") else {
                continue;
            };
            let (loc, rest) = rest.split_once(')').expect("malformed @location");
            let (_, ty) = rest.split_once(':').expect("malformed member");
            let ty = ty.split(',').next().unwrap_or("").trim().to_string();
            out.push((loc.parse().expect("location is not a number"), ty));
        }
        out
    }

    /// `render.wgsl` parses and validates. A shader error otherwise surfaces
    /// only when the app creates its pipelines, so nothing in the test suite
    /// or CI (which has no GPU) would notice a broken shader; naga is the
    /// front end wgpu itself runs, so this is the same check without a
    /// device.
    #[test]
    fn shader_parses_and_validates() {
        use wgpu::naga;
        let src = include_str!("render.wgsl");
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("render.wgsl: {}", e.emit_to_string(src)));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::default(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("render.wgsl: {}", e.emit_to_string(src)));
        // Every bind group layout here is `VERTEX`-only, which naga cannot
        // see: a fragment shader reading one passes validation and then
        // fails pipeline creation at startup. Pass the value as a varying.
        for (k, ep) in module.entry_points.iter().enumerate() {
            if ep.stage != naga::ShaderStage::Fragment {
                continue;
            }
            let uses = info.get_entry_point(k);
            for (h, var) in module.global_variables.iter() {
                if var.binding.is_some() {
                    assert!(
                        uses[h].is_empty(),
                        "fragment shader {} reads {:?}, which is bound for the vertex stage only",
                        ep.name,
                        var.name
                    );
                }
            }
        }
    }

    /// The Rust struct, its attribute table and the shader must agree.
    ///
    /// `wgpu` cannot be asked to validate this at test time (there is no
    /// adapter), and a mismatch does not fail loudly: the pipeline validates,
    /// the draw runs, and every attribute is read out of the wrong bytes — a
    /// colour taken from the wrong field, a body drawn at the wrong place, a
    /// dust field index reinterpreted from a float. The three descriptions
    /// live in three languages and are edited by hand, which is exactly when
    /// a test earns its keep.
    ///
    /// `offset_of!` catches a reordered or re-typed Rust field; the attribute
    /// table catches a wrong `offset:` literal, which no compiler sees; the
    /// WGSL scan catches a renumbered or re-typed `@location`.
    #[test]
    fn vertex_layouts_match_the_shader() {
        let shader = include_str!("render.wgsl");
        // (Rust struct, its attributes, its size, [(field offset, field size)]
        // in attribute order, the matching WGSL struct)
        let cases: &[(
            &str,
            &[wgpu::VertexAttribute],
            usize,
            &[(usize, usize)],
            &str,
        )] = &[
            (
                "BodyInstance",
                BODY_ATTRIBUTES,
                size_of::<BodyInstance>(),
                &[
                    (offset_of!(BodyInstance, pos), size_of::<[f32; 3]>()),
                    (offset_of!(BodyInstance, radius), size_of::<f32>()),
                    (offset_of!(BodyInstance, color), size_of::<[f32; 3]>()),
                    (offset_of!(BodyInstance, lit), size_of::<f32>()),
                    (offset_of!(BodyInstance, light), size_of::<[f32; 3]>()),
                    (offset_of!(BodyInstance, pole_seed), size_of::<[f32; 4]>()),
                    (offset_of!(BodyInstance, axis_kind), size_of::<[f32; 4]>()),
                    (
                        offset_of!(BodyInstance, albedo_emissive),
                        size_of::<[f32; 4]>(),
                    ),
                    (offset_of!(BodyInstance, atm), size_of::<[f32; 4]>()),
                    (offset_of!(BodyInstance, sun), size_of::<[f32; 4]>()),
                    (offset_of!(BodyInstance, params), size_of::<[f32; 4]>()),
                ],
                "Instance",
            ),
            (
                "OrbitVertex",
                ORBIT_ATTRIBUTES,
                size_of::<OrbitVertex>(),
                &[
                    (offset_of!(OrbitVertex, pos), size_of::<[f32; 3]>()),
                    (offset_of!(OrbitVertex, color), size_of::<[u8; 4]>()),
                ],
                "OrbitIn",
            ),
            (
                "CometVertex",
                COMET_ATTRIBUTES,
                size_of::<CometVertex>(),
                &[
                    (offset_of!(CometVertex, pos), size_of::<[f32; 3]>()),
                    (offset_of!(CometVertex, along), size_of::<f32>()),
                    (offset_of!(CometVertex, side), size_of::<f32>()),
                    (offset_of!(CometVertex, color), size_of::<[u8; 4]>()),
                ],
                "CometIn",
            ),
            (
                "DustVertex",
                DUST_ATTRIBUTES,
                size_of::<DustVertex>(),
                &[
                    (offset_of!(DustVertex, pos), size_of::<[f32; 3]>()),
                    (offset_of!(DustVertex, weight), size_of::<f32>()),
                    (offset_of!(DustVertex, field), size_of::<u32>()),
                ],
                "DustIn",
            ),
            (
                "GlowInstance",
                GLOW_ATTRIBUTES,
                size_of::<GlowInstance>(),
                &[
                    (offset_of!(GlowInstance, pos), size_of::<[f32; 3]>()),
                    (offset_of!(GlowInstance, radius), size_of::<f32>()),
                    (offset_of!(GlowInstance, intensity), size_of::<f32>()),
                    (offset_of!(GlowInstance, color), size_of::<[f32; 3]>()),
                ],
                "GlowIn",
            ),
            (
                "HzInstance",
                HZ_ATTRIBUTES,
                size_of::<HzInstance>(),
                &[
                    (offset_of!(HzInstance, center), size_of::<[f32; 3]>()),
                    (offset_of!(HzInstance, r_outer), size_of::<f32>()),
                    (offset_of!(HzInstance, r_inner), size_of::<f32>()),
                    (offset_of!(HzInstance, strength), size_of::<f32>()),
                    (offset_of!(HzInstance, color), size_of::<[f32; 3]>()),
                ],
                "HzIn",
            ),
            (
                "RingInstance",
                RING_ATTRIBUTES,
                size_of::<RingInstance>(),
                &[
                    (offset_of!(RingInstance, center), size_of::<[f32; 3]>()),
                    (offset_of!(RingInstance, r_in), size_of::<f32>()),
                    (offset_of!(RingInstance, r_out), size_of::<f32>()),
                    (offset_of!(RingInstance, opacity), size_of::<f32>()),
                    (offset_of!(RingInstance, near), size_of::<f32>()),
                    (offset_of!(RingInstance, normal), size_of::<[f32; 3]>()),
                    (offset_of!(RingInstance, color), size_of::<[f32; 3]>()),
                    (offset_of!(RingInstance, light), size_of::<[f32; 3]>()),
                    (offset_of!(RingInstance, extra), size_of::<[f32; 4]>()),
                    (offset_of!(RingInstance, axis_u), size_of::<[f32; 3]>()),
                    (offset_of!(RingInstance, turn), size_of::<f32>()),
                    (offset_of!(RingInstance, axis_v), size_of::<[f32; 3]>()),
                ],
                "RingIn",
            ),
            (
                "BlackHoleInstance",
                BLACKHOLE_ATTRIBUTES,
                size_of::<BlackHoleInstance>(),
                &[
                    (offset_of!(BlackHoleInstance, pos), size_of::<[f32; 3]>()),
                    (offset_of!(BlackHoleInstance, radius), size_of::<f32>()),
                    (offset_of!(BlackHoleInstance, accretion), size_of::<f32>()),
                    (offset_of!(BlackHoleInstance, normal), size_of::<[f32; 3]>()),
                    (offset_of!(BlackHoleInstance, t_peak), size_of::<f32>()),
                    (offset_of!(BlackHoleInstance, phase), size_of::<f32>()),
                ],
                "BlackHoleIn",
            ),
        ];

        for &(ty, attrs, stride, fields, wgsl) in cases {
            assert_eq!(attrs.len(), fields.len(), "{ty}: attribute count");
            let mut end = 0;
            for (i, attr) in attrs.iter().enumerate() {
                let (offset, size) = fields[i];
                assert_eq!(
                    attr.offset as usize, offset,
                    "{ty}: attribute {i} reads at {} but its field is at {offset}",
                    attr.offset
                );
                assert_eq!(
                    attr.shader_location as usize, i,
                    "{ty}: attribute {i} is bound to location {}",
                    attr.shader_location
                );
                assert_eq!(
                    format_size(attr.format),
                    size,
                    "{ty}: attribute {i} is {:?} ({} bytes) but its field is {size}",
                    attr.format,
                    format_size(attr.format)
                );
                end = offset + size;
            }
            assert!(
                end <= stride,
                "{ty}: attributes run to {end} bytes but the stride is {stride}"
            );
            assert_eq!(stride % 4, 0, "{ty}: stride {stride} is not 4-aligned");

            let locs = wgsl_locations(shader, wgsl);
            assert_eq!(locs.len(), attrs.len(), "{wgsl}: location count");
            for (i, attr) in attrs.iter().enumerate() {
                assert_eq!(
                    locs[i].0, attr.shader_location,
                    "{wgsl}: declares @location {} where the layout binds {}",
                    locs[i].0, attr.shader_location
                );
                assert_eq!(
                    locs[i].1,
                    wgsl_type(attr.format),
                    "{wgsl}: @location {i} is `{}` but {:?} needs `{}`",
                    locs[i].1,
                    attr.format,
                    wgsl_type(attr.format)
                );
            }
        }

        // The uniform side, which the CPU-side buffer sizing assumes: `Camera`
        // is 80 bytes, and `DustFields` holds exactly MAX_DUST_FIELDS centres.
        assert_eq!(size_of::<CameraUniform>(), 80, "CameraUniform size");
        let decl = "array<vec4<f32>, ";
        let at = shader.find(decl).expect("DustFields array declaration");
        let rest = &shader[at + decl.len()..];
        let n: usize = rest[..rest.find('>').expect("DustFields length")]
            .trim()
            .parse()
            .expect("DustFields length");
        assert_eq!(
            n, MAX_DUST_FIELDS,
            "DustFields holds {n} centres but MAX_DUST_FIELDS is {MAX_DUST_FIELDS}"
        );
    }

    /// The CPU half of the ray–shell calculation. The WGSL copy must agree:
    /// both see the same orthographic ray, so a sphere's visible chord is
    /// `max(0, z+h) - max(0, z-h)`.
    #[test]
    fn hz_shell_chord_is_the_visible_part_of_the_sphere() {
        // At the camera plane the visible chord is the near half-diameter.
        assert!((shell_chord(0.0, 0.0, 10.0) - 10.0).abs() < 1e-12);
        // Outside the disc.
        assert_eq!(shell_chord(10.0, 0.0, 10.0), 0.0);
        assert_eq!(shell_chord(11.0, 0.0, 10.0), 0.0);
        // Camera inside the sphere: the near cap is in front of it.
        assert!((shell_chord(0.0, 5.0, 10.0) - 15.0).abs() < 1e-12);
        assert!((shell_chord(0.0, -5.0, 10.0) - 5.0).abs() < 1e-12);
        // Entirely in front: the full diameter. Entirely behind: nothing.
        assert_eq!(shell_chord(0.0, 20.0, 10.0), 20.0);
        assert_eq!(shell_chord(0.0, -20.0, 10.0), 0.0);
        // A grazing ray has a short chord, and never a negative one.
        let grazing = shell_chord(9.9, 0.0, 10.0);
        assert!(grazing > 0.0 && grazing < 20.0, "{grazing}");
        // Degenerate inputs are rejected rather than propagated as a NaN.
        for (b, z, r) in [
            (f64::NAN, 0.0, 10.0),
            (0.0, f64::NAN, 10.0),
            (0.0, 0.0, f64::NAN),
            (0.0, 0.0, -1.0),
        ] {
            let c = shell_chord(b, z, r);
            assert!(!c.is_nan(), "shell_chord({b}, {z}, {r}) = {c}");
        }
    }

    /// A star with one comet `r_au` AU away, moving across the line of sight
    /// at `v_frac` of its circular speed (so the dust tail has a direction to
    /// lag behind). `parent_cache` is filled by hand: the tail builder reads
    /// it rather than searching for a host.
    fn comet_system(r_au: f64, v_frac: f64) -> (Bodies, usize) {
        let mut b = Bodies::with_capacity(2);
        let au = physics::au_in_gm();
        b.push(0.0, 0.0, 0.0, 0.0, physics::M_SUN_ME, BodyKind::Star);
        let r = r_au * au;
        let v = v_frac * (physics::G * physics::M_SUN_ME / r).sqrt();
        let i = b.push(r, 0.0, 0.0, v, 1e-6, BodyKind::Planet);
        b.origin[i] = BodyOrigin::Comet;
        b.parent_cache = vec![None, Some(0)];
        b.parent_cache_valid = true;
        (b, i)
    }

    /// The activity law: 1 at 1 AU, a quarter at 2 AU, nothing past the
    /// sublimation onset, monotone in between, finite at any distance.
    #[test]
    fn comet_activity_falls_off_as_one_over_r_squared() {
        assert!((comet_activity_from_au(1.0) - 1.0).abs() < 1e-12);
        assert!((comet_activity_from_au(2.0) - 0.25).abs() < 1e-12);
        // Inside 1 AU the inverse square is clamped: the peak is the peak.
        assert_eq!(comet_activity_from_au(0.3), 1.0);
        // Ice is still frozen at the snow line and beyond.
        assert_eq!(comet_activity_from_au(4.0), 0.0);
        assert_eq!(comet_activity_from_au(30.0), 0.0);

        let mut prev = f64::INFINITY;
        for k in 1..=60 {
            let r = k as f64 * 0.1;
            let a = comet_activity_from_au(r);
            assert!(a >= 0.0 && a <= prev + 1e-15, "activity rose at {r} AU");
            prev = a;
        }
        // Distances that are not distances must not poison the colour or the
        // tail geometry with a NaN.
        for r in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(comet_activity_from_au(r), 0.0, "r = {r}");
        }
    }

    /// A disk always glows a little, and brighter the more it is fed. The
    /// floor is what lets a hole be visible without the white outline it used
    /// to be marked with.
    #[test]
    fn bh_disk_fill_has_a_visible_floor() {
        assert!(bh_disk_fill(0.0) >= 0.25, "{}", bh_disk_fill(0.0));
        assert!(bh_disk_fill(1.0) <= 1.0);
        assert!(bh_disk_fill(0.5) > bh_disk_fill(0.0));
        assert!(bh_disk_fill(1.0) > bh_disk_fill(0.5));
        // Out-of-range feed levels are clamped, not extrapolated into a
        // negative alpha or an over-bright disk.
        assert_eq!(bh_disk_fill(-3.0), bh_disk_fill(0.0));
        assert_eq!(bh_disk_fill(9.0), bh_disk_fill(1.0));
    }

    /// Disk temperature falls with mass (T ∝ M^-1/4, compressed into the
    /// visible band) and always lands in that band.
    #[test]
    fn bh_peak_temp_falls_with_mass_and_stays_visible() {
        assert!((bh_peak_temp(10.0) - 9_000.0).abs() < 1e-9);
        let mut prev = f64::INFINITY;
        for m in [3.0, 10.0, 30.0, 1e3, 1e6, 1e9] {
            let t = bh_peak_temp(m);
            assert!((3000.0..=20_000.0).contains(&t), "T({m} M_sun) = {t}");
            assert!(t <= prev, "temperature rose with mass at {m} M_sun");
            prev = t;
        }
        // A supermassive disk is not blue: the clamp lands it at the warm end,
        // and a blackbody there is visibly redder than a stellar-mass one.
        let cold = blackbody_to_rgb(bh_peak_temp(1e9));
        let hot = blackbody_to_rgb(bh_peak_temp(10.0));
        assert!(cold[2] < hot[2], "cold {cold:?} vs hot {hot:?}");
        // Degenerate masses fall back to a sane value instead of NaN.
        for m in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(bh_peak_temp(m).is_finite(), "m = {m}");
        }
    }

    /// Active comets produce a soft-edged ribbon, not a hard triangle: every
    /// corner carries a side of -1 or +1 and an `along` in 0..=1, the alpha is
    /// positive (the falloff is the shader's job) and the geometry is finite.
    #[test]
    fn comet_tails_are_feathered_ribbons() {
        let (b, _) = comet_system(1.0, 0.8);
        // A zoom at which the 0.6 AU (≈ 90 unit) tail is ~90 px long.
        let view = View3::new([0.0, 0.0, 0.0], 0.0, 0.0, 1.0);
        let verts = build_comet_tails(&b, &view);
        // Two tails, ten segments each, two triangles per segment.
        assert_eq!(verts.len(), 2 * 10 * 6);
        let mut max_along = 0.0f32;
        for v in &verts {
            assert!(v.pos.iter().all(|c| c.is_finite()), "pos {:?}", v.pos);
            assert!((0.0..=1.0).contains(&v.along), "along {}", v.along);
            assert_eq!(v.side.abs(), 1.0, "corners must carry side -1 or +1");
            assert!(v.color[3] > 0, "vertex alpha {}", v.color[3]);
            max_along = max_along.max(v.along);
        }
        assert!((max_along - 1.0).abs() < 1e-6, "tail must reach its tip");
        // The two tails are tinted differently (ion blue, dust warm).
        assert!(
            verts.iter().any(|v| v.color[2] > v.color[0]),
            "ion tail must be blue"
        );
        assert!(
            verts.iter().any(|v| v.color[0] > v.color[2]),
            "dust tail must be warm"
        );
    }

    /// A tail shorter than a couple of pixels is dropped: the coma carries the
    /// comet instead, rather than a 12-pixel lamp on a sub-pixel nucleus.
    #[test]
    fn comet_tails_vanish_when_sub_pixel() {
        let (b, _) = comet_system(1.0, 0.8);
        let view = View3::new([0.0, 0.0, 0.0], 0.0, 0.0, 1e-3);
        assert!(build_comet_tails(&b, &view).is_empty());
    }

    /// Distant comets have no tail: sublimation has not started, which is the
    /// case the old 4 AU smoothstep got wrong.
    #[test]
    fn comet_tails_need_an_active_comet() {
        let (b, _) = comet_system(6.0, 0.8);
        let view = View3::new([0.0, 0.0, 0.0], 0.0, 0.0, 1.0);
        assert!(build_comet_tails(&b, &view).is_empty());
    }

    /// A tail pointing straight at the camera is the degenerate case for a
    /// billboard: there is no "across the view" direction. It must still come
    /// out as a finite ribbon with real width instead of a sliver of NaNs.
    #[test]
    fn comet_tail_pointing_at_the_camera_stays_finite() {
        let mut b = Bodies::with_capacity(2);
        let au = physics::au_in_gm();
        b.push(0.0, 0.0, 0.0, 0.0, physics::M_SUN_ME, BodyKind::Star);
        let i = b.push(0.0, 0.0, 0.0, 0.0, 1e-6, BodyKind::Planet);
        b.z[i] = au; // 1 AU straight down the view axis of a top-down camera
        b.origin[i] = BodyOrigin::Comet;
        b.parent_cache = vec![None, Some(0)];
        b.parent_cache_valid = true;

        let view = View3::new([0.0, 0.0, 0.0], 0.0, 0.0, 1.0);
        let verts = build_comet_tails(&b, &view);
        assert_eq!(verts.len(), 2 * 10 * 6);
        for v in &verts {
            assert!(v.pos.iter().all(|c| c.is_finite()), "pos {:?}", v.pos);
        }
        // The first two vertices are the base corners of one ribbon: they must
        // be a real width apart, not coincident.
        let (p, q) = (verts[0].pos, verts[1].pos);
        let w = ((p[0] - q[0]) as f64)
            .hypot((p[1] - q[1]) as f64)
            .hypot((p[2] - q[2]) as f64);
        assert!(w > 0.0, "head-on tail has no width");
    }

    /// The painter's order is far-to-near, and the permuted depths stay aligned
    /// with the permuted instances (the black-hole split reads them).
    #[test]
    fn body_instances_are_sorted_far_to_near() {
        let mk = |z: f64| {
            BodyInstance::new(
                BodyKind::Planet,
                BodyOrigin::Spawned,
                [1.0; 3],
                0.0,
                0.0,
                z,
                1.0,
                1.0,
            )
        };
        let mut inst = vec![mk(0.0), mk(5.0), mk(-2.0)];
        let depth = [0.0, 5.0, -2.0];
        let (mut order, mut sorted, mut sorted_depth) = (Vec::new(), Vec::new(), Vec::new());
        sort_far_to_near(
            &mut inst,
            &depth,
            &mut order,
            &mut sorted,
            &mut sorted_depth,
        );
        let zs: Vec<f32> = inst.iter().map(|i| i.pos[2]).collect();
        assert_eq!(zs, vec![5.0, 0.0, -2.0], "instances not far-to-near");
        assert_eq!(sorted_depth, vec![5.0, 0.0, -2.0], "depths misaligned");
        // The scratch buffer holds the previous instances for reuse.
        assert_eq!(sorted.len(), 3);
    }

    /// The selection ring and label anchor use this helper; it must measure
    /// the same disc `BodyInstance::new` draws, including the per-kind floor
    /// and the interpolated radius.
    #[test]
    fn displayed_radius_matches_the_body_instance_floor() {
        let zoom = 1.0e3;
        let tiny = 1.0e-6;
        let floor = min_screen_radius(BodyKind::Planet, BodyOrigin::Spawned);
        assert_eq!(
            displayed_screen_radius(BodyKind::Planet, BodyOrigin::Spawned, tiny, zoom),
            floor
        );
        let inst = BodyInstance::new(
            BodyKind::Planet,
            BodyOrigin::Spawned,
            [1.0, 1.0, 1.0],
            0.0,
            0.0,
            0.0,
            tiny,
            zoom as f32,
        );
        assert!(
            (inst.radius as f64 * zoom - floor).abs() < 1e-6 * floor,
            "instance screen radius {} != floor {floor}",
            inst.radius as f64 * zoom
        );
        // Above the floor the physical radius wins.
        let big = 1.0;
        assert_eq!(
            displayed_screen_radius(BodyKind::Planet, BodyOrigin::Spawned, big, zoom),
            big * zoom
        );
        // A rubble tracer has a smaller floor than a spawned planet.
        assert!(
            min_screen_radius(BodyKind::Planet, BodyOrigin::ImpactDebris)
                < min_screen_radius(BodyKind::Planet, BodyOrigin::Spawned)
        );
    }

    /// Impact rubble is grey-brown rock, not the inner-planet blue tint, and
    /// glows orange while it is still hot from the impact.
    #[test]
    fn impact_rubble_is_basalt_and_glows_while_hot() {
        let mut b = Bodies::with_capacity(2);
        b.push(0.0, 0.0, 0.0, 0.0, physics::M_SUN_ME, BodyKind::Star);
        let au = physics::au_in_gm();
        let i = b.push(au, 0.0, 0.0, 1.0, 5e-5, BodyKind::Planet);
        b.origin[i] = BodyOrigin::ImpactDebris;
        let cold = body_color(&b, i);
        assert!(cold[2] <= cold[0], "cold rubble is blue: {cold:?}");
        b.temp_k[i] = 450.0;
        assert_eq!(body_color(&b, i), cold, "a warm body already glows");
        b.temp_k[i] = 2000.0;
        let hot = body_color(&b, i);
        assert!(
            hot[0] > 0.9 && hot[0] > hot[1] && hot[1] > hot[2],
            "molten rubble is not orange: {hot:?}"
        );
        // A 5000 K shocked interior shows the photosphere's colour.
        b.temp_k[i] = physics::MELT_PHOTOSPHERE_K;
        let photosphere = body_color(&b, i);
        b.temp_k[i] = 5000.0;
        assert_eq!(body_color(&b, i), photosphere);
    }
}
