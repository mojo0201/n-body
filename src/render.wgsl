// wgsl shader for the N-body renderer.
//
// Layout contract with render.rs (field order and padding must match):
//   CameraUniform  <-> struct Camera
//   BodyInstance   <-> struct Instance
//   OrbitVertex    <-> struct OrbitIn
//   CometVertex    <-> struct CometIn
//   FlashInstance  <-> struct FlashIn
//   DustVertex     <-> struct DustIn
//   GlowInstance   <-> struct GlowIn
//   HzInstance     <-> struct HzIn
//   RingInstance   <-> struct RingIn
//   BlackHoleInstance <-> struct BlackHoleIn
//   dust centres   <-> struct DustFields (256 x vec4)
//
// All positions are 3D; the camera rotates them into view space (see `Camera`).
// Bind groups: group 0 is one camera uniform. Bodies, flashes, dust, glow,
// habitable-zone shells, black holes and trails use the "relative" camera
// (pos = 0, positions pre-subtracted on the CPU in f64); orbit lines use the
// "world" camera. Dust also reads group 1, the per-field centres
// (camera-relative, rewritten every frame).
 
// `pos` is the focus (zero for the relative camera). `rot0..2` are the rows of
// the world -> view rotation: view x is right, y is down, z is into the screen.
// With yaw = pitch = 0 the rotation is the identity (the old top-down view).
struct Camera {
    pos: vec3<f32>,
    zoom: f32,
    viewport: vec2<f32>,
    _pad1: vec2<f32>,
    rot0: vec4<f32>,
    rot1: vec4<f32>,
    rot2: vec4<f32>,
};
 
@group(0) @binding(0) var<uniform> camera: Camera;

fn rot_dir(d: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(camera.rot0.xyz, d), dot(camera.rot1.xyz, d), dot(camera.rot2.xyz, d));
}

fn to_view(p: vec3<f32>) -> vec3<f32> {
    return rot_dir(p - camera.pos);
}

fn view_clip(v: vec3<f32>) -> vec4<f32> {
    let ndc = (v.xy * camera.zoom) / (camera.viewport * 0.5);
    return vec4<f32>(ndc.x, -ndc.y, 0.0, 1.0);
}
 
// -------- Bodies (instanced quads) --------
 
struct Instance {
    @location(0) pos: vec3<f32>,
    @location(1) radius: f32,
    @location(2) color: vec3<f32>,
    // 1 = lit by a star (planets), 0 = self-luminous or unlit.
    @location(3) lit: f32,
    // Unit direction from the body to the lighting star, in world axes.
    @location(4) light: vec3<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) color: vec3<f32>,
    // xyz = unit vector toward the star (view space), w = light strength 0..1.
    @location(2) light: vec4<f32>,
    // Limb-darkening strength: 1 for a self-luminous disc big enough to show
    // it (stars), 0 otherwise.
    @location(3) limb: f32,
};

// draw(0..4, 0..n), triangle strip: vi 0..3 -> (-1,-1) (+1,-1) (-1,+1) (+1,+1).
@vertex
fn vs_main(@builtin(vertex_index) vi: u32, inst: Instance) -> VertexOut {
    let fx = f32(vi & 1u) * 2.0 - 1.0;
    let fy = f32((vi >> 1u) & 1u) * 2.0 - 1.0;
    let corner = vec2<f32>(fx, fy);
    var v = to_view(inst.pos);
    v = vec3<f32>(v.xy + corner * inst.radius, v.z);
    var out: VertexOut;
    out.clip_pos = view_clip(v);
    out.local = corner;
    out.color = inst.color;
    // A shaded sphere needs a few pixels to read. Below that size the body
    // stays a flat dot, so a distant planet does not lose half its light.
    let px_r = inst.radius * camera.zoom;
    let strength = inst.lit * smoothstep(2.5, 7.0, px_r);
    out.light = vec4<f32>(rot_dir(inst.light), strength);
    out.limb = (1.0 - inst.lit) * smoothstep(3.0, 8.0, px_r);
    return out;
}

// Anti-aliased disc. Colour is multiplied by alpha and ALPHA_BLENDING
// multiplies again (alpha^2 edge): intentional, see render.rs.
//
// The surface normal of the sphere facing the viewer is (local.x, local.y,
// -sqrt(1 - d^2)) in view space (z points into the screen). Top-down, the
// light vector lies in the screen plane (phase angle 90 deg), so exactly half
// of the disc is lit; a tilted view shows crescents and gibbous phases.
@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let d = length(in.local);
    if d > 1.0 {
        discard;
    }
    let alpha = smoothstep(1.0, 0.85, d);
    let nz = sqrt(max(1.0 - d * d, 0.0));
    let n_dot_l = max(dot(vec3<f32>(in.local, -nz), in.light.xyz), 0.0);
    // Lambert term plus a faint floor for scattered light on the night side.
    let lit_shade = 0.04 + 1.15 * pow(n_dot_l, 0.8);
    let shade = mix(1.0, lit_shade, in.light.w);
    // Limb darkening of self-luminous discs: I = 1 - u (1 - mu), mu = cos of
    // the angle from the disc centre. Cool red stars darken more (u ~ 0.7)
    // than hot blue ones (u ~ 0.35); the blue/red ratio of the colour stands
    // in for temperature.
    let mu = sqrt(max(1.0 - d * d, 0.0));
    let u = clamp(0.85 - 0.5 * (in.color.b / max(in.color.r, 0.05)), 0.35, 0.75);
    let limb = mix(1.0, 1.0 - u * (1.0 - mu), in.limb);
    return vec4<f32>(in.color * shade * limb * alpha, alpha);
}

// -------- Orbit lines (LineList) --------
 
struct OrbitIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};
 
struct OrbitOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};
 
@vertex
fn vs_orbit(v: OrbitIn) -> OrbitOut {
    var out: OrbitOut;
    out.clip_pos = view_clip(to_view(v.pos));
    out.color = v.color;
    return out;
}
 
@fragment
fn fs_orbit(in: OrbitOut) -> @location(0) vec4<f32> {
    return in.color;
}
 
// -------- Habitable-zone shells (instanced billboards, additive) --------
//
// The camera is orthographic, so a fragment's view ray is the line
// (x, y, t) with t >= 0. For a sphere of radius R centred at view-space
// depth z, the visible chord is max(0, z + h) - max(0, z - h), where
// h = sqrt(R^2 - b^2) and b is the impact parameter. The shell is the
// outer sphere's chord minus the inner sphere's, and its optical depth
// grows with the distance travelled through the gas. That gives a
// limb-brightened bubble without tessellating a sphere and without a
// depth buffer; the pipeline is additive and draws before the bodies.
//
// `center` is camera-relative (like BodyInstance), `r_*` are in Gm.

struct HzIn {
    @location(0) center: vec3<f32>,
    @location(1) r_outer: f32,
    @location(2) r_inner: f32,
    @location(3) strength: f32,
    @location(4) color: vec3<f32>,
};

struct HzOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) @interpolate(flat) center_z: f32,
    @location(2) @interpolate(flat) r_outer: f32,
    @location(3) @interpolate(flat) r_inner: f32,
    @location(4) @interpolate(flat) strength: f32,
    @location(5) @interpolate(flat) color: vec3<f32>,
};

@vertex
fn vs_hz(@builtin(vertex_index) vi: u32, inst: HzIn) -> HzOut {
    let fx = f32(vi & 1u) * 2.0 - 1.0;
    let fy = f32((vi >> 1u) & 1u) * 2.0 - 1.0;
    let corner = vec2<f32>(fx, fy);
    var v = to_view(inst.center);
    v = vec3<f32>(v.xy + corner * inst.r_outer, v.z);

    var out: HzOut;
    out.clip_pos = view_clip(v);
    out.local = corner;
    out.center_z = v.z;
    out.r_outer = inst.r_outer;
    out.r_inner = inst.r_inner;
    out.strength = inst.strength;
    out.color = inst.color;
    return out;
}

fn hz_shell_chord(b: f32, z: f32, r: f32) -> f32 {
    if b >= r {
        return 0.0;
    }
    let h = sqrt(max(r * r - b * b, 0.0));
    return max(z + h, 0.0) - max(z - h, 0.0);
}

@fragment
fn fs_hz(in: HzOut) -> @location(0) vec4<f32> {
    let b = length(in.local) * in.r_outer;
    if b >= in.r_outer {
        discard;
    }
    let outer = hz_shell_chord(b, in.center_z, in.r_outer);
    let inner = hz_shell_chord(b, in.center_z, in.r_inner);
    let shell = max(outer - inner, 0.0);
    let thickness = max(in.r_outer - in.r_inner, 1e-3);
    // Optical depth along the ray: the perpendicular crossing (shell =
    // 2 * thickness) is the reference. The rim's long chord saturates,
    // which is what makes the limb read as a bright edge.
    let alpha = (1.0 - exp(-2.2 * shell / (2.0 * thickness))) * in.strength;
    if alpha < 0.002 {
        discard;
    }
    // Additive blending (src_alpha, one): the result is color * alpha.
    return vec4<f32>(in.color, alpha);
}
 
// -------- Comet tails (feathered ribbons, triangle list, additive) --------
//
// One vertex per ribbon corner. `along` runs 0 at the nucleus to 1 at the tip
// and `side` runs -1..1 across the ribbon, so the fragment shader can soften
// both edges analytically: without it a tail is a hard-edged cone.
//
// `pos` is in world coordinates: the comet pipeline draws with the world
// camera, like orbit lines.

struct CometIn {
    @location(0) pos: vec3<f32>,
    @location(1) along: f32,
    @location(2) side: f32,
    @location(3) color: vec4<f32>,
};

struct CometOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) along: f32,
    @location(1) side: f32,
    @location(2) color: vec4<f32>,
};

@vertex
fn vs_comet(v: CometIn) -> CometOut {
    var out: CometOut;
    out.clip_pos = view_clip(to_view(v.pos));
    out.along = v.along;
    out.side = v.side;
    out.color = v.color;
    return out;
}

@fragment
fn fs_comet(in: CometOut) -> @location(0) vec4<f32> {
    // Gaussian cross-section: a tail is brightest on its axis and fades to
    // nothing at the edges, which is what makes it read as gas rather than
    // as a triangle.
    let across = exp(-3.0 * in.side * in.side);
    // Exponential dimming along the tail, with a small dead zone right at the
    // nucleus so the base does not end in a hard line.
    let along = smoothstep(0.0, 0.10, in.along) * exp(-1.6 * in.along);
    let a = across * along * in.color.a;
    if a < 0.004 {
        discard;
    }
    // Additive blending (SrcAlpha / One): the result is colour * a + dst.
    return vec4<f32>(in.color.rgb, a);
}

// -------- Ring annuli (instanced billboards) --------
//
// The quad covers the outer ring radius in view space. The fragment shader
// intersects the orthographic view ray with the ring plane, then keeps the
// fragment only if its radial distance lies inside the annulus and it is on
// the requested (near or far) side of the planet. The CPU draws the far half
// before the planet and the near half after it, so the planet occludes the
// back half without a depth buffer.

struct RingIn {
    @location(0) center: vec3<f32>,
    @location(1) r_in: f32,
    @location(2) r_out: f32,
    @location(3) opacity: f32,
    @location(4) near: f32,
    @location(5) normal: vec3<f32>,
    @location(6) color: vec3<f32>,
}

struct RingOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) @interpolate(flat) center: vec3<f32>,
    @location(2) @interpolate(flat) normal: vec3<f32>,
    @location(3) @interpolate(flat) r_in: f32,
    @location(4) @interpolate(flat) r_out: f32,
    @location(5) @interpolate(flat) opacity: f32,
    @location(6) @interpolate(flat) near: f32,
    @location(7) @interpolate(flat) color: vec3<f32>,
}

@vertex
fn vs_ring(@builtin(vertex_index) vi: u32, inst: RingIn) -> RingOut {
    let fx = f32(vi & 1u) * 2.0 - 1.0;
    let fy = f32((vi >> 1u) & 1u) * 2.0 - 1.0;
    let corner = vec2<f32>(fx, fy);
    let c = to_view(inst.center);
    var out: RingOut;
    out.clip_pos = view_clip(vec3<f32>(c.xy + corner * inst.r_out, c.z));
    out.local = corner * inst.r_out;
    out.center = c;
    out.normal = rot_dir(inst.normal);
    out.r_in = inst.r_in;
    out.r_out = inst.r_out;
    out.opacity = inst.opacity;
    out.near = inst.near;
    out.color = inst.color;
    return out;
}

@fragment
fn fs_ring(in: RingOut) -> @location(0) vec4<f32> {
    // A plane seen edge-on projects to a line; the ray/plane solve is
    // ill-conditioned there, so skip it rather than painting a wide stripe.
    if (abs(in.normal.z) < 1e-4) {
        discard;
    }
    let t = -(in.local.x * in.normal.x + in.local.y * in.normal.y) / in.normal.z;
    let p = vec3<f32>(in.local.x, in.local.y, t);
    let rad = length(p);
    if (rad < in.r_in || rad > in.r_out) {
        discard;
    }
    // t < 0 is closer to the camera than the planet centre.
    let is_near = t < 0.0;
    if (is_near != (in.near > 0.5)) {
        discard;
    }
    let width = max((in.r_out - in.r_in) * 0.03, 1e-5);
    let inner = smoothstep(in.r_in, in.r_in + width, rad);
    let outer = 1.0 - smoothstep(in.r_out - width, in.r_out, rad);
    let alpha = in.opacity * inner * outer * 0.85;
    if (alpha < 0.003) {
        discard;
    }
    return vec4<f32>(in.color * alpha, alpha);
}

// -------- Flash rings (instanced quads) --------
 
struct FlashIn {
    @location(0) pos: vec3<f32>,
    @location(1) radius: f32,
    @location(2) progress: f32,
};
 
struct FlashOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) progress: f32,
};
 
@vertex
fn vs_flash(@builtin(vertex_index) vi: u32, inst: FlashIn) -> FlashOut {
    let fx = f32(vi & 1u) * 2.0 - 1.0;
    let fy = f32((vi >> 1u) & 1u) * 2.0 - 1.0;
    let corner = vec2<f32>(fx, fy);
    var v = to_view(inst.pos);
    v = vec3<f32>(v.xy + corner * inst.radius, v.z);
    var out: FlashOut;
    out.clip_pos = view_clip(v);
    out.local = corner;
    out.progress = inst.progress;
    return out;
}
 
// Expanding, fading ring: starts at 10 % of the radius, grows to 95 %.
@fragment
fn fs_flash(in: FlashOut) -> @location(0) vec4<f32> {
    let d = length(in.local);
    if d > 1.0 {
        discard;
    }
    let ring_pos = 0.1 + 0.85 * in.progress;
    let ring_w = 0.18;
    let ring_alpha = smoothstep(ring_w, 0.0, abs(d - ring_pos));
    let alpha = ring_alpha * (1.0 - in.progress) * 0.9;
    if alpha < 0.01 {
        discard;
    }
    return vec4<f32>(1.0, 0.95, 0.7, alpha);
}
 
// -------- Dust grains (instanced soft points, additive) --------
//
// One instance per tracer grain. `pos` is relative to the field's primary at
// upload time; `field` indexes the per-frame, camera-relative centre of that
// primary. The quad is ~1 px wide at any zoom, so a grain is a soft dot and
// density shows up as overlap. The pipeline blends additively (src_alpha, one).
 
struct DustFields {
    c: array<vec4<f32>, 256>,
};
 
@group(1) @binding(0) var<uniform> dust_fields: DustFields;
 
struct DustIn {
    @location(0) pos: vec3<f32>,
    @location(1) weight: f32,
    @location(2) field: u32,
};
 
struct DustOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) intensity: f32,
};
 
@vertex
fn vs_dust(@builtin(vertex_index) vi: u32, inst: DustIn) -> DustOut {
    let fx = f32(vi & 1u) * 2.0 - 1.0;
    let fy = f32((vi >> 1u) & 1u) * 2.0 - 1.0;
    let corner = vec2<f32>(fx, fy);
 
    let centre = dust_fields.c[inst.field].xyz;
    // Half-width of 0.9 px, expressed in world units.
    let r = 0.9 / camera.zoom;
    var v = to_view(centre + inst.pos);
    v = vec3<f32>(v.xy + corner * r, v.z);
 
    var out: DustOut;
    out.clip_pos = view_clip(v);
    out.local = corner;
    out.intensity = clamp((log(inst.weight) / 2.302585 + 16.0) / 6.0, 0.15, 1.0);
    return out;
}
 
@fragment
fn fs_dust(in: DustOut) -> @location(0) vec4<f32> {
    let d = length(in.local);
    if d > 1.0 {
        discard;
    }
    let a = smoothstep(1.0, 0.0, d) * in.intensity * 0.15;
    // Warm grey; with (src_alpha, one) blending the result is colour * a.
    return vec4<f32>(0.62, 0.58, 0.54, a);
}

// ── Star glow ─────────────────────────────────────────────────────────
//
// Additive soft quad centred on a luminous body. The CPU side has already
// subtracted the camera, so the vertex shader only needs zoom + viewport
// (matching how vs_main places BodyInstance quads). `uv` runs −1..1
// across the quad, so |uv| = 1 is the halo's outer edge.

struct GlowIn {
    @location(0) pos: vec3<f32>,
    @location(1) radius: f32,
    @location(2) intensity: f32,
    @location(3) color: vec3<f32>,
};

struct GlowOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec3<f32>,
    @location(2) intensity: f32,
};

@vertex
fn vs_glow(@builtin(vertex_index) vi: u32, inst: GlowIn) -> GlowOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0,  1.0),
    );
    let c = corners[vi];
    var v = to_view(inst.pos);
    v = vec3<f32>(v.xy + c * inst.radius, v.z);
    var out: GlowOut;
    out.clip = view_clip(v);
    out.uv = c;
    out.color = inst.color;
    out.intensity = inst.intensity;
    return out;
}

@fragment
fn fs_glow(in: GlowOut) -> @location(0) vec4<f32> {
    let r = length(in.uv);
    if r > 1.0 {
        discard;
    }
    // Wide power-law halo. The 2.5 exponent gives a long, soft skirt
    // that reads as scattered light rather than a hard-edged disc.
    let halo = pow(max(0.0, 1.0 - r), 2.5);
    // Narrow exponential core so the center of the quad still brightens
    // when the halo alone would be too dim near the star's edge.
    let core = exp(-r * r * 6.0);
    let a = (halo * 0.75 + core * 0.25) * in.intensity;
    // Additive blending (SrcAlpha / One): result = color * a + dst.
    return vec4<f32>(in.color, a);
}

// ── Black Holes ───────────────────────────────────────────────────────
//
// Each fragment traces one light ray backward from the camera through a
// Schwarzschild spacetime and finds where it meets a thin accretion disk.
//
// Units: lengths are in Schwarzschild radii (Rs = 2GM/c^2), so the event
// horizon is r = 1. With u = 1/r, a light ray in its orbital plane obeys
//     d2u/dphi2 = -u + 1.5 u^2.
// A ray that arrives at impact parameter b starts with u = 0, du/dphi = 1/b.
// Rays with b < 3*sqrt(3)/2 = 2.598 Rs fall in: that is the black shadow.
//
// The disk is a Novikov-Thorne style thin disk from the innermost stable
// orbit (3 Rs) outward, in the plane of the angular momentum of the gas that
// feeds it (`physics::disk_normal` on the CPU, passed per instance). Its
// temperature follows T^4 ~ r^-3 (1 - sqrt(r_in/r)). Brightness and colour
// use the Doppler shift of the orbiting gas and the gravitational redshift.
// The disk has a finite (if small) vertical extent, an azimuthal pattern that
// turns with simulated time, and a peak temperature set by the hole's mass.
//
// The picture shows: the shadow, the near side of the disk in front of it,
// the far side bent over the top and under the bottom, and the photon ring
// that comes from rays which circle the hole — several times, for the rays
// just outside the critical impact parameter.

// Half-size of the quad, in Rs. Must be larger than BH_R_OUT: the far side of
// the disk folds over the shadow, so light from the outer disk lands outside
// its true radius.
const BH_QUAD: f32 = 19.0;
const BH_R_ISCO: f32 = 3.0;
const BH_R_OUT: f32 = 14.0;
const BH_B_CRIT: f32 = 2.598076;
// Integration budget. An ordinary ray only needs its first two disk crossings
// (a turn and a half of phi). Rays within a hair of the critical impact
// parameter wind several times around the hole and pile their images up into
// the photon ring, so those get a finer step and three turns. The band is a
// thin annulus, so only a few thousand pixels pay for it.
const BH_STEPS: i32 = 130;
const BH_DPHI: f32 = 0.075;
const BH_STEPS_RING: i32 = 640;
const BH_DPHI_RING: f32 = 0.03;
const PI: f32 = 3.14159265;

struct BlackHoleIn {
    @location(0) pos: vec3<f32>,
    @location(1) radius: f32,   // event-horizon radius (Rs), world units
    @location(2) accretion: f32, // 0..1: how strongly the disk is fed
    @location(3) normal: vec3<f32>, // disk-plane normal, world axes
    @location(4) t_peak: f32,   // disk colour temperature at its brightest, K
    @location(5) phase: f32,    // radians: azimuth of the disk pattern
};

struct BlackHoleOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,  // position in Rs, centred on the hole
    @location(1) @interpolate(flat) accretion: f32,
    @location(2) @interpolate(flat) normal: vec3<f32>, // view space
    @location(3) @interpolate(flat) t_peak: f32,
    @location(4) @interpolate(flat) phase: f32,
};

@vertex
fn vs_blackhole(@builtin(vertex_index) vi: u32, inst: BlackHoleIn) -> BlackHoleOut {
    let fx = f32(vi & 1u) * 2.0 - 1.0;
    let fy = f32((vi >> 1u) & 1u) * 2.0 - 1.0;
    let corner = vec2<f32>(fx, fy);

    var v = to_view(inst.pos);
    v = vec3<f32>(v.xy + corner * inst.radius * BH_QUAD, v.z);

    var out: BlackHoleOut;
    out.clip_pos = view_clip(v);
    out.local = corner * BH_QUAD;
    out.accretion = inst.accretion;
    // The disk plane is a world direction, so it turns with the camera
    // instead of keeping one fixed pose in view space.
    out.normal = rot_dir(inst.normal);
    out.t_peak = inst.t_peak;
    out.phase = inst.phase;
    return out;
}

/// Basis of the disk plane: columns `e1`, `e2` span the disk and `e1 x e2 = n`.
///
/// `e1` is picked to keep the azimuth origin the fixed-tilt version used (x to
/// the right for a camera-facing disk), so the direction the gas appears to
/// circulate does not flip when the disk normal happens to point the other way.
fn bh_disk_basis(n: vec3<f32>) -> mat3x3<f32> {
    var seed = vec3<f32>(0.0, 0.0, 1.0);
    if abs(n.z) > 0.9 {
        seed = vec3<f32>(1.0, 0.0, 0.0);
    }
    let e1 = normalize(cross(n, seed));
    let e2 = cross(n, e1);
    return mat3x3<f32>(e1, e2, n);
}

fn bh_accel(u: f32) -> f32 {
    return -u + 1.5 * u * u;
}

// sRGB-ish colour of a blackbody, max channel 1. Same fit as
// `blackbody_to_rgb` in render.rs.
fn bb_rgb(t_kelvin: f32) -> vec3<f32> {
    let t = clamp(t_kelvin / 100.0, 10.0, 400.0);
    var r: f32;
    var g: f32;
    var b: f32;
    if t <= 66.0 {
        r = 255.0;
        g = 99.4708025861 * log(t) - 161.1195681661;
        if t <= 19.0 {
            b = 0.0;
        } else {
            b = 138.5177312231 * log(t - 10.0) - 305.0447927307;
        }
    } else {
        r = 329.698727446 * pow(t - 60.0, -0.1332047592);
        g = 288.1221695283 * pow(t - 60.0, -0.0755148492);
        b = 255.0;
    }
    return clamp(vec3<f32>(r, g, b) / 255.0, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Light from the disk at radius `r` (Rs) as seen by the camera.
// Returns (premultiplied colour, opacity).
//   rhat   : unit vector from the hole to the emission point (3D)
//   k      : unit direction of the photon, in the local static frame
//   basis  : the disk frame (`bh_disk_basis`), columns e1, e2, n
//   path   : length of the ray's traverse through the disk, in scale heights
//   phase  : azimuth of the disk pattern, radians
//   t_peak : colour temperature of the brightest annulus, K
//   r_out  : outer edge of the disk, Rs (a fed hole's disk is larger)
fn bh_disk_emission(
    r: f32,
    rhat: vec3<f32>,
    k: vec3<f32>,
    basis: mat3x3<f32>,
    path: f32,
    phase: f32,
    t_peak: f32,
    r_out: f32,
) -> vec4<f32> {
    // Orbit velocity as measured by a static observer: sqrt(M / (r - 2M)),
    // with M = Rs / 2.
    let beta = sqrt(0.5 / max(r - 1.0, 0.05));
    let gamma = 1.0 / sqrt(max(1.0 - beta * beta, 1e-4));
    // Coordinates of the emission point inside the disk, and the direction the
    // gas there is moving (counter-clockwise about the disk normal).
    let dlocal = basis * rhat;
    let xd = dlocal.x;
    let yd = dlocal.y;
    let vhat = basis * vec3<f32>(-yd, xd, 0.0);
    let doppler = 1.0 / (gamma * (1.0 - beta * dot(vhat, k)));
    let g = sqrt(max(1.0 - 1.0 / r, 0.0)) * doppler;

    // Disk flux, normalised to 1 at its peak (r = 49/36 r_in).
    let x = r / BH_R_ISCO;
    let flux = pow(x, -3.0) * (1.0 - inverseSqrt(x)) / 0.05665;

    // Azimuthal structure. The shear is baked into a static trailing spiral
    // (the real pattern winds up as the inner gas outruns the outer), and the
    // whole pattern turns with `phase`. Two octaves of a sine give clumps that
    // read as turbulent gas rather than as a smooth washer.
    let az = atan2(yd, xd);
    let pat = az + 2.5 * pow(r, -1.5) - phase;
    let lr = log(max(r, 1.0));
    let n1 = 0.5 + 0.5 * sin(3.0 * pat + 4.0 * lr);
    let n2 = 0.5 + 0.5 * sin(7.0 * pat - 2.0 * lr + 1.7);
    let turb = mix(0.70, 1.30, 0.6 * n1 + 0.4 * n2);

    // Taper the outer edge so the disk fades out instead of ending abruptly.
    let taper = smoothstep(r_out, r_out - 2.0, r);
    let t_emit = t_peak * pow(max(flux, 0.0), 0.25);

    // Optical depth grows with the path through the disk. The disk is thin but
    // not infinitely so: a grazing ray crosses more gas than a perpendicular
    // one, which is what gives the near edge its bright rim and the shadow its
    // soft border.
    let tau = flux * turb * taper * path;
    // Bolometric intensity goes as g^4 (relativistic beaming).
    let beamed = pow(g, 4.0);
    let emitted = bb_rgb(g * t_emit) * (1.0 - exp(-2.5 * tau * beamed));
    let alpha = 1.0 - exp(-9.0 * tau);
    return vec4<f32>(emitted, alpha);
}

// Trace one ray. `p` is the position in the image plane in Rs (x right,
// y up). Returns the light and opacity collected from the disk.
// Premultiplied colour in .rgb, opacity in .a.
fn bh_trace(
    p: vec2<f32>,
    basis: mat3x3<f32>,
    n: vec3<f32>,
    phase: f32,
    t_peak: f32,
    r_out: f32,
) -> vec4<f32> {
    let b = length(p);
    if b < 1e-3 {
        return vec4<f32>(0.0);
    }
    let ph = p / b;

    // The ray meets the disk plane where rhat(phi) . n = 0, i.e.
    // sin(phi) (ph . n_xy) + cos(phi) n_z = 0, at phi_c + k*pi along its
    // orbital plane.
    let phi_c = atan2(n.z, -(ph.x * n.x + ph.y * n.y));

    // Rays near the critical impact parameter wind several times around the
    // hole: their successive images of the disk pile up into the photon ring.
    // They get a finer step and three turns; everything else stops after a
    // turn and a half, where there are no more crossings to find.
    let near_ring = abs(b - BH_B_CRIT) < 0.8;
    let h = select(BH_DPHI, BH_DPHI_RING, near_ring);
    let steps = select(BH_STEPS, BH_STEPS_RING, near_ring);

    var u = 0.0;
    var du = 1.0 / b;
    var phi = 0.0;
    var next_k = 0;
    var acc = vec3<f32>(0.0);   // premultiplied light collected so far
    var acc_a = 0.0;            // opacity collected so far

    for (var s = 0; s < steps; s++) {
        // One RK4 step in phi.
        let k1u = du;
        let k1d = bh_accel(u);
        let k2u = du + 0.5 * h * k1d;
        let k2d = bh_accel(u + 0.5 * h * k1u);
        let k3u = du + 0.5 * h * k2d;
        let k3d = bh_accel(u + 0.5 * h * k2u);
        let k4u = du + h * k3d;
        let k4d = bh_accel(u + h * k3u);
        let u_new = u + h / 6.0 * (k1u + 2.0 * k2u + 2.0 * k3u + k4u);
        let du_new = du + h / 6.0 * (k1d + 2.0 * k2d + 2.0 * k3d + k4d);
        let phi_new = phi + h;

        // Did the ray cross the disk plane during this step?
        let phi_k = phi_c + PI * f32(next_k);
        if phi_k <= phi_new {
            next_k += 1;
            let t = clamp((phi_k - phi) / h, 0.0, 1.0);
            let u_x = mix(u, u_new, t);
            let du_x = mix(du, du_new, t);
            if u_x > 1e-3 {
                let r = 1.0 / u_x;
                if r >= BH_R_ISCO && r <= r_out {
                    let sphi = sin(phi_k);
                    let cphi = cos(phi_k);
                    // Radial and tangential unit vectors of the ray plane.
                    let rhat = vec3<f32>(sphi * ph.x, sphi * ph.y, cphi);
                    let that = vec3<f32>(-cphi * ph.x, -cphi * ph.y, sphi);
                    // Angle between the photon and the outward radial
                    // direction, in the frame of a static observer.
                    let sin_psi = clamp(b * sqrt(1.0 - 1.0 / r) / r, 0.0, 1.0);
                    let cos_psi = sqrt(1.0 - sin_psi * sin_psi);
                    // The photon travels toward decreasing phi. It moves
                    // outward when u is falling in that direction.
                    let radial_sign = select(-1.0, 1.0, du_x > 0.0);
                    let k = radial_sign * cos_psi * rhat + sin_psi * that;
                    // How much disk the ray crosses: a grazing crossing is
                    // longer than a perpendicular one. The floor keeps the
                    // result finite for a ray travelling inside the plane.
                    let mu = abs(dot(k, n));
                    let path = clamp(1.0 / max(mu, 0.08), 1.0, 6.0);
                    let e = bh_disk_emission(r, rhat, k, basis, path, phase, t_peak, r_out);
                    acc += (1.0 - acc_a) * e.rgb;
                    acc_a += (1.0 - acc_a) * e.a;
                    if acc_a > 0.995 {
                        break;
                    }
                }
            }
        }

        u = u_new;
        du = du_new;
        phi = phi_new;
        if u >= 1.0 || u <= 0.0 {
            break; // fell in, or escaped
        }
        // Moving outward and already past the disk edge: no more crossings.
        if du < 0.0 && u < 1.0 / r_out {
            break;
        }
    }
    return vec4<f32>(acc, acc_a);
}

/// One image-plane sample, with the near-ring supersampling folded in.
///
/// The disk images next to the photon ring are thinner than a pixel and would
/// sparkle; four rotated rays there average them out.
fn bh_sample(
    p: vec2<f32>,
    basis: mat3x3<f32>,
    n: vec3<f32>,
    phase: f32,
    t_peak: f32,
    r_out: f32,
) -> vec4<f32> {
    let px = max(fwidth(p.x), 1e-4);
    let b = length(p);
    var c = bh_trace(p, basis, n, phase, t_peak, r_out);
    if b > BH_B_CRIT - 2.0 * px && b < BH_B_CRIT + 0.5 {
        c = 0.25 * (bh_trace(p + px * vec2<f32>(0.125, 0.375), basis, n, phase, t_peak, r_out)
                  + bh_trace(p + px * vec2<f32>(0.375, -0.125), basis, n, phase, t_peak, r_out)
                  + bh_trace(p + px * vec2<f32>(-0.125, -0.375), basis, n, phase, t_peak, r_out)
                  + bh_trace(p + px * vec2<f32>(-0.375, 0.125), basis, n, phase, t_peak, r_out));
    }
    return c;
}

@fragment
fn fs_blackhole(in: BlackHoleOut) -> @location(0) vec4<f32> {
    // Pixel size in Rs. Computed first, in uniform control flow.
    let px = max(fwidth(in.local.x), 1e-4);

    // Image plane: x to the right, y up. Screen y runs down, so flip it.
    let p = vec2<f32>(in.local.x, -in.local.y);
    let b = length(p);

    var nv = in.normal;
    if length(nv) < 1e-6 {
        nv = vec3<f32>(0.0, 0.0, 1.0);
    }
    let n = normalize(nv);
    let basis = bh_disk_basis(n);

    // A fed hole grows a bigger, brighter disk; an unfed one keeps a small,
    // faint inner flow. Scaling the *whole* quad's opacity instead (what this
    // used to do) turned an unfed hole into a huge translucent fog, and
    // without an HDR stage a large disk is just that: the luminance range
    // collapses into grey. So the feed rate sets the extent, not a film of
    // alpha over the quad, and the disk stays compact enough to read as a
    // ring of hot gas.
    let fill = clamp(in.accretion, 0.0, 1.0);
    let r_out = mix(7.0, BH_R_OUT, fill * fill);
    var c = bh_sample(p, basis, n, in.phase, in.t_peak, r_out);
    c = c * mix(0.55, 1.0, fill);

    // Shadow: whatever the disk does not hide is black inside b_crit
    // and clear outside it.
    let shadow = 1.0 - smoothstep(BH_B_CRIT - px, BH_B_CRIT + px, b);
    let a = c.a + (1.0 - c.a) * shadow;
    if a < 1e-3 {
        discard;
    }
    return vec4<f32>(c.rgb / max(a, 1e-3), a);
}
