// wgsl shader for the N-body renderer.
//
// Layout contract with render.rs (field order and padding must match):
//   CameraUniform  <-> struct Camera
//   BodyInstance   <-> struct Instance
//   OrbitVertex    <-> struct OrbitIn
//   CometVertex    <-> struct CometIn
//   DustVertex     <-> struct DustIn
//   GlowInstance   <-> struct GlowIn
//   HzInstance     <-> struct HzIn
//   RingInstance   <-> struct RingIn
//   BlackHoleInstance <-> struct BlackHoleIn
//   dust centres   <-> struct DustFields (256 x vec4)
//
// All positions are 3D; the camera rotates them into view space (see `Camera`).
// Bind groups: group 0 is one camera uniform. Bodies, dust, glow,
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
    // Flat colour: what a body too small to show its surface is drawn as.
    @location(2) color: vec3<f32>,
    // 1 = lit by a star (planets), 0 = self-luminous or unlit.
    @location(3) lit: f32,
    // Unit direction from the body to the lighting star, in world axes.
    @location(4) light: vec3<f32>,
    // Spin pole (world, unit) and the per-body seed in [0, 1).
    @location(5) pole_seed: vec4<f32>,
    // Body-fixed equatorial axis (world, unit; turns with the body) and the
    // surface code (`surface::Surface`, SURF_* below).
    @location(6) axis_kind: vec4<f32>,
    // Surface albedo and thermal glow 0..1.
    @location(7) albedo_emissive: vec4<f32>,
    // Atmosphere colour and strength.
    @location(8) atm: vec4<f32>,
    // Colour of the light falling on the body; quad extent in body radii.
    @location(9) sun: vec4<f32>,
    // Per-surface parameters (`SurfaceLook::params`).
    @location(10) params: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    // xy = position on the quad in body radii, z = on-screen radius in
    // pixels, w = limb-darkening strength (self-luminous discs).
    @location(0) local: vec4<f32>,
    // Flat colour and surface code.
    @location(1) color: vec4<f32>,
    // xyz = unit vector toward the star (view space), w = light strength 0..1.
    @location(2) light: vec4<f32>,
    // View-space pole and seed.
    @location(3) pole: vec4<f32>,
    // View-space body-fixed axis and thermal glow.
    @location(4) axis: vec4<f32>,
    @location(5) albedo: vec4<f32>,
    @location(6) atm: vec4<f32>,
    @location(7) sun: vec4<f32>,
    @location(8) params: vec4<f32>,
};

// `surface::Surface` codes.
const SURF_FLAT: i32 = 0;
const SURF_ROCK: i32 = 1;
const SURF_DESERT: i32 = 2;
const SURF_TEMPERATE: i32 = 3;
const SURF_SNOWBALL: i32 = 4;
const SURF_CLOUDY: i32 = 5;
const SURF_LAVA: i32 = 6;
const SURF_ICE: i32 = 7;
const SURF_HAZE: i32 = 8;
const SURF_VOLCANIC: i32 = 9;
const SURF_GAS_GIANT: i32 = 10;
const SURF_ICE_GIANT: i32 = 11;
const SURF_STAR: i32 = 12;
const SURF_EYEBALL: i32 = 13;
// Added to the code of a body that keeps one face to its star
// (`surface::LOCKED_CODE`).
const LOCKED_CODE: i32 = 32;

// draw(0..4, 0..n), triangle strip: vi 0..3 -> (-1,-1) (+1,-1) (-1,+1) (+1,+1).
// The quad reaches `sun.w` body radii, past the limb when there is an
// atmosphere to show.
@vertex
fn vs_main(@builtin(vertex_index) vi: u32, inst: Instance) -> VertexOut {
    let fx = f32(vi & 1u) * 2.0 - 1.0;
    let fy = f32((vi >> 1u) & 1u) * 2.0 - 1.0;
    let px_r = inst.radius * camera.zoom;
    // A halo needs at least ~1.5 px to read; a planet too small to show its
    // surface gets no halo at all.
    let has_halo = inst.atm.w > 0.0 && px_r >= 6.0;
    let extent = select(1.0, max(inst.sun.w, 1.0 + 1.5 / max(px_r, 1.0)), has_halo);
    let corner = vec2<f32>(fx, fy) * extent;
    var v = to_view(inst.pos);
    v = vec3<f32>(v.xy + corner * inst.radius, v.z);
    var out: VertexOut;
    out.clip_pos = view_clip(v);
    // A shaded sphere needs a few pixels to read. Below that size the body
    // stays a flat dot, so a distant planet does not lose half its light.
    let strength = inst.lit * smoothstep(2.5, 7.0, px_r);
    let limb = (1.0 - inst.lit) * smoothstep(3.0, 8.0, px_r);
    out.local = vec4<f32>(corner, px_r, limb);
    out.color = vec4<f32>(inst.color, inst.axis_kind.w);
    out.light = vec4<f32>(rot_dir(inst.light), strength);
    out.pole = vec4<f32>(rot_dir(inst.pole_seed.xyz), inst.pole_seed.w);
    out.axis = vec4<f32>(rot_dir(inst.axis_kind.xyz), inst.albedo_emissive.w);
    out.albedo = vec4<f32>(inst.albedo_emissive.xyz, extent);
    out.atm = inst.atm;
    out.sun = vec4<f32>(inst.sun.xyz, inst.lit);
    out.params = inst.params;
    return out;
}

// ---- Procedural noise on the sphere ----
//
// Everything is sampled at the body-fixed unit vector, in 3D: there is no
// texture, no seam and no pinching at the poles, and a body's pattern turns
// with it. The octave count follows the on-screen size, so a feature is
// never drawn smaller than about two pixels (no shimmer when zoomed out).

fn pcg3(v0: vec3<u32>) -> vec3<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// Hash of a lattice point, each component in [0, 1].
fn hash3(c: vec3<f32>) -> vec3<f32> {
    let h = pcg3(bitcast<vec3<u32>>(vec3<i32>(c)));
    return vec3<f32>(h) * (1.0 / 4294967295.0);
}

// Gradient noise, roughly in [-1, 1].
fn gnoise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let g000 = hash3(i) * 2.0 - 1.0;
    let g100 = hash3(i + vec3<f32>(1.0, 0.0, 0.0)) * 2.0 - 1.0;
    let g010 = hash3(i + vec3<f32>(0.0, 1.0, 0.0)) * 2.0 - 1.0;
    let g110 = hash3(i + vec3<f32>(1.0, 1.0, 0.0)) * 2.0 - 1.0;
    let g001 = hash3(i + vec3<f32>(0.0, 0.0, 1.0)) * 2.0 - 1.0;
    let g101 = hash3(i + vec3<f32>(1.0, 0.0, 1.0)) * 2.0 - 1.0;
    let g011 = hash3(i + vec3<f32>(0.0, 1.0, 1.0)) * 2.0 - 1.0;
    let g111 = hash3(i + vec3<f32>(1.0, 1.0, 1.0)) * 2.0 - 1.0;
    let n000 = dot(g000, f);
    let n100 = dot(g100, f - vec3<f32>(1.0, 0.0, 0.0));
    let n010 = dot(g010, f - vec3<f32>(0.0, 1.0, 0.0));
    let n110 = dot(g110, f - vec3<f32>(1.0, 1.0, 0.0));
    let n001 = dot(g001, f - vec3<f32>(0.0, 0.0, 1.0));
    let n101 = dot(g101, f - vec3<f32>(1.0, 0.0, 1.0));
    let n011 = dot(g011, f - vec3<f32>(0.0, 1.0, 1.0));
    let n111 = dot(g111, f - vec3<f32>(1.0, 1.0, 1.0));
    let x00 = mix(n000, n100, u.x);
    let x10 = mix(n010, n110, u.x);
    let x01 = mix(n001, n101, u.x);
    let x11 = mix(n011, n111, u.x);
    return 1.4 * mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

// Fractal sum of `oct` octaves, roughly in [-1, 1]. Each octave is turned
// and offset so the lattices do not line up.
fn fbm(p: vec3<f32>, oct: i32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    var q = p;
    for (var k = 0; k < oct; k++) {
        sum += amp * gnoise(q);
        norm += amp;
        q = vec3<f32>(0.80 * q.x - 0.60 * q.z, q.y, 0.60 * q.x + 0.80 * q.z) * 2.03
            + vec3<f32>(17.1, 3.7, 9.2);
        amp *= 0.5;
    }
    return sum / max(norm, 1e-4);
}

// Octaves whose finest feature (frequency `base` and up) stays above two
// pixels on a disc of `px_r` pixels.
fn octaves(px_r: f32, base: f32) -> i32 {
    return clamp(i32(log2(max(px_r, 1.0) / (2.0 * base))) + 1, 1, 7);
}

// Nearest jittered feature point of a unit lattice: x = distance, y = the
// point's hash, zw unused; `off` = offset from the point to `p`.
struct Cell {
    dist: f32,
    id: f32,
    off: vec3<f32>,
};

fn cell(p: vec3<f32>) -> Cell {
    let i = floor(p);
    let f = p - i;
    var best = Cell(8.0, 0.0, vec3<f32>(0.0));
    for (var z = -1; z <= 1; z++) {
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let o = vec3<f32>(f32(x), f32(y), f32(z));
                let h = hash3(i + o);
                let d = f - (o + 0.15 + 0.7 * h);
                let l = length(d);
                if l < best.dist {
                    best = Cell(l, h.x, d);
                }
            }
        }
    }
    return best;
}

// One crater field at frequency `scale` on the unit sphere `n`: returns the
// albedo factor in x and adds the slope of the crater's bowl and raised rim
// to `slope` (body frame, in units of the sphere's radius), so the lighting
// shows relief: shadowed bowls along the terminator, flat at full phase.
fn craters(n: vec3<f32>, scale: f32, density: f32, slope: ptr<function, vec3<f32>>) -> f32 {
    let c = cell(n * scale);
    let present = step(fract(c.id * 13.7), density);
    let r = 0.16 + 0.2 * fract(c.id * 7.3);
    let d = c.dist;
    // Height profile: a parabolic bowl to the rim, then a rim that falls away.
    var dh = 0.0;
    if d < r {
        dh = 2.0 * d / (r * r) * 0.35;
    } else if d < 1.6 * r {
        let x = (d - r) / (0.3 * r);
        dh = -0.35 * x * exp(-x * x) / (0.3 * r) * 0.5;
    }
    let dir = c.off / max(d, 1e-4);
    // dh/dd times the radial direction; the noise space is `scale` times the
    // sphere, so a slope there is `scale` times steeper on the sphere... but
    // a crater's depth also scales with its size, which cancels it.
    *slope += present * dh * dir * 0.6;
    let bowl = 1.0 - 0.18 * smoothstep(r, 0.3 * r, d);
    let rim = 1.0 + 0.12 * smoothstep(0.8 * r, r, d) * smoothstep(1.4 * r, r, d);
    return mix(1.0, bowl * rim, present);
}

// A surface sample: albedo, emitted light, ocean specularity and the slope
// to bend the normal by (body frame).
struct Surf {
    albedo: vec3<f32>,
    emit: vec3<f32>,
    spec: f32,
    slope: vec3<f32>,
};

fn belt_of(zone: vec3<f32>, warmth: f32) -> vec3<f32> {
    // Same factors as `surface::giant_belt`.
    return zone * mix(vec3<f32>(0.86, 0.88, 0.92), vec3<f32>(0.78, 0.60, 0.45), warmth);
}

// A storm oval of half-length `w` (radians of longitude) and half-height `h`
// centred at (lon0, lat0), 1 inside, soft edge.
fn oval(lon: f32, lat: f32, lon0: f32, lat0: f32, w: f32, h: f32) -> f32 {
    var dl = lon - lon0;
    dl = dl - 6.2831853 * round(dl / 6.2831853);
    let q = vec2<f32>(dl * cos(lat) / w, (lat - lat0) / h);
    return smoothstep(1.0, 0.55, length(q));
}

fn surf_rock(n: vec3<f32>, base: vec3<f32>, prm: vec4<f32>, s: vec3<f32>, px: f32) -> Surf {
    var slope = vec3<f32>(0.0);
    let o = octaves(px, 2.0);
    var a = base * (1.0 + 0.10 * fbm(n * 4.0 + s, o));
    // Maria: broad, darker basalt floods.
    let maria = smoothstep(0.05, 0.3, fbm(n * 1.1 + s * 1.7, min(o, 4)));
    a *= mix(1.0, 0.55, clamp(maria * prm.y * 2.5, 0.0, 1.0));
    var c = 1.0;
    c *= craters(n, 3.0, prm.x * 0.5, &slope);
    if px > 25.0 {
        c *= craters(n + s, 7.0, prm.x * 0.8, &slope);
    }
    if px > 60.0 {
        c *= craters(n - s, 17.0, prm.x, &slope);
    }
    if px > 150.0 {
        c *= craters(n * 1.3 + s, 41.0, prm.x, &slope);
    }
    return Surf(a * c, vec3<f32>(0.0), 0.0, slope);
}

fn surf_desert(n: vec3<f32>, base: vec3<f32>, prm: vec4<f32>, s: vec3<f32>, px: f32) -> Surf {
    var slope = vec3<f32>(0.0);
    let o = octaves(px, 1.5);
    let h = fbm(n * 1.5 + s, o);
    // Dark basaltic terrain against the bright dust, and a dust haze in the
    // fine detail.
    let dark = smoothstep(-0.08, 0.25, h) * prm.y;
    var a = base * mix(1.08, 0.58, dark) * (1.0 + 0.08 * fbm(n * 6.0 + s, o));
    var c = craters(n + s, 5.0, 0.45, &slope);
    if px > 60.0 {
        c *= craters(n, 13.0, 0.5, &slope);
    }
    a *= mix(1.0, c, 0.6);
    slope *= 0.5;
    // Polar caps, ragged at the edge.
    let lat = abs(n.z) + 0.05 * fbm(n * 7.0 + s, min(o, 5));
    let cap = smoothstep(prm.x - 0.01, prm.x + 0.02, lat);
    a = mix(a, vec3<f32>(0.95, 0.94, 0.92), cap);
    return Surf(a, vec3<f32>(0.0), 0.0, slope * (1.0 - cap));
}

fn surf_temperate(n: vec3<f32>, base: vec3<f32>, prm: vec4<f32>, s: vec3<f32>, px: f32) -> Surf {
    let o = octaves(px, 1.2);
    let p = n * 1.3 + s;
    // Domain warp gives the continents ragged, Earth-like coasts.
    let warp = vec3<f32>(fbm(p + vec3<f32>(5.2, 1.3, 2.8), 3), fbm(p + vec3<f32>(1.7, 9.2, 4.1), 3), 0.0)
        * 0.45;
    let h = fbm(p + warp, o);
    let sea = (prm.x - 0.5) * 0.55;
    let land = smoothstep(sea - 0.012, sea + 0.012, h);
    let depth = clamp((sea - h) * 5.0, 0.0, 1.0);
    let ocean = mix(vec3<f32>(0.05, 0.19, 0.33), vec3<f32>(0.015, 0.06, 0.17), depth);
    let elev = clamp((h - sea) * 3.0, 0.0, 1.0);
    let lat = abs(n.z);
    // Wetter continents grow green; the subtropics dry out (as on Earth).
    let moist = 0.5 + 0.6 * fbm(n * 2.6 + s * 1.3, max(o - 1, 1));
    let subtropic = smoothstep(0.18, 0.32, lat) * smoothstep(0.55, 0.42, lat);
    let veg = clamp(prm.w * moist * (1.0 - 0.7 * subtropic), 0.0, 1.0);
    // `base` is the bare land: tan rock, or dark basalt on a young world.
    var ground = mix(base, vec3<f32>(0.14, 0.26, 0.09), veg);
    ground = mix(ground, vec3<f32>(0.42, 0.39, 0.36), smoothstep(0.45, 0.85, elev));
    ground = mix(ground, vec3<f32>(0.93, 0.94, 0.96), smoothstep(0.82, 0.92, elev + 0.4 * lat));
    var a = mix(ocean, ground, land);
    // Ice caps: sea ice and land ice to the latitude the climate allows.
    let edge = prm.z + 0.05 * fbm(n * 4.0 + s, min(o, 4));
    let ice = smoothstep(edge - 0.015, edge + 0.015, lat);
    a = mix(a, vec3<f32>(0.92, 0.94, 0.97), ice);
    var spec = (1.0 - land) * (1.0 - ice);
    // Clouds: their own warped field, banded like an atmosphere's
    // circulation (bright along the equator and the storm tracks).
    let cp = n * 2.0 + s * 1.9;
    let cw = vec3<f32>(fbm(cp + vec3<f32>(3.1, 7.7, 1.1), 3), fbm(cp + vec3<f32>(8.3, 2.2, 6.6), 3), 0.0)
        * 0.8;
    let band = 0.10 * cos(n.z * 9.0);
    let cl = fbm(cp + cw, o) * 0.5 + 0.5 + band;
    let cover = smoothstep(1.0 - prm.y, 1.0 - prm.y + 0.22, cl);
    a = mix(a, vec3<f32>(0.96, 0.97, 0.98), cover);
    spec *= 1.0 - cover;
    return Surf(a, vec3<f32>(0.0), spec, vec3<f32>(0.0));
}

fn surf_snowball(n: vec3<f32>, base: vec3<f32>, prm: vec4<f32>, s: vec3<f32>, px: f32) -> Surf {
    let o = octaves(px, 1.5);
    // Pressure ridges and cracks in the ice sheet, bluer where it is clear.
    let ridge = 1.0 - abs(fbm(n * 2.5 + s, o));
    var a = base * (0.92 + 0.10 * fbm(n * 5.0 + s, o));
    a = mix(a, vec3<f32>(0.62, 0.76, 0.90), smoothstep(0.88, 0.97, ridge) * 0.6);
    let cl = fbm(n * 2.2 + s * 2.3, o) * 0.5 + 0.5;
    a = mix(a, vec3<f32>(0.97, 0.98, 0.99), smoothstep(1.0 - prm.y, 1.2 - prm.y, cl) * 0.8);
    return Surf(a, vec3<f32>(0.0), 0.0, vec3<f32>(0.0));
}

fn surf_cloudy(n: vec3<f32>, base: vec3<f32>, prm: vec4<f32>, emissive: f32, s: vec3<f32>, px: f32) -> Surf {
    let o = octaves(px, 1.5);
    // The super-rotating deck: streaks stretched along latitude circles, a
    // dark Y bending back from the equator, brighter polar collars.
    let lon = atan2(n.y, n.x);
    let q = vec3<f32>(n.x * 1.5, n.y * 1.5, n.z * 5.0) + s;
    let w = fbm(q * 0.7, 3);
    let streak = fbm(q + vec3<f32>(w, w, 0.0), o);
    let y = smoothstep(0.35, 0.0, abs(n.z - 0.35 * sin(lon + w)) * (1.0 - 0.5 * abs(n.z)));
    var a = base * (1.0 - prm.x * (0.5 + 0.5 * streak)) * (1.0 - 0.10 * y * prm.x * 6.0);
    a = mix(a, base * 1.05, smoothstep(0.75, 0.9, abs(n.z)) * 0.5);
    // A surface hot enough to glow lights the deck from below, dull red and
    // brightest where the cloud is thinnest (seen on the night side).
    let emit = vec3<f32>(0.9, 0.28, 0.08) * emissive * (0.35 + 0.45 * (1.0 - streak));
    return Surf(a, emit, 0.0, vec3<f32>(0.0));
}

// Distances to the nearest and second-nearest cell centre: F2 − F1 is small
// along the borders between cells, which draws a network of cracks.
fn cell2(p: vec3<f32>) -> vec2<f32> {
    let i = floor(p);
    let f = p - i;
    var d1 = 8.0;
    var d2 = 8.0;
    for (var z = -1; z <= 1; z++) {
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let o = vec3<f32>(f32(x), f32(y), f32(z));
                let l = length(f - (o + 0.15 + 0.7 * hash3(i + o)));
                if l < d1 {
                    d2 = d1;
                    d1 = l;
                } else if l < d2 {
                    d2 = l;
                }
            }
        }
    }
    return vec2<f32>(d1, d2);
}

// Molten rock: plates of dark quenched crust split by glowing cracks, which
// widen into open lava as the melt fraction `prm.x` rises, until the whole
// surface is a convecting magma ocean. `prm.z` is the glow temperature,
// 0 (~800 K, dull red) to 1 (~2400 K, yellow-white).
// `day` is 1 for a rotating world. On a locked one (55 Cnc e, K2-141 b) it
// falls from 1 under the star to 0 on the night side, where the magma
// freezes into dark crust: the open sea and the glow are the day side's.
fn surf_lava(n: vec3<f32>, base: vec3<f32>, prm: vec4<f32>, emissive: f32, day: f32, s: vec3<f32>, px: f32) -> Surf {
    let o = octaves(px, 2.0);
    let melt = prm.x * day;
    let heat = prm.z * mix(0.4, 1.0, day);
    let glow = mix(
        mix(vec3<f32>(0.55, 0.05, 0.01), vec3<f32>(1.0, 0.33, 0.05), smoothstep(0.0, 0.5, heat)),
        vec3<f32>(1.0, 0.72, 0.38),
        smoothstep(0.5, 1.0, heat)
    );
    // Plates drift and buckle: warp the cell lattice.
    let warp = vec3<f32>(fbm(n * 2.0 + s, 3), fbm(n * 2.0 - s, 3), fbm(n * 2.0 + s.yzx, 3)) * 0.35;
    let c1 = cell2((n + warp) * 5.0 + s);
    let w = 0.03 + 0.22 * melt;
    var crack = smoothstep(w, w * 0.2, c1.y - c1.x);
    if px > 50.0 {
        let c2 = cell2((n + warp * 0.6) * 16.0 - s);
        crack = max(crack, 0.7 * smoothstep(w * 0.7, w * 0.1, c2.y - c2.x));
    }
    // Open melt where the crust has foundered, more of it the hotter it is.
    let field = fbm(n * 1.4 + s * 0.7, min(o, 5));
    let thr = -0.55 + 1.3 * melt;
    let sea = smoothstep(thr - 0.12, thr + 0.12, -field) * step(0.02, melt);
    let molten = max(crack, sea);
    // Convection: hot upwellings at cell centres, cooler skins at their edges.
    let conv = 1.0 - 0.45 * smoothstep(0.1, 0.55, c1.x) * sea;
    let crust = base * (0.75 + 0.5 * fbm(n * 7.0 + s, o));
    // Crust next to a crack is still warm.
    let warm = smoothstep(w * 4.0, w, c1.y - c1.x) * (1.0 - molten);
    let a = mix(crust, vec3<f32>(0.18, 0.08, 0.04), molten);
    let bright = mix(0.35, 1.5, heat);
    let emit = glow * emissive * bright * (molten * conv + 0.12 * warm) * mix(0.15, 1.0, day);
    return Surf(a, emit, 0.0, vec3<f32>(0.0));
}

// A locked ocean world, sampled in the star-facing frame (n.x = cosine of
// the distance from the substellar point). `prm`: ice-edge cosine, cloud
// cover over the eye, ocean fraction (as `surf_temperate`). `base` is bare
// land. Open water under the star, ringed by broken sea ice, then ice to and
// past the terminator; a thick convective deck boils up over the eye.
fn surf_eyeball(n: vec3<f32>, base: vec3<f32>, prm: vec4<f32>, s: vec3<f32>, px: f32) -> Surf {
    let o = octaves(px, 1.2);
    let mu = n.x;
    let p = n * 1.3 + s;
    let warp = vec3<f32>(fbm(p + vec3<f32>(5.2, 1.3, 2.8), 3), fbm(p + vec3<f32>(1.7, 9.2, 4.1), 3), 0.0)
        * 0.45;
    let h = fbm(p + warp, o);
    let sea = (prm.z - 0.5) * 0.55;
    let land = smoothstep(sea - 0.012, sea + 0.012, h);
    let depth = clamp((sea - h) * 5.0, 0.0, 1.0);
    let ocean = mix(vec3<f32>(0.05, 0.19, 0.33), vec3<f32>(0.015, 0.06, 0.17), depth);
    var a = mix(ocean, base, land);
    // A ragged ice edge, with floes broken off it on the sunward side.
    let edge = prm.x + 0.08 * fbm(n * 3.0 + s, min(o, 5));
    let ice = smoothstep(edge + 0.03, edge - 0.03, mu);
    let floe = smoothstep(edge + 0.14, edge + 0.03, mu) * (1.0 - ice)
        * smoothstep(0.05, 0.35, fbm(n * 12.0 + s, o));
    let frozen = max(ice, 0.7 * floe);
    a = mix(a, vec3<f32>(0.90, 0.93, 0.96), frozen);
    var spec = (1.0 - land) * (1.0 - frozen);
    // Substellar convection: a thick, bright, cellular deck over the eye,
    // and scattered cloud elsewhere.
    let cl = fbm(n * 3.2 + s * 1.9, o) * 0.5 + 0.5;
    let core = smoothstep(0.25, 0.9, mu) * prm.y;
    let cover = max(smoothstep(0.6, 0.85, cl + 0.7 * core), 0.4 * smoothstep(0.72, 0.9, cl));
    a = mix(a, vec3<f32>(0.96, 0.97, 0.98), cover);
    spec *= 1.0 - cover;
    return Surf(a, vec3<f32>(0.0), spec, vec3<f32>(0.0));
}

fn surf_ice(n: vec3<f32>, base: vec3<f32>, prm: vec4<f32>, s: vec3<f32>, px: f32) -> Surf {
    var slope = vec3<f32>(0.0);
    let o = octaves(px, 2.0);
    var a = base * (1.0 + 0.12 * fbm(n * 3.0 + s, o));
    // Lineae: long reddish-brown ridges across a young ice shell (Europa).
    let l1 = 1.0 - abs(gnoise(n * 2.2 + s));
    let l2 = 1.0 - abs(gnoise(n * 5.1 - s));
    let l3 = 1.0 - abs(gnoise(n * 11.3 + s * 0.7));
    let lines = max(max(smoothstep(0.978, 0.996, l1), 0.8 * smoothstep(0.985, 0.998, l2)), 0.5 * smoothstep(0.99, 0.999, l3));
    // Mottled chaos terrain between them.
    let chaos = smoothstep(0.25, 0.5, fbm(n * 3.5 - s, min(o, 5)));
    a = mix(a, vec3<f32>(0.66, 0.52, 0.40), chaos * prm.z * 0.35);
    a = mix(a, vec3<f32>(0.58, 0.40, 0.28), lines * prm.z * 0.85);
    // Tholin stains far from the star, and bright nitrogen-ice plains
    // between them (Pluto).
    let t = smoothstep(-0.05, 0.3, fbm(n * 0.9 + s * 2.1, min(o, 5)));
    a = mix(a, vec3<f32>(0.62, 0.40, 0.26) * (0.85 + 0.3 * fbm(n * 4.0 + s, o)), t * prm.y);
    let plain = smoothstep(0.35, 0.45, fbm(n * 0.6 - s, 3));
    a = mix(a, vec3<f32>(0.94, 0.91, 0.86), plain * prm.y * 0.9);
    // An old, dirty surface is saturated with craters; a young one has few.
    let dens = 0.2 + 0.8 * prm.x;
    var c = craters(n, 4.0, dens * 0.6, &slope);
    if px > 40.0 {
        c *= craters(n + s, 10.0, dens, &slope);
    }
    if px > 100.0 {
        c *= craters(n - s, 25.0, dens, &slope);
    }
    // Fresh impacts dig up clean ice: bright craters on a dark surface.
    a *= mix(c, 2.0 - c, 0.6 * prm.x);
    return Surf(a, vec3<f32>(0.0), 0.0, slope * (1.0 - plain * prm.y));
}

fn surf_haze(n: vec3<f32>, base: vec3<f32>, s: vec3<f32>, px: f32) -> Surf {
    // An opaque haze: faint latitude bands and a darker polar hood.
    var a = base * (1.0 + 0.04 * sin(asin(clamp(n.z, -1.0, 1.0)) * 7.0 + s.x));
    a *= 1.0 - 0.12 * smoothstep(0.55, 0.85, n.z);
    a *= 1.0 + 0.03 * fbm(vec3<f32>(n.xy * 2.0, n.z * 8.0) + s, octaves(px, 2.0));
    return Surf(a, vec3<f32>(0.0), 0.0, vec3<f32>(0.0));
}

fn surf_volcanic(n: vec3<f32>, base: vec3<f32>, prm: vec4<f32>, emissive: f32, s: vec3<f32>, px: f32) -> Surf {
    let o = octaves(px, 2.0);
    var a = base * (0.9 + 0.2 * fbm(n * 4.0 + s, o));
    // Sulphur allotropes (orange-red) and white SO2 frost.
    a = mix(a, vec3<f32>(0.78, 0.44, 0.20), smoothstep(0.1, 0.4, fbm(n * 1.6 + s, o)) * 0.8);
    a = mix(a, vec3<f32>(0.93, 0.91, 0.82), smoothstep(0.25, 0.5, fbm(n * 2.1 - s, o)) * 0.7);
    // Paterae: dark calderas, some ringed by red plume deposits, the
    // active ones glowing.
    let c = cell(n * 5.0 + s);
    let r = 0.07 + 0.08 * fract(c.id * 5.7);
    let caldera = smoothstep(r, 0.6 * r, c.dist);
    let plume = smoothstep(4.0 * r, 2.5 * r, c.dist) * smoothstep(1.5 * r, 2.5 * r, c.dist)
        * step(0.6, fract(c.id * 3.1));
    a = mix(a, vec3<f32>(0.72, 0.28, 0.14), plume * 0.7);
    a = mix(a, vec3<f32>(0.12, 0.10, 0.08), caldera);
    let erupting = step(0.55, fract(c.id * 9.1));
    let emit = vec3<f32>(1.0, 0.45, 0.12) * smoothstep(0.5 * r, 0.15 * r, c.dist) * erupting * emissive * 2.0;
    return Surf(a, emit, 0.0, vec3<f32>(0.0));
}

fn surf_gas_giant(n: vec3<f32>, zone: vec3<f32>, prm: vec4<f32>, emissive: f32, seed: f32, s: vec3<f32>, px: f32) -> Surf {
    let o = octaves(px, 3.0);
    let lat = asin(clamp(n.z, -1.0, 1.0));
    let lon = atan2(n.y, n.x);
    // Zonal flow shears every structure along latitude circles: sample the
    // turbulence in a space stretched along the pole.
    let tq = vec3<f32>(n.x * 2.5, n.y * 2.5, n.z * 16.0) + s;
    let turb = fbm(tq, o);
    let fine = fbm(vec3<f32>(n.x * 6.0, n.y * 6.0, n.z * 45.0) + s * 1.7, o);
    // Belts and zones: a band pattern with uneven widths, its edges
    // pulled about by the turbulence.
    // Belts of uneven width: a warped primary pattern plus a finer one.
    let phase = lat * prm.y + 1.4 * sin(lat * 2.3 + seed * 6.28) + turb * 1.1;
    let bands = sin(phase) + 0.35 * sin(phase * 2.3 + seed * 3.1);
    let belt = belt_of(zone, prm.w);
    let k = clamp(prm.x * 1.3, 0.0, 1.0);
    var a = mix(zone, belt, smoothstep(-0.3, 0.6, bands) * k);
    a *= 1.0 + prm.x * 0.45 * fine;
    // Storms: a great oval in the southern tropics on some worlds, and white
    // ovals strung along the band edges.
    let big = step(0.45, prm.z) * smoothstep(0.45, 0.6, prm.x);
    let lon0 = seed * 6.28;
    let spot = oval(lon + 0.3 * turb, lat, lon0, -0.38, 0.30, 0.10) * big;
    let red = mix(vec3<f32>(0.78, 0.45, 0.32), zone * vec3<f32>(0.95, 0.9, 0.85), 1.0 - prm.w);
    a = mix(a, red, spot * 0.85);
    let wc = cell(vec3<f32>(n.x * 7.0, n.y * 7.0, n.z * 22.0) + s);
    let white = smoothstep(0.22, 0.1, wc.dist) * step(0.75, fract(wc.id * 7.7)) * k;
    a = mix(a, zone * 1.12 + 0.05, white * 0.7);
    // Polar regions: banding fades into a darker, bluer-grey haze.
    let polar = smoothstep(0.72, 0.95, abs(n.z));
    a = mix(a, zone * vec3<f32>(0.70, 0.73, 0.80), polar * 0.7);
    // A hot giant glows by its own heat, brighter in the belts.
    let emit = vec3<f32>(1.0, 0.32, 0.10) * emissive * (0.55 + 0.45 * smoothstep(-0.3, 0.6, bands));
    return Surf(a, emit, 0.0, vec3<f32>(0.0));
}

fn surf_ice_giant(n: vec3<f32>, base: vec3<f32>, prm: vec4<f32>, seed: f32, s: vec3<f32>, px: f32) -> Surf {
    let o = octaves(px, 3.0);
    let lat = asin(clamp(n.z, -1.0, 1.0));
    let lon = atan2(n.y, n.x);
    let turb = fbm(vec3<f32>(n.x * 2.0, n.y * 2.0, n.z * 12.0) + s, o);
    var a = base * (1.0 + prm.x * sin(lat * 6.0 + turb * 0.8));
    // Bright methane-ice clouds in streaks along the bands.
    let streak = fbm(vec3<f32>(n.x * 4.0, n.y * 4.0, n.z * 30.0) - s, o);
    a = mix(a, vec3<f32>(0.95, 0.97, 1.0), smoothstep(0.45, 0.7, streak) * 0.6);
    // A dark spot with bright companion clouds on some worlds (Neptune).
    let has = step(0.55, prm.y);
    let lon0 = seed * 6.28 + 1.0;
    let spot = oval(lon, lat, lon0, -0.35, 0.28, 0.12) * has;
    a = mix(a, base * 0.55, spot * 0.8);
    let comp = oval(lon, lat, lon0 + 0.05, -0.22, 0.25, 0.04) * has;
    a = mix(a, vec3<f32>(0.96, 0.97, 1.0), comp * 0.6);
    // A brighter haze cap over the summer pole (Uranus).
    a = mix(a, base * 1.15 + 0.05, smoothstep(0.6, 0.95, n.z) * 0.4);
    return Surf(a, vec3<f32>(0.0), 0.0, vec3<f32>(0.0));
}

fn surf_star(n: vec3<f32>, base: vec3<f32>, s: vec3<f32>, px: f32) -> Surf {
    // Granulation (convection cells) and supergranulation, then a few
    // sunspot groups. Only shown on a disc large enough to resolve them.
    let fade = smoothstep(30.0, 90.0, px);
    let g = 1.0 - abs(gnoise(n * 55.0 + s));
    let sg = fbm(n * 9.0 + s, 3);
    var a = base * (1.0 + fade * (0.07 * (g - 0.5) + 0.04 * sg));
    let c = cell(n * 7.0 + s);
    let spotted = step(0.8, fract(c.id * 4.7)) * smoothstep(0.75, 0.4, abs(n.z));
    let umbra = smoothstep(0.07, 0.04, c.dist);
    let penumbra = smoothstep(0.13, 0.08, c.dist);
    a *= 1.0 - fade * spotted * (0.35 * penumbra + 0.4 * umbra);
    return Surf(a, vec3<f32>(0.0), 0.0, vec3<f32>(0.0));
}

fn surface_at(kind: i32, locked: bool, n: vec3<f32>, in: VertexOut) -> Surf {
    let base = in.albedo.xyz;
    let prm = in.params;
    let seed = in.pole.w;
    let s = vec3<f32>(seed * 61.7, seed * 23.3 + 5.0, seed * 41.9 + 11.0);
    let px = in.local.z;
    let emissive = in.axis.w;
    switch kind {
        case SURF_ROCK: { return surf_rock(n, base, prm, s, px); }
        case SURF_DESERT: { return surf_desert(n, base, prm, s, px); }
        case SURF_TEMPERATE: { return surf_temperate(n, base, prm, s, px); }
        case SURF_SNOWBALL: { return surf_snowball(n, base, prm, s, px); }
        case SURF_CLOUDY: { return surf_cloudy(n, base, prm, emissive, s, px); }
        case SURF_LAVA: {
            // In the star frame on a locked world, n.x is the star's height.
            let day = select(1.0, smoothstep(-0.25, 0.45, n.x), locked);
            return surf_lava(n, base, prm, emissive, day, s, px);
        }
        case SURF_EYEBALL: { return surf_eyeball(n, base, prm, s, px); }
        case SURF_ICE: { return surf_ice(n, base, prm, s, px); }
        case SURF_HAZE: { return surf_haze(n, base, s, px); }
        case SURF_VOLCANIC: { return surf_volcanic(n, base, prm, emissive, s, px); }
        case SURF_GAS_GIANT: { return surf_gas_giant(n, base, prm, emissive, seed, s, px); }
        case SURF_ICE_GIANT: { return surf_ice_giant(n, base, prm, seed, s, px); }
        case SURF_STAR: { return surf_star(n, base, s, px); }
        default: { return Surf(in.color.xyz, vec3<f32>(0.0), 0.0, vec3<f32>(0.0)); }
    }
}

// Anti-aliased sphere. Colour is multiplied by alpha and ALPHA_BLENDING
// multiplies again (alpha^2 edge): intentional, see render.rs.
//
// The surface normal of the sphere facing the viewer is (local.x, local.y,
// -sqrt(1 - d^2)) in view space (z points into the screen). Top-down, the
// light vector lies in the screen plane (phase angle 90 deg), so exactly half
// of the disc is lit; a tilted view shows crescents and gibbous phases.
//
// A body more than a few pixels across shows its surface (`surface_at`) in
// its own rotating frame; an atmosphere brightens and tints the limb,
// softens and reddens the terminator, and shows as a thin halo past the
// limb that blazes when the body is backlit. Below a few pixels everything
// fades back to the flat colour, so a distant body reads exactly as before.
@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let lp = in.local.xy;
    let d = length(lp);
    let extent = in.albedo.w;
    if d > extent {
        discard;
    }
    let px_r = in.local.z;
    let code = i32(in.color.w + 0.5);
    let kind = code % LOCKED_CODE;
    let locked = code >= LOCKED_CODE;
    // Edge anti-aliasing about one and a half pixels wide, however large the
    // disc (a fixed fraction of the radius blurred big discs).
    let aa = clamp(1.5 / max(px_r, 1.0), 0.01, 0.15);
    let disc_a = smoothstep(1.0, 1.0 - aa, d);
    // Detail fades in over 3..10 px: below that a body is its flat colour.
    let detail = select(0.0, smoothstep(3.0, 10.0, px_r), kind != SURF_FLAT);
    let L = in.light.xyz;
    let lit = in.sun.w > 0.5;
    let sun = in.sun.xyz;
    let atm = in.atm;

    var col = vec3<f32>(0.0);
    if d < 1.0 {
        let dd = min(d, 0.9999);
        let nz = sqrt(max(1.0 - dd * dd, 0.0));
        var nv = vec3<f32>(lp, -nz);
        // Body-fixed frame: e1 = the turning axis, e2 = pole x e1, e3 = pole.
        let e3 = normalize(in.pole.xyz);
        let e1 = normalize(in.axis.xyz - e3 * dot(in.axis.xyz, e3));
        let e2 = cross(e3, e1);
        let nb = vec3<f32>(dot(nv, e1), dot(nv, e2), dot(nv, e3));
        var sf = Surf(in.color.xyz, vec3<f32>(0.0), 0.0, vec3<f32>(0.0));
        // A locked world's day/night pattern is fixed to the star, not to
        // the turning body: sample it in a frame whose x axis is the star
        // (so n.x is the cosine of the distance from the substellar point)
        // and whose z axis is the pole, made perpendicular to it.
        let star_frame = locked && lit && (kind == SURF_EYEBALL || kind == SURF_LAVA);
        var ns = nb;
        if star_frame {
            var z = e3 - L * dot(e3, L);
            if dot(z, z) < 1e-6 {
                z = e1 - L * dot(e1, L);
            }
            z = normalize(z);
            ns = vec3<f32>(dot(nv, L), dot(nv, cross(z, L)), dot(nv, z));
        }
        if detail > 0.001 {
            sf = surface_at(kind, star_frame, ns, in);
        }
        // A locked hot giant is hottest under its star: its glow is
        // brightest on the day side and dimmer across the night.
        if locked && lit && (kind == SURF_GAS_GIANT || kind == SURF_ICE_GIANT) {
            sf.emit *= 0.3 + 0.9 * smoothstep(-0.6, 0.8, dot(nv, L));
        }
        let albedo = mix(in.color.xyz, sf.albedo, detail);
        // Relief bends the normal (craters).
        let tb = sf.slope - nb * dot(sf.slope, nb);
        let bent = normalize(nv - (tb.x * e1 + tb.y * e2 + tb.z * e3) * detail);

        if lit {
            let ndl_geo = dot(nv, L);
            let ndl = dot(bent, L);
            let mu0 = max(ndl, 0.0);
            // Airless regolith scatters by Lommel-Seeliger (a full moon looks
            // flat, not like a shaded ball); atmospheres and clouds are
            // closer to Lambert, and a thick one wraps light past the
            // terminator.
            // A desert under thick air (a dry world) scatters like a cloudy
            // one; Mars's thin air leaves its dust airless.
            let airless = kind == SURF_ROCK || kind == SURF_ICE || kind == SURF_VOLCANIC
                || kind == SURF_LAVA || (kind == SURF_DESERT && atm.w < 0.4);
            let ls = 2.0 * mu0 / (mu0 + nz + 0.05);
            let wrap = atm.w * 0.35;
            let lambert = max((ndl + wrap) / (1.0 + wrap), 0.0);
            var diff = select(lambert, mix(lambert, ls * 0.55, 0.7), airless);
            // Giants darken toward the limb (the cloud deck is seen through
            // more haze there).
            if kind == SURF_GAS_GIANT || kind == SURF_ICE_GIANT {
                diff *= pow(max(nz, 0.0), 0.35);
            }
            // Light that crosses a lot of air near the terminator is reddened.
            let twilight = smoothstep(0.3, 0.0, ndl_geo) * smoothstep(-0.15, 0.05, ndl_geo);
            let tint = mix(vec3<f32>(1.0), vec3<f32>(1.0, 0.62, 0.38), twilight * atm.w * 0.8);
            var c = albedo * sun * tint * diff * 1.12;
            // Sun glint on open water.
            let h = normalize(L + vec3<f32>(0.0, 0.0, -1.0));
            let glint = pow(max(dot(nv, h), 0.0), 90.0) * sf.spec * step(0.0, ndl_geo);
            c += sun * glint * 0.9 * detail;
            // Air glows at the limb on the day side, and veils the surface
            // there: the blue edge of the Earth, Titan's orange rim.
            let day = smoothstep(-0.2, 0.35, ndl_geo);
            let limb_air = pow(1.0 - nz, 2.2) * atm.w * detail;
            c = mix(c, atm.xyz * sun * day * 0.9, clamp(limb_air, 0.0, 0.85));
            c += atm.xyz * sun * atm.w * 0.06 * day * detail;
            // A faint floor for scattered light on the night side.
            c += albedo * 0.012;
            // Below a few pixels the old flat dot (and its old shading).
            let flat_shade = 0.04 + 1.15 * pow(max(ndl_geo, 0.0), 0.8);
            let simple = in.color.xyz * flat_shade;
            col = mix(mix(in.color.xyz, simple, in.light.w), c, detail * in.light.w);
            if detail < 0.001 {
                col = mix(in.color.xyz, simple, in.light.w);
            }
            // Thermal glow is not lit: it shows on the night side.
            col += sf.emit * detail;
        } else {
            // Self-luminous: limb darkening I = 1 - u (1 - mu). Cool red stars
            // darken more (u ~ 0.7) than hot blue ones (u ~ 0.35); the
            // blue/red ratio of the colour stands in for temperature.
            let mu = nz;
            let base = in.color.xyz;
            let u = clamp(0.85 - 0.5 * (base.b / max(base.r, 0.05)), 0.35, 0.75);
            let limb = mix(1.0, 1.0 - u * (1.0 - mu), in.local.w);
            col = albedo * limb + sf.emit * detail;
        }
    }

    // The halo past the limb: air seen edge-on, lit where the sun is behind
    // that limb and blazing in a ring when the body is backlit.
    var halo_a = 0.0;
    if lit && atm.w > 0.0 && extent > 1.0 && d > 1.0 - aa {
        let h = clamp((d - 1.0) / (extent - 1.0), 0.0, 1.0);
        let dens = exp(-h * 3.5) * (1.0 - h) * (1.0 - h);
        let rim = vec3<f32>(lp / max(d, 1e-4), 0.0);
        let side = smoothstep(-0.35, 0.3, dot(rim, L));
        let back = pow(max(L.z, 0.0), 6.0) * 1.5;
        halo_a = clamp(atm.w * dens * (side + back) * detail * in.light.w, 0.0, 1.0);
    }
    let halo = atm.xyz * sun;
    // Disc over halo.
    let a = disc_a + halo_a * (1.0 - disc_a);
    if a <= 0.0 {
        discard;
    }
    let rgb = (col * disc_a + halo * halo_a * (1.0 - disc_a)) / max(a, 1e-4);
    return vec4<f32>(rgb * a, a);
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
    @location(7) light: vec3<f32>,
    // Planet radius, structure seed, glow flag, lit flag.
    @location(8) extra: vec4<f32>,
    // In-plane axes (azimuth runs from u toward v, the orbital sense) and
    // the orbital angle of the outer edge.
    @location(9) axis_u: vec3<f32>,
    @location(10) turn: f32,
    @location(11) axis_v: vec3<f32>,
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
    @location(8) @interpolate(flat) light: vec3<f32>,
    @location(9) @interpolate(flat) extra: vec4<f32>,
    // Radial pixels across the ring: ringlets need a few to show.
    @location(10) @interpolate(flat) px_w: f32,
    @location(11) @interpolate(flat) axis_u: vec3<f32>,
    @location(12) @interpolate(flat) axis_v: vec3<f32>,
    @location(13) @interpolate(flat) turn: f32,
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
    out.light = rot_dir(inst.light);
    out.extra = inst.extra;
    out.px_w = (inst.r_out - inst.r_in) * camera.zoom;
    out.axis_u = rot_dir(inst.axis_u);
    out.axis_v = rot_dir(inst.axis_v);
    out.turn = inst.turn;
    return out;
}

// Radial optical-depth profile of an icy ring at fractional radius `u`
// (0 inner edge, 1 outer), relative to its mean: a faint inner ring, a dense main ring, a division
// cleared by a resonance, a moderate outer ring with a narrow gap, and fine
// ringlets throughout (density waves). Generic and seeded, so every ringed
// world gets the structure a real massive ring has without a per-planet map.
// `fine` fades the ringlets out when they would be under a pixel.
fn ring_profile(u: f32, seed: f32, fine: f32) -> f32 {
    let g = 0.56 + 0.12 * seed;
    // Relative to the mean τ: a thin inner ring (C), a dense main ring (B)
    // that is nearly opaque, and a thinner outer ring (A).
    let inner = mix(0.12, 1.8, smoothstep(0.08, 0.3, u));
    let outer = mix(1.0, 0.35, smoothstep(g - 0.02, g + 0.04, u));
    let division = 1.0 - 0.94 * smoothstep(0.035, 0.012, abs(u - g));
    let gap = 1.0 - 0.85 * smoothstep(0.006, 0.002, abs(u - (0.88 + 0.06 * seed)));
    let rings = 1.0 + fine * (0.35 * gnoise(vec3<f32>(u * 70.0, seed * 13.0, 0.5))
        + 0.25 * gnoise(vec3<f32>(u * 260.0, seed * 7.0, 2.5)));
    let edge = smoothstep(0.0, 0.015, u) * smoothstep(1.0, 0.985, u);
    return max(inner * outer * division * gap * rings * edge, 0.0);
}

// Clumps along one ringlet: noise around the circle, carried round by the
// ringlet's orbit. `j` names the ringlet, `psi` is the azimuth in its
// co-orbiting frame, `freq` how many clumps fit in a turn.
fn ringlet_clumps(j: f32, psi: f32, freq: f32, seed: f32) -> f32 {
    let q = vec3<f32>(cos(psi) * freq, sin(psi) * freq, j * 1.37 + seed * 11.0);
    return gnoise(q);
}

// How the optical depth varies around the ring at fractional radius `u`.
// Each ringlet turns rigidly at the Keplerian rate of its centre, ω ∝ r^-1.5,
// so the inner ones overtake the outer ones and the clumps visibly orbit and
// shear apart; quantising by ringlet stops the shear from winding the
// pattern into ever-finer spirals.
fn ring_azimuthal(u: f32, phi: f32, r_in: f32, r_out: f32, turn: f32, seed: f32, fine: f32) -> f32 {
    // Broad clumps in ~30 ringlets, cross-faded at their edges.
    let n1 = 30.0;
    let x1 = u * n1;
    let j1 = floor(x1);
    let a0 = turn * pow(r_out / mix(r_in, r_out, (j1 + 0.5) / n1), 1.5);
    let a1 = turn * pow(r_out / mix(r_in, r_out, (j1 + 1.5) / n1), 1.5);
    let c0 = ringlet_clumps(j1, phi - a0, 3.5, seed);
    let c1 = ringlet_clumps(j1 + 1.0, phi - a1, 3.5, seed);
    let broad = mix(c0, c1, smoothstep(0.75, 1.0, fract(x1)));
    // Fine clumps (self-gravity wakes) in ~150 ringlets once resolved.
    let n2 = 150.0;
    let j2 = floor(u * n2);
    let a2 = turn * pow(r_out / mix(r_in, r_out, (j2 + 0.5) / n2), 1.5);
    let fine_c = ringlet_clumps(j2 + 500.0, phi - a2, 14.0, seed);
    let coarse_vis = 0.5 + 0.5 * fine;
    return max(1.0 + 0.30 * broad * coarse_vis + 0.35 * fine_c * fine, 0.0);
}

// A ring is a sheet of ice particles: its opacity is 1 − exp(−τ/μ) for the
// local optical depth τ seen at the slant μ = |cos| of the view angle, so it
// thickens toward edge-on. The lit face reflects sunlight; from the unlit face
// only light diffusing through shows, so dense parts go dark and thin ones
// glow — as in Cassini's views from the shadowed side. The planet's shadow
// falls across the ring behind it.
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
    let glow = in.extra.z > 0.5;
    let width = in.r_out - in.r_in;
    let u = (rad - in.r_in) / max(width, 1e-6);
    let fine = smoothstep(150.0, 600.0, in.px_w);
    var tau0 = -log(max(1.0 - in.opacity, 1e-4));
    var color = in.color;
    if glow {
        // The impact melt disk: soft edges, denser and hotter inward (its
        // photosphere is ~2000 K at the inner edge and cooler out), and
        // sheared, orbiting streaks of melt and vapour.
        let e = max(width * 0.03, 1e-5);
        tau0 *= smoothstep(in.r_in, in.r_in + e, rad) * (1.0 - smoothstep(in.r_out - e, in.r_out, rad));
        tau0 *= mix(1.6, 0.35, u);
        let phi = atan2(dot(p, in.axis_v), dot(p, in.axis_u));
        let streak = ring_azimuthal(u, phi, in.r_in, in.r_out, in.turn, 0.37, 1.0);
        tau0 *= streak;
        let hot = mix(vec3<f32>(1.25, 1.05, 0.8), vec3<f32>(0.85, 0.42, 0.18), smoothstep(0.0, 0.9, u));
        color = color * hot * (0.55 + 0.45 * streak);
    } else {
        tau0 *= ring_profile(u, in.extra.y, fine);
        let phi = atan2(dot(p, in.axis_v), dot(p, in.axis_u));
        tau0 *= ring_azimuthal(u, phi, in.r_in, in.r_out, in.turn, in.extra.y, fine);
        // Dusty, darker inner ring; cleaner ice outward.
        color *= mix(0.72, 1.05, smoothstep(0.05, 0.35, u)) * mix(1.0, 0.93, smoothstep(0.6, 0.75, u));
    }
    let mu = max(abs(in.normal.z), 0.02);
    let alpha = (1.0 - exp(-tau0 / mu)) * 0.95;
    if (alpha < 0.003) {
        discard;
    }
    var rgb = color;
    if !glow && in.extra.w > 0.5 {
        let L = in.light;
        // The face toward the camera (view z points into the screen).
        let face = select(in.normal, -in.normal, in.normal.z > 0.0);
        let mu_s = abs(dot(in.normal, L));
        let lit_face = dot(face, L) > 0.0;
        let reflected = color * (0.25 + 0.95 * sqrt(mu_s));
        // Light diffusing through to the unlit face peaks at τ ~ 1.
        let through = color * 3.0 * (1.0 - exp(-tau0)) * exp(-tau0) * (0.4 + mu_s);
        rgb = select(through, reflected, lit_face);
        // Planet shadow: the ray toward the star from this point passes
        // through the planet.
        let R = in.extra.x;
        let b = dot(p, L);
        let perp = sqrt(max(dot(p, p) - b * b, 0.0));
        let shadow = select(0.0, smoothstep(R * 1.01, R * 0.97, perp), b < 0.0);
        rgb *= 1.0 - 0.94 * shadow;
    }
    return vec4<f32>(rgb * alpha, alpha);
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
