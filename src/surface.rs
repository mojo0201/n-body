//! What a body's surface looks like: the physical state of a planet, reduced
//! to the handful of numbers the body shader draws it from.
//!
//! The renderer used to give every planet one flat colour from its
//! equilibrium temperature, which made Mars a frozen blue-white and Io the
//! same colour as Callisto. Here the look follows the climate model
//! (`physics::planet_climate`): an airless rock is grey and cratered, a thin
//! atmosphere leaves an oxidised desert with polar caps, a temperate
//! atmosphere gets oceans, continents and clouds, a runaway greenhouse a
//! featureless cloud deck, a tidally heated moon sulphur volcanism, and a
//! giant the cloud bands of its Sudarsky class. Every choice is made from
//! state the simulation already has — mass, density, class, climate, tidal
//! heat — plus a per-body seed for the variety two similar worlds would show,
//! so a generated system gets the same treatment as the Solar System.
//!
//! `SurfaceLook::mean` is the disc-averaged colour. It is what `body_color`
//! returns, so a body too small to show its surface (and its trail, orbit line
//! and list swatch) is the colour its surface averages to.

use crate::physics::{self, Atmosphere, Bodies, BodyClass, BodyKind, BodyOrigin};

/// The surface model the shader draws. The discriminants are the shader's
/// `kind` codes (`render.wgsl`, `SURF_*`); keep the two in step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Surface {
    /// No procedural surface: comets, interstellar objects, remnants.
    Flat = 0,
    /// Airless rock: cratered regolith with darker maria (Mercury, the Moon,
    /// asteroids).
    Rock = 1,
    /// Thin atmosphere over oxidised dust, with polar caps (Mars).
    Desert = 2,
    /// Liquid oceans, continents, clouds and ice caps (Earth).
    Temperate = 3,
    /// An atmosphere frozen over: ice sheets to the equator.
    Snowball = 4,
    /// A runaway greenhouse: an unbroken cloud deck (Venus).
    Cloudy = 5,
    /// A molten surface: dark crust broken by glowing lava.
    Lava = 6,
    /// An ice crust: lineae, craters and, far out, tholin stains (Europa,
    /// Callisto, Pluto).
    Ice = 7,
    /// An icy world under a thick organic haze (Titan).
    Haze = 8,
    /// Tidally driven sulphur volcanism (Io).
    Volcanic = 9,
    /// Gas giant (and brown dwarf) cloud bands.
    GasGiant = 10,
    /// Ice giant or sub-Neptune: a methane-blue haze with faint bands.
    IceGiant = 11,
    /// A stellar photosphere: granulation under limb darkening.
    Star = 12,
    /// A tidally locked ocean world: ice everywhere but an open sea under the
    /// star, with a convective cloud deck over it (Proxima b, TRAPPIST-1 e in
    /// the global climate models). Drawn in the star-facing frame.
    Eyeball = 13,
}

/// Added to the shader's surface code when the body keeps one face to its
/// star (`SurfaceLook::locked`). The shader splits it off again.
pub const LOCKED_CODE: u32 = 32;

/// The look of one body. Colours are linear-ish sRGB albedos in `0..1`, as
/// the rest of the renderer uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceLook {
    pub surface: Surface,
    /// The surface's main colour (the shader derives the others from it).
    pub albedo: [f32; 3],
    /// Disc-averaged colour: what a body too small to resolve shows.
    pub mean: [f32; 3],
    /// Atmosphere colour and strength (0 = airless).
    pub atm: [f32; 4],
    /// Height of the visible atmosphere above the surface, in body radii.
    pub atm_height: f32,
    /// Thermal glow, 0..1: lava, a hot Jupiter's night side, a brown dwarf.
    pub emissive: f32,
    /// Per-surface parameters; see each constructor.
    pub params: [f32; 4],
    /// One face is always toward the star: the eyeball and molten-dayside
    /// patterns are drawn relative to the star, and a hot giant glows
    /// brightest on its day side.
    pub locked: bool,
}

/// A per-body number in `[0, 1)` from its id, so two worlds of the same kind
/// differ, and one world looks the same every frame and after a reload.
pub fn seed_of(id: u64) -> f32 {
    // splitmix64 finaliser.
    let mut z = id.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 40) as f32 / (1u64 << 24) as f32
}

/// A second independent number from the same seed.
fn seed2(s: f32, k: u32) -> f32 {
    seed_of(((s * 16_777_216.0) as u64) ^ ((k as u64) << 32))
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn mul3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

fn smooth(e0: f64, e1: f64, x: f64) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    (t * t * (3.0 - 2.0 * t)) as f32
}

/// Belt colour of a gas giant's zone colour `zone`: warm (brown) belts for
/// the ammonia-cloud class, plain darker ones otherwise. The shader uses the
/// same factors (`belt_of`).
pub fn giant_belt(zone: [f32; 3], warmth: f32) -> [f32; 3] {
    let warm = [0.78, 0.60, 0.45];
    let cool = [0.86, 0.88, 0.92];
    mul3(zone, mix3(cool, warm, warmth))
}

const NO_ATM: [f32; 4] = [0.0; 4];

impl SurfaceLook {
    fn plain(surface: Surface, albedo: [f32; 3]) -> Self {
        Self {
            surface,
            albedo,
            mean: albedo,
            atm: NO_ATM,
            atm_height: 0.0,
            emissive: 0.0,
            params: [0.0; 4],
            locked: false,
        }
    }

    /// Airless rock. `params`: crater density, maria contrast.
    fn rock(albedo: [f32; 3], seed: f32, age_gyr: f64) -> Self {
        let mut l = Self::plain(Surface::Rock, albedo);
        // Maria are basalt that welled up into the big basins hundreds of
        // millions of years after the crust formed (the Moon's are 3–3.9 Gyr
        // old): a young world shows only its bright primordial crust.
        let maria = smooth(0.3, 1.0, age_gyr);
        // Craters accumulate: a crust a few tens of Myr old has far fewer.
        let cratering = 0.35 + 0.65 * smooth(0.02, 0.6, age_gyr);
        l.params = [
            (0.6 + 0.4 * seed2(seed, 1)) * cratering,
            (0.2 + 0.25 * seed2(seed, 2)) * maria,
            0.0,
            0.0,
        ];
        // Maria darken about a fifth of the disc by their contrast.
        l.mean = mix3(albedo, mul3(albedo, [0.7, 0.7, 0.7]), 0.2 * l.params[1]);
        l
    }

    /// Ice crust. `params`: dirt (0 clean Europa .. 1 Callisto), tholin
    /// staining, lineae strength.
    fn ice(seed: f32, t_eq: f64, tidal_frac: f64) -> Self {
        let clean = [0.86, 0.85, 0.80];
        let dirty = [0.42, 0.38, 0.33];
        // Tidal flexing resurfaces the shell (Europa): clean ice crossed by
        // lineae. Without it, infalling dust and impacts darken an old crust
        // (Callisto); the seed spreads how far that has gone.
        let resurfaced = smooth(0.0002, 0.001, tidal_frac);
        let dirt = (0.3 + 0.6 * seed2(seed, 3)) * (1.0 - resurfaced);
        // Methane frost turns to red-brown tholins under UV far from the star.
        let tholin = smooth(90.0, 40.0, t_eq) * (0.4 + 0.6 * seed2(seed, 4));
        let albedo = mix3(clean, dirty, dirt);
        let mut l = Self::plain(Surface::Ice, albedo);
        l.params = [dirt, tholin, resurfaced * (0.6 + 0.4 * seed2(seed, 5)), 0.0];
        l.mean = mix3(albedo, [0.66, 0.44, 0.30], 0.35 * tholin);
        l
    }

    /// Gas giant zones. `params`: band contrast, band count, storm chance,
    /// belt warmth.
    fn gas_giant(zone: [f32; 3], t_eq: f64, seed: f32) -> Self {
        // The ammonia-cloud class (below ~150 K) has the brown belts; a
        // colder deck sits under more haze and is muted (Saturn against
        // Jupiter). Water clouds and the clear classes are paler still.
        let warmth = smooth(250.0, 150.0, t_eq);
        let contrast = if t_eq < 150.0 {
            0.12 + 0.58 * smooth(80.0, 115.0, t_eq)
        } else {
            0.18
        };
        let mut l = Self::plain(Surface::GasGiant, zone);
        l.params = [
            contrast,
            14.0 + 8.0 * seed2(seed, 6),
            seed2(seed, 7),
            warmth,
        ];
        l.mean = mix3(zone, giant_belt(zone, warmth), 0.4 * contrast);
        l.atm = [zone[0], zone[1], zone[2], 0.25];
        l.atm_height = 0.012;
        l
    }

    /// Ice giant. `params`: band contrast, dark-spot chance.
    fn ice_giant(seed: f32, t_eq: f64) -> Self {
        // Uranus's haze-muted cyan to Neptune's slightly bluer tone: a colder
        // world has a thinner haze over its methane absorption. The two are
        // close in true colour (Irwin et al. 2024); Neptune's familiar deep
        // blue is the contrast stretch of the Voyager 2 images.
        let t = (0.85 * smooth(58.0, 46.0, t_eq) + 0.15 * seed2(seed, 8)).clamp(0.0, 1.0);
        let albedo = mix3([0.62, 0.82, 0.86], [0.50, 0.70, 0.88], t);
        let mut l = Self::plain(Surface::IceGiant, albedo);
        l.params = [0.05 + 0.12 * t, seed2(seed, 9), 0.0, 0.0];
        l.atm = [0.70, 0.88, 1.00, 0.45];
        l.atm_height = 0.02;
        l
    }
}

/// Mean colour of a temperate world: clouds over ocean and land, under a
/// little blue scattered light.
fn temperate_mean(ocean: f32, cloud: f32, veg: f32, cap: f32, bare: [f32; 3]) -> [f32; 3] {
    let sea = [0.03, 0.10, 0.25];
    let land = mix3(bare, [0.20, 0.30, 0.13], veg);
    let ice = [0.92, 0.94, 0.97];
    // `cap` is the sine of the cap edge latitude: the cap covers 1 − cap of
    // the sphere's area.
    let surf = mix3(mix3(land, sea, ocean), ice, (1.0 - cap).clamp(0.0, 1.0));
    let lit = mix3(surf, [0.95, 0.96, 0.98], cloud);
    mix3(lit, [0.35, 0.55, 1.0], 0.12)
}

/// The look of body `i`. Every kind is covered: stars and brown dwarfs get a
/// photosphere or bands, planets a climate-driven surface, small bodies rock
/// or ice by class, and the categories the UI marks by colour (comets,
/// interstellar objects, rogues, Damocloids) a flat colour.
pub fn surface_look(b: &Bodies, i: usize) -> SurfaceLook {
    let seed = seed_of(b.id[i]);
    match b.kind[i] {
        BodyKind::Star => SurfaceLook::plain(Surface::Star, star_color(b, i)),
        BodyKind::BrownDwarf => {
            // Brown dwarfs are banded like giants and glow by their own heat.
            // Their clouds are silicate and iron condensates (L) or clear (T),
            // never Jupiter's brown ammonia belts: the bands are only darker
            // and brighter stripes of the dwarf's own colour (Apai et al.
            // 2017's banded variability).
            let c = crate::render::base_color(b, i);
            let mut l = SurfaceLook::gas_giant(c, 1000.0, seed);
            l.params[0] = 0.3;
            l.params[3] = 0.0;
            l.emissive = 1.0;
            l.mean = c;
            l.atm = NO_ATM;
            l
        }
        BodyKind::WhiteDwarf | BodyKind::NeutronStar | BodyKind::BlackHole => {
            SurfaceLook::plain(Surface::Flat, crate::render::base_color(b, i))
        }
        BodyKind::Planet | BodyKind::DwarfPlanet => planet_look(b, i, seed),
    }
}

fn star_color(b: &Bodies, i: usize) -> [f32; 3] {
    crate::render::base_color(b, i)
}

fn planet_look(b: &Bodies, i: usize, seed: f32) -> SurfaceLook {
    let origin = b.origin[i];
    // Categories the UI identifies by a fixed colour keep it.
    if origin.has_coma()
        || matches!(
            origin,
            BodyOrigin::InterstellarComet
                | BodyOrigin::Interstellar
                | BodyOrigin::RoguePlanet
                | BodyOrigin::Damocloid
        )
    {
        return SurfaceLook::plain(Surface::Flat, crate::render::base_color(b, i));
    }
    // Small bodies: airless rock or ice by composition. Their climate is
    // never anything else, and a belt can hold a quarter of a million of them,
    // so they skip the climate model.
    let full_body = matches!(
        origin,
        BodyOrigin::Spawned | BodyOrigin::IrregularMoon | BodyOrigin::MoonEmbryo
    );
    if !full_body {
        return impact_heated(b, i, seed, small_body_look(b, i, seed));
    }
    let m = b.m[i];
    let rho = b.bulk_density[i];
    let giant = m > 10.0 && rho < 2.5;
    // A mini-Neptune's hydrogen envelope hides any surface: drawn as a small
    // ice giant (K2-18 b, GJ 1214 b), not a rocky world.
    let sub_neptune = !giant && m >= 2.0 && rho < 2.2;
    let Some(pc) = physics::planet_climate(b, i) else {
        // No host to judge by (a rogue, or before the parent cache is built):
        // fall back on composition.
        let look = if giant && m >= 50.0 {
            SurfaceLook::gas_giant([0.80, 0.72, 0.58], 100.0, seed)
        } else if giant || sub_neptune {
            SurfaceLook::ice_giant(seed, 40.0)
        } else {
            small_body_look(b, i, seed)
        };
        return impact_heated(b, i, seed, look);
    };
    let c = pc.climate;
    let t_eq = physics::equilibrium_temp(pc.flux_s);
    // An unset age (a hand-built star) reads as a mature system.
    let age = if pc.host_age_gyr > 0.0 {
        pc.host_age_gyr
    } else {
        MATURE_AGE_GYR
    };
    let t = c.t_surface;
    let look = if c.atmosphere == Atmosphere::Giant || sub_neptune {
        if m >= 50.0 {
            giant_look(b, i, t_eq, seed)
        } else if t_eq > 900.0 {
            // A hot Neptune loses the methane blue: its clouds are the clear
            // or alkali classes of the giants.
            giant_look(b, i, t_eq, seed)
        } else if t_eq > SUB_NEPTUNE_HAZE_T_EQ {
            // A warm, metal-rich envelope makes photochemical haze that hides
            // the methane band: a featureless pale deck (GJ 1214 b's flat
            // transmission spectrum).
            let mut l = SurfaceLook::plain(Surface::Haze, [0.80, 0.76, 0.68]);
            l.atm = [0.88, 0.84, 0.76, 0.5];
            l.atm_height = 0.04;
            l
        } else {
            SurfaceLook::ice_giant(seed, t_eq)
        }
    } else if c.atmosphere == Atmosphere::Runaway {
        // Sulphuric-acid cloud deck: cream and almost featureless in visible
        // light. The dark Y and streaks of the familiar images are an
        // ultraviolet absorber, a few per cent at most at visible wavelengths.
        let mut l = SurfaceLook::plain(Surface::Cloudy, [0.93, 0.85, 0.66]);
        l.params = [0.03 + 0.02 * seed2(seed, 10), 0.0, 0.0, 0.0];
        l.mean = mix3(l.albedo, [0.80, 0.70, 0.50], 0.1);
        l.atm = [1.0, 0.92, 0.72, 0.7];
        l.atm_height = 0.035;
        // A surface hot enough to glow shows through on the night side.
        l.emissive = smooth(900.0, 1600.0, t) * 0.5;
        l
    } else if t > 1000.0 && matches!(c.atmosphere, Atmosphere::None | Atmosphere::Thin) {
        lava_look(t, seed)
    } else if pc.tidal_frac > VOLCANIC_TIDAL_FRAC
        && matches!(c.atmosphere, Atmosphere::None | Atmosphere::Thin)
    {
        // Io: tidal heat resurfaces it with sulphur. `params`: activity.
        let mut l = SurfaceLook::plain(Surface::Volcanic, [0.86, 0.78, 0.42]);
        let activity = smooth(
            VOLCANIC_TIDAL_FRAC,
            10.0 * VOLCANIC_TIDAL_FRAC,
            pc.tidal_frac,
        );
        l.params = [activity, 0.0, 0.0, 0.0];
        l.mean = mix3(l.albedo, [0.70, 0.45, 0.22], 0.25);
        l.emissive = 0.6 * activity;
        l
    } else if b.class[i] == BodyClass::Icy
        && c.atmosphere == Atmosphere::Full
        && (HAZE_MIN_T_EQ..HAZE_MAX_T_EQ).contains(&t_eq)
    {
        // Titan: methane photochemistry makes an orange haze that hides the
        // surface.
        let mut l = SurfaceLook::plain(Surface::Haze, [0.84, 0.58, 0.28]);
        l.atm = [0.95, 0.72, 0.40, 0.8];
        l.atm_height = 0.10;
        l
    } else if b.class[i] == BodyClass::Icy
        && c.atmosphere == Atmosphere::Full
        && t_eq >= HAZE_MAX_T_EQ
    {
        // A water-rich world formed past the snow line and moved in: its ice
        // has melted into a global ocean deep enough to drown any land, or,
        // below freezing, an ice shell (the climate model never marks an icy
        // world `frozen`, so the surface temperature decides it here).
        if t < SNOWBALL_T_K {
            snowball_look(seed)
        } else {
            ocean_world_look(t, seed, age)
        }
    } else if b.class[i] == BodyClass::Icy && rho < ICE_SHELL_MAX_DENSITY && t_eq < ICE_MAX_T_EQ {
        SurfaceLook::ice(seed, t_eq, pc.tidal_frac)
    } else {
        match c.atmosphere {
            Atmosphere::None => SurfaceLook::rock(regolith(seed), seed, age),
            Atmosphere::Thin => {
                // Mars: ferric dust. `params`: cap edge (sine of latitude),
                // dark-terrain contrast.
                // A young world's dust has not yet oxidised to red: it is
                // still the grey-brown of fresh basalt.
                let rust = mix3([0.74, 0.42, 0.26], [0.70, 0.52, 0.34], seed2(seed, 11));
                let rust = mix3(rust, [0.40, 0.36, 0.32], smooth(1.0, 0.1, age));
                let mut l = SurfaceLook::plain(Surface::Desert, rust);
                let cap = 0.94 + 0.05 * smooth(180.0, 280.0, t);
                l.params = [cap, 0.5 + 0.3 * seed2(seed, 12), 0.0, 0.0];
                l.mean = mix3(rust, [0.95, 0.94, 0.92], 1.0 - cap);
                l.atm = [0.95, 0.70, 0.55, 0.25];
                l.atm_height = 0.015;
                l
            }
            Atmosphere::Full if c.frozen => snowball_look(seed),
            _ if is_desiccated(&pc, seed, age) => dry_world_look(seed),
            _ => temperate_look(t, seed, age),
        }
    };
    // Tidal locking pins the ice and the open sea to the star.
    let look = match look.surface {
        Surface::Temperate if pc.locked && t > EYEBALL_MIN_T_K => {
            eyeball_look(t, seed, look.params[0])
        }
        // A snowball's ocean fraction is unknown: give it a mostly-sea world.
        Surface::Snowball if pc.locked && t > EYEBALL_MIN_T_K => {
            eyeball_look(t, seed, 0.55 + 0.35 * seed2(seed, 24))
        }
        _ => look,
    };
    let mut look = impact_heated(b, i, seed, look);
    look.locked = pc.locked
        && matches!(
            look.surface,
            Surface::Eyeball | Surface::Lava | Surface::GasGiant | Surface::IceGiant
        );
    look
}

/// Above this equilibrium temperature a sub-Neptune is drawn under a pale
/// photochemical haze instead of methane blue.
const SUB_NEPTUNE_HAZE_T_EQ: f64 = 400.0;

/// Below this mean surface temperature a locked world is frozen even under
/// its star (the eye closes).
const EYEBALL_MIN_T_K: f64 = 200.0;

/// Whether a world with a thick, temperate atmosphere has lost its water and
/// is a dry desert under that air. Two physical routes, each a probability
/// that the per-body seed decides:
/// * the moist greenhouse: between the inner habitable-zone edge and the
///   runaway, water reaches the upper atmosphere and is photolysed and lost;
/// * a cool M dwarf's long, bright pre-main-sequence phase, which can strip
///   several Earth oceans from a planet now in its habitable zone (Luger &
///   Barnes 2015).
///
/// Both need time, and neither touches a planet at Earth's flux around a
/// Sun-like star.
fn is_desiccated(pc: &physics::PlanetClimate, seed: f32, age_gyr: f64) -> bool {
    let hz_in = if pc.hz_in > 0.0 { pc.hz_in } else { 1.1 };
    let moist = smooth(0.95 * hz_in, 1.5 * hz_in, pc.flux_s);
    let m_dwarf = 0.5 * smooth(4000.0, 3200.0, pc.host_teff);
    let p = (moist + m_dwarf).min(1.0) * smooth(0.05, 0.5, age_gyr);
    seed2(seed, 21) < p
}

/// A thick atmosphere over dry, oxidised plains: no oceans and no caps, the
/// air hazy with dust. `params` as `Desert`, with the caps off.
fn dry_world_look(seed: f32) -> SurfaceLook {
    let albedo = mix3([0.78, 0.62, 0.42], [0.66, 0.50, 0.38], seed2(seed, 22));
    let mut l = SurfaceLook::plain(Surface::Desert, albedo);
    l.params = [2.0, 0.3 + 0.2 * seed2(seed, 23), 0.0, 0.0];
    l.mean = mix3(albedo, [0.95, 0.82, 0.62], 0.15);
    l.atm = [0.95, 0.82, 0.62, 0.55];
    l.atm_height = 0.03;
    l
}

/// A locked ocean world at mean surface temperature `t`. `params`: the
/// cosine of the ice edge's distance from the substellar point (ice where the
/// star stands lower than that), substellar cloud cover, ocean fraction (as
/// `temperate_look`; 3 drowns all land), unused. `albedo` is the bare land.
///
/// The edge follows the mean temperature: a small eye at 230 K, open sea over
/// the whole day side near Earth's 288 K, and no ice at all once the night
/// side is kept warm too (~315 K) (Pierrehumbert 2011; Yang et al. 2013).
fn eyeball_look(t: f64, seed: f32, ocean: f32) -> SurfaceLook {
    let ice_mu = (0.85 - 1.95 * smooth(225.0, 315.0, t)).max(-1.1);
    // The substellar updraft builds a thick, bright cloud deck over the eye.
    let cloud = 0.45 + 0.3 * smooth(260.0, 320.0, t);
    let bare = mix3([0.55, 0.47, 0.36], [0.42, 0.38, 0.34], seed2(seed, 25));
    let mut l = SurfaceLook::plain(Surface::Eyeball, bare);
    l.params = [ice_mu, cloud, ocean, 0.0];
    // Ice covers the part of the sphere where μ < ice_mu: (1 + ice_mu) / 2.
    let ice_frac = ((1.0 + ice_mu) / 2.0).clamp(0.0, 1.0);
    let sea = mix3(bare, [0.03, 0.10, 0.25], ocean.clamp(0.0, 1.0).max(0.6));
    let surf = mix3(sea, [0.90, 0.93, 0.96], ice_frac);
    let lit = mix3(surf, [0.95, 0.96, 0.98], 0.5 * cloud);
    l.mean = mix3(lit, [0.35, 0.55, 1.0], 0.1);
    l.atm = [0.35, 0.58, 1.0, 0.6];
    l.atm_height = 0.025;
    l
}

/// What a planet is losing to space, for the renderer's tails.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OutflowKind {
    /// Hydrogen and helium boiled off a gas envelope (GJ 436 b, HD 209458 b).
    /// The real cloud shines in Lyman-α and the 1083 nm helium line, not in
    /// visible light: it is drawn faint, as a visualisation.
    Gas,
    /// Dust from a disintegrating rocky planet's vaporising surface
    /// (KIC 12557548 b, K2-22 b): it scatters starlight like a comet's dust
    /// tail.
    Dust,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outflow {
    pub kind: OutflowKind,
    /// 0..1.
    pub strength: f64,
}

/// The tail planet `i` trails, if it is losing material fast enough to show.
///
/// Gas follows energy-limited escape, whose rate per unit mass goes as the
/// absorbed high-energy flux over the bulk density (Watson et al. 1981;
/// Lecavelier des Etangs 2007). The high-energy share of the flux is taken as
/// ~10× higher for an M dwarf, which is why GJ 436 b, at only ~30 S⊕, has
/// its comet-like hydrogen cloud. Dust comes from small rocky planets hot
/// enough (≳ 1800 K) for their surface rock to evaporate and recondense as
/// grains, and only a body this small has gravity weak enough to let the
/// grains go.
pub fn outflow(b: &Bodies, i: usize) -> Option<Outflow> {
    if b.origin[i] != BodyOrigin::Spawned || b.kind[i] != BodyKind::Planet {
        return None;
    }
    let (m, rho) = (b.m[i], b.bulk_density[i]);
    let envelope = (m > 10.0 && rho < 2.5) || (m >= 2.0 && rho < 2.2);
    let rocky = b.class[i] != BodyClass::Icy && m < 0.1;
    if !envelope && !rocky {
        return None;
    }
    let pc = physics::planet_climate(b, i)?;
    let (kind, strength) = if envelope {
        let xuv = 1.0 + 9.0 * smooth(4500.0, 3200.0, pc.host_teff) as f64;
        let e = pc.flux_s * xuv / rho.max(0.1);
        (
            OutflowKind::Gas,
            smooth(1.0, 3.0, e.max(1e-9).log10()) as f64,
        )
    } else {
        if pc.climate.atmosphere == Atmosphere::Full || pc.climate.atmosphere == Atmosphere::Runaway
        {
            return None;
        }
        let s = smooth(1800.0, 2400.0, pc.climate.t_surface) * smooth(0.1, 0.02, m);
        (OutflowKind::Dust, s as f64)
    };
    (strength > 0.02).then_some(Outflow { kind, strength })
}

/// A ring the renderer gives a generated giant that the simulation has none
/// for: `(inner, outer radius in planet radii, opacity, colour)`.
///
/// Every giant in the Solar System has rings, but only Saturn's are bright:
/// Jupiter's and Neptune's are tenuous dust, Uranus's narrow and coal-dark.
/// Bright ice rings need cold (water-ice particles sublimate inside the snow
/// line) and are short-lived, so about a quarter of cold giants get one; the
/// rest get a faint, dark dusty ring. Fixed per body by its seed, no RNG.
///
/// Only for generated planets: a named body comes from a preset (real data)
/// or was named by the user, and keeps exactly the rings the simulation has.
/// So does any planet with a simulated ring.
pub fn natural_ring(b: &Bodies, i: usize) -> Option<(f64, f64, f32, [f32; 3])> {
    if b.origin[i] != BodyOrigin::Spawned
        || b.kind[i] != BodyKind::Planet
        || b.name[i].is_some()
        || !(b.m[i] > 10.0 && b.bulk_density[i] < 2.5)
        || b.rings.iter().any(|r| r.primary == i)
    {
        return None;
    }
    let seed = seed_of(b.id[i]);
    let t_eq = physics::planet_equilibrium_temp(b, i)?;
    if t_eq < 150.0 && seed2(seed, 30) < 0.25 {
        let r_in = 1.25 + 0.25 * seed2(seed, 31) as f64;
        let r_out = 2.0 + 0.35 * seed2(seed, 32) as f64;
        let opacity = 0.45 + 0.35 * seed2(seed, 33);
        Some((r_in, r_out, opacity, [0.82, 0.79, 0.70]))
    } else {
        let r_in = 1.4 + 0.3 * seed2(seed, 34) as f64;
        let r_out = r_in + 0.3 + 0.5 * seed2(seed, 35) as f64;
        Some((r_in, r_out, 0.05, [0.34, 0.31, 0.29]))
    }
}

/// Age assumed for a system whose star's age is unknown.
const MATURE_AGE_GYR: f64 = 4.5;

/// Above this surface temperature an impact-heated body is a magma ocean
/// whatever its climate (rock melts from ~1100–1400 K).
const MAGMA_T_K: f64 = 1200.0;

/// An airless body's fresh crust stops glowing visibly below this.
const CRUST_GLOW_T_K: f64 = 700.0;

/// The look of a body that an impact has heated (`Bodies::temp_k`, which
/// `radiative_cooling` lowers to `COOL_FLOOR_K`). A giant impact melts the
/// surface, so the ordinary climate look is wrong until it has cooled: first
/// a magma ocean, inside a glowing envelope of rock vapour while it is above
/// the vapour's photosphere (~2300 K); then a dark crust split by glowing
/// cracks; then, on a world that holds an atmosphere, the steam the magma
/// ocean outgassed, a thick deck that radiates from its cool top and hides
/// the glow below, until it rains out. Earth after the Moon-forming impact
/// spends ~1000 years as a magma ocean and ~10⁵ years under steam in this
/// cooling model.
fn impact_heated(b: &Bodies, i: usize, seed: f32, mut look: SurfaceLook) -> SurfaceLook {
    let t = b.temp_k[i];
    if matches!(
        look.surface,
        Surface::GasGiant | Surface::IceGiant | Surface::Star | Surface::Flat
    ) {
        // Nothing solid to melt: the heat only glows through.
        let impact = smooth(700.0, 1500.0, t);
        if impact > look.emissive {
            look.emissive = impact;
        }
        return look;
    }
    if !(t > physics::COOL_FLOOR_K + 1.0) {
        return look;
    }
    let holds_air = matches!(
        look.surface,
        Surface::Temperate | Surface::Snowball | Surface::Cloudy | Surface::Haze
    );
    if t >= MAGMA_T_K || (!holds_air && t >= CRUST_GLOW_T_K) {
        let mut l = lava_look(t, seed);
        l.emissive *= smooth(500.0, 1000.0, t);
        // Rock vapour: a planet-sized body cannot lose it fast, and it glows
        // at its condensation temperature.
        if b.m[i] > 0.01 {
            let v = smooth(1800.0, 2600.0, t);
            l.atm = [1.0, 0.52, 0.22, 0.8 * v];
            l.atm_height = 0.05 * v;
        }
        return l;
    }
    if holds_air {
        let mut l = SurfaceLook::plain(Surface::Cloudy, [0.80, 0.78, 0.74]);
        l.params = [0.12 + 0.06 * seed2(seed, 19), 0.0, 0.0, 0.0];
        l.mean = [0.76, 0.74, 0.70];
        l.atm = [0.88, 0.86, 0.84, 0.7];
        l.atm_height = 0.04;
        // The deck radiates from its cool top, so it hides the hot surface:
        // no glow.
        return l;
    }
    look
}

/// Share of a body's absorbed energy that has to be tidal for it to be drawn
/// volcanic. Calibrated on this simulation's tidal model, which gives Io 0.008
/// and Europa 0.001 (the real Io is nearer 0.2: the model's heating runs low,
/// and the cut follows the model so the two stay consistent).
const VOLCANIC_TIDAL_FRAC: f64 = 0.004;

/// Below this equilibrium temperature nitrogen and methane freeze out of an
/// icy world's air, so the climate model's "full" atmosphere (which judges
/// only escape) leaves no thick haze: Triton (58 K) is frost, Titan (102 K)
/// is haze.
const HAZE_MIN_T_EQ: f64 = 70.0;

/// Above this equilibrium temperature an icy world's volatiles are water
/// vapour and liquid, not methane: a haze-shrouded Titan becomes an ocean
/// world. Without the cap an icy planet scattered into the habitable zone was
/// drawn under Titan's orange smog.
const HAZE_MAX_T_EQ: f64 = 180.0;

/// Below this surface temperature an ocean world is sealed under ice (the
/// climate model's frozen threshold for rocky worlds).
const SNOWBALL_T_K: f64 = 250.0;

/// Above this, surface water ice sublimes on an airless body and leaves a dark
/// rocky lag: Ceres (156 K) looks like rock, Callisto (110 K) like ice.
const ICE_MAX_T_EQ: f64 = 135.0;

/// An "icy" body denser than this is mostly rock at the surface too (Io at
/// 3.5 g/cm³); Europa (3.0) keeps its ice shell.
const ICE_SHELL_MAX_DENSITY: f64 = 3.2;

/// Grey regolith, from basaltic to anorthositic.
///
/// Darker than the cloud- and ice-covered worlds: the Moon's and Mercury's
/// geometric albedos (~0.12–0.14) are a third of Earth's and a fifth of
/// Europa's or Venus's. The range is compressed toward the bright end so an
/// airless world still reads against the black sky.
fn regolith(seed: f32) -> [f32; 3] {
    mix3([0.30, 0.29, 0.27], [0.44, 0.42, 0.40], seed2(seed, 14))
}

fn small_body_look(b: &Bodies, i: usize, seed: f32) -> SurfaceLook {
    let albedo = crate::render::base_color(b, i);
    if b.class[i] == BodyClass::Icy {
        let t_eq = physics::planet_equilibrium_temp(b, i).unwrap_or(60.0);
        let mut l = SurfaceLook::ice(seed, t_eq, 0.0);
        // A belt object keeps its class colour on screen.
        l.mean = albedo;
        l
    } else {
        SurfaceLook::rock(albedo, seed, system_age(b, i))
    }
}

/// Age of the star a body belongs to, found up the parent cache (a moon's
/// parent is its planet), or `MATURE_AGE_GYR` when unknown. O(1), unlike the
/// climate model, so it is cheap for belt objects.
fn system_age(b: &Bodies, i: usize) -> f64 {
    if b.parent_cache_valid {
        let mut p = i;
        for _ in 0..3 {
            let Some(q) = b.parent_cache.get(p).copied().flatten() else {
                break;
            };
            if q >= b.len() {
                break;
            }
            if b.kind[q] == BodyKind::Star {
                let age = b.age_gyr.get(q).copied().unwrap_or(0.0);
                if age > 0.0 {
                    return age;
                }
                break;
            }
            p = q;
        }
    }
    MATURE_AGE_GYR
}

fn giant_look(b: &Bodies, i: usize, t_eq: f64, seed: f32) -> SurfaceLook {
    let zone = crate::render::giant_zone_color(t_eq);
    let mut l = SurfaceLook::gas_giant(zone, t_eq, seed);
    // Above ~1400 K the reflective clouds are gone (an ultra-hot Jupiter's
    // geometric albedo is under 0.1) and the planet is seen by its own
    // thermal glow (Sudarsky class V, the hot Jupiters). The unresolved dot
    // is that glow.
    l.emissive = smooth(1300.0, 2200.0, t_eq);
    l.mean = mix3(l.mean, crate::render::HOT_GIANT_GLOW, 0.8 * l.emissive);
    let _ = (b, i);
    l
}

fn lava_look(t: f64, seed: f32) -> SurfaceLook {
    let mut l = SurfaceLook::plain(Surface::Lava, [0.19, 0.17, 0.16]);
    // How much of the surface is still molten: cracks at 1000 K, open lava
    // seas by ~2000 K (55 Cancri e).
    let melt = smooth(1000.0, 2200.0, t);
    l.params = [melt, seed2(seed, 15), smooth(800.0, 2400.0, t), 0.0];
    l.emissive = 0.35 + 0.65 * melt;
    l.mean = mix3(l.albedo, [0.85, 0.35, 0.10], 0.15 + 0.5 * melt);
    l
}

/// An atmosphere frozen over. `params`: unused, cloud cover.
fn snowball_look(seed: f32) -> SurfaceLook {
    let mut l = SurfaceLook::plain(Surface::Snowball, [0.88, 0.92, 0.96]);
    l.params = [0.0, 0.25 + 0.3 * seed2(seed, 13), 0.0, 0.0];
    l.atm = [0.55, 0.70, 1.0, 0.5];
    l.atm_height = 0.025;
    l
}

/// A global ocean with no land and nothing growing on it: the temperate look
/// with its sea level raised above the shader's highest terrain (`fbm` stays
/// inside about ±1, and an ocean fraction of 3 puts the sea at 1.4).
fn ocean_world_look(t: f64, seed: f32, age_gyr: f64) -> SurfaceLook {
    let mut l = temperate_look(t, seed, age_gyr);
    let (cloud, cap) = (l.params[1], l.params[2]);
    l.params[0] = 3.0;
    l.params[3] = 0.0;
    l.mean = temperate_mean(1.0, cloud, 0.0, cap, l.albedo);
    l
}

/// An ocean world in the habitable range. `params`: ocean fraction, cloud
/// cover, cap edge (sine of latitude), vegetation; `albedo` is the bare land.
fn temperate_look(t: f64, seed: f32, age_gyr: f64) -> SurfaceLook {
    // Continental crust grows over billions of years: a young (Hadean) world
    // is a global ocean with scattered volcanic islands of dark basalt.
    let youth = smooth(1.0, 0.2, age_gyr);
    let ocean = 0.45 + 0.45 * seed2(seed, 16);
    let ocean = ocean + (0.95 - ocean) * youth;
    let bare = mix3([0.62, 0.52, 0.36], [0.24, 0.23, 0.22], youth);
    // Warmer worlds hold more water vapour: more cloud, until a steam
    // atmosphere covers almost everything.
    let cloud = 0.5 + 0.15 * smooth(285.0, 340.0, t) + 0.3 * smooth(340.0, 380.0, t);
    // Ice caps reach down to where the surface falls below freezing; a world
    // warmer than ~305 K has none.
    let cap = 0.55 + 0.45 * smooth(250.0, 305.0, t);
    // Land plants (or whatever stands for them) need liquid water and
    // moderate warmth; the seed stands in for how wet the continents are.
    // Life also takes time to green the land: on Earth plants spread onto it
    // ~4 Gyr after formation.
    let veg = smooth(265.0, 285.0, t)
        * smooth(330.0, 305.0, t)
        * (0.4 + 0.6 * seed2(seed, 17))
        * smooth(0.5, 2.0, age_gyr);
    let mut l = SurfaceLook::plain(Surface::Temperate, bare);
    l.params = [ocean, cloud.min(0.95), cap, veg];
    l.mean = temperate_mean(ocean, cloud.min(0.95), veg, cap, bare);
    l.atm = [0.35, 0.58, 1.0, 0.6];
    l.atm_height = 0.025;
    l
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::*;

    fn named(b: &Bodies, name: &str) -> usize {
        (0..b.len())
            .find(|&i| b.name[i].as_deref() == Some(name))
            .unwrap_or_else(|| panic!("no {name}"))
    }

    /// Each Solar System body is drawn with the surface it actually has. The
    /// look comes from the climate model, not from names, so this is the
    /// check that the physical thresholds land every real world where it
    /// belongs — and therefore that a generated world with the same state is
    /// drawn the same way.
    #[test]
    fn solar_system_bodies_get_their_real_surfaces() {
        let mut b = Bodies::with_capacity(0);
        spawn_solar_system(&mut b);
        b.refresh_parent_cache();
        for (name, want) in [
            ("Sun", Surface::Star),
            ("Mercury", Surface::Rock),
            ("Venus", Surface::Cloudy),
            ("Earth", Surface::Temperate),
            ("Moon", Surface::Rock),
            ("Mars", Surface::Desert),
            ("Ceres", Surface::Rock),
            ("Jupiter", Surface::GasGiant),
            ("Io", Surface::Volcanic),
            ("Europa", Surface::Ice),
            ("Ganymede", Surface::Ice),
            ("Callisto", Surface::Ice),
            ("Saturn", Surface::GasGiant),
            ("Titan", Surface::Haze),
            ("Uranus", Surface::IceGiant),
            ("Neptune", Surface::IceGiant),
            ("Triton", Surface::Ice),
            ("Pluto", Surface::Ice),
        ] {
            let i = named(&b, name);
            let got = surface_look(&b, i).surface;
            assert_eq!(got, want, "{name} is drawn as {got:?}");
        }
    }

    /// Jupiter's belts are browner and more contrasty than Saturn's: the same
    /// ammonia-cloud class, but Saturn's colder deck lies under more haze.
    #[test]
    fn jupiter_is_more_banded_than_saturn() {
        let mut b = Bodies::with_capacity(0);
        spawn_solar_system(&mut b);
        b.refresh_parent_cache();
        let j = surface_look(&b, named(&b, "Jupiter"));
        let s = surface_look(&b, named(&b, "Saturn"));
        assert!(
            j.params[0] > s.params[0] + 0.1,
            "{:?} vs {:?}",
            j.params,
            s.params
        );
    }

    /// A body melted by an impact passes through the cooling phases before
    /// its climate look returns: magma ocean in a rock-vapour envelope,
    /// crust, steam (on a world that holds air), then its own surface.
    #[test]
    fn impact_heat_melts_then_steams_then_clears() {
        let mut b = Bodies::with_capacity(0);
        spawn_solar_system(&mut b);
        b.refresh_parent_cache();
        let (e, m) = (named(&b, "Earth"), named(&b, "Moon"));
        let phase = |b: &mut Bodies, i: usize, t: f64| {
            b.temp_k[i] = t;
            surface_look(b, i)
        };
        let vapour = phase(&mut b, e, 2600.0);
        assert_eq!(vapour.surface, Surface::Lava);
        assert!(vapour.atm[3] > 0.5 && vapour.emissive > 0.9, "{vapour:?}");
        assert_eq!(phase(&mut b, e, 1300.0).surface, Surface::Lava);
        let steam = phase(&mut b, e, 800.0);
        assert_eq!(steam.surface, Surface::Cloudy);
        assert_eq!(steam.emissive, 0.0, "a steam deck hides the glow");
        assert_eq!(
            phase(&mut b, e, physics::COOL_FLOOR_K).surface,
            Surface::Temperate
        );
        // The airless Moon has no steam phase: crust, then rock.
        assert_eq!(phase(&mut b, m, 800.0).surface, Surface::Lava);
        assert_eq!(phase(&mut b, m, 500.0).surface, Surface::Rock);
    }

    /// A young system has no plants, little continental crust and no maria;
    /// today's Solar System has all three.
    #[test]
    fn young_worlds_are_bare_ocean_and_unflooded_crust() {
        let mut b = Bodies::with_capacity(0);
        spawn_solar_system(&mut b);
        b.refresh_parent_cache();
        let (e, m) = (named(&b, "Earth"), named(&b, "Moon"));
        let sun = (0..b.len()).find(|&k| b.kind[k] == BodyKind::Star).unwrap();
        let (old_earth, old_moon) = (surface_look(&b, e), surface_look(&b, m));
        assert!(
            old_earth.params[3] > 0.2,
            "vegetation {:?}",
            old_earth.params
        );
        assert!(old_moon.params[1] > 0.1, "maria {:?}", old_moon.params);
        b.age_gyr[sun] = 0.05;
        let (young_earth, young_moon) = (surface_look(&b, e), surface_look(&b, m));
        assert_eq!(young_earth.params[3], 0.0, "no land plants at 50 Myr");
        assert!(
            young_earth.params[0] > 0.9,
            "a global ocean {:?}",
            young_earth.params
        );
        assert_eq!(young_moon.params[1], 0.0, "no maria at 50 Myr");
        assert!(
            young_moon.params[0] < 0.5 * old_moon.params[0],
            "fewer craters"
        );
    }

    /// An icy-composition world in the habitable zone (formed past the snow
    /// line, then scattered in) is a global ocean, not Titan's orange haze.
    #[test]
    fn warm_icy_world_is_an_ocean_not_a_haze() {
        let mut b = Bodies::with_capacity(0);
        spawn_solar_system(&mut b);
        b.refresh_parent_cache();
        let e = named(&b, "Earth");
        b.class[e] = BodyClass::Icy;
        let l = surface_look(&b, e);
        assert_eq!(l.surface, Surface::Temperate, "{l:?}");
        assert!(l.params[0] > 2.0, "no land {:?}", l.params);
        assert_eq!(l.params[3], 0.0, "no vegetation without land");
        // Titan itself keeps its haze.
        assert_eq!(surface_look(&b, named(&b, "Titan")).surface, Surface::Haze);
    }

    /// Put body `i` into synchronous rotation about its star.
    fn lock_to_star(b: &mut Bodies, i: usize) {
        let sun = (0..b.len()).find(|&k| b.kind[k] == BodyKind::Star).unwrap();
        let d = (b.x[i] - b.x[sun])
            .hypot(b.y[i] - b.y[sun])
            .hypot(b.z[i] - b.z[sun]);
        let orbit =
            std::f64::consts::TAU * (d.powi(3) / (G * (b.m[sun] + b.m[i]))).sqrt() * time_unit_s();
        let spin = spin_for_period(b.kind[i], b.m[i], b.r[i], orbit);
        let pole = b.pole[i].unwrap_or([0.0, 0.0, 1.0]);
        b.set_spin_vec(i, pole.map(|c| c * spin));
    }

    /// A locked Earth is an eyeball: open sea under the star, ice on the
    /// night side, flagged so the shader pins it to the star.
    #[test]
    fn a_locked_temperate_world_is_an_eyeball() {
        let mut b = Bodies::with_capacity(0);
        spawn_solar_system(&mut b);
        b.refresh_parent_cache();
        let e = named(&b, "Earth");
        lock_to_star(&mut b, e);
        assert!(physics::planet_climate(&b, e).unwrap().locked);
        let l = surface_look(&b, e);
        assert_eq!(l.surface, Surface::Eyeball, "{l:?}");
        assert!(l.locked);
        assert!(
            (-1.0..0.3).contains(&l.params[0]),
            "the whole day side is open at 288 K: {:?}",
            l.params
        );
        // The real, rotating Earth is not locked.
        let mut b = Bodies::with_capacity(0);
        spawn_solar_system(&mut b);
        b.refresh_parent_cache();
        assert!(
            !physics::planet_climate(&b, named(&b, "Earth"))
                .unwrap()
                .locked
        );
    }

    /// A locked lava world carries the flag that gives it a molten day side
    /// and a frozen night side.
    #[test]
    fn a_locked_lava_world_is_flagged() {
        let mut b = Bodies::with_capacity(0);
        spawn_solar_system(&mut b);
        b.refresh_parent_cache();
        let m = named(&b, "Mercury");
        // 0.02 AU: a 55 Cnc e-like furnace.
        let sun = (0..b.len()).find(|&k| b.kind[k] == BodyKind::Star).unwrap();
        let f = 0.02 * au_in_gm() / (b.x[m] - b.x[sun]).hypot(b.y[m] - b.y[sun]);
        b.x[m] = b.x[sun] + (b.x[m] - b.x[sun]) * f;
        b.y[m] = b.y[sun] + (b.y[m] - b.y[sun]) * f;
        b.z[m] = b.z[sun] + (b.z[m] - b.z[sun]) * f;
        lock_to_star(&mut b, m);
        let l = surface_look(&b, m);
        assert_eq!(l.surface, Surface::Lava, "{l:?}");
        assert!(l.locked);
    }

    /// Earth keeps its oceans; the same world past the inner edge of the
    /// habitable zone has lost its water for nearly every seed.
    #[test]
    fn moist_greenhouse_worlds_dry_out() {
        let pc = |flux_s: f64, host_teff: f64| PlanetClimate {
            climate: SurfaceClimate {
                atmosphere: Atmosphere::Full,
                albedo: 0.3,
                t_surface: 300.0,
                frozen: false,
            },
            flux_s,
            tidal_frac: 0.0,
            host_age_gyr: 4.5,
            host_teff,
            hz_in: 1.107,
            locked: false,
        };
        let seeds: Vec<f32> = (0..400).map(seed_of).collect();
        let dry = |p: &PlanetClimate| seeds.iter().filter(|&&s| is_desiccated(p, s, 4.5)).count();
        assert_eq!(dry(&pc(1.0, 5772.0)), 0, "Earth's flux keeps its water");
        assert!(dry(&pc(1.6, 5772.0)) > 360, "past the inner edge");
        let m = dry(&pc(1.0, 3000.0));
        assert!((100..300).contains(&m), "M-dwarf HZ: about half, got {m}");
        assert_eq!(dry_world_look(0.3).surface, Surface::Desert);
    }

    /// Neptune moved in to a warm orbit is a pale haze, not methane blue,
    /// and loses gas to a tail once close enough.
    #[test]
    fn warm_neptunes_are_hazy_and_hot_ones_evaporate() {
        let mut b = Bodies::with_capacity(0);
        spawn_solar_system(&mut b);
        b.refresh_parent_cache();
        let n = named(&b, "Neptune");
        let sun = (0..b.len()).find(|&k| b.kind[k] == BodyKind::Star).unwrap();
        b.origin[n] = BodyOrigin::Spawned;
        let move_to = |b: &mut Bodies, au: f64| {
            let f = au * au_in_gm() / (b.x[n] - b.x[sun]).hypot(b.y[n] - b.y[sun]);
            b.x[n] = b.x[sun] + (b.x[n] - b.x[sun]) * f;
            b.y[n] = b.y[sun] + (b.y[n] - b.y[sun]) * f;
            b.z[n] = b.z[sun] + (b.z[n] - b.z[sun]) * f;
        };
        assert_eq!(surface_look(&b, n).surface, Surface::IceGiant);
        assert_eq!(outflow(&b, n), None, "cold Neptune keeps its air");
        move_to(&mut b, 0.25); // ~500 K
        assert_eq!(surface_look(&b, n).surface, Surface::Haze);
        move_to(&mut b, 0.04);
        let f = outflow(&b, n).expect("a hot Neptune evaporates");
        assert_eq!(f.kind, OutflowKind::Gas);
        assert!(f.strength > 0.5, "{f:?}");
    }

    /// An ultra-hot Jupiter is dark in reflected light and seen by its glow.
    #[test]
    fn ultra_hot_jupiters_are_dark_but_glow() {
        let z = crate::render::giant_zone_color(2500.0);
        assert!(z.iter().all(|&c| c < 0.2), "{z:?}");
        let l = giant_look(&Bodies::with_capacity(0), 0, 2500.0, 0.5);
        assert!(l.emissive > 0.99 && l.mean[0] > 0.7, "{l:?}");
    }

    /// Generated giants get rings; only cold ones can get bright icy ones.
    #[test]
    fn generated_giants_get_mostly_faint_rings() {
        let mut b = Bodies::with_capacity(0);
        spawn_solar_system(&mut b);
        b.refresh_parent_cache();
        let j = named(&b, "Jupiter");
        assert_eq!(natural_ring(&b, j), None, "presets keep their own rings");
        b.name[j] = None;
        b.rings.retain(|r| r.primary != j);
        let (mut bright, n) = (0, 400);
        for id in 0..n {
            b.id[j] = id;
            let (r_in, r_out, opacity, _) = natural_ring(&b, j).expect("every giant");
            assert!(1.0 < r_in && r_in < r_out && r_out < 2.5);
            if opacity > 0.3 {
                bright += 1;
            }
        }
        assert!((60..140).contains(&bright), "{bright} bright of {n}");
    }

    /// No rocky body is blue, and a brown dwarf's bands are its own colour,
    /// not Jupiter's brown ammonia belts.
    #[test]
    fn rocks_are_not_blue_and_brown_dwarfs_have_no_ammonia_belts() {
        let mut b = Bodies::with_capacity(0);
        spawn_solar_system(&mut b);
        b.refresh_parent_cache();
        let e = named(&b, "Earth");
        b.origin[e] = BodyOrigin::NearEarth;
        let c = crate::render::base_color(&b, e);
        assert!(c[2] < c[0], "rock is warmer than blue: {c:?}");
        let k = b.push(0.0, 0.0, 0.0, 0.0, 15_000.0, BodyKind::BrownDwarf);
        b.age_gyr[k] = 3.0;
        let l = surface_look(&b, k);
        assert_eq!(l.surface, Surface::GasGiant);
        assert_eq!(l.params[3], 0.0, "{l:?}");
    }

    /// Pluto is stained with tholins; Europa, much closer in, is clean ice.
    #[test]
    fn far_ices_are_tholin_stained() {
        let mut b = Bodies::with_capacity(0);
        spawn_solar_system(&mut b);
        b.refresh_parent_cache();
        let pluto = surface_look(&b, named(&b, "Pluto"));
        let europa = surface_look(&b, named(&b, "Europa"));
        assert!(pluto.params[1] > 0.3, "Pluto tholin {}", pluto.params[1]);
        assert!(
            europa.params[1] < 0.05,
            "Europa tholin {}",
            europa.params[1]
        );
    }

    #[test]
    fn seeds_are_stable_and_spread() {
        assert_eq!(seed_of(42), seed_of(42));
        let v: Vec<f32> = (0..1000).map(seed_of).collect();
        assert!(v.iter().all(|s| (0.0..1.0).contains(s)));
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        assert!((mean - 0.5).abs() < 0.05, "mean {mean}");
    }
}
