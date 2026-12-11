# nbody-rust

A real-time N-body planetary-system simulator in Rust: random system generation,
real-system presets, stellar evolution, binaries, tides, collisions, dust and
a GPU renderer (wgpu + egui + winit).

```
cargo run --release --bin nbody-rust
```

Requires egui/egui-wgpu/egui-winit 0.37, wgpu 30, winit 0.30 (see `Cargo.toml`).

The physics is exercised headlessly by `cargo test --lib` and gated by
`scripts/ci.sh`; see [Building and testing](#building-and-testing).

## Units

| Quantity | Unit |
|---|---|
| Length | 1 Gm (10⁶ km); 1 AU ≈ 149.6 Gm |
| Mass | 1 Earth mass |
| G | 7.4 (so one time unit ≈ 49.9 days) |
| Step | `DT = 1/480` time units |

`physics::time_unit_s()` gives seconds per time unit.

## Layout

```
src/main.rs            window, wgpu setup, render/physics thread split
src/lib.rs             library surface for the binaries and the tests
src/render.rs/.wgsl    instanced renderer; black-hole ray tracer; colours
src/surface.rs         what a body's drawn surface is (climate → surface kind)
src/sim_thread.rs      physics thread: owns the step loop, lock slices
src/sim_frame.rs       per-frame readout published to the UI
src/sim_actions.rs     UI actions → simulation changes
src/sim_saves.rs       loading, saving, timeline replay
src/present.rs         presentation-only interpolation between slow physics steps
src/history.rs         timeline snapshots and replay state
src/view.rs, trail.rs  camera; orbit and trail geometry
src/theme.rs, ui/      egui: dock, stats, plots, inspector, saves, systems, ...
src/bin/               headless.rs (throughput/energy bench), find_planets.rs
src/physics/
  mod.rs               Bodies (struct of arrays), constants, helpers
  integrator.rs        Yoshida 4th order / block leapfrog, step pipeline
  forces.rs, barnes_hut.rs   direct sums, octree, 1PN / 2.5PN
  evolution.rs         stellar evolution, remnants, mass transfer
  early.rs             sandboxed pass that resolves instabilities at spawn
  tides.rs             tides (both directions), spin, locking, heating
  yarkovsky.rs         Yarkovsky drift, small-body spin, YORP
  migration.rs         gas-disk migration and resonance capture
  scenarios.rs         curated demonstration experiments
  stability.rs, interior.rs   resonance/Hill census, composition diagnostics
  collisions.rs, debris.rs, dust.rs, orbits.rs, energy.rs, ...
  climate.rs, transit.rs, names.rs/naming.rs, orbit_lines.rs, edit.rs, rng.rs
  spawn/               mod.rs (primary, tilt, Kepler placement), systems.rs
                       (architecture, moons), belts.rs, binary.rs, cluster.rs,
                       history.rs (migration/scattering end-states)
  presets.rs, save.rs  real systems (JSON in assets/presets) and save files
  tests/               headless unit tests, one module per area
user_presets/          optional user-authored systems (git-ignored)
examples/              48 ad-hoc diagnostics (check_moon, crash_scan, ...)
scripts/ci.sh, sweep.sh  the CI gate and the throughput sweep
```

The render thread and physics thread share `Bodies` behind a mutex. `ui::draw`
runs under that lock and must stay fast and read-only. `render.rs` and
`render.wgsl` share a layout contract (instance structs, attribute offsets).

## Determinism

Spawning is seeded. Code that adds random draws to an existing path changes every
system generated after it, so new features use a private RNG seeded from the object
(see the terrestrial-moon block in `spawn/systems.rs`) or a hash of the body id
(Yarkovsky spin sign) instead of the main stream. A draw that is no longer needed
is still *consumed* for the same reason: `spawn_trojan` throws away its node
longitude but keeps taking it, so adding and removing a feature does not renumber
every later draw.

## Realism model

**Gravity and integration**
- Exact O(n²) pair sums up to `BH_THRESHOLD` = 600 bodies (serial below
  `PAR_DIRECT_MIN` = 150, parallel above); a Barnes–Hut octree above that with
  `BH_THETA` = 0.25 on the cell half-width, i.e. the textbook θ = 0.5 (Solar
  preset: median 0.001 %, worst 0.012 % force error). Softening is 100 km
  (`SOFT2`).
- Above the threshold the octree evaluates **cold** bodies (rung 0, active once
  per block) and direct sums evaluate the **hot** ones (rung ≥ 1, active every
  sub-tick). The split is by rung, not by the size of the active set, so a body
  sees one evaluator for the whole block. Keying it on `active.len()` instead
  gave every hot body a tree force on the all-active sub-tick and a direct sum
  on the others; that once-per-block discontinuity pumped the Solar System's
  Pluto–Charon system until Styx was unbound after ~40 d
  (`am_eval_forces_splits_by_rung_not_by_active_set_size`). The tree is built
  on the block's final sub-tick, the only one cold bodies are evaluated on, from
  the positions they are evaluated at; a tree built at block start was a full
  step stale and widened Nereid's orbit by 10 % in 3.4 yr.
- Adaptive block stepping: a body on rung r advances `DT / 2^r`, and the step is
  Yoshida 4th order with a per-step velocity limiter, so close encounters stay
  stable without global sub-stepping.
- At slow playback the renderer interpolates body positions between the last two
  completed physics steps. At `0.01×` a physics step is ~0.42 s of wall time, so
  without this the scene would freeze and jump; the interpolation is
  presentation-only and never changes the physics state.
- 1PN and 2.5PN post-Newtonian terms: periapsis precession, and the
  gravitational-wave inspiral of very tight pairs.

**Stars**
- Main-sequence mass–luminosity and mass–radius from log–log interpolation over
  measured anchors (`STAR_L_TABLE`, `STAR_R_TABLE`: Pecaut & Mamajek 2013 below
  the Sun, Schmidt-Kaler above; 0.08–100 M☉, exact at 1 M☉). Implied effective
  temperatures run 2 500 K to 43 000 K, so the drawn star colours are the
  observed ones; the two tables must move together or the HR diagram drifts.
- Lifetime t = 10 Gyr · M / L, floored at 3 Myr for stars. Brown dwarfs,
  remnants and non-positive masses have no main sequence and return infinity,
  so `age / t_life` stays finite for degenerate input.
- Radius and luminosity grow along the main sequence (`EVO_MS_RADIUS_GROWTH`
  0.4, `EVO_MS_LUM_GROWTH` 0.9: the Sun runs 0.7 → 1.35 L☉), normalised so a star
  46 % through its main sequence (`EVO_MS_REF_FRAC`) has exactly the mass–radius
  and mass–luminosity value — a newborn Sun is *dimmer* than 1 L☉.
- Main-sequence winds: a Reimers-type rate (Ṁ ∝ L·R/M, about 2e-14 M☉/yr for
  the Sun) shrinks every star over its life, so its planets drift outward
  adiabatically; a close companion captures a fraction of the wind.
- System ages follow a three-component local star-formation history: 65 %
  thin disk (uniform 0–11 Gyr), 25 % young (2.5 Gyr e-folding, truncated at
  11 Gyr), and 10 % thick disk (10–13 Gyr). The median is ~5 Gyr, a quarter of
  systems are younger than 2 Gyr, and the 10 % thick-disk tail is what lets a
  few Gyr-old giants and old debris belts appear at their observed rates.
- Giant phases, supernova kicks, white dwarf / brown dwarf cooling, remnants.
- Spectral class `star_class` runs M..O, with the B/O divide at 16 M☉: an O star
  reads as "O-type star" in the body list and the inspector rather than as its
  neighbour, and O stars draw bluest in the temperature-less colour fallback.

**Climate**
- `equilibrium_temp(s)` assumes Bond albedo 0.3 (255 K at 1 S⊕);
  `equilibrium_temp_albedo(s, a)` takes any albedo.
- Habitable zone uses Kopparapu et al. (2013) flux limits that depend on the
  star's effective temperature (`hz_flux_limits`); the renderer draws it as a
  translucent 3D shell around each star (`Z`).

**Planets**
- Brown-dwarf primaries (15 % of systems) follow the substellar mass function dN/dm ∝ m^-0.3.
- Giant mass is capped at about 1 % of the host mass.
- Rocky density rises with mass (∝ M^0.19). Above ~2 M⊕ planets may keep a gas
  envelope (sub-Neptunes), stripped by photoevaporation at high flux (radius valley).
- Hot Jupiters are inflated up to ~25 % above ~150 S⊕.
- About 25 % of rocky planets of 0.3–50 M⊕ with room in their Hill sphere get an
  impact-formed moon of 0.3–3 % of the planet's mass.
- A spawned planet is *labelled* from its host's light, using the same
  equilibrium temperature as its colour (`planet_thermal_class`, bands at
  250 / 900 / 2000 K): `frozen rocky world` → `temperate rocky world` →
  `hot rocky world` → `lava world`, and `gas giant` → `warm gas giant` →
  `hot Jupiter` → `ultra-hot Jupiter`. With no host light to judge by (a black
  hole, or a parent cache that is stale after an edit) the label falls back to
  the mass class alone.
- A planet or moon is *drawn* from the same climate (`surface::surface_look`):
  - Giants: banded gas giants (fewer, muted bands on colder, hazier ones;
    ultra-hot ones dark by reflection and seen by their glow, brightest on the
    day side when locked), methane-blue ice giants (slightly bluer when
    colder) and pale hazy warm sub-Neptunes.
  - Rocky worlds and moons: cloud-decked runaway greenhouses, ocean worlds with
    continents, clouds, caps and a sun glint, global oceans on icy worlds that
    migrated inward, snowballs, eyeball worlds (tidally locked: open sea under
    the star, ice beyond), dry deserts under thick air (moist-greenhouse or
    M-dwarf water loss), dusty Mars-like deserts, cratered airless rock with
    maria, lava worlds (molten only on the day side when locked), orange haze
    (Titan), ice shells (clean with lineae when tidally resurfaced, dark and
    cratered when not, tholin-stained far out) and sulphur volcanism on
    tidally heated moons.
  - Evaporating planets trail a tail: a faint hydrogen cloud from a hot gas
    envelope (drawn although it shines only in the ultraviolet) or a dust tail
    from a small disintegrating rocky planet.
  - White dwarfs take their colour from their cooling age and T-type brown
    dwarfs are magenta.
  - Age: a young system looks young — no land plants before ~0.5–2 Gyr, a
    near-global ocean with basalt islands (Hadean), no maria on its moons and
    fewer craters, and unoxidised grey dust on its deserts.
  - Impact melt: a melted body follows its own cooling (`temp_k`) — a magma
    ocean of crust plates and glowing cracks (in a rock-vapour glow above
    ~1800 K), then, on a world that holds air, a steam deck until ~300 K, then
    its climate look again. The Moon scenario's Earth spends ~1000 years
    molten.
  - The texture is procedural noise on the body-fixed sphere, seeded from the
    body id, so each world keeps its own look and turns with its spin; detail
    is added as the disc grows on screen. Lighting is Lommel–Seeliger on
    airless bodies, with atmospheric limb glow and terminator reddening,
    tinted by the star's colour.
  - Rings: generated giants get the rings real giants have, mostly faint and
    dark, sometimes a bright icy one when cold; preset and named planets keep
    only their own. A ring is drawn by optical depth: its opacity is
    `1 − exp(−τ)` with τ = 3Σ/(4ρa) for 0.25 m ice particles (Saturn's
    measured ring gives ~0.7, the other giants' are nearly invisible), with a
    seeded radial structure (thin inner ring, dense main ring, a division,
    ringlets), a dark unlit face, and the planet's shadow. Clumps along the
    ringlets orbit at the Keplerian rate (inner ringlets overtake outer ones),
    held to the same real-time cap as planet spin so a fast ring never
    strobes.
- Gas giants in ~70 % of systems carry 2–6 regular moons (the first pair in a
  2:1 commensurability, and neighbouring moons at least four mutual Hill radii
  apart), and ~10 % of those get a captured, retrograde
  irregular at a few Hill radii. Spawned moons stay inside 0.25 Hill radii
  (`MOON_SPAWN_HILL_FRAC`, half the radius `find_parent` uses to *classify* a
  moon), so the inward migration of the early-evolution pass cannot push one
  outside its planet's Hill reach and silently re-parent it to the star.
- Spawn statistics, measured with `cargo run --release --example spawn_census`
  (2000 seeds at 600 bodies, early evolution off): primaries follow a Kroupa
  (2001) IMF over [0.08, 50] M☉ with the two-piece branch weight taken from the
  integral itself (61.4 % below 0.5 M☉, median 0.33 M☉); ~30 % of systems have a
  companion — a stellar one from `binary_fraction`, or a wide 13–80 M_J brown
  dwarf at 10–300 AU for ~1 % of FGK singles (the brown-dwarf desert keeps it
  wide). Planet occurrence on each component of an S-type pair is halved inside
  ~10 AU and returns to the single-star rate by ~100 AU, and a few percent of
  close pairs are circumbinary (`CBP_OCC_MAX`);
  ~1 % of FGK hosts get a hot Jupiter and half of those keep a distant giant
  beyond 1 AU (Knutson 2014); ~2 % of chain-free hosts get a 5–20 M⊕ Neptune at
  0.04–0.15 AU, clear of the P < 4 d desert; ~0.7 % get an ultra-short-period
  planet (P = 0.2–1 d, 0.5–3 M⊕); ~6 % of systems host a giant, boosted
  10^(2[Fe/H]) for metal-rich hosts; and a planetesimal belt survives around
  ~80 % of old stars and ~90 % of young ones. That is the *intrinsic* rate; the
  IR-excess proxy (`debris_excess_detectability`) yields ~26 % of old
  solar-type systems, close to the observed survey rate, because most belts are
  too faint to detect. Chains space neighbours by
  a 1.4–2.2 period ratio, floored at 8 mutual Hill radii. The channels are
  correlated where the data say they are: a cold giant host is about twice as
  likely to keep an inner chain, warm Jupiters appear in a substantial
  fraction of giant hosts, and a chain inside a packed multi-giant system is
  suppressed by a private-stream joint prior (2000-system matrix census at 60
  bodies, `joint_architecture_matrix_matches_literature`). The census now also
  reports the median system age (~4.7 Gyr, 7 % under 0.5 Gyr), the median
  stellar spin period (~44 d), and Jupiter-family versus Oort-cloud comets.
- Every component of a multiple is its own system. In an S-type pair each star
  gets its own planetary system and belt inside its own Holman–Wiegert zone,
  with the body budget split by mass (the host keeps at least half), so a wide
  pair shows two populated systems rather than one star with planets and a bare
  companion. A tertiary or quaternary star of a hierarchy carries a planetary
  system of its own inside its Hill sphere (out to 60 AU) *and* a cold debris
  ring (0.15–0.5 Hill radii, starting outside the frame's own stability limit,
  with its outer edge capped at 10 snow lines, so an M dwarf's ring stays a few
  AU out and an A star's can reach 56 AU). The ring's measured mass is 0.2×
  `belt_mass_earth_outer` rather than one tracer-mass draw per body, so the
  body-count slider changes its resolution, not its mass. Every star of a
  multiple is therefore a system rather than a bare point mass.
  All of it draws from private streams seeded from the pair or the star, so no
  seed is renumbered. `spawn_census` reports both the fraction of multiples
  where every star has bodies and the fraction of outer stars with planets.

**Inclinations**
- Every orbit is 3D. Each planetary system draws its own flatness (Rayleigh
  scale log-uniform 0.7–4.2°, so Kepler-flat ≈1° up to dynamically hot ≈4°);
  small-body populations use their own dispersions — asteroid belt 7°, Hilda 8°,
  Trojans 12°, cold Kuiper 2°, hot/resonant/scattered Kuiper 10–15°,
  short-period comets 12°, Centaurs 11°, near-Earth objects 8° — and
  long-period comets (a > 200 AU) are isotropic.
- The two stars of an S-type pair keep **independent** protoplanetary discs:
  each component's whole frame (planets, moons, belts, comets) is tilted by a
  separation-dependent law — Rayleigh 6° inside 20 AU, Rayleigh 15° at
  20–100 AU, isotropic beyond — so the pair's two planetary systems need not be
  coplanar with each other or with the binary orbit. A tilted frame's outer
  stability limit is shrunk by `1/(1 + sin i)`, which keeps every planet's
  Kozai-lifted apastron inside the Holman–Wiegert limit. The simulated span is
  far shorter than a Kozai period, so the cycles are enabled but not resolved;
  what the model gets right is the initial mutual inclination. A circumbinary
  (P-type) disc stays in the pair's plane: it formed there.
- `set_inclination_scale(s)` is a global multiplier on every draw: 1 is the
  default (realistic), 0 makes every orbit coplanar, which is what
  `examples/baseline.rs` pins. The slider is in **Advanced > Physics**; the dock
  also reports the inclination of the selected body.
- Every spawned planet also carries a spin pole (`Bodies::pole`, a world-space
  unit vector). Random planets draw their obliquity from a private stream keyed on
  the body id and initial mass: most are near their orbit normal, with a broad
  tilted tail and a small isotropic component (gas giants widest, rocky
  planets narrowest). Regular moons and rings follow that equatorial plane;
  irregular moons keep their own captured retrograde orbits. A preset can pin
  the pole with `"obliquity_deg"` (and `"pole_node_deg"`), and a ring can
  override it with `"inc_deg"`/`"node_deg"`. A moon can set
  `"inc_from": "equator"` to measure its own `inc_deg`/`node_deg` from the
  planet's equator; the default is `"orbit"`.
- The Solar System preset carries measured obliquities: Mercury 0.034°, Venus
  177.4°, Earth 23.44°, Mars 25.19°, Jupiter 3.13°, Saturn 26.73°, Uranus
  97.77°, Neptune 28.32°, Pluto 122.53° and Chariklo 57.8°. This is what puts
  Saturn's rings at 26.7° and Uranus' at 97.8° instead of nearly flat. Pole
  nodes default to 0 and are measured from the orbit's ascending node; the
  measured magnitudes are what the ring/moon alignment pins, while the azimuth
  is not currently measured.
- Solar System phases are drawn per spawn, so bodies held in a mean-motion
  resonance derive theirs from their partner instead: a planet or moon can set
  `"resonance": { "with": "Neptune", "p": 3, "q": 2, "angle_deg": 180 }`,
  which places it with `p·λ − q·λ_with − (p − q)·ϖ` at that angle. Pluto,
  Orcus and Ixion start at the 3:2 libration centre with Neptune and Hyperion
  at the 4:3 centre with Titan; with drawn phases one seed started Pluto 8.6 AU
  from Neptune and brought Hyperion within 1.4 Titan Hill radii of Titan.
- The octree, osculating elements, moon orbits, orbit lines and the timeline are
  all 3D; nothing is projected onto the ecliptic.

**Collisions**
- Planet-class bodies (`Planet` and `DwarfPlanet`) share one impact model:
  slow head-on encounters merge, grazing fast ones hit-and-run, and
  high-energy impacts fragment. Stars, brown dwarfs, and compact remnants
  remain merge-only.
- Each pair is resolved at its own **time of contact**, reconstructed from the
  swept segment, then advanced over the rest of the step. A fast impactor
  therefore merges where it actually hit, not where it ended the step.
- The live disruption threshold combines the gravity regime with a material
  strength regime derived from `BodyClass`, bulk density, porosity, and radius;
  it is evaluated for the **more fragile** collider, so a comparable-mass hit
  disrupts both. `q_star_rd` remains the Earth-density gravity reference used by
  regression tests.
- The accretion→erosion transition is a ramp over `MERGE_BLEND` of the merge
  velocity boundary, not a hard threshold; grazing impacts above `X_HIT_RUN_MAX`
  in `Q/Q*_D` disrupt instead of hit-and-running. A slow graze lofts less disk.
- Fragments conserve mass, momentum, and angular momentum, inherit (or blend)
  the parents' bulk density, and split their **class** between the two parents
  by mass fraction (a rocky target + icy impactor makes rocky and icy
  fragments); the density is the mass-weighted blend. The resolved disk is
  capped by the event's ejecta budget, so its recorded mass can never exceed
  what the impact threw off. Ring particles from a tidal disruption are the
  disrupted body's material (its density, iron fraction and post-shock
  temperature), and the planet takes the ring's opposite first moment and
  momentum so the planet+ring centre of mass is preserved. A survivor whose
  spin exceeds the strengthless breakup limit sheds the excess as an
  equatorial debris pair instead of keeping an impossible rotation.
- Hit-and-run uses the restitution the grazing-impact literature quotes
  (0.3–0.5); it does not apply the speed damping used by rubble bounces, which
  at the branch's 1.2+ escape speeds would collapse the bounce to ~0.1. A
  planet-class survivor is the more massive body: every fragment is created as
  a planet regardless of size, so the kind ladder alone would let a pebble
  keep a dwarf planet's identity.
- Resolved pairs carry no post-collision immunity; only newborn fragments do
  (they are created inside another body's contact sphere).
- The fragment count and the largest-remnant mass are still sub-grid estimates;
  there is no collisional cascade or hydrocode. Known limits are documented in
  `src/physics/AGENTS.md` (per-pair softening, the dust overlay's open budget,
  the flat disk profile, the hit-and-run edge, and the Yoshida contact
  velocity); the fast suite pins the energy booked by a contact-time
  reconstruction.

**Tides and spin**
- Planets and moons have spin (day length lazily initialised: 10 h giants, 24 h
  others). Stars are spawned with a rotation period from the Skumanich law,
  `P ≈ 25 d · √(age / 4.6 Gyr)` with a mass dependence (M dwarfs slower,
  massive stars faster) and a 0.12-dex scatter: the Sun gets ~24 d, a 100-Myr
  star ~3.6 d, a 10-Gyr star ~38 d. Brown dwarfs start at 0.5–2 d. The spin
  *magnitude* comes from a private stream keyed on the body; the separate
  `Bodies::pole` carries obliquity for satellite and ring geometry. Spin is a
  full angular-momentum vector: a planet's birth day starts along its pole,
  and tides and collisions torque that vector (and update the pole) rather
  than assuming +z.
- Every bound pair runs a tide in *both* directions: the host's bulge
  takes angular momentum from the orbit into the host's spin (inward migration
  while the host rotates slower than the orbit, outward while it spins faster),
  and the planet's bulge despins it toward corotation — tidal locking — and
  circularises the orbit (Hut 1981's eccentricity term, so a fast-spinning
  host cannot pump a synchronous moon's eccentricity). Tides act inside
  `TIDAL_MAX_RADII` (50 host radii). Close binary stars circularise during the
  run.
- Planet-raised tides run at `PLANET_BOOST_REL` (10⁻² of the stellar rate):
  planets are far more dissipative than stars.
- Bodies whose tidal despinning time is short compared with the system's age
  (three e-folds inside it) are **spawned already locked**
  (`lock_despun_planets`): hot Jupiters (~3×10³ yr at 0.02 AU), close rocky
  planets and moons. A hot Jupiter on a 10 h birth day has Ω_p ≫ n, so its own
  tide would drive it *outward* until it locked and the host's inward tide
  would never get to act; locked, it inspirals as observed. Distant planets
  keep their birth day — Jupiter really is supersynchronous.
- Spin transfer stops at corotation so a light body cannot overshoot.
- A neutron star takes the collapsing core's angular momentum with it:
  `ns_birth_spin` draws a log-uniform period (50 ms–3 s, with 10 % recycled to
  1.6–30 ms) from a **private stream seeded from the body id**, so a remnant
  forming mid-run does not renumber anything. That spin is what the label reads:
  `millisecond pulsar` ≤ 30 ms, `pulsar` ≤ 30 s (the death line), plain
  `neutron star` beyond. A preset can pin the measured period with
  `"spin_period_s"` (B1257+12 = 6.22 ms, B1620−26 A = 11 ms), and a preset that
  declares a neutron star without one still gets a birth spin. Tides never reach
  these bodies — the planets of a pulsar sit millions of host radii outside
  `TIDAL_MAX_RADII` — so the spin is dynamically inert.
- `tidal_heating_w` (Peale 1979) is shown in the planet panel and added to the
  climate estimate and the colour, so a tidally worked moon is warmer than
  sunlight alone makes it.

**Binaries**
- Roche-lobe mass transfer. If the donor is too heavy relative to its partner
  (q > 3 main-sequence donor, q > 1.4 giant donor) the transfer is unstable and the
  pair merges in a common envelope. Stable transfer is orbit-averaged, so a
  circular binary stays circular and conservative transfer follows
  a ∝ (M_d M_a)⁻². The donor gives up mass no faster than its thermal
  (Kelvin–Helmholtz) rate, and a white dwarf, neutron star or black hole keeps
  at most its Eddington rate; the rest is blown out of the system. Both limits
  run on the stellar-evolution clock, so at 1× aging the transfer takes its
  real 10⁵–10⁷ years and the aging multiplier speeds it up.

**Circumplanetary disks**
- Debris bound to a planet is dragged toward the circular orbit about it by the
  Advanced tab's "disk drag" switch, which models the gas of a protolunar disk:
  the eccentricity and tilt an impact leaves behind damp within a few orbits while
  the angular momentum is preserved. The stopping time scales with body size, so
  moonlets circularise quickly and the body they build barely feels it; the disk
  rubble also feels a small sub-Keplerian headwind (`DRAG_ETA_RUBBLE = 1e-4`) that
  drains the outer disk inward over a few thousand orbits (years, the physical
  protolunar-disk drainage time), while the assembled Moon is exempt. The
  drag stops entirely when the gas lifetime ends (`Bodies::disk_gas_until`, tens
  of years for the giant-impact disk): a headwind that ran forever would keep
  draining the disk and drag the Moon into Earth. The Moon-forming scenario uses
  a gas-rich disk deliberately: without the drag the resolved disk heats itself
  through elastic bounces, reaches e ≈ 0.9 and rains onto Earth. With it, the
  disk's clumps circularise and coalesce under their own collisions
  (`debris::coalesce_debris`, plus gas-assisted sticking in `collide`), assisted
  by unresolved pebble accretion. There is no seeded embryo and no sub-grid
  completion on the live path: the Moon's mass, its orbit and Earth's day are
  all outcomes. The molten disk cannot clump inside its fluid Roche limit
  (~2.9 R⊕), so the Moon assembles outside it. The assembly is chaotic, so the
  result varies from run to run. The Moon forms in three stages, as in
  Salmon & Canup (2012). Most of the impact disk starts inside the Roche limit
  as a molten melt disk, drawn as a glowing ring rather than as bodies. The
  outer clumps build most of the Moon within about a decade. The Moon's
  resonances then hold the melt disk back while the Moon recedes. Finally the
  melt disk spreads to the Roche limit and feeds the Moon new moonlets for
  centuries. Over 16 slightly perturbed runs to 400 years, the canonical
  encounter gives 0.84–0.93 M_Moon (median 0.90) at 4.7–5.0 R⊕, e ≈ 0.01 and
  a ~3.7 h day, with about 30 % of the Moon arriving from the melt disk.
  Impact-heated rock glows orange and fades as it cools radiatively (a
  300 km clump in decades, Earth over centuries). The staged
  `MoonEmbryo`/`MoonSeed` API remains available to the tests as a
  deterministic rig, but the app never uses it.

**Migration and resonances**
- Young stars (under ~20 Myr) have a gas disk that fades with a 2 Myr e-folding time,
  so migration happens by default in young systems. The "force gas disk" checkbox
  adds one around every star regardless of age. The disk applies torques to every
  planet: orbits shrink (Type I, ∝ 1/mass up to 100 M⊕, slower Type II above), eccentricities
  damp 50× faster, and the torque switches off at an inner edge of max(3 R_host, 0.05 AU).
  Planets stack at the edge and converging pairs are captured into resonances.
  Giants that open a gap drift at the disk's viscous rate (Type II, ~4×10⁵ yr
  for Jupiter at 3 AU). Migration runs on the stellar-evolution clock, like the
  disk's own dispersal, so physical mode at 1× aging is real time; accelerated
  mode adds a fixed 300× (`MIGRATION_SPEEDUP`).
- Spawn already places ~30 % of compact chains just wide of 3:2 or 2:1.
- Old giant hosts get an orbit-averaged **formation-history pass** at spawn
  (`P_MIGRATION_HISTORY`, 60 %): each giant's orbit is shrunk by 10–30 % (the
  fraction set by its disk migration time, `MIGRATION_HISTORY_TIME / τ_a`),
  scaling the relative state so eccentricity and orbital phase are preserved.
  The result is accepted only if the giant ordering and mutual Hill spacing
  survive; otherwise it is restored. This represents the migration that
  happened before an old disk dispersed; young systems are skipped because they
  get the live early-evolution pass instead. It is an end-state proxy, not a
  formation simulation: no in-situ growth and no N-body integration.
- After that, `P_SCATTER_HISTORY` (25 %) of old giant hosts get a **scattering
  end-state**: a Rayleigh kick in eccentricity (capped at 0.8) and inclination
  (up to 40°), at fixed semi-major axis, with each moon moved rigidly by its
  giant's Δ state. The kick is kept only if the layout remains Hill-stable and
  no two giant orbits cross; otherwise every giant is restored exactly. Hot
  Jupiters inside 0.1 AU are never kicked. This is what makes old field giants
  eccentric without an N-body integration.

**Small bodies**
- Yarkovsky transverse acceleration for belt, Trojan, Hilda, debris and
  near-Earth bodies under 100 km. A deterministic private spin gives each one
  an obliquity; the diurnal and reduced seasonal terms use it, and a capped
  YORP torque slowly changes the spin.
- Radiation pressure: the dust model's β = F_rad/F_grav also acts on bodies. It is
  negligible for planetesimals (β ≈ 1e-10 at 100 km) and passes the 1/2 blow-out
  limit only for sub-micrometre grains.
- The inner belt is carved by the planets that exist: gaps at the 3:1, 5:2 and
  2:1 resonances with the outermost giant, and a mass scaled by the compact
  chain that cleared it.
- The belt body budget (`belt_budget`) is shared between parts in proportion to
  their mass, which starves a low-mass inner belt: the Solar System's main belt
  declared 0.8 % of the belt mass and got 87 of its 1000 tracers, while the
  Kuiper belt took the rest. A preset can therefore pin a part's count with
  `"tracers": n` (the Solar System asks for 300 main-belt and 200
  cold-classical tracers; the cold classical belt holds only ~3e-4 M⊕ and
  would otherwise get a handful). A pin is a
  *reallocation* — the count comes out of the same budget, so the system spawns
  no extra bodies and costs no extra step time. Procedurally generated belts
  never pin, so every seed keeps its exact layout. The Solar System's own budget
  is 1400, which puts it at 1533 bodies and ~10 steps/s; the belt is shared
  300 main belt / 1042 Kuiper / 28 Trojan / 30 Hilda.
- A belt's *physical* mass comes from the belt model
  (`belt_mass_earth`, `belt_mass_earth_outer`); the tracers only sample it, so
  the body-count slider changes how finely a belt is resolved, not how massive
  it is. Detection is modelled separately in `debris_excess_detectability`:
  the planetesimal mass is converted to a dust cross-section at the blow-out
  size, and the resulting 24-μm flux ratio is compared with a survey
  threshold. Most belts are intrinsic but undetectable — ~80 % of old stars
  keep one, while the proxy yields ~26 % of old solar-type systems, matching
  IR-excess surveys. The spawner carries the per-system probability out in
  `SystemInfo.belt_ir_expected`, and `spawn_census` prints the intrinsic rate
  beside the proxy yield.
- A system carries a Poisson handful of evolved comets (mean 2.5, capped at 8)
  with semi-major axes of 20–500 AU — the ecliptic and Halley-type populations.
  The Oort cloud proper is not modelled: it lies beyond the culling radius.
  A separate private-stream channel adds 0–2 **Jupiter-family comets** at
  3–6 AU with e = 0.2–0.6 and an 8° inclination spread, using only body budget
  that belts, long-period comets and background debris left unused. The census
  prints the two families separately.
- A giant-free system with a cold Neptune (10–50 M⊕ beyond the snow line) gets
  a **Neptune-sculpted** small-body architecture rather than a sparse one: the
  Kuiper belt starts at the Neptune's 3:2 resonance and the 2:1 resonance sits
  inside it, the scattered tail's pericentre is tied to the Neptune's orbit,
  and the asteroid belt ends at 60 % of the Neptune's semi-major axis. Trojans
  and Kirkwood gaps are omitted: a Neptune-mass perturber does not carve the
  deep gaps Jupiter does.
- The two populations *between* the belts and the planets are Centaurs (icy
  escaped KBOs, log-uniform 5–30 AU, e ≤ 0.7) and near-Earth objects (rocky,
  0.6–1.3 AU, e ≤ 0.6 — the population Yarkovsky is measured on, and active
  asteroids are the other rocky origin in its allow-list). The spawner fills
  them from whatever body budget the architecture left unused and from a
  private stream seeded from the system seed, so no existing draw moves and
  no system exceeds its requested body count; single-star systems only,
  since a 5–30 AU orbit is not stable beside a companion. A preset can author
  either with `"origin": "centaur"` / `"neo"`.
- Four more origins are available to presets:
  **Damocloid** (dark Halley-type asteroid), **active asteroid** (main-belt
  body with a coma; it feeds the same tail/dust path as a comet),
  **interstellar comet** (an icy 2I/Borisov-like visitor) and **irregular
  moon** (a captured retrograde moon declared inside a preset planet's
  `moons` array with `"origin": "irregular_moon"`). A scenario-only
  **moon embryo** origin is written by the Moon-forming disk, not by presets.
  The canonical names are accepted by the preset parser and round-trip through
  saves (`moon_embryo` since save version 9). The underlying
  `spawn_interstellar_object` / `spawn_rogue_planet` helpers stay
  available to code and tests; the Generate tab no longer exposes direct
  visitor buttons.
- Rings are up to 30 icy particles in the planet's equatorial plane (`add_ring`
  and `add_ring_with_equatorial`: the panel's slider spawns 1e-4 of the planet's
  mass over 1.4–2.6 R_p — visible but ~4000× Saturn's 2.6e-8). The legacy
  `add_ring_with` keeps the old orbital-plane behaviour. A preset declares the
  measured ring instead, in planet radii: `"rings": { "particles": 30, "mass_frac": 2.6e-8, "r_in": 1.24,
  "r_out": 2.33 }`; an optional `"inc_deg"`/`"node_deg"` overrides the
  planet's pole for a deliberately non-equatorial ring, with the node measured
  from the planet's orbital ascending node. The particles come from
  their own seeded stream, so a ring never renumbers a preset's phases, and an
  over-heavy ring (> 1e-3 M_p), one starting inside the planet, or one that
  would contain a declared moon raises a warning. `solar_system.json` gives
  all four giants their rings: Saturn's
  bright main rings at their real mass, and Jupiter's, Uranus' and Neptune's
  tenuous ones as faint dust bands (Neptune's five named rings as one, without
  the transient Adams-ring arcs). Jupiter's band stops at 2.4 planet radii, just
  inside Amalthea's orbit: the real gossamer rings extend past the moon, but a
  ring and a moon cannot share a two-body model, so the declared band is the
  part that does not contain one. The centaur Chariklo carries the only
  non-giant ring in the library: its two narrow bands at 2.6 planet radii,
  resolved into four particles. Each spawned ring also records a visual
  `Bodies::rings` group (radii, plane normal, opacity, colour), which the
  renderer draws as an annulus split into far and near halves; the group is
  saved since save version 7.

**Preset data**
- A preset's `a_au` is the value that reproduces the observed period with the
  mass it declares, so `preset_planet_periods_match_real` holds every measured
  planet to 2 %; where a paper rounds `a` to two figures (PSR B1257+12's 0.19 and
  0.46 AU) the JSON carries the third digit. The other measured quantity is the
  radius: a preset stores a mass and a bulk density, so
  `preset_planet_radii_match_measured` recomputes `radius_from_density` and holds
  every transit-measured body to its error bar — a density typo cannot hide
  behind a plausible-looking mass. `preset_planet_masses_match_measured` is the
  other half of that pair: the radius is `radius_now(m, rho)`, so a mass that is
  wrong by a factor still reproduces the right radius when the density is wrong
  by the same factor the other way, and no other test read a preset's mass at
  all. `preset_planet_masses_and_densities_stay_physical` is the coarse net
  underneath both tables, over every planet and moon in the library: it catches
  a `density_gcc` entered in kg/m³ or a `m_earth` entered in Jupiter masses,
  which is a unit slip rather than a stale measurement.
  `moons_sit_well_inside_the_parent_hill_sphere`
  keeps every moon inside half its parent's Hill radius (the Moon, at 27 %, is
  the tightest case) and outside the parent's body, and
  `trojans_sit_at_the_lagrange_points_and_hildas_in_the_3_2_resonance` pins the
  two resonant placements to 60° ± 20° and `a_giant·(2/3)^(2/3)`.
  Belt `mass_frac`s sum to 1.0 because the spawner multiplies them by
  `total_mass_earth` without renormalising — one number is both the inner and
  the outer budget — and a belt
  in a multiple system must name its `host` (`"barycentre"` for a circumbinary
  belt), or its Kepler velocities use the primary alone.
  `every_preset_json_on_disk_is_embedded` keeps `assets/presets/` and
  `PRESET_SOURCES` in step.
- The Solar System's small bodies are the one place a preset can be wrong in a
  way no table above sees: a TNO copied with `a_au` in kilometres still spawns,
  still has a finite position, and its period is whatever its wrong `a` implies.
  `solar_system_small_bodies_sit_where_they_belong` therefore pins each
  population to its radial band (main belt, Centaurs 12–17 AU, TNOs > 30 AU, the
  comets' `e > 0.8` and inner perihelion) and checks that the two Centaurs carry
  `BodyOrigin::Centaur` — a tag nothing else in the library uses, so a typo
  would silently produce two more planets. Their elements come from the JPL
  Horizons API, their masses from Horizons' GM where one exists and from
  `RAD × density` where it does not, so each radius lands on the measured
  diameter (`preset_planet_masses_and_densities_stay_physical` is the net under
  that).
- The loader's warnings — a planet outside its host's stability limit, a belt
  with no host in a multiple system, an unphysical ring, an unknown host, an
  unknown `origin` (a typo'd `"centuar"` becomes a plain spawned planet, loudly)
  — are returned by `spawn_from_preset` and logged to the event log when the app
  loads a preset, so a bad JSON is visible in the UI rather than only in a test.
  An unknown belt population `kind` is the one field that does not degrade
  gracefully: `parse_preset` runs `BeltPreset::to_spec` at load, so a typo'd
  `kind` fails `load_presets()` outright (`belt_preset_unknown_kind_is_rejected`)
  instead of quietly becoming a Kuiper belt — the kind decides which population
  owns the belt's mass share, and the wrong label would be worse than a loud
  error. A typo'd `origin`, by contrast, only warns.
- Every preset carries `"reference"`: where its numbers came from. The field
  names the discovery paper, the measurement that pinned a mass or radius, and
  the catalogue to check it against —
  `"reference": "Lissauer et al. 2011, ApJS 197, 8 (discovery); Lissauer et al.
  2013, ApJ 770, 131 (TTV masses); NASA Exoplanet Archive"`. Nothing reads it
  at runtime; `every_preset_declares_its_reference` requires every preset to
  have one, and rejects a placeholder by demanding a year or a catalogue name.
  Systems whose numbers are catalogue values rather than one paper's result
  (`algol`) say so instead of inventing a citation.

**Visuals**
- Planet and moon surfaces follow their climate; see the `surface_look` entry
  under **Planets**.
- Stars are limb-darkened (I = 1 − u(1 − μ), u from colour: red stars darken
  more than blue ones).
- Active comets show a feathered blue ion tail pointing away from the host and a
  shorter, curved, brighter dust tail that lags the nucleus, plus a coma at the
  nucleus (`render::build_comet_tails`, `comet_activity_from_au`). Activity
  switches on inside ~4 AU and then falls as 1/r²; a tail too short to span two
  pixels is dropped in favour of the coma, so a distant comet is a point with a
  smudge rather than a lampshade on a sub-pixel nucleus.
- Black holes are ray-traced through Schwarzschild spacetime: the shadow, the near
  side of the disk in front of it, the far side bent over the top and under the
  bottom, and the photon ring from rays that circle the hole (rays near the
  critical impact parameter are integrated three turns deep, the rest stop after
  one and a half).
- The disk lies in the plane of the angular momentum of the matter around the
  hole (`physics::disk_normal`), so it turns with the camera instead of keeping
  one fixed pose in view space, and its peak temperature follows the hole's mass
  (white-hot for a stellar-mass hole, deep orange for a supermassive one). A hole
  with nothing falling in keeps a compact, fainter inner flow rather than going
  completely dark; feeding it (a donor overflowing its Roche lobe, or a very
  luminous star within 100 AU) grows and brightens the disk. Bodies farther than
  the hole are painted before its shadow and bodies in front of it after, so the
  shadow occludes what is behind it without swallowing what is in front.

### Generate tab

The Generate tab is a scrollable library of the 39 real-system presets, with a
search box and a **reload** button. Each row shows the system name, primary
type, planet count and age; selecting a row shows its reference, mass,
metallicity, moons, companions and belts, with a **Load system** button. The
Solar System keeps its dedicated spawn path.

Below it, **Scenarios** offers eight curated experiments: a Moon-forming giant
impact, hot-Jupiter migration in a gas disk, Algol-type mass transfer, the late
life of a Sun-like star, accretion onto a 10 M☉ black hole, a core-collapse
supernova, a packed giant-planet instability and a stellar flyby. Loading one
also sets the speed, star-aging multiplier, gas-disk / disk-drag / mass-transfer
/ SN-kick switches and camera focus that make the process visible, and opens the
scenario paused. The Moon-forming impact frames Earth and Theia together (the
encounter happens 1 AU from the camera otherwise) and the stellar flyby frames
the giant and the passing star together; the app then leaves the speed, zoom
and pause entirely to the user. The impact produces the circumplanetary
disk directly: several hundred resolved fragments appear on their orbits at the
contact step and assemble the Moon through their own gas-phase coagulation, gas
drag, the disk's satellite torque and pebble accretion over the disk's gas
lifetime. Most of the disk mass starts inside the Roche limit as a glowing melt
ring. After the gas is gone, that ring keeps spawning moonlets that join the Moon
for centuries. Nothing re-places or tops up the Moon. The tuned
encounter is the canonical 45° impact (b ≈ 0.707, ~1.12 v_esc, a ~166-day
approach); the measured outcome is under **Circumplanetary disks**. The
assembly is not fully converged (a 2× sub-clump run gives 0.96 lunar, a 4×
one none); the resolution uncertainty is documented in `src/physics/AGENTS.md`.
At 0.25× the gas phase takes several minutes; the melt-ring era runs for
centuries of simulated time, so raise the speed to the maximum to watch the
Moon finish. The Sun is the ~50 Myr-old young Sun of the impact era (~70 % of
today's luminosity), and stellar aging is frozen so it does not evolve during
the approach.

Any JSON file dropped into `user_presets/` appears in the same library with a
**user** badge; parse errors appear as red rows instead of stopping the app.
The folder is git-ignored.

Below the library, **Random system** generates a realistic field population.
For a single system, the primary-type selector offers Any, single star,
binary/multiple, brown dwarf, white dwarf, neutron star and black hole, and the
age can be drawn from the star-formation history or fixed with a slider. These
are *constraints on the same IMF, age distribution and remnant relations*, not
arbitrary overrides: a black hole is a massive progenitor that has had time to
die, a 12 Gyr single star is necessarily low-mass, and a remnant's slider has a
type-dependent minimum age. Early evolution is on by default but only runs for
systems younger than 0.5 Gyr (the gas-disk phase is part of that young pass);
old and remnant systems skip it automatically. The global switch lives in
**Advanced > Physics**.

With more than one system, the type and age controls are hidden and the
population uses the realistic field mixture. Forcing every system in a cluster
to the same primary type or age would be an artificial population.

### Observer, stability and interiors

The **Observer** window (I) tracks the selected star from a chosen sky
direction. It plots relative brightness and the star's radial velocity in
km/s, and lists each bound planet's transit depth, chord duration and
random-orientation probability. The transit estimate uses the projected
circular orbit and the same limb-darkened overlap integral as the live light
curve; eccentric orbits are approximate. CSV copy includes both curves.

The **Stability** window (Q) lists adjacent planets by semi-major axis with
period ratio, nearest low-order mean-motion resonance, mutual-Hill separation
(the spawner's conservative limit is 8), resonant angle and a
stable/tight/unstable label. It is a diagnostic of the osculating state, not a
formation model.

The selected-body inspector now shows obliquity and the spin-axis vector, and
the View tab can draw that axis on the canvas. Planet **composition** is an
illustrative iron/silicate/ice/gas split inferred from the existing mass,
bulk density and class; it does not change radii or saved state. Ringed
planets render their rings as annuli split into far and near halves around the
planet; the ring particles remain live bodies for gravity and collisions.

## Boosts and physical mode

Real tidal, Poynting–Robertson and Yarkovsky rates are far too slow to see, so they
are multiplied by boosts (`TIDAL_BOOST` 10⁶, `PR_DRAG_BOOST` 100, `YARKOVSKY_BOOST`
10⁴, `MIGRATION_SPEEDUP` 300; planet-tide boost is 10⁻² of the stellar one).
Gas-disk migration and Roche-lobe transfer also run on the stellar-evolution
clock, so the aging multiplier speeds them up along with the stars and disks
that drive them; the scenarios that show them set it. Physical mode sets all of them
to 1 and turns belt grinding off (`belt_grind_per_orbit()` returns 0). The app
starts in physical mode, so out of the box **nothing** dissipates within a session:
a hot Jupiter inspiral takes ~Gyr. The dock's "accelerated tides and drag"
checkbox switches the boosts on, which is what you want for a demo.

## Caps and limits

| Limit | Value |
|---|---|
| Bodies in one simulation (`MAX_BODIES`) | 256 000 |
| Grains per dust field (`DUST_MAX_GRAINS`) | 256 000 |
| Grains a comet field emits (`DUST_COMET_FIELD_CAP`) | 100 000 |
| Dust fields (`MAX_DUST_FIELDS`) | 256 |
| Dust points drawn per frame (`MAX_DUST_POINTS`) | 2 000 000 |
| Planets with orbit lines (`ORBIT_MAX_BODIES`) | 4 000 (debris: 256 rings) |
| Trail points / vertices | 4 000 / 100 000 |

`Bodies::push` does not check `MAX_BODIES` itself. Every caller that adds bodies
does: collisions, the spawners (random and Solar System clusters clamp the system
count), user edits, and the check on load. The UI warns when a random spawn request
would be clamped to fit. The Solar System cluster measures each system's actual
body count while building it, so its cap holds for whatever the preset contains
(rings, belts, moons) rather than for a hand-tallied estimate.

## Building and testing

```
cargo run --release --bin nbody-rust       # the app
cargo test --lib                           # 1003 unit tests (+33 ignored)
cargo test --bins                          # the 8 binary-target (render-thread) tests
cargo clippy --all-targets -- -D warnings  # what CI enforces
scripts/ci.sh                              # the whole gate
scripts/tests.sh --all                     # the 33 ignored tests, by tier
```

- The tests live in `src/physics/tests/`, one module per area: forces and the
  octree, the integrator, conservation laws, tides, dust and drag, collisions,
  debris, orbital elements, Kepler placement, spawn statistics, presets, stellar
  evolution, utilities, and a fuzz smoke test.
- The physical/accelerated switch is process-global. Every test that flips it —
  and every test that depends on a rate — takes a `SimMode` guard, which
  serialises them and restores the previous mode on drop (including on panic).
- `scripts/ci.sh` runs rustfmt, clippy, rustdoc, the unit tests, the
  binary-target tests, the isolated tier, a release build of every bin, the
  headless CLI contract (`--n 0` → exit 2, `--min-ratio` fail/pass, `--json`,
  `--quiet --json` prints exactly one line, a `--solar` smoke run), the example
  build, and `scripts/sweep.sh`'s TSV shape. Every cargo call is `--locked`, so
  a stale `Cargo.lock` fails the gate instead of being rewritten on the runner.
  `.github/workflows/ci.yml` runs it on every push to `main` and every pull
  request.
- Thirty-three tests are `#[ignore]`d, in three tiers that each declare
  themselves in their own reason (`#[ignore = "tier=…; ~Ns; why"]`;
  `scripts/tests.sh` derives the lists from those tags). The **isolated** tier
  (~100 s) is the cheap cases that cannot share the unit run: they flip the
  process-global gas disk or saturate every core. The **population** tier
  (~17 min) is the spawner as a population — rates, IMF, primary diversity,
  stability limits, belt fractions — over hundreds to thousands of
  `spawn_system` draws, each of which runs the early-evolution integrator. The
  **soak** tier (~22 min) is long-horizon and full-preset integration: the solar
  preset over 500 steps (energy drift, fuzz conservation), 5 000 steps to keep
  the Moon bound to Earth, the Moon assembly paths, the 256 000-body cluster, and
  the stellar-evolution smoke test. `scripts/ci.sh` runs the isolated tier on
  every push; `.github/workflows/physics.yml` runs population and soak in
  parallel on every physics push and weekly. Use `scripts/tests.sh --tier <t>`
  (or `--all`) before a release or when touching the spawner, the
  early-evolution integrator, the integrator or presets, or the moon code.
- `src/bin/headless.rs` is the throughput/energy harness (`--json`, `--quiet`);
  `scripts/sweep.sh` wraps it over n × seeds.
- `examples/` holds ~45 throwaway diagnostics (`check_moon`, `crash_scan`,
  `stability_sweep`, `check_save_roundtrip`, ...). They are not shipped, but CI
  compiles them because they are the first thing to rot.
- `.cargo/config.toml` builds with `-C target-cpu=native`, so a binary is tied to
  the machine that built it. CI overrides it with
  `RUSTFLAGS=-C target-cpu=x86-64-v3` (`.github/workflows/ci.yml`): the host CPU
  is not part of the build cache's key, so a cached target directory must not
  depend on it.

## Not yet modelled

- **Spin dynamics (partial).** Spin is a full vector and tides/collisions
  torque it. Small bodies get a private spin, and Yarkovsky now uses the
  obliquity for a reduced seasonal term plus a capped YORP torque. There is
  still no precession and no stored stellar pole; stellar rotation is the
  Skumanich birth spin.
- **Live instabilities (partly).** Most spawned architectures are relaxed in the
  sandboxed `early_evolution` pass at spawn time. About 12 % of systems are left
  unrelaxed on purpose, so their packed giants scatter (eject, merge) in the
  live simulation.
- **Hydrodynamics.** Gas-disk migration is a 1D torque prescription (Type I/II),
  with no disk self-gravity or gap-opening feedback, and fragmentation is a
  debris model with a Roche limit, not a hydrocode.
- **Interior structure of compact objects.** Remnant radii come from closed-form
  mass–radius laws, not an equation of state: white dwarfs interpolate a
  measured/model table (`WD_R_TABLE`, 0.2–1.4 M☉) and neutron stars a mild
  `R ∝ M^-0.12` anchored so it passes through both NICER measurements
  (13.0 km at 1.4 M☉, 12.4 km at 2.08 M☉; 13.3 → 12.2 km over the full
  1.17–2.35 M☉ range). There is no TOV solve and no crystallization. A neutron
  star's rotation is its birth spin and nothing else: no spin-down, no magnetic
  field, so a magnetar and a radio pulsar are the same body here.
- **Late stellar phases (reduced).** The subgiant, red-giant, asymptotic-giant,
  red-supergiant and Wolf–Rayet labels and radius/temperature tracks exist
  (Wolf–Rayet only for stars above ~25 M☉; lighter massive stars die as red
  supergiants), but
  the mass-loss rates are still the old envelope prescriptions. A supernova is
  a kind swap (`become_remnant`) followed by a compressed dust ejecta shell
  (the planetary-nebula / supernova-remnant proxy); there is no resolved gas
  nebula.
- **Black dwarfs.** White dwarfs cool along the Mestel law but are never
  relabelled: the universe is ~10¹⁵ yr short of the first one, so this is a
  choice about what to call a body, not a missing formula.
- **Ring structure is decorative.** The drawn division, ringlets and clumps
  are generic and seeded, not a real ring's measured structure, and no moon
  carves them: the up-to-30 ring particles are the only dynamical object.
- **Planet interiors.** The inspector shows an illustrative composition derived
  from bulk density and class, but a spawned planet's radius still comes from
  its sampled bulk density, not from an iron/ice mass-fraction model. The
  `planet_true_r` fallback (`ROCKY_R_M_MAX` / `GIANT_R_TABLE`) is used for
  defaults, insights and new bodies; there is no core-size or equation-of-state
  solve.
- **Spawned moons start at 5 R_planet.** `spawn_moon` draws the semi-major axis
  from `[5 R_planet, 0.25 r_Hill]`, so a Phobos-like (2.76 R_Mars) satellite
  cannot be generated; closer moons must be authored in a preset. Lowering the
  floor would move every seeded moon's draw and re-baseline the spawn census.
- **Atmosphere retention is a calibration.** `surface_climate`'s
  `v_esc² / (T_eq · S^¼)` test is the one exponent that puts all nine Solar
  System bodies in their observed class; it is not a thermal-escape criterion.
- **The collision broad phase is 2-D.** `cell_key` buckets by (x, y) only, which
  is the right shape for the disk-like scenes the spawner produces; a genuinely
  spherical 3-D scene degrades to an O(k²) scan per x–y column (correctness is
  unaffected — `pair_hit_rr` always tests the true 3-D distance).
