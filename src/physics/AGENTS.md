# AGENTS.md — src/physics

The gravity and evolution core. The rules here are load-bearing; ask before
changing them.

## Units and constants

- Length 1 Gm (1e6 km); 1 AU ≈ 149.6 Gm. Mass 1 Earth mass. G = 7.4, so one time unit ≈ 49.9 days (`time_unit_s()`).
- Base step `DT = 1/480`; softening `SOFT2 = 1e-8` (100 km). All constants live in `src/physics/mod.rs`; keep them there.
- Mass–radius laws are tables (`STAR_R_TABLE`, `STAR_L_TABLE`, `WD_R_TABLE`, `GIANT_R_TABLE`) interpolated by `interp_log`, plus two power laws (`ns_radius_gm`, `BD_R_*`). `STAR_R_TABLE` and `STAR_L_TABLE` must move **together**: `star_temperature` combines them through Stefan-Boltzmann, so retuning one silently shifts every star colour, habitable zone and snow line (the snow line is `2.7·√L`). Before touching any of these, read `physics::tests::kepler::i_mass_radius_reference_table`, which pins each law at the real object it came from.
- `MAX_BODIES` = 256,000. `Bodies::push` does NOT enforce it — every caller that grows a `Bodies` must check (`collisions::room`, the spawners, the UI clamp, `save::check_body_count`).

## The `Bodies` struct-of-arrays invariant

`Bodies` (`mod.rs`) stores every per-body value in a parallel `Vec`; all ~34
columns must have equal length. Adding a column means touching every one of
these hand-written lists, or you will silently break it:

- `Bodies::with_capacity`
- `Bodies::push`
- `Bodies::compact` (both the copy loop and the truncate loop)
- `Bodies::copy_from` (note: it intentionally drops `parent_cache` and clears the `pn_*`/`fx_*` scratch caches)
- `Bodies::assert_columns_consistent`
- `presets::append_system`
- `save::BodySave` plus `capture_body` / `restore_body`

Derived caches (`parent_cache`, `pn_order`/`pn_x0`, `fx_*`) are rebuilt lazily
and are never carried by `copy_from`.

## Determinism

- Spawning is seeded; adding a random draw to an existing path changes every system generated after it.
- New features use a private RNG derived from the object (e.g. a hash of the body id), not the main stream. A draw that is no longer needed is still consumed to preserve numbering (`spawn_trojan` throws away its node longitude but keeps taking it).
- Joint architecture is calibrated where the channels meet: `spawn_ms_frame` draws the chain and giant channels independently, then a private-stream prior (`P_KEEP_CHAIN_MULTI_GIANT`) suppresses the chain-inside-packed-multi-giant overlap. `joint_architecture_matrix_matches_literature` pins the matrix; retune constants there rather than adding draws to the main stream.
- New sub-populations are private-stream channels layered on the same frame: ultra-short-period planets (`P_USP`, 0.2–1 d, 0.5–3 M⊕, suppressed in circumbinary frames via `Frame::p_type` and around hot Jupiters) and Jupiter-family comets (`spawn_jupiter_family_comets`, 3–6 AU, e 0.2–0.6, only leftover body budget). A USP occupies a planet slot (`max_planets_here` is reduced by one) and pushes the chain's inner edge clear of it.
- Every spawned planet carries an optional world-space spin pole (`Bodies::pole`). `spawn_planet` draws it from a private `tilt_key(id, m_init)` stream (no main-stream draw); presets pin it with `PlanetPreset::obliquity_deg` / `pole_node_deg`, with the node measured from the orbit's ascending node. `satellite_plane_normal` resolves a regular moon's or ring's plane in this order: stored pole, mass-weighted mean regular-satellite/ring normal, orbital normal; `MoonPreset::inc_from` selects orbit (default) or equator, and `planet_orbital_normal` uses the pair's barycentre for a P-type planet. Spin is a full vector (`spin_x`, `spin_y`, `spin` is z); tides and collisions torque it along the orbit normal and update the pole. Preserve the pole and all three spin components in `push`, `compact`, `copy_from`, `append_system`, `rotate_frame_to_normal`, `orient_system` and save/restore; a frame rotation must rotate both.
- The age mix is a three-component SFH in `sample_system_age`: 65 % thin disk uniform 0–11 Gyr, 25 % young 2.5-Gyr exponential, 10 % thick disk 10–13 Gyr. It is a deliberate re-baseline of every seeded system (the old Gaussian branch consumed one more draw); do not "restore" the old 70/30 mix without re-running the census, `census_matches_literature`, `g_ic_random_architecture_sane` and the wide-binary population test.
- `SpawnOptions` conditions the primary sampler by type and age: `SingleStar`/`Binary` reject stars that cannot be main-sequence at the age, `BrownDwarf` stays substellar, and the remnant classes reject progenitors whose `remnant_of` is wrong or that have not died. `min_age_gyr` is the shared UI/spawner bound for remnant ages. The `SpawnOptions::default()` branch must stay bit-identical to `sample_primary` + `spawn_aged_primary`; multi-system spawns drop the options. Early evolution remains young-only and default-on.
- Parallel force sums reproduce the serial result: split the j-loop at fixed `DIRECT_CHUNK` boundaries and fold partials in emission order — never `rayon::reduce`. The same rule applies to `potential_energy` and `account_gw_loss`.
- `pn_pair` and `account_gw_loss` must stay in sync: the same pair set and the same `PN_COUPLING_MIN` distance cutoff. Update both together.

## Collisions

- `is_impact_body` covers `Planet | DwarfPlanet`; both route through the impact branches. Stars, brown dwarfs and compact remnants stay merge-only. Do not make dwarf planets merge implicitly again: that was the old behaviour and it hid every high-speed belt collision.
- `q_star_d` is the live disruption energy: gravity from the target's actual radius and density plus a strength term derived from `BodyClass`, bulk density, porosity and radius. `q_star_rd` is the Earth-density gravity-only reference used by the regression tests; keep it in sync with `q_star_gravity`.
- The resolved-fragment floor is `min(DEBRIS_MIN_MASS, DEBRIS_MIN_MASS_REL * m_small)`, with the hard `DEBRIS_MIN_MASS_FLOOR`. Fragment count is still capped by `FRAG_COUNT_MAX` and `room()`.
- Collision tests must cover conservation, DwarfPlanet fragmentation, strength/material ordering, and the Moon regression. `scripts/ci-slow.sh` is the right place for the expensive spawn/moon cases; the fast suite covers the collision matrix.

## Integrator and force dispatch

- `advance` (`integrator.rs`) dispatches: 4th-order Yoshida for small quiet systems (`YOSHIDA_MAX_N`, `YOSHIDA_WORK_MAX`) and rung-adaptive block leapfrog otherwise. `BlockJob` builds one Barnes-Hut tree per block and rebuilds it after a `compact`.
- Exact O(n²) pair sums below `BH_THRESHOLD` (600); Barnes-Hut octree above (θ = 0.5). Serial below `PAR_DIRECT_MIN` (150).
- A body on rung `r` advances by `DT / 2^r`. `dtl[i]` is the largest safe step for body `i`; keep every `dtl`/`dt_limit` path finite-safe.

## Multiples

- Every component of a multiple is its own system: in an S-type pair each star gets its own `spawn_ms_frame` inside its own Holman-Wiegert zone (the budget is split by mass, and the host keeps at least half), and every outer star of a hierarchy carries a planetary system inside its Hill sphere *and* a debris ring of its own. Planet occurrence on an S-type component follows `s_type_occurrence_scale` (0.5 inside 10 AU, rising to 1.0 by 100 AU), not a steep separation ramp. A frame's bodies must stay inside `a_hi < a/2` of their star — that is what makes "nearest *host*" a correct attribution for belt bodies, orbit lines and the spawn tests; a tertiary's unparented ring tracers can be nearer a pair member without belonging to it.
- A single star with no stellar companion gets a wide brown-dwarf companion with probability `P_BD_COMPANION` (1 % of FGK, 0.2 % of M dwarfs, none above 2 M☉): 13–80 M_J at 10–300 AU, on a barycentric thermal orbit. The gate and the orbit draw from a private stream keyed on the seed. A BD companion is a `BinaryInfo` like any other, so `spawn_binary_planets` gives it S-type/P-type architecture; the BD's own frame uses the ordinary `spawn_ms_frame`.
- A wide companion's separation is log-normal in `log10(a/AU)` with median 100 AU and 0.7 dex scatter, truncated by `OUTER_A_MAX_AU` and the Mardling–Aarseth / 3·a_in-periapsis floor. The q and e draws stay in the caller's stream; the old a draw is still consumed, and the actual a comes from a private stream keyed on the pair.
- `spawn_ms_frame` and `spawn_belt_body` take a **2D** centre `(x, y, vx, vy, m)`. A frame about a star off the reference plane (the tertiary of a hierarchy) is built there, then `embed_frame_at_host` adds the star's z and vz and `rotate_frame_to_normal` turns the whole frame onto its disc plane. Rings use the 3D helpers (`push_circular_about`, `kepler_state_incl`) directly.
- Extra systems, rings and belts draw from a private stream keyed on the pair or the star (`XorShift::new(tilt_key(&[...]) ^ salt)`); they must never take a draw from the main spawn stream.

## Belts and detectability

- Belt mass is a model quantity (`spawn::belts::belt_mass_earth`, `belt_mass_earth_outer`); the tracers only sample it, so the body-count slider never changes how massive a belt is. Never feed a tracer sum back into an occurrence or detection model. An outer star's ring follows the same rule: `spawn_outer_star_debris` takes `0.2 × belt_mass_earth_outer` and splits it with `draw_masses_to_total`, and its inner edge starts at 1.05× the star's frame `zone_hi` so the ring cannot overlap the frame.
- A giant-free system with a cold Neptune above the snow line takes the `BeltArchetype::NeptuneSculpted` branch: the Kuiper belt begins at the Neptune's 3:2 resonance (`a_ice·1.5^(2/3)`) with the 2:1 inside it, the scattered tail's `q_frac` is the Neptune's orbit, and `main_asteroid_belt` ends at 0.6× that orbit. No Trojans and no Kirkwood gaps — those need a giant-mass perturber. The `classical_kuiper_belt` lower bound is supplied by the caller (`lo_min_au`) precisely so the Neptune branch can put the belt inside `1.5×a_ice` without breaking the giant branch's 1.5× floor.
- `debris_excess_detectability` is a survey-yield proxy: planetesimal mass -> dust cross-section at the blow-out size -> 24-micron flux ratio -> soft-threshold probability. It is not radiative transfer. `spawn_ms_frame` returns each frame's probability from the spec mass and a mass-weighted geometric mean radius, and `SystemInfo.belt_ir_expected` sums it. The intrinsic belt occurrence (~78 % at 4.6 Gyr) and the detectable yield (~23 % of old solar-type systems) are different numbers: `belt_detectability_matches_ir_excess_surveys` pins the latter, `debris_excess_proxy_is_monotone_and_finite` pins the shape.

## Migration history

- Old giant hosts get `spawn::history::migrate_giant_history`: each giant's orbit shrinks by `MIGRATION_HISTORY_TIME / migration_timescale` (clamped to 10–30 %), scaling the relative state (`r → f·r`, `v → v/√f`) so eccentricity and phase are preserved. The result is kept only if `giant_layout_is_stable` holds (ascending semi-major axes, at least 5 mutual Hill radii apart, above the outer chain planet and the host floor); otherwise the state is restored. Moons follow their giant rigidly (position and velocity shifts), which preserves their relative orbits exactly. Young hosts are skipped — they get the live early-evolution pass instead.
- After the migration pass, `scatter_giant_history` (25 % of old giant hosts) applies the scattering end-state: a Rayleigh e kick (capped 0.8) and an inclination kick (≤40°, fresh node) at fixed `a`, with each moon shifted by its giant's Δ state. It is kept only if `giant_layout_is_stable` still holds *and* adjacent orbits do not cross (`a₁(1+e₁) < a₂(1−e₂)`); otherwise every giant is restored exactly. Hot Jupiters inside 0.1 AU are never kicked. It is an end-state proxy, not an N-body scattering simulation.
- `apply_disk_torques` (`migration.rs`) is the single iterative torque implementation for the live path (`level = None` reads `disk_level`); the spawn pass reuses its `migration_timescale` law analytically.
- Stellar rotation: `spawn::binary::star_rotation_period_days` is the Skumanich law `25 d·√(age/4.6 Gyr)` with a `(M/M☉)^-0.5` mass factor and a 0.12-dex scatter, clamped to 0.5–100 d. `spin_new_stellar_body` applies it (and 0.5–2 d for brown dwarfs) after `set_mass` in the primary, companion and outer-star paths; the private key is `tilt_key` over the body's own values. Remnant spin rules are unchanged (`ns_birth_spin`, zero for WD/BH). The host spin feeds `tidal_dissipation`, so changing this law changes hot-Jupiter migration and binary circularisation.

## Parent cache

- `parent_cache` maps each body to its host/moon parent. Set `parent_cache_valid = false` after any edit, spawn, or evolution event that changes relationships; it is rebuilt by `advance_begin` at most every 100 steps or via `refresh_parent_cache`.
- `find_parent` (uncached) is linear in the body count per call, and the UI calls it per body — so an invalid cache turns that path into O(n²). Keep the cache valid while paused (see `sim_actions::apply_edit_actions`).

## Save format

- Types live in `save.rs`; `serde_json`'s `float_roundtrip` gives bit-exact floats on load. `capture_save` refuses NaN. `restore_save` is all-or-nothing and rebuilds `compute_accel` plus the parent cache.
- Version 9 added the `moon_embryo` origin (a coalescence-eligible protolunar body that counts as a moon). Version 8 added `AppSave::scenario` (optional scenario reload slug) and `SimSave::rings` (visual ring groups). Version 7 files load with `scenario = None`; version 6 and older also load with no ring groups and keep their ring particles as point tracers. Version 6 added `BodySave::spin_x`/`spin_y`; version 5 files load with both at zero, preserving their z-only spin. Version 5 added `BodySave::pole`; version 4 files load with `pole = None`. Poles are normalised on save and load, and a zero or non-finite pole is refused. Bump `SAVE_VERSION` for any further layout change and keep the older-version load test alongside the round-trip test.
- Process-wide physics switches (physical mode, gas disk, early evolution, inclination scale) are captured into `AppSave` on save and reapplied on load. Add a new such global to both paths, with `#[serde(default)]` on the field, or old saves silently lose it.

## Rings, spin and late phases

- `Bodies::rings` is a separate `Vec<Ring>` registry, not a per-body column: each record stores the planet index, inner/outer radius, unit normal, opacity and colour. Preserve it in `copy_from`, `compact` (remap or drop a dead primary), `append_system` (offset the primary), `orient_system` and `rotate_frame_to_normal` (rotate the normal), and save/restore. `add_ring_about` records one group per spawned ring.
- `yarkovsky::ensure_small_body_spin` is the only lazy spin initializer for small bodies. It draws from a private stream seeded by body id and mass, never from `b.rng`. The Yarkovsky pass uses `cos ε` for the diurnal term, a reduced seasonal radial term, and a YORP torque capped by the strengthless breakup spin. Keep the main spawn stream unchanged.
- `StellarPhase` now runs main sequence → subgiant → red giant → asymptotic giant, or main sequence → subgiant → red supergiant → Wolf–Rayet for massive stars. `star_state` and `phase_of` must use the same `EVO_SUBGIANT_FRAC_*`, `EVO_AGB_FRAC_LOW` and `EVO_WR_FRAC_MASSIVE` boundaries; `star_total_life_gyr`, `become_remnant` and the evolution tests pin the end points.

## Scenarios and user presets

- `scenarios.rs` builders are deterministic and must leave a fully finalised `Bodies`: `recenter_com`, `compute_accel`, `rebase_energy`, `refresh_parent_cache`, `lock_despun_planets`, `dust::init_fields`. `Scenario::apply` then sets the per-Bodies switches and the evolution rate from the aging multiplier; the UI applies the process-wide gas-disk / physical-mode switches, speed, pause and focus. Load and Reset must both go through `Scenario::apply`.
- The Moon-forming scenario implements the canonical late giant impact (Canup 2004): proto-Earth 0.9522 M⊕, Theia 0.1 M⊕, ~1.1 v_esc, b ≈ 0.56–0.59 (~35°; the collision model's prograde-disk solution, within the literature's 30–60° range), a ~159-day approach, and a 4.5 Gyr Sun with `freeze_aging` (the app's default 1 Gyr/time-unit aging would otherwise age it to ~8 Gyr). `Scenario::start_after_impact` claims up to `MOON_DISK_MASS` (2 M_Moon) from the **bound** `ImpactDebris` and returns the unclaimed bound remainder to the proto-Earth (mass, momentum and centre of mass conserved); unbound fragments are escaping ejecta and are left in the world, never teleported onto Earth. The claimed mass is held in `Bodies::moon_seed`; `moon_condense` releases it over `MOON_DISK_STEPS` (60), growing a 24 % `MoonEmbryo` (0.48 M_Moon) while the tracers fill in at 3.34 g/cm³, then runs `MOON_ACCRETE_STEPS` (1200) of N-body accretion and a sub-grid completion that merges the leftover bound moonlets into Earth, leaving one 0.8–1.0 M_Moon Moon at 4–6 R⊕. The completion resets Earth's spin to the canonical 5 h day. `Scenario::seed_after_impact` is the instant release form used by tests; `finish_moon_seed` runs the release, the accretion and the completion before a save/replay snapshot. The disk plane is the impact's total pair-relative angular momentum (`Bodies::last_impact_l_dir`, set in `collide`), so it is prograde; the residual survivor spin is only a fallback. `BodyOrigin::MoonEmbryo` is rubble for coalescence but a moon for statistics, and is the version-9 save origin.
- The stage is transient: `Bodies::copy_from` carries it for replay snapshots, but `SimSave` does not. The app's save path finishes it first; a direct `capture_save` must not be given a live stage.
- The post-impact 5 h day / 23.5° obliquity and the disk plane are a canonical assumption, not derived from the collision's spin: `pair_l_vec` measures L about the origin, so the post-impact spin is the difference of ~10⁴-sized heliocentric terms and its pole is not trustworthy. Derive the disk plane from the impact only after moving the collision bookkeeping to a pair-relative frame.
- The resolved disk needs a seed: the model cannot assemble one from tracers (see the drag bullet below), and the disk settles into one oligarchic clump per annulus, so a smaller seed never reaches lunar mass. `MOON_EMBRYO_FRAC` is 0.15 and the disk is 2 M_Moon, so the Moon accretes ~60 % of its final mass (0.3 → ~0.73 M_Moon, ending near 6 R⊕).
- `disk_drag.rs` is the gas drag a gas-rich circumplanetary disk exerts on its own rubble: the epicyclic (radial and out-of-plane) motion is damped toward the circular orbit about the host while the azimuthal speed is kept, so the angular momentum is exact. The assembled `MoonEmbryo` uses `DRAG_ETA = 0`; the disk rubble (`ImpactDebris`/`TidalDebris`) feels `DRAG_ETA_RUBBLE = 0.01`, the sub-Keplerian headwind that taps it inward so the outer disk reaches the embryo instead of stranding moonlets. The Moon is exempt so the headwind does not fight the outward satellite migration in `tides`. The stopping time scales with body radius, so tracers circularise fast and the assembled Moon barely feels it. It is a process-wide switch (`set_disk_drag`, saved in `AppSave`, the "disk drag" checkbox in Advanced) applied once per base step from `advance_run` next to `gas_disk_migration`; it calls `mark_energy` so the dissipation lands in `energy_offset` instead of showing as integrator drift, and the host takes the opposite impulse so linear momentum is kept. Without it the disk heats through elastic rubble bounces, reaches e ≈ 0.9 and drains onto Earth instead of accreting.
- Rubble-pile pairs (`ImpactDebris`, `TidalDebris`, `MoonEmbryo`, …) merge or bounce and never fragment (`collide`). Their mutual escape speed is set by their tiny masses, so the impact model's "relative speed × escape speed" test reads ordinary disk shear as catastrophic; re-fragmenting rubble turns any resolved disk into a cascade, and the unresolved part of a real cascade is what the `dust` field models. A rubble clump hitting a full planet also merges (`collide`'s rubble/non-rubble branch): fragmenting it would turn every disk-planet impact into the same artificial cascade.
- `ScenarioSettings::focus_re` gives a scenario a close-up (at 1 AU a planet is a 0.02-pixel dot, so an encounter the user is meant to watch needs its own framing) and `pause_after_impact` holds the frame the staged aftermath appears in.
- User presets live in `user_presets/*.json` (git-ignored). `parse_preset_checked` and `BeltPreset::try_to_spec` are the non-panicking paths; embedded presets may still panic on a build-time typo through `parse_preset`/`to_spec`. Reject a user slug that collides with an embedded preset or another user file. `load_any_preset_by_slug` is the load path for both sources.

## Tests

- One module per area under `src/physics/tests/` (879 physics tests; 16 `#[ignore]`d and slow).
- The physical/accelerated switch is process-global: flip it in a test only through the `SimMode` guard (`src/physics/tests/shared.rs`), which serialises and restores it on drop.
- Add regression tests next to the code they pin (forces, orbits, spawn, presets, save); the fuzz smoke test is the canonical place for broad no-panic checks.
