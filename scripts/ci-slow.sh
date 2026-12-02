#!/usr/bin/env bash
# Runs the tests that `cargo test --lib` skips via `#[ignore]`.
#
# These are ignored by default because each takes a minute or more on its own
# and would dominate the default gate's wall time. Run this before a release,
# or when touching the spawner, the early-evolution integrator, or the tidal
# and moon code:
#
#   physics::tests::spawn      g_ic_primary_diversity                     ~115 s
#                              g_ic_hot_jupiter_rate                      ~148 s
#                              hierarchical_stars_respect_stability_limit ~209 s
#                              spawn_triples_and_quadruples_exist         ~250 s
#                              g_ic_imf_median_mass                        >60 s
#   physics::tests::presets    moon_stays_bound_to_earth                 ~137 s
#                              moon_parent_stable                        ~155 s
#                              every_preset_spawns_and_runs                >60 s
#   physics::tests::evolution  smoke_evolution_runs_without_panic         ~55 s
#                              al_spawned_ages_within_universe_age         >60 s
#   physics::tests::orbits     k_binary_ic_respects_stability_limits       >60 s
#                              q_energy_drift_small_on_solar               >60 s
#                              s_warm_jupiters_exist                       >60 s
#   physics::tests::kepler     ai_solar_energy_drift_tight                 >60 s
#   physics::tests::fuzz       ak_fuzz_solar_conservation                  >60 s
#
# The spawn tests are slow because each draw runs the full early-evolution
# integrator: 500-4 000 draws at roughly 60-80 ms each. The solar-system ones
# carry the preset's belts and comets (~215 bodies) and the dev profile is
# already opt-level 2, so a release build does not make them cheaper.
#
# Total ~14 min for all fifteen (804 s measured, 12-core box, --test-threads=1).
# Re-derive this list whenever `cargo test --lib` prints "has been running for
# over 60 seconds".
#
# Runs one test at a time. Every one of these saturates the cores through
# rayon's global pool, so running them concurrently oversubscribes the machine
# and takes far longer than the ~14 min they need back to back.
#
# Deliberately NOT part of scripts/ci.sh: the default gate stays fast enough to
# run on every change. Exits non-zero if any ignored test fails.

set -euo pipefail
cd "$(dirname "$0")/.."

cargo test --lib --quiet -- --ignored --test-threads=1
