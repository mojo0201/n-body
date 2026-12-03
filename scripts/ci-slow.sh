#!/usr/bin/env bash
# Runs the tests that `cargo test --lib` skips via `#[ignore]`.
#
# These are ignored by default because serialising all of them would dominate
# the default gate's wall time, and each one saturates every core through
# rayon's global pool, so they cannot profitably share a machine with anything
# else. Run this before a release, or when touching the spawner, the
# early-evolution integrator, or the tidal and moon code:
#
#   physics::tests::spawn      g_ic_primary_diversity                     ~42 s
#                              g_ic_hot_jupiter_rate                      ~140 s
#                              hierarchical_stars_respect_stability_limit  ~90 s
#                              spawn_triples_and_quadruples_exist         ~136 s
#                              g_ic_imf_median_mass                        ~28 s
#   physics::tests::presets    moon_stays_bound_and_parented             ~544 s
#                              every_preset_spawns_and_runs                ~40 s
#   physics::tests::evolution  smoke_evolution_runs_without_panic         ~200 s
#                              al_spawned_ages_within_universe_age         ~18 s
#   physics::tests::orbits     k_binary_ic_respects_stability_limits       ~18 s
#                              q_energy_drift_small_on_solar               ~30 s
#                              s_warm_jupiters_exist                       ~19 s
#   physics::tests::kepler     ai_solar_energy_drift_tight                 ~30 s
#   physics::tests::fuzz       ak_fuzz_solar_conservation                  ~30 s
#
# The spawn tests are slow because each draw runs the full early-evolution
# integrator: 500-4 000 draws at roughly 30-35 ms each. The solar-system ones
# carry the preset's belts, comets and rings, and the dev profile is already
# opt-level 2, so a release build does not make them cheaper.
#
# Total 1381 s (~23 min) for all fourteen, measured end to end on a 12-core
# box with --test-threads=1. The per-test values above are single-test runs,
# so they sum to ~1388 s: serialising them costs ~1 s per test in process
# startup and teardown.
# Re-derive this list whenever `cargo test --lib` prints "has been running for
# over 60 seconds".
#
# Runs one test at a time. Every one of these saturates the cores through
# rayon's global pool, so running them concurrently oversubscribes the machine
# and takes far longer than the ~23 min they need back to back.
#
# Deliberately NOT part of scripts/ci.sh: the default gate stays fast enough to
# run on every change. Exits non-zero if any ignored test fails.

set -euo pipefail
cd "$(dirname "$0")/.."

cargo test --lib --quiet -- --ignored --test-threads=1
