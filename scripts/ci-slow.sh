#!/usr/bin/env bash
# Runs the tests that `cargo test --lib` skips via `#[ignore]`.
#
# These are ignored by default because serialising all of them would dominate
# the default gate's wall time, and each one saturates every core through
# rayon's global pool, so they cannot profitably share a machine with anything
# else. Run this before a release, or when touching the spawner, the
# early-evolution integrator, or the tidal and moon code.
#
# The spawn tests are slow because each draw runs the full early-evolution
# integrator: 500-4 000 draws at roughly 30-35 ms each. The solar-system ones
# carry the preset's belts, comets and rings, and the dev profile is already
# opt-level 2, so a release build does not make them cheaper.
#
# Total ~1741 s (~29 min) for all nineteen, measured end to end on a 12-core
# box with --test-threads=1; the per-test values in the table below are
# single-test runs, so they sum to ~1802 s, the difference being process
# startup and teardown. The spawn tests grew by ~200 s in total when each star
# of an S-type pair got its own system: the early-evolution sandbox then holds
# two planetary systems instead of one. The inclined-pair test at the end of
# the spawn group is new; its 6 s is a single run on the dev box.
#
# The old `moon_impact_forms_the_moon` (the superseded instant staged seeder)
# was retired. The app's live-impact + pebble-accretion path is covered by
# `moon_impact_natural_assembly_smoke`; the legacy stepwise path by
# `moon_impact_staged_path_reaches_a_lunar_moon`.
#
# Each test now runs in its own process and is timed, so a regression shows up
# as a row in the table ("this one doubled") rather than as a 23-minute run
# that merely finished late. Read the `delta` column: a large positive delta on
# one test is a signal, on all of them it is a slower machine. The list is
# compared against the crate's actual `#[ignore]` set before anything runs, so
# a rename or a newly ignored test fails here instead of being skipped
# silently. Re-derive the `recorded` column whenever `cargo test --lib` prints
# "has been running for over 60 seconds".
#
# Every one of these saturates the cores through rayon's global pool, so
# running them concurrently oversubscribes the machine and takes far longer
# than the ~29 min they need back to back.
#
# Deliberately NOT part of scripts/ci.sh: the default gate stays fast enough to
# run on every change. Exits non-zero if any ignored test fails.

set -euo pipefail
cd "$(dirname "$0")/.."

# name:recorded-seconds, in the order the old header listed them.
TESTS=(
    "physics::tests::spawn::g_ic_primary_diversity:58"
    "physics::tests::spawn::g_ic_hot_jupiter_rate:174"
    "physics::tests::spawn::hierarchical_stars_respect_stability_limit:107"
    "physics::tests::spawn::spawn_triples_and_quadruples_exist:170"
    "physics::tests::spawn::inclined_s_type_pair_survives_early_evolution:6"
    "physics::tests::spawn::g_ic_imf_median_mass:33"
    "physics::tests::presets::moon_stays_bound_and_parented:544"
    "physics::tests::presets::moon_impact_staged_path_reaches_a_lunar_moon:103"
    "physics::tests::presets::moon_impact_natural_assembly_smoke:12"
    "physics::tests::presets::moon_impact_natural_assembly_reaches_a_canonical_moon:46"
    "physics::tests::presets::hot_jupiter_scenario_reaches_the_cavity:1"
    "physics::tests::presets::every_preset_spawns_and_runs:40"
    "physics::tests::evolution::smoke_evolution_runs_without_panic:282"
    "physics::tests::evolution::al_spawned_ages_within_universe_age:25"
    "physics::tests::orbits::k_binary_ic_respects_stability_limits:50"
    "physics::tests::orbits::q_energy_drift_small_on_solar:30"
    "physics::tests::orbits::s_warm_jupiters_exist:25"
    "physics::tests::kepler::ai_solar_energy_drift_tight:30"
    "physics::tests::fuzz::ak_fuzz_solar_conservation:30"
)

names=()
for entry in "${TESTS[@]}"; do
    names+=("${entry%:*}")
done

# The table has to describe the suite that exists. `--ignored --list` is the
# crate's own answer; a rename or a new `#[ignore]` makes the two disagree.
listed=$(cargo test --lib --quiet -- --ignored --list 2>/dev/null | sed 's/: test$//' | sort)
expected=$(printf '%s\n' "${names[@]}" | sort)
if [ "$listed" != "$expected" ]; then
    echo "FAIL: this script's test list has drifted from the crate's #[ignore] set" >&2
    echo "  (- expected, + actually ignored)" >&2
    diff <(printf '%s\n' "$expected") <(printf '%s\n' "$listed") >&2 || true
    exit 1
fi

printf '%-66s %9s %9s %8s\n' "test" "recorded" "actual" "delta"
total_rec=0
total_act=0
failed=0
for entry in "${TESTS[@]}"; do
    name="${entry%:*}"
    rec="${entry##*:}"
    out=$(mktemp)
    t0=$(date +%s%N)
    if cargo test --lib --quiet -- --ignored --exact "$name" >"$out" 2>&1; then
        status="ok"
    else
        status="FAIL"
        failed=1
    fi
    t1=$(date +%s%N)
    act=$(( (t1 - t0) / 1000000000 ))
    total_rec=$((total_rec + rec))
    total_act=$((total_act + act))
    printf '%-66s %8ss %8ss %+7ds  %s\n' "$name" "$rec" "$act" "$((act - rec))" "$status"
    if [ "$status" != "ok" ]; then
        # The table says which one broke; the log says why.
        sed 's/^/    /' "$out" >&2
    fi
    rm -f "$out"
done
printf '%-66s %8ss %8ss %+7ds\n' "total" "$total_rec" "$total_act" "$((total_act - total_rec))"

if [ "$failed" -ne 0 ]; then
    echo "FAIL: at least one slow test failed (see the table above)" >&2
    exit 1
fi
echo "ALL SLOW TESTS PASSED"
