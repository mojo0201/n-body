#!/usr/bin/env bash
# Moon-impact calibration driver (not part of CI).
#
#   scripts/moon-calibrate.sh --case A E TILT M_IMPACTOR
#   scripts/moon-calibrate.sh --assembly A E TILT M_IMPACTOR
#   scripts/moon-calibrate.sh --grid
#   scripts/moon-calibrate.sh --ensemble N
#
# `--case` runs the adaptive phase search and prints one geometry row.
# `--assembly` runs the same search and then the full live gas-end assembly.
# `--grid` sweeps the A/E/TILT lists below (override with MOON_A_LIST,
# MOON_E_LIST, MOON_TILT_LIST, MOON_M_IMPACTOR) and prints a CSV to stdout.
#
# `--ensemble N` runs the production scenario to the gas end N times with the
# initial vx nudged by k*MOON_EPS_STEP (default 1e-13) and prints each run and
# the median/min/max; the assembly is chaotic, so judge a change on this, not
# on one run. MOON_JOBS (default 4) caps the concurrent runs.
#
# The library test is `moon_calibration_search`; it reads MOON_SEARCH and
# MOON_ASSEMBLY and is a no-op when they are unset. MOON_PROTO, MOON_PHASE,
# MOON_RESOLUTION and MOON_STOKES pass through to the test (see its module doc).
set -euo pipefail
cd "$(dirname "$0")/.."

run_case() {
    local a=$1 e=$2 tilt=$3 m=$4 assembly=${5:-0}
    if [[ "$assembly" == 1 ]]; then
        export MOON_ASSEMBLY=1
    else
        unset MOON_ASSEMBLY || true
    fi
    MOON_SEARCH="$a,$e,$tilt,$m" \
        cargo test --lib --quiet --locked -- \
        --exact physics::tests::moon_calibration::moon_calibration_search --nocapture 2>&1 |
        grep '^MOON,' || true
}

case "${1:-}" in
    --case)
        [[ $# -eq 5 ]] || { echo "usage: $0 --case A E TILT M" >&2; exit 2; }
        run_case "$2" "$3" "$4" "$5" 0
        ;;
    --assembly)
        [[ $# -eq 5 ]] || { echo "usage: $0 --assembly A E TILT M" >&2; exit 2; }
        run_case "$2" "$3" "$4" "$5" 1
        ;;
    --grid)
        read -r -a a_list <<<"${MOON_A_LIST:-1.10}"
        read -r -a e_list <<<"${MOON_E_LIST:-0.06 0.08 0.10 0.12 0.14 0.16}"
        read -r -a t_list <<<"${MOON_TILT_LIST:-10}"
        m=${MOON_M_IMPACTOR:-0.11}
        for a in "${a_list[@]}"; do
            for e in "${e_list[@]}"; do
                for tilt in "${t_list[@]}"; do
                    run_case "$a" "$e" "$tilt" "$m" 0
                done
            done
        done
        ;;
    --ensemble)
        [[ $# -eq 2 ]] || { echo "usage: $0 --ensemble N" >&2; exit 2; }
        MOON_ENSEMBLE="$2" cargo test --release --lib --quiet --locked -- \
            --exact physics::tests::moon_calibration::moon_calibration_ensemble --nocapture 2>&1 |
            grep '^MOON,' || true
        ;;
    *)
        echo "usage: $0 --case A E TILT M | --assembly A E TILT M | --grid | --ensemble N" >&2
        exit 2
        ;;
esac
