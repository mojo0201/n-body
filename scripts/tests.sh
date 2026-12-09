#!/usr/bin/env bash
# Run the `#[ignore]`d tests by tier, one process at a time.
#
# A test declares its tier in its own `#[ignore]` reason:
#
#     #[ignore = "tier=population; ~174s; 4 000 draws, each a full ..."]
#
# `cargo test --lib` — every test *without* `#[ignore]` — is therefore the
# `unit` tier by construction, and this script is the only place the other
# tiers are enumerated. It derives them from the source, so there is no second
# list that can drift, and adding `#[ignore = "tier=..."]` to a test is all it
# takes to move it between tiers.
#
# Each tier has a different trigger, which is what makes it a tier rather than
# a bucket:
#
#   isolated    cheap tests that need their own process: they flip a
#               force-changing global (the gas disk) or saturate every core, so
#               they cannot share the unit run. Every push. ~65 s.
#   population  statistics over N spawn draws (rates, IMF, diversity, stability
#               limits). Every physics push, nightly, on demand. ~17 min.
#   soak        long-horizon and full-preset integration (drift, lunar
#               stability, Moon assembly, the 256k-body cluster). Every physics
#               push, weekly, on demand. ~14 min.
#
# Every tier runs its tests serially, one `cargo test --exact` process each.
# They saturate the rayon pool, so running them concurrently oversubscribes the
# machine and takes longer than back to back. Each row is timed against the
# `~Ns` its tag records; a large positive delta on one test is a signal, on all
# of them it is a slower machine. In CI the table goes to
# $GITHUB_STEP_SUMMARY, so a regression is readable without the log.
#
# Usage:
#   scripts/tests.sh --tier isolated|population|soak
#   scripts/tests.sh --all                 every ignored tier, in order
#   scripts/tests.sh --list [--tier T]     the table, no runs
#   scripts/tests.sh --check               verify the tags, no runs
#   scripts/tests.sh --audit [--max 10]    time every unit test (~8 min)
#   scripts/tests.sh --grep <substr>       filter names inside the selection
#   scripts/tests.sh --skip <substr>       exclude names inside the selection
#
# Exits non-zero if a selected test fails, or if --check finds a problem.

set -euo pipefail
cd "$(dirname "$0")/.."

TIERS=(isolated population soak)
SRC=src/physics/tests

CURRENT_STEP="rank"
summary() {
    [ -n "${GITHUB_STEP_SUMMARY:-}" ] || return 0
    printf '%s\n' "$@" >> "$GITHUB_STEP_SUMMARY"
}

# `physics::tests::<module>::<fn>`, tier and recorded seconds, one per line.
# Reads the tags out of the `#[ignore = "tier=...; ~Ns; why"]` reasons.
parse_tags() {
    awk '
        /^[ \t]*#\[ignore = "tier=/ {
            tier = $0
            sub(/^.*tier=/, "", tier); sub(/;.*$/, "", tier)
            secs = "?"
            if (match($0, /~[0-9]+s/)) secs = substr($0, RSTART + 1, RLENGTH - 2)
            want = 1
            next
        }
        want && /^fn / {
            match($0, /fn [a-z0-9_]+/)
            name = substr($0, RSTART + 3, RLENGTH - 3)
            mod = FILENAME
            sub(/^.*\//, "", mod); sub(/\.rs$/, "", mod)
            printf "physics::tests::%s::%s\t%s\t%s\n", mod, name, tier, secs
            want = 0
            next
        }
        { if ($0 !~ /^[ \t]*#\[/ && $0 !~ /^[ \t]*$/) want = 0 }
    ' "$SRC"/*.rs
}

# The tags must describe the suite that exists: every `#[ignore]` carries a
# known tier and a recorded time, and the tags match cargo's own ignored set.
check() {
    local rc=0 parsed listed tier
    parsed=$(parse_tags)

    # Unknown tier or a missing `~Ns`.
    while IFS=$'\t' read -r name tier secs; do
        case " ${TIERS[*]} " in
            *" $tier "*) ;;
            *) echo "FAIL: $name has unknown tier '$tier'" >&2; rc=1 ;;
        esac
        case "$secs" in
            '' | *[!0-9]*) echo "FAIL: $name has no recorded '~Ns' time (got '$secs')" >&2; rc=1 ;;
        esac
    done <<< "$parsed"

    listed=$(cargo test --lib --quiet --locked -- --ignored --list 2>/dev/null |
        sed 's/: test$//' | sort)
    if [ "$(printf '%s\n' "$parsed" | cut -f1 | sort)" != "$listed" ]; then
        echo "FAIL: the tier tags have drifted from the crate's #[ignore] set" >&2
        echo "  (- tagged, + actually ignored)" >&2
        diff <(printf '%s\n' "$parsed" | cut -f1 | sort) <(printf '%s\n' "$listed") >&2 || true
        rc=1
    fi

    if [ "$rc" -eq 0 ]; then
        printf '%s\n' "$parsed" | awk -F'\t' '
            { n[$2]++; s[$2] += $3 }
            END { for (t in n) printf "  ok: %-11s %2d tests, %5d s recorded\n", t, n[t], s[t] }
        ' | sort
    fi
    return "$rc"
}

# One `cargo test --exact` per test, timed, with the recorded delta.
run_tier() {
    local tier=$1 grep_for=${2:-} skip_for=${3:-}
    local -a names=() secs_of=()
    local name t rec
    while IFS=$'\t' read -r name t rec; do
        [ "$t" = "$tier" ] || continue
        if [ -n "$grep_for" ] && [[ "$name" != *"$grep_for"* ]]; then continue; fi
        if [ -n "$skip_for" ] && [[ "$name" == *"$skip_for"* ]]; then continue; fi
        case "$rec" in '' | *[!0-9]*) rec=0 ;; esac
        names+=("$name")
        secs_of+=("$rec")
    done <<< "$(parse_tags)"

    if [ "${#names[@]}" -eq 0 ]; then
        echo "FAIL: no tests match tier '$tier'" >&2
        return 1
    fi

    CURRENT_STEP="$tier"
    printf '== tier %s (%d tests) ==\n' "$tier" "${#names[@]}"
    printf '%-64s %9s %9s %8s\n' "test" "recorded" "actual" "delta"
    local total_rec=0 total_act=0 failed=0 out t0 t1 act status
    local -a rows=()
    for k in "${!names[@]}"; do
        name=${names[$k]}
        rec=${secs_of[$k]}
        out=$(mktemp)
        t0=$(date +%s%N)
        if cargo test --lib --quiet --locked -- --ignored --exact "$name" >"$out" 2>&1; then
            status="ok"
        else
            status="FAIL"
            failed=1
        fi
        t1=$(date +%s%N)
        act=$(( (t1 - t0) / 1000000000 ))
        total_rec=$((total_rec + rec))
        total_act=$((total_act + act))
        printf '%-64s %8ss %8ss %+7ds  %s\n' "$name" "$rec" "$act" "$((act - rec))" "$status"
        rows+=("| $name | ${rec}s | ${act}s | $((act - rec))s | $status |")
        if [ "$status" != "ok" ]; then
            # The table says which one broke; the log says why.
            sed 's/^/    /' "$out" >&2
        fi
        rm -f "$out"
    done
    printf '%-64s %8ss %8ss %+7ds\n' "total" "$total_rec" "$total_act" "$((total_act - total_rec))"

    summary "### Slow tier: \`$tier\`"
    summary ""
    summary "| test | recorded | actual | delta | |"
    summary "| --- | --- | --- | --- | --- |"
    summary "${rows[@]}"
    summary ""
    summary "Total: recorded ${total_rec}s, actual ${total_act}s (delta $((total_act - total_rec))s)."
    summary ""

    if [ "$failed" -ne 0 ]; then
        echo "FAIL: at least one '$tier' test failed (see the table above)" >&2
        return 1
    fi
    printf '  ok: tier %s passed\n' "$tier"
}

# Time every unit test and report the ones over `--max` seconds. The unit tier
# has a budget — no single test may run away — and nothing else enforces it:
# the suite grew to 229 s one 10-second test at a time before this existed.
# The default is 10 s because the slowest legitimate unit test is ~9 s; the
# audit exists to catch the 90-second kind that used to hide here.
audit() {
    local max=${1:-10}
    local listed ignored name t0 t1
    listed=$(cargo test --lib --quiet --locked -- --list 2>/dev/null | sed 's/: test$//')
    if [ -z "$listed" ]; then
        echo "FAIL: --audit could not list the unit tests" >&2
        return 1
    fi
    # `--list` also lists the `#[ignore]`d tests, but the per-test run below
    # passes no `--ignored`, so they are skipped (and would be timed as a
    # ~0.2 s no-op). Subtract them: the budget is for the unit tier only.
    ignored=$(cargo test --lib --quiet --locked -- --ignored --list 2>/dev/null |
        sed 's/: test$//' | sort)
    if [ -n "$ignored" ]; then
        listed=$(comm -23 <(printf '%s\n' "$listed" | sort) <(printf '%s\n' "$ignored"))
    fi
    local -a rows=()
    echo "== audit: timing $(printf '%s\n' "$listed" | wc -l) unit tests =="
    while read -r name; do
        t0=$(date +%s%N)
        cargo test --lib --quiet --locked -- --exact "$name" >/dev/null 2>&1 || true
        t1=$(date +%s%N)
        rows+=("$(( (t1 - t0) / 1000000 )) $name") # milliseconds
    done <<< "$listed"
    # No `head` in this pipeline: with `set -o pipefail` it closes the pipe on
    # `sort`, which then dies of SIGPIPE (141) before the budget check runs.
    printf '%s\n' "${rows[@]}" | sort -rn |
        awk 'NR <= 20 { printf "%6.2f s  %s\n", $1 / 1000, $2 }'
    local over
    over=$(printf '%s\n' "${rows[@]}" | awk -v m="$max" '$1 > m * 1000' | wc -l)
    if [ "$over" -ne 0 ]; then
        echo "FAIL: $over unit test(s) over ${max}s; move them to a lower tier" >&2
        printf '%s\n' "${rows[@]}" | awk -v m="$max" '$1 > m * 1000 { printf "  %6.2f s  %s\n", $1 / 1000, $2 }' >&2
        return 1
    fi
    echo "  ok: every unit test is under ${max}s"
}

mode=""
tier=""
grep_for=""
skip_for=""
max=10
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tier)
            tier=$2
            shift 2
            ;;
        --all)
            mode="all"
            shift
            ;;
        --list)
            mode="list"
            shift
            ;;
        --check)
            mode="check"
            shift
            ;;
        --audit)
            mode="audit"
            shift
            ;;
        --grep)
            grep_for=$2
            shift 2
            ;;
        --skip)
            skip_for=$2
            shift 2
            ;;
        --max)
            max=$2
            shift 2
            ;;
        -h | --help)
            sed -n '2,45p' "$0" | sed 's/^# //'
            exit 0
            ;;
        *)
            echo "unknown arg: $1" >&2
            exit 1
            ;;
    esac
done

case "$mode" in
    check)
        check
        ;;
    list)
        parse_tags | while IFS=$'\t' read -r name t rec; do
            [ -z "$tier" ] || [ "$t" = "$tier" ] || continue
            printf '%-11s %5ss  %s\n' "$t" "$rec" "$name"
        done | sort
        ;;
    audit)
        audit "$max"
        ;;
    all)
        check >/dev/null || {
            echo "FAIL: run --check first" >&2
            exit 1
        }
        failed=0
        for t in "${TIERS[@]}"; do
            run_tier "$t" "$grep_for" "$skip_for" || failed=1
        done
        [ "$failed" -eq 0 ] || exit 1
        echo "ALL IGNORED TIERS PASSED"
        ;;
    *)
        if [ -z "$tier" ]; then
            echo "usage: scripts/tests.sh --tier ${TIERS[*]} | --all | --list | --check | --audit" >&2
            exit 1
        fi
        case " ${TIERS[*]} " in
            *" $tier "*) ;;
            *)
                echo "FAIL: unknown tier '$tier' (want one of: ${TIERS[*]})" >&2
                exit 1
                ;;
        esac
        check >/dev/null
        run_tier "$tier" "$grep_for" "$skip_for"
        ;;
esac

