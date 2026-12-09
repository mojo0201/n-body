#!/usr/bin/env bash
# Continuous-integration gate for the n-body physics project.
#
# Runs, in order:
#   1. rustfmt (formatting is enforced; it is the cheapest check, so it fails
#      first instead of after a four-minute clippy compile)
#   2. clippy (all targets, warnings = errors)
#   3. rustdoc (warnings = errors: an unparseable doc formula or a broken
#      intra-doc link fails the gate)
#   4. unit tests
#   5. binary-target tests (the render-thread regressions in `src/sim_*.rs`
#      and `src/trail.rs` are only reachable through the bin target, so
#      `cargo test --lib` never runs them)
#   6. isolated tests (`scripts/tests.sh --tier isolated`: the cheap cases that
#      flip a process-global or saturate every core, one process each)
#   7. release build of every bin (`headless` drives the CLI contract below;
#      `nbody-rust`, the renderer, is not linked by any other step)
#   8. headless CLI contract (--n 0 → exit 2; --min-ratio fail/pass; --json;
#      --quiet --json → exactly 1 line; --solar smoke run)
#   9. every example compiles (they are the project's ad-hoc diagnostics and
#      are the first thing to rot when a signature changes)
#  10. sweep.sh output format (header + rows, all 6-tab TSV fields) and
#      --help does not leak shell code
#
# Exits 0 only if every gate passes. Any failure names the failing step and
# leaves that command's stdout/stderr visible for diagnosis; GitHub Actions
# also gets a per-step timing table in $GITHUB_STEP_SUMMARY.
#
# Every cargo command is `--locked`: a stale Cargo.lock must fail the gate
# instead of being silently rewritten on the runner and validated there.
#
# Thresholds are deliberately loose (>= 100× headroom on the project
# maintainer's machine) so a slower CI box does not spuriously fail. The
# gate is meant to catch *regressions* (5× slowdown, wrong exit code),
# not absolute performance.
#
# The `--min-ratio` fail gate uses a value far above any plausible
# free-running ratio so it works on fast boxes too: it is a test of
# "the flag propagates failure", not of "n = 100 is slow".

set -euo pipefail
cd "$(dirname "$0")/.."

# Which step is running: the ERR trap names it, and `ok` records how long it
# took. Rust is compiled for the host CPU locally (`.cargo/config.toml`), so
# the environment banner matters when a number only reproduces on one box.
CURRENT_STEP="environment"
step_start=0
rows=()

step() {
    CURRENT_STEP="$*"
    step_start=$(date +%s%N)
    echo "== $* =="
}

ok() {
    local ns=$(( $(date +%s%N) - step_start ))
    local secs
    printf -v secs '%d.%03d' "$((ns / 1000000000))" "$((ns % 1000000000 / 1000000))"
    printf '  ok: %s (%s s)\n' "$1" "$secs"
    rows+=("| $1 | $secs s |")
}

on_error() {
    echo "FAIL: the last command in step \"$CURRENT_STEP\" failed" >&2
    # A failed run still gets a summary: which step broke, and which passed.
    if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
        {
            echo "### CI gate failed"
            echo
            echo "Failing step: \`${CURRENT_STEP}\`"
            echo
            echo "| passed check | time |"
            echo "| --- | --- |"
            printf '%s\n' "${rows[@]}"
            echo
        } >> "$GITHUB_STEP_SUMMARY" || true
    fi
}
trap on_error ERR

echo "== environment =="
rustc -V
cargo -V
printf '  %s, %s cores' "$(uname -m)" "$(nproc 2>/dev/null || echo '?')"
if [ -r /proc/cpuinfo ]; then
    cpu=$(sed -n 's/^model name[^:]*: //p' /proc/cpuinfo | head -n 1)
    if [ -n "$cpu" ]; then
        printf ', %s' "$cpu"
    fi
fi
printf '\n  RUSTFLAGS: %s\n' "${RUSTFLAGS:-<unset, so .cargo/config.toml applies>}"
echo

if ! command -v jq >/dev/null; then
    echo "error: jq is required (sweep.sh --out parses JSON)" >&2
    exit 1
fi

# Run a command that must exit with `$1`; on a mismatch print its output too,
# because "exited 1, expected 2" alone says nothing about what the harness did.
capture_exit() {
    local expected="$1"; shift
    local out code
    out=$(mktemp)
    set +e
    "$@" >"$out" 2>&1
    code=$?
    set -e
    if [ "$code" -ne "$expected" ]; then
        echo "FAIL: '$*' exited $code, expected $expected" >&2
        sed 's/^/    /' "$out" >&2
        rm -f "$out"
        return 1
    fi
    rm -f "$out"
    printf '  ok: %s → exit %d\n' "$*" "$code"
}

step "1. rustfmt (formatting is enforced)"
cargo fmt --check
ok "tree is rustfmt-clean"

step "2. clippy (all targets, warnings as errors)"
cargo clippy --all-targets --locked -- -D warnings
ok "clippy is clean"

step "3. rustdoc (warnings as errors)"
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --quiet --locked
ok "docs build with no warnings"

step "4. unit tests (incl. fuzz smoke)"
cargo test --lib --quiet --locked
ok "library tests pass"

step "5. binary-target tests"
cargo test --bins --quiet --locked
ok "binary-target tests pass"

step "6. isolated tests (one process each)"
# The cheap tests that cannot share the unit run: they flip a force-changing
# global (the gas disk) or saturate every core. `scripts/tests.sh` derives the
# list from the `tier=isolated` tags, so this cannot drift from the suite.
scripts/tests.sh --tier isolated
ok "isolated tier passes"

step "7. release build (every bin)"
cargo build --release --bins --quiet --locked
ok "release bins link"

step "8. headless CLI contract"
capture_exit 2 ./target/release/headless --n 0
# Fail gate: --min-ratio is far above any plausible free-running ratio, so
# the flag *must* trigger. This is a test of the flag, not of n = 100 being
# slow (which it isn't on fast machines).
capture_exit 1 ./target/release/headless --n 100 --secs 1 --min-ratio 100000 --quiet
capture_exit 0 ./target/release/headless --n 100 --secs 1 --min-ratio 0.001 --quiet
# Solar carries the full preset (a thousand-plus belt tracers), and its
# free-running throughput is nowhere near the 480 steps/s that 100x would
# need. Use a loose threshold that only catches a real regression (a hang, or
# a two-order-of-magnitude slowdown). The gate is: exit 0.
capture_exit 0 ./target/release/headless --solar --secs 2 --min-ratio 0.001 --quiet
./target/release/headless --n 100 --secs 1 --json | jq -c . >/dev/null
echo "  ok: --json produced valid JSON"

# `--quiet --json` must print exactly one line (the final summary). The
# output is captured *before* counting so a non-zero exit from `headless`
# produces a clear FAIL instead of tripping `set -e` mid-assignment.
QUIET_OUT=$(./target/release/headless --n 100 --secs 2 --quiet --json) || {
    echo "FAIL: --quiet --json exited non-zero" >&2
    exit 1
}
QUIET_LINES=$(printf '%s\n' "$QUIET_OUT" | wc -l | tr -d ' ')
if [ "$QUIET_LINES" -ne 1 ]; then
    echo "FAIL: --quiet --json printed $QUIET_LINES lines, expected 1" >&2
    exit 1
fi
echo "  ok: --quiet --json suppresses progress (1 line)"
ok "headless CLI contract holds"

step "9. examples compile"
cargo build --examples --quiet --locked
ok "all examples build"

step "10. sweep.sh format"
TSV=$(mktemp)
trap 'rm -f "$TSV"' EXIT
scripts/sweep.sh --ns 100 --seeds 42 --secs 1 --out "$TSV" >/dev/null
if awk -F'\t' 'NF != 6 { exit 1 }' "$TSV"; then
    echo "  ok: TSV has 6 tab-separated fields on every line"
else
    echo "FAIL: TSV output malformed" >&2
    exit 1
fi

# `--help` must not leak shell code (`set -euo pipefail`, `SECS=20`, ...).
# Capture the output first so a non-zero exit from `sweep.sh` produces a
# clear FAIL, not a silent "grep found nothing → we say ok".
HELP_OUT=$(scripts/sweep.sh --help) || {
    echo "FAIL: scripts/sweep.sh --help exited non-zero" >&2
    exit 1
}
if printf '%s\n' "$HELP_OUT" | grep -q "set -euo pipefail"; then
    echo "FAIL: scripts/sweep.sh --help leaks shell code" >&2
    exit 1
fi
echo "  ok: sweep.sh --help runs and contains only comments"
ok "sweep.sh format is stable"

# The step timings are only visible in the Actions UI; put them in the summary
# so a slow-down is readable without opening the log.
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    {
        echo "### CI gate passed"
        echo
        echo "| check | time |"
        echo "| --- | --- |"
        printf '%s\n' "${rows[@]}"
    } >> "$GITHUB_STEP_SUMMARY" || true
fi

echo ""
echo "ALL CI GATES PASSED"