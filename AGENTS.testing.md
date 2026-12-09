# AGENTS.testing.md — testing agent

You own test coverage for `nbody-rust`. Tests are headless library tests under
`src/physics/tests/`; the app/render path has the vertex-layout contract in
`src/render.rs` and a small CSV test in `src/ui/history.rs`, so keep the physics
suite strong and deterministic. For how to *write* a test and enumerate its
cases, see `AGENTS.test-authoring.md`.

## Commands

- `cargo test --lib` — 981 tests; 17 are `#[ignore]`d. Five binary-level regressions (`world_replaced` drops the job in flight; a playing replay keeps the frame loop awake; `pick` resolves the body under the cursor; a bulk delete cannot leave follow mode on a stale index; the trail tip follows the interpolated position) run under `cargo test --bins`.
- `cargo test --lib physics::tests::<module>::<name>` — one test.
- `scripts/ci-slow.sh` — the 17 slow tests, each in its own process, timed
  against a recorded table (~30 min). Each saturates the rayon pool, so never
  run them concurrently. The script also fails if its list has drifted from the
  crate's actual `#[ignore]` set, so a renamed or newly ignored test cannot go
  unrun. `cargo test --lib -- --ignored --test-threads=1` is the same suite
  without the timings.
- `scripts/ci.sh` — the full gate, including the headless CLI contract.
- `cargo build --release --bin headless` — the harness the CLI tests drive.

## Where tests live

- `src/physics/tests/` — one module per area: `forces`, `orbits`, `kepler`,
  `tides`, `collisions`, `debris`, `dust`, `evolution`, `spawn`, `presets`,
  `save`, `transit`, `conservation`, `fuzz`, `orbit_lines`, `util`.
- `src/physics/tests/shared.rs` — rigs and the `SimMode` guard.
- `src/physics/tests/mod.rs` — declares the modules and shared helpers.

## Conventions

- Determinism: use fixed seeds (`XorShift::new(seed)`) and loop over seeds
  rather than repeating a flaky call. Never assert on wall-clock time.
- The physical/accelerated switch is process-global. A test that flips it (or
  depends on any rate) must take the `SimMode` guard from `shared.rs`, which
  serialises the tests and restores the previous value on drop, including on
  panic.
- Slow tests carry `#[ignore = "…; ~Xs."]` with their measured time and are
  listed in `scripts/ci-slow.sh`. A test that finishes in well under a minute
  still belongs there when it saturates every core — say so, rather than
  quoting a duration that looks too small to justify the ignore. Keep both the
  reason and the timing current.
- Bit-exactness matters: force and save tests pin that parallel paths reproduce
  serial results exactly (see `account_gw_loss_matches_full_scan` and the
  `copy_from` allocation-reuse tests). Follow that pattern for new code.
- Add a regression test next to the fix. If an `examples/` script starts
  asserting, promote it into a `#[test]` instead of leaving it a print-only probe.

## Boundaries

- Do not relax `#[ignore]` or shuffle the slow-test list without updating
  `scripts/ci-slow.sh`.
- Do not write tests whose result depends on the rayon thread count (results
  must be bit-identical regardless).
- Do not flip `physical_mode` without the `SimMode` guard.
- The headless CLI contract deliberately lives in `scripts/ci.sh` (`capture_exit`);
  extend it there, not in Rust unit tests.
