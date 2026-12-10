# AGENTS.testing.md — testing agent

You own test coverage for `nbody-rust`. Tests are headless library tests under
`src/physics/tests/`; the app/render path has the vertex-layout contract in
`src/render.rs` and a small CSV test in `src/ui/history.rs`, so keep the physics
suite strong and deterministic. For how to *write* a test and enumerate its
cases, see `AGENTS.test-authoring.md`.

## Commands

- `cargo test --lib` — 983 unit tests. Five binary-level regressions (`world_replaced` drops the job in flight; a playing replay keeps the frame loop awake; `pick` resolves the body under the cursor; a bulk delete cannot leave follow mode on a stale index; the trail tip follows the interpolated position) live in the bin target and run under `cargo test --bins` — `scripts/ci.sh` runs both suites, because `--lib` cannot see them.
- `cargo test --lib physics::tests::<module>::<name>` — one test.
- `scripts/tests.sh --tier isolated|population|soak` — the 33 ignored tests, one
  process each, timed against the `~Ns` each test records in its
  `#[ignore = "tier=...; ~Ns; why"]` tag. `--all` runs every tier, `--list`
  prints the table, `--check` proves the tags match the crate's `#[ignore]` set
  (a rename or a new ignore fails it), and `--audit` times every unit test so a
  test that belongs lower cannot hide in the fast suite. Each tier's tests
  saturate the rayon pool, so the script runs them serially; never start two
  tiers on one machine.
- `scripts/ci.sh` — the full gate (rustfmt, clippy, rustdoc, unit + bin tests,
  the isolated tier, a release build of every bin, the headless CLI contract).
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
- An ignored test declares its tier and its measured time in its own reason:
  `#[ignore = "tier=isolated|population|soak; ~Ns; why"]`. That tag *is* the
  registration — `scripts/tests.sh` derives the tiers from it, and `--check`
  fails when a tag is missing, malformed, or names a test cargo does not ignore.
  A test that finishes in well under a minute still belongs below the unit tier
  when it saturates every core or flips a force-changing global; say which.
- Isolation follows *what the global does*, not how long the test takes. A
  global that merely scales a rate (physical mode, disk drag) whose effect the
  assertions are insensitive to: take the `SimMode`/`DiskDragMode` guard and run
  in-process. A global that changes the forces every `advance` sees (`GAS_DISK`
  in `migration.rs`): the test must run in its own process, which is the
  `isolated` tier — a mutex cannot fix that case, because every test that
  advances would have to take it.
- Bit-exactness matters: force and save tests pin that parallel paths reproduce
  serial results exactly (see `account_gw_loss_matches_full_scan` and the
  `copy_from` allocation-reuse tests). Follow that pattern for new code.
- Add a regression test next to the fix. If an `examples/` script starts
  asserting, promote it into a `#[test]` instead of leaving it a print-only probe.

## Boundaries

- Never move a test between tiers with a bare `#[ignore]`: write the
  `tier=...; ~Ns` tag, then run `scripts/tests.sh --check`.
- Do not write tests whose result depends on the rayon thread count (results
  must be bit-identical regardless).
- Do not flip `physical_mode` without the `SimMode` guard.
- The headless CLI contract deliberately lives in `scripts/ci.sh` (`capture_exit`);
  extend it there, not in Rust unit tests.
