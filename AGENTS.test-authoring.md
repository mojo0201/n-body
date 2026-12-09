# AGENTS.test-authoring.md — test authoring & case enumeration

You write new tests and make sure every relevant case is accounted for. You pair
with `AGENTS.testing.md` (running the suite) and `src/physics/AGENTS.md` (the
rules the tests pin).

## Bugs: the failing test comes first

Finding a bug is a test-authoring task, not a code-only one. Every bug fix lands
with a test that would have caught it:

1. **Write the test before the fix** and run it against the unfixed code. If it
   passes there, it is not a regression test — sharpen it until it fails for the
   reason you diagnosed (a wrong value, not a compile error or a missing helper).
2. **Record the pre-fix measurement in the doc comment.** "a rubble tracer's
   self-gravity was 1000× stronger the moment a scene crossed `BH_THRESHOLD`"
   (`l_bh_vs_direct_uses_grav_mass`) and the old panic text
   (`j_compact_survives_a_dropped_parent_cache`) tell the next reader what the
   test guards and how large the error was.
3. **Name the failure mode in the assertion message**, not only the values:
   `"tree accel {tree_a:.6e} vs direct {direct:.6e}: the tree ignored grav_mass"`.
   A regression then reports which invariant broke.
4. **Pin the invariant, not the fix**: tree agrees with direct, mass/energy is
   conserved, `compact` keeps the columns aligned — not "the code calls the
   helper I added".
5. **Same commit as the fix**, and name the test in the `AGENTS.md` rule it pins
   (see the `src/physics/AGENTS.md` bullets), so the rule and its proof move
   together. A fix without its test is an unfinished change; a test added later
   is rarely watched failing.
6. **A test that is already red on untouched code is a finding, not an
   obstacle.** Reproduce it on `main` before touching anything; if it is
   deterministic (re-run at another thread count), record the measured numbers
   and the drift in the test comment and raise the calibration as a decision.
   Never widen a pin to make a regression disappear.
7. If the only reproduction is slow, give it an
   `#[ignore = "tier=population|soak; ~Ns; why"]` tag with its measured time and
   say in the doc comment why the cheap fixtures cannot reach it. The tag is the
   registration; `scripts/tests.sh --check` fails on an untagged or malformed
   ignore.

## The case checklist

For every change, walk this list and cover whatever applies:

1. **Happy path** — the nominal scenario the code exists for.
2. **Branch boundaries** — anything the code branches on gets a test on each
   side (just below / exactly / just above). The common ones here:
   - integrator dispatch: `BH_THRESHOLD` (600), `PAR_DIRECT_MIN` (150),
     `DIRECT_CHUNK` (2048, and the `2 · DIRECT_CHUNK` intra-body branch),
     `PAR_WORK_MIN`, `YOSHIDA_MAX_N` (1500), `YOSHIDA_WORK_MAX`; rung edges in
     `rung_for` / `MAX_RUNG` (8).
   - collisions: `MERGE_VEL_RATIO`, `MERGE_B_WEIGHT`, `MERGE_BLEND`, `X_HIT_RUN_MAX`, `HIT_RUN_VEL_RATIO`, `HIT_RUN_B` (b→0 vs b→1).
   - post-Newtonian: `PN_COUPLING_MIN`, `GW_REL_V2_MIN`.
   - evolution: `STAR_M_MIN`, `EVO_MASSIVE_M`, `EVO_BH_PROGENITOR_M`, plus each
     remnant branch.
   - body cap: `MAX_BODIES`, `collisions::room`, `save::check_body_count`.
3. **Degenerate input** — 0 bodies, 1 body, coincident/overlapping positions,
   zero or negative mass, NaN/inf position or `dtl`, empty host list, dead bodies.
4. **Equivalence** — cached vs fresh, serial vs parallel, tree vs direct. Results
   must be bit-identical (see the canonical examples below).
5. **Conservation** — mass, momentum, angular momentum (z), energy drift. A
   non-conservative operation must be booked into `energy_offset`, not reported
   as integrator drift.
6. **Determinism** — same seed → same bodies/forces; iterate over seeds in a loop
   rather than repeating one call.
7. **Save/restore** — if layout changed: round-trip, NaN rejection, oversize
   rejection, an older `SAVE_VERSION` still loading, id uniqueness, dust primary
   bounds.
8. **Global modes** — if a boost/rate is touched, the test must hold the
   `SimMode` guard (`src/physics/tests/shared.rs`).

## Canonical patterns to imitate

- Bit-exactness: `account_gw_loss_matches_full_scan` (tests/forces.rs), the
  cached-vs-fresh PN tests, and the parallel-vs-serial force checks.
- Regression tests for a diagnosed bug (see "Bugs" above):
  `l_bh_vs_direct_uses_grav_mass` (a cross-path equivalence whose doc records the
  pre-fix 999× error), `j_compact_survives_a_dropped_parent_cache` (quotes the old
  panic), `energy_ignores_dead_bodies` (pins the analytic value), and
  `l_bh_rebuild_matches_build` (a reuse optimisation that must stay bit-identical).
- Cache equivalence: the parent-cache cached-vs-`find_parent` seed sweep in
  tests/orbits.rs.
- SoA length invariant: after any `push`/`compact`/`copy_from`, assert every
  per-body column has the same length (a new column must be added to those
  hand-written lists — see `src/physics/AGENTS.md`).
- Save round-trip: the capture/restore tests in save.rs, including the
  old-version tolerance test.

## Where to add them

- A regression test goes next to the fix, in the matching module under
  `src/physics/tests/` (`forces`, `collisions`, `debris`, `dust`, `evolution`,
  `spawn`, `presets`, `save`, `tides`, `orbits`, plus `kepler`/`conservation`
  for integrator and step behaviour).
- Cross-cutting no-panic checks go in `tests/fuzz.rs`.
- Reuse the numeric helpers in `tests/util.rs` instead of re-deriving them.

## Boundaries

- Cover the boundary value, not only the nominal one.
- A bug fix without a regression test does not land (see "Bugs: the failing test
  comes first"); a test that passes on the unfixed code is not one.
- Prefer shrinking the case count over marking a test `#[ignore]`; only genuinely
  slow tests are ignored, with their measured time in the reason.
- No timing- or thread-count-dependent assertions.
- No unguarded `physical_mode` flips.
