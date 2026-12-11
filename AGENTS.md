# AGENTS.md

Operating manual for AI coding agents working in `nbody-rust`: a real-time 3D
N-body planetary-system simulator in Rust (wgpu + egui + winit), ~78,000 lines
under `src/` (about 43,700 excluding tests). The physics is the hard part; its
own rules live in `src/physics/AGENTS.md`. Three specialised agents expand on
this file:
`AGENTS.docs.md` (documentation), `AGENTS.testing.md` (running/CI), and
`AGENTS.test-authoring.md` (writing tests and enumerating cases).

## Commands

Build and run:

- `cargo run --release --bin nbody-rust` — the app (only path that exercises the renderer).
- `cargo build --release --bin headless` — throughput/energy harness (`--json`, `--quiet`, `--solar`, `--min-ratio`).
- `cargo build --examples` — the 48 diagnostic examples. They are the first thing to rot when a signature changes and must always compile.

Test:

- `cargo test --lib` — 1003 unit tests (~30 s on 12 cores). Each ignored test
  declares its tier in its own reason (`tier=isolated|population|soak; ~Ns; why`),
  so this command *is* the unit tier by construction.
- `scripts/tests.sh --tier isolated|population|soak` — the 33 ignored tests, one
  process each, timed against the `~Ns` in their tag. `--all` runs every tier,
  `--list` prints the table, `--check` verifies the tags against the crate's
  `#[ignore]` set, `--audit` times every unit test and fails on anything over
  `--max`. Use `--tier population` when touching the spawner or early evolution,
  `--tier soak` for the integrator, presets or moon code, `--all` before a
  release. CI runs both tiers on every physics push (`.github/workflows/physics.yml`)
  and weekly.
- `scripts/ci.sh` — the whole gate, in this order: rustfmt, clippy, rustdoc, the
  unit suite, the binary-target suite (`cargo test --bins`, the only place the
  eight render-thread regressions run), the isolated tier, a release build of
  every bin, the headless CLI contract, the examples build, and sweep.sh format.
  Every cargo call is `--locked`. Run before pushing.

Lint and format:

- `cargo clippy --all-targets -- -D warnings` — CI treats warnings as errors.
- `cargo fmt` / `cargo fmt --check` — the tree is rustfmt-clean and `scripts/ci.sh` enforces `cargo fmt --check`; keep new code formatted.

Toolchain notes: edition 2024 (let-chains `if let ... && ...` are used throughout);
`rust-toolchain.toml` pins the compiler the gate is measured against (bump it
deliberately, and bump `RUST_VERSION` in `.github/workflows/ci.yml` with it);
`.cargo/config.toml` builds with `-C target-cpu=native`, so local binaries are tied
to the machine that built them, while CI sets `RUSTFLAGS=-C target-cpu=x86-64-v3`
so its cache is portable across the runner pool.

## Project structure

- `src/main.rs` — the binary: winit event loop, wgpu setup, render/physics thread split. `SimState` methods are split across `src/sim_*.rs`.
- `src/lib.rs` — library surface used by the bins, examples, and tests.
- `src/bin/` — `headless.rs` (harness) and `find_planets.rs` (intentional empty stub; leave it).
- `src/physics/` — all simulation code; see `src/physics/AGENTS.md`.
- `src/render.rs` + `src/render.wgsl` — instanced renderer, black-hole ray tracer, colours. They share a buffer-layout contract (instance structs, attribute offsets); change both together.
- `src/present.rs` — render-only interpolation between slow physics steps.
- `src/ui/*` — egui panels (dock, stats, plots, inspector, list, saves, systems, events, stability).
- `assets/presets/*.json` — real systems, embedded with `include_str!`. `config/ui.json` — theme/fonts.
- `user_presets/*.json` — optional user-authored systems, loaded at runtime and git-ignored.
- `examples/`, `scripts/`, `tools/`, `saves/` — diagnostics, CI/sweep, one-off helpers, save files (`saves/` is git-ignored).

## Threading

Two threads share `Bodies` behind a mutex:

- The render thread (winit) sets `render_wants` before taking the lock; the physics thread yields to it, so a busy simulation can never starve a frame.
- The render thread must not block for long; `ui::draw` and renderer reads happen under that lock and stay read-only.
- Slow playback is presentation-only: `present::PresentationClock` interpolates body positions between completed physics steps for the renderer. It never mutates `Bodies`, never changes collision timing, and is bypassed only while replaying or at high speed (above ~0.5× a step is shorter than a frame). Four details make it smooth and must be kept: the interpolant is a cubic Hermite over position *and* velocity at both ends (a chord cuts across a curved orbit — a disk tracer turns ~80° per step and the impactor moves ~19 R⊕ per step); the interpolation target is the last *completed* state, never the live columns (a step split across 4 ms physics slices leaves them part-way into the next one), so the overlay stays active at the end of a step and is merely frozen while paused; a body-set change keeps the previous completed state as the "from" side (the id lookup handles a body on only one side) so a merge does not snap the scene; and a measured step cadence replaces `DT / speed`, which the pacer's real interval does not match; the Hermite tangent scale is the measured interval between the two snapshots, not `DT`, because a pause or a catch-up burst can leave them more than one step apart. Everything that positions something on screen reads that same overlay — the camera (`update_follow`), the dust fields (`update_dust`), the UI overlays (labels, selection ring, spin axes) and click picking (`SimState::pick`) included. The camera goes *exactly* to the followed body's drawn position, and no body is ever drawn at the camera instead of its own position: any lag between the two offsets the rest of the scene from the followed body by that lag, which scales with speed (60 ms of filter on Earth at 1 AU was over a thousand R⊕) and collapses the moment the sim is paused. The overlay `ViewInfo` is built **after** `update_follow` and from the same `positions`: building it first projected the ring/labels through the previous frame's camera, so they trailed a followed body and the offset grew with zoom. The selection-ring radius and label anchor use `render::displayed_screen_radius` (the interpolated radius with the renderer's per-kind pixel floor), never the raw `b.r[i]`. Trails record completed states but draw a live tip at the current interpolated position, so their leading edge stays on the body between steps instead of jumping once per step.
- Lock order is always `bodies` -> `job` -> `history`. Never acquire them in a different order.
- Any action that edits, deletes, saves, loads, or single-steps must call `shared.settle_step(&mut b)` first (it finishes a paused mid-step, whose indices/tree/momentum an edit would invalidate). World replacements (generate / load / preset) call `shared.world_replaced()` instead; it clears the job slot **immediately**, because the physics loop only notices `clear_accum` on its next iteration and an edit on the next frame would otherwise run the old job against the new bodies. `SimState::is_busy` includes a **playing replay**: its time advances only inside `enter_replay`, i.e. only on a redraw.

## Code style and boundaries

- Rust 2024; match surrounding conventions (struct-of-arrays indexing, `matches!`, let-chains).
- NaN-safe numeric comparisons: write `!(x > 0.0)`, not `x <= 0.0`.
- Random Generate type/age are constraints on the realistic sampler, not free overrides. `SpawnOptions::default()` must stay bit-identical to the pre-options path; multi-system generation drops the constraints, and early evolution stays young-only (default on, never forced onto old systems).
- Never change `XorShift::next_u32` (`src/physics/rng.rs`) — its exact bit sequence is a reproducibility contract.
- Only use glyphs the embedded fonts carry. egui is built without its bundled fonts (`epaint_default_fonts` is not in `Cargo.lock`), so `theme::MONO_CHAIN` and friends *are* the whole font stack, and a code point none of them maps renders as a blank box with no warning. `theme::tests::every_literal_glyph_exists_in_the_embedded_fonts` walks every string and char literal under `src/` and fails on anything undrawable; DejaVu Sans has the widest coverage and closes every chain.
- Never add a random draw to an existing spawn path: it renumbers every later generated system. New features use a private RNG seeded from the object (see `src/physics/AGENTS.md`).
- Camera pitch is an angle and wraps (`view::wrap_pitch`, ±π), so the right-drag and the tilt slider can pass the edge-on "flat" view and look at the system from underneath. Do not clamp it at ±π/2; the slider covers 0–360° and an "Underside" preset jumps to 180°.
- Never change the save-file layout without bumping `SAVE_VERSION`, keeping older versions loadable, and updating the round-trip tests in `src/physics/save.rs`.
- The release profile deliberately does not set `panic = "abort"`: `physics_supervisor` (`src/sim_thread.rs`) recovers a panicked physics thread.
- Strip tool-scratch annotations (e.g. "signature unconfirmed", "← added") before committing.

## Git workflow

- Small, single-purpose commits titled `type: summary` (e.g. `fix:`, `perf:`); linear history on `main`.
- Run `scripts/ci.sh` before merging, and `scripts/tests.sh --all` (or the
  matching tier) for physics/spawn/moon changes.
