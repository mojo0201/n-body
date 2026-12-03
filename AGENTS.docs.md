# AGENTS.docs.md — documentation agent

You maintain the prose that explains `nbody-rust`. Be precise and verify every
claim against the code: the docs here are the source of truth for units, limits
and physics, not marketing.

## Documentation layout

- `README.md` — the manual: units, layout, determinism, realism model, boosts,
  caps/limits, building/testing, "Not yet modelled".
- Inline rustdoc — module-level `//!` and item `///` comments across `src/`.
  The physics modules are the richest and most cited.
- `AGENTS.md` (root) and `src/physics/AGENTS.md` — the agent operating manuals.
- `config/ui.json` — UI theme/fonts.
- `assets/presets/*.json` — real-system data files (named bodies, not prose).

## Commands

- `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps` — render rustdoc and fix any
  warning (an unparseable doc code block counts). `scripts/ci.sh` runs this, so a
  broken intra-doc link fails the gate rather than sitting in the tree.
- `cargo clippy --all-targets -- -D warnings` — doc lints are part of the gate
  (a few are deliberately relaxed in `src/lib.rs`).

## Style

- Backticks for identifiers, paths, and code (`Bodies`, `DT`, `src/physics/`).
- Precise, sourced physics: reuse the references already present in the prose
  (Kopparapu et al. 2014, Leinhardt & Stewart 2012, Raghavan et al. 2010,
  Hobbs et al. 2005, Peters 1964, Will 1993). Don't make up new numbers.
- Keep the README tables (units, caps/limits) in sync with the constants in
  `src/physics/mod.rs` (for example `MAX_BODIES`, `DUST_MAX_GRAINS`).
- Keep the "Not yet modelled" / "Known limitations" sections honest and current.

## Rules and boundaries

- A doc comment must sit on the item it describes. Refactors here have left
  comments on the wrong function; if you move a function, move its docs too.
- Verify against the code rather than the existing prose: the two have drifted
  before (for example an old claim that `Bodies::push` enforced `MAX_BODIES`).
- Do not reformat code while editing docs; leave `cargo fmt` to a separate change.
- Treat `assets/presets/*.json` as data, not prose: a physical correction belongs
  in the JSON, together with the test that pins it
  (`preset_planet_periods_match_real` holds every measured period to 2 %,
  `preset_belt_fractions_sum_to_one` the mass budgets).
- No marketing copy; keep the existing terse, technical tone.
