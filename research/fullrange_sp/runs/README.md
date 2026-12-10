# Finished training launchers (moved here 2026-12-10)

One-off launchers, chains, watchdogs and per-run eval loops of runs that are finished or stopped
(v106 .. v155, hp_* study, fsp13/fsp16 generation, lean_fsp13). Kept as the record of how each run was
launched; CLAUDE.md and the memory files still name them as `research/fullrange_sp/<file>` -- they are
now in this folder. Repo-root lookups (`$(dirname "$0")/../../..`) and cross-references between these
scripts were updated for the move; absolute output/log paths are unchanged.

Reusable tools (calib_synth, solver_sweep, stretch/rescale_cosine, mix_splits, ...) stay in
`research/fullrange_sp/`, as do the launchers of the run in progress (v156).
