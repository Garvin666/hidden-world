# Q3 status snapshot (public, sanitized)

This folder adds the Q3 public slice of dev1 core algorithm work. **All Q3 numbers are
development-only**: dev seeds are consumed and omitted here; no formal sealed evaluation was
run because an independent OS permission domain was unavailable. No claim of algorithmic
superiority is made.

## What is included

- `paired/worlds.py`: fixed-evidence world generator with independent sampling of record count,
  speed subset, noise, goal distance, device flag; near/far paired-world construction; S0/S1/S2
  family generator; simple shortcut check. OOD mechanisms (quadratic drag, piecewise friction,
  nonlinear sensor) are included and verified non-equivalent to the in-model grid.
- `decision/source_effect.py`: fixed-evidence diagnosis (6 hypotheses, same-origin calibration
  deduplication, no forced highest-weight compatibility when models do not fit) and a single
  added mechanism over mean-hit proposal: source-block variants (drop high-speed slide block,
  drop independent archive, calibration ±2σ, missing calibration marked inapplicable) with
  worst-case risk check and optional action switch; no adaptive probing.
- `bridge/harness.py`: fixed ledger where execute terminal frames go only to isolated
  `execute_outputs` (never HistoryStep), terminal frame resolution (moving video keeps last
  frame; stationary fusion never shrinks sigma; invalid terminal never falls back), and strict
  pre-float rejection of missing/non-finite/non-positive-sigma readings.
- `examples/near_far.json`: shared-evidence near/far example (near common hit executes; far
  candidate pauses; mean_hit executes at far). Descriptions are generated from numeric fields.

## Development result (negative; honest)

On the development select set the source-effect candidate did not beat simple controls and was
more conservative (select loss 0.925 vs mean_hit 0.933 vs simple worst-case minimax 0.842;
paired one-sided 95% lower bound vs mean_hit was -0.0583, vs worst_minimax -0.1667). Therefore
the superiority claim is rejected; simple baselines are retained. S1 same-source copy left
diagnosis unchanged (rate 1.0); after sealed S2 reveal the model revised 34/160 with 1 wrong,
but action changes were 0. Full dev tables, internal seeds, sealed truth, paired tables and
internal reports are intentionally NOT included in this public repository.

## Not included / boundaries

- No private truth, no holdout/sealed data, no internal seeds, no paired results tables, no
  internal handoff/decision documents; formal sealed evaluation was not executed.
- Real Dev2 neural model is not provided; real Dev3 CV is used for offline single-frame
  localization only (not real-time 3D closed loop); no "real integration passed" claim.
- Run public tests from the repository root:
  `python -m unittest discover -s semifinal_3d_research/dev1_core_algo/tests -t semifinal_3d_research/dev1_core_algo -v`
