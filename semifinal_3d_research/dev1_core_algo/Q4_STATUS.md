# Q4 status snapshot (public, sanitized)

Q4 (LATENT-D1-20261231-1333) development snapshot of dev1 core algorithm work.
**All numbers are development-only** on consumed dev seeds (withheld here); formal sealed
evaluation remains blocked pending independent-permission-domain sign-off. No claim of
algorithmic superiority is made; the preregistered abandon/pivot rule was exercised.

## What changed vs Q3 (8 audit defects fixed)

- `paired/physics.py`: action grid unified to **0.05 N*s** (Q2-compatible; fixes the
  grid-dependent near/far classification) and all example outputs record `action_grid`.
- `decision/inference.py`: weighted robust nonlinear fitting (scipy `least_squares`,
  soft_l1/cauchy, studentized outlier removal), parameter covariance propagated to
  prediction uncertainty; `_fit_affine` actually uses weights.
- `decision/source_effect.py`: nested-model zero-effect leakage removed (k=0 / mu=nom no
  longer counted as law anomalies); calibration perturbation rescaled to the block mean
  standard error; leave-one-speed jackknife instead of dropping the high-speed half;
  deterministic tie-break (worst risk -> mean-hit score -> closeness to a0).
- `decision/experiment.py`: CRC risk-control and equal-coverage threshold protocols on
  frozen calibrate/select splits; `shuffled_source` permutes source-risk vectors only.
- `decision/withdrawal.py`: near + far dual goals, randomized physics per family,
  weighted archive scoring; sealed predictions revealed after S2.
- `s1/observation.py`: multi-signal OOD mismatch tests (joint reduced chi-square after
  outlier removal, curvature test, speed-ordered residual trend).
- `bridge/harness.py`: non-terminal frames validated pre-float (finite y_hat, positive
  sigma) with the same strictness as consume().
- `isolation/`: Docker-based prediction isolation with **zero bind mounts** (inputs baked
  into the image, /out tmpfs, outputs via docker cp) because Docker Desktop WSL2 bind
  mounts leak host drive letters via 9p mount metadata; 7/7 refusal probes pass.

## Results (development-only, honest)

- Fixed mechanism works where it should: clean-group law false alarms 58.3% -> **0%**;
  sensor-group 100% -> **0%**; OOD detection 12% -> **94% (piecewise) / 80% (quad)**;
  far-goal S2 independent archive produces correct `pause -> execute+hit` updates (Q3 was
  structurally zero). `uninformative` evidence keeps pause/undecided.
- Preregistered abandon/pivot: under CRC-0.02 and equal-coverage protocols the
  `candidate_source` engine still loses to simple baselines (select loss 0.785 vs
  mean_hit 0.7575 / worst_minimax 0.765; paired contrasts negative with one-sided 95%
  lower bounds < 0). **source_effect is abandoned as the decision-strategy engine**;
  the locked engine is `best simple baseline + OOD gate`, keeping `source_effect` as an
  attribution/explainability and teaching component.

## Not included here

Dev seeds, task documents, truth files, private logs, sealed sets, local paths, the
project venv. Formal reserved seeds are untouched.
