# Q6 status snapshot (public, sanitized)

Q6 (LATENT-D1-20261231-1448) — team-wide 121-point axis alignment and phase-one final
closure. **All numbers come from a one-shot sealed blind test on reserved seeds (withheld)
under zero-bind-mount container isolation.** The preregistered decision-gating abandon
condition triggered; the honest negative result is preserved.

## What changed vs Q5

- **Team axis**: dev1 `ACTION_IMPULSES = np.linspace(0.6, 5.5, 121)`, verified pointwise
  against `dev2_model.simulation.AXIS` (max abs diff < 1e-12); examples record `action_grid`.
- **Three protocols in one main container phase** (crc_alpha_0.05 / cov_0.50 / crc_alpha_0.02),
  every method (incl. `mean_hit_no_ood_gate`) fairly calibrated on dev WITHHELD (n=400);
  union alarm threshold from clean WITHHELD (n=250) via LTT/CP.
- **Main engine preregistered as `mean_hit + OOD gate`** (Q5 showed mean_hit beats
  worst_minimax); knowledge adds **two-origin cross-check views** (dev level).
- **Zero-post-results-patch discipline**: 5 pipeline fixes happened strictly BEFORE any formal
  score existed; each disclosed with old/new SHA-256 in `protocol/frozen.json` amendments.
  Predictions (3,600 + 200 + 200 sealed rows) consumed unchanged protocol semantics.

## Formal blind test results (one-shot, honest)

- **Passed**: isolation (8/8 probes x phases, audit 12/12), clean-N false alarms, OOD
  detection / single-high-confidence / clean misflag, strict nominal-95% conformal coverage
  (99.13% in-model, width 0.272 m), knowledge K recall (241/300, lower95 76.2%) with
  M mis-revision 0/300 and single-point contamination 0/300, two-phase withdrawal
  (S1=S0 100%, far-goal S2-correct unlocks correct executions).
- **dev2 cross-scoring: 0 excluded, 0 protocol violations, metric diff 0.000e+00** —
  dev2's UNMODIFIED `scoring.audit` reproduces dev1 metrics exactly on the unified axis
  (Q5 had 45 exclusions + 884 off-axis violations; axis unification eliminated them).
- **Failed (abandon triggered)**: the OOD-gated engine does not pay for itself. At
  crc_alpha_0.05: loss 0.7187 vs no-gate 0.7160, paired delta_u -0.0027 [-0.0053, -0.0007];
  at cov_0.50: wrong-exec identical (0.0733), delta_u -0.0060 [-0.0100, -0.0027]. Both
  confidence intervals exclude zero in the NEGATIVE direction (dev2-verified). Per the
  preregistered abandon condition, phase-1 decision-gating iteration is stopped.
- Not executed: two-origin formal view (payload knowledge phase predated the view code).

## Verdict

Phase-one **final closure completed** (10 verified self-interrogation capabilities locked as
the Jan-3 22:00 demo); phase-two autonomous exploration **stays deferred** until its
preregistration draft (`protocol/stage2_prereg_draft.md`) is approved and the two-origin
view reaches the formal chain. One-shot seeds consumed and archived; no re-runs, no tuning
on revealed data.

## Not included here

Formal/dev seeds, truth, sealed rows, private reports, local paths, venvs. Unsigned commit
(repository has no GPG secret key; consistent with prior commits).
