# Validation and gates

Validation separates three jobs that are often conflated: **promotion** decides whether
a candidate may sample the next pass, **stopping** decides whether the campaign may end,
and **diagnostics** report physical quality without gating anything. Different systems
change thresholds in the config, not workflow code.

This page first states what the packaged v0.1.0 code does, then the stricter protocol
used for the thesis results.

## What v0.1.0 implements

### Per-pass checks

After training, every candidate is scored on held-out frames and run in a short MD
trajectory driven by its own forces. The stability check fails when any two atoms come
closer than `validate.stability_min_any_ang` (default 0.5 Å). For systems containing O
and H it also fails when the closest O-O or O-H approach drops below
`validate.stability_min_oo_ang` (default 2.0 Å) or `validate.stability_min_oh_ang`
(default 0.7 Å).

### Sampler promotion gate

`loop.promote_min_force_pct` controls which model samples the next pass. It is **off by
default** (`0`), in which case the previous pass's model always samples. When set, a
trained model may sample only if

1. its spot-check force score is at least `loop.promote_min_force_pct`;
2. its density probe lies inside `loop.promote_density_window_gcc`;
3. its stability MD passed;
4. it caused no density-clamp aborts in a pass it already sampled.

The newest model meeting all four is used; if none does, the foundation model keeps
sampling. An undertrained model must not explore unsupervised.

### Stop rules

`cp2k_forge.manifest.Manifest.check_convergence` stops a campaign on either of two rules:

- **Plateau** (`converged`): held-out force RMSE below `loop.force_rmse_tol_mev_ang`
  and density moving less than `loop.density_tol_gcc` between passes, plus any optional
  score thresholds that are set (`force_score_converged_pct`, `rdf_converged_pct`,
  `vdos_converged_pct`, `density_anchor_gcc`), holding for `loop.consecutive_passes`
  adjacent pass pairs.
- **Diminishing returns** (`stopped`): a pass improves force RMSE by less than the
  fraction `loop.min_rel_improvement_force` (fixed-test RMSE when available). This is
  recorded as a stop, not as convergence.

`loop.max_passes` and `loop.max_wall_hours` bound the budget.

(thesis-protocol)=
## Opt-in validation and stopping

For a **new campaign**, keep the system-specific settings from your configuration and
add these fields. The reference path is relative to the configuration file:

```yaml
loop:
  protocol: thesis
  plateau_mev_ang: 2.0
  bootstrap_replicates: 10000
  bootstrap_seed: 20260802
  bootstrap_consecutive_passes: 2
validate:
  enabled: true
  fixed_test_xyz: ../reference/frozen_dft_test.xyz
  testset_mode: fixed
  dimer_oh_floor_ev: -1.2
  spotcheck_md_steps: 20000
```

The reference file must already contain independent CP2K-labelled frames at the
training DFT level, with the configured energy and force keys. It is not supplied
by the mock example. The fluoride O–H floor is −0.85 eV. These floors apply to the
thesis aqueous systems; this protocol requires H and O and does not silently invent
a short-range screen for other chemistry.

Promotion requires sufficient successful labels (`subsample.min_frames`), a finite
frozen-set force RMSE lower than the incumbent accepted model, a passing dimer
screen and stable own-model MD. The first candidate has no incumbent force threshold
but must pass all other checks. A failed candidate never replaces the incumbent.

The dimer scan evaluates O–H and O–O curves in a 20 Å periodic box. Energies are
relative to the same pair at 3 Å. The O–H value at 2 Å must be at least the configured
floor. The new release implements this as a hard promotion check, as requested by
the thesis specification; historical triage decisions are described separately below.

The bootstrap resamples **frames**, pairing identical indices for both models.
RMSE pools summed squared force errors over force components, not averages of
per-frame RMSEs. The upper endpoint of the central 68% percentile interval (84th
percentile) must be strictly below 2.0 meV/Å for two consecutive adjacent comparisons.
The default is 10,000 resamples with seed 20260802. Regression alone cannot certify
a campaign: the final candidate must also be eligible for promotion and improve on
the incumbent. Both members of each comparison must pass the required quality checks.

Underfilled passes remain in immediate-predecessor comparisons but cannot be promoted
or be the final accepted candidate. Missing frames, changed labels, non-finite errors,
failed MD or failed dimer checks cannot certify convergence. Budget exhaustion remains
a stop, not convergence. Legacy density/score and relative-improvement stop rules do
not override the thesis rule; RDF, VDOS and density remain diagnostics.

The manifest records scientific settings and ordered reference-label fingerprints
before the first pass. Changing them requires a new workdir; the pass and wall-time
budgets may be extended. Training/test overlap is rejected. Validation is a persisted
stage, so restarting after a validation interruption reuses the trained model.
The manifest stores the accepted model separately as `accepted_model_path`, plus
per-frame statistics, gate outcomes and each paired-bootstrap result.

Default stability dynamics run through ASE, checked at every recorded step including
the initial trajectory segment; this is not a claim of reproducing the historical
CP2K trajectory bit for bit. A 10 ps screen still cannot establish long-time stability.

## Protocol used in the thesis campaigns

The thesis describes promotion, dimer screening and paired-bootstrap stopping. The
archived implementation also contains a different live plateau rule and a separate
frozen-set bootstrap audit. Some archived scripts treat the dimer scan as triage,
with out-of-band MD decisions. The new opt-in protocol follows the thesis
specification and does not rewrite those historical outcomes.

The reference audit uses B = 10,000 and seed 20260802. Water's final reported gains
are 1.42 and 0.72 meV/Å (upper edges 1.52 and 0.78); fluoride's upper edges are
1.86 and 1.51 meV/Å. See [Research audit](../about/research-audit.md) for provenance.

Force error is an entry condition, not the deployment criterion, because **unstable
dynamics can hide behind a good aggregate force score**. In matched water retrains,
models below 40 labels score 92-93% on forces yet collapse into unphysical contact in
their own MD, and a warm-started ablation arm fitted held-out forces *best* while
collapsing ([the stability figure](../case-studies/water.md#the-stability-gate)).

:::{admonition} Pass validity
:class: note

`subsample.min_frames` is a validity floor: a pass that labels fewer frames is never
deployed and never plotted, but it still enters the pass-to-pass improvement sequence
the thesis rule tracks. The rule does not require the curve to be flat; it stops when
the certified improvement is smaller than the pre-set band.
:::

## Diagnostics: the scorecard

After each pass, `validate.validate_model` writes `scorecard.md` into the pass
directory: held-out force RMSE (fixed and incremental test sets), DFT spot-checks on the
model's own dynamics, RDF and VDOS scores, a density probe, stability minima, and
experimental anchors (reported, never gated unless a loop threshold is set; classical nuclei at a given functional
should not reproduce experiment exactly).

Scores follow the Schran-style conventions, where the reference RMS force sets the
scale:

```text
force score     S_F = (1 − F_RMSE / F_RMS,ref) × 100 %
overlap score   S_O = (1 − Σ|y_ref − y_test| / Σ(y_ref + y_test)) × 100 %   (RDF / VDOS)
```

RDF and VDOS comparisons are **diagnostics after deployment, not gates**: they need a
reference trajectory or spectrum (`validate.rdf_ref_xyz`, `validate.vdos_ref_npy`) and
are skipped with a note when none is configured.

## Why the frozen ruler matters

Per-pass spot-check frames change every pass, so cross-pass and cross-arm comparisons
need a **constant yardstick**: a frozen, DFT-labelled test set
(`validate.fixed_test_xyz`), ideally registered before pass 1. The incremental mode
(`testset_mode: incremental`) grows the ruler each pass from a dedicated,
never-trained-on pool and reports the accumulated-set score alongside the
newest-increment score (the unbiased-on-new-data check). The water case study's
second-ruler audit shows why this is worth the discipline: re-scoring every deployed
model on an independently fixed ambient ruler re-fires the same convergence
verdict.
