# Research audit and release provenance

The scientific authority is Dhruv Sharma's final submitted MPhil thesis,
*Machine-Learned Interatomic Potentials in CP2K with GPU Acceleration, MACE Integration
and CP2K-FORGE for Domain-Specific Models* (Cambridge, 2026).
The submitted PDF has SHA-256

```text
c85d39b363bba54428ab4516833a0e128a37992bbfc521c71c0d7af109945e04
```

The local source archive contains `report_2/Chapter3/chapter3.tex` (workflow),
`Chapter4/chapter4.tex` (results) and `Appendix1/appendix1.tex` (settings and audit).
The submitted data package v1.1 contains the frozen research pipeline, raw campaign
records and figure inputs. Those external folders are research evidence, not runtime
dependencies of this repository. The bundled [asset manifest](../assets/README.md)
identifies the included subset; the full thesis and model archive are not redistributed
in this package.

## What the evidence supports

| Claim | Evidence and boundary |
| --- | --- |
| Water: 89 labels; force RMSE 53.3 versus 64.6 meV/Å | Shared 55-frame committee comparison, hybrid revPBE0-D3; not the 50-frame convergence ruler |
| Water: final convergence RMSE 51.8 meV/Å | Frozen 50-frame ambient test set; do not substitute it into the committee comparison |
| Fluoride: 64 labels; 57.7 versus 69.4 meV/Å | Shared 37-frame comparison, hybrid revPBE0-D3 |
| Reduced training-label counts | 814 and 299 committee training structures; label count is not total compute cost or a universal speedup |
| Density maximum | Bundled `tmd.json` remains UNRESOLVED; no precise TMD is established |
| No foundation labels or inherited foundation weights in scratch runs | Does not remove sampling bias, finite-data error, model error or DFT approximation error |

## Thesis specification versus archived execution

The archived `backfill_convergence.py` computes paired frame-bootstrap intervals,
using 10,000 draws and seed 20260802. The historical live loop has additional
noise-based plateau logic. Audit scripts also call the dimer scan triage, while the
thesis describes a promotion screen and records per-system floors. These are material
differences: the thesis prose, a historical audit and a packaged executable are not
interchangeable evidence.

The new `loop.protocol: thesis` explicitly implements the stated promotion checks
and a live paired-bootstrap rule. It requires successful checks and an eligible final
candidate. Legacy behavior remains the default for compatibility. This implementation
has its own regression tests; it has not regenerated the historical water or fluoride
campaigns. The default package uses ASE dynamics; historical validation used CP2K.

The bundled CSVs and other JSON records match the submitted archive byte for byte.
The density and fluoride convergence JSON records differ only in normalised machine
paths, including paths inside per-pass records; their numerical content is unchanged.
Historical figures and raw data are kept unchanged by this update. Descriptions of historical sampler
switches, label counts and model choices remain descriptions of those runs, not promises
about the outcome of a fresh campaign.

## Verification boundaries

Unit tests cover conversions and rendered inputs, stability, paired bootstrap,
reference identities, promotion and restart behavior. A strict documentation build
checks internal references. Neither proves predictive accuracy on a new system.
Real campaigns need independent reference data and appropriate long-time validation.
External backend capabilities and performance should be checked against the particular
CP2K build used; archived timings are measurements of the documented hardware and versions.

## Upstream status checked on 25 November 2026

The CPU optimisation [PR #5295](https://github.com/cp2k/cp2k/pull/5295) is merged.
The Symmetrix [PR #5739](https://github.com/cp2k/cp2k/pull/5739) is open and now
proposes `BACKEND SYMMETRIX` within `&MACE`. Forge's optional research-backend
adapter targets the older separate `&SYMMETRIX` interface. It therefore requires
the compatible research build; this release does not claim compatibility with the
new PR interface. Ordinary DFT labelling does not require either MACE backend.
