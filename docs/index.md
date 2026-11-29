---
hide-toc: true
---

```{toctree}
:hidden:
:caption: Getting started

getting-started/installation
getting-started/quickstart
getting-started/your-system
getting-started/cp2k-dependency
```

```{toctree}
:hidden:
:caption: User guide

guide/how-it-works
guide/configuration
guide/hybrid-dft
guide/campaigns-hpc
guide/validation
guide/showcase-density
guide/troubleshooting
```

```{toctree}
:hidden:
:caption: Results

case-studies/index
case-studies/water
case-studies/fluoride
case-studies/cost
```

```{toctree}
:hidden:
:caption: Reference

reference/cli
reference/api
reference/templates
```

```{toctree}
:hidden:
:caption: About

about/method
about/provenance
about/research-audit
GitHub <https://github.com/DhruvSkyy/cp2k-forge>
```

# CP2K-FORGE

<div class="hero">
<p class="project-meta">Dhruv Sharma · MPhil research, Cambridge · Open-source scientific software</p>
<p class="lede">A compact potential for the system you actually want to simulate.</p>
<p class="hero-sub">A foundation model proposes structures. CP2K supplies the DFT labels. Forge trains a small MACE potential and checks how it behaves on its own.</p>
<nav class="hero-actions" aria-label="Start here">
<a class="primary" href="getting-started/quickstart/">Try Forge</a>
<a href="case-studies/">Read the results</a>
<a href="https://github.com/DhruvSkyy/cp2k-forge">Explore the code</a>
</nav>
</div>

## From candidate structures to a validated potential

1. **Sample and select.** Explore with a foundation model and select diverse, decorrelated configurations.
2. **Label and train.** Compute energies and forces with CP2K DFT and train a compact MACE from scratch.
3. **Validate and repeat.** Check held-out forces, short-range dimer behavior, and stability in dynamics driven by the candidate. Repeat until convergence or the label budget is reached.

The sampler determines which structures enter the candidate pool. The DFT calculation
supplies the training targets. See the [workflow](guide/how-it-works.md) and
[validation criteria](guide/validation.md) for the protocol in dissertation Chapter 8.

## What the experiments showed

The dissertation compares models trained at hybrid revPBE0-D3 with published committee
potentials at the same level of theory. See [bulk water](case-studies/water.md)
and [fluoride in water](case-studies/fluoride.md) for dissertation §§9.3.1–9.3.2,
reference data, and the limits of each comparison.

<div class="table-scroll">
<table class="academic-results">
  <thead><tr><th>Measure</th><th>CP2K-FORGE</th><th>Committee</th></tr></thead>
  <tbody>
    <tr class="table-section"><th colspan="3">Bulk water</th></tr>
    <tr><td>Training labels</td><td>89</td><td>814</td></tr>
    <tr><td>Force RMSE, 55 shared frames</td><td>53.3 meV/Å</td><td>64.6 meV/Å</td></tr>
    <tr><td>RDF overlap with 298 K experiment</td><td>95.6%</td><td>95.6%</td></tr>
    <tr class="table-section"><th colspan="3">Fluoride in water</th></tr>
    <tr><td>Training labels</td><td>64</td><td>299</td></tr>
    <tr><td>Force RMSE, 37 shared frames</td><td>57.7 meV/Å</td><td>69.4 meV/Å</td></tr>
    <tr><td>RDF / VDOS overlap with AIMD</td><td>97.2 / 98.7%</td><td>97.7 / 97.7%<sup>*</sup></td></tr>
  </tbody>
</table>
</div>
<p class="table-caption">Each force comparison uses shared frames. Label counts describe training set size. The separate 50-frame water convergence set gives 51.8 meV/Å. <sup>*</sup>Committee 11 ps run, length-matched to this work's 10 ps run.</p>

Force error alone did not pick good models. Early water models fitted forces well and
then collapsed in their own MD:

```{figure} assets/figures/fig_water_stability.png
:alt: Minimum oxygen-oxygen distance in a 10 ps own-MD screen for water models trained on 10 to 89 labels; models below 40 labels collapse below 1 angstrom, later models stay near 2.5 angstrom

Closest O-O approach in a 10 ps MD run driven by each water model. Models trained on
fewer than 40 labels collapse despite good force scores.
```

The thesis protocol requires a stability run before promotion. The evidence covers
two aqueous systems. The [density showcase](guide/showcase-density.md) documents
why the temperature of maximum density remains unresolved.


## Try it on your own system

The package takes one YAML configuration and a seed structure. Sampling, selection,
DFT labelling, training and validation are recorded in a resumable manifest.
CP2K supplies the DFT calculations; the portable package uses ASE for default MD.
Optional CP2K model backends need a compatible separate build.

```bash
git clone https://github.com/DhruvSkyy/cp2k-forge.git
cd cp2k-forge
python -m pip install -e ".[train]"
cp2k-forge --config configs/smoke.yaml
```

The smoke example uses mock labels and a small training run. It checks the plumbing,
not the science, and may download a foundation model on first use.
For real work, start with [your own system](getting-started/your-system.md) and
[CP2K installation](getting-started/cp2k-dependency.md).

The opt-in [thesis protocol](guide/validation.md#thesis-protocol) adds explicit
promotion gates and live paired-bootstrap stopping. Existing configurations retain
the legacy rule. The archived results above came from the research workflow;
[the provenance notes](about/research-audit.md) explain the differences.

## Research context

Forge grew out of work on CP2K’s native HDNNP evaluator, GPU acceleration, and
MACE integration through metatomic and Symmetrix. The [provenance page](about/provenance.md)
covers those contributions and how to cite the dissertation.

## Report an issue

If you try Forge, I would like to hear where it works and where it breaks. A small
reproducer, a configuration and a description of the system are particularly useful.
Please [open an issue](https://github.com/DhruvSkyy/cp2k-forge/issues) so the failure
can be investigated and turned into a regression test.

The research was supervised by Christoph Schran and Peter Cooke. Forge builds on
CP2K, MACE, ASE and the published aqueous reference datasets; attribution and the
thesis citation are in [Provenance and citation](about/provenance.md).

Code is MIT licensed; the bundled research figures and data are CC BY 4.0.
