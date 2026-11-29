# Contributing

Install a development environment with `python -m pip install -e '.[dev,docs]'`.
Run `pytest -q`, `black --check src tests showcase docs/conf.py`,
`python -m build`, and `sphinx-build -M dirhtml docs docs/_build -W --keep-going`.
Training integration checks additionally require `.[train]`.

Please include a small reproducer for bugs, the package and dependency versions,
the configuration, and the relevant error output. Keep private paths and credentials
out of reports. Scientific changes need their units, reference data and validation
criteria stated explicitly. Add regression tests for changed numerical or restart behavior.

Explanations belong in docstrings and documentation rather than code comments.
Preserve executable directives and license notices. See the [research audit](docs/about/research-audit.md) for provenance. Historical thesis data and figures remain unchanged.

The docs deploy through the manually dispatched `docs-deploy` workflow. A local
build or a code push does not publish the website.
