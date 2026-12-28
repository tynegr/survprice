# Contributing to SurvPrice

Use Python 3.11 or later and uv. Set up a checkout with these commands.

```sh
uv sync --locked --group docs
uv run pre-commit install
```

## Local checks

```sh
uv run pre-commit run --all-files
uv run ty check
uv run pytest --cov
uv run --group docs mkdocs build --strict
uv build
uv run --isolated --no-project --with dist/*.whl python -I -m doctest README.md docs/agents.md
```

## Changes

Use English for code, NumPy-style docstrings, documentation, commit messages,
and pull requests. Start a branch such as `feat/exponential-distribution`
or `docs/agent-guide`. Use Conventional Commits and keep each pull request
focused on one change. Include tests, documentation, and verification results.
Wait for green checks and maintainer approval before a squash merge.

For numerical changes, specify the formula, units, parameter domain, and edge
cases. Test a known answer, independent references, and mathematical invariants.
Target full branch and statement coverage of the mathematical core and at
least 95% across the package. Keep data synthetic and examples reproducible.
