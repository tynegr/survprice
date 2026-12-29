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
MPLBACKEND=Agg uv run pytest --cov
uv run --group docs mkdocs build --strict
uv run python scripts/check_docs.py
uv build
uv run --isolated --no-project --with "dist/survprice-$(uv version --short)-py3-none-any.whl" \
    python -I scripts/check_examples.py
MPLBACKEND=Agg uv run --isolated --no-project \
    --with "dist/survprice-$(uv version --short)-py3-none-any.whl[plot]" \
    python -I scripts/check_examples.py --plot
```

## Documentation and package description

Edit `PYPI.md` for the package description and the start of the docs homepage.
Keep this introduction self-contained so it also renders on PyPI. The longer
repository README links to the source files. The agent page includes
`src/survprice/agents.md` from the package.

Set a unique `title` and `description` in the front matter of each guide
and add it to `nav` in `mkdocs.yml`. MkDocs builds `llms.txt` and
`llms-full.txt` from those pages in navigation order.

The Documentation workflow publishes [the site](https://tynegr.github.io/survprice/)
after each push to `main`. It reads `SURVPRICE_SITE_URL` from GitHub Pages,
checks the generated site and deploys only the contents of `site/` to the
`github-pages` environment. To retry, run the workflow manually on `main`.
Pull requests that change the workflow build the artifact without deploying.

Local builds use `http://127.0.0.1:8000/`. The sitemap, canonical links
and text exports share the configured URL. Test a URL prefix locally with
a reserved example domain.

```sh
export SURVPRICE_SITE_URL=https://example.org/survprice/
uv run --group docs mkdocs build --strict
uv run python scripts/check_docs.py
```

## Notebook examples

Write each example as a standalone `python` fence with its own imports and
data. Put the expected result of its last expression in a separate `text`
fence immediately below. Use plain text for strings and Python's
`pprint.pformat(value, sort_dicts=False)` for other values.
For a graphical example, include an
assertion about the figure in the Python block. Outside `docs/plotting.md`,
start plotting cells with `# Requires survprice[plot]`.

The checks above run each block in a fresh namespace against the installed
wheel, including its offline agent guide. Pytest still runs Python docstring
examples with doctest.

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

## Release from main

After review, use the Release workflow on `main` with the exact version in
`pyproject.toml`. A pull request that changes the workflow runs its build
and example checks only. The manual release runs the test matrix and checks
the requested version before the publish job can upload the artifacts.

Configure a pending PyPI Trusted Publisher for project `survprice`, GitHub
owner `tynegr`, repository `survprice`, workflow `release.yml`, and GitHub
environment `pypi`. Restrict releases to the approved branch and maintainer.
Review the wheel and source archive before publishing. Both become public
on PyPI even when the repository is private.
