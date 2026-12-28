# Working on SurvPrice

Use [CONTRIBUTING.md](CONTRIBUTING.md) for setup, checks, and pull requests.
For an agent using the package, start with [the usage guide](src/survprice/agents.md).

- Keep mathematical code independent of tables and plotting. Write down the
  domain, parameter constraints, and derivation before implementing a model.
  Test analytical results against independent references and invariants.
- Keep examples executable without a notebook, network, or external dataset.
  Check the example against an installed wheel whenever its behavior changes.
- You may create feature branches, run checks, commit, push those branches,
  and open pull requests for agreed work.
- Get the maintainer's agreement before changing the public API, mathematical
  method, runtime dependencies, or scope. Get explicit approval before merging,
  publishing a release, or changing repository visibility.
