# Contributing

Issues and pull requests are welcome.

## Before you start

- This is a direct port of [`marton78/pffft`](https://github.com/marton78/pffft). Code taken or adapted from upstream must keep its authors in the file header. Do not bring in code under GPL, LGPL or AGPL.
- Contributions are accepted under the repository's [BSD 3-Clause license](LICENSE).
- External contributors also sign the [Contributor License Agreement](CLA.md) once: the CLA check asks on your first pull request, and you answer with the comment it shows.
- Build, test and style rules are in [AGENTS.md](AGENTS.md); the design is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Pull requests

1. Branch from `main`.
2. Add a test that fails without your change.
3. Run the checks that [AGENTS.md](AGENTS.md#which-check-a-change-needs) asks for your kind of change.
4. Add a line to [CHANGELOG.md](CHANGELOG.md) if a user can see the difference.
5. In the description, say what you ran, on which CPU and compiler, and what you did not check.

For a speed claim, include both sides measured on the same machine, with the A/A drift.

Runs on `main` commit new benchmark tables. A branch that changes `scripts/sync_bench_docs.py` or adds a report under `docs/benchmarks/` can therefore fall behind: rebase it on `main` and run `python3 scripts/sync_bench_docs.py` again before merging.
