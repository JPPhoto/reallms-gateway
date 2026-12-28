# Contributing

reallms-gateway is an OpenAI-compatible gateway that routes requests to the
backends you configure. It deliberately stays narrow and does not manage model
lifetimes, cache responses, or balance load. Contributions that keep that
focus are welcome.

## Ways to contribute

- Report bugs and reproducible problems through the issue tracker.
- Fix bugs and add features through a pull request.
- Improve documentation, error messages, and test coverage.

Open an issue before starting anything large, such as a new dependency, a new
configuration knob, or a behavior change. Small, self-contained fixes can go
straight to a pull request.

## Development setup

Fork the repository on GitHub and clone your fork, then set up a Python 3.12
environment. The README carries the full configuration reference; the short
version is:

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
```

If you use uv instead: `uv venv --python 3.12 .venv`, then
`uv pip install --python .venv/bin/python -e ".[dev]"`.

## Running the checks

CI runs these gates on every push and pull request, so run them locally before
you open a pull request:

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy
npx --yes jscpd@5.4.3 src tests --min-tokens 50 --exit-code
```

With the virtual environment activated, the Makefile wraps these checks as
`make test`, `make lint`, `make format-check`, `make typecheck`, and
`make jscpd` (or all of them as `make check`), and adds `make coverage` for a
coverage report. The first command is the test suite; the last is the
copy-paste gate, which fails on duplicated code. Every tracked text file must also end with a trailing newline;
the CI gate rejects files that do not.

The suite never contacts a real backend. Write tests against fakes or loopback
sockets, the way the existing tests do.

## Conventions

- Source lives in `src/reallms_gateway/`; tests and test fakes live in
  `tests/`, never in `src/`.
- Runtime dependencies are deliberately minimal (FastAPI, Uvicorn, and HTTPX).
  Propose a new dependency in an issue before you add one.
- Behavioral changes are expected to come with tests.
- The public face stays the two OpenAI endpoints; the gateway never exposes
  backend management routes.
- Secrets are read from files only, never logged, and never moved between the
  client-facing and destination credential surfaces.

## Submitting a change

1. Create a branch from `main` for your change.
2. Make the change, add or update tests, and run the checks above.
3. Open a pull request against `main` describing what changed and why.

A maintainer reviews the change and the CI results, then merges it when it is
ready. Merged commits stay in the project's public history.

## License

By contributing, you agree that your contributions are licensed under the
project's MIT license.
