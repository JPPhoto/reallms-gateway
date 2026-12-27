# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.3.0] - 2026-12-27

### Changed

- HTTPX 0.28 or newer is required for strict JSON request encoding.
- Destinations at the same normalized origin must share one key-file
  path or all omit it. Startup, reload and import check this rule.

### Fixed

- Chat failover uses each destination's model ID. Round-robin retains
  demoted destinations for connection failures.
- A disconnect during streaming now releases the destination response
  and client. A failed JSON rewrite produces a gateway error.
- Reload rejects listener changes and applies updated request limits to
  subsequent requests. Disabled INFO logging skips the live candidate view.
- Successful chat requests survive overlapping probe failures, including
  when both actions have the same timestamp.
- Invalid destination URLs and parser limits produce configuration errors.
  A closed output pipe no longer changes a successful import's exit status.

## [1.2.0] - 2026-12-26

### Added

- Lint and type gates: `ruff check`, `ruff format --check`, and `mypy`
  run in CI at pinned versions; `ruff` is also available as an optional
  pre-commit hook. The `dev` extras now include `ruff` and `mypy`.

### Changed

- The gateway's internal implementation was rewritten in a
  behavior-preserving pass; the configuration surface, CLI flags, HTTP
  endpoints, and wire behavior are unchanged.

## [1.1.2] - 2026-12-24

### Added

- README platform-support note: native macOS validated - startup, model
  listing, chat against a local synthetic backend, and live SIGHUP reload
  tested on macOS 27.2 arm64 with Python 3.12.16.
- `Operating System :: MacOS :: MacOS X` package classifier, matching
  the documented platform support.
- macOS CI coverage: the test workflow runs on a macOS runner alongside
  Linux and Windows.
- Optional pre-commit hooks for the newline and duplication gates
  (`pre-commit install`, then `pre-commit run --all-files`).
- Pull-request form check: a CI workflow validates pull-request bodies
  against the repository template.

### Fixed

- A config file that is not valid UTF-8 now reports a clean
  `configuration error:` message and exits 2, instead of a raw
  traceback and exit 1.

## [1.1.1] - 2026-12-23

### Added

- `Operating System :: Microsoft :: Windows` package classifier, matching
  the documented platform support.
- Windows CI coverage: the test workflow runs on a Windows runner alongside
  Linux.

### Fixed

- Startup on platforms without SIGHUP (e.g. native Windows). The gateway now
  starts with a warning that live reload is unavailable; restart it to apply
  configuration changes.

## [1.1.0] - 2026-12-23

### Added

- `[gateway].log_level` knob (default `INFO`): logging verbosity for the
  root and uvicorn loggers, matched case-insensitively and normalized to
  uppercase. Applied at serve time and re-applied on a committed SIGHUP
  reload (an aborted reload leaves the level untouched). The gateway also
  logs the per-model candidate table with current registry health whenever
  a probe emits an availability change; the table also logs on every
  committed reload - the complete candidate map once, health as of the
  swap.

### Changed

- The per-request destination request/response log lines moved from INFO
  to DEBUG, so default output is quieter.
- The uvicorn access log and the httpx request traces now emit only at the
  DEBUG knob, so a default (`INFO`) deployment no longer prints per-request
  access lines (previously the access log printed at INFO).
- Docker deployment: `config.toml` and the key files it references now live
  in a `config/` directory and are mounted as a directory. A single-file
  mount pins the host file's inode, so host edits and the SIGHUP reloads
  that read them were invisible to a running container; the directory
  mount resolves files by name at access time. Migration step: README
  "Build and run".

## [1.0.2] - 2026-12-22

### Added

- "Try it" quick-start section in the README, paired with a failover demo GIF.
- GitHub issue and pull-request templates; pull requests can auto-close
  issues via the Closes / Fixes / Resolves keywords.
- Platform-support note (a plain Python 3.12+ service; SIGHUP live reload is
  Unix-only).
- CHANGELOG.md.

### Changed

- Package classifier: `Operating System :: OS Independent` ->
  `Operating System :: POSIX :: Linux` to match the tested platform surface.

## [1.0.1] - 2026-12-22

### Added

- `CONTRIBUTING.md`: the fork-and-pull-request flow, dev setup, the checks CI
  runs, and the expectation that behavioral changes ship with tests.

## [1.0.0] - 2026-12-22

### Added

- Initial public release. An OpenAI-compatible gateway in front of multiple
  LLM backends:
  - `POST /v1/chat/completions` (streaming and non-streaming) and
    `GET /v1/models`.
  - Model groups: destination model IDs are matched against glob/regex
    patterns and presented under a group name; unmapped IDs pass through.
  - Policy-based selection (`precedence`, `largest-context`, `round-robin`)
    with per-model overrides, plus connect-level failover across candidates.
  - Two-speed advisory probing (heartbeat + request-driven top-up).
  - Credential surface: an optional global upstream key plus per-model
    override keys, read from files only.
  - Live config reload on SIGHUP (fail-safe: a malformed config keeps the old
    state).
  - `--merge-opencode-config` bake tool: folds an opencode provider set into
    the config as first-class destinations and exits.
  - Docker deployment (Dockerfile + docker-compose).
  - Sanitized startup policy disclosure.
