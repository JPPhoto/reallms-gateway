# reallms-gateway

A Python OpenAI-compatible gateway in front of multiple LLM backends. Endpoints
are declared destinations (llama.cpp routers, bare OpenAI-compatible servers);
opencode provider sets can be BAKED into the config file as first-class
destinations with a one-shot tool that exits without serving. Destinations map
into presented model groups; policy-based selection and connection-level
failover decide which backend serves each request. Configurations reload live
on SIGHUP. The gateway routes; it never manages model lifetimes - backends and
users own loading, unloading, and snapshots.

![Failover demo: the gateway skips a down backend and serves the request from a live one](docs/assets/failover-demo.gif)

```text
OpenAI-compatible client (e.g. OpenCode)
       |
       v
reallms-gateway :8083          (this repo)
       |
       +-- destination A: llama.cpp model router :8080
       +-- destination B: bare OpenAI-compatible server
       +-- opencode providers (baked in as destinations)
```

## Try it

See the gateway answer in under a minute. You do not need a real backend for
this first look: the gateway lists the models you seed in the config.

1. **Install** (Python 3.12+):

   ```bash
   git clone https://github.com/JPPhoto/reallms-gateway.git
   cd reallms-gateway
   uv venv --python 3.12 .venv
   uv pip install --python .venv/bin/python .
   ```

2. **Create `config.toml`** with one destination:

   ```toml
   [gateway]
   port = 8083

   [gateway.destinations."demo"]
   base_url = "http://127.0.0.1:8080"
   models = ["demo-model"]
   ```

3. **Start it**, then in another terminal ask for the model list:

   ```bash
   .venv/bin/reallms-gateway --config config.toml
   ```

   ```bash
   curl -s http://127.0.0.1:8083/v1/models
   ```

   You should see a list containing `demo-model`:

   ```json
   {"object": "list", "data": [{"id": "demo-model", "object": "model",
     "created": 0, "owned_by": "reallms-gateway"}]}
   ```

That is the whole gateway face. To actually generate, point `base_url` at a
real OpenAI-compatible backend (a llama.cpp router, any inference server) and
send `POST /v1/chat/completions`. Add `[gateway.model_groups]` to present
friendly names instead of the backend's raw model IDs.

## What it does

- Accepts OpenAI-compatible chat requests (`POST /v1/chat/completions`,
  streaming and non-streaming) plus `GET /v1/models`.
- Presents mapped model groups: destination model IDs are matched against
  `[gateway.model_groups]` patterns (glob by default, `regex:` prefix for raw
  regex) and presented under the group name; unmapped IDs pass through under
  their own name.
- Selects among candidates per presented model with a policy: `precedence`
  (health, priority, then declaration order), `largest-context` (context-hint sort), or
  `round-robin` (rotation within the non-demoted subset; state per
  model-group / override name - pass-through IDs without an override share
  ONE global rotation instance). Global default plus per-presented-model
  overrides.
- Tries the next candidate only on a connection error or connect timeout.
  Each attempt uses that destination's own model ID. Once a destination
  accepts the connection, the gateway never replays the request.
- Probes every destination on a heartbeat and refreshes stale candidates
  for requested models in the background. Probes are advisory by default.
  With `degradation_policy = "error"`, chat returns 503 immediately when
  every candidate for the model is marked down.
- Enforces the credential surface: an optional global upstream key plus
  optional per-model override keys, constant-time compare, secrets from files
  only.
- Reloads live on SIGHUP: the config file is re-read and the new
  state is swapped in atomically; a malformed config keeps the old state
  (fail-safe).
- Bakes opencode provider sets into the config file:
  `--merge-opencode-config` is a one-shot tool (append destination blocks,
  print a summary, exit) - the server never starts in bake mode.
- Prints a sanitized startup policy disclosure (presented models, candidate
  order, policies, credential surface - never keys, URLs of secrets, or
  prompts).

## What it is not

- Not a model-lifetime manager: it never loads, unloads, saves, restores, or
  erases anything on a backend. Chat assumes the destination already has the
  model loaded; a backend without it surfaces the backend's own error.
- Not a conversation database, response cache, or snapshot manager.
- Not multi-worker, not load-balancing, not a dashboard.
- It never exposes or forwards backend management routes; the face is exactly
  the two OpenAI endpoints above.

## Requirements

- Python 3.12+; create a virtualenv (`uv venv --python 3.12 .venv`
  recommended).
- Destinations are plain OpenAI-compatible servers (a llama.cpp router, any
  other inference server, or a provider baked in from an opencode config).
  No special build flags or slot-save paths are required of them.

### Platform support

The gateway is a plain Python 3.12+ service built on FastAPI, Uvicorn, and
HTTPX. Live config reload uses SIGHUP, a Unix signal with no Windows equivalent.
If SIGHUP or signal-handler registration is unavailable, the gateway logs a
warning and serves normally; restart it to apply configuration changes. Native
Windows (Python 3.12) is supported: startup, model listing, and chat against a
local synthetic backend, and restart-to-reload have been tested, and the test
suite additionally runs on a Windows CI runner. Native macOS startup, model
listing, chat against a local synthetic backend, and live SIGHUP reload have
been tested on macOS 27.2 arm64 with Python 3.12.16, and the test suite
additionally runs on a macOS CI runner. The Docker deployment assumes a Linux
container (on Windows/macOS that is Docker Desktop's Linux VM).

## Installation

```bash
git clone https://github.com/JPPhoto/reallms-gateway.git
cd reallms-gateway
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Alternative with plain pip (after creating the venv): `pip install -e ".[dev]"`.

Install is **not required to run the tests** beyond the dev dependencies:
`tests/conftest.py` puts `src/` on `sys.path`, so `.venv/bin/python -m pytest -q`
works on a bare checkout — but pytest and pytest-asyncio (the `[dev]` extras)
must still be installed in the venv. Install **is** required for
`python -m reallms_gateway` (the entry point), unless you run with
`PYTHONPATH=src` instead.

The gateway requires FastAPI 0.115+, Uvicorn 0.30+ and HTTPX 0.28+.
The development extras install pytest, pytest-asyncio, Ruff and mypy.

Or skip the local install entirely and run the gateway in Docker: see
`Docker deployment` below.

## Configuration

Copy `config.example.toml` to `config.toml` and adjust. Relative paths (key
files) resolve against the **config file's** directory, never the CWD. Unknown
sections/options are startup errors (typos must not silently disable safety
knobs); the gateway fails fast (exit 2) on any invalid configuration.

ONE `[gateway]` section carries everything; any other section is a
startup error.

Every knob, per `src/reallms_gateway/config.py` (authoritative):

| Knob | Default | Meaning / validation |
|---|---|---|
| `gateway.host` | `127.0.0.1` | Bind address. The upstream key is OPTIONAL for every bind; an EXPOSED bind (unspecified `0.0.0.0`/`::`, public IP literal, non-loopback hostname) logs a startup WARNING - loopback and private/link-local literals stay silent. Loopback literals: `127.0.0.1`, `::1`, `localhost`. |
| `gateway.port` | `8083` | Bind port, integer 1–65535. |
| `gateway.max_request_mib` | `16` | Request body size limit (> 0), enforced via Content-Length pre-check AND while streaming when the header is absent (413). |
| `gateway.body_read_timeout_seconds` | `30.0` | Bound for reading the client request body (slowloris-dribble defense); expiry is a specific 408. Must be positive. |
| `gateway.connect_timeout_seconds` | `5.0` | Time to establish each connection (> 0). A connect timeout moves the request to the next candidate. |
| `gateway.inference_read_timeout_seconds` | `7200.0` | Read timeout for inference responses (> 0); generous for long generations, per-read for streaming. |
| `gateway.probe_timeout_seconds` | `5.0` | Per-probe timeout (> 0). See `degradation_policy` for how probe outcomes affect chat. |
| `gateway.heartbeat_interval_seconds` | `300.0` | Relaxed heartbeat interval (> 0) over ALL candidates; the first round runs immediately at startup. |
| `gateway.stale_after_seconds` | `60.0` | Request-driven top-up staleness gate (> 0): a chat request top-probes in the background ONLY the candidates serving the requested model whose last probe ATTEMPT is older than this (or never attempted). |
| `gateway.degradation_policy` | `hide` | When all candidates for a model are marked down, `hide` omits the model from `/v1/models` and still attempts chat. With `error`, the model stays listed and chat returns 503 without a connection attempt. |
| `gateway.selection_policy` | `precedence` | `precedence` orders by health, priority and declaration. `largest-context` prefers larger context hints and falls back to precedence without hints. `round-robin` rotates among non-demoted candidates, or all candidates when all are marked down and `hide` applies. Each group or override has its own rotation. Other pass-through IDs share one rotation. Reload and restart reset rotations. |
| `gateway.selection_policy_overrides.<presented>` | none | Strategy override for ONE presented-model name (a `[gateway.model_groups]` key, or a pass-through ID): REPLACES the global `selection_policy` for that name. |
| `gateway.model_groups.<presented>` | none | Presented name -> match pattern (non-empty string). Glob by default: `*` is the wildcard, case-insensitive, anchored (`qwen4*` presents `Qwen4-35B-A3B` as `qwen4`). A `regex:` prefix switches to a raw case-insensitive regex. First matching group wins in declaration order; unmapped destination IDs pass through under their own name. |
| `gateway.destinations.<id>.base_url` | (required) | Destination origin as seen from the gateway: fixed `http(s)://host[:port]`. Path, query, fragment, and embedded credentials are rejected; default ports are stripped. |
| `gateway.destinations.<id>.priority` | none | Integer >= 0; lower sorts earlier. Candidates without a declared priority come after prioritized ones, in declaration order. |
| `gateway.destinations.<id>.models` | none | Seed list of known model IDs (a list of non-empty strings). The presented view and routing work at t=0 from the seed; a successful probe REPLACES the set (probing stays authoritative), a failed probe leaves the seed. The bake writes this key; capability hints (context window, thinking) are NOT persisted by the bake, and a successful probe re-discovers model IDs only - hints never re-enter at runtime. |
| `gateway.destinations.<id>.api_key_file` | none | The first nonblank line supplies an ASCII key sent only to this destination. Destinations sharing a normalized origin must all use the same key-file path or all omit it. This applies during import, startup and reload. |
| `gateway.host_check` | `true` | The unauthenticated-mode Host-header defense: a foreign Host (not a loopback literal, not the connected address) gets a 403 (DNS-rebinding guard). Docker bridge port publishing hides the host address from the container socket, so the connected-address match can never hit - a bridge deployment on a firewall-protected LAN sets `false`. Keyed mode is unaffected (bearer auth stays the defense). |
| `gateway.log_level` | `INFO` | Logging verbosity for the root and uvicorn loggers: `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL`, matched case-insensitively and normalized to uppercase. The per-request families (the uvicorn access log, the httpx request traces) emit ONLY at `DEBUG` and are silenced at `INFO` and above. Applied at serve time and re-applied on a committed SIGHUP reload; an aborted reload leaves the level untouched. |
| `gateway.upstream.api_key_file` | none | Global upstream (client-facing) key file. OPTIONAL for every bind; an exposed bind logs a startup WARNING regardless of the key (the key is the mitigation, not a condition). |
| `gateway.upstream.model_keys.<presented>` | none | Per-model override key file, keyed by presented model name. An override REPLACES the global key for its model (the global key is not valid for that model). The `/v1/models` listing is gated by the global key only; overrides gate chat. |

Secrets come from files only (first nonblank line), never inline, never
`repr`'d, never logged.

### Two-speed probing

The first heartbeat runs immediately at startup. It checks every destination
again every `heartbeat_interval_seconds` (default 300). Chat also schedules
background checks for candidates serving the requested model if their last
probe attempt was more than `stale_after_seconds` ago (default 60), or they
have never been probed. Only one probe per normalized origin runs at a time.

Chat does not wait for a new probe. The `error` policy uses existing probe
results for the all-down decision. A successful chat immediately marks its
destination alive, even if an earlier probe times out later.

### API-key setup

- **Authenticated mode** (`[gateway.upstream].api_key_file` set; optional
  for EVERY bind, loopback or exposed): clients send
  `Authorization: Bearer <key>`.
  A model with a `[gateway.upstream.model_keys]` override requires that
  model's key, not the global one. Constant-time compare; a
  missing/invalid credential gets a 401 with an OpenAI-style error body.
- **No-auth mode** (no global key, any bind): chat is unauthenticated, but a
  **foreign `Host` header is rejected with 403** (DNS-rebinding drive-by
  defense). Accepted: loopback literal hosts (optional port, bracketed
  IPv6) and a Host naming the address the client actually connected to -
  so LAN clients can reach an exposed bind without a key. An exposed bind
  additionally logs a startup WARNING.
- Destination keys and upstream (client-facing) keys are separate surfaces
  and are never conflated or cross-forwarded.

### CLI

- `--config <file>` defaults to `config.toml` in the **launch directory** (a
  relative default). A missing or invalid config file fails fast (exit 2).
- `--merge-opencode-config <file>` (repeatable): BAKE-AND-EXIT. The flag is
  a one-shot config tool: it merges the named opencode json/jsonc files
  (`//` and `/* */` comments, trailing commas) into the `--config` file ON
  DISK, prints a summary, and exits - the server never starts. Files merge
  in launch order; a later file overrides an earlier one per provider/model.
  Per provider:

  - UNMATCHED (no origin match against a declared destination, no name
    collision): a `[gateway.destinations."<id>"]` block is appended with
    `base_url` (the origin) + `models` (the ingested model IDs, deduped
    first-seen) - no priority key (sorts after declared), no key file
    (apiKey is never ingested).
  - ANCHORED (origin matches a declared destination): nothing appended;
    the pair is reported.
  - Name collision with a declared id at a different origin: the gateway
    config wins - the provider is dropped with a warning in the summary.

  Write mechanics: a text append (the original bytes are preserved -
  comments survive), written atomically (temp file in the same directory +
  rename). Nothing to append leaves the file untouched, so re-running a
  bake is a byte-identical no-op. The merged file is validated (parsed +
  schema-checked, exactly like a serve start) BEFORE it replaces anything:
  a refusal leaves the original intact and exits 2 naming the problem.
  The replace is the commit point - once the file is replaced the bake has
  succeeded, and a later reporting failure does not undo it. Concurrency
  limit for ANY writer: a bake or an editor that changes the file between
  the bake's read and its replace is overwritten (last-writer-wins). Every
  write is atomic (no corruption), but the losing writer's changes are
  lost - re-run the lost bake to recover them.

  After a successful bake, serve normally (`--config config.toml` alone):
  the baked destinations are ordinary declared destinations.

  Baked destinations are keyless - they carry no API key file. An endpoint
  that requires a key must instead be declared under
  `[gateway.destinations]` with `api_key_file`. A provider base URL carrying
  a non-standard path (anything but the standard forms - no path, `/v1`,
  and their trailing-slash variants) normalizes to the origin with a
  warning - the request route can change, so declare such endpoints in the
  gateway config.

### Example: full deployment

```toml
# Copy to config.toml and adjust. PLACEHOLDER values only - replace every
# key file path and URL.

[gateway]
host = "127.0.0.1"        # loopback: silent; exposed binds warn at startup (key optional)
port = 8083
max_request_mib = 16
body_read_timeout_seconds = 30
# Timeouts (defaults shown): failover-friendly connect, generous read.
connect_timeout_seconds = 5.0
inference_read_timeout_seconds = 7200.0
# Probe knobs (advisory; defaults shown).
probe_timeout_seconds = 5.0
heartbeat_interval_seconds = 300.0
stale_after_seconds = 60.0
degradation_policy = "hide"
# Precedence orders by health, priority and declaration.
# Alternatives are largest-context and round-robin.
selection_policy = "precedence"

# Per-presented-model strategy override: REPLACES the global default
# for its presented name.
[gateway.selection_policy_overrides]
"qwen4" = "largest-context"

# Presented name -> destination model-ID pattern (glob by default).
[gateway.model_groups]
"qwen4" = "qwen4*"
"lfm3" = "lfm3*"

# Declared destinations. Lower priority sorts earlier; candidates without
# priority come after, in declaration order.
[gateway.destinations."router"]
base_url = "http://your-backend:8080"
priority = 0
# Seed the known model set (the bake writes this key; a successful
# probe replaces it - probing stays authoritative):
models = ["Qwen4-35B-A3B"]
api_key_file = "dest-api-key.txt"

[gateway.destinations."standalone"]
base_url = "http://your-other-backend:8080"
# priority omitted: sorts after prioritized candidates.

# Upstream credential surface (client-facing keys). OPTIONAL for
# every bind; an exposed bind (0.0.0.0/::, public IP literal,
# non-loopback hostname) logs a startup WARNING regardless of the key
# (the key is the mitigation, not a condition).
[gateway.upstream]
api_key_file = "gateway-upstream-key.txt"

# An override REPLACES the global key for its presented model.
[gateway.upstream.model_keys]
"qwen4" = "qwen4-upstream-key.txt"
```

### Consumed by AI SDK (`@ai-sdk/openai-compatible`)

The gateway face is plain OpenAI-compatible (`GET /v1/models`,
`POST /v1/chat/completions`, streaming and non-streaming), so any
`@ai-sdk/openai-compatible` provider points at it directly:

```jsonc
"providers": {
  "gateway": {
    "npm": "@ai-sdk/openai-compatible",
    "name": "multi-backend gateway",
    "options": {
      "baseURL": "http://127.0.0.1:8083/v1",
      "apiKey": "{env:GATEWAY_UPSTREAM_KEY}"   // global upstream key; omit when no [gateway.upstream] api_key_file is set
    }
  }
}
```

- Use the PRESENTED model names from `[gateway.model_groups]` (or
  pass-through IDs for unmapped models) as the model ids.
- `/v1/models` entries may carry the additive capability fields
  `context_window` (integer) and `thinking` (boolean), present only
  when capability hints exist; unknown-field-tolerant clients ignore
  them. Per-call chat responses stay pure OpenAI shape (the `model`
  field is rewritten back to the presented name).
- A model with a `[gateway.upstream.model_keys]` override requires that
  model's key, not the global one. One SDK provider carries one apiKey;
  for mixed global/override deployments, register a second provider
  entry (same baseURL, the override key) for the overridden models.

## Running under WSL2

Notes for a gateway running inside WSL2:

```bash
cd <repo>
.venv/bin/python -m pytest -q                      # tests need no install
.venv/bin/python -m reallms_gateway --config config.toml
# or, after `uv pip install -e ".[dev]"`:
reallms-gateway --config config.toml
# or without install:
PYTHONPATH=src .venv/bin/python -m reallms_gateway --config config.toml
```

Networking notes:

- **Gateway in WSL2 -> destinations on the Windows host**: `127.0.0.1` may
  not resolve to the Windows host depending on networking mode; use the
  LAN address (e.g. `http://your-backend:8080`).
- **Clients on Windows -> gateway in WSL2**: use `localhost:<port>` (WSL2
  localhost forwarding) or the WSL2 IP. A non-loopback bind does not
  require a key; an exposed bind logs a startup WARNING regardless of the
  key (the key is the mitigation, not a condition) - set
  `[gateway.upstream].api_key_file` to require a credential.

## Running (deployment)

```bash
.venv/bin/python -m reallms_gateway --config config.toml
# or after install:
reallms-gateway --config config.toml
```

Bake flow (one-shot, the server never starts here):

```bash
reallms-gateway --config config.toml --merge-opencode-config opencode.json
# bakes the provider set into config.toml and exits; then serve:
reallms-gateway --config config.toml
```

- **Single worker only**: the entry point calls `uvicorn.run(app_object, …)`,
  which can never fork extra workers. Do not run uvicorn with `--workers`
  around it.
- Exit codes: `2` = invalid configuration (serve mode: config/key files;
  bake mode: also the opencode files and write failures), `0` after a
  clean serve start or a successful bake.
- **SIGHUP reload**: the config file is re-read (the config file ONLY -
  opencode inputs are a bake-time concern); the new state is built
  first and swapped in atomically (in-flight requests finish on the old
  state). A malformed config or a missing key file keeps the old state
  (fail-safe, logged). The listener bind is restart-only: a reload that
  changes `host` or `port` is refused (the old listener keeps serving
  under the old configuration - the socket lives outside the swappable
  state), so restart to move the bind. The body limits and request
  timeouts (`max_request_mib`, `body_read_timeout_seconds`,
  `connect_timeout_seconds`, `inference_read_timeout_seconds`) are
  reloadable: a committed reload applies the new values to subsequent
  requests (in-flight requests finish on the values they admitted
  with).
- Start it before pointing OpenCode at it; stop with Ctrl-C (uvicorn's
  graceful shutdown; the app lifespan stops the probe scheduler and removes
  the SIGHUP handler where one was registered).
- CI: a GitHub Actions workflow runs `pytest` + `jscpd` as a gate on push.

### Endpoints

| Endpoint | Auth | Behavior |
|---|---|---|
| `POST /v1/chat/completions` | Per-model override if set, otherwise the global key if configured | Each attempt sends that destination's model ID. The gateway restores the presented name in buffered JSON and complete SSE `data:` lines. |
| `GET /v1/models` | global upstream key (no-auth: none) | Presented view: mapped groups + pass-throughs; OpenAI-shaped `{object:"list",data:[…]}` with the additive capability fields `context_window`/`thinking` when hints exist; `degradation_policy = "hide"` omits all-probed-down entries. |

Unknown routes → 404; known path + wrong method → 405. No backend management
routes are exposed.

The presented view enumerates the registry's candidates in declaration order.
Coverage is the union of every candidate's known models - seeded via the
`models` key and/or discovered by probes - so a destination lists its models
from the first request, before any probe has run. OpenAI clients must not
depend on list order.

### OpenCode provider example

```jsonc
"providers": {
  "gateway": {
    "npm": "@ai-sdk/openai-compatible",
    "name": "reallms-gateway",
    "options": {
      "baseURL": "http://127.0.0.1:8083/v1",
      "apiKey": "{env:GATEWAY_UPSTREAM_KEY}"   // only if an upstream key is configured
    }
  }
}
```

- Use the model ids **exactly** as presented (`[gateway.model_groups]` keys,
  or pass-through IDs for unmapped models). The gateway matches the `model`
  field against the presented view; a name no candidate serves gets the
  503 all-candidates-failed body (it never guesses a default model).
- Both stream modes are supported (`stream: false` buffered, `stream: true`
  SSE).
- Set client/provider timeouts to cover queueing-free routing + prefill +
  generation. The gateway cannot prevent a
  client from imposing a shorter timeout.

## Docker deployment

`Dockerfile` + `docker-compose.yml` run the gateway as one service. The
image builds from `pyproject.toml`, `README.md`, and `src/` only (hatchling
needs `README.md` for the package metadata): tests, config, and key files
never enter a build layer (`.dockerignore` keeps them out of the context
even if a COPY is broadened later). The runtime user is non-root (uid 1000).

### Build and run

Put the config in place first. `config.toml` and every key file it references
(both gitignored) live in a `config/` directory that the compose file mounts:

```bash
mkdir -p config
mv config.toml dest-api-key.txt config/   # + any other key file the config references
```

Then build and run:

```bash
docker compose up -d --build
```

Builds `reallms-gateway:latest` and serves `http://127.0.0.1:8090` (mapping
`8090:8090`). Without compose: `docker build -t reallms-gateway:latest .`,
then `docker run` with the mounts described below.

### What the compose file assumes

- **Config and keys are mounted, never baked in.** They live in a `config/`
  directory on the host, bind-mounted read-only AS A DIRECTORY into
  `/etc/reallms-gateway/`. A directory mount resolves files by name at
  access time, so editing `config/config.toml` - even via an editor that
  replaces the file's inode - is visible to the running container, and a
  SIGHUP reload picks it up. (A single-file bind mount would pin the old
  inode and keep serving stale config to reloads; only a container restart
  would see the edit.) Relative `api_key_file` paths resolve against the
  config file's directory, so every key file the config references must
  live in `config/` too.
- **The container's bind address must be `0.0.0.0`.** A `127.0.0.1` bind
  inside the container is not reachable through the published port. The
  exposed-bind startup WARNING is expected in this setup; an upstream key
  is the mitigation.
- **The Host defense needs a decision in bridge mode.** Port publishing
  hides the host address from the container socket, so the no-auth Host
  check rejects every remote request with a 403 (foreign Host). Three
  ways out: set `host_check = false` in the config (firewall-protected
  LAN only - the knob turns off the DNS-rebinding guard), give the
  container `network_mode: host` (the socket then sees the host address
  and the check passes), or key the gateway (keyed mode skips the Host
  check entirely).
- **Mounted files must be readable by uid 1000** (world-readable is fine),
  or the non-root runtime user cannot read them. The bake runs as the
  same uid 1000 and rewrites `config.toml` in place (temp file in the
  same directory + rename), so the mounted `config/` directory must be
  writable by uid 1000 for a bake to succeed; a read-only mount fails
  the atomic replace. Serve needs readability only and is unaffected.
- **Port 8090 in three places.** `EXPOSE`, the healthcheck URL, and the
  compose mapping assume the config's `port` is 8090
  (`config.example.toml`'s default is 8083). Change
  the port in all three places together. The healthcheck probes
  `GET /v1/models`, which answers 200 even when every backend is down:
  the gateway itself is what is health-checked. The healthcheck
  assumes NO-AUTH mode: with an upstream key configured, the
  unauthenticated probe gets 401 and the container is marked
  unhealthy - keyed deployments must override the healthcheck (e.g. an
  authenticated probe) in compose.

### Remote clients without an upstream key

The no-auth Host defense compares the request's `Host` header against the
socket address the request arrived on. Through a published port the socket
sees the container's address, so a remote client whose `Host` names the
gateway host gets a 403. Call from the gateway host via `127.0.0.1` or
`localhost`, or configure an upstream key: keyed mode uses bearer auth and
leaves the Host check alone.

### Reload without restart

Edit `config/config.toml` on the host, then:

```bash
docker compose kill -s HUP gateway
```

SIGHUP re-reads the config and swaps state atomically; a malformed file or
a missing key keeps serving the old state (fail-safe, logged).

### Bake-and-exit

The bake rewrites `config.toml` in place, so it needs a writable DIRECTORY
mount (the atomic temp-file replace cannot land on a single-file bind
mount), and the serve mount is read-only, so it runs outside compose:

```bash
docker run --rm \
    -v "$PWD/config:/etc/reallms-gateway" \
    -v /path/to/opencode.jsonc:/opencode.jsonc:ro \
    reallms-gateway:latest \
    --config /etc/reallms-gateway/config.toml \
    --merge-opencode-config /opencode.jsonc
```

`--config` must be given explicitly: the default is CWD-relative, and the
bake arguments replace the image's serve CMD. The opencode file only needs
to be readable inside the container.

## Limitations

- **No model-lifetime management.** The gateway never loads/unloads/saves/
  restores models or snapshots. Chat assumes the destination already has the
  model loaded; otherwise the destination's own error surfaces. Prompt-cache
  and slot behavior belong to the backends.
- **Failover is connect-level only.** Destination HTTP errors keep their status
  and body. The gateway maps read timeouts to 504 and other transport failures
  to 502. Once streaming starts, it sends one terminal error event instead of
  changing the HTTP status. See the [wire contract](docs/compatibility.md).
- **Round-robin state is in-memory**, per model-group / override name
  (pass-through IDs without an override share ONE global rotation
  instance), and resets on reload/restart. No persistence, no sharing
  across processes.
- **Probing is advisory by default.** Precedence and round-robin keep
  demoted candidates available for connect failover. Only the opt-in
  `error` policy rejects chat when all candidates are marked down.
- **One SDK provider carries one apiKey.** Mixed global/override credential
  deployments need a second provider entry (see above).
- **Single worker, single process.** No horizontal scaling, no load balancing.
- **`regex:` model-group patterns can be ReDoS-able.** A nested-quantifier
  pattern (e.g. `regex:(a+)+$`) run against a crafted model ID backtracks
  exponentially; model IDs come from destinations, so a hostile or buggy
  destination can hang the single event loop (full-gateway DoS). Both
  inputs are operator-controlled (self-inflicted or hostile destination),
  never client-driven; glob patterns are safe (escaped, linear).
- **Destination output is not size-capped.** The gateway caps CLIENT
  request bodies (`max_request_mib`) but never caps what destinations
  send: streaming rewrites buffer newline-free SSE bytes unboundedly and
  non-streaming responses/error bodies are fully buffered. A buggy or
  malicious destination is an OOM vector (destinations are
  operator-configured/trusted).
- **Fake-tested only.** Every test runs against fakes or loopback
  sockets; the suite never contacts a real backend.

## Troubleshooting

- **401**: the request's credential does not match. A model with a
  `[gateway.upstream.model_keys]` override requires THAT model's key; the
  global key is not valid for it. `/v1/models` is gated by the global key
  only.
- **Foreign Host 403**: in no-auth mode (no `[gateway.upstream]` global
  key) a request whose `Host` header names neither a loopback literal nor
  the address it actually connected to is rejected with 403
  (DNS-rebinding defense). Call via `127.0.0.1`/`localhost` or the bound
  address, or configure `[gateway.upstream].api_key_file` - the Host check
  applies to the no-auth mode ONLY; authenticated deployments use bearer
  auth as the defense. Docker bridge port publishing breaks the
  connected-address match (the container socket sees the container
  address, not the published one), so a bridge deployment needs
  `gateway.host_check = false` (firewall-protected LAN),
  `network_mode: host`, or a key.
- **413 / 408 on request bodies**: the body-size discipline. Raise
  `max_request_mib` for legitimately large payloads; raise
  `body_read_timeout_seconds` for legitimately slow uploaders.
- **503 with an OpenAI-style error body.** Check the requested model name,
  destination URLs, connectivity and key files. With
  `degradation_policy = "error"`, chat also returns 503 when all candidates
  are marked down. `stale_after_seconds` schedules a new check without
  clearing that status.
- **Slow or failed inference.** A gateway read timeout produces a 504 error.
  Increase `inference_read_timeout_seconds` only if the per-read deadline
  cuts off long generations. Check the destination for HTTP errors it returned.
- **SIGHUP reload did nothing**: a malformed config file or a missing
  key file keeps the OLD state (fail-safe by design); the reason is logged.
  Fix the file and send SIGHUP again.
- **A model group does not appear**: patterns are case-insensitive globs
  anchored to the full string (`qwen4*` matches `Qwen4-35B-A3B`, not `qwe`).
  Check `[gateway.model_groups]` and that a destination actually serves the
  ID (seeded via `models` or discovered by a probe).
- **Bake refuses a model id or provider name**: a string carrying a lone
  surrogate character (a `\udXXX` escape in the opencode JSON) is refused
  with exit 2 - TOML cannot represent such a character. Rename the
  model/provider (or drop the escape) in the opencode file and re-run
  the bake.
- **Bake refuses an inline-table config**: a config that declares
  destinations as an inline table (`destinations = { ... }` inside
  `[gateway]`) cannot take appended blocks - the appended
  `[gateway.destinations."<id>"]` header would re-declare the table.
  The bake validates the merged file before replacing anything (exit 2,
  the original file stays intact). Convert the destinations to the
  `[gateway.destinations.<id>]` header form and re-run the bake.

## Development

Common development checks can be run using the root `Makefile`:

```bash
make test
make lint
make format
make type
make jscpd
make coverage
```

The coverage target requires `pytest-cov` (tracked in issue #3).

```bash
.venv/bin/python -m pytest -q                 # full suite
.venv/bin/ruff check .                        # lint gate (CI runs it)
.venv/bin/ruff format --check .               # format gate (CI runs it)
.venv/bin/mypy                                # type gate (CI runs it)
jscpd src tests --min-tokens 50               # duplication gate (CI runs it)
```

To run the newline, lint, and duplication gates before each commit,
install the optional pre-commit hooks (Node.js and `npx` are required
for `jscpd`):

```bash
uv pip install --python .venv/bin/python pre-commit
.venv/bin/pre-commit install
.venv/bin/pre-commit run --all-files
```

The duplication hook runs against both `src` and `tests`, matching CI, even
when only a subset of files is staged.
