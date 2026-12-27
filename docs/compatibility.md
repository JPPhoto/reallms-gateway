# Gateway wire contract

The gateway's own HTTP face: what it serves, what it rewrites, and the
exact error shapes. Destinations are plain OpenAI-compatible servers;
the gateway never calls backend management routes.

## Endpoints

- `POST /v1/chat/completions` - `stream: false` buffered JSON;
  `stream: true` SSE relay.
- `GET /v1/models` - the presented view (below).
- Unknown routes 404; a known path with the wrong method 405. There are
  no backend management routes (no `/props`, `/slots`, `/models/load`,
  `/models/unload`): backends and users own model lifetimes.

## Presented view (GET /v1/models)

- OpenAI model objects (`id`, `object`, `created`, `owned_by`) plus,
  where capability hints exist, the additive fields `context_window`
  (integer) and `thinking` (boolean). A field with no hint is omitted
  (never `null`/`0`).
- `created` is a stable `0`; `owned_by` names the gateway itself
  (`reallms-gateway`) - the view is a union across candidates, so
  per-provider ownership would churn with topology.
- The view is recomputed per request: it always reflects the current
  effective state.
- When all candidates for a model are marked down, the default
  `degradation_policy = "hide"` omits it from the list and still
  attempts chat. With `"error"`, the entry stays listed and chat
  returns 503 without a connection attempt. The staleness setting
  schedules new probes. It does not expire a candidate's health record.

## Model-field rewrite

- For each attempt the gateway sends the first model ID in that
  destination's catalog that maps to the requested name. A backup may
  use a different ID for the same name. Unmapped IDs pass through.
- Response side: destination -> presented. Non-streaming: JSON parse +
  re-serialize. Streaming: per complete `data:` line.
- Rewriting can change JSON formatting. A response without a `model`
  key or an unparseable payload passes through unchanged.

## Error shapes (exact)

- 401: `{"error": {"code": 401, "message": "missing or invalid API key",
  "type": "authentication_error"}}` - constant-time BYTES compare; a
  non-ASCII bearer token is a clean 401, never a 500.
- 403: foreign-Host rejection in unauthenticated mode (fixed message,
  type `authentication_error`) - the DNS-rebinding defense.
  `host_check = false` disables it; keyed mode is unaffected.
- 400/413/408: malformed body / over-limit body / slow body, per the
  documented body discipline.
- A rewritten response containing a non-finite number produces 502
  `destination response cannot be serialized` with type `server_error`.
  After streaming starts this becomes one terminal SSE error event.
- Non-connect transport failures (read timeouts, connection errors
  after the request was sent) are mapped at the face: timeout -> 504
  "destination response timed out", other -> 502 "destination
  transport failure" (both `type: server_error`), in stream AND
  non-stream modes. A mid-stream failure ends the response with ONE
  `data: {"error": {...}}` frame carrying the same payload (never a
  dead connection, never a fabricated 200).
- All candidates unreachable (connect-level) -> 503
  `{"error": {"message": "no destination available: all candidates
  failed to connect", "type": "server_error",
  "code": "all_candidates_unreachable"}}`, in both modes.
- Destination 4xx/5xx responses are relayed VERBATIM: status + body +
  content-type, never rewritten, never failed over. An error body is
  the destination's authoritative text.

## Auth

- An optional global upstream key + optional per-model overrides keyed
  by presented name; an override REPLACES the global key for its model.
- Keys come from configured files only; never from opencode configs,
  never logged; frontend and backend credentials are never conflated
  or cross-forwarded.
- The `/v1/models` listing is gated by the GLOBAL key only (when
  configured); overrides gate chat completions.
- The key is OPTIONAL for every bind: an exposed bind logs a startup
  WARNING regardless of the key. Exposed = unspecified `0.0.0.0`/`::`,
  a public (global) IP literal, or a non-loopback hostname; loopback
  and private/link-local literals stay silent. Set
  `[gateway.upstream].api_key_file` to require a credential.

## Timeouts / limits

- `connect_timeout_seconds` (default 5.0),
  `inference_read_timeout_seconds` (default 7200.0),
  `body_read_timeout_seconds` (default 30.0),
  `max_request_mib` (default 16).

## opencode-config ingestion (bake)

The `--merge-opencode-config` bake ingests opencode provider configs
(json/jsonc: `//` and `/* */` comments and trailing commas accepted)
into `config.toml` as first-class destinations:

- Persisted: the `providers` map; per provider `settings.baseURL` ->
  `base_url`; per model the `models` object keys -> the destination's
  `models` seed list (a plain list of model IDs).
- Recognized but NOT persisted: capability hints - `limit.context`
  (integer) and `capabilities.reasoning.supported` (boolean). The
  written config carries no hint data, so the presented view's
  additive capability fields do not fire from baked config; probes
  re-discover model IDs only. (`limit.context = 0` or absent means
  "no hint" at ingest.)
- Merge: files merge in launch order; later files override earlier
  ones per provider/model, per field at ingest (hints absent from a
  later file are preserved). A file without a `providers` key
  ingests as empty.
- A singular `provider` key is not recognized - that file ingests as
  empty (the `providers` form is the contract). Hard refusals: a
  `models` value that is a list instead of an object. `settings.apiKey`
  is NEVER ingested (gateway destination keys come from gateway-config
  key files only).
