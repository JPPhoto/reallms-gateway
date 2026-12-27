"""Upstream face: the OpenAI-compatible gateway.

Wire API consumable by AI SDK ``createOpenAICompatible({baseURL})``:

- ``GET /v1/models``: the presented view - the union of mapped
  model groups over the candidates' known model sets (enumeration source
  == the registry's known model space: every ingested provider with a
  base URL is a candidate, candidate identity = base URL), OpenAI
  model-object shape (id/object/created/owned_by) plus the documented
  additive capability fields ``context_window``/``thinking`` where
  hints exist (derived via
  :func:`~reallms_gateway.gateway.probe.capability_metadata` over the
  candidates' CURRENT model sets: MIN-window context, ANY-truthy
  thinking; omitted when no hints). The degradation policy applies:
  ``hide`` (default) omits entries whose candidates ALL carry fresh
  probed-down evidence; ``error`` keeps every entry (the chat path
  fail-fasts 503 instead). Gated by the GLOBAL key only when
  configured (per-model overrides gate chat completions, not the
  listing).
- ``POST /v1/chat/completions``: credential resolution BEFORE anything
  destination-facing (an override REPLACES the global key for its
  presented model), candidate selection via the registry, then the
  selection policy seam (the effective strategy: global default +
  per-presented-name overrides; demoted identities travel with the
  seam's optional health input; the default remains pass-through,
  selection order preserved verbatim), request context captured at
  admission, the ``model``-field rewrite in both directions (the
  model-group mapping; everything else stays byte/value faithful), and
  the error discipline: AllCandidatesUnreachable -> 503 with the
  registry's OpenAI-style body (never a fabricated 200/SSE);
  DestinationHTTPError -> the destination's status + body relayed
  VERBATIM; other transport failures -> OpenAI-shaped 502/504
  (mid-stream: one error frame, never a dead connection).

Streaming: SSE chunks are re-framed at ``\\n`` line boundaries (chunks
may split JSON/UTF-8 arbitrarily); each complete ``data:`` line's JSON
``model`` is rewritten destination -> presented; ``data: [DONE]``,
comment lines, non-JSON lines, and model-less JSON pass through
byte-exact. A stream that ends mid-line relays the incomplete tail
byte-exact (never parsed). The stream iterator is fully consumed or
closed on every path (try/finally aclose; the relay closes response +
client).

Security: frontend and destination credentials are never conflated or
cross-forwarded (the adapter builds destination headers from scratch);
secrets are never logged, repr'd, or forwarded; auth uses constant-time
BYTES compare (Starlette decodes header bytes as latin-1, so latin-1
re-encoding recovers the exact wire bytes - compare_digest on non-ASCII
str would raise TypeError, an attacker-triggerable 500). The chat path
enforces the body-size discipline (Content-Length pre-check + bounded
read) and the Host-header defense (scope: the fully unauthenticated
mode AND any unauthenticated request resolution in keyed deployments).

Logging discipline: method/path/status only - never keys, prompts, or
response bodies.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import signal
from collections.abc import AsyncIterable, AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import cast

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from reallms_gateway.gateway.adapter import (
    AllCandidatesUnreachable,
    DestinationCredentialError,
    DestinationHTTPError,
    RequestSerializationError,
    send_chat,
)
from reallms_gateway.gateway.mapping import append_presented, map_model
from reallms_gateway.gateway.policy import RoutingPolicy, apply_policy, default_policy
from reallms_gateway.gateway.probe import (
    ProbeScheduler,
    capability_metadata,
    promote_served,
)
from reallms_gateway.gateway.registry import Candidate, DestinationRegistry, is_demoted
from reallms_gateway.gateway.state import AppState, GatewayState, per_request_log_level

# Logging discipline: method/path/status only - never keys, prompts, or
# response bodies. Destination traffic is logged by the adapter; the
# face itself adds no request-level logging (no payloads).

# The gateway chat path enforces the body-size discipline:
# Content-Length pre-check + bounded read that cannot be dribbled.
# Defaults mirror the [gateway] knob defaults; the configured values
# live in the state snapshot (the request path reads them per request).
_DEFAULT_MAX_REQUEST_BYTES = 16 * 1024 * 1024
_DEFAULT_BODY_READ_TIMEOUT_SECONDS = 30.0

# OpenAI model-object fields for the presented view. ``created`` is a
# stable 0 (no churn in the presented view); ``owned_by`` names the
# gateway itself (the view is a union across candidates, so per-provider
# ownership would churn with topology).
_CREATED = 0
_OWNED_BY = "reallms-gateway"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RequestContext:
    """Request context: routing info captured at admission.

    ``presented_model`` drives the response-side rewrite;
    ``mapped_models`` (PARALLEL to ``candidates``) carries the concrete
    model ID each attempt sends - resolved per candidate from that
    candidate's frozen model set, because a presented name can span
    destinations with DIFFERENT concrete IDs and every attempt must
    carry the ID its own destination serves. ``candidates`` is the
    admitted (post-policy) candidate set frozen at admission - the
    REAL in-flight freeze (a mid-call availability change never
    mutates an in-flight request). The destination-call timeouts ride
    the same freeze: captured from the admission snapshot, a mid-call
    reload never changes them (the body-size limits are consumed
    BEFORE admission and read from the same snapshot at that point).
    Capability hints travel with the candidates' model sets; the
    policy seam re-derives the per-presented metadata from them at
    request time (no separate snapshot field). Probe attribution and
    the policy seam extend it."""

    presented_model: str
    mapped_models: tuple[str, ...]
    candidates: tuple[Candidate, ...]
    connect_timeout_seconds: float
    inference_read_timeout_seconds: float


def _candidate_model(
    candidate: Candidate, presented: str, groups: Mapping[str, str]
) -> str:
    """The concrete model ID ONE candidate's attempt sends: the first
    model in the candidate's known model set that maps to ``presented``;
    else the ID passes through under its own name. Resolved PER
    candidate - a presented name can span destinations whose concrete
    IDs differ."""
    for model in candidate.models:
        if map_model(model, groups) == presented:
            return model
    return presented


def _admission_context(
    presented: str,
    candidates: list[Candidate],
    groups: Mapping[str, str],
    connect_timeout_seconds: float,
    inference_read_timeout_seconds: float,
) -> RequestContext:
    """Capture the request context at admission (before any destination call).
    The capability hints live in the candidates themselves; the policy
    seam derives the metadata per presented model at request time.
    ``mapped_models`` resolves the per-candidate concrete ID from each
    candidate's frozen model set. The destination-call timeouts are
    frozen with the rest of the admission snapshot: a mid-call reload
    never changes them."""
    return RequestContext(
        presented,
        tuple(_candidate_model(item, presented, groups) for item in candidates),
        tuple(candidates),
        connect_timeout_seconds,
        inference_read_timeout_seconds,
    )


def _presented_hints(
    candidate: Candidate, presented: str, groups: Mapping[str, str]
) -> dict:
    """The candidate's capability hints for the models that map to
    ``presented``. Both the presented view and the policy seam describe
    a candidate FOR a presented model: one model's hints must never
    leak into another model's entry."""
    return {
        model: hints
        for model, hints in candidate.models.items()
        if map_model(model, groups) == presented
    }


def _all_probed_down(
    registry: DestinationRegistry, candidates: list[Candidate]
) -> bool:
    """True when EVERY candidate carries fresh probed-down evidence
    (``dead``). Alive-or-unknown is healthy: ``unknown`` is the neutral
    standing of never-probed or probe-ignoring candidates. Empty input
    is False - no candidates means no evidence; the all-down 503 path
    governs that case. The "dead" rule is the registry's exported
    single source (is_demoted): no second implementation of the
    demotion predicate here."""
    return bool(candidates) and all(
        is_demoted(registry, item.base_url) for item in candidates
    )


def _presented_view(
    registry: DestinationRegistry,
    groups: Mapping[str, str],
    degradation_policy: str = "hide",
) -> list[dict]:
    """Presented view: union of mapped model groups over the
    candidates' known model sets, with additive capability fields where
    hints exist (the only client-facing capability channel).

    Order: first appearance - deterministic for a given configuration.
    Base order: candidate DECLARATION order - the view enumerates from
    the registry's candidates ONLY (declared destinations first, then
    merged endpoints appended in merge order). The enumeration covers
    the probe-REFRESHED known space - names derived from the
    candidates' CURRENT model sets; mapped (group name) AND unmapped
    (own ID, passthrough) models count. Enumeration reads LOCAL
    registry state only - zero destination calls (capability discovery
    is pull-only). Presented names no candidate serves are hidden (the
    default degradation). Capability fields come from
    :func:`~reallms_gateway.gateway.probe.capability_metadata` over the
    candidates' CURRENT model sets (MIN-window context, ANY-truthy
    thinking) and are OMITTED when no hints exist. Degradation: ``hide``
    omits entries whose candidates ALL carry fresh probed-down evidence;
    ``error`` keeps every entry (the chat path fail-fasts instead)."""
    order: list[str] = []
    # ONE-pass grouping: per presented name, the serving candidates
    # together with their capability hints FOR that name. The hints are
    # extracted DURING the same enumeration - each model is mapped and
    # bucketed exactly once - so the read-only view performs NO
    # per-name re-scan of a candidate's model set and NO per-name
    # model-dict copy. Enumeration cost is one pass over the
    # candidates regardless of how many names they span.
    serving: dict[str, list[tuple[Candidate, dict]]] = {}
    for candidate in registry.candidates():
        append_presented(order, candidate.models, groups)
        hints_by_name: dict[str, dict] = {}
        for model, hints in candidate.models.items():
            hints_by_name.setdefault(map_model(model, groups), {})[model] = hints
        for name, hints in hints_by_name.items():
            serving.setdefault(name, []).append((candidate, hints))
    result = []
    for name in order:
        rows = serving.get(name, [])
        candidates = [item for item, _ in rows]
        if not candidates or (
            degradation_policy == "hide" and _all_probed_down(registry, candidates)
        ):
            continue  # default: hide when no candidate serves it / all probed down
        metadata = capability_metadata([hints for _, hints in rows])
        entry = {
            "id": name,
            "object": "model",
            "created": _CREATED,
            "owned_by": _OWNED_BY,
        }
        if metadata["context"] is not None:
            entry["context_window"] = metadata["context"]
        if metadata["thinking"] is not None:
            entry["thinking"] = metadata["thinking"]
        result.append(entry)
    return result


def _error_response(
    status: int, message: str, *, err_type: str = "invalid_request_error"
) -> JSONResponse:
    """OpenAI-shaped error body (the shape observed on the real router;
    the gateway face mirrors it exactly)."""
    return JSONResponse(
        status_code=status,
        content={"error": {"code": status, "message": message, "type": err_type}},
    )


def _auth_error() -> JSONResponse:
    return _error_response(
        401, "missing or invalid API key", err_type="authentication_error"
    )


def _foreign_host_error() -> JSONResponse:
    """The foreign-Host rejection response (fixed shape, message,
    err_type)."""
    return _error_response(
        403,
        "foreign Host header; loopback-only deployment accepts loopback Hosts only",
        err_type="authentication_error",
    )


class _ResponseSerializationError(Exception):
    """The rewritten response cannot be encoded as JSON."""


def _destination_error_response(exc: Exception) -> JSONResponse:
    """Map transport and rewrite failures to OpenAI-shaped errors.

    Candidate failover handles connect-level failures before this mapping.
    """
    if isinstance(exc, _ResponseSerializationError):
        return _error_response(
            502, "destination response cannot be serialized", err_type="server_error"
        )
    if isinstance(exc, httpx.TimeoutException):
        return _error_response(
            504, "destination response timed out", err_type="server_error"
        )
    return _error_response(
        502, "destination transport failure", err_type="server_error"
    )


def _sse_error_frame(exc: Exception) -> bytes:
    """The mapped error as ONE SSE data frame: the
    mid-stream termination marker (headers are already sent, so the
    error cannot become a JSON error response)."""
    return b"data: " + _destination_error_response(exc).body + b"\n\n"


def _strip_host_port(value: str) -> str:
    """The Host value without its port: a bracketed IPv6 literal
    reduces to its inside (an UNTERMINATED bracket keeps the value
    as-is - callers decide what that means); host:port reduces to the
    host part. Shared by the loopback predicate and the connected-
    server comparison (one implementation)."""
    if value.startswith("["):  # bracketed IPv6 literal: [::1][:port]
        close = value.find("]")
        return value[1:close] if close >= 0 else value
    return value.rsplit(":", 1)[0] if ":" in value else value


def _is_loopback_host(host: str) -> bool:
    """True for literal loopback Host values (optionally with a port),
    including the bracketed IPv6 form. Anything else - including a
    missing Host - is foreign."""
    return _strip_host_port(host.strip().lower()) in ("127.0.0.1", "::1", "localhost")


def _host_allowed(request: Request) -> bool:
    """In the UNAUTHENTICATED loopback-only mode the Host header is the
    only cross-origin defense against DNS-rebinding drive-by requests
    (a page whose origin re-resolves to the gateway's socket sends its
    OWN domain as Host).

    Accept: (1) loopback Hosts; or (2) a Host naming the server the
    client actually connected to (scope["server"]). Branch (2) exists
    because the loopback predicate alone would reject the test clients'
    Host (which equals their scope server, e.g. "gw"), and the suite
    pins those clients; in a REAL loopback-bound deployment branch (2)
    only ever matches the bound loopback host itself, so the defense
    against a foreign Host is unchanged. Fail closed when the connected
    server is unknown."""
    host = request.headers.get("host", "").strip().lower()
    if _is_loopback_host(host):
        return True
    server = request.scope.get("server") or ("", None)
    return bool(server[0]) and _strip_host_port(host) == server[0].lower()


def _presents_credential(request: Request, required: str) -> bool:
    """Bearer check with constant-time BYTES compare: Starlette decodes
    header bytes as latin-1, so latin-1 re-encoding recovers the exact
    wire bytes; compare_digest on non-ASCII str would raise TypeError -
    attacker-triggerable 500."""
    header = request.headers.get("authorization", "")
    scheme, separator, token = header.partition(" ")
    if not separator or scheme.lower() != "bearer":
        return False
    return hmac.compare_digest(
        token.strip().encode("latin-1"), required.encode("utf-8")
    )


class _BodyTooLarge(Exception):
    """Internal signal: the accumulated body crossed the size limit (413)."""


async def _read_body(request: Request, limit: int) -> bytes:
    """Accumulate the request body, bounded by ``limit``.
    Raises :class:`_BodyTooLarge` on overflow; the caller bounds the
    whole read."""
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > limit:
            raise _BodyTooLarge
    return bytes(body)


def _body_too_large_response(limit: int) -> JSONResponse:
    """The 413 shape - single source: the Content-Length pre-check and
    the bounded-read overflow produce the IDENTICAL message (one
    construction)."""
    return _error_response(413, f"request body exceeds the {limit}-byte limit")


def _content_length_denial(request: Request, limit: int) -> JSONResponse | None:
    """Content-Length pre-check: ``None`` when the request
    may proceed, else the denial response."""
    length = request.headers.get("content-length")
    if length is None:
        return None
    try:
        declared = int(length)
    except ValueError:
        return _error_response(400, "invalid Content-Length header")
    return _body_too_large_response(limit) if declared > limit else None


def _dumps_response(value) -> bytes:
    """Re-serialize a rewritten response value. Raw UTF-8
    (ensure_ascii=False) keeps valid non-ASCII byte-faithful; a lone
    surrogate (unencodable) falls back to ASCII escaping so the
    rewrite NEVER raises UnicodeEncodeError mid-response / mid-stream
    (the destination's unencodable field survives as an escape instead
    of becoming a gateway 500)."""
    try:
        try:
            return json.dumps(value, ensure_ascii=False, allow_nan=False).encode(
                "utf-8"
            )
        except UnicodeEncodeError:
            return json.dumps(value, ensure_ascii=True, allow_nan=False).encode("utf-8")
    except ValueError:
        raise _ResponseSerializationError from None


def _rewrite_json(content: bytes, presented: str) -> bytes:
    """Response side (non-streaming): parse, rewrite ``model``
    destination -> presented, re-serialize - ONLY the model field
    differs. A body without a ``model`` key (or not JSON at all) is
    relayed verbatim: nothing to rewrite."""
    try:
        value = json.loads(content)
    except (ValueError, RecursionError):
        # Deep nesting beyond the scanner's recursion budget is
        # unparseable, never a raw 500 - relay verbatim (nothing to
        # rewrite).
        return content
    if not isinstance(value, dict) or "model" not in value:
        return content
    value["model"] = presented
    return _dumps_response(value)


def _process_sse_line(line: bytes, presented: str) -> bytes:
    """One SSE line INCLUDING its trailing ``\\n``: a ``data:`` line whose
    JSON carries ``model`` is rewritten and re-emitted; everything else
    (comments, ``[DONE]``, non-JSON, model-less JSON) passes through
    byte-exact. Re-emitted lines use the ``data: `` prefix and raw
    UTF-8 (ensure_ascii=False), closest to the destination's bytes."""
    if not line.startswith(b"data:"):
        return line
    payload = line[5:-1]  # drop "data:" and the final "\n"
    cr = b""
    if payload.endswith(b"\r"):
        payload, cr = payload[:-1], b"\r"
    if payload.startswith(b" "):
        payload = payload[1:]  # SSE: one optional leading space after "data:"
    try:
        value = json.loads(payload)
    except (ValueError, RecursionError):
        # [DONE], non-JSON, unparseable depth: byte-exact
        return line
    if not isinstance(value, dict) or "model" not in value:
        return line  # nothing to rewrite: byte-exact
    value["model"] = presented
    return b"data: " + _dumps_response(value) + cr + b"\n"


async def _rewrite_stream(stream, presented: str) -> AsyncIterator[bytes]:
    """Byte-exact SSE relay EXCEPT each complete ``data:`` line's JSON
    ``model`` field: lines are re-framed at ``\\n`` boundaries, so
    chunks may split JSON or UTF-8 arbitrarily (fragmentation
    discipline). The stream iterator is fully consumed or closed on
    every path (try/finally aclose; the relay closes response +
    client). A stream that ends mid-line relays the incomplete tail
    byte-exact - an incomplete line is never parsed."""
    buffer = b""
    try:
        async for chunk in stream:
            buffer += chunk
            while b"\n" in buffer:
                line, _, buffer = buffer.partition(b"\n")
                yield _process_sse_line(line + b"\n", presented)
        if buffer:
            yield buffer
    except (httpx.HTTPError, _ResponseSerializationError) as exc:
        # A mid-stream failure cannot change the
        # already-sent 200: terminate with ONE OpenAI-shaped error
        # frame instead of a dead connection. The leading blank line
        # puts the frame at an EVENT boundary: a pending data line
        # (separator never arrived) is dispatched first, so a parser
        # never joins the error payload into it. At an existing
        # boundary it is a no-op (a blank line with no pending data
        # dispatches nothing). An incomplete tail is never parsed and
        # never relayed on the error path - the frame terminates.
        yield b"\n" + _sse_error_frame(exc)
    finally:
        close = getattr(stream, "aclose", None)
        if close is not None:
            await close()


def _relay_destination_error(response: httpx.Response) -> Response:
    """The destination's authoritative answer (pre-header errors are
    relayed verbatim, never fabricated SSE): status + body, content-type
    when the destination declared one. No rewrite - error bodies are the
    destination's text."""
    headers = {}
    content_type = response.headers.get("content-type")
    if content_type:
        headers["content-type"] = content_type
    return Response(response.content, status_code=response.status_code, headers=headers)


class _ChatStreamingResponse(StreamingResponse):
    """StreamingResponse that releases the destination relay on EVERY
    exit, including abandonment before the body starts. A client
    disconnect during ``http.response.start`` (ASGI 2.4 send failure or
    2.3 cancellation) means the body iterator may NEVER start, so its
    generator ``finally`` cannot run; the relay (and thus the
    destination response + client) would leak. Closing it here - after
    ``super().__call__`` returns or raises - is the deterministic
    cleanup point. ``aclose`` is idempotent, so the ordinary-completion
    path (already closed by the rewrite stream) is a no-op."""

    def __init__(self, content, *, relay: AsyncIterable[bytes], **kwargs):
        super().__init__(content, **kwargs)
        self._relay = relay

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            close = getattr(self._relay, "aclose", None)
            if close is not None:
                await close()


async def _route_chat(  # noqa: PLR0913 -- the parameters are the admission context plus the injectable transport seam
    context: RequestContext,
    bodies: list[dict],
    *,
    presented: str,
    is_stream: bool,
    registry: DestinationRegistry,
    transport,
) -> Response:
    """Route ONE chat request over the ADMITTED (frozen) candidate
    order through the failover transport: each attempt carries its own
    body (the per-candidate model ID); connect-level failures move
    to the next candidate; every candidate is transport-eligible (backends
    and users own model lifetimes). The destination-call timeouts ride
    the admission snapshot (``context``): a mid-call reload never
    changes them. An empty candidate set or connect-level exhaustion
    raises :class:`AllCandidatesUnreachable` with the all-down 503
    body (never a fabricated 200/SSE)."""
    response, serving = await send_chat(
        list(context.candidates),
        bodies,
        stream=is_stream,
        transport=transport,
        connect_timeout=context.connect_timeout_seconds,
        read_timeout=context.inference_read_timeout_seconds,
    )
    # Request-success promotion: a RETURNED response is 2xx by
    # contract (non-2xx raises DestinationHTTPError inside send_chat,
    # adapter.py), so the serving candidate is proven alive - promote
    # before building the response (stream and non-stream alike).
    promote_served(registry, serving)
    if is_stream:
        # Contract: _rewrite_stream consumes or closes the iterator on
        # every path (try/finally aclose); the response subclass ALSO
        # closes the relay when the body is abandoned before it starts
        # (client disconnect during http.response.start).
        return _ChatStreamingResponse(
            _rewrite_stream(response, presented),
            media_type="text/event-stream",
            relay=cast(AsyncIterable[bytes], response),
        )
    # non-stream contract: send_chat returns httpx.Response (the union's
    # other member only exists on the stream branch above).
    response = cast(httpx.Response, response)
    content = _rewrite_json(response.content, presented)
    headers = {}
    if response.headers.get("content-type"):
        headers["content-type"] = response.headers["content-type"]
    return Response(content, status_code=response.status_code, headers=headers)


def create_gateway_app(  # noqa: PLR0913, PLR0915 -- the assembly wires every face component; the parameters are its inputs
    registry: DestinationRegistry | None = None,
    groups: Mapping[str, str] | None = None,
    *,
    connect_timeout_seconds: float = 5.0,
    inference_read_timeout_seconds: float = 7200.0,
    max_request_bytes: int = _DEFAULT_MAX_REQUEST_BYTES,
    body_read_timeout_seconds: float = _DEFAULT_BODY_READ_TIMEOUT_SECONDS,
    global_api_key: str | None = None,
    model_keys: Mapping[str, str] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    degradation_policy: str = "hide",
    probe_scheduler: ProbeScheduler | None = None,
    selection_policy: RoutingPolicy | None = None,
    selection_policy_overrides: Mapping[str, RoutingPolicy] | None = None,
    host_check: bool = True,
    state: AppState | None = None,
) -> FastAPI:
    """Build the upstream face.

    ``registry`` holds the destinations + attached models (candidate
    selection; the presented view enumerates from the registry's
    candidates ONLY - there is no separate providers surface);
    ``groups`` are the model groups.
    ``connect_timeout_seconds``/``inference_read_timeout_seconds`` are
    the connect/read timeouts for destination calls;
    ``max_request_bytes``/``body_read_timeout_seconds`` mirror the
    [gateway] body-size knobs (defaults = the knob defaults). These
    four feed the INITIAL state snapshot only (the no-holder path
    below): the request path ALWAYS reads them from the holder, so a
    reload swap applies the new values to subsequent requests.
    ``global_api_key``/``model_keys`` are the credential surface
    (override = replacement). ``transport`` is injectable for tests
    (httpx.MockTransport); the default is the real network.
    ``degradation_policy`` (``hide`` default: omit all-probed-down
    entries; ``error``: keep them and fail chat fast with 503).
    ``probe_scheduler`` is built by the assembly and started/stopped
    by the app lifespan on the serving event loop (probes are asyncio
    tasks on that loop: first round immediate, no task leaks); None
    keeps the lifespan inert.
    ``selection_policy``/``selection_policy_overrides`` are the
    assembled strategy instances: the GLOBAL default and
    per-presented-name instances (an override REPLACES the global for
    its presented name; the chat path resolves per request). Both None
    = the pass-through ``default_policy`` (selection order verbatim).
    ``host_check`` is the Host-header defense switch: False disables
    the unauthenticated-mode Host check (bridge deployments where the
    published Host can never match the socket's address).

    ``state`` is the OPTIONAL request-path state holder. When
    supplied, it FULLY REPLACES the captured parameters above
    (registry/groups/credentials/strategies/degradation/scheduler/
    body limits and timeouts all live in ``state.current`` - the
    captured parameters are inert) and the request path reads
    ``state.current.<field>`` PER REQUEST - a SIGHUP reload rebinds
    ``state.current`` atomically and the next request sees the new
    state (the Host-guard scope recomputes per request from the
    holder, never frozen at construction; in-flight requests keep
    their admitted values, limits included). When omitted (None), an
    internal holder is built from the captured parameters.
    ``registry``/``groups`` remain required unless ``state`` is given.
    """
    if state is None:
        if registry is None or groups is None:
            raise ValueError(
                "registry and groups are required when state is not supplied"
            )
        state = AppState(
            GatewayState(
                registry,
                dict(groups),
                degradation_policy,
                global_api_key,
                dict(model_keys or {}),
                selection_policy,
                selection_policy_overrides or {},
                host_check,
                probe_scheduler,
                max_request_bytes,
                body_read_timeout_seconds,
                connect_timeout_seconds,
                inference_read_timeout_seconds,
            )
        )

    @asynccontextmanager
    async def lifespan(_app):
        # Serve time: uvicorn.run's configure_logging ran BEFORE this
        # lifespan and re-pointed uvicorn.access at the RAW knob.
        # Re-apply the per-request gate: the access log emits ONLY at
        # the DEBUG knob - the SAME rule the assembly's _apply_log_level
        # applies (state.per_request_log_level, one source of truth).
        # The httpx gate survived serve time (httpx is not a uvicorn
        # logger); uvicorn.error/uvicorn/uvicorn.asgi keep the knob,
        # untouched here.
        logging.getLogger("uvicorn.access").setLevel(
            per_request_log_level(state.log_level)
        )
        # Probe tasks live on the serving event loop; the first round
        # runs immediately at startup and stop() cancels + awaits every
        # task (no leaks). Serving never waits for probes (advisory
        # only). Startup starts the CURRENT holder's scheduler;
        # shutdown stops whatever is current after any reload swap.
        installed = False
        hup = getattr(signal, "SIGHUP", None)
        if state.on_sighup is not None:
            # Register on the SERVING loop only if the platform and
            # event loop support SIGHUP. Remember only a successful
            # registration so shutdown never removes a missing handler.
            if hup is not None:
                loop = asyncio.get_running_loop()
                try:
                    loop.add_signal_handler(hup, state.on_sighup)
                    installed = True
                except NotImplementedError:
                    pass
            if not installed:
                logger.warning(
                    "SIGHUP reload unavailable; restart to apply configuration changes"
                )
        if state.current.scheduler is not None and not state.scheduler_started:
            state.current.scheduler.start()
            state.scheduler_started = True
        try:
            yield
        finally:
            if installed:
                loop.remove_signal_handler(cast(int, hup))
            # Set BEFORE the stop await - a reload paused at its own
            # old-scheduler stop resumes with a stale was_started=True
            # and must not start the replacement (the swap itself stays
            # harmless: the server is down).
            state.shutting_down = True
            scheduler = state.current.scheduler
            if scheduler is not None:
                await scheduler.stop()
            state.scheduler_started = False

    # The face is EXACTLY the two OpenAI endpoints (README) - FastAPI's
    # default doc routes are disabled (they were served unauthenticated
    # in ALL modes, outside the Host guard; nothing consumes
    # openapi.json).
    app = FastAPI(
        title="reallms-gateway gateway",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.get("/v1/models")
    async def list_models(request: Request) -> Response:
        current = state.current
        # The Host defense fires BEFORE any processing (scope:
        # unauthenticated mode only, and only while the host_check
        # knob is on). The guard scope RECOMPUTES PER REQUEST from
        # the holder - a reload that changes the credential
        # surface re-arms/disarms the defense immediately (never frozen
        # at construction). In keyed deployments the POST-parse guard
        # covers the unauthenticated resolutions; keyed requests keep
        # bearer auth as THE defense everywhere. (The listing's Host
        # check is THIS block - the chat route's early check is NOT
        # redundant: it rejects before body buffering.)
        # The listing is gated by the GLOBAL key only when configured
        # (overrides gate chat completions, not the listing - discovery
        # is not the security boundary). The view is computed per
        # request: it always reflects the current effective view. With
        # NO global key the route is unauthenticated even in a keyed
        # deployment - the Host defense covers that resolution (403
        # shape); with a global key the listing is keyed - auth is THE
        # defense, Host untouched.
        if current.global_api_key is None:
            if current.host_check and not _host_allowed(request):
                return _foreign_host_error()
        elif not _presents_credential(request, current.global_api_key):
            return _auth_error()
        return JSONResponse(
            {
                "object": "list",
                "data": _presented_view(
                    current.registry, current.groups, current.degradation_policy
                ),
            }
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:  # noqa: PLR0911, PLR0912 -- the request pipeline's stages are its branches and returns
        current = state.current
        # The Host defense fires BEFORE any processing - no body read,
        # no auth resolution (the check applies to the unauthenticated
        # loopback mode ONLY, and only while the host_check knob is
        # on). The scope recomputes per request from the holder.
        if (
            current.host_check
            and current.global_api_key is None
            and not current.model_keys
            and not _host_allowed(request)
        ):
            return _foreign_host_error()
        # The body-size discipline: Content-Length pre-check AND a
        # bounded read that cannot be dribbled. The limits live in the
        # per-request snapshot: a reload applies the new values to
        # SUBSEQUENT requests; this request keeps the values it
        # admitted with.
        denied = _content_length_denial(request, current.max_request_bytes)
        if denied is not None:
            return denied
        try:
            raw = await asyncio.wait_for(
                _read_body(request, current.max_request_bytes),
                current.body_read_timeout_seconds,
            )
        except _BodyTooLarge:
            return _body_too_large_response(current.max_request_bytes)
        except TimeoutError:
            # sanitized: no client data logged; a specific 408, never a
            # hang. The gateway face adds no request-level logging (the
            # response IS the signal).
            return _error_response(408, "request body read timed out")
        try:
            payload = json.loads(raw)
        except (ValueError, RecursionError):
            # The JSON scanner raises RecursionError past ~1000 nesting
            # levels - malformed input, never a 500 (UnicodeDecodeError
            # is subsumed by ValueError).
            return _error_response(400, "malformed JSON body")
        if not isinstance(payload, dict):
            return _error_response(400, "request body must be a JSON object")
        presented = payload.get("model")
        # Credential resolution BEFORE anything destination-facing: an
        # override REPLACES the global key for its presented model (the
        # global key is NOT valid for it); else the global key when
        # configured; else unauthenticated (loopback dev mode). The
        # model ID comes from the body, so per-model resolution
        # necessarily follows body parsing (the 400 leaks no secret).
        # The credential surface is read from the CURRENT holder (a
        # reload that adds/removes keys tracks the live surface).
        required = (
            current.model_keys.get(presented) if isinstance(presented, str) else None
        )
        if required is None:
            required = current.global_api_key
        if required is None:
            # A keyed deployment still answers UNAUTHENTICATED requests
            # for models no credential applies to - the Host defense
            # (when the host_check knob is on) covers that resolution
            # exactly as in the fully unauthenticated mode (403
            # shape). Keyed requests (required not None) keep bearer
            # auth as THE defense - Host untouched. ORDERING: the
            # check fires AFTER the bounded body read (the model ID
            # comes from the body; the bounded-read protection is
            # already in place - no unbounded buffering).
            if current.host_check and not _host_allowed(request):
                return _foreign_host_error()
        elif not _presents_credential(request, required):
            return _auth_error()
        if not isinstance(presented, str) or not presented:
            return _error_response(400, "model is required and must be a string")
        # `stream` must be a real boolean: a string ("false") is truthy
        # and would silently select streaming. Refuse anything else.
        stream_flag = payload.get("stream")
        if stream_flag is not None and not isinstance(stream_flag, bool):
            return _error_response(400, "stream must be a boolean")

        # Selection + request context captured at admission (real
        # requests are always honored - probe state never gates
        # admission; an empty candidate set fails closed with 503).
        # The registry/groups are read from the CURRENT holder: after a
        # reload swap, NEW requests select on the NEW state; in-flight
        # requests keep their admitted snapshot.
        candidates = current.registry.select_candidates(presented, current.groups)
        # Two-speed probing, request-driven top-up: AFTER selection and
        # BEFORE the degradation fast-503 + the policy seam -
        # MODEL-scoped, NOT policy-scoped: every candidate serving the
        # presented model is topped up even if a policy subsets routing.
        # Scheduling only (never gates admission, never blocks the
        # request; the probe informs FUTURE requests). top_up never
        # raises (guaranteed internally).
        if current.scheduler is not None:
            await current.scheduler.top_up(candidates)
        # "error" policy (operator opt-in): fail fast with 503 when
        # EVERY candidate carries fresh probed-down evidence - never
        # burn connect timeouts. The DEFAULT ("hide") never fails fast
        # on probe state (probes are advisory).
        if current.degradation_policy == "error" and _all_probed_down(
            current.registry, candidates
        ):
            return _error_response(
                503,
                f"no healthy destination available for model {presented!r}",
                err_type="server_error",
            )
        # Policy seam, LIVE after selection: the effective policy is
        # the per-presented-name override when one exists, else the
        # assembled global default (None -> the pass-through
        # default_policy = selection order verbatim). Capability
        # snapshots: per-candidate (identity = base_url) -> derived
        # capability metadata (MIN-window context), forwarded to the
        # policy unmodified (opaque to the seam). The strategy instances
        # come from the CURRENT holder (a reload REBUILDS them -
        # round-robin rotation state resets, limitation).
        capabilities = {
            item.base_url: capability_metadata(
                [_presented_hints(item, presented, current.groups)]
            )
            for item in candidates
        }
        policy = current.selection_policy_overrides.get(
            presented, current.selection_policy
        )
        policy = default_policy if policy is None else policy
        # Health at the seam: the demoted identities (registry
        # predicate - single source of truth) travel with the call so
        # health-aware strategies can rotate within the non-demoted
        # subset. Passed only when non-empty: an empty set is
        # equivalent to None for every strategy (full-set rotation),
        # and the no-evidence call shape is what the seam keeps for
        # three-input policies.
        demoted = frozenset(
            item.base_url
            for item in candidates
            if is_demoted(current.registry, item.base_url)
        )
        candidates = (
            apply_policy(policy, presented, candidates, capabilities, demoted)
            if demoted
            else apply_policy(policy, presented, candidates, capabilities)
        )
        # The admission snapshot freezes AFTER policy resolution: the
        # admitted order is what the request keeps. A reload swap NEVER
        # reaches an admitted request: it completes on its frozen
        # snapshot - the destination-call timeouts included (read from
        # the same snapshot, frozen with the candidate set).
        context = _admission_context(
            presented,
            candidates,
            current.groups,
            current.connect_timeout_seconds,
            current.inference_read_timeout_seconds,
        )
        # One body per admitted candidate: each attempt carries the
        # concrete model ID its own destination serves (a presented
        # name can span destinations with different IDs).
        bodies = [dict(payload, model=model_id) for model_id in context.mapped_models]
        try:
            # The admitted order is the routing order: every candidate
            # rides the failover transport (the snapshot freezes the
            # candidate set).
            return await _route_chat(
                context,
                bodies,
                presented=presented,
                is_stream=bool(payload.get("stream")),
                registry=current.registry,
                transport=transport,
            )
        except RequestSerializationError:
            # The request body cannot be serialized for forwarding (a
            # non-finite number, an overflowing exponent, an
            # unencodable surrogate): a CLIENT input error - sanitized
            # 400, never a raw 500, never a failover (the body is the
            # same for every candidate).
            return _error_response(400, "request body cannot be serialized")
        except AllCandidatesUnreachable as exc:
            # All-down: 503 with the registry's OpenAI-style body -
            # never a fabricated 200/SSE.
            return JSONResponse(status_code=503, content=exc.body)
        except DestinationHTTPError as exc:
            # The destination's authoritative answer: verbatim, no
            # rewrite, no failover.
            return _relay_destination_error(exc.response)
        except DestinationCredentialError:
            # The destination key file became unreadable mid-run
            # (deleted/renamed/empty). LOCAL credential problem - fail
            # closed with 503 (the same "cannot serve this request"
            # family as the two 503 paths; NOT a transport failure, so
            # never 502/504), never a raw 500, and NEVER a failover
            # (failover scope is connect-level only). Generic message:
            # client bodies carry no paths.
            return _error_response(
                503, "destination credentials unavailable", err_type="server_error"
            )
        except (httpx.HTTPError, _ResponseSerializationError) as exc:
            return _destination_error_response(exc)

    return app
