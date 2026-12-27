"""Destination-side client: the bare OpenAI-compatible transport that
the upstream face consumes.

Contract:

- :func:`send_chat` posts each candidate's request body to it, in the
  given order (already selection-sorted), at
  ``{request_url}/chat/completions``; ``bodies`` is PARALLEL to
  ``candidates`` (one body per attempt - the caller resolves the
  concrete model ID per candidate); :func:`fetch_models` GETs
  ``{request_url}/models``. ``request_url`` is the OpenAI API root
  (registry URL convention): the adapter appends ONLY ``/models`` or
  ``/chat/completions`` - never another ``/v1`` (no path doubling).
- Failover scope (decided by
  :func:`~reallms_gateway.gateway.registry.failover_eligible`): ONLY
  ``ConnectError``/``ConnectTimeout`` move to the next candidate. Read
  timeouts after send, non-2xx statuses (:class:`DestinationHTTPError`
  carries the destination's authoritative answer for verbatim relay),
  and mid-stream failures propagate and are NEVER failed over. When
  every candidate fails at connect level,
  :class:`AllCandidatesUnreachable` carries the 503 OpenAI-style body
  (:func:`~reallms_gateway.gateway.registry.all_candidates_failed_body`)
  for the transport to return - never a fabricated 200/SSE.
- Streaming (``stream=True``) returns an async iterable of the RAW
  response bytes: byte-for-byte relay, NO re-serialization. Closing
  the relay (explicitly, or when the stream ends / is abandoned)
  releases the response and the client.
- Per-candidate keys: read from ``destination.api_key_file`` (first
  nonblank line, llama.cpp convention) at call time, off the event
  loop. Secrets never enter repr/str/logs and are never sent to a
  candidate other than the one whose file they came from.

Logging discipline: method/path/status only - never keys, prompts, or
response bodies.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterable, AsyncIterator
from typing import cast

import httpx

from reallms_gateway.gateway.registry import (
    Candidate,
    all_candidates_failed_body,
    failover_eligible,
)

logger = logging.getLogger(__name__)
DEFAULT_TIMEOUT_SECONDS = 60.0  # the adapter's fixed default timeout


class AdapterError(Exception):
    """Destination-side contract violation (fail fast)."""


class DestinationHTTPError(AdapterError):
    """Non-2xx from a destination: its authoritative answer, relayed
    verbatim, NEVER failed over. ``response`` is the full httpx.Response
    with the body already read, so the face can return the
    destination's status + body as-is."""

    def __init__(self, response: httpx.Response):
        super().__init__(f"destination returned HTTP {response.status_code}")
        self.response = response
        self.status_code = response.status_code


class AllCandidatesUnreachable(Exception):
    """Every candidate failed at connect level. ``body`` is the 503
    OpenAI-style error body for the face to return."""

    def __init__(self, body: dict):
        super().__init__("all candidates failed to connect")
        self.body = body


class DestinationCredentialError(AdapterError):
    """The candidate's key file cannot be read at call time
    (deleted/renamed mid-run, permissions, no nonblank line). A LOCAL
    credential problem - never a connect-level failover trigger (the
    failover scope is connect-only): fail CLOSED, and the face maps it
    to a 503 with a GENERIC message (client bodies never carry file
    paths)."""


class RequestSerializationError(AdapterError):
    """The request body cannot be serialized for forwarding: a
    non-finite number, an overflowing exponent, or an unencodable
    character (lone surrogate) parses as JSON but fails httpx's
    ``allow_nan=False`` / UTF-8 encoding. A CLIENT input error - the
    face maps it to a sanitized 400, NEVER a failover trigger (the
    body is the same for every candidate) and never a raw 500."""


def _read_key_file(path) -> str:
    """First nonblank line of the key file (llama.cpp convention).

    Read as explicit UTF-8 (never the locale-preferred encoding) and
    the line must be ASCII, so a key file swapped mid-run to content
    that cannot travel as an HTTP header value is refused HERE instead
    of riding the good-content paths: invalid bytes, a byte-order
    mark, or any non-ASCII character raise AdapterError (fail-closed),
    never a raw UnicodeDecodeError and never the key. The file
    CONTENT is never quoted. Blocking: run via :func:`asyncio.to_thread`
    (off the event loop)."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise AdapterError(f"cannot read key file {path}: {exc}") from exc
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise AdapterError(f"key file {path} is not valid UTF-8") from None
    for line in text.splitlines():
        if line.strip():
            key = line.strip()
            if not key.isascii():
                raise AdapterError(
                    f"key in {path} is not encodable as an HTTP header value"
                ) from None
            return key
    raise AdapterError(f"key file {path} has no nonblank line")


async def _candidate_key(candidate: Candidate) -> str | None:
    """The candidate's own destination key, read at call time; None
    when the candidate has no key file. A key-file failure fails
    CLOSED as :class:`DestinationCredentialError` - a local credential
    problem is NOT a connect failure, so failover must not skip to the
    next candidate; the face maps it to a 503 with a generic message
    (no paths in client bodies). The exception message stays
    server-side."""
    path = candidate.destination.api_key_file
    if path is None:
        return None
    try:
        return await asyncio.to_thread(_read_key_file, path)
    except AdapterError as exc:
        raise DestinationCredentialError(
            f"destination key file unreadable: {exc}"
        ) from exc


def _headers(key: str | None) -> dict:
    headers = {"accept": "application/json"}
    if key:
        headers["authorization"] = f"Bearer {key}"
    return headers


def _client(transport, connect_timeout, read_timeout) -> httpx.AsyncClient:
    timeout: float | httpx.Timeout
    if connect_timeout is None and read_timeout is None:
        timeout = DEFAULT_TIMEOUT_SECONDS
    else:
        # httpx requires a default when individual phases are overridden;
        # phases not supplied keep the 60s default (current behavior).
        timeout = httpx.Timeout(
            DEFAULT_TIMEOUT_SECONDS,
            connect=DEFAULT_TIMEOUT_SECONDS
            if connect_timeout is None
            else connect_timeout,
            read=DEFAULT_TIMEOUT_SECONDS if read_timeout is None else read_timeout,
        )
    return httpx.AsyncClient(
        transport=transport, timeout=timeout, follow_redirects=False
    )


async def send_chat(  # noqa: PLR0913 -- the transport/timeout parameters are the injection seam the tests use
    candidates: list[Candidate],
    bodies: list[dict],
    *,
    stream: bool,
    transport: httpx.AsyncBaseTransport | None = None,
    connect_timeout: float | None = None,
    read_timeout: float | None = None,
) -> tuple[httpx.Response | AsyncIterable[bytes], Candidate]:
    """POST each candidate's body to ``{candidate.request_url}/chat/completions``,
    iterating candidates in the given order (already selection-sorted).

    ``bodies`` is PARALLEL to ``candidates`` - one request body per
    attempt: the caller resolves the concrete model ID per candidate
    from that candidate's known model set (a presented name can span
    candidates with DIFFERENT concrete IDs, and every attempt must
    carry the ID its own destination serves).

    Returns ``(response, serving_candidate)``: the httpx.Response
    (non-stream) or an async iterable of raw SSE bytes (stream), plus
    the candidate that actually served it.
    ConnectError/ConnectTimeout move to the next candidate; every
    other failure propagates verbatim (never failover). An empty list
    or all-connect failures raise :class:`AllCandidatesUnreachable`
    carrying the 503 body.

    ``transport`` is injectable for tests (httpx.MockTransport); the
    default is the real network transport.

    ``connect_timeout``/``read_timeout`` (the face wires the config
    knobs): per-phase httpx timeouts; not supplied -> the fixed 60s
    default.
    """
    if not candidates:
        raise AllCandidatesUnreachable(all_candidates_failed_body())
    if len(bodies) != len(candidates):
        raise AdapterError("send_chat requires one body per candidate")
    for candidate, body in zip(candidates, bodies):
        key = await _candidate_key(candidate)
        client = _client(transport, connect_timeout, read_timeout)
        url = candidate.request_url + "/chat/completions"
        try:
            request = client.build_request(
                "POST", url, json=body, headers=_headers(key)
            )
        except ValueError as exc:
            # The body serializes HERE (httpx json=: allow_nan=False,
            # ensure_ascii=False): a non-finite number, an overflowing
            # exponent, or a lone surrogate raises ValueError (which
            # subsumes UnicodeEncodeError). A CLIENT error, never a
            # failover trigger: release the client, let the face map a
            # sanitized 400.
            await client.aclose()
            raise RequestSerializationError() from exc
        try:
            response = await client.send(request, stream=stream)
        except asyncio.CancelledError:
            # Cancellation is a BaseException, so the except below
            # cannot see it: release the client before propagating
            # (never swallow the cancellation, never leak the client).
            await client.aclose()
            raise
        except Exception as exc:
            await client.aclose()
            if failover_eligible(exc):
                continue  # connect-level only: try the next candidate
            raise
        if not response.is_success:
            # Authoritative answer from the destination: never a
            # failover trigger, never a fabricated success.
            try:
                if stream:
                    await response.aread()
                    await response.aclose()
            finally:
                # The client is released EVEN IF the error body fails
                # to read (otherwise the socket lives until GC; the
                # read failure itself still propagates for the face to
                # map).
                await client.aclose()
            raise DestinationHTTPError(response)
        logger.debug(
            "destination POST %s -> %d", request.url.path, response.status_code
        )
        if not stream:
            await client.aclose()  # body fully read; safe to release
            return response, candidate
        return _StreamRelay(response, client), candidate
    raise AllCandidatesUnreachable(all_candidates_failed_body())


class _ShieldedStream(httpx.AsyncByteStream):
    def __init__(self, stream: httpx.AsyncByteStream):
        self._stream = stream
        self._close_task: asyncio.Task[None] | None = None

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self._stream.__aiter__()

    async def aclose(self) -> None:
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._stream.aclose())
        await asyncio.shield(self._close_task)


class _StreamRelay:
    """Async iterable over the destination's raw SSE bytes: chunks pass
    through unmodified. Owns the response + client and releases them
    through an EXPLICIT ``aclose()`` - not a generator ``finally`` -
    so cleanup runs even when the relay is never iterated. A
    never-started async generator skips its ``finally`` entirely, so a
    caller that abandons the stream before the first chunk (or a face
    that never starts the body) would otherwise leak the response +
    client."""

    def __init__(self, response: httpx.Response, client: httpx.AsyncClient):
        self._response = response
        self._client = client
        self._close_task: asyncio.Task[None] | None = None
        self._stream: _ShieldedStream | None = None
        if not response.is_closed:
            # HTTPX closes the stream during iteration and marks the response
            # closed before the underlying async close finishes.
            self._stream = _ShieldedStream(cast(httpx.AsyncByteStream, response.stream))
            response.stream = self._stream

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._response.aiter_bytes():
                yield chunk
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        # A cancelled body iterator can start cleanup. The outer response
        # joins the same task after leaving Starlette's cancellation scope.
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        await asyncio.shield(self._close_task)

    async def _close(self) -> None:
        try:
            try:
                await self._response.aclose()
                if self._stream is not None:
                    await self._stream.aclose()
            finally:
                await self._client.aclose()
        except Exception:  # noqa: BLE001 -- a cleanup failure must preserve the original error
            logger.warning("destination stream cleanup failed")


async def fetch_models(
    candidate: Candidate, *, transport: httpx.AsyncBaseTransport | None = None
) -> list[str]:
    """GET ``{candidate.request_url}/models``; returns the model id
    list from the OpenAI ``data[].id`` shape (used by the upstream
    face / probing)."""
    key = await _candidate_key(candidate)
    async with _client(transport, None, None) as client:
        response = await client.get(
            candidate.request_url + "/models", headers=_headers(key)
        )
    if not response.is_success:
        raise DestinationHTTPError(response)
    logger.debug(
        "destination GET %s -> %d", response.request.url.path, response.status_code
    )
    try:
        payload = response.json()
    except ValueError as exc:
        raise AdapterError(
            f"malformed models response from {candidate.base_url}"
        ) from exc
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise AdapterError(
            f"malformed models response from {candidate.base_url}: 'data' list missing"
        )
    result = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise AdapterError(
                f"malformed models response from {candidate.base_url}: entry missing 'id'"
            )
        result.append(row["id"])
    return result
