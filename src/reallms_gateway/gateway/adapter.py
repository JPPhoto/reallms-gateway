"""Destination-side client: the bare OpenAI-compatible transport that
the upstream face consumes.

Contract:

- :func:`send_chat` posts the request body to each candidate in the
  given order (already selection-sorted) at
  ``{request_url}/chat/completions``; :func:`fetch_models` GETs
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
- Streaming (``stream=True``) returns an async iterator of the RAW
  response bytes: byte-for-byte relay, NO re-serialization. The
  iterator closes the response and the client when the stream ends or
  is abandoned.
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
from typing import AsyncIterator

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
        super().__init__(
            f"destination returned HTTP {response.status_code}")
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


def _read_key_file(path) -> str:
    """First nonblank line of the key file (llama.cpp convention).
    Blocking: run via :func:`asyncio.to_thread` (off the event loop)."""
    for line in path.read_text().splitlines():
        key = line.strip()
        if key:
            return key
    raise AdapterError(f"key file {path} has no nonblank line")


async def _candidate_key(candidate: Candidate) -> str | None:
    """The candidate's own destination key, read at call time; None
    when the candidate has no key file."""
    destination = candidate.destination
    if destination.api_key_file is None:
        return None
    return await asyncio.to_thread(
        _read_key_file, destination.api_key_file)


def _headers(api_key: str | None) -> dict:
    headers = {"accept": "application/json"}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    return headers


def _new_client(transport: httpx.AsyncBaseTransport | None,
                *, connect_timeout: float | None = None,
                read_timeout: float | None = None) -> httpx.AsyncClient:
    if connect_timeout is None and read_timeout is None:
        timeout: float | httpx.Timeout = DEFAULT_TIMEOUT_SECONDS
    else:
        # httpx requires a default when individual phases are overridden;
        # phases not supplied keep the 60s default (current behavior).
        timeout = httpx.Timeout(
            DEFAULT_TIMEOUT_SECONDS,
            connect=(DEFAULT_TIMEOUT_SECONDS if connect_timeout is None
                     else connect_timeout),
            read=(DEFAULT_TIMEOUT_SECONDS if read_timeout is None
                  else read_timeout))
    return httpx.AsyncClient(
        transport=transport,
        timeout=timeout,
        follow_redirects=False,  # redirects are not followed
    )


async def send_chat(candidates: list[Candidate], body: dict, *,
                    stream: bool,
                    transport: httpx.AsyncBaseTransport | None = None,
                    connect_timeout: float | None = None,
                    read_timeout: float | None = None
                    ) -> tuple[object, Candidate]:
    """POST ``body`` to ``{candidate.request_url}/chat/completions``,
    iterating candidates in the given order (already selection-sorted).

    Returns ``(response, serving_candidate)``: the httpx.Response
    (non-stream) or an async iterator of raw SSE bytes (stream), plus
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
    for candidate in candidates:
        try:
            api_key = await _candidate_key(candidate)
        except (OSError, AdapterError) as exc:
            # The key file can vanish mid-run (key rotation gone wrong)
            # or hold no usable line. Fail CLOSED - a local credential
            # problem is NOT a connect failure, so failover must not
            # skip to the next candidate; the face maps it to a 503
            # with a generic message (no paths in client bodies). The
            # exception message stays server-side.
            raise DestinationCredentialError(
                f"destination key file unreadable: {exc}") from exc
        client = _new_client(transport, connect_timeout=connect_timeout,
                             read_timeout=read_timeout)
        url = candidate.request_url + "/chat/completions"
        try:
            request = client.build_request(
                "POST", url, json=body, headers=_headers(api_key))
            response = await client.send(request, stream=stream)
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
        logger.debug("destination POST %s -> %d",
                    request.url.path, response.status_code)
        if not stream:
            await client.aclose()  # body fully read; safe to release
            return response, candidate
        return _relay(response, client), candidate
    raise AllCandidatesUnreachable(all_candidates_failed_body())


async def _relay(response: httpx.Response,
                 client: httpx.AsyncClient) -> AsyncIterator[bytes]:
    """Raw byte relay: chunks pass through unmodified; the response
    and client close when the stream ends or is abandoned."""
    try:
        async for chunk in response.aiter_bytes():
            yield chunk
    finally:
        await response.aclose()
        await client.aclose()


async def fetch_models(candidate: Candidate, *,
                       transport: httpx.AsyncBaseTransport | None = None
                       ) -> list[str]:
    """GET ``{candidate.request_url}/models``; returns the model id
    list from the OpenAI ``data[].id`` shape (used by the upstream
    face / probing)."""
    api_key = await _candidate_key(candidate)
    async with _new_client(transport) as client:
        response = await client.get(
            candidate.request_url + "/models", headers=_headers(api_key))
    if not response.is_success:
        raise DestinationHTTPError(response)
    logger.debug("destination GET %s -> %d",
                response.request.url.path, response.status_code)
    try:
        payload = response.json()
    except ValueError as exc:
        raise AdapterError(
            f"malformed models response from {candidate.base_url}") from exc
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise AdapterError(
            f"malformed models response from {candidate.base_url}: "
            "'data' list missing")
    ids = []
    for item in entries:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise AdapterError(
                f"malformed models response from {candidate.base_url}: "
                "entry missing 'id'")
        ids.append(item["id"])
    return ids
