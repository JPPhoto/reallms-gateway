"""Adapter tests: URL convention (registry, additive) + destination-side
client (gateway/adapter.py): send_chat/fetch_models, failover scope,
503 signal, per-candidate keys, secret hygiene, byte-exact stream relay.

Fakes only (httpx.MockTransport / in-process streams) - never a real backend.
"""

from __future__ import annotations

import logging

import httpx
import pytest

from reallms_gateway.gateway.adapter import (
    AdapterError,
    AllCandidatesUnreachable,
    DestinationCredentialError,
    DestinationHTTPError,
    fetch_models,
    send_chat,
)
from reallms_gateway.gateway.registry import (
    Candidate,
    Destination,
    DestinationRegistry,
    all_candidates_failed_body,
)

# -- URL convention: request_url is the OpenAI API root --------------------


def test_declared_candidate_request_url_is_origin_plus_v1():
    reg = DestinationRegistry(
        [Destination(id="main", base_url="http://main.invalid:8082")]
    )
    reg.update_models("http://main.invalid:8082", {"Qwen4-35B-A3B": {}})
    candidates = reg.select_candidates("qwen4", {"qwen4": "qwen4*"})
    assert candidates[0].request_url == "http://main.invalid:8082/v1"


# A merged candidate's request_url is ALWAYS origin + /v1, never
# doubled - pinned in test_gateway_opencode.py
# test_merged_destination_request_url_is_origin_v1_root.


# -- adapter helpers ---------------------------------------------------------


def _candidate(host: str, *, key_file=None, source: str = "d") -> Candidate:
    """A candidate whose request_url is the API root (ends /v1)."""
    dest = Destination(id=source, base_url=f"http://{host}", api_key_file=key_file)
    return Candidate(
        base_url=f"http://{host}",
        request_url=f"http://{host}/v1",
        models={},
        source=source,
        destination=dest,
    )


def _key_file(tmp_path, name: str, content: str):
    path = tmp_path / name
    path.write_text(content)
    return path


async def _collect(stream) -> list:
    out = []
    async for chunk in stream:
        out.append(chunk)
    return out


class _ChunkStream(httpx.AsyncByteStream):
    """Yields fixed byte chunks; optionally raises mid-stream."""

    def __init__(self, chunks, break_after=None, exc=None):
        self._chunks = chunks
        self._break_after = break_after
        self._exc = exc

    async def __aiter__(self):
        for index, chunk in enumerate(self._chunks):
            yield chunk
            if self._break_after is not None and index == self._break_after:
                raise self._exc


def _sse_response(chunks, break_after=None, exc=None) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=_ChunkStream(chunks, break_after, exc),
    )


# -- wire URL convention (no /v1 doubling) -----------------------------------


async def test_send_chat_posts_to_request_url_plus_chat_completions():
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, json={"id": "x", "model": "m"})

    await send_chat(
        [_candidate("dest.invalid")],
        {"model": "m"},
        stream=False,
        transport=httpx.MockTransport(handler),
    )
    assert seen == ["http://dest.invalid/v1/chat/completions"]


async def test_fetch_models_gets_request_url_plus_models():
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, json={"data": [{"id": "m1"}]})

    await fetch_models(
        _candidate("dest.invalid"), transport=httpx.MockTransport(handler)
    )
    assert seen == ["http://dest.invalid/v1/models"]


# -- send_chat happy paths ---------------------------------------------------


async def test_send_chat_non_stream_returns_response_and_serving_candidate():
    def handler(request):
        return httpx.Response(200, json={"id": "cmp-1", "model": "m"})

    first = _candidate("a.invalid")
    response, served = await send_chat(
        [first, _candidate("b.invalid")],
        {"model": "m"},
        stream=False,
        transport=httpx.MockTransport(handler),
    )
    assert isinstance(response, httpx.Response)
    assert response.json()["id"] == "cmp-1"
    assert served is first  # first candidate serves; no failover needed


async def test_send_chat_stream_relays_bytes_verbatim():
    sse = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'

    def handler(request):
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse
        )

    candidate = _candidate("a.invalid")
    stream, served = await send_chat(
        [candidate],
        {"model": "m", "stream": True},
        stream=True,
        transport=httpx.MockTransport(handler),
    )
    chunks = await _collect(stream)
    assert b"".join(chunks) == sse  # byte-for-byte, no re-serialization
    assert served is candidate


async def test_send_chat_stream_is_byte_exact_across_fragments_and_utf8():
    # Fragments split mid-event and mid-UTF-8 codepoint.
    chunks = [b'data: {"c":"', b"\xc3\xa9", b'"}\n\ndata: [DONE]\n\n']
    expected = b"".join(chunks)

    def handler(request):
        return _sse_response(chunks)

    stream, _ = await send_chat(
        [_candidate("a.invalid")],
        {"model": "m", "stream": True},
        stream=True,
        transport=httpx.MockTransport(handler),
    )
    assert b"".join(await _collect(stream)) == expected


# -- failover ON: connect-level only -----------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ConnectError("refused"),
        httpx.ConnectTimeout("connect timed out"),
    ],
)
async def test_send_chat_failover_on_connect_level_failure(exc):
    def handler(request):
        if request.url.host == "a.invalid":
            raise exc
        return httpx.Response(200, json={"id": "from-b"})

    first, second = _candidate("a.invalid"), _candidate("b.invalid")
    response, served = await send_chat(
        [first, second],
        {"model": "m"},
        stream=False,
        transport=httpx.MockTransport(handler),
    )
    assert served is second
    assert response.json()["id"] == "from-b"


# -- failover OFF: everything else propagates verbatim -----------------------


async def test_no_failover_on_read_timeout_after_send():
    attempts = []

    def handler(request):
        attempts.append(request.url.host)
        raise httpx.ReadTimeout("read timed out")

    with pytest.raises(httpx.ReadTimeout):
        await send_chat(
            [_candidate("a.invalid"), _candidate("b.invalid")],
            {"model": "m"},
            stream=False,
            transport=httpx.MockTransport(handler),
        )
    assert attempts == ["a.invalid"]  # never reached b


async def test_no_failover_on_http_status_error():
    attempts = []

    def handler(request):
        attempts.append(request.url.host)
        return httpx.Response(500, json={"error": {"message": "boom"}})

    with pytest.raises(DestinationHTTPError) as excinfo:
        await send_chat(
            [_candidate("a.invalid"), _candidate("b.invalid")],
            {"model": "m"},
            stream=False,
            transport=httpx.MockTransport(handler),
        )
    assert excinfo.value.status_code == 500
    assert attempts == ["a.invalid"]  # authoritative answer, no failover


async def test_no_failover_on_mid_stream_interruption():
    attempts = []

    def handler(request):
        attempts.append(request.url.host)
        return _sse_response(
            [b"data: hello\n\n"], break_after=0, exc=httpx.ReadError("stream broke")
        )

    stream, _ = await send_chat(
        [_candidate("a.invalid"), _candidate("b.invalid")],
        {"model": "m", "stream": True},
        stream=True,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(httpx.ReadError):
        await _collect(stream)
    assert attempts == ["a.invalid"]  # never retried mid-stream


async def test_streaming_error_body_read_failure_releases_client(monkeypatch):
    # A non-2xx streaming response whose ERROR BODY
    # fails to read must still release the client - the leak was
    # aread() raising and skipping client.aclose() (socket lives
    # until GC).
    closed = []

    class _SpyClient(httpx.AsyncClient):
        async def aclose(self):
            closed.append(self)
            await super().aclose()

    monkeypatch.setattr(httpx, "AsyncClient", _SpyClient)

    class _BrokenErrorStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            # async GENERATOR function (the yield makes it one):
            # __aiter__ must return an async iterator, not a
            # coroutine; the first anext raises.
            raise httpx.ReadError("error body unreadable")
            yield b""  # pragma: no cover - unreachable

    def handler(request):
        return httpx.Response(
            500, stream=_BrokenErrorStream(), headers={"content-type": "text/plain"}
        )

    with pytest.raises(httpx.ReadError):
        await send_chat(
            [_candidate("a.invalid")],
            {"model": "m"},
            stream=True,
            transport=httpx.MockTransport(handler),
        )
    assert closed, "client must be released even when the body read fails"


class _RecordingStream(httpx.AsyncByteStream):
    """Chunk plan + aclose recording (the abandonment contract)."""

    def __init__(self, chunks):
        self._chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self):
        self.closed = True


async def test_stream_abandonment_closes_response_and_client(monkeypatch):
    # The "consumed or closed on every path" contract. Pin the
    # ABANDONMENT path: a
    # client that stops consuming mid-stream still gets the response +
    # client closed (httpx client/socket leak regression risk).
    closed_clients = []

    class _SpyClient(httpx.AsyncClient):
        async def aclose(self):
            closed_clients.append(self)
            await super().aclose()

    monkeypatch.setattr(httpx, "AsyncClient", _SpyClient)

    stream_obj = _RecordingStream([b"data: a\n\n", b"data: b\n\n", b"data: [DONE]\n\n"])

    def handler(request):
        return httpx.Response(
            200, stream=stream_obj, headers={"content-type": "text/event-stream"}
        )

    stream, _ = await send_chat(
        [_candidate("a.invalid")],
        {"model": "m", "stream": True},
        stream=True,
        transport=httpx.MockTransport(handler),
    )
    # abandon mid-stream: consume ONE chunk, then close the iterator
    iterator = stream.__aiter__()
    await iterator.__anext__()
    await iterator.aclose()
    assert stream_obj.closed  # the response (and its stream) released
    assert len(closed_clients) == 1  # the client released


# -- all candidates unreachable -> 503 signal --------------------------------


async def test_all_candidates_unreachable_carries_503_body():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(AllCandidatesUnreachable) as excinfo:
        await send_chat(
            [_candidate("a.invalid"), _candidate("b.invalid")],
            {"model": "m"},
            stream=False,
            transport=httpx.MockTransport(handler),
        )
    assert excinfo.value.body == all_candidates_failed_body()


async def test_empty_candidate_list_raises_all_unreachable():
    with pytest.raises(AllCandidatesUnreachable) as excinfo:
        await send_chat([], {"model": "m"}, stream=False)
    assert excinfo.value.body == all_candidates_failed_body()


# -- fetch_models -------------------------------------------------------------


async def test_fetch_models_returns_ids():
    def handler(request):
        return httpx.Response(200, json={"data": [{"id": "m1"}, {"id": "m2"}]})

    ids = await fetch_models(
        _candidate("a.invalid"), transport=httpx.MockTransport(handler)
    )
    assert ids == ["m1", "m2"]


async def test_fetch_models_raises_on_http_status():
    def handler(request):
        return httpx.Response(404, json={"error": {"message": "no"}})

    with pytest.raises(DestinationHTTPError):
        await fetch_models(
            _candidate("a.invalid"), transport=httpx.MockTransport(handler)
        )


@pytest.mark.parametrize(
    "body",
    [
        {"object": "list"},  # dict without "data"
        ["not", "a", "dict"],  # non-dict JSON payload
    ],
)
async def test_fetch_models_rejects_missing_data_list(body):
    # a 200 whose body cannot yield the data[].id list: AdapterError,
    # never a raw ValueError/TypeError escaping into the probe loop
    def handler(request):
        return httpx.Response(200, json=body)

    with pytest.raises(AdapterError, match="'data' list missing"):
        await fetch_models(
            _candidate("a.invalid"), transport=httpx.MockTransport(handler)
        )


async def test_fetch_models_rejects_non_json_body():
    # an HTML error page (proxy/captive portal) behind a 200: the
    # JSON decode failure becomes AdapterError, naming the source
    def handler(request):
        return httpx.Response(
            200,
            content=b"<html>error page</html>",
            headers={"content-type": "text/html"},
        )

    with pytest.raises(
        AdapterError, match=r"malformed models response from http://a.invalid"
    ):
        await fetch_models(
            _candidate("a.invalid"), transport=httpx.MockTransport(handler)
        )


@pytest.mark.parametrize(
    "entry",
    [
        {"name": "no-id-key"},  # dict without a string "id"
        "plain-string",  # not even a dict
    ],
)
async def test_fetch_models_rejects_entry_without_id(entry):
    # one malformed entry aborts the whole list (fail fast, never a
    # partial model set)
    def handler(request):
        return httpx.Response(200, json={"data": [{"id": "good"}, entry]})

    with pytest.raises(AdapterError, match="entry missing 'id'"):
        await fetch_models(
            _candidate("a.invalid"), transport=httpx.MockTransport(handler)
        )


# -- per-candidate API keys ---------------------------------------------------


async def test_api_key_bearer_sent_only_to_own_candidate(tmp_path):
    key_a = _key_file(tmp_path, "a.key", "AAAA\n")
    key_b = _key_file(tmp_path, "b.key", "BBBB\n")
    seen = {}

    def handler(request):
        seen[request.url.host] = request.headers.get("authorization")
        if request.url.host == "a.invalid":
            raise httpx.ConnectError("refused")  # failover to b
        return httpx.Response(200, json={})

    _, served = await send_chat(
        [
            _candidate("a.invalid", key_file=key_a, source="a"),
            _candidate("b.invalid", key_file=key_b, source="b"),
        ],
        {"model": "m"},
        stream=False,
        transport=httpx.MockTransport(handler),
    )
    assert served.source == "b"
    assert seen["a.invalid"] == "Bearer AAAA"  # a's key went only to a
    assert seen["b.invalid"] == "Bearer BBBB"  # b's own key, not a's
    assert "AAAA" not in (seen["b.invalid"] or "")  # never cross-forwarded


async def test_api_key_reads_first_nonblank_line(tmp_path):
    # Convention mirrors config._read_api_key: first nonblank line,
    # no comment handling (a "#" line would BE the key).
    key = _key_file(tmp_path, "k.key", "\n\n  \nSECRET123\nOTHER\n")
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={})

    await send_chat(
        [_candidate("a.invalid", key_file=key)],
        {"model": "m"},
        stream=False,
        transport=httpx.MockTransport(handler),
    )
    assert seen["auth"] == "Bearer SECRET123"


async def test_candidate_without_key_file_sends_no_auth(tmp_path):
    # A destination without a configured key file: no authorization
    # header goes out (the keyless case - merged endpoints and
    # key-less declared destinations alike).
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={})

    dest = Destination(id="fb", base_url="http://fb.invalid")
    candidate = Candidate(
        base_url="http://fb.invalid",
        request_url="http://fb.invalid/v1",
        models={},
        source="fb",
        destination=dest,
    )
    await send_chat(
        [candidate],
        {"model": "m"},
        stream=False,
        transport=httpx.MockTransport(handler),
    )
    assert seen["auth"] is None


async def test_missing_key_file_fails_closed_without_failover(tmp_path):
    # The key file can vanish mid-run (operator key rotation gone
    # wrong). A LOCAL credential problem: fail CLOSED - never a raw
    # OSError escaping to the face, and never a failover to the next
    # candidate (failover scope is connect-level only).
    key = _key_file(tmp_path, "gone.key", "SECRET\n")
    candidate = _candidate("a.invalid", key_file=key, source="a")
    key.unlink()
    contacted = []

    def handler(request):
        contacted.append(request.url.host)
        return httpx.Response(200, json={})

    with pytest.raises(DestinationCredentialError):
        await send_chat(
            [candidate, _candidate("b.invalid")],
            {"model": "m"},
            stream=False,
            transport=httpx.MockTransport(handler),
        )
    # fail-closed: the next candidate is NOT tried, no raw OSError
    assert contacted == []


async def test_blank_key_file_fails_closed(tmp_path):
    # Sibling case: a key file with no nonblank line raises
    # AdapterError from the reader - same fail-closed mapping, same
    # discipline (never an escaping raw error at the face).
    key = _key_file(tmp_path, "blank.key", "\n\n  \n")
    candidate = _candidate("a.invalid", key_file=key, source="a")
    with pytest.raises(DestinationCredentialError):
        await send_chat(
            [candidate],
            {"model": "m"},
            stream=False,
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})),
        )


async def test_secret_absent_from_repr_str_and_logs(tmp_path, caplog):
    key = _key_file(tmp_path, "k.key", "TOP-SECRET-VALUE\n")
    candidate = _candidate("a.invalid", key_file=key)

    def handler(request):
        return httpx.Response(200, json={"data": [{"id": "m"}]})

    caplog.set_level(logging.DEBUG)
    await send_chat(
        [candidate],
        {"model": "m"},
        stream=False,
        transport=httpx.MockTransport(handler),
    )
    await fetch_models(candidate, transport=httpx.MockTransport(handler))
    blob = caplog.text + repr(candidate) + str(candidate) + repr(candidate.destination)
    assert "TOP-SECRET-VALUE" not in blob
