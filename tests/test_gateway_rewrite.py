"""Model-field rewrite tests.

The `model` field is rewritten in both directions and in BOTH modes:

- request side: presented name -> destination model ID (first candidate
  whose known model set maps to it, else the passthrough ID);
- response side (non-streaming): parse JSON, rewrite `model`
  destination -> presented, re-serialize - ONLY the model field differs
  from the destination's body;
- response side (streaming): each complete `data:` line's JSON `model`
  is rewritten destination -> presented; `data: [DONE]`, comment lines,
  and non-JSON lines pass through byte-exact.

Everything else stays byte/value faithful. Fakes only (httpx.
MockTransport) - never a real backend.
"""

from __future__ import annotations

import json

import httpx
from httpx import ASGITransport

from reallms_gateway.gateway.registry import (
    Destination,
    DestinationRegistry,
    ingested_origin,
)
from reallms_gateway.gateway.upstream import create_gateway_app

DEST = "http://dest.invalid:8082"

QWEN_PROVIDERS = {
    "p1": {"base_url": f"{DEST}/v1", "models": {"Qwen4-35B-A3B": {"context": 8192}}},
}


def _chat_response(model: str) -> bytes:
    return json.dumps(
        {
            "id": "cmpl-1",
            "object": "chat.completion",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
        }
    ).encode()


def _echo_handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    return httpx.Response(
        200,
        content=_chat_response(body.get("model")),
        headers={"content-type": "application/json"},
    )


def _app(groups, providers, handler, **kwargs):
    """Gateway app: one declared destination + seeded provider models."""
    registry = DestinationRegistry([Destination(id="d1", base_url=DEST)])
    for entry in providers.values():
        registry.update_models(ingested_origin(entry["base_url"]), entry["models"])
    return create_gateway_app(
        registry, groups, transport=httpx.MockTransport(handler), **kwargs
    )


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://gw")


# -- request-side rewrite ---------------------------------------------------------


async def test_request_side_rewrites_presented_to_destination_model():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return _echo_handler(request)

    original = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": "What is 2+2?"}],
        "temperature": 0.5,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "add",
                    "description": "Add numbers",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        "zzz_unknown_but_safe": {"nested": [1, 2, 3]},
    }
    async with _client(_app({"qwen4": "qwen4*"}, QWEN_PROVIDERS, handler)) as client:
        r = await client.post("/v1/chat/completions", json=original)
    assert r.status_code == 200
    forwarded = seen[0]
    # the ONLY rewritten field is `model`
    assert forwarded["model"] == "Qwen4-35B-A3B"
    assert forwarded["messages"] == original["messages"]
    assert forwarded["temperature"] == original["temperature"]
    assert forwarded["tools"] == original["tools"]
    assert forwarded["zzz_unknown_but_safe"] == original["zzz_unknown_but_safe"]
    # and the response `model` is rewritten back (both directions at once)
    assert r.json()["model"] == "qwen4"


async def test_request_side_passthrough_without_mapping():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return _echo_handler(request)

    providers = {"p": {"base_url": f"{DEST}/v1", "models": {"mystery-model": {}}}}
    async with _client(_app({}, providers, handler)) as client:
        r = await client.post(
            "/v1/chat/completions", json={"model": "mystery-model", "messages": []}
        )
    assert r.status_code == 200
    assert seen[0]["model"] == "mystery-model"  # unmapped: own ID


async def test_request_side_first_candidate_in_declared_order_wins():
    seen = []

    def handler(request):
        seen.append((request.url.host, json.loads(request.content)["model"]))
        return _echo_handler(request)

    registry = DestinationRegistry(
        [
            Destination(id="d1", base_url="http://a.invalid:1", priority=0),
            Destination(id="d2", base_url="http://b.invalid:2", priority=1),
        ]
    )
    registry.update_models("http://a.invalid:1", {"A-model": {}})
    registry.update_models("http://b.invalid:2", {"B-model": {}})
    app = create_gateway_app(
        registry, {"shared": "regex:^.*-model$"}, transport=httpx.MockTransport(handler)
    )
    async with _client(app) as client:
        r = await client.post(
            "/v1/chat/completions", json={"model": "shared", "messages": []}
        )
    assert r.status_code == 200
    # Declared order: d1 (priority 0) serves; d2 is never called
    assert seen == [("a.invalid", "A-model")]


async def test_request_side_preserves_non_ascii_content():
    seen = []

    def handler(request):
        seen.append(request.content)
        return _echo_handler(request)

    payload = {"model": "qwen4", "messages": [{"role": "user", "content": "caf\u00e9"}]}
    raw = json.dumps(payload).encode()  # ensure_ascii: b"...caf\\u00e9..."
    async with _client(_app({"qwen4": "qwen4*"}, QWEN_PROVIDERS, handler)) as client:
        r = await client.post(
            "/v1/chat/completions",
            content=raw,
            headers={"content-type": "application/json"},
        )
    assert r.status_code == 200
    forwarded = seen[0]
    # value faithful ...
    assert json.loads(forwarded)["messages"][0]["content"] == "caf\u00e9"
    # ... and re-serialized as raw UTF-8, never re-escaped
    assert b"caf\xc3\xa9" in forwarded


# -- response-side rewrite, non-streaming -----------------------------------------


async def _roundtrip(content: bytes) -> httpx.Response:
    """POST a chat request through the gateway; the destination answers
    with ``content`` bytes. Returns the gateway's response."""

    def handler(request):
        return httpx.Response(
            200, content=content, headers={"content-type": "application/json"}
        )

    async with _client(_app({"qwen4": "qwen4*"}, QWEN_PROVIDERS, handler)) as client:
        return await client.post(
            "/v1/chat/completions", json={"model": "qwen4", "messages": []}
        )


async def test_response_side_rewrites_only_model_field():
    dest_body = {
        "id": "cmpl-9",
        "object": "chat.completion",
        "model": "Qwen4-35B-A3B",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        "zzz_extra": {"kept": True},
    }
    raw_dest = json.dumps(dest_body).encode()
    r = await _roundtrip(raw_dest)
    body = r.json()
    assert body["model"] == "qwen4"
    # EVERYTHING else identical to the destination's body
    assert {k: v for k, v in body.items() if k != "model"} == {
        k: v for k, v in dest_body.items() if k != "model"
    }


async def test_response_side_without_model_field_is_verbatim():
    raw = b'{"id": "x",  "choices": []}'  # quirky spacing, no model field
    r = await _roundtrip(raw)
    # nothing to rewrite: bytes pass through untouched, no re-serialization
    assert r.content == raw


async def test_response_side_non_json_is_verbatim():
    raw = b"not json at all"
    r = await _roundtrip(raw)
    assert r.status_code == 200
    assert r.content == raw


# -- response-side rewrite, streaming ---------------------------------------------


class _ChunkStream(httpx.AsyncByteStream):
    """Fixed chunk plan; one entry per network chunk (may split JSON)."""

    def __init__(self, chunks):
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


def _sse_response(chunks) -> httpx.Response:
    return httpx.Response(
        200, stream=_ChunkStream(chunks), headers={"content-type": "text/event-stream"}
    )


SSE_PLAN = [
    b": keepalive\n\n",
    (
        b'data: {"model": "Qwen4-35B-A3B", "choices": [{"delta": '
        b'{"content": "Hello"}}]}\n\n'
    ),
    b'data: {"choices": [{"delta": {"content": " world"}}]}\n\n',
    b"data: not-json\n\n",
    b"data: [DONE]\n\n",
]


async def _stream_bytes(chunks) -> bytes:
    """Drive a streaming chat request whose destination answers
    ``chunks``; assert the SSE contract and return the raw bytes the
    client received."""

    def handler(request):
        return _sse_response(chunks)

    async with (
        _client(_app({"qwen4": "qwen4*"}, QWEN_PROVIDERS, handler)) as client,
        client.stream(
            "POST",
            "/v1/chat/completions",
            json={"model": "qwen4", "messages": [], "stream": True},
        ) as r,
    ):
        assert r.status_code == 200
        # Substring check (Starlette appends charset)
        assert "text/event-stream" in r.headers["content-type"]
        return b"".join([c async for c in r.aiter_bytes()])


async def test_streaming_rewrites_model_lines_byte_exact_elsewhere():
    raw = await _stream_bytes(SSE_PLAN)
    # comments, model-less JSON, non-JSON, [DONE]: byte-exact
    assert raw.startswith(b": keepalive\n\n")
    assert b'data: {"choices": [{"delta": {"content": " world"}}]}\n\n' in raw
    assert b"data: not-json\n\n" in raw
    assert raw.endswith(b"data: [DONE]\n\n")
    # the model-bearing line: rewritten, nothing else changed
    model_lines = [line for line in raw.split(b"\n") if b'"model"' in line]
    assert len(model_lines) == 1
    assert json.loads(model_lines[0][len(b"data: ") :]) == {
        "model": "qwen4",
        "choices": [{"delta": {"content": "Hello"}}],
    }


async def test_streaming_fragmented_chunks_are_reassembled():
    """Chunks split mid-JSON AND mid-UTF-8 (fragmentation
    discipline): the rewriter buffers at line boundaries."""
    cafe = "caf\u00e9".encode()  # b"caf\xc3\xa9"
    assert cafe[3:4] == b"\xc3"  # the cut really splits the character
    cafe_line = (
        b'data: {"model": "Qwen4-35B-A3B", "choices": [{"delta": '
        b'{"content": "' + cafe + b'"}}]}\n\n'
    )
    full = SSE_PLAN[0] + cafe_line + SSE_PLAN[-1]
    cut_json = full.index(b'"content"') + 4  # mid-token
    cut_utf8 = full.index(cafe) + 4  # mid-character
    fragmented = [full[:cut_json], full[cut_json:cut_utf8], full[cut_utf8:]]
    raw = await _stream_bytes(fragmented)
    expected = (
        SSE_PLAN[0]
        + b"data: "
        + json.dumps(
            {"model": "qwen4", "choices": [{"delta": {"content": "caf\u00e9"}}]},
            ensure_ascii=False,
        ).encode("utf-8")
        + b"\n\n"
        + b"data: [DONE]\n\n"
    )
    assert raw == expected


async def test_streaming_trailing_partial_line_is_verbatim():
    """A stream that ends mid-line: the incomplete line is never parsed -
    it is relayed byte-exact."""
    chunks = [b'data: {"model": "Qwen4-35B-A3B"}\n\ndata: partial-no-nl']
    raw = await _stream_bytes(chunks)
    assert raw == (
        b"data: "
        + json.dumps({"model": "qwen4"}, ensure_ascii=False).encode()
        + b"\n\n"
        + b"data: partial-no-nl"
    )


async def test_streaming_crlf_data_line_preserves_trailing_cr():
    """CRLF line endings: the rewritten data line keeps its ``\\r``
    before the ``\\n`` (the destination's line terminator passes
    through byte-exact); the bare ``\\r\\n`` separator line is
    verbatim."""
    chunks = [b'data: {"model": "Qwen4-35B-A3B"}\r\n\r\n']
    raw = await _stream_bytes(chunks)
    assert raw == (
        b"data: "
        + json.dumps({"model": "qwen4"}, ensure_ascii=False).encode()
        + b"\r\n\r\n"
    )
