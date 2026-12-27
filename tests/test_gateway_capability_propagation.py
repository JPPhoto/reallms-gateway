"""Capability-change propagation tests.

Chained end-to-end pins of the pull-only propagation clauses - no
production code changes. The four clauses:

1. probe scheduler round -> update_models -> per-request /v1/models
   recomputation: the listed view reflects the refetched model set
   (MIN-window capability fields move with it; a hint-less refetch
   OMITS the additive fields instead of nulling them), and the listing
   makes ZERO destination calls (pull-only).
2. Chat-response purity: no capability field appears anywhere
   in non-streaming or streaming chat responses - even though the
   registry carries the hints (the listing shows them).
3. In-flight immunity: a streaming request whose
   registry is mutated MID-CALL (set_health DEAD + update_models on
   the admitted candidate) completes FULLY on the admitted candidate
   (all chunks, byte-exact tail, [DONE]); the NEXT request routes per
   the new registry state (demotion, never exclusion).
4. Shrink: after the context window shrinks, an over-long
   prompt is forwarded UNTRUNCATED; the destination's 400 is relayed
   VERBATIM - byte-identical body, no failover, no client-side
   truncation (the destination records the FULL prompt).

Deterministic: injected fakes + event-driven interleaving (the
controllable stream pauses on an asyncio.Event - no sleep-based
timing). Fakes only - never a real backend.
"""

from __future__ import annotations

import asyncio
import json

import httpx
from gateway_stream_fakes import gated_stream_handler
from test_gateway_probe import _FakeFetch, _scheduler
from test_gateway_rewrite import _chat_response, _sse_response
from test_gateway_upstream import app_for
from test_gateway_wiring import (
    DEST,
    _chat,
    _client,
    _counting_handler,
    _listed,
    _paired_registry,
)

from reallms_gateway.gateway.registry import (
    HEALTH_DEAD,
    CandidateHealth,
    Destination,
    DestinationRegistry,
)
from reallms_gateway.gateway.upstream import create_gateway_app


def _all_keys(obj):
    """Every JSON object key at any depth (capability purity scan)."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield key
            yield from _all_keys(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _all_keys(item)


# -- clause 1: scheduler refetch -> update_models -> listed view ---------------


async def test_probe_refetch_chains_to_listed_view():
    registry = DestinationRegistry([Destination(id="d1", base_url=DEST)])
    registry.update_models(
        DEST,
        {
            "Qwen4-A": {"context": 8192, "reasoning": True},
            "Qwen4-M": {"context": 2048, "reasoning": False},
        },
    )
    handler, contacted = _counting_handler()
    app = create_gateway_app(
        registry, {"qwen4": "qwen4*"}, transport=httpx.MockTransport(handler)
    )
    fetch = _FakeFetch(models=("Qwen4-A", "Qwen4-M"))
    sched = _scheduler(registry, fetch, timeout=1.0, interval=3600.0)

    async with _client(app) as client:
        # stable refetch: the probed set equals the known set
        await sched.probe_round()
        listed = await _listed(client)
        # MIN-window context across the known set; ANY-truthy thinking
        assert listed["qwen4"]["context_window"] == 2048
        assert listed["qwen4"]["thinking"] is True

        # refetch drops the small model: the MIN window moves to the
        # surviving hint - no stale capability leakage
        fetch.models = ["Qwen4-A", "Qwen4-X"]
        await sched.probe_round()
        listed = await _listed(client)
        assert listed["qwen4"]["context_window"] == 8192
        assert listed["qwen4"]["thinking"] is True

        # refetch to a hint-less set: additive fields OMITTED, not nulled
        fetch.models = ["Qwen4-X"]
        await sched.probe_round()
        listed = await _listed(client)
        entry = listed["qwen4"]
        assert "context_window" not in entry
        assert "thinking" not in entry
        # Pull-only: the three listings made ZERO destination calls -
        # the view tracks probe-refreshed registry state, nothing else
        assert contacted == []
    # the scheduler's update_models replaced the known model set
    assert registry.candidates()[0].models == {"Qwen4-X": {}}


# -- clause 2: chat-response purity ---------------------------------------------


async def test_chat_responses_carry_no_capability_fields():
    providers = {
        "p1": {
            "base_url": f"{DEST}/v1",
            "models": {"Qwen4-35B-A3B": {"context": 8192, "reasoning": True}},
        }
    }

    def handler(request):
        body = json.loads(request.content)
        model = body.get("model")
        if body.get("stream"):
            return _sse_response(
                [
                    b'data: {"model": "'
                    + model.encode()
                    + b'", "choices": [{"delta": {"content": "ok"}}]}\n\n',
                    b"data: [DONE]\n\n",
                ]
            )
        return httpx.Response(
            200,
            content=_chat_response(model),
            headers={"content-type": "application/json"},
        )

    app = app_for(providers=providers, handler=handler)
    async with _client(app) as client:
        # non-vacuity: the registry carries the hints - the LISTING shows
        # them; the chat responses must NOT
        listed = await _listed(client)
        assert listed["qwen4"]["context_window"] == 8192
        assert listed["qwen4"]["thinking"] is True
        # non-streaming
        r = await client.post("/v1/chat/completions", json=_chat())
        assert r.status_code == 200
        assert r.json()["model"] == "qwen4"  # rewrite applied: body IS processed
        keys = set(_all_keys(r.json()))
        assert "context_window" not in keys
        assert "thinking" not in keys
        assert b"context_window" not in r.content
        assert b"thinking" not in r.content
        # streaming: no capability field in any SSE chunk JSON either
        async with client.stream(
            "POST", "/v1/chat/completions", json=_chat(stream=True)
        ) as r:
            assert r.status_code == 200
            raw = b"".join([c async for c in r.aiter_bytes()])
        assert raw.endswith(b"data: [DONE]\n\n")
        for line in raw.split(b"\n"):
            if line.startswith(b"data: {"):
                chunk = json.loads(line[len(b"data: ") :])
                assert chunk["model"] == "qwen4"  # model rewrite happened
                keys = set(_all_keys(chunk))
                assert "context_window" not in keys
                assert "thinking" not in keys
        assert b"context_window" not in raw
        assert b"thinking" not in raw


# -- clause 3: behavioral in-flight immunity -------------------------------------


async def test_in_flight_stream_frozen_against_mid_call_change():
    registry, _providers = _paired_registry(
        hints1={"context": 8192, "reasoning": True},
        hints2={"context": 4096, "reasoning": False},
    )
    chunks = [
        b'data: {"model": "Qwen4-A", "choices": [{"delta": {"content": "Hel"}}]}\n\n',
        b'data: {"model": "Qwen4-A", "choices": [{"delta": {"content": "lo"}}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    started, gate = asyncio.Event(), asyncio.Event()
    handler, contacted = gated_stream_handler(chunks, started, gate, "Qwen4-B")

    app = create_gateway_app(
        registry, {"qwen4": "qwen4*"}, transport=httpx.MockTransport(handler)
    )

    async with _client(app) as client:

        async def collect() -> bytes:
            out: list[bytes] = []
            async with client.stream(
                "POST", "/v1/chat/completions", json=_chat(stream=True)
            ) as r:
                assert r.status_code == 200
                async for chunk in r.aiter_bytes():
                    out.append(chunk)
            return b"".join(out)

        task = asyncio.create_task(collect())
        try:
            # the stream is IN FLIGHT: chunk 0 delivered to the client
            # side of the relay, the destination stream paused mid-call
            # (event-driven, no sleep)
            await asyncio.wait_for(started.wait(), timeout=10.0)
            assert contacted == ["d1.invalid"]
            # In-flight immunity: mutate the registry WHILE the request is in
            # flight - the admitted candidate goes probed-down and its
            # known model set changes
            registry.set_health(
                "http://d1.invalid:1", CandidateHealth(state=HEALTH_DEAD, last_seen=9.0)
            )
            registry.update_models("http://d1.invalid:1", {"Qwen4-Z": {}})
            gate.set()
            raw = await asyncio.wait_for(task, timeout=10.0)
        finally:
            if not task.done():
                task.cancel()
        # the in-flight stream COMPLETED FULLY on the admitted candidate:
        # every chunk, model rewritten back, byte-exact tail
        expected = (
            b"data: "
            + json.dumps(
                {"model": "qwen4", "choices": [{"delta": {"content": "Hel"}}]},
                ensure_ascii=False,
            ).encode()
            + b"\n\n"
            + b"data: "
            + json.dumps(
                {"model": "qwen4", "choices": [{"delta": {"content": "lo"}}]},
                ensure_ascii=False,
            ).encode()
            + b"\n\n"
            + b"data: [DONE]\n\n"
        )
        assert raw == expected
        assert raw.endswith(b"data: [DONE]\n\n")
        # the NEXT request reflects the new registry state: d1 is now
        # probed-down -> demoted below d2, never excluded
        r = await client.post("/v1/chat/completions", json=_chat())
        assert r.status_code == 200
        assert r.json()["model"] == "qwen4"
        assert contacted == ["d1.invalid", "d2.invalid"]
        # The entry is still listed - hide needs ALL candidates
        # probed-down; d2 carries no probed-down evidence
        assert set(await _listed(client)) == {"qwen4"}


# -- clause 4: shrink -> untruncated forward, verbatim 400 -----------------------


async def test_shrunk_context_forwards_untruncated_and_relays_400():
    registry, _providers = _paired_registry(
        hints1={"context": 8192}, hints2={"context": 8192}
    )
    # probe-refetch simulation: the backend shrank its context window
    registry.update_models("http://d1.invalid:1", {"Qwen4-A": {"context": 512}})
    error_bytes = (
        b'{"error": {"message": "context length exceeded: '
        b'512", "type": "invalid_request_error", '
        b'"code": 400}}'
    )
    received: list[tuple[str, bytes]] = []

    def handler(request):
        received.append((request.url.host, request.content))
        return httpx.Response(
            400, content=error_bytes, headers={"content-type": "application/json"}
        )

    app = create_gateway_app(
        registry, {"qwen4": "qwen4*"}, transport=httpx.MockTransport(handler)
    )
    prompt = "overlong prompt section. " * 400  # far beyond 512 tokens
    async with _client(app) as client:
        # the shrink is visible in the presented view (MIN window 512)
        listed = await _listed(client)
        assert listed["qwen4"]["context_window"] == 512
        r = await client.post(
            "/v1/chat/completions",
            json=_chat("qwen4", messages=[{"role": "user", "content": prompt}]),
        )
    # No truncation, no failover - the destination's authoritative
    # 400 relayed VERBATIM
    assert r.status_code == 400
    assert r.content == error_bytes
    assert r.headers["content-type"] == "application/json"
    assert len(received) == 1  # d2 never contacted (no failover)
    host, body = received[0]
    assert host == "d1.invalid"
    forwarded = json.loads(body)
    # the FULL prompt reached the destination - byte fidelity wins
    assert forwarded["messages"][0]["content"] == prompt
    assert forwarded["model"] == "Qwen4-A"  # model rewrite, body intact
