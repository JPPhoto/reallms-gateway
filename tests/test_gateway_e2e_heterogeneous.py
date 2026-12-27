"""Heterogeneous E2E: one gateway serving TWO
heterogeneous destinations end-to-end over real sockets.

Deployment:

- a fake **llama.cpp router** (tests/fake_router.py - it serves the
  OpenAI router surface + chat; no lifecycle endpoints);
- a fake **bare endpoint** (the ``BareDestination`` pattern -
  OpenAI-only, NO lifecycle endpoints at all).

Both serve overlapping + distinct model IDs; the ``shared`` model group
spans BOTH destinations (the interesting mapping case).
Destinations are UNIFORM - the gateway has no lifecycle machinery, both
destinations ride the failover transport, and their lifecycle
endpoints (where they exist) are uncalled - pinned by the
zero-lifecycle-hits assertion.

Real sockets throughout: uvicorn on ephemeral loopback ports (the
``serve_asgi`` harness), driven by httpx from the client side. No
sleep-based timing, fakes only, no external network, never the live
backend.
"""

from __future__ import annotations

import json
import socket
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass

import httpx
from fake_router import FakeRouter, FakeRouterServer
from test_gateway_upstream import BareDestination, serve_asgi

from reallms_gateway.gateway.registry import Destination, DestinationRegistry
from reallms_gateway.gateway.upstream import create_gateway_app

# Model groups: ``shared`` spans BOTH destinations (both serve
# Qwen4-35B-A3B); the other two groups pin single-destination routing.
GROUPS = {
    "shared": "qwen4*",
    "llama7": "fake-llama*",
    "bare8": "bare-only*",
}

# Pre-loaded models: chat rides the failover transport, which assumes a
# loaded model - no auto-load (the gateway never manages lifetimes), so
# chat only works when the models start loaded.
_LOADED_MODELS = {"Qwen4-35B-A3B": "loaded", "Fake-Llama-7B": "loaded"}

# SSE chunk plan for the llama.cpp-type streaming test: chunks carry the
# ``model`` field so the chunk model rewrite is observable (FakeRouter's
# own SSE has no model field).
_LLAMA_STREAM_CHUNKS = [
    b'data: {"model": "Qwen4-35B-A3B", "choices": [{"delta": {"content": "hi"}}]}\n\n',
    b"data: [DONE]\n\n",
]


def _dead_port() -> int:
    """A loopback port with NOTHING listening (bind, read the port,
    close): connecting to it is a connection-level refusal (the
    failover trigger), deterministic - no fixed port bound."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@dataclass
class Deployment:
    base_url: str
    fake: FakeRouter
    fake_server: FakeRouterServer
    bare: BareDestination
    ports: dict


@asynccontextmanager
async def _deployment(
    tmp_path,
    *,
    llama_priority: int = 0,
    bare_priority: int = 1,
    llama_dead: bool = False,
    bare_dead: bool = False,
):
    """Two destinations in ONE registry, served on real sockets, behind
    the gateway app. ``*_dead`` leaves a destination unserved (dead
    port) for the failover tests; priorities are the explicit
    precedence the routing tests rely on."""
    fake = FakeRouter(models=dict(_LOADED_MODELS))
    bare = BareDestination()
    fake_server = FakeRouterServer(fake)
    ports: dict = {}
    async with AsyncExitStack() as stack:
        stack.push_async_callback(fake_server.stop)  # inert if never started
        if not llama_dead:
            ports["llama"] = await fake_server.start()
        if not bare_dead:
            ports["bare"] = await stack.enter_async_context(
                serve_asgi(bare, interface="asgi3")
            )
        ports.setdefault("llama", _dead_port())
        ports.setdefault("bare", _dead_port())
        registry = DestinationRegistry(
            [
                Destination(
                    "llamacpp",
                    f"http://127.0.0.1:{ports['llama']}",
                    priority=llama_priority,
                ),
                Destination(
                    "bare1", f"http://127.0.0.1:{ports['bare']}", priority=bare_priority
                ),
            ]
        )
        # The destinations' known model sets are seeded here (the
        # presented view enumerates from registry candidates only).
        registry.update_models(
            f"http://127.0.0.1:{ports['llama']}",
            {
                "Qwen4-35B-A3B": {"context": 8192, "reasoning": True},
                "Fake-Llama-7B": {},
            },
        )
        registry.update_models(
            f"http://127.0.0.1:{ports['bare']}",
            {"Qwen4-35B-A3B": {"context": 4096}, "Bare-Only-8B": {}},
        )
        app = create_gateway_app(registry, GROUPS)
        async with serve_asgi(app) as gw_port:
            yield Deployment(
                base_url=f"http://127.0.0.1:{gw_port}",
                fake=fake,
                fake_server=fake_server,
                bare=bare,
                ports=ports,
            )


def _client(dep: Deployment) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=dep.base_url, timeout=httpx.Timeout(30, connect=5)
    )


def _chats(requests: list) -> list:
    """Chat records from either fake: FakeRouter's RecordedRequest
    objects (.path) and BareDestination's dicts (["path"])."""
    return [
        r
        for r in requests
        if (r.path if not isinstance(r, dict) else r["path"]) == "/v1/chat/completions"
    ]


async def test_non_streaming_chat_served_by_llama_cpp_type_destination(tmp_path):
    """Non-streaming chat routed to the llama.cpp-type destination:
    completes; the response rewrite presents the group name."""
    async with _deployment(tmp_path) as dep:
        async with _client(dep) as client:
            r = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "shared",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
        assert r.status_code == 200
        body = r.json()
        assert body["model"] == "shared"  # rewrite: destination -> presented
        assert body["choices"][0]["message"]["content"] == "ok"
        # the destination received the MAPPED model ID (request side)
        chats = _chats(dep.fake.requests)
        assert len(chats) == 1
        assert chats[0].json["model"] == "Qwen4-35B-A3B"
        # no cross-contamination: the bare destination saw nothing
        assert dep.bare.requests == []


async def test_streaming_chat_served_by_bare_destination_rewrites_chunks(tmp_path):
    """Streaming chat routed to the bare destination: SSE chunks relayed
    with the ``model`` field rewritten in every chunk; ``data: [DONE]``
    byte-exact."""
    async with _deployment(tmp_path) as dep:
        async with (
            _client(dep) as client,
            client.stream(
                "POST",
                "/v1/chat/completions",
                json={"model": "bare8", "messages": [], "stream": True},
            ) as r,
        ):
            assert r.status_code == 200
            raw = b"".join([c async for c in r.aiter_bytes()])
        # [DONE] passes through byte-exact (never parsed)
        assert raw.endswith(b"data: [DONE]\n\n")
        data_lines = [line for line in raw.split(b"\n") if line.startswith(b"data: {")]
        assert data_lines
        for line in data_lines:
            obj = json.loads(line[len(b"data: ") :])
            assert obj["model"] == "bare8"  # model rewrite inside chunks
            assert obj["choices"][0]["delta"]["content"] == "Hi"
        chats = _chats(dep.bare.requests)
        assert len(chats) == 1
        assert chats[0]["json"]["model"] == "Bare-Only-8B"
        assert dep.fake.requests == []


async def test_mixed_modes_across_destinations_no_cross_contamination(tmp_path):
    """Both request modes across both destinations in ONE run: each
    response is rewritten to its own presented name; each destination
    receives only its own mapped requests."""
    async with _deployment(tmp_path) as dep:
        dep.fake_server.stream_chunks = _LLAMA_STREAM_CHUNKS
        async with _client(dep) as client:
            # non-streaming -> llama.cpp-type destination (shared, declared
            # order: llamacpp first at priority 0)
            r = await client.post(
                "/v1/chat/completions", json={"model": "shared", "messages": []}
            )
            assert r.status_code == 200
            assert r.json()["model"] == "shared"
            # streaming -> llama.cpp-type destination (shared)
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={"model": "shared", "messages": [], "stream": True},
            ) as r:
                assert r.status_code == 200
                llama_raw = b"".join([c async for c in r.aiter_bytes()])
            assert llama_raw.endswith(b"data: [DONE]\n\n")
            for line in llama_raw.split(b"\n"):
                if line.startswith(b"data: {"):
                    obj = json.loads(line[len(b"data: ") :])
                    assert obj["model"] == "shared"
                    assert obj["choices"][0]["delta"]["content"] == "hi"
            # streaming -> bare destination (bare8)
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={"model": "bare8", "messages": [], "stream": True},
            ) as r:
                assert r.status_code == 200
                bare_raw = b"".join([c async for c in r.aiter_bytes()])
            assert bare_raw.endswith(b"data: [DONE]\n\n")
            for line in bare_raw.split(b"\n"):
                if line.startswith(b"data: {"):
                    obj = json.loads(line[len(b"data: ") :])
                    assert obj["model"] == "bare8"
                    assert obj["choices"][0]["delta"]["content"] == "Hi"
            # non-streaming -> bare destination (bare8)
            r = await client.post(
                "/v1/chat/completions", json={"model": "bare8", "messages": []}
            )
            assert r.status_code == 200
            assert r.json()["model"] == "bare8"
        # no cross-contamination: llama.cpp-type saw exactly the two
        # shared chats with the mapped ID; bare saw exactly the two
        # bare8 chats with the mapped ID
        llama_chats = _chats(dep.fake.requests)
        assert len(llama_chats) == 2
        assert all(c.json["model"] == "Qwen4-35B-A3B" for c in llama_chats)
        bare_chats = _chats(dep.bare.requests)
        assert len(bare_chats) == 2
        assert all(c["json"]["model"] == "Bare-Only-8B" for c in bare_chats)


async def test_group_spanning_both_destinations_listed_and_routes_to_each(tmp_path):
    """A presented name spanning both destinations is listed in
    /v1/models and routes successfully to each candidate per the
    explicit precedence in the test config (priority swap)."""
    async with _deployment(tmp_path, llama_priority=0, bare_priority=1) as dep:
        async with _client(dep) as client:
            r = await client.get("/v1/models")
            assert r.status_code == 200
            listed = {m["id"]: m for m in r.json()["data"]}
            assert {"shared", "llama7", "bare8"} <= set(listed)
            # MIN-window capability across the spanning candidates
            # (8192 on llamacpp, 4096 on bare1)
            assert listed["shared"]["context_window"] == 4096
            # Declared order: llamacpp first -> shared routes to the
            # llama.cpp-type destination
            r = await client.post(
                "/v1/chat/completions", json={"model": "shared", "messages": []}
            )
            assert r.status_code == 200
            assert r.json()["model"] == "shared"
        assert len(_chats(dep.fake.requests)) == 1
        assert dep.bare.requests == []
    # explicit precedence flip: bare1 first -> the SAME presented name
    # routes to the bare destination instead
    async with _deployment(tmp_path, llama_priority=1, bare_priority=0) as dep2:
        async with _client(dep2) as client:
            r = await client.post(
                "/v1/chat/completions", json={"model": "shared", "messages": []}
            )
        assert r.status_code == 200
        assert r.json()["model"] == "shared"
        chats = _chats(dep2.bare.requests)
        assert len(chats) == 1
        assert chats[0]["json"]["model"] == "Qwen4-35B-A3B"
        assert dep2.fake.requests == []


async def test_bare_destination_served_without_lifecycle_and_zero_lifecycle_hits(
    tmp_path,
):
    """Both destinations - the llama.cpp-type fake (it serves only the
    router surface + chat) and the bare fake (no lifecycle endpoints
    at all) - are served through the failover
    transport and NEVER receive a lifecycle
    call: the gateway
    has no lifecycle machinery at all (backends and users own model
    lifetimes). Pinned by the zero-lifecycle-hits assertion."""
    async with _deployment(tmp_path) as dep:
        dep.fake_server.stream_chunks = _LLAMA_STREAM_CHUNKS
        async with _client(dep) as client:
            # exercise BOTH modes against BOTH destinations so the
            # lifecycle-hit assertion has teeth
            for model in ("shared", "bare8"):
                r = await client.post(
                    "/v1/chat/completions", json={"model": model, "messages": []}
                )
                assert r.status_code == 200
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={"model": model, "messages": [], "stream": True},
                ) as r:
                    assert r.status_code == 200
                    await r.aread()
        # the bare destination received CHATS ONLY from the gateway.
        assert dep.bare.requests
        assert all(r["path"] == "/v1/chat/completions" for r in dep.bare.requests)
        # the llama.cpp-type fake recorded traffic - and NONE of it is a
        # lifecycle endpoint (stack-less in this family: the
        # transport never probes)
        assert dep.fake.requests
        assert all(q.path == "/v1/chat/completions" for q in dep.fake.requests)
        assert all(q.method == "POST" for q in dep.fake.requests)


async def test_connection_failover_when_first_candidate_dead(tmp_path):
    """Connection-level failover end-to-end: the first candidate's port
    is dead (nothing listening); the request completes via the second
    candidate - no 503."""
    async with _deployment(tmp_path, llama_dead=True) as dep:
        async with _client(dep) as client:
            r = await client.post(
                "/v1/chat/completions", json={"model": "shared", "messages": []}
            )
        assert r.status_code == 200  # never a 503 while one candidate lives
        assert r.json()["model"] == "shared"
        # served by the bare destination with the mapped model ID
        chats = _chats(dep.bare.requests)
        assert len(chats) == 1
        assert chats[0]["json"]["model"] == "Qwen4-35B-A3B"


async def test_503_only_when_both_candidates_dead(tmp_path):
    """503 ONLY when both candidates are dead - in both request modes,
    never a fabricated 200/SSE."""
    async with (
        _deployment(tmp_path, llama_dead=True, bare_dead=True) as dep,
        _client(dep) as client,
    ):
        r = await client.post(
            "/v1/chat/completions", json={"model": "shared", "messages": []}
        )
        assert r.status_code == 503
        body = r.json()
        assert body["error"]["code"] == "all_candidates_unreachable"
        assert body["error"]["type"] == "server_error"
        # streaming mode: same 503 body, never a fabricated SSE
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json={"model": "shared", "messages": [], "stream": True},
        ) as r:
            assert r.status_code == 503
            raw = await r.aread()
        assert json.loads(raw)["error"]["code"] == "all_candidates_unreachable"
