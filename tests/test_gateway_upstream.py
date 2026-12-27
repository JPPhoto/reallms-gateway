"""Upstream-face tests: /v1/models presented view (degradation +
capability fields), credential surface (global key + per-model
overrides, constant-time compare, secret hygiene, key separation),
all-connect-fail 503 + verbatim destination relay, timeout wiring, and
the end-to-end degradation test (a bare destination WITHOUT lifecycle
endpoints, real sockets, mixed streaming, model-group mapping
observable from the client side).

Fakes only - never a real backend.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
from contextlib import asynccontextmanager
from typing import ClassVar

import httpx
import pytest
import uvicorn
from asgi_body import read_asgi_body
from httpx import ASGITransport
from starlette.requests import ClientDisconnect, Request
from test_gateway_mapping import MINIMAL
from test_gateway_mapping import write_config as write_base_config

from reallms_gateway.config import ConfigError, load_config
from reallms_gateway.gateway.adapter import send_chat
from reallms_gateway.gateway.registry import (
    Candidate,
    Destination,
    DestinationRegistry,
    all_candidates_failed_body,
    ingested_origin,
)
from reallms_gateway.gateway.upstream import (
    _host_allowed,
    _is_loopback_host,
    _presented_view,
    create_gateway_app,
)


async def run_until(predicate, *, timeout=3.0):
    """Predicate polling at 1ms; never fixed-sleep timing."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("timed out waiting for condition")
        await asyncio.sleep(0.001)


GATEWAY_KEY = "gw-global-secret"
OVERRIDE_KEY = "gw-override-secret"
DEST_A_KEY = "dest-a-secret"
DEST_B_KEY = "dest-b-secret"

DEST = "http://dest.invalid:8082"
QWEN_PROVIDERS = {
    "p1": {
        "base_url": f"{DEST}/v1",
        "models": {
            "Qwen4-35B-A3B": {"context": 8192, "reasoning": True},
            "plain": {},
        },
    },
}


def _echo_handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    return httpx.Response(
        200,
        content=json.dumps(
            {
                "id": "cmpl-1",
                "object": "chat.completion",
                "model": body.get("model"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
            }
        ).encode(),
        headers={"content-type": "application/json"},
    )


def app_for(
    providers=None, groups=None, *, registry=None, handler=_echo_handler, **kwargs
):
    """Gateway app over the standard single destination + providers."""
    if registry is None:
        registry = DestinationRegistry([Destination(id="d1", base_url=DEST)])
    for entry in (providers if providers is not None else QWEN_PROVIDERS).values():
        registry.update_models(ingested_origin(entry["base_url"]), entry["models"])
    # The presented view enumerates from registry candidates only
    # (the seeded model sets feed it).
    return create_gateway_app(
        registry,
        groups if groups is not None else {"qwen4": "qwen4*"},
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


def client_for(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://gw")


def bearer(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"}


def chat(model: str = "qwen4", **extra) -> dict:
    payload = {"model": model, "messages": [{"role": "user", "content": "hi"}]}
    payload.update(extra)
    return payload


def _assert_fail_closed_503(response, *absent):
    """The fail-closed credential-error shape: a 503 server_error whose
    body leaks NONE of the absent strings (file paths, key content)."""
    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == 503
    assert body["error"]["type"] == "server_error"
    for token in absent:
        assert token not in response.text


# -- config: gateway runtime knobs + credential surface ------------------------


def test_gateway_defaults(tmp_path):
    config = load_config(write_base_config(tmp_path))
    assert config.gateway_connect_timeout_seconds == 5.0
    assert config.gateway_inference_read_timeout_seconds == 7200.0
    assert config.gateway_upstream_api_key is None
    assert config.gateway_model_keys == {}


def test_gateway_timeout_knobs(tmp_path):
    text = (
        MINIMAL
        + """
connect_timeout_seconds = 2.5
inference_read_timeout_seconds = 60
"""
    )
    config = load_config(write_base_config(tmp_path, text))
    assert config.gateway_connect_timeout_seconds == 2.5
    assert config.gateway_inference_read_timeout_seconds == 60.0


def test_gateway_timeout_rejects_non_positive(tmp_path):
    text = MINIMAL + "\nconnect_timeout_seconds = 0\n"
    with pytest.raises(ConfigError, match="connect_timeout_seconds"):
        load_config(write_base_config(tmp_path, text))


def test_gateway_upstream_credentials_loaded(tmp_path):
    (tmp_path / "gw-global.key").write_text("\n\n  global secret \nOTHER\n")
    (tmp_path / "gw-override.key").write_text("override secret\n")
    text = (
        MINIMAL
        + """
[gateway.upstream]
api_key_file = "gw-global.key"

[gateway.upstream.model_keys]
qwen4 = "gw-override.key"
"""
    )
    config = load_config(write_base_config(tmp_path, text))
    # first nonblank line, existing secret discipline
    assert config.gateway_upstream_api_key == "global secret"
    assert config.gateway_model_keys == {"qwen4": "override secret"}
    # secrets excluded from repr/str
    assert "global secret" not in repr(config)
    assert "global secret" not in str(config)
    assert "override secret" not in repr(config)


def test_gateway_upstream_missing_key_file_fails(tmp_path):
    text = (
        MINIMAL
        + """
[gateway.upstream]
api_key_file = "nope.key"
"""
    )
    with pytest.raises(ConfigError, match=r"nope.key"):
        load_config(write_base_config(tmp_path, text))


def test_gateway_upstream_inline_key_rejected(tmp_path):
    # secrets from files only: an inline key is an unknown option
    text = (
        MINIMAL
        + """
[gateway.upstream]
api_key = "inline-secret"
"""
    )
    with pytest.raises(ConfigError, match="api_key"):
        load_config(write_base_config(tmp_path, text))


def test_gateway_non_loopback_keyless_loads_with_warning(tmp_path, caplog):
    # The key is optional for ALL binds and an exposed bind logs a
    # startup WARNING instead of failing.
    (tmp_path / "gw.key").write_text("gw\n")
    (tmp_path / "ov.key").write_text("ov\n")
    base = MINIMAL + 'host = "0.0.0.0"\n'
    # no credential at all -> loads; the exposed bind warns.
    config = load_config(write_base_config(tmp_path, base))
    assert config.gateway_upstream_api_key is None
    assert any(r.levelname == "WARNING" for r in caplog.records)
    # overrides alone are accepted too (the old rule refused them).
    text = base + '\n[gateway.upstream.model_keys]\nqwen4 = "ov.key"\n'
    config = load_config(write_base_config(tmp_path, text))
    assert config.gateway_model_keys == {"qwen4": "ov"}
    # the global key still loads exactly as before.
    text = base + '\n[gateway.upstream]\napi_key_file = "gw.key"\n'
    config = load_config(write_base_config(tmp_path, text))
    assert config.gateway_upstream_api_key == "gw"


# -- /v1/models: presented view ----------------------------------------------------


async def test_models_listing_shape_and_additive_fields():
    app = app_for()
    async with client_for(app) as client:
        r = await client.get("/v1/models")
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "list"
    listed = {m["id"]: m for m in body["data"]}
    # OpenAI model-object shape + documented additive fields where hints
    # exist; absent hints -> the additive fields are omitted
    qwen4 = listed["qwen4"]
    assert qwen4["object"] == "model"
    # Wire contract: the constants are PINNED,
    # not just present - created is a stable 0, owned_by names the
    # gateway (a union view has no per-provider owner)
    assert qwen4["created"] == 0
    assert qwen4["owned_by"] == "reallms-gateway"
    assert qwen4["context_window"] == 8192
    assert qwen4["thinking"] is True
    plain = listed["plain"]
    assert "context_window" not in plain
    assert "thinking" not in plain


async def test_models_union_view_from_candidate_model_sets():
    registry = DestinationRegistry(
        [
            Destination(id="d1", base_url="http://d1.invalid:1", priority=0),
            Destination(id="d2", base_url="http://d2.invalid:2", priority=1),
        ]
    )
    registry.update_models(
        "http://d1.invalid:1", {"Qwen4-35B": {"context": 8192, "reasoning": True}}
    )
    registry.update_models(
        "http://d2.invalid:2", {"qwen4-mini": {}, "standalone": {"context": 4096}}
    )
    app = create_gateway_app(registry, {"qwen4": "qwen4*"})
    async with client_for(app) as client:
        r = await client.get("/v1/models")
    listed = {m["id"]: m for m in r.json()["data"]}
    # union of mapped groups + unmapped passthrough under its own ID
    assert set(listed) == {"qwen4", "standalone"}
    # representative hints: declared order (d1 priority 0 first)
    assert listed["qwen4"]["context_window"] == 8192
    assert listed["qwen4"]["thinking"] is True
    assert listed["standalone"]["context_window"] == 4096
    assert "thinking" not in listed["standalone"]


async def test_models_listed_in_candidate_order_not_ingestion_order():
    # The presented view enumerates from registry candidates
    # ONLY - declaration order, then merged-append order. The old
    # ingestion-order base (providers parameter) is GONE; coverage is
    # IDENTICAL (every provider model seeds a destination model set via
    # attach), only the list ORDER changes deterministically.
    registry = DestinationRegistry(
        [
            Destination(id="d1", base_url="http://d1.invalid:1", priority=0),
            Destination(id="d2", base_url="http://d2.invalid:2", priority=1),
        ]
    )
    # a merged endpoint: appended AFTER the declared ones (merge flow)
    registry.register(Destination(id="m1", base_url="http://m1.invalid:3"))
    # seed order deliberately DIFFERS from candidate order: the OLD
    # view listed m1's models FIRST (seed order).
    registry.update_models("http://m1.invalid:3", {"merge-only": {}})
    registry.update_models("http://d1.invalid:1", {"Qwen4-A": {"context": 8192}})
    registry.update_models("http://d2.invalid:2", {"Qwen4-B": {}})
    app = create_gateway_app(registry, {"qwen4": "qwen4*"})
    async with client_for(app) as client:
        r = await client.get("/v1/models")
    ids = [m["id"] for m in r.json()["data"]]
    # coverage IDENTICAL to the old ingestion-based view ...
    assert set(ids) == {"qwen4", "merge-only"}
    # ... but the order is CANDIDATE order: d1 (priority 0) first, then
    # d2 (same presented name, no new entry), then m1's passthrough.
    assert ids == ["qwen4", "merge-only"]
    listed = {m["id"]: m for m in r.json()["data"]}
    assert listed["qwen4"]["context_window"] == 8192


def _view_one_pass_counts(registry, groups, monkeypatch):
    """Build the presented view, counting the two structural cost
    signals: ``select_candidates`` invocations (the per-name
    scan/copy helper that rebuilds a request snapshot per name) and
    the view's OWN ``map_model`` invocations (per-model mapping work;
    hints bucketed during the same pass are mapped exactly once).
    Returns ``(view, select_calls, map_calls)``."""
    import reallms_gateway.gateway.upstream as upstream_mod

    select_calls = []
    real_select = registry.select_candidates
    monkeypatch.setattr(
        registry,
        "select_candidates",
        lambda *a, **k: (select_calls.append(a), real_select(*a, **k))[1],
    )
    map_calls = []
    real_map = upstream_mod.map_model
    monkeypatch.setattr(
        upstream_mod,
        "map_model",
        lambda *a, **k: (map_calls.append(a), real_map(*a, **k))[1],
    )
    view = _presented_view(registry, groups)
    return view, len(select_calls), len(map_calls)


def _passthrough_registry(name_count: int) -> DestinationRegistry:
    """One destination advertising ``name_count`` distinct model IDs;
    with no groups each ID is its own presented (passthrough) name."""
    registry = DestinationRegistry(
        [Destination(id="d1", base_url="http://d1.invalid:1")]
    )
    registry.update_models(
        "http://d1.invalid:1", {f"model-{i}": {} for i in range(name_count)}
    )
    return registry


def test_view_grouping_is_one_pass_regardless_of_name_count(monkeypatch):
    # The presented view must group models in ONE enumeration pass:
    # no per-name scan/copy of candidate model sets, no per-name hint
    # re-scan. Structural pin (no wall-clock timing), two signals as
    # the presented-name count grows:
    #   - the per-name selection helper is NEVER invoked (0 calls);
    #   - the view's own per-model mapping runs EXACTLY once per model
    #     (hints are bucketed during the same pass).
    _, sel_small, map_small = _view_one_pass_counts(
        _passthrough_registry(5), {}, monkeypatch
    )
    large_view, sel_large, map_large = _view_one_pass_counts(
        _passthrough_registry(200), {}, monkeypatch
    )
    assert sel_small == 0 and sel_large == 0  # no per-name snapshot rebuild
    assert map_small == 5  # each model mapped exactly once ...
    assert map_large == 200  # ... regardless of the name count
    assert len(large_view) == 200  # the view stays complete
    assert [m["id"] for m in large_view] == [f"model-{i}" for i in range(200)]


async def test_models_gated_by_global_key_only():
    # listing is gated by the GLOBAL key only when configured;
    # overrides gate chat completions, not the listing
    app = app_for(global_api_key=GATEWAY_KEY, model_keys={"qwen4": OVERRIDE_KEY})
    async with client_for(app) as client:
        r = await client.get("/v1/models")
        assert r.status_code == 401
        r = await client.get("/v1/models", headers=bearer(OVERRIDE_KEY))
        assert r.status_code == 401  # an override is NOT a listing credential
        r = await client.get("/v1/models", headers=bearer(GATEWAY_KEY))
        assert r.status_code == 200
    # overrides configured but NO global key: the listing stays open
    app2 = app_for(model_keys={"qwen4": OVERRIDE_KEY})
    async with client_for(app2) as client:
        r = await client.get("/v1/models")
        assert r.status_code == 200


# -- credential surface: chat auth matrix ------------------------------------------


async def test_no_keys_configured_is_unauthenticated():
    app = app_for()
    async with client_for(app) as client:
        r = await client.post("/v1/chat/completions", json=chat())
        assert r.status_code == 200
        r = await client.get("/v1/models")
        assert r.status_code == 200


async def test_global_key_matrix():
    app = app_for(global_api_key=GATEWAY_KEY)
    async with client_for(app) as client:
        r = await client.post("/v1/chat/completions", json=chat())
        assert r.status_code == 401  # missing credential
        r = await client.post(
            "/v1/chat/completions", json=chat(), headers=bearer("wrong-key")
        )
        assert r.status_code == 401  # invalid credential
        r = await client.post(  # no Bearer scheme
            "/v1/chat/completions", json=chat(), headers={"Authorization": GATEWAY_KEY}
        )
        assert r.status_code == 401
        r = await client.post(
            "/v1/chat/completions", json=chat(), headers=bearer(GATEWAY_KEY)
        )
        assert r.status_code == 200


async def test_override_replaces_global_key():
    app = app_for(global_api_key=GATEWAY_KEY, model_keys={"qwen4": OVERRIDE_KEY})
    async with client_for(app) as client:
        # overridden model: the global key is NOT valid for it
        r = await client.post(
            "/v1/chat/completions", json=chat(), headers=bearer(GATEWAY_KEY)
        )
        assert r.status_code == 401
        r = await client.post("/v1/chat/completions", json=chat())
        assert r.status_code == 401
        r = await client.post(
            "/v1/chat/completions", json=chat(), headers=bearer(OVERRIDE_KEY)
        )
        assert r.status_code == 200
        # model WITHOUT an override: the global key is valid there;
        # the override key is not
        other = chat("plain")
        r = await client.post(
            "/v1/chat/completions", json=other, headers=bearer(GATEWAY_KEY)
        )
        assert r.status_code == 200
        r = await client.post(
            "/v1/chat/completions", json=other, headers=bearer(OVERRIDE_KEY)
        )
        assert r.status_code == 401


async def test_401_body_shape():
    app = app_for(global_api_key=GATEWAY_KEY)
    async with client_for(app) as client:
        r = await client.post("/v1/chat/completions", json=chat())
    assert r.status_code == 401
    # Error-body shape mirrored exactly
    assert r.json() == {
        "error": {
            "code": 401,
            "message": "missing or invalid API key",
            "type": "authentication_error",
        }
    }


async def test_constant_time_bytes_compare(monkeypatch):
    calls = []
    real = hmac.compare_digest

    def spy(a, b):
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(hmac, "compare_digest", spy)
    app = app_for(global_api_key=GATEWAY_KEY)
    async with client_for(app) as client:
        # non-ASCII wire bytes: a clean 401, never a 500 (pin:
        # compare_digest on non-ASCII str raises TypeError)
        r = await client.post(
            "/v1/chat/completions",
            json=chat(),
            headers={"Authorization": b"Bearer caf\xc3\xa9"},
        )
        assert r.status_code == 401
    assert calls  # the constant-time compare is actually used
    assert all(isinstance(a, bytes) and isinstance(b, bytes) for a, b in calls)


async def test_secrets_absent_from_logs(caplog):
    app = app_for(global_api_key=GATEWAY_KEY, model_keys={"qwen4": OVERRIDE_KEY})
    caplog.set_level(logging.DEBUG)
    async with client_for(app) as client:
        r = await client.post(
            "/v1/chat/completions", json=chat(), headers=bearer(OVERRIDE_KEY)
        )
        assert r.status_code == 200
    text = caplog.text
    assert GATEWAY_KEY not in text
    assert OVERRIDE_KEY not in text


# -- key separation -----------------------------------------------------------


async def test_destination_keys_not_cross_forwarded(tmp_path):
    (tmp_path / "dest-a.key").write_text(f"{DEST_A_KEY}\n")
    (tmp_path / "dest-b.key").write_text(f"{DEST_B_KEY}\n")
    registry = DestinationRegistry(
        [
            Destination(
                id="a",
                base_url="http://a.invalid:1",
                priority=0,
                api_key_file=tmp_path / "dest-a.key",
            ),
            Destination(
                id="b",
                base_url="http://b.invalid:2",
                priority=1,
                api_key_file=tmp_path / "dest-b.key",
            ),
        ]
    )
    registry.update_models("http://a.invalid:1", {"m1": {}})
    registry.update_models("http://b.invalid:2", {"m1": {}})
    seen = []

    def handler(request):
        seen.append(dict(request.headers))
        if request.url.host == "a.invalid":
            # connect-level failure -> failover to candidate b
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(
            200,
            content=json.dumps(
                {"id": "c", "object": "chat.completion", "model": "m1", "choices": []}
            ).encode(),
            headers={"content-type": "application/json"},
        )

    app = create_gateway_app(
        registry, {}, global_api_key=GATEWAY_KEY, transport=httpx.MockTransport(handler)
    )
    async with client_for(app) as client:
        r = await client.post(
            "/v1/chat/completions", json=chat("m1"), headers=bearer(GATEWAY_KEY)
        )
    assert r.status_code == 200
    assert len(seen) == 2
    # each destination received ITS OWN key only - never the frontend key,
    # never the other destination's key
    assert seen[0]["authorization"] == f"Bearer {DEST_A_KEY}"
    assert seen[1]["authorization"] == f"Bearer {DEST_B_KEY}"
    assert GATEWAY_KEY not in str(seen)
    # and no destination key leaks into the upstream response
    assert DEST_A_KEY.encode() not in r.content
    assert DEST_B_KEY.encode() not in r.content


# -- 503 + verbatim destination relay ----------------------------------------------


def _refused(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


async def test_all_candidates_unreachable_is_503():
    app = app_for(handler=_refused)
    async with client_for(app) as client:
        r = await client.post("/v1/chat/completions", json=chat())
        assert r.status_code == 503
        # the registry's 503 body, never a fabricated success
        assert r.json() == all_candidates_failed_body()
        # stream mode: 503 JSON, never a fabricated 200/SSE
        r2 = await client.post("/v1/chat/completions", json=chat(stream=True))
        assert r2.status_code == 503
        assert "text/event-stream" not in r2.headers.get("content-type", "")
        assert r2.json() == all_candidates_failed_body()


async def test_unknown_model_is_still_attempted_then_503():
    # A chat request naming a model no candidate serves is still
    # attempted; with no destination accepting it -> 503 (never 200)
    app = app_for()
    async with client_for(app) as client:
        r = await client.post("/v1/chat/completions", json=chat("nosuchmodel"))
    assert r.status_code == 503
    assert r.json() == all_candidates_failed_body()


ERROR_BYTES = (
    b'{"error": {"message": "rate limited", "type": "rate_limit_error", "code": 429}}'
)


async def test_destination_http_error_relayed_verbatim():
    def limited(request):
        return httpx.Response(
            429, content=ERROR_BYTES, headers={"content-type": "application/json"}
        )

    app = app_for(handler=limited)
    async with client_for(app) as client:
        r = await client.post("/v1/chat/completions", json=chat())
        assert r.status_code == 429
        # the destination's authoritative answer: status + body verbatim
        assert r.content == ERROR_BYTES
        assert r.headers["content-type"] == "application/json"
        # stream mode: same verbatim relay, no fabricated SSE
        r2 = await client.post("/v1/chat/completions", json=chat(stream=True))
        assert r2.status_code == 429
        assert r2.content == ERROR_BYTES


# -- face-level transport-error mapping --------------------------------------------


async def post_stream_raw(app, payload: dict) -> bytes:
    """POST a streaming chat request, assert 200, return the raw
    response bytes (shared by the stream-termination tests)."""
    async with (
        client_for(app) as client,
        client.stream("POST", "/v1/chat/completions", json=payload) as r,
    ):
        assert r.status_code == 200
        return b"".join([c async for c in r.aiter_bytes()])


def _read_timeout_handler(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("read timed out", request=request)


def _read_error_handler(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadError("connection reset", request=request)


class _FailingStream(httpx.AsyncByteStream):
    """Chunk plan, then a transport failure mid-iteration."""

    def __init__(self, chunks, exc):
        self._chunks = chunks
        self._exc = exc

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk
        raise self._exc


async def test_destination_read_timeout_maps_to_504():
    # A non-connect transport failure is the GATEWAY's own
    # failure to get an answer (never the destination's authoritative
    # answer): mapped to an OpenAI-shaped 504, never an escaping
    # exception (raw ASGI 500 / dead stream)
    app = app_for(handler=_read_timeout_handler)
    async with client_for(app) as client:
        r = await client.post("/v1/chat/completions", json=chat())
    assert r.status_code == 504
    assert r.json() == {
        "error": {
            "code": 504,
            "message": "destination response timed out",
            "type": "server_error",
        }
    }
    # stream mode BEFORE headers: the same mapped error, never a
    # fabricated 200/SSE (send_chat raises before the iterator exists)
    async with client_for(app) as client:
        r2 = await client.post("/v1/chat/completions", json=chat(stream=True))
    assert r2.status_code == 504
    assert r2.json()["error"]["code"] == 504


async def test_destination_transport_error_maps_to_502():
    app = app_for(handler=_read_error_handler)
    async with client_for(app) as client:
        r = await client.post("/v1/chat/completions", json=chat())
    assert r.status_code == 502
    assert r.json() == {
        "error": {
            "code": 502,
            "message": "destination transport failure",
            "type": "server_error",
        }
    }


async def test_mid_stream_transport_failure_terminates_with_error_frame():
    # headers are already sent: the response cannot turn into a JSON
    # error - it terminates with ONE OpenAI-shaped error frame instead
    # of a dead connection (the destination stream fails mid-iteration)
    def failing(request):
        return httpx.Response(
            200,
            stream=_FailingStream(
                [b'data: {"choices": []}\n\n'],
                httpx.ReadTimeout("read timed out", request=request),
            ),
            headers={"content-type": "text/event-stream"},
        )

    app = app_for(handler=failing)
    raw = await post_stream_raw(app, chat(stream=True))
    # the model-less data line relays byte-exact, then the error frame
    data_lines = [ln for ln in raw.split(b"\n") if ln.startswith(b"data: ")]
    assert data_lines[0] == b'data: {"choices": []}'
    frame = json.loads(data_lines[-1][len(b"data: ") :])
    assert frame["error"]["code"] == 504
    assert frame["error"]["type"] == "server_error"


async def test_mid_stream_502_variant_frame_payload():
    # Quality gap note 2: the 502 frame variant shares
    # _transport_error_response with the pinned buffered 502, but the
    # MID-STREAM frame payload for the non-timeout transport error was
    # unpinned - pin it (code + message + type, one frame, after the
    # relayed lines).
    def failing(request):
        return httpx.Response(
            200,
            stream=_FailingStream(
                [b'data: {"choices": []}\n\n'],
                httpx.ReadError("connection reset", request=request),
            ),
            headers={"content-type": "text/event-stream"},
        )

    app = app_for(handler=failing)
    raw = await post_stream_raw(app, chat(stream=True))
    data_lines = [ln for ln in raw.split(b"\n") if ln.startswith(b"data: ")]
    assert data_lines[0] == b'data: {"choices": []}'
    frame = json.loads(data_lines[-1][len(b"data: ") :])
    assert frame["error"] == {
        "code": 502,
        "message": "destination transport failure",
        "type": "server_error",
    }


# -- SSE event-boundary discipline ---------------------------------------------
# A mid-stream failure must leave its error frame at an EVENT boundary:
# a parser dispatches an event on a blank line, so a pending data line
# whose separator never arrived would otherwise JOIN the error payload
# into one undecodable event and the terminal error is lost.


def parse_sse_events(raw: bytes) -> list[bytes]:
    """The event interpretation the assertions use (SSE dispatch rules):
    lines end at LF (a preceding CR belongs to the line terminator), a
    blank line dispatches the pending event, consecutive data fields
    join with LF. Returns each event's joined data payload."""
    events: list[bytes] = []
    fields: list[bytes] = []
    for line in raw.split(b"\n"):
        if line.endswith(b"\r"):
            line = line[:-1]
        if not line:
            if fields:
                events.append(b"\n".join(fields))
                fields = []
            continue
        assert line.startswith(b"data:")
        payload = line[5:]
        if payload.startswith(b" "):
            payload = payload[1:]
        fields.append(payload)
    return events


CHAT_LINE = (
    b'data: {"model": "Qwen4-35B-A3B", "choices": [{"delta": {"content": "hi"}}]}'
)


@pytest.mark.parametrize(
    "chunks",
    [
        pytest.param([CHAT_LINE + b"\n"], id="after-single-LF"),
        pytest.param([CHAT_LINE + b"\r\n"], id="after-CRLF"),
        pytest.param([CHAT_LINE + b"\r\n", b"\r"], id="between-separator-CR-bytes"),
        pytest.param([b'data: {"model": "Qwen4-35B-A3B", "cho'], id="incomplete-line"),
    ],
)
async def test_mid_stream_failure_keeps_error_at_event_boundary(chunks):
    attempts = []

    def failing(request):
        attempts.append(request)
        return httpx.Response(
            200,
            stream=_FailingStream(
                chunks, httpx.ReadTimeout("read timed out", request=request)
            ),
            headers={"content-type": "text/event-stream"},
        )

    app = app_for(handler=failing)
    raw = await post_stream_raw(app, chat(stream=True))
    # Parse EVENTS, not lines: the error must decode on its own. A
    # pending chat event (separator never arrived) must be dispatched
    # first, never merged with the error payload.
    decoded = [json.loads(payload) for payload in parse_sse_events(raw)]
    errors = [item for item in decoded if isinstance(item, dict) and "error" in item]
    assert len(errors) == 1
    assert errors[0]["error"]["code"] == 504
    assert errors[0]["error"]["type"] == "server_error"
    assert b"[DONE]" not in raw  # no fabricated completion
    assert len(attempts) == 1  # no retry


class _DisconnectStream(httpx.AsyncByteStream):
    def __init__(self):
        self.started = False
        self.waiting_for_chunk = asyncio.Event()
        self.disconnect_at_eof = None
        self.close_count = 0
        self.close_error = None

    async def __aiter__(self):
        self.started = True
        yield CHAT_LINE + b"\n\n"
        if self.disconnect_at_eof is not None:
            return
        self.waiting_for_chunk.set()
        await asyncio.Future()

    async def aclose(self):
        if self.disconnect_at_eof is not None:
            self.disconnect_at_eof.set()
        await asyncio.sleep(0)
        self.close_count += 1
        if self.close_error is not None:
            raise self.close_error


@pytest.fixture
def disconnected_app(monkeypatch):
    stream = _DisconnectStream()
    closed_clients = []
    attempts = []

    class _SpyClient(httpx.AsyncClient):
        async def aclose(self):
            await asyncio.sleep(0)
            await super().aclose()
            closed_clients.append(self)

    monkeypatch.setattr(httpx, "AsyncClient", _SpyClient)

    def streaming(request):
        attempts.append(request)
        return httpx.Response(
            200,
            stream=stream,
            headers={"content-type": "text/event-stream"},
        )

    yield app_for(handler=streaming), stream, closed_clients
    assert len(attempts) == 1


async def _call_streaming_app(app, send, disconnect, *, spec_version):
    body = json.dumps(chat(stream=True)).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "POST",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "scheme": "http",
        "query_string": b"",
        "server": ("gw", 80),
        "client": ("127.0.0.1", 123),
        "headers": [(b"host", b"gw"), (b"content-type", b"application/json")],
    }

    async def receive():
        nonlocal body
        if body:
            message = {"type": "http.request", "body": body, "more_body": False}
            body = b""
            return message
        await disconnect.wait()
        return {"type": "http.disconnect"}

    await asyncio.wait_for(app(scope, receive, send), timeout=3)


@pytest.mark.parametrize("body_started", [False, True], ids=["response-start", "body"])
async def test_disconnect_releases_destination(disconnected_app, body_started):
    app, stream, clients = disconnected_app
    disconnect = stream.waiting_for_chunk if body_started else asyncio.Event()
    sent = []

    async def send(message):
        sent.append(message["type"])
        if not body_started:
            disconnect.set()
            await asyncio.Future()

    await _call_streaming_app(app, send, disconnect, spec_version="2.3")
    assert sent[0] == "http.response.start"
    assert ("http.response.body" in sent) is body_started
    assert stream.started is body_started
    assert stream.close_count == 1
    assert len(clients) == 1 and clients[0].is_closed


async def test_disconnect_during_httpx_eof_close(disconnected_app):
    app, stream, clients = disconnected_app
    stream.disconnect_at_eof = asyncio.Event()

    async def send(message):
        pass

    await _call_streaming_app(app, send, stream.disconnect_at_eof, spec_version="2.3")
    assert stream.close_count == 1
    assert len(clients) == 1 and clients[0].is_closed


async def test_send_failure_survives_destination_close_error(disconnected_app):
    app, stream, clients = disconnected_app
    stream.close_error = httpx.CloseError("destination close failed")
    disconnected = OSError("client disconnected")

    async def send(message):
        assert message["type"] == "http.response.start"
        raise disconnected

    with pytest.raises((ClientDisconnect, OSError, ExceptionGroup)) as raised:
        await _call_streaming_app(app, send, asyncio.Event(), spec_version="2.4")
    if isinstance(raised.value, ClientDisconnect):
        assert raised.value.__context__ is disconnected
    elif isinstance(raised.value, ExceptionGroup):
        # Older Starlette uses a task group for ASGI 2.4 too.
        assert raised.value.exceptions == (disconnected,)
    else:
        assert raised.value is disconnected
    assert not stream.started
    assert stream.close_count == 1
    assert len(clients) == 1 and clients[0].is_closed


# -- serialization discipline (request + response) -----------------------------
# The request body is re-serialized for the destination (httpx json=
# uses allow_nan=False, ensure_ascii=False): non-finite numbers,
# overflowing exponents, and lone surrogates parse fine but FAIL to
# encode. That failure is a CLIENT input error (sanitized 400), never
# a raw 500 and never a failover trigger. A response carrying an
# unencodable field must not crash the rewrite either.


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(b'{"model": "qwen4", "x": NaN}', id="nan"),
        pytest.param(b'{"model": "qwen4", "x": Infinity}', id="infinity"),
        pytest.param(b'{"model": "qwen4", "x": 1e400}', id="overflow-exponent"),
        pytest.param(
            b'{"model": "qwen4", "nest": {"s": "\\ud800"}}', id="lone-surrogate"
        ),
    ],
)
async def test_unserializable_request_body_maps_to_400(raw):
    # Zero outbound sends: the refusal happens at the encoding
    # boundary, BEFORE any destination call.
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"id": "x", "model": "qwen4"})

    app = app_for(handler=handler)
    async with client_for(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            content=raw,
            headers={"content-type": "application/json"},
        )
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"
    assert seen == []


async def test_stream_must_be_boolean():
    # A string-valued stream ("false") is truthy and would select
    # streaming; a non-boolean stream is a client error (400), never
    # silently reinterpreted.
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"id": "x", "model": "qwen4"})

    app = app_for(handler=handler)
    for raw in (
        b'{"model": "qwen4", "stream": "false"}',
        b'{"model": "qwen4", "stream": "true"}',
        b'{"model": "qwen4", "stream": 1}',
    ):
        async with client_for(app) as client:
            r = await client.post(
                "/v1/chat/completions",
                content=raw,
                headers={"content-type": "application/json"},
            )
        assert r.status_code == 400, raw
    assert seen == []


async def test_unencodable_response_field_non_stream_survives():
    # A destination reply with a model + a lone-surrogate field: the
    # rewrite re-serializes, so an unencodable field must not raise
    # UnicodeEncodeError (raw 500). Safe encoding keeps it decodable.
    def handler(request):
        return httpx.Response(
            200,
            content=b'{"model": "qwen4", "field": "\\ud800"}',
            headers={"content-type": "application/json"},
        )

    app = app_for(handler=handler)
    async with client_for(app) as client:
        r = await client.post("/v1/chat/completions", json=chat())
    assert r.status_code == 200
    body = r.json()  # decodable JSON
    assert body["model"] == "qwen4"  # rewritten to the presented name


async def test_unencodable_sse_field_stream_survives():
    # Streaming: an unencodable SSE field must not crash the relay
    # mid-stream; the stream completes and every data line decodes.
    def handler(request):
        return httpx.Response(
            200,
            content=b'data: {"model": "qwen4", "field": "\\ud800"}\n\ndata: [DONE]\n\n',
            headers={"content-type": "text/event-stream"},
        )

    app = app_for(handler=handler)
    raw = await post_stream_raw(app, chat(stream=True))
    assert b"[DONE]" in raw  # the stream ran to completion
    for line in raw.split(b"\n"):
        if line.startswith(b"data:"):
            payload = line[len(b"data:") :].strip()
            if payload and payload != b"[DONE]":
                json.loads(payload)  # every data line decodes


async def test_valid_non_ascii_response_round_trips_raw():
    # Guard: the unencodable-field fallback must NOT escape valid
    # non-ASCII - normal text stays byte-faithful (raw UTF-8).
    def handler(request):
        return httpx.Response(
            200,
            content='{"model": "qwen4", "field": "café 中文"}'.encode(),
            headers={"content-type": "application/json"},
        )

    app = app_for(handler=handler)
    async with client_for(app) as client:
        r = await client.post("/v1/chat/completions", json=chat())
    assert r.status_code == 200
    assert "café".encode() in r.content  # raw UTF-8, not \u-escaped
    assert r.json()["field"] == "café 中文"


def _reject_non_json_number(value):
    raise AssertionError(f"non-JSON numeric token: {value}")


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize("finite", [False, True], ids=["overflow", "finite"])
async def test_response_rewrite_never_emits_non_finite_numbers(stream, finite):
    score = b"1e300" if finite else b"1e400"
    body = b'{"model": "Qwen4-35B-A3B", "nested": [{"score": ' + score + b"}]}"
    error = {
        "error": {
            "code": 502,
            "message": "destination response cannot be serialized",
            "type": "server_error",
        }
    }
    attempts = []

    def handler(request):
        attempts.append(request.url.host)
        if not stream:
            return httpx.Response(200, content=body)
        chunks = [CHAT_LINE + b"\n\n", b"data: " + body + b"\n\ndata: [DONE]\n\n"]
        return httpx.Response(200, stream=_FixedStream(chunks))

    registry = DestinationRegistry(
        [
            Destination(id="d1", base_url=DEST),
            Destination(id="d2", base_url="http://other.invalid"),
        ]
    )
    registry.update_models(
        ingested_origin("http://other.invalid"), {"Qwen4-35B-A3B": {}}
    )
    app = app_for(registry=registry, handler=handler)
    expected = {"model": "qwen4", "nested": [{"score": 1e300}]}
    if stream:
        raw = await post_stream_raw(app, chat(stream=True))
        first, second, *rest = parse_sse_events(raw)
        assert (
            json.loads(first, parse_constant=_reject_non_json_number)["model"]
            == "qwen4"
        )
        decoded = json.loads(second, parse_constant=_reject_non_json_number)
        assert decoded == (expected if finite else error)
        assert rest == ([b"[DONE]"] if finite else [])
    else:
        async with client_for(app) as client:
            response = await client.post("/v1/chat/completions", json=chat())
        decoded = response.json(parse_constant=_reject_non_json_number)
        assert decoded == (expected if finite else error)
        assert response.status_code == (200 if finite else 502)
    assert attempts == ["dest.invalid"]


async def test_unknown_route_is_404():
    # Wire contract: unknown routes -> 404. Framework-
    # provided behavior, now pinned against the gateway's OWN face.
    app = app_for()
    async with client_for(app) as client:
        r = await client.get("/v1/unknown")
    assert r.status_code == 404


async def test_wrong_method_is_405():
    # Wire contract: known path + wrong method -> 405 (both faces).
    app = app_for()
    async with client_for(app) as client:
        r1 = await client.put("/v1/models")
        r2 = await client.post("/v1/models")
        r3 = await client.get("/v1/chat/completions")
    assert r1.status_code == 405
    assert r2.status_code == 405
    assert r3.status_code == 405


async def test_auto_docs_routes_are_not_served():
    # The README claim "the face is
    # exactly the two OpenAI endpoints" must be TRUE - FastAPI's
    # default /docs, /redoc and /openapi.json are disabled (they were
    # served unauthenticated in ALL modes, outside the Host guard).
    app = app_for()
    async with client_for(app) as client:
        for path in ("/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"):
            r = await client.get(path)
            assert r.status_code == 404, path


async def test_missing_destination_key_file_is_503_never_raw_500(tmp_path):
    # A destination key file deleted mid-run must
    # NEVER escape as a raw 500 (buffered) or a dead stream (streaming)
    # - it maps to a 503 with a GENERIC message: no file paths in
    # client-facing bodies (error-path leakage discipline).
    key = tmp_path / "dest.key"
    key.write_text("DEST-SECRET\n")
    registry = DestinationRegistry(
        [Destination(id="d1", base_url=DEST, api_key_file=key)]
    )
    app = app_for(registry=registry)
    key.unlink()  # the operator deletes the file mid-run
    async with client_for(app) as client:
        r = await client.post("/v1/chat/completions", json=chat())
    _assert_fail_closed_503(r, str(tmp_path))  # no paths leak into the body
    # streaming mode: the same mapped error, never a dead stream
    async with client_for(app) as client:
        r2 = await client.post("/v1/chat/completions", json=chat(stream=True))
    assert r2.status_code == 503
    assert r2.json()["error"]["code"] == 503


# Bad key content for the face-level fixture: distinct literals from
# the adapter unit fixture so the two do not share a token block. Each
# marker is asserted ABSENT from the client body (the error path never
# quotes key content).
_FACE_BAD_KEYS = [
    ("bom", "\ufeffZZ-BOM-SECRET\n".encode(), "ZZ-BOM-SECRET"),
    ("non-ascii", "café-ZZ-NA-SECRET\n".encode(), "ZZ-NA-SECRET"),
    ("invalid-utf8", b"\x80ZZ-IU8\n", "ZZ-IU8"),
]


@pytest.mark.parametrize(("label", "raw", "marker"), _FACE_BAD_KEYS)
async def test_mid_run_unencodable_key_file_maps_to_503_not_400(
    tmp_path, label, raw, marker
):
    # A destination key file swapped mid-run to content that cannot be
    # sent as a header value is a LOCAL credential problem: the face
    # maps it to a fail-closed 503 with a GENERIC message (no file
    # path, no key content), NEVER a client 400 and never a raw 500.
    # The valid-key request before the swap proves the routing and the
    # recorded authorization header.
    key = tmp_path / "dest.key"
    key.write_text("good-key-one\n")
    seen: list[str | None] = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        return _echo_handler(request)

    registry = DestinationRegistry(
        [Destination(id="d1", base_url=DEST, api_key_file=key)]
    )
    app = app_for(registry=registry, handler=handler)
    async with client_for(app) as client:
        r = await client.post("/v1/chat/completions", json=chat())
        assert r.status_code == 200
        assert seen == ["Bearer good-key-one"]
        key.write_bytes(raw)  # mid-run replacement with bad content
        r = await client.post("/v1/chat/completions", json=chat())
    _assert_fail_closed_503(r, "dest.key", marker)  # no path, no key content


# -- response-side JSON depth discipline --------------------------------------------

# nested far beyond the JSON scanner's recursion budget: json.loads
# raises RecursionError. The REQUEST side already catches it; the
# response side must not let it escape (raw 500 /
# dead stream) - an unparseable body is relayed verbatim.
DEEP_JSON = b'{"model": "m", "x": ' + b"[" * 50_000 + b"]" * 50_000 + b"}"


def _deep_handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200, content=DEEP_JSON, headers={"content-type": "application/json"}
    )


class _FixedStream(httpx.AsyncByteStream):
    """A fixed chunk plan, then a clean end."""

    def __init__(self, chunks):
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


async def test_deep_nested_destination_json_is_relays_verbatim():
    app = app_for(handler=_deep_handler)
    async with client_for(app) as client:
        r = await client.post("/v1/chat/completions", json=chat())
    assert r.status_code == 200
    # no model rewrite possible (unparseable depth): verbatim, never 500
    assert r.content == DEEP_JSON


async def test_deep_nested_sse_line_passes_through_byte_exact():
    deep_line = b"data: " + DEEP_JSON + b"\n\n"

    def deep_stream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_FixedStream([deep_line, b"data: [DONE]\n\n"]),
            headers={"content-type": "text/event-stream"},
        )

    app = app_for(handler=deep_stream)
    raw = await post_stream_raw(app, chat(stream=True))
    # the unparseable data line passes through byte-exact, stream lives
    assert raw == deep_line + b"data: [DONE]\n\n"


# -- timeout wiring ---------------------------------------------------------------


class _SpyClient(httpx.AsyncClient):
    """Records the timeout the adapter builds the client with."""

    captured: ClassVar[dict] = {}

    def __init__(self, *args, **kwargs):
        type(self).captured = {"timeout": kwargs.get("timeout")}
        super().__init__(*args, **kwargs)


def _single_candidate() -> Candidate:
    """The one candidate under test for the adapter timeout wiring."""
    return Candidate(
        base_url="http://x.invalid",
        request_url="http://x.invalid/v1",
        models={},
        source="d",
        destination=Destination(id="d", base_url="http://x.invalid"),
    )


async def test_adapter_default_timeout_unchanged(monkeypatch):
    monkeypatch.setattr(httpx, "AsyncClient", _SpyClient)
    await send_chat(
        [_single_candidate()],
        [{"model": "m"}],
        stream=False,
        transport=httpx.MockTransport(_echo_handler),
    )
    # not supplied -> current behavior (fixed 60s) exactly
    assert _SpyClient.captured["timeout"] == 60.0


async def test_adapter_timeout_params_build_httpx_timeout(monkeypatch):
    monkeypatch.setattr(httpx, "AsyncClient", _SpyClient)
    await send_chat(
        [_single_candidate()],
        [{"model": "m"}],
        stream=False,
        transport=httpx.MockTransport(_echo_handler),
        connect_timeout=1.5,
        read_timeout=2.5,
    )
    timeout = _SpyClient.captured["timeout"]
    assert isinstance(timeout, httpx.Timeout)
    assert timeout.connect == 1.5
    assert timeout.read == 2.5
    # httpx requires a default when phases are overridden: write/pool
    # keep the 60s default
    assert timeout.write == 60.0
    assert timeout.pool == 60.0


def _recording_send_chat(recorded: dict):
    """A send_chat stand-in that records the timeout kwargs it was
    called with and answers with a minimal JSON completion."""

    async def fake_send_chat(  # noqa: PLR0913 -- the stand-in mirrors send_chat's signature exactly
        candidates,
        bodies,
        *,
        stream,
        transport=None,
        connect_timeout=None,
        read_timeout=None,
    ):
        recorded["connect"] = connect_timeout
        recorded["read"] = read_timeout
        return (
            httpx.Response(200, json={"model": bodies[0]["model"], "choices": []}),
            candidates[0],
        )

    return fake_send_chat


async def test_app_wires_timeout_defaults_to_send_chat(monkeypatch):
    recorded = {}
    monkeypatch.setattr(
        "reallms_gateway.gateway.upstream.send_chat", _recording_send_chat(recorded)
    )
    app = app_for()
    async with client_for(app) as client:
        r = await client.post("/v1/chat/completions", json=chat())
    assert r.status_code == 200
    # Default timeouts: connect 5.0 / read 7200.0
    assert recorded == {"connect": 5.0, "read": 7200.0}


async def test_app_wires_configured_timeouts_to_send_chat(monkeypatch):
    recorded = {}
    monkeypatch.setattr(
        "reallms_gateway.gateway.upstream.send_chat", _recording_send_chat(recorded)
    )
    app = app_for(connect_timeout_seconds=7.0, inference_read_timeout_seconds=9.0)
    async with client_for(app) as client:
        r = await client.post("/v1/chat/completions", json=chat())
    assert r.status_code == 200
    assert recorded == {"connect": 7.0, "read": 9.0}


# -- E2E degradation: real sockets -------------------------------------------------


class BareDestination:
    """OpenAI-only fake destination: /v1/models + /v1/chat/completions
    (JSON + SSE). NO llama.cpp lifecycle endpoints exist - every other
    path is 404 (a destination without lifecycle support is
    served without failure)."""

    def __init__(self, model_id: str = "Qwen4-35B-A3B"):
        self.model_id = model_id
        self.requests: list[dict] = []

    async def __call__(self, scope, receive, send) -> None:
        body = await read_asgi_body(receive)
        if body is None:
            return
        path, method = scope["path"], scope["method"]
        parsed = None
        if method == "POST" and path == "/v1/chat/completions":
            try:
                parsed = json.loads(body)
            except ValueError:
                parsed = None
        self.requests.append({"method": method, "path": path, "json": parsed})
        if method == "GET" and path == "/v1/models":
            await _asgi_json(
                send,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.model_id,
                            "object": "model",
                            "created": 0,
                            "owned_by": "bare",
                        }
                    ],
                },
            )
        elif (
            method == "POST"
            and path == "/v1/chat/completions"
            and isinstance(parsed, dict)
        ):
            await self._chat(send, parsed)
        else:
            # lifecycle endpoints and everything else: 404
            await _asgi_json(
                send,
                {
                    "error": {
                        "code": 404,
                        "message": "unknown route",
                        "type": "invalid_request_error",
                    }
                },
                status=404,
            )

    async def _chat(self, send, parsed) -> None:
        model = parsed.get("model")
        if parsed.get("stream"):
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")],
                }
            )
            for chunk in (
                b'data: {"model": "'
                + model.encode()
                + b'", "choices": [{"delta": {"content": "Hi"}}]}\n\n',
                b"data: [DONE]\n\n",
            ):
                await send(
                    {"type": "http.response.body", "body": chunk, "more_body": True}
                )
            await send({"type": "http.response.body", "body": b"", "more_body": False})
        else:
            await _asgi_json(
                send,
                {
                    "id": "cmpl-bare",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            )


async def _asgi_json(send, payload, status: int = 200) -> None:
    body = json.dumps(payload).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"application/json")],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


@asynccontextmanager
async def serve_asgi(app, *, interface: str | None = None):
    """uvicorn on an ephemeral loopback port, in-process (
    real sockets, deterministic startup, no threads)."""
    options = {
        "host": "127.0.0.1",
        "port": 0,
        "log_level": "warning",
        "lifespan": "off",
    }
    if interface is not None:
        options["interface"] = interface
    server = uvicorn.Server(uvicorn.Config(app, **options))
    task = asyncio.create_task(server.serve())
    await run_until(lambda: server.started)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield port
    finally:
        server.should_exit = True
        await task


async def test_e2e_bare_destination_without_lifecycle_serves_end_to_end(tmp_path):
    dest = BareDestination()
    async with serve_asgi(dest, interface="asgi3") as dest_port:
        text = (
            MINIMAL
            + f"""
[gateway.model_groups]
qwen4 = "qwen4*"

[gateway.destinations.bare1]
base_url = "http://127.0.0.1:{dest_port}"
"""
        )
        config = load_config(write_base_config(tmp_path, text))
        registry = DestinationRegistry(config.destinations.values())
        registry.update_models(
            f"http://127.0.0.1:{dest_port}",
            {"Qwen4-35B-A3B": {"context": 8192, "reasoning": True}},
        )
        app = create_gateway_app(registry, config.model_groups)
        async with (
            serve_asgi(app) as gw_port,
            httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{gw_port}",
                timeout=httpx.Timeout(30, connect=5),
            ) as client,
        ):
            # presented view with additive capability fields
            r = await client.get("/v1/models")
            assert r.status_code == 200
            listed = {m["id"]: m for m in r.json()["data"]}
            assert listed["qwen4"]["context_window"] == 8192
            assert listed["qwen4"]["thinking"] is True
            # non-streaming chat: request + response model rewrite
            r = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r.status_code == 200
            assert r.json()["model"] == "qwen4"
            assert r.json()["choices"][0]["message"]["content"] == "ok"
            # streaming chat: mixed streaming over real sockets
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={"model": "qwen4", "messages": [], "stream": True},
            ) as r:
                assert r.status_code == 200
                raw = b"".join([c async for c in r.aiter_bytes()])
            assert b"data: [DONE]" in raw
            for line in raw.split(b"\n"):
                if line.startswith(b"data: {"):
                    obj = json.loads(line[len(b"data: ") :])
                    assert obj["model"] == "qwen4"
            # model-group mapping observable from the client side:
            # the destination received the mapped model ID
            chats = [q for q in dest.requests if q["path"] == "/v1/chat/completions"]
            assert chats
            assert all(q["json"]["model"] == "Qwen4-35B-A3B" for q in chats)
            # the gateway never touches lifecycle endpoints
            assert all(q["path"] == "/v1/chat/completions" for q in dest.requests)


# -- __main__ assembly branch (glue: [gateway] config -> gateway face) ----------


async def test_main_gateway_section_serves_gateway_face(monkeypatch, tmp_path):
    """main() serves the gateway face: the app handed to uvicorn.run is
    the assembled gateway (declared destinations + seeded model sets +
    model groups). Verified behaviorally via the presented view."""
    from reallms_gateway import __main__ as entry

    seen = {}

    def fake_run(app, *, host, port, log_level=None):
        seen["app"] = app
        seen["host"] = host
        seen["port"] = port

    monkeypatch.setattr("uvicorn.run", fake_run)
    text = (
        MINIMAL
        + """
[gateway.model_groups]
qwen4 = "qwen4*"

[gateway.destinations.bare1]
base_url = "http://dest.invalid:8082"
models = ["m1", "m2"]
"""
    )
    config_path = write_base_config(tmp_path, text)
    assert entry.main(["--config", str(config_path)]) == 0
    assert seen["host"] == "127.0.0.1"
    # The seeded models are presented at t=0 (no probe ran). Hints
    # come from probes only (advisory), so no capability fields yet.
    async with httpx.AsyncClient(
        transport=ASGITransport(app=seen["app"]), base_url="http://gw"
    ) as client:
        r = await client.get("/v1/models")
    assert r.status_code == 200
    listed = {m["id"]: m for m in r.json()["data"]}
    assert "m1" in listed
    assert "m2" in listed
    assert "context_window" not in listed["m1"]


# -- Host-allowance predicate edges ----------------------------------------------
# The HTTP-level Host defense (foreign -> 403, loopback served, keyed
# deployments untouched) is covered in test_gateway_face_hardening /
# test_gateway_assembly_hardening; these unit-pin the predicate edges the
# HTTP fakes cannot reach (missing Host, malformed bracket, unknown
# connected server).


def _request(host: str | None, server: tuple) -> Request:
    headers = [] if host is None else [(b"host", host.encode())]
    return Request({"type": "http", "headers": headers, "server": server})


def test_is_loopback_host_predicate_edges():
    assert _is_loopback_host("127.0.0.1")
    assert _is_loopback_host("localhost:8083")
    assert _is_loopback_host("[::1]")
    # edges: malformed bracket / missing Host / foreign are NOT loopback
    assert not _is_loopback_host("[::1")
    assert not _is_loopback_host("")
    assert not _is_loopback_host("evil.example")


def test_host_allowed_server_match_and_fail_closed():
    # branch (2): a Host naming the connected server is accepted (the
    # recorded fixture-client deviation); case-insensitive
    assert _host_allowed(_request("gw", ("gw", 80)))
    assert _host_allowed(_request("GW", ("gw", 80)))
    # fail closed: an UNKNOWN connected server accepts nothing
    assert not _host_allowed(_request("gw", ("", None)))
    assert not _host_allowed(_request("evil.example", ("", None)))
    # loopback Hosts pass regardless of the server branch
    assert _host_allowed(_request("localhost", ("", None)))
