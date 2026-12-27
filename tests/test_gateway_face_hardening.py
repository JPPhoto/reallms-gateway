"""Face hardening: request-path guards + enumeration contract.

Four areas, one file:

1. The body-size discipline on the gateway chat path - Content-Length
   pre-check + bounded read that cannot be dribbled. Rejection error
   shapes are pinned exactly (400 invalid Content-Length, 413
   over-limit, 408 read timeout).
2. The Host-header DNS-rebinding defense (scope: unauthenticated
   loopback-only mode ONLY) on the gateway's two routes - foreign Host
   -> 403 before any processing (no body read, no destination contact);
   loopback Hosts unchanged; keyed deployments keep bearer auth as THE
   defense, and the guard also covers unauthenticated request
   resolution in keyed deployments (pinned in
   test_gateway_assembly_hardening.py).
3. Candidate.models defensive copy on the REQUEST path
   (registry.select_candidates) - mutating a request-path Candidate or
   refreshing the registry must never leak into each other. The probe
   enumeration (registry.candidates) KEEPS its documented live alias:
   probe delta reads depend on it (pinned below).
4. The presented view enumerates from the PROBE-REFRESHED known space
   too - probe-discovered models mapping to never-ingested presented
   names (or unmapped, under their own ID) are LISTED, appended after
   the ingested base order, candidate-declaration order, LOCAL state
   only (zero destination calls, pull-only).

Fakes only - never a real backend.
"""

from __future__ import annotations

import asyncio
import json

import httpx
from test_gateway_upstream import (
    DEST,
    GATEWAY_KEY,
    OVERRIDE_KEY,
    app_for,
    bearer,
    chat,
    client_for,
)
from test_gateway_wiring import _counting_handler

from reallms_gateway.gateway.registry import (
    Destination,
    DestinationRegistry,
)
from reallms_gateway.gateway.upstream import create_gateway_app


def _echo(request):
    return httpx.Response(200, json={"model": "m", "choices": []})


def _echo_sse_handler(request):
    """Non-streaming JSON echo + streaming SSE echo (stream mode)."""
    body = json.loads(request.content)
    if body.get("stream"):
        return httpx.Response(
            200,
            content=(
                b'data: {"model": "'
                + str(body.get("model", "")).encode()
                + b'", "choices": []}\n\ndata: [DONE]\n\n'
            ),
            headers={"content-type": "text/event-stream"},
        )
    return _echo(request)


# -- raw ASGI driver (proves the pre-check before any buffering) -----------------


def _scope():
    """Minimal well-formed ASGI HTTP scope (server 'gw' matches the
    fixture clients' Host, as under ASGITransport)."""
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "scheme": "http",
        "query_string": b"",
        "server": ("gw", None),
        "client": ("127.0.0.1", 123),
        "headers": [(b"host", b"gw")],
    }


async def _drive(
    app, *, headers=(), body_chunks=(), receive_factory=None, timeout=10.0
):
    """Drive the ASGI app directly with scripted receive events.

    Returns (status, body, receive_call_count). The call count is the
    proof for the Content-Length pre-check: a rejection that fires
    BEFORE the bounded read never calls receive (nothing buffered)."""
    scope = _scope()
    scope["headers"] = [(b"host", b"gw"), *headers]
    receive_calls = 0
    events = list(body_chunks)
    status = None
    body_out = bytearray()

    async def receive():
        nonlocal receive_calls
        receive_calls += 1
        if events:
            chunk = events.pop(0)
            return {"type": "http.request", "body": chunk, "more_body": bool(events)}
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        nonlocal status
        if message["type"] == "http.response.start":
            status = message["status"]
        elif message["type"] == "http.response.body":
            body_out.extend(message.get("body", b""))

    await asyncio.wait_for(
        app(scope, receive_factory() if receive_factory else receive, send),
        timeout=timeout,
    )
    return status, bytes(body_out), receive_calls


# -- body size limit on the gateway chat path -------------------------------------


async def test_over_limit_content_length_rejected_before_buffering():
    # The contract: 400 on an invalid declared length, 413 over the
    # limit - and the pre-check fires BEFORE the body read: receive
    # is NEVER called (nothing buffered)
    app = app_for(max_request_bytes=64)
    status, body, calls = await _drive(app, headers=[(b"content-length", b"99999")])
    assert status == 413
    assert json.loads(body) == {
        "error": {
            "code": 413,
            "message": "request body exceeds the 64-byte limit",
            "type": "invalid_request_error",
        }
    }
    assert calls == 0  # rejected before buffering
    # invalid Content-Length: the malformed-length 400, again before any read
    status, body, calls = await _drive(app, headers=[(b"content-length", b"abc")])
    assert status == 400
    assert json.loads(body) == {
        "error": {
            "code": 400,
            "message": "invalid Content-Length header",
            "type": "invalid_request_error",
        }
    }
    assert calls == 0


async def test_dribbled_oversize_chunked_body_rejected_by_bounded_read():
    # no Content-Length declared: the bounded read itself rejects the
    # overflow (a dribble client cannot slip past the pre-check)
    app = app_for(max_request_bytes=64)
    status, _body, calls = await _drive(app, body_chunks=[b"x" * 40, b"y" * 40])
    assert status == 413
    assert calls > 0  # the read happened - and stayed bounded


async def test_body_read_timeout_is_408():
    # the read is ALSO bounded in time - a client dribbling under the
    # size limit forever gets a specific 408, never a hang
    app = app_for(body_read_timeout_seconds=0.05)
    never = asyncio.Event()
    stalled = True

    async def receive():
        nonlocal stalled
        if stalled:
            stalled = False
            return {"type": "http.request", "body": b"partial", "more_body": True}
        await never.wait()  # the body never completes

    status, _body, _calls = await _drive(
        app, receive_factory=lambda: receive, timeout=5.0
    )
    assert status == 408


async def test_under_limit_body_unaffected_both_modes():
    # the limit never interferes with a normal request - non-streaming
    # AND streaming, both over the standard fixtures
    app = app_for(max_request_bytes=1024 * 1024, handler=_echo_sse_handler)
    async with client_for(app) as client:
        r = await client.post("/v1/chat/completions", json=chat())
        assert r.status_code == 200
        async with client.stream(
            "POST", "/v1/chat/completions", json=chat(stream=True)
        ) as r:
            assert r.status_code == 200
            raw = b"".join([c async for c in r.aiter_bytes()])
        assert raw.endswith(b"data: [DONE]\n\n")


# -- Host-header DNS-rebinding defense --------------------------------------------


async def test_foreign_host_rejected_before_any_processing():
    # unauthenticated loopback-only mode: a foreign Host (the
    # DNS-rebinding drive-by tell) is 403 with the gateway's standard
    # error shape before any processing - no body read, no
    # destination contact
    handler, contacted = _counting_handler()
    app = app_for(handler=handler)
    async with client_for(app) as client:
        r = await client.post(
            "/v1/chat/completions", json=chat(), headers={"Host": "evil.example"}
        )
        assert r.status_code == 403
        assert r.json() == {
            "error": {
                "code": 403,
                "message": "foreign Host header; loopback-only deployment "
                "accepts loopback Hosts only",
                "type": "authentication_error",
            }
        }
        # the listing route carries the same defense (both routes)
        r = await client.get("/v1/models", headers={"Host": "evil.example"})
        assert r.status_code == 403
    assert contacted == []  # zero destination side effects


async def test_loopback_hosts_unchanged():
    # 127.0.0.1 / localhost, with or without port, bracketed IPv6:
    # served exactly as before the port
    app = app_for()
    hosts = ["127.0.0.1", "127.0.0.1:8083", "localhost", "localhost:123", "[::1]:123"]
    async with client_for(app) as client:
        for host in hosts:
            r = await client.post(
                "/v1/chat/completions", json=chat(), headers={"Host": host}
            )
            assert r.status_code == 200, host
            r = await client.get("/v1/models", headers={"Host": host})
            assert r.status_code == 200, host


async def test_keyed_deployments_unaffected():
    # a configured global key keeps bearer auth as THE defense: the
    # Host check does not apply (the check covers the unauthenticated
    # mode ONLY)
    app = app_for(global_api_key=GATEWAY_KEY)
    async with client_for(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json=chat(),
            headers={"Host": "evil.example", **bearer(GATEWAY_KEY)},
        )
        assert r.status_code == 200  # foreign Host, valid key: served
        r = await client.post(
            "/v1/chat/completions", json=chat(), headers={"Host": "evil.example"}
        )
        assert r.status_code == 401  # auth behavior unchanged
        r = await client.get(
            "/v1/models", headers={"Host": "evil.example", **bearer(GATEWAY_KEY)}
        )
        assert r.status_code == 200


async def test_override_keyed_deployment_unauthenticated_host_guard():
    # ANY configured credential (global or override) leaves the KEYED auth
    # path untouched. The residual (unauthenticated requests for
    # non-override models under a foreign Host) is CLOSED by the
    # per-request guard (test_gateway_assembly_hardening.py): that
    # resolution carries no credential, so the Host defense applies
    # to it.
    app = app_for(model_keys={"qwen4": OVERRIDE_KEY})
    async with client_for(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json=chat(),
            headers={"Host": "evil.example", **bearer(OVERRIDE_KEY)},
        )
        assert r.status_code == 200  # override model: keyed, no check
        r = await client.post(
            "/v1/chat/completions", json=chat("plain"), headers={"Host": "evil.example"}
        )
        assert r.status_code == 403  # unauthenticated + foreign Host


async def test_host_check_disabled_serves_foreign_host():
    # host_check = false disables the Host-header defense: a foreign
    # Host is served on BOTH routes in unauthenticated mode. The off
    # switch exists for bridge deployments: Docker bridge port
    # publishing hides the host address from the container's socket,
    # so the Host-match branch can never match the published Host.
    handler, contacted = _counting_handler()
    app = app_for(handler=handler, host_check=False)
    async with client_for(app) as client:
        r = await client.post(
            "/v1/chat/completions", json=chat(), headers={"Host": "evil.example"}
        )
        assert r.status_code == 200
        r = await client.get("/v1/models", headers={"Host": "evil.example"})
        assert r.status_code == 200
        # loopback Hosts keep working (trivially).
        r = await client.get("/v1/models", headers={"Host": "127.0.0.1"})
        assert r.status_code == 200
    assert contacted  # the chat request actually routed


async def test_host_check_disabled_keyed_auth_untouched():
    # The knob NEVER bypasses credentials: a keyed deployment still
    # 401s without a credential and serves with one (both routes).
    app = app_for(global_api_key=GATEWAY_KEY, host_check=False)
    async with client_for(app) as client:
        r = await client.post(
            "/v1/chat/completions", json=chat(), headers={"Host": "evil.example"}
        )
        assert r.status_code == 401
        r = await client.post(
            "/v1/chat/completions",
            json=chat(),
            headers={"Host": "evil.example", **bearer(GATEWAY_KEY)},
        )
        assert r.status_code == 200
        r = await client.get("/v1/models", headers={"Host": "evil.example"})
        assert r.status_code == 401
        r = await client.get(
            "/v1/models", headers={"Host": "evil.example", **bearer(GATEWAY_KEY)}
        )
        assert r.status_code == 200


async def test_host_check_disabled_override_unauthenticated_resolution():
    # Override-only keyed deployment: the unauthenticated resolution
    # (a presented model no credential applies to) drops the Host
    # check too; the keyed model keeps bearer auth as THE defense.
    app = app_for(model_keys={"qwen4": OVERRIDE_KEY}, host_check=False)
    async with client_for(app) as client:
        r = await client.post(
            "/v1/chat/completions", json=chat("plain"), headers={"Host": "evil.example"}
        )
        assert r.status_code == 200  # defense OFF: served
        r = await client.post(
            "/v1/chat/completions", json=chat(), headers={"Host": "evil.example"}
        )
        assert r.status_code == 401  # keyed model: auth is THE defense


# -- Candidate.models defensive copy (request path) -------------------------------


def _registry_with_one_model(context=8192):
    reg = DestinationRegistry([Destination(id="d1", base_url=DEST)])
    reg.update_models(DEST, {"Qwen4-A": {"context": context}})
    return reg


def test_select_candidate_models_is_defensive_copy():
    reg = _registry_with_one_model()
    cands = reg.select_candidates("qwen4", {"qwen4": "qwen4*"})
    assert len(cands) == 1
    # mutating the request-path Candidate must NOT touch registry state
    cands[0].models["injected"] = {}
    del cands[0].models["Qwen4-A"]
    cands[0].models["Qwen4-A"] = {"context": 1}
    fresh = reg.select_candidates("qwen4", {"qwen4": "qwen4*"})
    assert fresh[0].models == {"Qwen4-A": {"context": 8192}}


def test_update_models_does_not_leak_into_built_candidates():
    reg = _registry_with_one_model()
    built = reg.select_candidates("qwen4", {"qwen4": "qwen4*"})
    # probe-style refresh: hint update + new model
    reg.update_models(DEST, {"Qwen4-A": {"context": 1024}, "Qwen4-B": {}})
    # the built Candidates keep their admission-time snapshot
    assert built[0].models == {"Qwen4-A": {"context": 8192}}
    fresh = reg.select_candidates("qwen4", {"qwen4": "qwen4*"})
    assert fresh[0].models == {"Qwen4-A": {"context": 1024}, "Qwen4-B": {}}
    # hint-level mutation of a built Candidate stays local too
    fresh[0].models["Qwen4-A"]["context"] = 999
    again = reg.select_candidates("qwen4", {"qwen4": "qwen4*"})
    assert again[0].models["Qwen4-A"]["context"] == 1024


def test_probe_enumeration_keeps_live_alias():
    # the asymmetry is INTENTIONAL: registry.candidates() is the probe
    # enumeration and its live alias is load-bearing - probe delta
    # reads (old_ids / previous_models in probe.py) observe registry
    # updates through it. select_candidates copies; candidates()
    # keeps the documented live view.
    reg = _registry_with_one_model()
    live = reg.candidates()
    reg.update_models(DEST, {"Qwen4-B": {}})
    assert "Qwen4-B" in live[0].models  # probe updates visible


# -- presented-view enumeration from the probe-refreshed space --------------------


def _f7_app(groups, registry, handler=None):
    return create_gateway_app(
        registry, groups, transport=httpx.MockTransport(handler or _echo)
    )


async def test_probe_discovered_mapped_model_creates_listing_entry():
    # A probe-discovered model mapping to a NEVER-
    # ingested presented name is LISTED (routable-but-unlisted was the
    # gap); capability metadata comes from the probe-refreshed set
    registry = DestinationRegistry([Destination(id="d1", base_url=DEST)])
    app = _f7_app({"qwen4": "qwen4*", "mistral": "mistral*"}, registry)
    registry.update_models(DEST, {"Mistral-Large": {"context": 4096}})
    async with client_for(app) as client:
        listed = {m["id"]: m for m in (await client.get("/v1/models")).json()["data"]}
    assert "mistral" in listed
    assert listed["mistral"]["context_window"] == 4096


async def test_probe_discovered_extends_existing_entry_metadata():
    # the discovered-only name's metadata tracks the probe-refreshed
    # set: a second discovery extending the set moves the MIN window
    registry = DestinationRegistry([Destination(id="d1", base_url=DEST)])
    app = _f7_app({"qwen4": "qwen4*"}, registry)
    registry.update_models(DEST, {"Qwen4-A": {"context": 8192}})
    async with client_for(app) as client:
        first = {m["id"]: m for m in (await client.get("/v1/models")).json()["data"]}
        assert first["qwen4"]["context_window"] == 8192
        registry.update_models(
            DEST, {"Qwen4-A": {"context": 8192}, "Qwen4-Z": {"context": 1024}}
        )
        second = {m["id"]: m for m in (await client.get("/v1/models")).json()["data"]}
    assert second["qwen4"]["context_window"] == 1024  # MIN window moved


async def test_probe_discovered_unmapped_model_listed_under_own_id():
    # Unmapped destination models are presented under their own ID
    # - probe-discovered ones too
    registry = DestinationRegistry([Destination(id="d1", base_url=DEST)])
    app = _f7_app({}, registry)
    registry.update_models(DEST, {"weird-model": {}})
    async with client_for(app) as client:
        r = await client.get("/v1/models")
    listed = {m["id"]: m for m in r.json()["data"]}
    assert set(listed) == {"weird-model"}


async def test_candidate_order_base_discovered_within_order():
    # The presented view enumerates from registry candidates
    # ONLY - candidate declaration order; probe-discovered names
    # enumerate within their candidate's own order (deterministic).
    # Migrated pin: the old "ingestion base order preserved" test - the
    # ingestion-order base is GONE; coverage is IDENTICAL (every
    # provider model seeds a destination model set via attach).
    registry = DestinationRegistry(
        [
            Destination(id="d1", base_url="http://d1.invalid:1"),
            Destination(id="d2", base_url="http://d2.invalid:2"),
        ]
    )
    registry.update_models("http://d2.invalid:2", {"beta-1": {}})
    groups = {"g1": "alpha*", "g2": "beta*", "g3": "gamma*"}
    app = _f7_app(groups, registry)
    registry.update_models("http://d1.invalid:1", {"alpha-2": {}, "gamma-1": {}})
    async with client_for(app) as client:
        data = (await client.get("/v1/models")).json()["data"]
    # candidate order [d1, d2]: d1's alpha/gamma names first (d1's set
    # is the probe-REFRESHED {alpha-2, gamma-1}), then d2's beta
    assert [m["id"] for m in data] == ["g1", "g3", "g2"]


async def test_listing_makes_zero_destination_calls():
    # Pull-only: enumeration reads LOCAL registry state only
    registry = DestinationRegistry([Destination(id="d1", base_url=DEST)])
    handler, contacted = _counting_handler()
    app = _f7_app({"qwen4": "qwen4*"}, registry, handler)
    registry.update_models(DEST, {"Qwen4-A": {}, "weird-model": {}})
    async with client_for(app) as client:
        r = await client.get("/v1/models")
    assert r.status_code == 200
    assert contacted == []
