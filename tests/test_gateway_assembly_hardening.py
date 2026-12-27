"""Assembly guards: configured body-size knob pass-through,
per-request Host guard in keyed deployments, RecursionError catch.

Three areas:

1. The gateway assembly passes the operator's configured body-size
   knobs (max_request_mib / body_read_timeout_seconds) into
   create_gateway_app - a live gateway must not silently enforce the
   DEFAULTS (16 MiB / 30s) regardless of the knob values.
2. Per-request Host guard: in a KEYED
   deployment an UNAUTHENTICATED request resolution (no credential
   applies to it) carries the Host defense - foreign Host -> 403 with
   the standard error body. Scope: chat for non-override models AND
   /v1/models when the global key is unset (the listing is gated by the
   GLOBAL key only). Keyed requests keep bearer auth as THE defense -
   Host untouched.
3. RecursionError catch around the request-body json.loads: deeply-
   nested JSON -> the malformed-body 400, never a 500.

Fakes only - never a real backend.
"""

from __future__ import annotations

from test_gateway_mapping import MINIMAL
from test_gateway_mapping import write_config as write_base_config
from test_gateway_upstream import (
    GATEWAY_KEY,
    OVERRIDE_KEY,
    app_for,
    bearer,
    chat,
    client_for,
)
from test_gateway_wiring import _counting_handler

from reallms_gateway.config import _MIB

_FOREIGN_HOST_ERROR = {
    "error": {
        "code": 403,
        "message": "foreign Host header; loopback-only deployment "
        "accepts loopback Hosts only",
        "type": "authentication_error",
    }
}


# -- per-request Host guard in keyed deployments ---------------------------------


async def test_overrides_only_unauthenticated_chat_foreign_host_403():
    # An overrides-only deployment still answers
    # UNAUTHENTICATED requests for non-override models - that resolution
    # carries the Host defense (standard 403 error body), zero destination
    # contact; loopback Hosts keep being served
    handler, contacted = _counting_handler()
    app = app_for(model_keys={"qwen4": OVERRIDE_KEY}, handler=handler)
    async with client_for(app) as client:
        r = await client.post(
            "/v1/chat/completions", json=chat("plain"), headers={"Host": "evil.example"}
        )
        assert r.status_code == 403
        assert r.json() == _FOREIGN_HOST_ERROR
        assert contacted == []  # zero destination side effects
        r = await client.post(
            "/v1/chat/completions", json=chat("plain"), headers={"Host": "localhost"}
        )
        assert r.status_code == 200


async def test_overrides_only_keyed_requests_host_unchanged():
    # keyed requests: auth passes on the key regardless of Host -
    # UNCHANGED (wrong key -> 401, right key -> served under any Host)
    app = app_for(model_keys={"qwen4": OVERRIDE_KEY})
    async with client_for(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json=chat(),
            headers={"Host": "evil.example", **bearer("not-the-key")},
        )
        assert r.status_code == 401
        r = await client.post(
            "/v1/chat/completions",
            json=chat(),
            headers={"Host": "evil.example", **bearer(OVERRIDE_KEY)},
        )
        assert r.status_code == 200


async def test_overrides_only_models_route_foreign_host_403():
    # the listing is gated by the GLOBAL key only: with no global
    # key the route is unauthenticated even in a keyed deployment - the
    # Host defense applies; loopback Hosts still served
    app = app_for(model_keys={"qwen4": OVERRIDE_KEY})
    async with client_for(app) as client:
        r = await client.get("/v1/models", headers={"Host": "evil.example"})
        assert r.status_code == 403
        assert r.json() == _FOREIGN_HOST_ERROR
        r = await client.get("/v1/models", headers={"Host": "localhost"})
        assert r.status_code == 200


async def test_global_key_deployment_host_guard_absent():
    # keyed deployment WITH the global key: the guard stays absent -
    # bearer auth is THE defense under a foreign Host (valid key served;
    # no key -> the 401, never the Host 403)
    app = app_for(global_api_key=GATEWAY_KEY)
    async with client_for(app) as client:
        for auth, expected in ((bearer(GATEWAY_KEY), 200), (None, 401)):
            headers = {"Host": "evil.example"}
            if auth is not None:
                headers.update(auth)
            r = await client.post("/v1/chat/completions", json=chat(), headers=headers)
            assert r.status_code == expected


# -- the body-size knobs reach the gateway assembly ------------------------------


def _run_gateway_main(monkeypatch, tmp_path, text):
    """Run main() against the gateway config with uvicorn faked; record
    the kwargs create_gateway_app received (the assembly pattern -
    the probe-knobs spy in test_gateway_wiring, applied to the app face).
    """
    from reallms_gateway import __main__ as entry
    from reallms_gateway.gateway import upstream as upstream_module

    recorded: dict = {}
    real = upstream_module.create_gateway_app

    def spy(*args, **kwargs):
        recorded.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(upstream_module, "create_gateway_app", spy)
    monkeypatch.setattr("uvicorn.run", lambda app, *, host, port, log_level: None)
    config_path = write_base_config(tmp_path, text)
    assert entry.main(["--config", str(config_path)]) == 0
    return recorded


def _config_with_body_knobs(mib: int, timeout: float) -> str:
    return (
        MINIMAL
        + f"max_request_mib = {mib}\n"
        + f"body_read_timeout_seconds = {timeout}\n"
    )


def test_body_size_knobs_reach_gateway_app(monkeypatch, tmp_path):
    # The configured knob values reach create_gateway_app - a live
    # gateway enforces THEM, not the defaults
    recorded = _run_gateway_main(monkeypatch, tmp_path, _config_with_body_knobs(2, 7.5))
    assert recorded["max_request_bytes"] == 2 * _MIB
    assert recorded["body_read_timeout_seconds"] == 7.5


def test_body_size_knobs_unset_use_defaults(monkeypatch, tmp_path):
    # unset knobs: the documented defaults (16 MiB / 30s) flow through
    recorded = _run_gateway_main(monkeypatch, tmp_path, MINIMAL)
    assert recorded["max_request_bytes"] == 16 * _MIB
    assert recorded["body_read_timeout_seconds"] == 30.0


# -- RecursionError on the request-body parse ------------------------------------


async def test_deeply_nested_json_body_is_400_not_500():
    # json.loads raises RecursionError past ~1000 nesting levels -
    # malformed input, never a 500; the malformed-body shape verbatim
    # (400 "malformed JSON body")
    app = app_for()
    body = b"[" * 10000 + b"]" * 10000  # ~20 KB; RecursionError at 10k
    async with client_for(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            content=body,
            headers={"content-type": "application/json"},
        )
    assert r.status_code == 400
    assert r.json() == {
        "error": {
            "code": 400,
            "message": "malformed JSON body",
            "type": "invalid_request_error",
        }
    }


async def test_malformed_json_body_400_shape_unchanged():
    # normal malformed JSON keeps the existing 400 shape (the
    # RecursionError addition must not alter the ValueError path)
    app = app_for()
    async with client_for(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            content=b"{not json",
            headers={"content-type": "application/json"},
        )
    assert r.status_code == 400
    assert r.json() == {
        "error": {
            "code": 400,
            "message": "malformed JSON body",
            "type": "invalid_request_error",
        }
    }


# -- body validation: object shape + model field -------------------------------


async def test_json_non_object_body_is_400():
    # valid JSON that is not an object: the documented 400 shape,
    # never a 500 from payload.get on a list
    app = app_for()
    async with client_for(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            content=b"[1, 2, 3]",
            headers={"content-type": "application/json"},
        )
    assert r.status_code == 400
    assert r.json() == {
        "error": {
            "code": 400,
            "message": "request body must be a JSON object",
            "type": "invalid_request_error",
        }
    }


async def test_missing_or_non_string_model_is_400():
    # the model field drives credential resolution AND selection: a
    # missing/empty/non-string model is a 400 before any destination
    # call (400, never a 503 or a forwarded request)
    app = app_for()
    async with client_for(app) as client:
        for body in ({}, {"model": ""}, {"model": 42}):
            r = await client.post("/v1/chat/completions", json=body)
            assert r.status_code == 400
            assert r.json() == {
                "error": {
                    "code": 400,
                    "message": "model is required and must be a string",
                    "type": "invalid_request_error",
                }
            }
