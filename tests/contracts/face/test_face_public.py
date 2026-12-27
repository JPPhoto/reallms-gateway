import json

from asgi_driver import asgi_request

from reallms_gateway.gateway.probe import ProbeScheduler
from reallms_gateway.gateway.registry import Destination, DestinationRegistry
from reallms_gateway.gateway.state import AppState, GatewayState
from reallms_gateway.gateway.upstream import create_gateway_app


class NoDestinationCalls:
    def __init__(self):
        self.calls = []

    async def handle_async_request(self, request):
        self.calls.append((request.method, str(request.url)))
        raise RuntimeError("unexpected destination request")

    async def aclose(self):
        return None


def state_for(registry, groups, global_api_key=None, host_check=True):
    return GatewayState(
        registry=registry,
        groups=groups,
        degradation_policy="hide",
        global_api_key=global_api_key,
        model_keys={},
        selection_policy=None,
        selection_policy_overrides={},
        host_check=host_check,
    )


async def test_probe_refresh_updates_listed_capabilities_and_drops_stale_models():
    base_url = "http://dest.invalid:8082"
    registry = DestinationRegistry(
        [
            Destination(id="d1", base_url=base_url),
        ]
    )
    registry.update_models(
        base_url,
        {
            "Qwen4-A": {"context": 8192, "reasoning": True},
            "Qwen4-M": {"context": 2048, "reasoning": False},
        },
    )
    fetched_ids = ["Qwen4-A", "Qwen4-M"]
    fetch_calls = []

    async def fetch(candidate):
        fetch_calls.append(candidate.base_url)
        return list(fetched_ids)

    scheduler = ProbeScheduler(
        registry,
        fetch,
        probe_timeout_seconds=1.0,
        heartbeat_interval_seconds=3600.0,
        stale_after_seconds=60.0,
        clock=lambda: 0.0,
    )
    transport = NoDestinationCalls()
    app = create_gateway_app(
        registry,
        {"qwen4": "qwen4*"},
        transport=transport,
        probe_scheduler=scheduler,
    )

    await scheduler.probe_round()
    _, body, _, _ = await asgi_request(app, "GET", "/v1/models")
    first = json.loads(body)["data"]
    listed = {entry["id"]: entry for entry in first}
    assert listed["qwen4"]["context_window"] == 2048
    assert listed["qwen4"]["thinking"] is True

    fetched_ids = ["Qwen4-A", "Qwen4-X"]
    await scheduler.probe_round()
    _, body, _, _ = await asgi_request(app, "GET", "/v1/models")
    second = json.loads(body)["data"]
    listed = {entry["id"]: entry for entry in second}
    assert listed["qwen4"]["context_window"] == 8192
    assert listed["qwen4"]["thinking"] is True

    fetched_ids = ["Qwen4-X"]
    await scheduler.probe_round()
    _, body, _, _ = await asgi_request(app, "GET", "/v1/models")
    third = json.loads(body)["data"]
    listed = {entry["id"]: entry for entry in third}
    assert "context_window" not in listed["qwen4"]
    assert "thinking" not in listed["qwen4"]
    assert registry.candidates()[0].models == {"Qwen4-X": {}}
    assert transport.calls == []


async def test_probe_discovered_mapped_model_appears_in_listing():
    base_url = "http://dest.invalid:8082"
    registry = DestinationRegistry([Destination(id="d1", base_url=base_url)])
    transport = NoDestinationCalls()
    app = create_gateway_app(
        registry,
        {"qwen4": "qwen4*", "mistral": "mistral*"},
        transport=transport,
    )
    registry.update_models(base_url, {"Mistral-Large": {"context": 4096}})

    _, body, _, _ = await asgi_request(app, "GET", "/v1/models")
    data = {entry["id"]: entry for entry in json.loads(body)["data"]}
    assert "mistral" in data
    assert data["mistral"]["context_window"] == 4096
    assert transport.calls == []


async def test_probe_discovery_recomputes_minimum_context_window():
    base_url = "http://dest.invalid:8082"
    registry = DestinationRegistry([Destination(id="d1", base_url=base_url)])
    app = create_gateway_app(registry, {"qwen4": "qwen4*"})
    registry.update_models(base_url, {"Qwen4-A": {"context": 8192}})

    _, body, _, _ = await asgi_request(app, "GET", "/v1/models")
    first = json.loads(body)["data"]
    listed = {entry["id"]: entry for entry in first}
    assert listed["qwen4"]["context_window"] == 8192

    registry.update_models(
        base_url,
        {
            "Qwen4-A": {"context": 8192},
            "Qwen4-Z": {"context": 1024},
        },
    )
    _, body, _, _ = await asgi_request(app, "GET", "/v1/models")
    second = json.loads(body)["data"]
    listed = {entry["id"]: entry for entry in second}
    assert listed["qwen4"]["context_window"] == 1024


async def test_unmapped_probe_model_is_listed_by_its_own_id():
    base_url = "http://dest.invalid:8082"
    registry = DestinationRegistry([Destination(id="d1", base_url=base_url)])
    app = create_gateway_app(registry, {})
    registry.update_models(base_url, {"weird-model": {}})

    _, body, _, _ = await asgi_request(app, "GET", "/v1/models")
    assert {entry["id"] for entry in json.loads(body)["data"]} == {
        "weird-model",
    }


async def test_presented_model_order_follows_candidate_order():
    first_url = "http://d1.invalid:1"
    second_url = "http://d2.invalid:2"
    registry = DestinationRegistry(
        [
            Destination(id="d1", base_url=first_url),
            Destination(id="d2", base_url=second_url),
        ]
    )
    registry.update_models(second_url, {"beta-1": {}})
    groups = {"g1": "alpha*", "g2": "beta*", "g3": "gamma*"}
    app = create_gateway_app(registry, groups)
    registry.update_models(first_url, {"alpha-2": {}, "gamma-1": {}})

    _, body, _, _ = await asgi_request(app, "GET", "/v1/models")
    assert [entry["id"] for entry in json.loads(body)["data"]] == [
        "g1",
        "g3",
        "g2",
    ]


async def test_models_listing_does_not_contact_a_destination():
    base_url = "http://dest.invalid:8082"
    registry = DestinationRegistry([Destination(id="d1", base_url=base_url)])
    transport = NoDestinationCalls()
    app = create_gateway_app(
        registry,
        {"qwen4": "qwen4*"},
        transport=transport,
    )
    registry.update_models(base_url, {"Qwen4-A": {}, "weird-model": {}})

    status, _body, _, _ = await asgi_request(app, "GET", "/v1/models")
    assert status == 200
    assert transport.calls == []


async def test_foreign_host_is_rejected_before_body_or_destination_access():
    base_url = "http://dest.invalid:8082"
    registry = DestinationRegistry(
        [
            Destination(id="d1", base_url=base_url, models=("Qwen4-35B-A3B",)),
        ]
    )
    transport = NoDestinationCalls()
    app = create_gateway_app(
        registry,
        {"qwen4": "qwen4*"},
        transport=transport,
    )
    body = b'{"model":"qwen4","messages":[{"role":"user","content":"hi"}]}'

    status, response_body, _, _ = await asgi_request(
        app,
        "POST",
        "/v1/chat/completions",
        body=body,
        headers={"host": "evil.example"},
    )
    assert status == 403
    assert json.loads(response_body) == {
        "error": {
            "code": 403,
            "message": "foreign Host header; loopback-only deployment accepts "
            "loopback Hosts only",
            "type": "authentication_error",
        }
    }
    status, _, _, _ = await asgi_request(
        app, "GET", "/v1/models", headers={"host": "evil.example"}
    )
    assert status == 403
    assert transport.calls == []


async def test_content_length_precheck_rejects_oversize_and_invalid_lengths():
    base_url = "http://dest.invalid:8082"
    registry = DestinationRegistry(
        [
            Destination(id="d1", base_url=base_url, models=("Qwen4-35B-A3B",)),
        ]
    )
    transport = NoDestinationCalls()
    app = create_gateway_app(
        registry,
        {"qwen4": "qwen4*"},
        max_request_bytes=64,
        transport=transport,
    )

    status, response_body, receive_calls, _ = await asgi_request(
        app,
        "POST",
        "/v1/chat/completions",
        headers={"content-length": "99999"},
    )
    assert status == 413
    assert json.loads(response_body) == {
        "error": {
            "code": 413,
            "message": "request body exceeds the 64-byte limit",
            "type": "invalid_request_error",
        }
    }
    assert receive_calls == 0

    status, response_body, receive_calls, _ = await asgi_request(
        app,
        "POST",
        "/v1/chat/completions",
        headers={"content-length": "abc"},
    )
    assert status == 400
    assert json.loads(response_body) == {
        "error": {
            "code": 400,
            "message": "invalid Content-Length header",
            "type": "invalid_request_error",
        }
    }
    assert receive_calls == 0
    assert transport.calls == []


async def test_chunked_body_over_limit_returns_413():
    base_url = "http://dest.invalid:8082"
    registry = DestinationRegistry(
        [
            Destination(id="d1", base_url=base_url, models=("Qwen4-35B-A3B",)),
        ]
    )
    app = create_gateway_app(registry, {"qwen4": "qwen4*"}, max_request_bytes=64)
    status, _response_body, receive_calls, _ = await asgi_request(
        app,
        "POST",
        "/v1/chat/completions",
        chunks=(b"x" * 40, b"y" * 40),
    )
    assert status == 413
    assert receive_calls > 0


async def test_body_read_timeout_returns_408():
    base_url = "http://dest.invalid:8082"
    registry = DestinationRegistry(
        [
            Destination(id="d1", base_url=base_url, models=("Qwen4-35B-A3B",)),
        ]
    )
    app = create_gateway_app(
        registry, {"qwen4": "qwen4*"}, body_read_timeout_seconds=0.05
    )
    status, _, _, _ = await asgi_request(
        app,
        "POST",
        "/v1/chat/completions",
        chunks=(b"partial",),
        stall_after_chunks=True,
    )
    assert status == 408


async def test_state_swap_changes_next_request_credential_and_host_rules():
    base_url = "http://d1.invalid:1"
    registry = DestinationRegistry(
        [
            Destination(id="d1", base_url=base_url, models=("Qwen4-A",)),
        ]
    )
    holder = AppState(
        current=state_for(
            registry,
            {"qwen4": "qwen4*"},
            global_api_key="gw-secret-one",
        )
    )
    transport = NoDestinationCalls()
    app = create_gateway_app(state=holder, transport=transport)
    body = b'{"model":"qwen4","messages":[{"role":"user","content":"hi"}]}'

    status, _, _, _ = await asgi_request(
        app,
        "POST",
        "/v1/chat/completions",
        body=body,
        headers={"host": "evil.example"},
    )
    assert status == 401

    holder.current = state_for(registry, {"qwen4": "qwen4*"})
    status, _, receive_calls, _ = await asgi_request(
        app,
        "POST",
        "/v1/chat/completions",
        body=body,
        headers={"host": "evil.example"},
    )
    assert status == 403
    assert receive_calls == 0
