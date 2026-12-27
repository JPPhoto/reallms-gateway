import asyncio
import json
import logging

from reallms_gateway.gateway.policy import build_selection_policy
from reallms_gateway.gateway.registry import Destination, DestinationRegistry
from reallms_gateway.gateway.state import AppState, GatewayState
from reallms_gateway.gateway.upstream import create_gateway_app


class TransportStop(Exception):
    pass


class RecordingTransport:
    def __init__(self):
        self.hosts = []
        self.models = []
        self.timeouts = []

    async def handle_async_request(self, request):
        body = json.loads(request.content)
        self.hosts.append(request.url.host)
        self.models.append(body["model"])
        self.timeouts.append(dict(request.extensions["timeout"]))
        raise TransportStop()

    async def aclose(self):
        return None


def registry_for(model_sets):
    destinations = [
        Destination(id=name, base_url=f"http://{name}.invalid:{port}")
        for name, port, models in model_sets
    ]
    registry = DestinationRegistry(destinations)
    for name, port, models in model_sets:
        registry.update_models(f"http://{name}.invalid:{port}", models)
    return registry


def chat(model):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}]}


def asgi_request(app, method, path, payload=None):
    body = b"" if payload is None else json.dumps(payload).encode("utf-8")
    headers = [(b"host", b"gateway")]
    if payload is not None:
        headers.extend(
            [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ]
        )
    response_messages = []
    body_pending = [True]

    async def receive():
        if body_pending[0]:
            body_pending[0] = False
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        response_messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "root_path": "",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("gateway", 80),
    }

    async def run():
        await app(scope, receive, send)

    try:
        asyncio.run(run())
    except TransportStop:
        return None, None
    status = next(
        message["status"]
        for message in response_messages
        if message["type"] == "http.response.start"
    )
    response_body = b"".join(
        message.get("body", b"")
        for message in response_messages
        if message["type"] == "http.response.body"
    )
    return status, json.loads(response_body) if response_body else None


async def run_lifespan(app, active_callback):
    incoming = asyncio.Queue()
    outgoing = asyncio.Queue()

    async def receive():
        return await incoming.get()

    async def send(message):
        await outgoing.put(message)

    scope = {
        "type": "lifespan",
        "asgi": {"version": "3.0", "spec_version": "2.0"},
    }
    task = asyncio.create_task(app(scope, receive, send))
    await incoming.put({"type": "lifespan.startup"})
    startup_message = await outgoing.get()
    active_callback()
    await incoming.put({"type": "lifespan.shutdown"})
    shutdown_message = await outgoing.get()
    await task
    return startup_message, shutdown_message


def state_for_log_level(log_level):
    snapshot = GatewayState(
        registry=DestinationRegistry(),
        groups={},
        degradation_policy="hide",
        global_api_key=None,
        model_keys={},
        selection_policy=None,
        selection_policy_overrides={},
    )
    return AppState(current=snapshot, log_level=log_level)


def test_default_policy_receives_declared_order_and_capability_snapshot():
    registry = registry_for(
        [
            ("d1", 1, {"Qwen4-A": {"context": 4096}}),
            ("d2", 2, {"Qwen4-B": {}}),
        ]
    )

    recorded = {}

    def observe_policy_input(presented, candidates, capabilities):
        recorded["presented"] = presented
        recorded["order"] = [candidate.source for candidate in candidates]
        recorded["capabilities"] = capabilities
        return list(candidates)

    transport = RecordingTransport()
    app = create_gateway_app(
        registry,
        {"qwen4": "qwen4*"},
        transport=transport,
        selection_policy=observe_policy_input,
    )

    asgi_request(app, "POST", "/v1/chat/completions", chat("qwen4"))

    assert recorded["presented"] == "qwen4"
    assert recorded["order"] == ["d1", "d2"]
    assert recorded["capabilities"] == {
        "http://d1.invalid:1": {"context": 4096, "thinking": None},
        "http://d2.invalid:2": {"context": None, "thinking": None},
    }
    assert transport.hosts == ["d1.invalid"]


def test_global_policy_reorders_group_candidates():
    registry = registry_for(
        [
            ("d1", 1, {"Qwen4-A": {}}),
            ("d2", 2, {"Qwen4-B": {}}),
        ]
    )

    def reverse_order(presented, candidates, capabilities):
        return list(reversed(candidates))

    transport = RecordingTransport()
    app = create_gateway_app(
        registry,
        {"qwen4": "qwen4*"},
        transport=transport,
        selection_policy=reverse_order,
    )

    asgi_request(app, "POST", "/v1/chat/completions", chat("qwen4"))

    assert transport.hosts == ["d2.invalid"]


def test_per_model_policy_override_changes_selected_candidate():
    registry = registry_for(
        [
            ("d1", 1, {"Qwen4-A": {}, "Standalone-Z": {}}),
            ("d2", 2, {"Qwen4-B": {}, "Standalone-Z": {}}),
        ]
    )

    def first_candidate(presented, candidates, capabilities):
        return candidates[:1]

    def last_candidate(presented, candidates, capabilities):
        return list(reversed(candidates))

    transport = RecordingTransport()
    app = create_gateway_app(
        registry,
        {"qwen4": "qwen4*"},
        transport=transport,
        selection_policy=last_candidate,
        selection_policy_overrides={"qwen4": first_candidate},
    )

    asgi_request(app, "POST", "/v1/chat/completions", chat("qwen4"))
    asgi_request(app, "POST", "/v1/chat/completions", chat("Standalone-Z"))

    assert transport.hosts == ["d1.invalid", "d2.invalid"]


def test_round_robin_rotates_each_group_independently():
    registry = registry_for(
        [
            ("d1", 1, {"Qwen4-A": {}}),
            ("d2", 2, {"Qwen4-B": {}}),
            ("d3", 3, {"Mini-X": {}}),
            ("d4", 4, {"Mini-Y": {}}),
        ]
    )
    groups = {"qwen4": "qwen4*", "mini": "mini*"}
    transport = RecordingTransport()
    app = create_gateway_app(
        registry,
        groups,
        transport=transport,
        selection_policy=build_selection_policy("round-robin"),
        selection_policy_overrides={
            name: build_selection_policy("round-robin") for name in groups
        },
    )

    for model in ("qwen4", "mini", "qwen4", "mini", "qwen4", "mini"):
        asgi_request(app, "POST", "/v1/chat/completions", chat(model))

    assert transport.hosts == [
        "d1.invalid",
        "d3.invalid",
        "d2.invalid",
        "d4.invalid",
        "d1.invalid",
        "d3.invalid",
    ]


def test_passthrough_ids_share_global_round_robin_offset():
    registry = registry_for(
        [
            ("d1", 1, {"Alpha": {}, "Bravo": {}}),
            ("d2", 2, {"Alpha": {}, "Bravo": {}}),
            ("d3", 3, {"Alpha": {}, "Bravo": {}}),
        ]
    )
    transport = RecordingTransport()
    app = create_gateway_app(
        registry,
        {"qwen4": "qwen4*"},
        transport=transport,
        selection_policy=build_selection_policy("round-robin"),
    )

    for model in ("Alpha", "Bravo", "Alpha", "Bravo"):
        asgi_request(app, "POST", "/v1/chat/completions", chat(model))

    assert transport.hosts == [
        "d1.invalid",
        "d2.invalid",
        "d3.invalid",
        "d1.invalid",
    ]


def test_app_uses_default_connect_and_read_timeouts():
    registry = registry_for([("d1", 1, {"qwen4": {}})])
    transport = RecordingTransport()
    app = create_gateway_app(registry, {}, transport=transport)

    asgi_request(app, "POST", "/v1/chat/completions", chat("qwen4"))

    assert len(transport.timeouts) == 1
    assert transport.timeouts[0]["connect"] == 5.0
    assert transport.timeouts[0]["read"] == 7200.0


def test_app_uses_configured_connect_and_read_timeouts():
    registry = registry_for([("d1", 1, {"qwen4": {}})])
    transport = RecordingTransport()
    app = create_gateway_app(
        registry,
        {},
        connect_timeout_seconds=7.0,
        inference_read_timeout_seconds=9.0,
        transport=transport,
    )

    asgi_request(app, "POST", "/v1/chat/completions", chat("qwen4"))

    assert len(transport.timeouts) == 1
    assert transport.timeouts[0]["connect"] == 7.0
    assert transport.timeouts[0]["read"] == 9.0


def test_lifespan_marks_state_shutting_down():
    state = state_for_log_level("INFO")
    app = create_gateway_app(state=state)
    states_while_active = []

    async def exercise():
        return await run_lifespan(
            app, lambda: states_while_active.append(state.shutting_down)
        )

    startup, shutdown = asyncio.run(exercise())

    assert startup == {"type": "lifespan.startup.complete"}
    assert shutdown == {"type": "lifespan.shutdown.complete"}
    assert states_while_active == [False]
    assert state.shutting_down is True


def test_lifespan_info_level_suppresses_access_info(caplog):
    access_logger = logging.getLogger("uvicorn.access")
    saved_access_level = access_logger.level
    try:
        caplog.set_level(logging.INFO)
        access_logger.setLevel(logging.INFO)
        app = create_gateway_app(state=state_for_log_level("INFO"))

        def emit_access_record():
            access_logger.info("GET /v1/models")

        asyncio.run(run_lifespan(app, emit_access_record))
        messages = [record.getMessage() for record in caplog.records]
        assert "GET /v1/models" not in messages
    finally:
        access_logger.setLevel(saved_access_level)


def test_lifespan_debug_level_allows_access_info(caplog):
    access_logger = logging.getLogger("uvicorn.access")
    saved_access_level = access_logger.level
    try:
        caplog.set_level(logging.DEBUG)
        access_logger.setLevel(logging.WARNING)
        app = create_gateway_app(state=state_for_log_level("DEBUG"))

        def emit_access_record():
            access_logger.info("GET /v1/models")

        asyncio.run(run_lifespan(app, emit_access_record))
        messages = [record.getMessage() for record in caplog.records]
        assert "GET /v1/models" in messages
    finally:
        access_logger.setLevel(saved_access_level)
