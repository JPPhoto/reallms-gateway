"""Reload family tests (live config reload + state-holder wiring).

Covers (deterministic: injected fakes + event-driven interleaving, NO
sleep-based timing):

- AppState holder (additive): ``create_gateway_app(state=...)`` makes
  the request path read the CURRENT state per request; the default
  (no holder) keeps today's exact behavior (the rest of the suite).
- Reload coroutine directly callable: config v1 -> reload with v2
  (different destinations/groups/credentials) -> new requests use v2;
  an in-flight stream completes on the admitted v1 state (frozen).
- Fail-safe retention: malformed config / missing key file -> the OLD
  state keeps serving and the error is logged naming the file
  (startup stays fail-fast; reload never breaks a live gateway).
- Seeded destinations (the ``models`` key) are FIRST-CLASS - they
  survive a reload rebuild and route + list like any declared ones.
- Strategy instances rebuilt: round-robin rotation state RESETS
  (recorded limitation - pinned).
- Scheduler rebuilt: old stopped (no task leaks), new started with the
  new config's probe knobs.
- Re-disclosure printed on reload; one line per added/removed
  destination with consequence referencing the NEW state.
- Host-guard scope both directions: reload ADDS a credential -> foreign-Host
  requests served per keyed rules; reload REMOVES the global key ->
  foreign Host -> 403 (unauthenticated mode). The guard scope
  recomputes per request from the holder (never frozen at
  construction).
- SIGHUP wiring: ONE test - a real signal to self schedules the reload
  task on the serving loop. Rapid SIGHUPs serialize (queue: one reload
  task at a time - the pinned fail-safe choice).
- A reload whose local was_started is stale must NOT start
  the new scheduler after shutdown began (shutting_down flag).
- The chained-reload wrapper retrieves + logs the task's exception
  (covers the post-swap disclosure/availability path).
- log_level re-applied on a COMMITTED reload (root + uvicorn loggers
  follow the new config); an aborted reload touches nothing.

Fakes only - never a real backend.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal

import httpx
import pytest

from reallms_gateway import __main__ as entry
from reallms_gateway.gateway.state import AppState
from reallms_gateway.gateway.upstream import create_gateway_app

from gateway_stream_fakes import gated_stream_handler
from test_gateway_mapping import MINIMAL, write_config as write_base_config
from test_gateway_wiring import (
    _assert_info_knob_gate, _chat, _client,
    _emit_info_records_and_check, _ok)

GW_KEY = "gw-secret-one"
GW2_KEY = "gw-secret-two"

# v1: one destination d1 (seeded), group qwen4, NO credentials (unauthenticated)
V1 = MINIMAL + """

[gateway.model_groups]
qwen4 = "qwen4*"

[gateway.destinations.d1]
base_url = "http://d1.invalid:1"
models = ["Qwen4-A"]
"""

# v2: destination d2 (seeded; d1 removed), groups qwen4 + mini, GLOBAL key
V2 = MINIMAL + """

[gateway.model_groups]
qwen4 = "qwen4*"
mini = "mini*"

[gateway.destinations.d2]
base_url = "http://d2.invalid:2"
models = ["Qwen4-B", "Mini-X"]

[gateway.upstream]
api_key_file = "gw2.key"
"""

# signal-test v2: destination d2, no credentials (simplest observable swap)
V2B = MINIMAL + """

[gateway.destinations.d2]
base_url = "http://d2.invalid:2"
"""

# round-robin pair: d1 (priority 0, seeded) + d2 (priority 1, seeded), both serve qwen4
RR = MINIMAL + """
selection_policy = "round-robin"

[gateway.model_groups]
qwen4 = "qwen4*"

[gateway.destinations.d1]
base_url = "http://d1.invalid:1"
priority = 0
models = ["Qwen4-A"]

[gateway.destinations.d2]
base_url = "http://d2.invalid:2"
priority = 1
models = ["Qwen4-B"]
"""

# probe-knob variants: v1 (2.0/3600, d1) / v2 (4.0/3600, d2 + d3)
PROBE_V1 = MINIMAL + """
probe_timeout_seconds = 2.0
heartbeat_interval_seconds = 3600.0

[gateway.model_groups]
qwen4 = "qwen4*"

[gateway.destinations.d1]
base_url = "http://d1.invalid:1"
"""

PROBE_V2 = MINIMAL + """
probe_timeout_seconds = 4.0
heartbeat_interval_seconds = 3600.0

[gateway.destinations.d2]
base_url = "http://d2.invalid:2"

[gateway.destinations.d3]
base_url = "http://d3.invalid:3"
"""

# topology variants: v1 declares d1 (seeded) + d2; v2 declares d1 + d3 (seeded)
TOPO_V1 = MINIMAL + """

[gateway.model_groups]
qwen4 = "qwen4*"

[gateway.destinations.d1]
base_url = "http://d1.invalid:1"
models = ["Qwen4-A"]

[gateway.destinations.d2]
base_url = "http://d2.invalid:2"
"""

TOPO_V2 = MINIMAL + """

[gateway.model_groups]
qwen4 = "qwen4*"

[gateway.destinations.d1]
base_url = "http://d1.invalid:1"

[gateway.destinations.d3]
base_url = "http://d3.invalid:3"
models = ["Qwen4-B"]
"""

# keyed v1: d1 (seeded) + global key from gw.key
KEY_V1 = MINIMAL + """

[gateway.model_groups]
qwen4 = "qwen4*"

[gateway.destinations.d1]
base_url = "http://d1.invalid:1"
models = ["Qwen4-A"]

[gateway.upstream]
api_key_file = "gw.key"
"""

# v2 referencing a key file that was NEVER written (fail-safe row)
MISSING_KEY_V2 = MINIMAL + """

[gateway.model_groups]
qwen4 = "qwen4*"

[gateway.destinations.d2]
base_url = "http://d2.invalid:2"

[gateway.upstream]
api_key_file = "missing.key"
"""


def _state_for(config_path) -> AppState:
    """State built through the SAME assembly the startup/reload use
    (load -> seeded registry)."""
    state, _config = entry._assemble(config_path)
    return AppState(current=state)


def _error_records(caplog, needle: str) -> list[str]:
    return [record.getMessage() for record in caplog.records
            if record.levelname == "ERROR" and needle in record.getMessage()]


def _fail_safe_fixture(tmp_path):
    """One V1 state + serving app: the fail-safe retention tests
    corrupt ONE input and assert the OLD state keeps serving.
    Returns (config_path, state, app)."""
    config_path = write_base_config(tmp_path, V1)
    state = _state_for(config_path)
    app = create_gateway_app(state=state,
                             transport=httpx.MockTransport(_ok))
    return config_path, state, app


async def _assert_old_state_serves(state, app, old_registry):
    """The OLD state keeps serving: the registry was never swapped and
    the presented view still lists qwen4."""
    assert state.current.registry is old_registry
    async with _client(app) as client:
        r = await client.get("/v1/models")
        assert {m["id"] for m in r.json()["data"]} == {"qwen4"}


# -- secret hygiene: the state snapshot is repr/str-excluded -------------------


def test_gateway_state_repr_excludes_secrets():
    # GatewayState carries the credential surface
    # (global key + per-model overrides); neither secret may appear in
    # repr/str - the Config repr=False discipline extended to the state
    # snapshot (AppState's repr delegates to GatewayState).
    from reallms_gateway.gateway.registry import DestinationRegistry
    from reallms_gateway.gateway.state import GatewayState

    state = GatewayState(
        registry=DestinationRegistry(),
        groups={},
        degradation_policy="hide",
        global_api_key="STATE-GLOBAL-SECRET",
        model_keys={"qwen4": "STATE-OVERRIDE-SECRET"},
        selection_policy=None,
        selection_policy_overrides={})
    blob = repr(state) + str(state)
    assert "STATE-GLOBAL-SECRET" not in blob
    assert "STATE-OVERRIDE-SECRET" not in blob


# -- additive contract: the holder is optional, the inputs are checked ---------


def test_app_without_state_or_registry_fails_fast():
    # fail fast at the boundary: neither state nor registry+groups is a
    # confusing AttributeError deep in the assembly
    with pytest.raises(ValueError):
        create_gateway_app()


# -- (a) reload swaps state: new requests use v2, in-flight completes on v1 ----


async def test_reload_new_requests_use_v2_inflight_completes_on_v1(tmp_path):
    config_path = write_base_config(tmp_path, V1)
    state = _state_for(config_path)

    chunks = [
        b'data: {"model": "Qwen4-A", "choices": [{"delta": '
        b'{"content": "Hel"}}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    started, gate = asyncio.Event(), asyncio.Event()
    handler, contacted = gated_stream_handler(chunks, started, gate,
                                              "Qwen4-B")

    app = create_gateway_app(state=state,
                             transport=httpx.MockTransport(handler))
    async with _client(app) as client:
        async def collect() -> bytes:
            out = bytearray()
            async with client.stream(
                    "POST", "/v1/chat/completions",
                    json=_chat(stream=True)) as r:
                assert r.status_code == 200
                async for chunk in r.aiter_bytes():
                    out.extend(chunk)
            return bytes(out)

        task = asyncio.create_task(collect())
        try:
            # the stream is IN FLIGHT on v1 (d1 contacted)
            await asyncio.wait_for(started.wait(), timeout=10.0)
            assert contacted == ["d1.invalid"]
            # operator edits the config file: v2 swaps the
            # destinations/groups/credentials (the reload re-reads
            # config.toml ONLY - no other input feeds the state)
            (tmp_path / "gw2.key").write_text(GW2_KEY + "\n")
            v2_path = tmp_path / "config-v2.toml"
            v2_path.write_text(V2)
            assert await entry._reload_gateway(
                state, str(v2_path)) is True
            gate.set()
            raw = await asyncio.wait_for(task, timeout=10.0)
        finally:
            if not task.done():
                task.cancel()
    # the in-flight stream COMPLETED on the admitted v1 state: every
    # chunk, model rewrite back to the presented name
    assert raw.endswith(b"data: [DONE]\n\n")
    assert b'"model": "qwen4"' in raw
    # NEW requests use v2: the v2 registry (d2 only) + v2 credentials
    async with _client(app) as client:
        r = await client.post(
            "/v1/chat/completions", json=_chat(),
            headers={"Authorization": f"Bearer {GW2_KEY}"})
        assert r.status_code == 200
        assert contacted == ["d1.invalid", "d2.invalid"]
        # the v2 model GROUPS are visible (qwen4 + mini over d2)
        r = await client.get(
            "/v1/models",
            headers={"Authorization": f"Bearer {GW2_KEY}"})
        assert {m["id"] for m in r.json()["data"]} == {"qwen4", "mini"}


# -- (b) SIGHUP wiring: ONE test - a real signal schedules the reload task -----


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="requires POSIX SIGHUP")
async def test_sighup_schedules_reload_task(monkeypatch, tmp_path, capsys):
    config_path = write_base_config(tmp_path, V1)
    state = _state_for(config_path)
    done = asyncio.Event()
    real = entry._reload_gateway

    async def spy(app_state, cfg_path):
        result = await real(app_state, cfg_path)
        done.set()
        return result

    monkeypatch.setattr(entry, "_reload_gateway", spy)
    state.on_sighup = entry._make_sighup_handler(
        state, str(config_path))
    app = create_gateway_app(state=state,
                             transport=httpx.MockTransport(_ok))
    # the operator edits the config IN PLACE before the signal
    config_path.write_text(V2B)
    async with app.router.lifespan_context(app):
        os.kill(os.getpid(), signal.SIGHUP)
        await asyncio.wait_for(done.wait(), timeout=10.0)
    out = capsys.readouterr().out
    # the reload ran: disclosure re-printed through the sanitized renderer
    assert "config reloaded" in out
    assert "gateway startup policy\n" in out
    # the reloaded state is serving: the v2 destination replaced v1's
    assert [d.base_url
            for d in state.current.registry.destinations] == [
        "http://d2.invalid:2"]


@pytest.mark.parametrize("sighup_available", [False, True])
async def test_lifespan_without_signal_support(monkeypatch, tmp_path, caplog,
                                               sighup_available):
    """Windows and loops lacking signal handlers still start and stop normally."""
    config_path = write_base_config(tmp_path, V1)
    state = _state_for(config_path)
    state.on_sighup = entry._make_sighup_handler(state, str(config_path))
    loop = asyncio.get_running_loop()

    def add_handler(*args):
        if not sighup_available:
            pytest.fail("signal registration attempted without SIGHUP")
        raise NotImplementedError("loop does not implement signal handlers")

    def remove_handler(*args):
        pytest.fail("attempted to remove a signal handler that was never installed")

    if sighup_available:
        # A synthetic signal number is enough: the fake loop never registers it.
        monkeypatch.setattr(signal, "SIGHUP", signal.SIGINT, raising=False)
    else:
        monkeypatch.delattr(signal, "SIGHUP", raising=False)
    monkeypatch.setattr(loop, "add_signal_handler", add_handler)
    monkeypatch.setattr(loop, "remove_signal_handler", remove_handler)

    # Stub the probe scheduler so no network or real simulator is involved.
    events = []
    monkeypatch.setattr(state.current.scheduler, "start", lambda: events.append("start"))

    async def stop():
        events.append("stop")

    monkeypatch.setattr(state.current.scheduler, "stop", stop)
    app = create_gateway_app(state=state, transport=httpx.MockTransport(_ok))
    async with app.router.lifespan_context(app):
        assert state.scheduler_started is True
        assert state.shutting_down is False
    assert events == ["start", "stop"]
    assert state.shutting_down is True
    assert state.scheduler_started is False
    assert "SIGHUP reload unavailable" in caplog.text
    assert "restart" in caplog.text


async def test_lifespan_signal_registration_runtime_error_propagates(
        monkeypatch, tmp_path):
    """A RuntimeError from add_signal_handler is a real misconfiguration
    (loop not running, not the main thread) and must surface; only
    NotImplementedError degrades gracefully. Pins the narrowness of the
    production catch: broadening it would pass the degradation cases
    above while swallowing real errors."""
    config_path = write_base_config(tmp_path, V1)
    state = _state_for(config_path)
    state.on_sighup = entry._make_sighup_handler(state, str(config_path))
    loop = asyncio.get_running_loop()
    # Registration is only attempted where the platform HAS SIGHUP;
    # force the precondition so this pin tests the LOOP's behavior,
    # not the host platform's. A synthetic number is enough: the fake
    # loop never registers it.
    monkeypatch.setattr(signal, "SIGHUP", signal.SIGINT, raising=False)

    def add_handler(*args):
        raise RuntimeError("loop does not support signal handlers")

    monkeypatch.setattr(loop, "add_signal_handler", add_handler)
    app = create_gateway_app(state=state, transport=httpx.MockTransport(_ok))
    with pytest.raises(RuntimeError,
                       match="does not support signal handlers"):
        async with app.router.lifespan_context(app):
            pass


# -- rapid SIGHUPs serialize: queue, one reload task at a time (pinned) --------


async def test_rapid_sighups_serialize_one_reload_at_a_time(monkeypatch,
                                                            tmp_path):
    config_path = write_base_config(tmp_path, V1)
    state = _state_for(config_path)
    entered = asyncio.Event()
    gate = asyncio.Event()
    second_done = asyncio.Event()
    order: list[str] = []
    real = entry._reload_gateway

    async def spy(app_state, cfg_path):
        order.append("enter")
        if len(order) == 1:
            entered.set()
            await gate.wait()  # the first reload is slow
        result = await real(app_state, cfg_path)
        order.append("done")
        if len(order) == 4:
            second_done.set()
        return result

    monkeypatch.setattr(entry, "_reload_gateway", spy)
    handler = entry._make_sighup_handler(state, str(config_path))
    handler()  # first SIGHUP
    handler()  # second SIGHUP arrives while the first reload runs
    await asyncio.wait_for(entered.wait(), timeout=10.0)
    # the second reload has reached the serialization point but has NOT
    # started (queue: one task at a time)
    assert order == ["enter"]
    gate.set()
    await asyncio.wait_for(second_done.wait(), timeout=10.0)
    # strict serialization: the second entered only after the first
    # completed - no overlap, no lost reload
    assert order == ["enter", "done", "enter", "done"]


# -- (c) fail-safe retention: old state serves, error names the file -----------


async def test_reload_malformed_config_keeps_old_state(tmp_path, caplog):
    config_path, state, app = _fail_safe_fixture(tmp_path)
    old_registry = state.current.registry
    config_path.write_text("!!! not valid TOML [[[\n")
    caplog.set_level(logging.ERROR)
    assert await entry._reload_gateway(
        state, str(config_path)) is False
    # the OLD state keeps serving (identity: never swapped)
    await _assert_old_state_serves(state, app, old_registry)
    # the error is logged naming the file
    assert _error_records(caplog, str(config_path))


async def test_reload_missing_key_file_keeps_old_state(tmp_path, caplog):
    config_path, state, app = _fail_safe_fixture(tmp_path)
    old_registry = state.current.registry
    v2_path = tmp_path / "config-v2.toml"
    v2_path.write_text(MISSING_KEY_V2)  # references missing.key
    caplog.set_level(logging.ERROR)
    assert await entry._reload_gateway(state, str(v2_path)) is False
    await _assert_old_state_serves(state, app, old_registry)
    # the error is logged naming the key file (via the config error)
    assert _error_records(caplog, str(tmp_path / "missing.key"))


# -- (e2) seeded destinations are first-class across reload ----------------------


async def test_reload_seeded_endpoints_survive_and_route(tmp_path):
    # A destination declared with a seeded `models` list lists +
    # routes like any declared destination; the reload (config.toml
    # ONLY) rebuilds it identically.
    config_text = V1 + """
[gateway.destinations.px]
base_url = "http://px.invalid:9"
models = ["Px-Model"]
"""
    config_path = write_base_config(tmp_path, config_text)
    state = _state_for(config_path)
    # the seeded destination IS a destination of the built state
    assert [d.base_url for d in state.current.registry.destinations] == [
        "http://d1.invalid:1", "http://px.invalid:9"]
    app = create_gateway_app(state=state,
                             transport=httpx.MockTransport(_ok))
    async with _client(app) as client:
        listed = {m["id"] for m in
                  (await client.get("/v1/models")).json()["data"]}
        assert {"qwen4", "Px-Model"} <= listed  # seeded model listed
        r = await client.post("/v1/chat/completions",
                              json=_chat("Px-Model"))
        assert r.status_code == 200  # seeded endpoint ROUTES
    # a SIGHUP-style reload rebuilds the seeded destination identically
    v2_path = tmp_path / "config-v2.toml"
    v2_path.write_text(config_text)
    assert await entry._reload_gateway(
        state, str(v2_path)) is True
    assert [d.base_url for d in state.current.registry.destinations] == [
        "http://d1.invalid:1", "http://px.invalid:9"]


# -- (d) strategy instances rebuilt: rotation state resets (pinned) ------------


async def test_reload_rebuilds_strategy_instances_rotation_resets(tmp_path):
    config_path = write_base_config(tmp_path, RR)
    state = _state_for(config_path)
    contacted: list[str] = []

    def handler(request):
        contacted.append(request.url.host)
        return httpx.Response(200, json={"model": "m", "choices": []})

    app = create_gateway_app(state=state,
                             transport=httpx.MockTransport(handler))
    async with _client(app) as client:
        r = await client.post("/v1/chat/completions", json=_chat())
        assert r.status_code == 200
        # round-robin offset 0: d1 (priority 0) leads
        assert contacted == ["d1.invalid"]
        old_overrides = state.current.selection_policy_overrides
        v2_path = tmp_path / "config-v2.toml"
        v2_path.write_text(RR)  # identical config, new file
        assert await entry._reload_gateway(
            state, str(v2_path)) is True
        # REBUILT: a fresh instance per presented name (not migrated)
        assert state.current.selection_policy_overrides is not old_overrides
        assert (state.current.selection_policy_overrides["qwen4"]
                is not old_overrides["qwen4"])
        r = await client.post("/v1/chat/completions", json=_chat())
        assert r.status_code == 200
        # rotation state RESET: the rebuilt instance leads d1 again
        # (a carried-over offset would lead d2)
        assert contacted == ["d1.invalid", "d1.invalid"]


# -- (e) scheduler rebuilt: old stopped (no leaks), new started, new knobs -----


async def test_reload_rebuilds_scheduler_old_stopped_new_started(
        monkeypatch, tmp_path):
    from reallms_gateway.gateway import probe as probe_module

    built: list = []
    starts: list = []
    stops: list = []
    real = probe_module.ProbeScheduler

    class Spy(real):
        def __init__(self, *args, **kwargs):
            self.kwargs = kwargs
            built.append(self)
            super().__init__(*args, **kwargs)

        def start(self):
            starts.append(self)
            super().start()

        async def stop(self):
            stops.append(self)
            await super().stop()

    monkeypatch.setattr(probe_module, "ProbeScheduler", Spy)
    config_path = write_base_config(tmp_path, PROBE_V1)
    state = _state_for(config_path)
    app = create_gateway_app(state=state,
                             transport=httpx.MockTransport(_ok))
    v2_path = tmp_path / "config-v2.toml"
    v2_path.write_text(PROBE_V2)
    async with app.router.lifespan_context(app):
        # the lifespan started the v1 scheduler with the v1 knobs
        assert len(built) == 1
        assert built[0].kwargs["probe_timeout_seconds"] == 2.0
        assert built[0].kwargs["heartbeat_interval_seconds"] == 3600.0
        assert built[0].kwargs["stale_after_seconds"] == 60.0
        assert starts == [built[0]]
        assert await entry._reload_gateway(state, str(v2_path)) is True
        # OLD stopped exactly once (by the reload); NEW started with the
        # NEW config's probe knobs
        assert stops == [built[0]]
        assert len(built) == 2
        assert built[1].kwargs["probe_timeout_seconds"] == 4.0
        assert built[1].kwargs["heartbeat_interval_seconds"] == 3600.0
        assert built[1].kwargs["stale_after_seconds"] == 60.0
        assert starts == [built[0], built[1]]
    # shutdown stopped the CURRENT (new) scheduler; no task leaks
    assert stops == [built[0], built[1]]
    leaked = {task for task in asyncio.all_tasks()
              if task is not asyncio.current_task()}
    assert not leaked


# -- (f) re-disclosure + topology lines (consequence -> NEW state) ---------------


async def test_reload_rediscloses_and_emits_topology_lines(
        tmp_path, capsys, caplog):
    config_path = write_base_config(tmp_path, TOPO_V1)
    state = _state_for(config_path)
    app = create_gateway_app(state=state,
                             transport=httpx.MockTransport(_ok))
    # the operator swaps the second destination: v2 declares d1 (now
    # WITHOUT a seed) + d3 (seeded)
    v2_path = tmp_path / "config-v2.toml"
    v2_path.write_text(TOPO_V2)
    caplog.set_level(logging.INFO)
    assert await entry._reload_gateway(
        state, str(v2_path)) is True
    # Re-disclosure through the SAME sanitized renderer, with a
    # one-line reload prefix; the block reflects the NEW config
    out = capsys.readouterr().out
    assert "config reloaded" in out
    assert "gateway startup policy\n" in out
    # the NEW state's candidate: d3 declared + seeded, serving qwen4
    # (d1 declares no models in the v2 world)
    assert ("    1. d3 | provenance=declared "
            "| priority=none | health: unknown (not yet probed)") in out
    # One line per ADDED/REMOVED destination through the existing
    # sink; the consequence references the NEW registry + groups
    lines = [record.getMessage() for record in caplog.records
             if record.name == "reallms_gateway.__main__"]
    assert "availability: d2 removed" in lines
    assert ("availability: d3 registered; "
            "view: qwen4 served by d3") in lines
    # removals report before additions (deterministic order)
    assert lines.index("availability: d2 removed") < lines.index(
        "availability: d3 registered; view: qwen4 served by d3")
    # exactly ONE candidate view per committed reload: the dump after
    # the event loop (the reload sink suppresses the per-event view,
    # so N topology events do NOT produce N identical dumps)
    views = [m for m in lines if m.startswith("gateway candidate health")]
    assert len(views) == 1


async def test_reload_logs_complete_candidate_view_without_topology_change(
        tmp_path, caplog):
    # operator scenario: a reload with NO destination change - no
    # registered/removed line fires - the COMPLETE candidate map is
    # still logged once (the live topology is visible on every
    # committed reload; health as of the swap: unknown until the new
    # scheduler's first probe round)
    config_path = write_base_config(tmp_path, V1)
    state = _state_for(config_path)
    v2_path = tmp_path / "config-v2.toml"
    v2_path.write_text(V1)
    caplog.set_level(logging.INFO)
    assert await entry._reload_gateway(state, str(v2_path)) is True
    lines = [record.getMessage() for record in caplog.records
             if record.name == "reallms_gateway.__main__"]
    # no availability line fired (no destination changed) ...
    assert not [m for m in lines if m.startswith("availability:")]
    # ... but the complete candidate map was logged exactly once
    views = [m for m in lines if m.startswith("gateway candidate health")]
    assert len(views) == 1
    assert "d1 | provenance=declared" in views[0]
    assert "health: unknown (not yet probed)" in views[0]


# -- (g) the guard scope recomputes per request from the holder -----------------


async def test_reload_adding_credential_recomputes_host_guard_scope(
        tmp_path):
    config_path, state, app = _fail_safe_fixture(tmp_path)
    async with _client(app) as client:
        # v1: unauthenticated mode - the pre-parse guard is armed
        r = await client.post(
            "/v1/chat/completions", json=_chat(),
            headers={"Host": "evil.example"})
        assert r.status_code == 403
        # reload ADDS the global key: the guard scope must recompute -
        # keyed rules apply to NEW requests (a frozen scope would keep
        # the unauthenticated guard armed and 403 these)
        (tmp_path / "gw.key").write_text(GW_KEY + "\n")
        v2_path = tmp_path / "config-v2.toml"
        v2_path.write_text(KEY_V1)
        assert await entry._reload_gateway(state, str(v2_path)) is True
        r = await client.post(
            "/v1/chat/completions", json=_chat(),
            headers={"Host": "evil.example",
                     "Authorization": f"Bearer {GW_KEY}"})
        assert r.status_code == 200  # keyed: served under foreign Host
        r = await client.post(
            "/v1/chat/completions", json=_chat(),
            headers={"Host": "evil.example"})
        assert r.status_code == 401  # keyed: bearer auth is THE defense
        r = await client.get(
            "/v1/models",
            headers={"Host": "evil.example",
                     "Authorization": f"Bearer {GW_KEY}"})
        assert r.status_code == 200


async def test_reload_removing_global_key_rearms_host_guard(tmp_path):
    (tmp_path / "gw.key").write_text(GW_KEY + "\n")
    config_path = write_base_config(tmp_path, KEY_V1)
    state = _state_for(config_path)
    app = create_gateway_app(state=state,
                             transport=httpx.MockTransport(_ok))
    async with _client(app) as client:
        # v1: keyed deployment - foreign Host without a key -> 401
        r = await client.post(
            "/v1/chat/completions", json=_chat(),
            headers={"Host": "evil.example"})
        assert r.status_code == 401
        # reload REMOVES the global key: the guard must re-arm -
        # foreign Host on the now-unauthenticated deployment -> 403
        v2_path = tmp_path / "config-v2.toml"
        v2_path.write_text(V1)
        assert await entry._reload_gateway(state, str(v2_path)) is True
        r = await client.post(
            "/v1/chat/completions", json=_chat(),
            headers={"Host": "evil.example"})
        assert r.status_code == 403


async def test_reload_host_check_off_serves_foreign_host(tmp_path):
    # The guard scope recomputes the KNOB too: serve with the defense
    # ON (the default), rewrite the config with host_check = false,
    # reload -> foreign Host served WITHOUT a restart.
    config_path = write_base_config(tmp_path, V1)
    state = _state_for(config_path)
    app = create_gateway_app(state=state,
                             transport=httpx.MockTransport(_ok))
    async with _client(app) as client:
        # defense ON (default): foreign Host -> 403 on both routes
        r = await client.get("/v1/models",
                             headers={"Host": "evil.example"})
        assert r.status_code == 403
        r = await client.post("/v1/chat/completions", json=_chat(),
                              headers={"Host": "evil.example"})
        assert r.status_code == 403
    # the operator turns the defense off; the knob lands in [gateway]
    # BEFORE any sub-table (a bare key after a table header would
    # belong to that table)
    v2_path = tmp_path / "config-v2.toml"
    v2_path.write_text(
        V1.replace("[gateway]\n", "[gateway]\nhost_check = false\n", 1))
    assert await entry._reload_gateway(state, str(v2_path)) is True
    async with _client(app) as client:
        r = await client.get("/v1/models",
                             headers={"Host": "evil.example"})
        assert r.status_code == 200
        r = await client.post("/v1/chat/completions", json=_chat(),
                              headers={"Host": "evil.example"})
        assert r.status_code == 200


# -- a reload resuming after shutdown began must not start
# the replacement scheduler (stale was_started local) -------------------------


class _CountingScheduler:
    """Fake probe scheduler: counts start/stop calls, spawns NO tasks
    (the shutdown-race test must never spawn real probe work)."""

    instances: list = []

    def __init__(self, *args, **kwargs):
        self.starts = 0
        self.stops = 0
        _CountingScheduler.instances.append(self)

    def start(self):
        self.starts += 1

    async def stop(self):
        self.stops += 1


async def test_reload_after_shutdown_began_skips_new_scheduler_start(
        monkeypatch, tmp_path):
    from reallms_gateway.gateway import probe as probe_module

    del _CountingScheduler.instances[:]
    monkeypatch.setattr(probe_module, "ProbeScheduler", _CountingScheduler)
    config_path = write_base_config(tmp_path, V1)
    state = _state_for(config_path)
    # the flag exists on the holder (RED pre-fix: AttributeError - the
    # field IS the resolution's mechanism)
    assert state.shutting_down is False
    # the race: the reload read was_started = True; the lifespan finally
    # has run (or runs during the reload's stop await) and marks
    # shutdown + stopped the scheduler
    state.scheduler_started = True
    state.shutting_down = True
    v2_path = tmp_path / "config-v2.toml"
    v2_path.write_text(V2B)
    old_registry = state.current.registry
    assert await entry._reload_gateway(state, str(v2_path)) is True
    # the swap stands (harmless: the server is already down)...
    assert state.current.registry is not old_registry
    assert [d.base_url for d in state.current.registry.destinations] == [
        "http://d2.invalid:2"]
    # ...but the NEW scheduler is NEVER started (no post-shutdown probe
    # tasks); the old one was stopped by the reload
    old, new = _CountingScheduler.instances
    assert old.stops == 1
    assert new.starts == 0
    assert state.scheduler_started is False


async def test_aborted_reload_keeps_old_scheduler_running(
        monkeypatch, tmp_path, caplog):
    # Direct pin of the stop-AFTER-commit ordering: an ABORTED reload
    # never stops the old probe scheduler - the fail-safe row keeps
    # the old state FULLY serving, probing included. The shutdown-race
    # test above catches a stop-before-build mutation only via flag
    # bookkeeping; this test asserts the invariant itself.
    from reallms_gateway.gateway import probe as probe_module

    del _CountingScheduler.instances[:]
    monkeypatch.setattr(probe_module, "ProbeScheduler", _CountingScheduler)
    config_path, state, app = _fail_safe_fixture(tmp_path)
    # the scheduler ran (the lifespan started it): the reload reads
    # was_started = True
    state.scheduler_started = True
    old_state = state.current
    old_scheduler = old_state.scheduler
    assert isinstance(old_scheduler, _CountingScheduler)
    # the operator corrupts the config -> the reload aborts
    config_path.write_text("!!! not valid TOML [[[\n")
    caplog.set_level(logging.ERROR)
    assert await entry._reload_gateway(
        state, str(config_path)) is False
    # the fail-safe row: the old state keeps serving WITH probing -
    # the old scheduler was NOT stopped
    await _assert_old_state_serves(state, app, old_state.registry)
    assert old_scheduler.stops == 0
    # the abort is logged naming the file
    assert _error_records(caplog, str(config_path))

    # a NON-ConfigError build failure logs type + message; the old
    # state keeps serving and the scheduler is STILL not stopped
    def boom(_path):
        raise ValueError("synthetic build failure")

    monkeypatch.setattr(entry, "_assemble", boom)
    assert await entry._reload_gateway(
        state, str(config_path)) is False
    assert old_scheduler.stops == 0
    assert _error_records(caplog, "ValueError: synthetic build failure")


async def test_lifespan_shutdown_marks_state_shutting_down(tmp_path):
    config_path = write_base_config(tmp_path, V1)
    state = _state_for(config_path)
    app = create_gateway_app(state=state,
                             transport=httpx.MockTransport(_ok))
    # RED pre-fix: AttributeError - the field does not exist yet
    assert state.shutting_down is False
    async with app.router.lifespan_context(app):
        assert state.shutting_down is False
    # the lifespan finally marks shutdown (a reload paused at its
    # stop await sees the flag when it resumes)
    assert state.shutting_down is True


# -- the chained-reload wrapper retrieves + logs the task's exception
# (no "exception was never retrieved"; covers the post-swap
# disclosure/availability path - record-only) ------------------------------------


async def _run_one_chained_reload(monkeypatch, state, config_path):
    """Drive the SIGHUP handler ONCE: the spy captures the chained
    task and signals when the reload entered; returns the task (event-
    driven handoff, no sleep timing)."""
    captured: list = []
    started = asyncio.Event()
    real = entry._reload_gateway

    async def spy(app_state, cfg_path):
        captured.append(asyncio.current_task())
        started.set()
        return await real(app_state, cfg_path)

    monkeypatch.setattr(entry, "_reload_gateway", spy)
    handler = entry._make_sighup_handler(state, str(config_path))
    handler()
    await asyncio.wait_for(started.wait(), timeout=10.0)
    return captured[0]


async def test_chained_reload_task_logs_post_swap_failure(
        monkeypatch, tmp_path, caplog):
    config_path = write_base_config(tmp_path, V1)
    state = _state_for(config_path)
    old_registry = state.current.registry
    config_path.write_text(V2B)  # the operator's edit: v2 targets d2

    # The post-swap disclosure render raises
    # (the renderer fails after the swap). The swap already happened.
    def boom(*args, **kwargs):
        raise RuntimeError("disclosure render failed mid-reload")

    monkeypatch.setattr(entry, "_disclosure_inputs", boom)
    caplog.set_level(logging.ERROR)
    task = await _run_one_chained_reload(monkeypatch, state, config_path)
    # pre-fix: the task's exception was never retrieved - awaiting it
    # here re-raises (the RED); post-fix the wrapper logs and the task
    # completes cleanly
    await asyncio.wait_for(task, timeout=10.0)
    assert task.done() and task.exception() is None
    # the failure is logged: type name + message only (never key
    # material)
    msgs = [r.getMessage() for r in caplog.records
            if r.levelname == "ERROR"]
    assert any("RuntimeError" in m
               and "disclosure render failed mid-reload" in m
               for m in msgs)
    # serving state intact: the swap stands
    assert state.current.registry is not old_registry
    assert [d.base_url for d in state.current.registry.destinations] == [
        "http://d2.invalid:2"]


async def test_chained_reload_task_logs_nothing_on_success(
        monkeypatch, tmp_path, caplog):
    # pin: the chained-reload wrapper adds NO log output to the successful path
    config_path = write_base_config(tmp_path, V1)
    state = _state_for(config_path)
    config_path.write_text(V2B)
    caplog.set_level(logging.ERROR)
    task = await _run_one_chained_reload(monkeypatch, state, config_path)
    await asyncio.wait_for(task, timeout=10.0)
    assert not [r for r in caplog.records if r.levelname == "ERROR"]


# -- log_level re-applied on a COMMITTED reload ----------------------------------

# uvicorn's logging surface: the dictConfig loggers plus the asgi
# logger Config.configure_logging touches (verified against the
# installed uvicorn 0.56.0).
UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access",
                   "uvicorn.asgi")


def _saved_logger_levels(names) -> dict:
    return {name: logging.getLogger(name).level for name in names}


def _restore_logger_levels(saved: dict) -> None:
    for name, level in saved.items():
        logging.getLogger(name).setLevel(level)


async def test_reload_reapplies_log_level(tmp_path):
    # the knob follows the config through a committed reload: the root
    # logger AND uvicorn's loggers (and httpx) take the NEW config's
    # level at the commit point
    root = logging.getLogger()
    previous_root = root.level
    previous_uvicorn = _saved_logger_levels(UVICORN_LOGGERS + ("httpx",))
    root.setLevel(logging.INFO)
    try:
        config_path = write_base_config(tmp_path, V1)
        state = _state_for(config_path)
        v2_text = MINIMAL + """
log_level = "DEBUG"

[gateway.model_groups]
qwen4 = "qwen4*"

[gateway.destinations.d1]
base_url = "http://d1.invalid:1"
models = ["Qwen4-A"]
"""
        v2_path = tmp_path / "config-v2.toml"
        v2_path.write_text(v2_text)
        assert await entry._reload_gateway(state, str(v2_path)) is True
        assert root.level == logging.DEBUG
        for name in UVICORN_LOGGERS:
            assert logging.getLogger(name).level == logging.DEBUG
        # the per-request family follows the DEBUG knob (gate open)
        assert logging.getLogger("httpx").level == logging.DEBUG
    finally:
        root.setLevel(previous_root)
        _restore_logger_levels(previous_uvicorn)


async def test_aborted_reload_keeps_log_level(tmp_path):
    # fail-safe: an aborted reload (ConfigError before the commit)
    # never touches the effective level - root, uvicorn loggers AND
    # httpx keep their saved levels
    root = logging.getLogger()
    previous_root = root.level
    previous_uvicorn = _saved_logger_levels(UVICORN_LOGGERS + ("httpx",))
    root.setLevel(logging.INFO)
    try:
        config_path = write_base_config(tmp_path, V1)
        state = _state_for(config_path)
        bad_path = tmp_path / "config-bad.toml"
        bad_path.write_text(MINIMAL + '\nlog_level = "BOGUS"\n')
        assert await entry._reload_gateway(state, str(bad_path)) is False
        assert root.level == logging.INFO
        for name in UVICORN_LOGGERS:
            assert logging.getLogger(name).level == previous_uvicorn[name]
        assert logging.getLogger("httpx").level == \
            previous_uvicorn["httpx"]
    finally:
        root.setLevel(previous_root)
        _restore_logger_levels(previous_uvicorn)


async def test_committed_reload_gates_per_request_families(tmp_path,
                                                           caplog):
    # the reload re-applies the per-request gate directly (no
    # uvicorn.run in between): at the INFO knob the httpx traces and
    # the uvicorn access log sit at WARNING (silent at INFO) while the
    # gateway's own INFO logging passes
    root = logging.getLogger()
    previous_root = root.level
    saved = _saved_logger_levels(UVICORN_LOGGERS + ("httpx",))
    config_path = write_base_config(tmp_path, V1)
    state = _state_for(config_path)
    v2_path = tmp_path / "config-v2.toml"
    v2_path.write_text(V1)
    caplog.set_level(logging.INFO)
    try:
        assert await entry._reload_gateway(state, str(v2_path)) is True
        assert root.level == logging.INFO
        _assert_info_knob_gate()
        _emit_info_records_and_check(caplog)
    finally:
        _restore_logger_levels(saved)
        root.setLevel(previous_root)
