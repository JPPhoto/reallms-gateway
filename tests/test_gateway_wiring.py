"""Wiring tests: the gateway modules connected to
the running app.

Covers (deterministic: injected fakes + event-driven waits, NO
sleep-based timing):

- Startup disclosure hook: Config -> DisclosureInputs mapping,
  printed ONCE at startup, every disclosure element present
  (fragment pins + one full-output golden), no secrets;
- Log-level knob: the config's log_level reaches the root logger
  and uvicorn.run at serve time; the adapter's per-request
  destination lines log at DEBUG, absent at INFO;
- Probe wiring: config knobs reach ProbeScheduler, the scheduler
  starts on app startup (first round immediate) and stops cleanly on
  shutdown (no task leaks);
- Event sink: render_availability_change -> log.info only when a
  line is warranted (actual transitions logged; no-change probes
  silent); presented-view consequence enrichment (the sink -
  not the scheduler - owns it: registry + model groups in scope);
  capability deltas ride on model-set events and render a
  "; capabilities:" clause ONLY when they move the presented view's
  fields (MIN-window context / ANY-truthy thinking across candidates);
- Refreshed candidate view: the sink logs render_candidate_view
  with each candidate's CURRENT registry health when - and only
  when - an actual availability change is logged; passthrough
  models appear under their own ID; the refusal message never
  echoes a rejected health value;
- Degradation policy: "hide" omits all-probed-down entries from
  /v1/models while chat still attempts them; "error" (operator
  opt-in) fail-fasts 503 on chat and keeps the listing entry; the
  DEFAULT never fails fast on probe state;
- Capability fields via probe.capability_metadata (MIN-window
  context, ANY-truthy thinking; omitted when no hints);
- Policy seam live: apply_policy(default_policy, ...) after
  select_candidates preserves declared order verbatim; the seam
  result drives routing (a reversing stub is observable in failover
  order).

Fakes only - never a real backend.
"""

from __future__ import annotations

import asyncio
import logging

import httpx
import pytest
from httpx import ASGITransport

from reallms_gateway.config import ConfigError, load_config
from reallms_gateway.gateway.disclosure import (
    AvailabilityEvent, CapabilityDelta, render_availability_change)
from reallms_gateway.gateway.policy import build_selection_policy
from reallms_gateway.gateway.probe import ProbeScheduler
from reallms_gateway.gateway.registry import (
    HEALTH_ALIVE,
    HEALTH_DEAD,
    CandidateHealth,
    Destination,
    DestinationRegistry,
    all_candidates_failed_body,
    is_demoted,
)
from reallms_gateway.gateway.upstream import create_gateway_app
from reallms_gateway.__main__ import (
    _availability_sink, _log_availability_event)

from test_gateway_mapping import MINIMAL, write_config as write_base_config

DEST = "http://dest.invalid:8082"


def _ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"model": "m", "choices": []})


def _chat(model: str = "qwen4", **extra) -> dict:
    payload = {"model": model, "messages": [{"role": "user", "content": "hi"}]}
    payload.update(extra)
    return payload


def _paired_registry(hints1=None, hints2=None):
    """Two declared destinations (d1 priority 0, d2 priority 1), each
    serving qwen4 - the paired-candidate fixture for declared order /
    degradation / capability tests."""
    registry = DestinationRegistry([
        Destination(id="d1", base_url="http://d1.invalid:1", priority=0),
        Destination(id="d2", base_url="http://d2.invalid:2", priority=1),
    ])
    providers: dict = {}
    for name, origin, model_id, hints in (
            ("p1", "http://d1.invalid:1", "Qwen4-A", hints1),
            ("p2", "http://d2.invalid:2", "Qwen4-B", hints2)):
        providers[name] = {"base_url": f"{origin}/v1",
                           "models": {model_id: dict(hints or {})}}
        registry.update_models(origin, providers[name]["models"])
    return registry, providers


def _counting_handler(refuse_host=None):
    """200-echo handler recording contacted hosts; ``refuse_host``
    fails at connect level (the only failover trigger)."""
    contacted: list = []

    def handler(request):
        contacted.append(request.url.host)
        if refuse_host is not None and request.url.host == refuse_host:
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, json={"model": "m", "choices": []})

    return handler, contacted


async def _listed(client) -> dict:
    """GET /v1/models -> {presented id: model object}."""
    r = await client.get("/v1/models")
    return {m["id"]: m for m in r.json()["data"]}


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=ASGITransport(app=app),
                             base_url="http://gw")


async def _post_default_chat(registry):
    """Standard single-group app (qwen4) over the ok handler: POST one
    chat completion and return the response. Shared scaffolding for the
    policy-seam tests here and in test_gateway_strategy_wiring (those
    vary the registry / seam, never the request shape)."""
    app = create_gateway_app(registry, {"qwen4": "qwen4*"},
                             transport=httpx.MockTransport(_ok))
    async with _client(app) as client:
        return await client.post("/v1/chat/completions", json=_chat())


# -- config: additive probe knobs + degradation policy -------------------------


def test_probe_knob_defaults(tmp_path):
    # an empty [gateway] section keeps the defaults
    config = load_config(write_base_config(tmp_path))
    assert config.gateway_probe_timeout_seconds == 5.0
    assert config.gateway_heartbeat_interval_seconds == 300.0
    assert config.gateway_stale_after_seconds == 60.0
    assert config.gateway_degradation_policy == "hide"


def test_probe_knobs_configured(tmp_path):
    text = MINIMAL + """
probe_timeout_seconds = 3.0
heartbeat_interval_seconds = 90
stale_after_seconds = 45
degradation_policy = "error"
"""
    config = load_config(write_base_config(tmp_path, text))
    assert config.gateway_probe_timeout_seconds == 3.0
    assert config.gateway_heartbeat_interval_seconds == 90.0
    assert config.gateway_stale_after_seconds == 45.0
    assert config.gateway_degradation_policy == "error"


def test_probe_knob_validation(tmp_path):
    for knob in ("probe_timeout_seconds", "heartbeat_interval_seconds",
                 "stale_after_seconds"):
        text = MINIMAL + f"\n{knob} = 0\n"
        with pytest.raises(ConfigError, match=knob):
            load_config(write_base_config(tmp_path, text))
    text = MINIMAL + '\ndegradation_policy = "bogus"\n'
    with pytest.raises(ConfigError, match="degradation_policy"):
        load_config(write_base_config(tmp_path, text))


def test_probe_interval_knob_is_unknown_option(tmp_path):
    # probe_interval_seconds is not a config name - an obsolete knob
    # name is an unknown option (strict-option discipline; the error
    # lists the allowed options).
    text = MINIMAL + "\nprobe_interval_seconds = 60\n"
    with pytest.raises(ConfigError,
                       match="probe_interval_seconds.*allowed"):
        load_config(write_base_config(tmp_path, text))


# -- serve-mode refusal: clean exit 2, never a traceback --------------------------


def test_serve_mode_config_error_exits_2_cleanly(tmp_path, capsys):
    # a missing/unreadable config in SERVE mode: the clean
    # "configuration error:" message + exit 2 (the bake path's
    # precedent); never a raw traceback escaping main()
    from reallms_gateway import __main__ as entry

    assert entry.main(["--config", str(tmp_path / "nope.toml")]) == 2
    err = capsys.readouterr().err
    assert err.startswith("configuration error:")
    assert "Traceback" not in err


@pytest.mark.parametrize("bake", [False, True])
def test_invalid_utf8_config_exits_2_cleanly(tmp_path, capsys, bake):
    from reallms_gateway import __main__ as entry

    path = tmp_path / "invalid-utf8.toml"
    original = b"[gateway]\n# \xff\n"
    path.write_bytes(original)
    args = ["--config", str(path)]
    if bake:
        args += ["--merge-opencode-config", str(tmp_path / "opencode.json")]
    assert entry.main(args) == 2
    err = capsys.readouterr().err
    assert err.startswith("configuration error:")
    assert "invalid-utf8.toml" in err
    assert "Traceback" not in err
    assert path.read_bytes() == original


# -- startup disclosure hook (once, all elements, sanitized) -----------------------


async def test_startup_disclosure_once_all_elements_no_secrets(monkeypatch,
                                                               tmp_path,
                                                               capsys):
    from reallms_gateway import __main__ as entry

    seen: dict = {}
    monkeypatch.setattr(
        "uvicorn.run",
        lambda app, *, host, port, log_level: seen.update(app=app))
    (tmp_path / "gw.key").write_text("gw-disclosure-secret\n")
    (tmp_path / "ov.key").write_text("ov-disclosure-secret\n")
    # Serve mode with NO opencode input: every destination is declared
    # in the config; the `models` key seeds the known model set so the
    # presented view works before any probe.
    text = MINIMAL + """
probe_timeout_seconds = 3.0
heartbeat_interval_seconds = 90.0
degradation_policy = "error"

[gateway.model_groups]
qwen4 = "qwen4*"

[gateway.destinations.decl1]
base_url = "http://pa.invalid:1"
priority = 0
models = ["Qwen4-X"]

[gateway.destinations.pb]
base_url = "http://pb.invalid:2"
models = ["Qwen4-Y"]

[gateway.upstream]
api_key_file = "gw.key"

[gateway.upstream.model_keys]
qwen4 = "ov.key"
"""
    config_path = write_base_config(tmp_path, text)
    assert entry.main(["--config", str(config_path)]) == 0
    out = capsys.readouterr().out
    # printed EXACTLY once (the renderer's header line)
    assert out.count("gateway startup policy\n") == 1
    # Disclosure elements: presented groups + effective candidate order
    assert "  qwen4 = qwen4*" in out
    assert "candidates per presented model" in out
    assert "  qwen4:" in out
    # declared candidate: provenance + declared priority
    assert ("    1. decl1 | provenance=declared "
            "| priority=0 | health: unknown (not yet probed)") in out
    # The seeded destination pb is a first-class candidate -
    # provenance reads "declared" uniformly ...
    assert ("    2. pb | provenance=declared "
            "| priority=none | health: unknown (not yet probed)") in out
    # probe config + degradation policy
    assert ("probe config: timeout=3.0s heartbeat=90.0s "
            "stale-after=60.0s") in out
    assert "degradation policy: error" in out
    # credential SURFACE structure only - names, never key material
    assert ("credential surface: global key: configured | "
            "per-model overrides: qwen4") in out
    # sanitization: no secret of ANY surface appears in the disclosure
    for secret in ("gw-disclosure-secret", "ov-disclosure-secret"):
        assert secret not in out
    # once at STARTUP, not per request: serving a listing adds nothing
    async with _client(seen["app"]) as client:
        r = await client.get("/v1/models",
                             headers={"Authorization":
                                      "Bearer gw-disclosure-secret"})
    assert r.status_code == 200
    # The seeded view covers BOTH destinations' models at t=0 (no
    # probe ran): qwen4 is listed from the declared seeds alone.
    listed = {m["id"]: m for m in r.json()["data"]}
    assert "qwen4" in listed
    assert "gateway startup policy" not in capsys.readouterr().out


def test_startup_disclosure_full_output_golden(tmp_path):
    # Golden pin: the COMPLETE startup summary for a fixed config,
    # compared by exact equality - any unintended drift in ANY line
    # (headers, candidate block, probe config, policy, credential
    # surface) fails here. The fragment tests pin individual elements;
    # this pins the whole shape.
    from reallms_gateway import __main__ as entry
    from reallms_gateway.gateway.disclosure import render_startup_policy

    text = MINIMAL + """
[gateway.model_groups]
qwen4 = "qwen4*"

[gateway.destinations.d1]
base_url = "http://d1.invalid:1"
priority = 0
models = ["Qwen4-X"]

[gateway.destinations.d2]
base_url = "http://d2.invalid:2"
models = ["Qwen4-Y"]
"""
    config_path = write_base_config(tmp_path, text)
    snapshot, config = entry._assemble(config_path)
    out = render_startup_policy(
        entry._disclosure_inputs(config, snapshot.registry))
    assert out == (
        "gateway startup policy\n"
        "presented model groups (declaration order):\n"
        "  qwen4 = qwen4*\n"
        "candidates per presented model "
        "(effective precedence order):\n"
        "  qwen4:\n"
        "    1. d1 | provenance=declared | priority=0 | "
        "health: unknown (not yet probed)\n"
        "    2. d2 | provenance=declared | priority=none | "
        "health: unknown (not yet probed)\n"
        "probe config: timeout=5.0s heartbeat=300.0s "
        "stale-after=60.0s\n"
        "degradation policy: hide\n"
        "selection policy: precedence | per-model overrides: none\n"
        "credential surface: global key: absent | "
        "per-model overrides: none"
    )


async def test_startup_disclosure_host_check_disabled_line(monkeypatch,
                                                           tmp_path, capsys):
    # Wiring pin: the config knob reaches the disclosure inputs - a
    # config with host_check = false renders the DISABLED line at
    # startup.
    from reallms_gateway import __main__ as entry

    monkeypatch.setattr(
        "uvicorn.run",
        lambda app, *, host, port, log_level: None)
    text = MINIMAL + """
host_check = false

[gateway.model_groups]
qwen4 = "qwen4*"

[gateway.destinations.d1]
base_url = "http://d1.invalid:1"
models = ["Qwen4-X"]
"""
    config_path = write_base_config(tmp_path, text)
    assert entry.main(["--config", str(config_path)]) == 0
    out = capsys.readouterr().out
    assert "host-header defense: DISABLED (host_check = false)" in out


# -- probe knobs reach the scheduler -------------------------------------------


def test_probe_knobs_from_config_reach_scheduler(monkeypatch, tmp_path):
    from reallms_gateway.gateway import probe as probe_module

    recorded: dict = {}
    real = probe_module.ProbeScheduler

    class Spy(real):
        def __init__(self, *args, **kwargs):
            recorded.update(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(probe_module, "ProbeScheduler", Spy)
    monkeypatch.setattr(
        "uvicorn.run",
        lambda app, *, host, port, log_level: None)
    from reallms_gateway import __main__ as entry
    text = MINIMAL + """
probe_timeout_seconds = 3.0
heartbeat_interval_seconds = 90.0
"""
    config_path = write_base_config(tmp_path, text)
    assert entry.main(["--config", str(config_path)]) == 0
    assert recorded["probe_timeout_seconds"] == 3.0
    assert recorded["heartbeat_interval_seconds"] == 90.0
    assert recorded["stale_after_seconds"] == 60.0  # knob default


# -- scheduler lifecycle: start on startup, stop on shutdown -------------------


async def test_scheduler_starts_at_startup_first_round_immediate():
    registry = DestinationRegistry(
        [Destination(id="d1", base_url="http://d1.invalid:1")])
    registry.update_models("http://d1.invalid:1", {"m": {}})
    done = asyncio.Event()

    def sink(event):
        if event.kind == "state_transition":
            done.set()

    async def fetch(candidate):
        return ["m"]

    # huge interval: if startup waited one interval, the event would
    # never fire within the guard timeout
    sched = ProbeScheduler(registry, fetch, probe_timeout_seconds=1.0,
                           heartbeat_interval_seconds=3600.0,
                           stale_after_seconds=60.0, on_event=sink)
    app = create_gateway_app(registry, {},
                             probe_scheduler=sched)
    async with app.router.lifespan_context(app):
        await asyncio.wait_for(done.wait(), timeout=2.0)
        assert registry.health("http://d1.invalid:1").state == HEALTH_ALIVE
    # shutdown: every probe task cancelled + awaited - no leaks
    leaked = {task for task in asyncio.all_tasks()
              if task is not asyncio.current_task()}
    assert not leaked


async def test_app_without_scheduler_lifespan_is_inert():
    # Default path: no scheduler injected -> lifespan spawns nothing
    app = create_gateway_app(DestinationRegistry(), {})
    async with app.router.lifespan_context(app):
        pass
    leaked = {task for task in asyncio.all_tasks()
              if task is not asyncio.current_task()}
    assert not leaked


# -- event sink: lines on actual transitions, silence on no-change ------------------


class _Fetch:
    """Fake models fetch: returns the current model list or raises."""

    def __init__(self):
        self.models = ["m"]
        self.fail = False

    async def __call__(self, candidate):
        if self.fail:
            raise httpx.ConnectError("connection refused")
        return list(self.models)


async def test_sink_logs_lines_on_transitions_silent_on_no_change(caplog):
    registry = DestinationRegistry(
        [Destination(id="d1", base_url="http://d1.invalid:1")])
    registry.update_models("http://d1.invalid:1", {"m": {}})
    fetch = _Fetch()
    sched = ProbeScheduler(registry, fetch, probe_timeout_seconds=1.0,
                           heartbeat_interval_seconds=3600.0,
                           stale_after_seconds=60.0,
                           on_event=_log_availability_event)
    caplog.set_level(logging.INFO)
    await sched.probe_round()  # unknown -> alive: one line
    fetch.fail = True
    await sched.probe_round()  # alive -> dead: one line + reason
    fetch.fail = False
    await sched.probe_round()  # dead -> alive: one line
    await sched.probe_round()  # no change: SILENCE (anti-spam)
    lines = [record.getMessage() for record in caplog.records
             if record.name == "reallms_gateway.__main__"]
    assert lines == [
        "availability: d1 unknown -> alive",
        "availability: d1 alive -> dead "
        "(reason: probe failed: ConnectError)",
        "availability: d1 dead -> alive",
    ]


def test_sink_silent_when_renderer_warrants_no_line(caplog):
    # a "change" to the SAME value is not an actual transition: the
    # renderer returns None and the sink logs nothing
    caplog.set_level(logging.INFO)
    _log_availability_event(AvailabilityEvent(
        target="d1", kind="state_transition", old_state="alive",
        new_state="alive"))
    assert not [record for record in caplog.records]


# -- consequence enrichment: the sink owns registry + groups -----------------------


def _d1_registry(models: dict) -> DestinationRegistry:
    """Single declared destination d1 (http://d1.invalid:1) with the
    given model set as its known models."""
    registry = DestinationRegistry(
        [Destination(id="d1", base_url="http://d1.invalid:1")])
    registry.update_models("http://d1.invalid:1", dict(models))
    return registry


def _availability_lines(caplog) -> list:
    """The availability lines the sink logged. Refreshed candidate
    view records are excluded here - dedicated tests pin those."""
    return [record.getMessage() for record in caplog.records
            if record.name == "reallms_gateway.__main__"
            and record.getMessage().startswith("availability:")]


def test_sink_state_transition_renders_view_consequence(caplog):
    registry = _d1_registry({"Qwen4-A": {"context": 8192}})
    sink = _availability_sink(registry, {"qwen4": "qwen4*"})
    caplog.set_level(logging.INFO)
    sink(AvailabilityEvent(target="d1", kind="state_transition",
                           old_state="unknown", new_state="alive"))
    lines = _availability_lines(caplog)
    assert lines == ["availability: d1 unknown -> alive; "
                     "view: qwen4 served by d1"]
    # sanitization discipline: the consequence carries NAMES
    # only - no hint values, no key material anywhere in the line
    assert "8192" not in lines[0]


def test_sink_model_set_change_renders_consequence_when_view_changes(
        caplog):
    registry = _d1_registry({"Qwen4-A": {}})
    # the scheduler updates the registry BEFORE emitting (probe order):
    # the sink reads the CURRENT model set from the registry
    registry.update_models("http://d1.invalid:1",
                           {"Qwen4-A": {}, "Mini-X": {}})
    sink = _availability_sink(registry,
                               {"qwen4": "qwen4*", "mini": "mini*"})
    caplog.set_level(logging.INFO)
    sink(AvailabilityEvent(
        target="d1", kind="model_set_change",
        old_state="Qwen4-A", new_state="Mini-X, Qwen4-A"))
    lines = _availability_lines(caplog)
    assert lines == [
        "availability: d1 model set Qwen4-A -> Mini-X, Qwen4-A; "
        "view: mini, qwen4 served by d1"]


def test_sink_model_set_change_no_view_clause_when_view_unchanged(
        caplog):
    # the model set changed but the presented view did not (both models
    # map to qwen4): the head still logs, the view clause stays absent
    registry = _d1_registry({"Qwen4-A": {}})
    registry.update_models("http://d1.invalid:1",
                           {"Qwen4-A": {}, "Qwen4-B": {}})
    sink = _availability_sink(registry, {"qwen4": "qwen4*"})
    caplog.set_level(logging.INFO)
    sink(AvailabilityEvent(
        target="d1", kind="model_set_change",
        old_state="Qwen4-A", new_state="Qwen4-A, Qwen4-B"))
    lines = _availability_lines(caplog)
    assert lines == ["availability: d1 model set Qwen4-A -> "
                     "Qwen4-A, Qwen4-B"]


def test_sink_empty_consequence_renders_cleanly(caplog):
    # candidate with an EMPTY model set serves no presented model:
    # no view clause, the line stays clean
    registry = DestinationRegistry(
        [Destination(id="d1", base_url="http://d1.invalid:1")])
    sink = _availability_sink(registry, {"qwen4": "qwen4*"})
    caplog.set_level(logging.INFO)
    sink(AvailabilityEvent(target="d1", kind="state_transition",
                           old_state="unknown", new_state="alive"))
    # an event for a candidate the registry does not know: same
    # clean rendering (nothing to report)
    sink(AvailabilityEvent(target="ghost", kind="state_transition",
                           old_state="unknown", new_state="alive"))
    lines = _availability_lines(caplog)
    assert lines == ["availability: d1 unknown -> alive",
                     "availability: ghost unknown -> alive"]


def test_sink_no_change_event_stays_silent_with_context(caplog):
    # Anti-spam survives enrichment: a no-change event logs
    # nothing even with the registry + groups in scope
    registry = _d1_registry({"Qwen4-A": {}})
    sink = _availability_sink(registry, {"qwen4": "qwen4*"})
    caplog.set_level(logging.INFO)
    sink(AvailabilityEvent(target="d1", kind="state_transition",
                           old_state="alive", new_state="alive"))
    assert not [record for record in caplog.records]


# -- capability deltas: clause ONLY when the presented view moves -------------------


def _emit_sink(caplog, registry, event) -> list:
    """Emit one event through the enriched sink (standard qwen4 group)
    and return the availability lines the sink logged (refreshed
    candidate view records excluded - dedicated tests pin those)."""
    sink = _availability_sink(registry, {"qwen4": "qwen4*"})
    caplog.set_level(logging.INFO)
    sink(event)
    return _availability_lines(caplog)


async def test_capability_delta_moving_view_renders_clause(caplog):
    # end-to-end: the scheduler captures the previous capability record
    # BEFORE update_models/set_health overwrite it, carries the delta on
    # the model-set event, and the sink renders the clause because the
    # view really moves (qwen4 loses its only candidate's hints)
    registry = _d1_registry(
        {"Qwen4-X": {"context": 262144, "reasoning": True}})
    fetch = _Fetch()
    fetch.models = []  # the probe empties the set: hinted model dropped
    sched = ProbeScheduler(
        registry, fetch, probe_timeout_seconds=1.0,
        heartbeat_interval_seconds=3600.0, stale_after_seconds=60.0,
        on_event=_availability_sink(registry, {"qwen4": "qwen4*"}))
    caplog.set_level(logging.INFO)
    await sched.probe_round()
    lines = _availability_lines(caplog)
    assert lines == [
        # state transition first: no capability clause (deltas ride on
        # model-set events only), no view clause (the set is now empty)
        "availability: d1 unknown -> alive",
        "availability: d1 model set Qwen4-X -> (empty); "
        "capabilities: context 262144 -> none, thinking True -> none",
    ]
    # sanitization: names and numbers only - never URLs/credentials
    assert all("http" not in line for line in lines)


def test_capability_delta_not_moving_view_renders_no_clause(caplog):
    # d1's context aggregate moves (262144 -> 327680) but the presented
    # view does NOT: d2's 131072 binds the MIN-window either way ->
    # no capabilities clause (anti-spam)
    registry = DestinationRegistry([
        Destination(id="d1", base_url="http://d1.invalid:1", priority=0),
        Destination(id="d2", base_url="http://d2.invalid:2", priority=1),
    ])
    registry.update_models("http://d1.invalid:1", {
        "Qwen4-X": {"context": 327680},
        "Qwen4-V": {"context": 262144}})
    registry.update_models("http://d2.invalid:2",
                           {"Qwen4-Z": {"context": 131072}})
    # post-probe state: d1 dropped its min model Qwen4-V
    registry.update_models("http://d1.invalid:1",
                           {"Qwen4-X": {"context": 327680}})
    delta = CapabilityDelta(
        old_context=262144, old_thinking=None,
        new_context=327680, new_thinking=None,
        old_models={"Qwen4-X": {"context": 327680},
                    "Qwen4-V": {"context": 262144}})
    # no view clause: the presented SET did not change (qwen4 served
    # before and after - the set-change gate); no capabilities clause either:
    # d2's 131072 binds the MIN-window in both worlds
    assert _emit_sink(caplog, registry, AvailabilityEvent(
        target="d1", kind="model_set_change",
        old_state="Qwen4-V, Qwen4-X", new_state="Qwen4-X",
        capability_delta=delta)) == [
            "availability: d1 model set Qwen4-V, Qwen4-X -> Qwen4-X"]


def test_capability_delta_thinking_move_renders_clause(caplog):
    # the hint loss moves BOTH view fields: context 8192 -> none and
    # thinking True -> none, in one clause (one line per event)
    registry = _d1_registry(
        {"Qwen4-X": {"context": 8192, "reasoning": True}})
    registry.update_models("http://d1.invalid:1", {"Qwen4-Y": {}})
    delta = CapabilityDelta(
        old_context=8192, old_thinking=True,
        new_context=None, new_thinking=None,
        old_models={"Qwen4-X": {"context": 8192, "reasoning": True}})
    # no view clause (the presented SET is unchanged: qwen4 still
    # served by d1); the capability clause renders because the view's
    # capability FIELDS moved
    assert _emit_sink(caplog, registry, AvailabilityEvent(
        target="d1", kind="model_set_change",
        old_state="Qwen4-X", new_state="Qwen4-Y",
        capability_delta=delta)) == [
            "availability: d1 model set Qwen4-X -> Qwen4-Y; "
            "capabilities: context 8192 -> none, thinking True -> none"]


def test_capability_delta_without_view_movement_renders_no_clause(
        caplog):
    # nothing moved anywhere: the old set's MIN-window equals the new
    # one (the dropped model carried no hints) -> no capabilities clause
    registry = _d1_registry(
        {"Qwen4-X": {"context": 8192}, "Qwen4-V": {}})
    registry.update_models("http://d1.invalid:1",
                           {"Qwen4-X": {"context": 8192}})
    delta = CapabilityDelta(
        old_context=8192, old_thinking=None,
        new_context=8192, new_thinking=None,
        old_models={"Qwen4-X": {"context": 8192}, "Qwen4-V": {}})
    # no view clause (presented SET unchanged) and no capabilities
    # clause (the dropped model carried no hints: nothing moved)
    assert _emit_sink(caplog, registry, AvailabilityEvent(
        target="d1", kind="model_set_change",
        old_state="Qwen4-V, Qwen4-X", new_state="Qwen4-X",
        capability_delta=delta)) == [
            "availability: d1 model set Qwen4-V, Qwen4-X -> Qwen4-X"]


def test_renderer_capability_delta_identical_values_no_clause():
    # renderer defense: a delta whose values did not change renders no
    # clause - the renderer never invents a capability change
    line = render_availability_change(AvailabilityEvent(
        target="d1", kind="state_transition", old_state="unknown",
        new_state="alive",
        capability_delta=CapabilityDelta(
            old_context=8192, old_thinking=None,
            new_context=8192, new_thinking=None,
            old_models={"Qwen4-X": {"context": 8192}})))
    assert line == "availability: d1 unknown -> alive"


def test_event_without_capability_delta_renders_unchanged():
    # Backward compat: the additive field defaults to None and
    # existing events render byte-identically
    event = AvailabilityEvent(target="d1", kind="state_transition",
                              old_state="unknown", new_state="alive",
                              reason="probe failed: ConnectError")
    assert event.capability_delta is None
    assert render_availability_change(event) == (
        "availability: d1 unknown -> alive "
        "(reason: probe failed: ConnectError)")


# -- degradation: hide (default) / error (opt-in fail-fast) -------------------------


async def test_hide_omits_all_probed_down_but_chat_still_attempted():
    registry = DestinationRegistry([Destination(id="d1", base_url=DEST)])
    registry.update_models(DEST, {"Qwen4-A": {"context": 8192}})
    # default policy (no parameter): "hide" semantics
    app = create_gateway_app(registry, {"qwen4": "qwen4*"},
                             transport=httpx.MockTransport(_ok))
    async with _client(app) as client:
        # never probed = neutral standing = healthy: listed
        assert set(await _listed(client)) == {"qwen4"}
        # fresh probed-down evidence: the entry is omitted (hide)
        registry.set_health(DEST, CandidateHealth(state=HEALTH_DEAD,
                                                  last_seen=1.0))
        assert set(await _listed(client)) == set()
        # chat for the hidden model is STILL attempted
        r = await client.post("/v1/chat/completions", json=_chat())
        assert r.status_code == 200
        # alive evidence restores the entry (unknown is healthy too -
        # pinned by the first assertion above)
        registry.set_health(DEST, CandidateHealth(state=HEALTH_ALIVE,
                                                  last_seen=2.0))
        assert set(await _listed(client)) == {"qwen4"}


async def test_hide_requires_ALL_candidates_probed_down():
    # d1 probed down, d2 alive: one healthy candidate keeps the entry
    registry, providers = _paired_registry()
    registry.set_health("http://d1.invalid:1",
                        CandidateHealth(state=HEALTH_DEAD, last_seen=1.0))
    app = create_gateway_app(registry, {"qwen4": "qwen4*"},
                             transport=httpx.MockTransport(_ok))
    async with _client(app) as client:
        assert set(await _listed(client)) == {"qwen4"}


async def test_error_policy_fail_fast_503_keeps_listing_entry():
    handler, contacted = _counting_handler()
    registry = DestinationRegistry([Destination(id="d1", base_url=DEST)])
    registry.update_models(DEST, {"Qwen4-A": {"context": 8192}})
    app = create_gateway_app(
        registry, {"qwen4": "qwen4*"},
        transport=httpx.MockTransport(handler),
        degradation_policy="error")
    registry.set_health(DEST, CandidateHealth(state=HEALTH_DEAD,
                                              last_seen=1.0))
    async with _client(app) as client:
        # the listing KEEPS the entry (error policy does not hide)
        assert set(await _listed(client)) == {"qwen4"}
        # chat: IMMEDIATE 503 - the destination is never contacted
        r = await client.post("/v1/chat/completions", json=_chat())
        assert r.status_code == 503
        assert contacted == []
        assert r.json() == {
            "error": {"code": 503,
                      "message": "no healthy destination available for "
                                 "model 'qwen4'",
                      "type": "server_error"}}
        # an unknown model under "error" keeps the registry's all-down
        # 503 body (fail-fast needs probed-down EVIDENCE, not absence)
        r = await client.post("/v1/chat/completions",
                              json=_chat("nosuchmodel"))
        assert r.status_code == 503
        assert r.json() == all_candidates_failed_body()


async def test_error_policy_mixed_health_still_attempted():
    # fail-fast requires ALL candidates probed down: with one alive
    # candidate the chat is attempted (demotion puts the dead one
    # last; the alive one serves)
    registry, providers = _paired_registry()
    registry.set_health("http://d1.invalid:1",
                        CandidateHealth(state=HEALTH_DEAD, last_seen=1.0))
    handler, contacted = _counting_handler()
    app = create_gateway_app(registry, {"qwen4": "qwen4*"},
                             transport=httpx.MockTransport(handler),
                             degradation_policy="error")
    async with _client(app) as client:
        r = await client.post("/v1/chat/completions", json=_chat())
    assert r.status_code == 200
    assert contacted == ["d2.invalid"]


# -- capability fields: capability_metadata (MIN window, ANY thinking) -------------


async def test_view_capability_fields_min_window_any_thinking():
    registry, providers = _paired_registry(
        hints1={"context": 8192, "reasoning": False},
        hints2={"context": 2048, "reasoning": True})
    app = create_gateway_app(registry, {"qwen4": "qwen4*"},
                             transport=httpx.MockTransport(_ok))
    async with _client(app) as client:
        listed = await _listed(client)
    # MIN-window rule: the smallest known context across the
    # candidates' current model sets (guaranteed valid for ANY routing)
    assert listed["qwen4"]["context_window"] == 2048
    # thinking: ANY-truthy across candidates (advisory presence)
    assert listed["qwen4"]["thinking"] is True


async def test_view_capability_fields_omitted_without_hints():
    registry = DestinationRegistry([Destination(id="d1", base_url=DEST)])
    registry.update_models(DEST, {"plain": {}})
    app = create_gateway_app(registry, {},
                             transport=httpx.MockTransport(_ok))
    async with _client(app) as client:
        listed = await _listed(client)
    # additive fields OMITTED (not nulled) when no hints
    assert "context_window" not in listed["plain"]
    assert "thinking" not in listed["plain"]


async def test_view_capability_fields_are_per_presented_model():
    # Quality gap 15: ONE candidate serves TWO presented models with
    # DIFFERENT hints. The presented view must use the per-presented
    # hints (_presented_hints filter) - never the candidate's full
    # model set. A regression passing the full set would show the
    # MIN-window (2048) and ANY-truthy thinking (True) for BOTH.
    registry = DestinationRegistry([Destination(id="d1", base_url=DEST)])
    registry.update_models(DEST, {
        "Qwen4-A": {"context": 8192, "reasoning": True},
        "Mini-B": {"context": 2048, "reasoning": False},
    })
    app = create_gateway_app(
        registry, {"qwen4": "qwen4*", "mini": "mini*"},
        transport=httpx.MockTransport(_ok))
    async with _client(app) as client:
        listed = await _listed(client)
    # qwen4 sees ONLY Qwen4-A's hints; mini ONLY Mini-B's
    assert listed["qwen4"]["context_window"] == 8192
    assert listed["qwen4"]["thinking"] is True
    assert listed["mini"]["context_window"] == 2048
    assert listed["mini"]["thinking"] is False


async def test_largest_context_routes_on_per_presented_hints():
    # Quality gap 15 (routing side): the policy seam derives
    # capabilities through the SAME per-presented filter - largest-
    # context must route each presented model to ITS OWN best
    # candidate. Swapped hints: d1 wins qwen4 (8192), d2 wins mini
    # (8192). A full-model-set regression would tie both candidates
    # (MIN-window 1024 each) and route BOTH models to d1 (declared order).
    registry = DestinationRegistry([
        Destination(id="d1", base_url="http://d1.invalid:1"),
        Destination(id="d2", base_url="http://d2.invalid:2"),
    ])
    registry.update_models("http://d1.invalid:1", {
        "Qwen4-A": {"context": 8192},
        "Mini-B": {"context": 1024}})
    registry.update_models("http://d2.invalid:2", {
        "Qwen4-A": {"context": 1024},
        "Mini-B": {"context": 8192}})
    handler, contacted = _counting_handler()
    app = create_gateway_app(
        registry, {"qwen4": "qwen4*", "mini": "mini*"},
        transport=httpx.MockTransport(handler),
        selection_policy=build_selection_policy("largest-context"))
    async with _client(app) as client:
        r1 = await client.post("/v1/chat/completions", json=_chat("qwen4"))
        r2 = await client.post("/v1/chat/completions", json=_chat("mini"))
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert contacted == ["d1.invalid", "d2.invalid"]


# -- policy seam: live in the chat path, default preserves declared order ----------


async def test_policy_seam_default_preserves_declared_order(monkeypatch):
    recorded: dict = {}

    def spy(policy, presented, candidates, capabilities):
        recorded["presented"] = presented
        recorded["order"] = [c.source for c in candidates]
        recorded["capabilities"] = capabilities
        return policy(presented, candidates, capabilities)

    monkeypatch.setattr(
        "reallms_gateway.gateway.upstream.apply_policy", spy)
    registry, providers = _paired_registry(hints1={"context": 4096})
    r = await _post_default_chat(registry)
    assert r.status_code == 200
    assert recorded["presented"] == "qwen4"
    # Declared order verbatim: priority 0 (d1) before priority 1 (d2)
    assert recorded["order"] == ["d1", "d2"]
    # capability snapshots: per-candidate (identity = base_url),
    # Mapping[str, Mapping[str, object]] per the contract pin
    assert recorded["capabilities"] == {
        "http://d1.invalid:1": {"context": 4096, "thinking": None},
        "http://d2.invalid:2": {"context": None, "thinking": None},
    }


async def test_policy_seam_live_reorders_routing(monkeypatch):
    # the seam is LIVE: the policy result - not the declared order - drives
    # routing. A reversing stub is observable in the failover order:
    # d1 (priority 0) refuses at connect level; reversed, d2 serves
    # first and d1 is never contacted.
    monkeypatch.setattr(
        "reallms_gateway.gateway.upstream.apply_policy",
        lambda policy, presented, candidates, capabilities:
            list(reversed(candidates)))
    registry, providers = _paired_registry()
    handler, contacted = _counting_handler(refuse_host="d1.invalid")
    app = create_gateway_app(registry, {"qwen4": "qwen4*"},
                             transport=httpx.MockTransport(handler))
    async with _client(app) as client:
        r = await client.post("/v1/chat/completions", json=_chat())
    assert r.status_code == 200
    assert contacted == ["d2.invalid"]

# -- two-speed probing: chat-path top-up hook + request-success promotion ----------


class _RecordingScheduler:
    """Fake scheduler recording top_up calls (wiring pin): the
    start/stop surface matches the lifespan contract."""

    def __init__(self):
        self.top_up_calls: list[list] = []
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    async def stop(self):
        self.stopped = True

    async def top_up(self, candidates):
        self.top_up_calls.append(list(candidates))


async def test_chat_path_tops_up_selected_candidates():
    # the chat path top-ups the SELECTED candidates (declared order) via the
    # scheduler hook; lifespan starts/stops the scheduler as usual.
    registry, providers = _paired_registry()
    sched = _RecordingScheduler()
    app = create_gateway_app(registry, {"qwen4": "qwen4*"},
                             transport=httpx.MockTransport(_ok),
                             probe_scheduler=sched)
    async with app.router.lifespan_context(app):
        async with _client(app) as client:
            r = await client.post("/v1/chat/completions",
                                  json=_chat("qwen4"))
    assert r.status_code == 200
    assert sched.started and sched.stopped
    assert [[c.source for c in call]
            for call in sched.top_up_calls] == [["d1", "d2"]]


async def test_top_up_is_model_scoped_not_policy_scoped():
    # the hook sits AFTER selection and BEFORE the policy seam: every
    # candidate serving the presented model is topped up even when a
    # policy subsets routing (model-scoped, not policy-scoped).
    registry, providers = _paired_registry()

    def first_only(presented, candidates, capabilities, demoted=None):
        return candidates[:1]

    handler, contacted = _counting_handler()
    sched = _RecordingScheduler()
    app = create_gateway_app(registry, {"qwen4": "qwen4*"},
                             transport=httpx.MockTransport(handler),
                             selection_policy=first_only,
                             probe_scheduler=sched)
    async with app.router.lifespan_context(app):
        async with _client(app) as client:
            r = await client.post("/v1/chat/completions",
                                  json=_chat("qwen4"))
    assert r.status_code == 200
    # BOTH candidates topped up (model-scoped)...
    assert [[c.source for c in call]
            for call in sched.top_up_calls] == [["d1", "d2"]]
    # ...while routing itself honored the policy (d1 only)
    assert contacted == ["d1.invalid"]


async def test_chat_without_scheduler_skips_top_up():
    # scheduler=None: no top-up, no crash (the default path).
    registry, providers = _paired_registry()
    app = create_gateway_app(registry, {"qwen4": "qwen4*"},
                             transport=httpx.MockTransport(_ok))
    async with app.router.lifespan_context(app):
        async with _client(app) as client:
            r = await client.post("/v1/chat/completions",
                                  json=_chat("qwen4"))
    assert r.status_code == 200


async def test_served_candidate_promoted_to_alive():
    # Request-success promotion, e2e: a DEAD candidate still serves
    # the request (dead is demoted, never excluded) and the
    # completed 2xx response promotes it to alive immediately.
    registry = DestinationRegistry(
        [Destination(id="d1", base_url=DEST)])
    registry.update_models(DEST, {"qwen4": {}})
    registry.set_health(DEST, CandidateHealth(state=HEALTH_DEAD,
                                              last_seen=1.0))
    app = create_gateway_app(registry, {},
                             transport=httpx.MockTransport(_ok))
    async with _client(app) as client:
        r = await client.post("/v1/chat/completions", json=_chat("qwen4"))
    assert r.status_code == 200
    health = registry.health(DEST)
    assert health.state == HEALTH_ALIVE
    assert health.last_seen is not None
    assert not is_demoted(registry, DEST)


async def test_chat_succeeds_while_top_up_probe_fails():
    # End-to-end: the request-driven top-up is advisory - the
    # request is served 200 even though the background probe fails.
    registry, providers = _paired_registry()
    now = [0.0]
    calls: list[str] = []

    async def failing_fetch(candidate):
        calls.append(candidate.base_url)
        raise httpx.ConnectError("connection refused")

    sched = ProbeScheduler(registry, failing_fetch,
                           probe_timeout_seconds=1.0,
                           heartbeat_interval_seconds=3600.0,
                           stale_after_seconds=60.0,
                           clock=lambda: now[0])
    app = create_gateway_app(registry, {"qwen4": "qwen4*"},
                             transport=httpx.MockTransport(_ok),
                             probe_scheduler=sched)
    async with app.router.lifespan_context(app):
        # let the startup heartbeat probes land (both fail)
        for _ in range(100):
            if len(calls) == 2:
                break
            await asyncio.sleep(0)
        assert len(calls) == 2
        now[0] = 1000.0  # startup attempts are stale by request time
        async with _client(app) as client:
            r = await client.post("/v1/chat/completions",
                                  json=_chat("qwen4"))
        assert r.status_code == 200  # the probe never gated serving
        # the top-up probes ran in the background and failed too
        for _ in range(100):
            if len(calls) == 4:
                break
            await asyncio.sleep(0)
        assert len(calls) == 4


# -- log-level knob: root logger + uvicorn.run ----------------------------------


def test_apply_log_level_points_root_logger():
    from reallms_gateway.__main__ import _apply_log_level
    root = logging.getLogger()
    previous = root.level
    try:
        _apply_log_level("DEBUG")
        assert root.level == logging.DEBUG
        _apply_log_level("INFO")
        assert root.level == logging.INFO
    finally:
        root.setLevel(previous)


async def test_serve_applies_log_level_to_root_and_uvicorn(monkeypatch,
                                                           tmp_path):
    from reallms_gateway import __main__ as entry

    recorded: dict = {}
    root = logging.getLogger()
    previous = root.level

    def fake_run(app, *, host, port, log_level=None):
        recorded["log_level"] = log_level

    monkeypatch.setattr("uvicorn.run", fake_run)
    text = MINIMAL + '\nlog_level = "debug"\n'
    config_path = write_base_config(tmp_path, text)
    try:
        assert entry.main(["--config", str(config_path)]) == 0
        # uvicorn.run received the knob (normalized uppercase) ...
        assert recorded["log_level"] == "DEBUG"
        # ... and the root logger follows it
        assert root.level == logging.DEBUG
    finally:
        root.setLevel(previous)


# The full knob surface: root plus every named logger the knob moves.
KNOB_LOGGERS = ("httpx", "uvicorn", "uvicorn.error", "uvicorn.access",
                "uvicorn.asgi")


def _saved_log_surface():
    """Save root + the five named loggers (level restore for tests)."""
    saved = {name: logging.getLogger(name).level
             for name in KNOB_LOGGERS}
    return saved, logging.getLogger().level


def _restore_log_surface(saved, saved_root):
    for name, level in saved.items():
        logging.getLogger(name).setLevel(level)
    logging.getLogger().setLevel(saved_root)


def _assert_info_knob_gate():
    """The INFO-knob gate: the per-request families (httpx request
    traces, uvicorn access log) sit at WARNING (silent at INFO); the
    uvicorn lifecycle loggers follow the knob (INFO)."""
    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("uvicorn.access").level == \
        logging.WARNING
    for name in ("uvicorn", "uvicorn.error", "uvicorn.asgi"):
        assert logging.getLogger(name).level == logging.INFO


def _emit_info_records_and_check(caplog):
    """Emit the per-request + gateway INFO records and check the
    INFO-knob outcome: both per-request families silent, the
    gateway's own line passes."""
    logging.getLogger("httpx").info("HTTP Request: probe")
    logging.getLogger("uvicorn.access").info("GET /v1/models")
    logging.getLogger("reallms_gateway.__main__").info(
        "availability: d1 registered")
    messages = [rec.getMessage() for rec in caplog.records]
    assert "HTTP Request: probe" not in messages
    assert "GET /v1/models" not in messages
    assert "availability: d1 registered" in messages


def test_apply_log_level_gates_per_request_families():
    # the knob moves the whole surface, with the per-request families
    # (httpx request traces, uvicorn access log) gated to the DEBUG
    # knob: at INFO and above they sit at WARNING (silent at INFO);
    # root + the uvicorn lifecycle loggers follow the knob verbatim
    from reallms_gateway.__main__ import _apply_log_level
    saved, saved_root = _saved_log_surface()
    try:
        _apply_log_level("INFO")
        assert logging.getLogger().level == logging.INFO
        _assert_info_knob_gate()
        _apply_log_level("DEBUG")
        for name in KNOB_LOGGERS:
            assert logging.getLogger(name).level == logging.DEBUG
        assert logging.getLogger().level == logging.DEBUG
        _apply_log_level("ERROR")
        assert logging.getLogger().level == logging.ERROR
        assert logging.getLogger("httpx").level == logging.ERROR
        assert logging.getLogger("uvicorn.access").level == \
            logging.ERROR
    finally:
        _restore_log_surface(saved, saved_root)


def _log_knob_state(log_level: str):
    """AppState (seeded registry, no scheduler) for the lifespan
    gating tests: the box carries the STARTED knob level."""
    from reallms_gateway.gateway.state import AppState, GatewayState
    registry = DestinationRegistry([Destination(id="d1", base_url=DEST)])
    registry.update_models(DEST, {"qwen4": {}})
    return AppState(
        current=GatewayState(
            registry=registry,
            groups={"qwen4": "qwen4*"},
            degradation_policy="hide",
            global_api_key=None,
            model_keys={},
            selection_policy=None,
            selection_policy_overrides={}),
        log_level=log_level)


async def test_serve_time_info_gates_per_request_families(tmp_path,
                                                          caplog):
    # operator requirement: at the INFO knob the per-request families
    # (httpx request traces, uvicorn access log) are SILENT while the
    # gateway's own INFO logging passes. Serve time: uvicorn's
    # configure_logging re-points uvicorn.access at the RAW knob
    # BEFORE the lifespan runs - the lifespan re-applies the gate.
    from reallms_gateway import __main__ as entry
    saved, saved_root = _saved_log_surface()
    caplog.set_level(logging.INFO)
    try:
        # main() applied the knob before uvicorn.run ...
        entry._apply_log_level("INFO")
        # ... uvicorn's configure_logging STOMPED the access gate back
        # to the raw knob
        logging.getLogger("uvicorn.access").setLevel(logging.INFO)
        app = create_gateway_app(state=_log_knob_state("INFO"),
                                 transport=httpx.MockTransport(_ok))
        async with app.router.lifespan_context(app):
            # the lifespan re-applied the access gate: per-request
            # families at WARNING, lifecycle loggers follow the knob
            _assert_info_knob_gate()
            # both per-request families silent, the gateway's own
            # INFO line passes
            _emit_info_records_and_check(caplog)
    finally:
        _restore_log_surface(saved, saved_root)


async def test_serve_time_debug_opens_the_per_request_gate(tmp_path,
                                                           caplog):
    # at the DEBUG knob BOTH per-request families pass - a stale
    # foreign level on uvicorn.access proves the lifespan re-applied
    # the gate (the only way an INFO record gets through after a
    # WARNING stomp is the gate resetting it to DEBUG)
    from reallms_gateway import __main__ as entry
    saved, saved_root = _saved_log_surface()
    caplog.set_level(logging.DEBUG)
    try:
        entry._apply_log_level("DEBUG")
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
        app = create_gateway_app(state=_log_knob_state("DEBUG"),
                                 transport=httpx.MockTransport(_ok))
        async with app.router.lifespan_context(app):
            logging.getLogger("httpx").info("HTTP Request: probe")
            logging.getLogger("uvicorn.access").info("GET /v1/models")
        messages = [rec.getMessage() for rec in caplog.records]
        assert "HTTP Request: probe" in messages
        assert "GET /v1/models" in messages
    finally:
        _restore_log_surface(saved, saved_root)


# -- per-request destination lines: DEBUG, not INFO ----------------------------


async def test_destination_request_lines_are_debug_not_info(caplog):
    registry = DestinationRegistry([Destination(id="d1", base_url=DEST)])
    registry.update_models(DEST, {"qwen4": {}})
    app = create_gateway_app(registry, {"qwen4": "qwen4*"},
                             transport=httpx.MockTransport(_ok))
    # INFO: the per-request line is ABSENT (noise dropped)
    caplog.set_level(logging.INFO)
    async with _client(app) as client:
        r = await client.post("/v1/chat/completions", json=_chat())
    assert r.status_code == 200
    assert not [rec for rec in caplog.records
                if "destination POST" in rec.getMessage()]
    # DEBUG: the line is PRESENT, at DEBUG level
    caplog.set_level(logging.DEBUG)
    async with _client(app) as client:
        await client.post("/v1/chat/completions", json=_chat())
    posts = [rec for rec in caplog.records
             if "destination POST" in rec.getMessage()]
    assert [rec.levelno for rec in posts] == [logging.DEBUG]


async def test_destination_models_line_is_debug(caplog):
    from reallms_gateway.gateway.adapter import fetch_models
    registry = DestinationRegistry([Destination(id="d1", base_url=DEST)])
    candidate = registry.candidates()[0]

    def handler(request):
        return httpx.Response(200, json={"data": [{"id": "m"}]})

    caplog.set_level(logging.INFO)
    await fetch_models(candidate, transport=httpx.MockTransport(handler))
    assert not [rec for rec in caplog.records
                if "destination GET" in rec.getMessage()]
    caplog.set_level(logging.DEBUG)
    await fetch_models(candidate, transport=httpx.MockTransport(handler))
    gets = [rec for rec in caplog.records
            if "destination GET" in rec.getMessage()]
    assert [rec.levelno for rec in gets] == [logging.DEBUG]


# -- refreshed candidate view: live health after an ACTUAL change ---------------


def _emit_view(caplog, registry) -> list:
    """Emit one ACTUAL state transition through the standard sink and
    return the refreshed candidate view records logged with it."""
    sink = _availability_sink(registry, {"qwen4": "qwen4*"})
    caplog.set_level(logging.INFO)
    sink(AvailabilityEvent(target="d1", kind="state_transition",
                           old_state="unknown", new_state="alive"))
    return [record.getMessage() for record in caplog.records
            if "gateway candidate health" in record.getMessage()]


def test_sink_logs_candidate_view_with_live_health(caplog):
    registry = _d1_registry({"Qwen4-A": {}})
    registry.set_health("http://d1.invalid:1",
                        CandidateHealth(state=HEALTH_DEAD, last_seen=1.0))
    views = _emit_view(caplog, registry)
    assert len(views) == 1
    # CURRENT health from the registry, not the never-probed default
    assert ("    1. d1 | provenance=declared | priority=none "
            "| health: dead") in views[0]
    # sanitization: names and numbers only - never URLs/key material
    assert "://" not in views[0]


def test_sink_candidate_view_lists_passthrough_ids(caplog):
    # unmapped model IDs pass through under their own ID in the view
    registry = _d1_registry({"Qwen4-A": {}, "other-model": {}})
    views = _emit_view(caplog, registry)
    assert len(views) == 1
    assert "  qwen4:" in views[0]
    assert "  other-model:" in views[0]


def test_candidate_view_rejection_never_echoes_the_value():
    # the refusal message carries the allowed menu only - a rejected
    # health value (which a future wiring could source externally) is
    # never echoed back through the exception message
    from reallms_gateway.gateway.disclosure import (
        CandidateSummary, render_candidate_view)
    canary = "REFUSAL-ECHO-CANARY"
    with pytest.raises(ValueError) as excinfo:
        render_candidate_view({"qwen4": (CandidateSummary(
            source="d1", provenance="declared", priority=None,
            health=canary),)})
    assert canary not in str(excinfo.value)
