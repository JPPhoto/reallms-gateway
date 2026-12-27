"""Probe tests: health probe scheduler + capability mapping +
health-preference selection.

Covers (deterministic: injected clock + fake fetch, NO sleep-based
timing except the one test of the timeout guarantee itself):

- registry additive paths: health state (unknown = neutral default),
  set_health, update_models (per-key hint preservation, set
  replacement, static-only fill), candidates() enumeration;
- Health preference: fresh probed-down candidate demoted below
  alive/no-evidence, NEVER excluded; dead group keeps relative
  order; unknown/alive keep neutral standing;
- ProbeScheduler: first round immediate at start(), stop() cancels
  all tasks (no task leaks), per-round clock timestamps, exactly one
  event per ACTUAL transition (anti-spam: no-change probes are
  silent), flap = both transitions + refreshed view with no stale
  capability leakage, probe-ignoring destination keeps neutral
  standing, timeout reason, failure isolation between destinations,
  model-set change events.
- capability_metadata: representative context window + thinking
  support, deterministic, pure.
- probe/request reconciliation: a probe failure never rolls back a
  newer chat promotion (including a clock tie) and a failed discovery
  probe never locks out a chat-only destination (provenance rule),
  pinned in both degradation modes.

Fakes only - never a real backend.
"""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest
from test_gateway_wiring import _chat, _client, _listed, _ok

from reallms_gateway.gateway.disclosure import AvailabilityEvent
from reallms_gateway.gateway.probe import (
    ProbeScheduler,
    capability_metadata,
    promote_served,
)
from reallms_gateway.gateway.registry import (
    HEALTH_ALIVE,
    HEALTH_DEAD,
    HEALTH_UNKNOWN,
    Candidate,
    CandidateHealth,
    Destination,
    DestinationRegistry,
    RegistryError,
    is_demoted,
)
from reallms_gateway.gateway.upstream import create_gateway_app

# -- fakes / helpers ----------------------------------------------------------


class _FakeFetch:
    """Injectable fetch fake: modes "ok" / "fail" / "hang"; records
    calls. "fail" raises ``self.error``; "hang" never resolves."""

    def __init__(self, models=("m-probed",)):
        self.mode = "ok"
        self.models = list(models)
        self.calls: list[str] = []
        self.error: Exception = httpx.ConnectError("connection refused")

    async def __call__(self, candidate):
        self.calls.append(candidate.base_url)
        if self.mode == "hang":
            await asyncio.Event().wait()
        if self.mode == "fail":
            raise self.error
        return list(self.models)


def _declare(
    reg: DestinationRegistry,
    dest_id: str,
    url: str,
    priority: int | None = None,
    models: dict | None = None,
) -> None:
    """Declare a destination; seed its known model set when models are
    given (a static-only destination stays empty until probing)."""
    reg.register(Destination(id=dest_id, base_url=url, priority=priority))
    if models is not None:
        reg.update_models(url, models)


def _event_sink() -> tuple[list[AvailabilityEvent], object]:
    events: list[AvailabilityEvent] = []
    return events, events.append


def _scheduler(  # noqa: PLR0913 -- the helper mirrors the scheduler's knob surface
    registry, fetch, *, timeout=1.0, interval=30.0, stale=60.0, sink=None, clock=None
):
    return ProbeScheduler(
        registry,
        fetch,
        probe_timeout_seconds=timeout,
        heartbeat_interval_seconds=interval,
        stale_after_seconds=stale,
        on_event=sink,
        clock=clock if clock is not None else (lambda: 0.0),
    )


async def _settle_top_ups(sched, limit=100):
    """Yield to the loop until every background top-up task has
    completed and its in-flight claim released (deterministic: bounded
    yields, no wall-clock timing)."""
    for _ in range(limit):
        if not sched._top_up_tasks and not sched._inflight:
            return
        await asyncio.sleep(0)
    raise AssertionError("top-up tasks did not settle")


async def _top_up_and_settle(registry, fetch, presented, *, stale=60.0, clock=None):
    """The deterministic two-speed flow: top_up the selected candidates for
    ``presented`` and let the background probes settle."""
    sched = _scheduler(registry, fetch, stale=stale, clock=clock)
    await sched.top_up(registry.select_candidates(presented, {}))
    await _settle_top_ups(sched)


# -- scheduler: construction guards + event-sink isolation ----------------------


@pytest.mark.parametrize("bad", [0, -1.5, True, "30"])
def test_scheduler_rejects_nonpositive_or_non_numeric_knobs(bad):
    # the constructor re-validates the three timing knobs (config load
    # already checks them; this is the second line of defence for
    # direct/embedded construction)
    with pytest.raises(ValueError, match="must be a positive number"):
        ProbeScheduler(
            DestinationRegistry([]),
            probe_timeout_seconds=bad,
            heartbeat_interval_seconds=30.0,
            stale_after_seconds=60.0,
        )


async def test_event_sink_failure_never_crashes_the_scheduler(caplog):
    # a broken availability sink must never crash the scheduler: the
    # probe itself lands (health updated) and the sink failure is a
    # logged warning, nothing more
    def bad_sink(event):
        raise RuntimeError("sink exploded")

    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    sched = _scheduler(reg, _FakeFetch(), interval=3600.0, sink=bad_sink)
    caplog.set_level(logging.WARNING)
    sched.start()
    try:
        for _ in range(500):  # bounded yields, no wall-clock timing
            if reg.health("http://d.invalid:1").state != HEALTH_UNKNOWN:
                break
            await asyncio.sleep(0)
        else:
            pytest.fail("the probe round never landed")
    finally:
        await sched.stop()
    assert reg.health("http://d.invalid:1").state == HEALTH_ALIVE
    assert "availability event sink failed" in caplog.text


# -- registry: health state ----------------------------------------------------


def test_health_defaults_to_unknown_neutral():
    reg = DestinationRegistry()
    health = reg.health("http://never.invalid:1")
    assert health == CandidateHealth()
    assert health.state == HEALTH_UNKNOWN
    assert health.last_seen is None
    assert health.context is None
    assert health.thinking is None


def test_set_health_stores_record_and_rejects_unknown_candidate():
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    record = CandidateHealth(
        state=HEALTH_ALIVE, last_seen=12.5, context=4096, thinking=True
    )
    reg.set_health("http://d.invalid:1", record)
    assert reg.health("http://d.invalid:1") == record
    with pytest.raises(RegistryError, match="unknown candidate"):
        reg.set_health("http://stranger.invalid:1", record)


def test_update_models_replaces_set_preserving_hints_per_key():
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    reg.update_models("http://d.invalid:1", {"m1": {"context": 100}})
    # per-key merge: m1 keeps its recorded hint; m2 joins; absent m1 kept
    result = reg.update_models(
        "http://d.invalid:1", {"m1": {}, "m2": {"reasoning": True}}
    )
    assert result == {"m1": {"context": 100}, "m2": {"reasoning": True}}
    # a model absent from the probed set is dropped (no stale leakage)
    result = reg.update_models("http://d.invalid:1", {"m2": {}})
    assert result == {"m2": {"reasoning": True}}
    # the live selection sees the refreshed set
    assert [c.destination.id for c in reg.select_candidates("m2", {})] == ["d"]
    assert reg.select_candidates("m1", {}) == []


def test_update_models_fills_static_only_destination():
    # static-only candidates contribute no models until probing fills
    # them in (test_gateway_registry.py pins the pre-probe behavior)
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    assert reg.select_candidates("fresh-model", {}) == []
    reg.update_models("http://d.invalid:1", {"fresh-model": {}})
    assert [c.destination.id for c in reg.select_candidates("fresh-model", {})] == ["d"]


def test_update_models_rejects_unknown_candidate():
    reg = DestinationRegistry()
    with pytest.raises(RegistryError, match="unknown candidate"):
        reg.update_models("http://stranger.invalid:1", {"m": {}})


def test_candidates_enumerates_declared_only():
    # candidates() enumerates DECLARED
    # destinations only - merged endpoints are destinations by the time
    # the registry is built (the merge layer appends them; pinned in
    # test_gateway_opencode.py). Migrated pin: the old "declared then
    # fallback" enumeration test.
    reg = DestinationRegistry()
    _declare(reg, "declared-a", "http://a.invalid:1", models={"m-a": {}})
    _declare(reg, "declared-b", "http://b.invalid:1")  # static-only
    candidates = reg.candidates()
    assert [c.source for c in candidates] == ["declared-a", "declared-b"]
    assert candidates[0].models == {"m-a": {}}
    assert candidates[1].models == {}


# -- registry: health-preference demotion ----------------------------------------


def test_probed_down_demoted_never_excluded():
    reg = DestinationRegistry()
    _declare(reg, "hi", "http://hi.invalid:1", priority=0, models={"qwen4-x": {}})
    _declare(reg, "lo", "http://lo.invalid:1", priority=1, models={"qwen4-x": {}})
    reg.set_health(
        "http://hi.invalid:1", CandidateHealth(state=HEALTH_DEAD, last_seen=5.0)
    )
    candidates = reg.select_candidates("qwen4-x", {})
    # fresh probed-down demoted BELOW the less-preferred candidate ...
    assert [c.destination.id for c in candidates] == ["lo", "hi"]
    # ... but never excluded (real requests always honored)
    assert len(candidates) == 2


def test_demotion_preserves_relative_order_within_group():
    reg = DestinationRegistry()
    _declare(reg, "a", "http://a.invalid:1", priority=0, models={"qwen4-x": {}})
    _declare(reg, "b", "http://b.invalid:1", priority=1, models={"qwen4-x": {}})
    _declare(reg, "c", "http://c.invalid:1", priority=2, models={"qwen4-x": {}})
    reg.set_health("http://a.invalid:1", CandidateHealth(state=HEALTH_DEAD))
    reg.set_health("http://c.invalid:1", CandidateHealth(state=HEALTH_DEAD))
    candidates = reg.select_candidates("qwen4-x", {})
    # alive/unknown first (base order), dead group after (base order)
    assert [c.destination.id for c in candidates] == ["b", "a", "c"]


def test_alive_and_unknown_keep_neutral_standing():
    # demotion applies ONLY to dead: alive and unknown form one neutral
    # group keeping the base (priority/declaration) order; only the
    # dead candidate moves, below both
    reg = DestinationRegistry()
    _declare(
        reg, "unknown-first", "http://u.invalid:1", priority=5, models={"qwen4-x": {}}
    )
    _declare(
        reg, "alive-second", "http://a.invalid:1", priority=0, models={"qwen4-x": {}}
    )
    _declare(
        reg, "dead-third", "http://d.invalid:1", priority=0, models={"qwen4-x": {}}
    )
    reg.set_health(
        "http://a.invalid:1", CandidateHealth(state=HEALTH_ALIVE, last_seen=1.0)
    )
    reg.set_health("http://d.invalid:1", CandidateHealth(state=HEALTH_DEAD))
    candidates = reg.select_candidates("qwen4-x", {})
    # base order: alive-second (prio 0), dead-third (prio 0), then
    # unknown-first (prio 5); dead demoted below the neutral group
    assert [c.destination.id for c in candidates] == [
        "alive-second",
        "unknown-first",
        "dead-third",
    ]


# -- scheduler: lifecycle -------------------------------------------------------


async def test_first_round_immediate_at_start():
    # The first round runs IMMEDIATELY, not after
    # one interval (interval is huge here: if start() waited, the event
    # would never fire within the guard timeout). The state event is
    # emitted after the health update, so it proves the round landed.
    done = asyncio.Event()

    def sink(event):
        if event.kind == "state_transition":
            done.set()

    async def fetch(candidate):
        return ["m"]

    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    sched = _scheduler(reg, fetch, interval=3600.0, sink=sink)
    sched.start()
    try:
        await asyncio.wait_for(done.wait(), timeout=2.0)
    finally:
        await sched.stop()
    assert reg.health("http://d.invalid:1").state == HEALTH_ALIVE


async def test_stop_cancels_all_tasks_no_leaks():
    async def hang(candidate):
        await asyncio.Event().wait()

    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    sched = _scheduler(reg, hang, timeout=60.0, interval=0.01)
    await sched.stop()  # stop before start: no-op, no error
    sched.start()
    await asyncio.sleep(0)  # let the task begin its in-flight probe
    await sched.stop()
    leaked = {
        task for task in asyncio.all_tasks() if task is not asyncio.current_task()
    }
    assert not leaked  # no task leaks: nothing survives stop()


async def test_start_twice_is_refused():
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    sched = _scheduler(reg, _FakeFetch())
    sched.start()
    try:
        with pytest.raises(RuntimeError, match="already started"):
            sched.start()
    finally:
        await sched.stop()


# -- scheduler: rounds, clock, state machine -----------------------------------


async def test_rounds_record_injected_clock_time():
    now = [100.0]
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    sched = _scheduler(reg, _FakeFetch(), clock=lambda: now[0])
    await sched.probe_round()
    health = reg.health("http://d.invalid:1")
    assert health.state == HEALTH_ALIVE
    assert health.last_seen == 100.0
    now[0] = 250.0
    await sched.probe_round()
    assert reg.health("http://d.invalid:1").last_seen == 250.0


async def test_success_emits_one_transition_then_silence():
    # Anti-spam: exactly one event on the ACTUAL transition; a
    # no-change probe emits nothing. Pre-seeded model set == probed
    # set, so no model-set event interferes.
    events, sink = _event_sink()
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    reg.update_models("http://d.invalid:1", {"m-probed": {}})
    sched = _scheduler(reg, _FakeFetch(), sink=sink)
    await sched.probe_round()
    assert len(events) == 1
    event = events[0]
    assert event.kind == "state_transition"
    assert (event.old_state, event.new_state) == (HEALTH_UNKNOWN, HEALTH_ALIVE)
    assert event.target == "d"
    assert event.reason is None
    await sched.probe_round()  # alive again, nothing changed
    assert len(events) == 1


async def test_failure_after_alive_emits_dead_once_then_silence():
    events, sink = _event_sink()
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    reg.update_models("http://d.invalid:1", {"m-probed": {}})
    fetch = _FakeFetch()
    sched = _scheduler(reg, fetch, sink=sink)
    await sched.probe_round()
    assert len(events) == 1  # unknown -> alive
    fetch.mode = "fail"
    fetch.error = httpx.ConnectError("connection refused")
    await sched.probe_round()
    assert len(events) == 2
    event = events[1]
    assert (event.kind, event.old_state, event.new_state) == (
        "state_transition",
        HEALTH_ALIVE,
        HEALTH_DEAD,
    )
    assert event.reason == "probe failed: ConnectError"
    await sched.probe_round()  # still failing: dead stays dead, silent
    assert len(events) == 2
    assert reg.health("http://d.invalid:1").state == HEALTH_DEAD


# -- discovery id validation: one malformed id never replaces the catalog -----


@pytest.mark.parametrize("bad", ["\ud800", "\udfff", "", 42, None])
async def test_malformed_discovery_id_refuses_whole_response(bad):
    # A discovery response carrying one malformed id (lone surrogate,
    # empty string, non-string) is refused WHOLE: the valid seed
    # survives, nothing merges partially, the attempt records through
    # the failure path, and a healthy sibling still probes. Every
    # stored id stays UTF-8 encodable, so the presented listing
    # serializes.
    reg = DestinationRegistry()
    _declare(reg, "d1", "http://d1.invalid:1", models={"seeded": {}})
    _declare(reg, "d2", "http://d2.invalid:1")
    reg.set_health(
        "http://d1.invalid:1", CandidateHealth(state=HEALTH_ALIVE, last_seen=0.0)
    )
    catalogs = {
        "http://d1.invalid:1": ["m-good", bad],
        "http://d2.invalid:1": ["d2-probed"],
    }

    async def fetch(candidate):
        return list(catalogs[candidate.base_url])

    events, sink = _event_sink()
    await _scheduler(reg, fetch, sink=sink).probe_round()

    # whole response refused: the seed survives, no partial merge
    d1 = next(c for c in reg.candidates() if c.source == "d1")
    assert d1.models == {"seeded": {}}
    assert reg.health("http://d1.invalid:1").state == HEALTH_DEAD
    # the healthy sibling is unaffected
    d2 = next(c for c in reg.candidates() if c.source == "d2")
    assert d2.models == {"d2-probed": {}}
    assert reg.health("http://d2.invalid:1").state == HEALTH_ALIVE
    # the malformed-response error family surfaced via the failure path
    assert any(
        e.target == "d1" and e.reason == "probe failed: AdapterError" for e in events
    )
    # the listing stays readable: every stored id serializes
    listing = {"data": [m for c in reg.candidates() for m in c.models]}
    json.dumps(listing, ensure_ascii=False)


async def test_flap_events_refresh_view_no_stale_capability():
    # Destination disappears and returns: one event per ACTUAL
    # transition, model-set changes emitted, stale capabilities gone
    # neutral/alive standing restored after recovery.
    events, sink = _event_sink()
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    reg.update_models("http://d.invalid:1", {"m1": {"context": 8192}})
    fetch = _FakeFetch(models=("m1", "m2"))
    sched = _scheduler(reg, fetch, sink=sink)

    await sched.probe_round()  # alive; set {m1} -> {m1, m2}
    assert [(e.kind, e.old_state, e.new_state) for e in events] == [
        ("state_transition", HEALTH_UNKNOWN, HEALTH_ALIVE),
        ("model_set_change", "m1", "m1, m2"),
    ]
    assert reg.health("http://d.invalid:1").context == 8192  # hint kept

    fetch.mode = "fail"
    await sched.probe_round()  # disappears: alive -> dead
    assert len(events) == 3
    assert (events[2].old_state, events[2].new_state) == (HEALTH_ALIVE, HEALTH_DEAD)

    fetch.mode = "ok"
    fetch.models = ["m3"]  # returns with a CHANGED set (m1 gone)
    await sched.probe_round()  # returns: dead -> alive + set change
    assert [(e.kind, e.old_state, e.new_state) for e in events[3:]] == [
        ("state_transition", HEALTH_DEAD, HEALTH_ALIVE),
        ("model_set_change", "m1, m2", "m3"),
    ]
    # no stale capability leakage: m1's 8192 dropped with m1
    health = reg.health("http://d.invalid:1")
    assert health.state == HEALTH_ALIVE
    assert health.context is None
    # View updated; standing restored (alive, not demoted)
    assert [c.destination.id for c in reg.select_candidates("m3", {})] == ["d"]
    assert reg.select_candidates("m2", {}) == []


async def test_probe_ignoring_destination_keeps_neutral_standing():
    # A destination that never answers probes is
    # NOT marked dead (no prior liveness evidence) and keeps neutral
    # standing - never permanently demoted for ignoring pings.
    events, sink = _event_sink()
    reg = DestinationRegistry()
    _declare(reg, "ignorer", "http://i.invalid:1", priority=0, models={"qwen4-x": {}})
    _declare(reg, "other", "http://o.invalid:1", priority=1, models={"qwen4-x": {}})
    fetch = _FakeFetch()
    fetch.mode = "fail"
    sched = _scheduler(reg, fetch, sink=sink)
    await sched.probe_round()
    await sched.probe_round()  # repeated failures stay neutral + silent
    assert reg.health("http://i.invalid:1").state == HEALTH_UNKNOWN
    assert reg.health("http://o.invalid:1").state == HEALTH_UNKNOWN
    assert events == []
    candidates = reg.select_candidates("qwen4-x", {})
    assert [c.destination.id for c in candidates] == ["ignorer", "other"]


async def test_probe_timeout_fails_with_reason():
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    reg.update_models("http://d.invalid:1", {"m-probed": {}})
    fetch = _FakeFetch()
    events, sink = _event_sink()
    sched = _scheduler(reg, fetch, timeout=0.05, sink=sink)
    await sched.probe_round()  # alive first
    fetch.mode = "hang"
    await sched.probe_round()  # configured timeout fires
    health = reg.health("http://d.invalid:1")
    assert health.state == HEALTH_DEAD
    assert events[-1].new_state == HEALTH_DEAD
    assert events[-1].reason == "probe timed out after 0.05s"


async def test_probe_failure_isolation_between_destinations():
    # One destination's failure never affects another's probe or the
    # scheduler; both stay selectable (admission never gated).
    events, sink = _event_sink()
    reg = DestinationRegistry()
    _declare(reg, "d1", "http://d1.invalid:1", models={"qwen4-x": {}})
    _declare(reg, "d2", "http://d2.invalid:1", models={"qwen4-x": {}})

    async def fetch(candidate):
        if candidate.base_url == "http://d1.invalid:1":
            raise httpx.ConnectError("connection refused")
        return ["qwen4-x"]  # same set: probes update health, not churn

    sched = _scheduler(reg, fetch, sink=sink)
    await sched.probe_round()  # d1 dead-from-start -> unknown; d2 alive
    assert reg.health("http://d1.invalid:1").state == HEALTH_UNKNOWN
    assert reg.health("http://d2.invalid:1").state == HEALTH_ALIVE
    # d1's failure produced NO event (no transition: unknown stays);
    # d2's own event: the alive transition (model set unchanged)
    assert [(e.target, e.kind) for e in events] == [("d2", "state_transition")]
    # admission: both candidates still selectable in base order -
    # d1's probe failure excluded nothing
    assert [c.destination.id for c in reg.select_candidates("qwen4-x", {})] == [
        "d1",
        "d2",
    ]


async def test_model_set_change_event_content():
    events, sink = _event_sink()
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    reg.update_models("http://d.invalid:1", {"m1": {}})
    fetch = _FakeFetch(models=("m1",))
    sched = _scheduler(reg, fetch, sink=sink)
    await sched.probe_round()  # stable set (m1 pre-seeded == probed):
    # state event only - no model-set event
    assert [e.kind for e in events] == ["state_transition"]
    fetch.models = ["m1", "m2"]
    await sched.probe_round()  # set grows: one model_set_change event
    assert len(events) == 2
    event = events[1]
    assert (event.kind, event.old_state, event.new_state) == (
        "model_set_change",
        "m1",
        "m1, m2",
    )
    fetch.models = []
    await sched.probe_round()  # set empties: "(empty)" rendering
    assert len(events) == 3
    assert (events[2].kind, events[2].old_state, events[2].new_state) == (
        "model_set_change",
        "m1, m2",
        "(empty)",
    )


async def test_scheduler_without_event_sink_runs():
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    sched = _scheduler(reg, _FakeFetch())  # on_event defaults to None
    await sched.probe_round()
    assert reg.health("http://d.invalid:1").state == HEALTH_ALIVE


# -- capability mapping -----------------------------------------------------------


def test_capability_metadata_representative_context_is_min():
    # The representative context window is the SMALLEST known hint
    # across the given model sets - under health demotion the routing
    # outcome is unpredictable per request,
    # so only the smallest window is guaranteed valid for ANY routing
    # result. Thinking stays ANY-truthy (advisory).
    model_sets = [
        {"m1": {"context": 4096, "reasoning": True}, "m2": {"context": 2048}},
        {"m3": {"reasoning": False}},
    ]
    first = capability_metadata(model_sets)
    assert first == {"context": 2048, "thinking": True}
    assert capability_metadata(model_sets) == first  # deterministic


def test_capability_metadata_edges():
    assert capability_metadata([]) == {"context": None, "thinking": None}
    assert capability_metadata([{}]) == {"context": None, "thinking": None}
    # bool is not a valid context window (isinstance(True, int) trap)
    assert capability_metadata([{"m": {"context": True}}]) == {
        "context": None,
        "thinking": None,
    }
    # reasoning hints present, none true -> known False; any true -> True
    assert capability_metadata([{"m": {"reasoning": False}}]) == {
        "context": None,
        "thinking": False,
    }
    assert (
        capability_metadata([{"m": {"reasoning": False}}, {"n": {"reasoning": True}}])[
            "thinking"
        ]
        is True
    )


# -- last_attempt (every probe ATTEMPT, success or failure) -----------------------


async def test_last_attempt_recorded_on_success_and_failure():
    # last_attempt: the clock time of the last probe ATTEMPT (recorded
    # on EVERY attempt); last_seen stays SUCCESS-only.
    now = [100.0]
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    fetch = _FakeFetch()
    sched = _scheduler(reg, fetch, clock=lambda: now[0])
    await sched.probe_round()
    health = reg.health("http://d.invalid:1")
    assert health.state == HEALTH_ALIVE
    assert health.last_attempt == 100.0
    assert health.last_seen == 100.0
    # failure at a later clock: last_attempt advances, last_seen does
    # NOT (success-only semantics unchanged)
    fetch.mode = "fail"
    now[0] = 200.0
    await sched.probe_round()
    health = reg.health("http://d.invalid:1")
    assert health.state == HEALTH_DEAD
    assert health.last_attempt == 200.0
    assert health.last_seen == 100.0


# -- request-driven top-up (two-speed probing) ------------------------------------


class _GatedFetch:
    """Probe fake that blocks until ``gate`` is set: records hits and
    signals when a probe has STARTED. ``error`` makes the probe fail
    after the gate opens."""

    def __init__(self):
        self.calls: list[str] = []
        self.gate = asyncio.Event()
        self.started = asyncio.Event()
        self.error: Exception | None = None

    async def __call__(self, candidate):
        self.calls.append(candidate.base_url)
        self.started.set()
        await self.gate.wait()
        if self.error is not None:
            raise self.error
        return ["m"]


def _topup_registry():
    reg = DestinationRegistry()
    _declare(reg, "d1", "http://d1.invalid:1", models={"qwen4-x": {}})
    _declare(reg, "d2", "http://d2.invalid:2", models={"qwen4-x": {}})
    return reg


async def test_top_up_probes_never_attempted_and_stale_candidates():
    # two-speed probing: the chat path tops up ONLY the candidates
    # serving the requested model whose last probe ATTEMPT is older
    # than stale_after_seconds (or never attempted).
    now = [1000.0]
    reg = _topup_registry()
    reg.set_health(
        "http://d2.invalid:2",
        CandidateHealth(state=HEALTH_ALIVE, last_seen=900.0, last_attempt=900.0),
    )
    fetch = _FakeFetch()
    await _top_up_and_settle(reg, fetch, "qwen4-x", stale=60.0, clock=lambda: now[0])
    # d1 never attempted + d2 stale (1000 - 900 = 100 > 60): both probed
    assert fetch.calls == ["http://d1.invalid:1", "http://d2.invalid:2"]


async def test_top_up_skips_fresh_candidate():
    # last_attempt within stale_after_seconds: fresh, no probe. The
    # boundary (exactly stale_after) counts as fresh (<= gate).
    now = [1000.0]
    reg = _topup_registry()
    reg.set_health(
        "http://d1.invalid:1",
        CandidateHealth(state=HEALTH_ALIVE, last_seen=940.0, last_attempt=940.0),
    )
    fetch = _FakeFetch()
    await _top_up_and_settle(reg, fetch, "qwen4-x", stale=60.0, clock=lambda: now[0])
    assert fetch.calls == ["http://d2.invalid:2"]  # d1 fresh: skipped


async def test_top_up_is_model_scoped():
    # candidates outside the input list are NEVER probed by top-up:
    # a model no one requests keeps its server un-probed (operator
    # decision: "if we never ask for Qwen3.8 ... we shouldn't be
    # probing Qwen3.8-only servers").
    now = [1000.0]
    reg = DestinationRegistry()
    _declare(reg, "qwen", "http://q.invalid:1", models={"qwen4-x": {}})
    _declare(reg, "llama", "http://l.invalid:1", models={"llama-4": {}})
    fetch = _FakeFetch()
    await _top_up_and_settle(reg, fetch, "qwen4-x", stale=60.0, clock=lambda: now[0])
    assert fetch.calls == ["http://q.invalid:1"]


def test_dedupe_by_identity_keeps_first_seen_order():
    # Direct unit pin: the INPUT-LIST dedup itself - two
    # candidates sharing one identity come out as ONE, first-seen
    # order preserved. The e2e pin (test_top_up_probes_shared_identity_
    # once) cannot distinguish this from in-flight dedup (top_up's
    # loop has no yielding await between candidates), so the mechanism
    # is pinned HERE, mutation-verified.
    shared_a = Candidate(
        base_url="http://shared.invalid:1",
        request_url="http://shared.invalid:1/v1",
        models={"m1": {}},
        source="d1",
        destination=Destination(id="d1", base_url="http://shared.invalid:1"),
    )
    other = Candidate(
        base_url="http://other.invalid:1",
        request_url="http://other.invalid:1/v1",
        models={"m2": {}},
        source="d2",
        destination=Destination(id="d2", base_url="http://other.invalid:1"),
    )
    shared_b = Candidate(
        base_url="http://shared.invalid:1",
        request_url="http://shared.invalid:1/v1",
        models={"m1": {}},
        source="d3",
        destination=Destination(id="d3", base_url="http://shared.invalid:1"),
    )
    result = ProbeScheduler._dedupe_by_identity([shared_a, other, shared_b])
    assert [c.source for c in result] == ["d1", "d2"]


async def test_top_up_probes_shared_identity_once():
    # two destination ids CAN share one identity (normalized base URL):
    # the server is probed ONCE per top-up. WHAT THIS PINS: one probe
    # per identity per top-up, by ANY dedup mechanism (in-flight
    # dedup alone produces the identical observable behavior - the
    # input-list dedup is pinned directly by
    # test_dedupe_by_identity_keeps_first_seen_order).
    reg = DestinationRegistry(
        [
            Destination(id="d1", base_url="http://shared.invalid:1"),
            Destination(id="d2", base_url="http://shared.invalid:1"),
        ]
    )
    reg.update_models("http://shared.invalid:1", {"qwen4-x": {}})
    candidates = reg.select_candidates("qwen4-x", {})
    assert len(candidates) == 2  # two ids, one identity
    fetch = _FakeFetch()
    await _top_up_and_settle(reg, fetch, "qwen4-x")
    assert fetch.calls == ["http://shared.invalid:1"]


async def test_top_up_inflight_dedup_then_reprobe_after_staleness():
    # a second top_up while a probe is in flight for the identity adds
    # NO second hit; after completion + staleness, the next top-up
    # probes again.
    now = [1000.0]
    reg = _topup_registry()
    fetch = _GatedFetch()
    sched = _scheduler(reg, fetch, stale=60.0, clock=lambda: now[0])
    candidates = reg.select_candidates("qwen4-x", {})
    await sched.top_up(candidates)
    await fetch.started.wait()
    await sched.top_up(candidates)  # busy: every identity skipped
    for _ in range(3):
        await asyncio.sleep(0)
    assert fetch.calls == ["http://d1.invalid:1", "http://d2.invalid:2"]
    fetch.gate.set()
    await _settle_top_ups(sched)
    assert reg.health("http://d1.invalid:1").last_attempt == 1000.0
    # clock advances past stale_after: stale again -> probes again
    now[0] = 1100.0
    await sched.top_up(candidates)
    await _settle_top_ups(sched)
    assert fetch.calls == [
        "http://d1.invalid:1",
        "http://d2.invalid:2",
        "http://d1.invalid:1",
        "http://d2.invalid:2",
    ]


async def test_top_up_never_raises_when_probe_fails():
    # Advisory: a failing background probe never escalates into the
    # caller (the request path schedules and moves on).
    now = [1000.0]
    reg = _topup_registry()
    fetch = _FakeFetch()
    fetch.mode = "fail"
    sched = _scheduler(reg, fetch, stale=60.0, clock=lambda: now[0])
    await sched.top_up(reg.select_candidates("qwen4-x", {}))
    await _settle_top_ups(sched)  # no exception escapes top_up
    # never-observed-alive candidates stay neutral on failure
    assert reg.health("http://d1.invalid:1").state == HEALTH_UNKNOWN
    assert reg.health("http://d2.invalid:2").state == HEALTH_UNKNOWN


async def test_heartbeat_loop_skips_round_when_identity_busy():
    # shared in-flight set: a top-up probe holding the identity makes
    # the heartbeat loop SKIP its round (no concurrent double-probe
    # from any source; the relaxed heartbeat retries next interval).
    now = [1000.0]
    reg = _topup_registry()
    fetch = _GatedFetch()
    sched = _scheduler(reg, fetch, interval=3600.0, stale=60.0, clock=lambda: now[0])
    candidate = reg.candidates()[0]
    await sched.top_up([candidate])
    await fetch.started.wait()
    loop_task = asyncio.create_task(sched._loop(candidate))
    for _ in range(3):
        await asyncio.sleep(0)  # the loop reaches its probe attempt
    # the heartbeat round was SKIPPED: only the top-up probe hit the
    # fake fetch (busy -> skip, no log spam, no second concurrent hit)
    assert fetch.calls == ["http://d1.invalid:1"]
    fetch.gate.set()
    await _settle_top_ups(sched)
    loop_task.cancel()
    await asyncio.gather(loop_task, return_exceptions=True)
    await sched.stop()


async def test_top_up_stale_baseline_does_not_double_report_model_set_change():
    # Direction (a): the top-up probe carries the request-
    # time Candidate copy; when a heartbeat probe changed the registry's
    # model set inside the narrow window, the stale baseline emits a
    # SECOND model_set_change for a transition already reported.
    events, sink = _event_sink()
    now = [1000.0]
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    reg.update_models("http://d.invalid:1", {"m1": {"context": 100}})
    stale_candidate = reg.select_candidates("m1", {})[0]  # request-time copy
    fetch = _FakeFetch(models=("m1",))
    sched = _scheduler(reg, fetch, sink=sink, clock=lambda: now[0])
    await sched.probe_round()  # alive; set {m1} unchanged: state event only
    assert [e.kind for e in events] == ["state_transition"]
    # heartbeat completes the model-set change {m1} -> {m1, m2}
    fetch.models = ["m1", "m2"]
    now[0] = 1061.0
    await sched.probe_round()
    assert [(e.kind, e.old_state, e.new_state) for e in events[1:]] == [
        ("model_set_change", "m1", "m1, m2")
    ]
    # top-up with the STALE request-time baseline; the server returns
    # the CURRENT set: the transition was already reported, so exactly
    # ONE model_set_change event exists in total.
    now[0] = 1130.0  # stale again (last_attempt 1061, gate 60)
    await sched.top_up([stale_candidate])
    await _settle_top_ups(sched)
    assert sum(e.kind == "model_set_change" for e in events) == 1


async def test_top_up_stale_baseline_does_not_miss_a_real_registry_change():
    # Direction (b): the registry moved {m1} -> {m2} (the
    # heartbeat emitted the event); the server now returns {m1} again.
    # The stale request-time baseline {m1} == fetch would stay SILENT
    # over a REAL registry transition {m2} -> {m1}.
    events, sink = _event_sink()
    now = [1000.0]
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    reg.update_models("http://d.invalid:1", {"m1": {}})
    stale_candidate = reg.select_candidates("m1", {})[0]
    fetch = _FakeFetch(models=("m1",))
    sched = _scheduler(reg, fetch, sink=sink, clock=lambda: now[0])
    await sched.probe_round()  # alive; set unchanged
    # heartbeat moves the registry {m1} -> {m2} (event emitted)
    fetch.models = ["m2"]
    now[0] = 1061.0
    await sched.probe_round()
    assert [(e.kind, e.old_state, e.new_state) for e in events[1:]] == [
        ("model_set_change", "m1", "m2")
    ]
    # server moved BACK to {m1}: the registry REALLY changed {m2}->{m1}
    fetch.models = ["m1"]
    now[0] = 1130.0
    await sched.top_up([stale_candidate])
    await _settle_top_ups(sched)
    assert [(e.kind, e.old_state, e.new_state) for e in events[1:]] == [
        ("model_set_change", "m1", "m2"),
        ("model_set_change", "m2", "m1"),
    ]


async def test_top_up_after_stop_is_ignored_until_restart():
    # A request that captured the OLD holder across a reload swap can
    # call top_up AFTER the old scheduler's stop() completed - the task
    # would outlive stop() (nobody cancels it; stop() cancels+awaits
    # ALL top-up tasks). A stopped scheduler must schedule NOTHING; the
    # stop() + start() restart contract re-arms it.
    reg = _topup_registry()
    fetch = _GatedFetch()
    sched = _scheduler(reg, fetch, stale=60.0)
    await sched.stop()
    try:
        await sched.top_up(reg.select_candidates("qwen4-x", {}))
        await asyncio.sleep(0)  # any stray task would reach its fetch
        assert sched._top_up_tasks == set()  # nothing scheduled post-stop
        assert fetch.calls == []
        # restart contract: stop() + start() re-arms top-up
        sched.start()
        await sched.top_up(reg.select_candidates("qwen4-x", {}))
        assert len(sched._top_up_tasks) == 2
    finally:
        await sched.stop()


async def test_stop_releases_claims_of_tasks_cancelled_before_their_first_step():
    # A top-up task cancelled BEFORE its coroutine first
    # runs takes CancelledError at ENTRY (Python 3.12) - the try/finally
    # in _run_top_up never executes, so the in-flight claim leaks.
    # stop() must leave NO claim behind: a stopped scheduler owns no
    # in-flight identities, and stop() + start() restarts cleanly (the
    # leaked claim made EVERY probe source skip the identity forever).
    reg = _topup_registry()
    fetch = _GatedFetch()
    sched = _scheduler(reg, fetch, interval=3600.0, stale=60.0)
    await sched.top_up(reg.select_candidates("qwen4-x", {}))
    tasks = list(sched._top_up_tasks)
    assert len(tasks) == 2
    for task in tasks:
        task.cancel()  # no yield in between: the tasks never started
    assert fetch.calls == []  # the coroutine bodies truly never ran
    await sched.stop()
    assert sched._inflight == set()  # no claim survives stop()
    # restart contract: after stop() + start() the identities are
    # claimable again (top-up actually schedules for them).
    sched.start()
    try:
        await sched.top_up(reg.select_candidates("qwen4-x", {}))
        assert len(sched._top_up_tasks) == 2
    finally:
        await sched.stop()


async def test_top_up_isolates_a_candidate_whose_post_claim_step_fails():
    # An exception between the in-flight
    # claim and create_task (here: an injected clock failure) must not
    # leak the claim AND must not abort the loop - the remaining
    # candidates still get their background probe for this request.
    calls = [0]

    def clock():
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("injected clock failure")
        return 1000.0

    reg = _topup_registry()
    # d1 has attempt history, so its staleness check READS the clock
    # (the injected failure lands between d1's claim and task creation);
    # d2 never attempted -> no clock read before its create_task.
    reg.set_health("http://d1.invalid:1", CandidateHealth(last_attempt=900.0))
    fetch = _GatedFetch()
    sched = _scheduler(reg, fetch, stale=60.0, clock=clock)
    await sched.top_up(reg.select_candidates("qwen4-x", {}))
    # the failed candidate's claim is released immediately; only d2's
    # live claim remains (d1's failure did not abort the loop).
    assert sched._inflight == {"http://d2.invalid:2"}
    fetch.gate.set()
    await _settle_top_ups(sched)
    assert fetch.calls == ["http://d2.invalid:2"]  # d2 still probed


async def test_top_up_candidate_failure_warning_names_the_destination_id(caplog):
    # The failure warning must name the candidate by its destination
    # id, never the raw host:port topology value: the live candidate
    # view deliberately renders no base_url, and this warning is the
    # one site that could leak it into the operator log.
    calls = [0]

    def clock():
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("injected clock failure")
        return 1000.0

    reg = _topup_registry()
    # d1 has attempt history, so its staleness check READS the clock:
    # the injected failure lands between d1's in-flight claim and its
    # task handoff - exactly the window this warning covers.
    reg.set_health("http://d1.invalid:1", CandidateHealth(last_attempt=900.0))
    fetch = _GatedFetch()
    sched = _scheduler(reg, fetch, stale=60.0, clock=clock)
    caplog.set_level(logging.WARNING)
    await sched.top_up(reg.select_candidates("qwen4-x", {}))
    fetch.gate.set()
    await _settle_top_ups(sched)
    records = [
        r
        for r in caplog.records
        if r.name == "reallms_gateway.gateway.probe"
        and r.getMessage().startswith("request top-up candidate failed")
    ]
    assert len(records) == 1
    message = records[0].getMessage()
    # exact tail check: "d1" is a substring of "d1.invalid:1", so a
    # loose containment check would pass even when the raw host leaks
    assert message == "request top-up candidate failed: d1"
    assert "d1.invalid:1" not in message
    assert records[0].exc_info is not None  # traceback kept


async def test_stop_cancels_inflight_top_up_tasks_no_leaks():
    # No-leak discipline extended to top-up tasks: stop()
    # cancels + awaits them, and the in-flight claim is released.
    reg = _topup_registry()
    fetch = _GatedFetch()
    sched = _scheduler(reg, fetch, stale=60.0)
    await sched.top_up(reg.select_candidates("qwen4-x", {}))
    await fetch.started.wait()
    await sched.stop()
    leaked = {
        task for task in asyncio.all_tasks() if task is not asyncio.current_task()
    }
    assert not leaked
    assert sched._inflight == set()  # finally released the claims


# -- request-success promotion ----------------------------------------------------


def test_promote_served_dead_to_alive_preserving_hints():
    # a completed (2xx) request proves the serving candidate alive:
    # state flips, last_seen = clock, capability hints + attempt
    # history preserved; the candidate re-enters the selection order.
    reg = DestinationRegistry(
        [
            Destination(id="hi", base_url="http://hi.invalid:1", priority=0),
            Destination(id="lo", base_url="http://lo.invalid:1", priority=1),
        ]
    )
    for dest_id in ("hi", "lo"):
        reg.update_models(f"http://{dest_id}.invalid:1", {"qwen4-x": {}})
    dead = reg.candidates()[0]
    reg.set_health(
        "http://hi.invalid:1",
        CandidateHealth(
            state=HEALTH_DEAD,
            last_seen=5.0,
            last_attempt=5.0,
            context=4096,
            thinking=True,
        ),
    )
    assert is_demoted(reg, "http://hi.invalid:1")
    assert [c.destination.id for c in reg.select_candidates("qwen4-x", {})] == [
        "lo",
        "hi",
    ]
    promote_served(reg, dead, clock=lambda: 123.0)
    health = reg.health("http://hi.invalid:1")
    assert health.state == HEALTH_ALIVE
    assert health.last_seen == 123.0
    assert health.last_attempt == 5.0  # attempt history preserved
    assert health.context == 4096  # capability hints preserved
    assert health.thinking is True
    assert not is_demoted(reg, "http://hi.invalid:1")
    # re-enters the selection order (no longer demoted)
    assert [c.destination.id for c in reg.select_candidates("qwen4-x", {})] == [
        "hi",
        "lo",
    ]


def test_promote_served_already_alive_records_repeated_chat_evidence():
    # repeated successful chats count as liveness evidence: the
    # already-alive record is refreshed (last_seen = now, chat-proven
    # marker set) so a promotion landing during a probe's await is
    # visible to the failure reconcile; state, attempt history and
    # capability hints persist.
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    reg.set_health(
        "http://d.invalid:1",
        CandidateHealth(state=HEALTH_ALIVE, last_seen=1.0, last_attempt=1.0),
    )
    promote_served(reg, reg.candidates()[0], clock=lambda: 999.0)
    health = reg.health("http://d.invalid:1")
    assert health.state == HEALTH_ALIVE
    assert health.last_seen == 999.0
    assert health.last_attempt == 1.0  # attempt history preserved
    assert health.chat_proven is True  # the chat evidence is recorded


def test_promote_served_unknown_to_alive():
    # unknown (never probed / probe-ignoring) is also promotable: a
    # successfully served request is direct liveness evidence.
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    promote_served(reg, reg.candidates()[0], clock=lambda: 7.0)
    health = reg.health("http://d.invalid:1")
    assert health.state == HEALTH_ALIVE
    assert health.last_seen == 7.0
    assert health.last_attempt is None  # no probe ever attempted


# -- probe / request reconciliation (delayed probe vs newer chat evidence) -----


async def test_probe_failure_reconciles_promotion_during_await():
    # A probe started BEFORE a chat promotion must not roll the
    # promotion back. Scenario: a destination last successfully seen
    # at t=1 (discovery evidence), a probe started at t=10, a
    # successful chat promoting it at t=11, then the older probe
    # released with a failure: pre-fix the failure used the record
    # saved BEFORE the await - dead restored, last_seen rolled back to
    # 1. Post-fix the failure reconciles against the CURRENT registry
    # record: newer positive evidence preserved, the attempt recorded
    # WITHOUT rolling the timestamp back, no spurious event.
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    reg.update_models("http://d.invalid:1", {"m": {}})
    # discovered once at t=1, down since: the discovery evidence stays
    # on the record (a failed probe IS outage evidence for it)
    reg.set_health(
        "http://d.invalid:1",
        CandidateHealth(
            state=HEALTH_DEAD,
            last_seen=1.0,
            last_attempt=1.0,
            discovery_ok=True,
        ),
    )
    started = asyncio.Event()
    release = asyncio.Event()

    async def gated_fetch(candidate):
        started.set()
        await release.wait()
        raise httpx.ConnectError("connection refused")

    events, sink = _event_sink()
    sched = _scheduler(reg, gated_fetch, clock=lambda: 10.0, sink=sink)
    task = asyncio.create_task(sched.probe_round())
    await asyncio.wait_for(started.wait(), timeout=1.0)
    # a successful chat promotes the candidate DURING the probe's await
    promote_served(reg, reg.candidates()[0], clock=lambda: 11.0)
    release.set()
    await asyncio.wait_for(task, timeout=1.0)
    health = reg.health("http://d.invalid:1")
    assert health.state == HEALTH_ALIVE  # promotion preserved (pre-fix: DEAD)
    assert health.last_seen == 11.0  # NOT rolled back to 1 (pre-fix: 1.0)
    assert health.last_attempt == 10.0  # the probe attempt is recorded
    assert events == []  # no spurious transition event


@pytest.mark.parametrize("repeat_during_probe", [False, True])
async def test_same_tick_chat_and_probe_follow_completion_order(repeat_during_probe):
    url = "http://d.invalid"
    reg = DestinationRegistry([Destination("d", url)])
    reg.set_health(url, CandidateHealth(HEALTH_ALIVE, discovery_ok=True))

    def clock():
        return 10.0

    promote_served(reg, reg.candidates()[0], clock=clock)

    async def fail(candidate):
        if repeat_during_probe:
            # A second success can leave every health field equal.
            promote_served(reg, candidate, clock=clock)
        raise TimeoutError

    await _scheduler(reg, fail, clock=clock).probe_round()
    health = reg.health(url)
    assert health.state == (HEALTH_ALIVE if repeat_during_probe else HEALTH_DEAD)
    assert health.last_attempt == health.last_seen == 10.0


async def test_discovery_success_keeps_concurrent_chat_evidence():
    reg = DestinationRegistry([Destination("d", "http://d.invalid")])

    async def fetch(candidate):
        promote_served(reg, candidate)
        return ["m"]

    await _scheduler(reg, fetch).probe_round()
    health = reg.health("http://d.invalid")
    assert health.chat_proven and health.discovery_ok


async def test_chat_only_destination_not_marked_dead_by_failed_probe():
    # A destination that NEVER answered discovery (chat-only) keeps its
    # standing: a failed discovery probe is not evidence of outage for
    # it, even after a chat promotion. Order exercised: fail, chat,
    # fail - with the SECOND failure AFTER the promotion (the probe
    # attempt is newer than the chat evidence, so the intervening
    # promotion check does not fire: the provenance rule alone must hold the
    # line). Pre-fix the second failed probe marked it dead.
    now = [10.0]
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    reg.update_models("http://d.invalid:1", {"m": {}})  # seeded; discovery silent
    fetch = _FakeFetch()
    fetch.mode = "fail"
    events, sink = _event_sink()
    sched = _scheduler(reg, fetch, clock=lambda: now[0], sink=sink)
    await sched.probe_round()  # first discovery failure at t=10: never discovered
    assert reg.health("http://d.invalid:1").state == HEALTH_UNKNOWN
    # a successful chat promotes the candidate (t=11)
    promote_served(reg, reg.candidates()[0], clock=lambda: 11.0)
    assert reg.health("http://d.invalid:1").state == HEALTH_ALIVE
    # the next discovery failure (t=12, AFTER the promotion) must NOT
    # mark it dead: chat success is not discovery evidence, so a
    # failed ping proves no outage for a chat-only destination
    now[0] = 12.0
    await sched.probe_round()
    health = reg.health("http://d.invalid:1")
    assert health.state != HEALTH_DEAD  # pre-fix: DEAD (lockout)
    assert health.last_seen == 11.0  # the promotion evidence preserved
    assert health.last_attempt == 12.0  # the attempt still records
    assert not is_demoted(reg, "http://d.invalid:1")
    assert events == []  # a kept standing emits no transition event


@pytest.mark.parametrize("policy", ["hide", "error"])
async def test_chat_only_destination_survives_repeated_probe_failures(policy):
    # BOTH degradation modes: a chat-only destination that served a
    # request is not locked out by failed discovery probes. Sequence
    # fail -> chat -> fail -> next-chat: the next chat returns 200 (NOT
    # 503 under error), and under hide the model stays in the presented
    # view. Pre-fix the second failed probe marked it dead, so error
    # 503s the next chat and hide omits the model.
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    reg.update_models("http://d.invalid:1", {"Qwen4-A": {}})
    fetch = _FakeFetch()  # discovery never answers
    fetch.mode = "fail"
    sched = ProbeScheduler(
        reg,
        fetch,
        probe_timeout_seconds=1.0,
        heartbeat_interval_seconds=30.0,
        stale_after_seconds=60.0,
        clock=lambda: 10.0,
    )
    # no probe_scheduler on the app: top_up is a no-op, probes driven manually
    app = create_gateway_app(
        reg,
        {"qwen4": "qwen4*"},
        transport=httpx.MockTransport(_ok),
        degradation_policy=policy,
    )
    async with _client(app) as client:
        await sched.probe_round()  # discovery fail #1 -> unknown
        r1 = await client.post("/v1/chat/completions", json=_chat("qwen4"))
        assert r1.status_code == 200  # chat works and promotes the candidate
        await sched.probe_round()  # discovery fail #2 -> must NOT mark dead
        if policy == "hide":
            # the hide-side symptom lives HERE, between the failed
            # probe and the next chat: pre-fix the presented view
            # omits the model (all candidates probed-down under hide).
            # Checking after the next chat would miss it - that chat
            # re-promotes the candidate and heals the record.
            assert "qwen4" in await _listed(client)
        r2 = await client.post("/v1/chat/completions", json=_chat("qwen4"))
        assert r2.status_code == 200  # pre-fix under error: 503 (lockout)
