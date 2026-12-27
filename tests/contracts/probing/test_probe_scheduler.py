from __future__ import annotations

import asyncio

import pytest

from reallms_gateway.gateway.probe import ProbeScheduler
from reallms_gateway.gateway.registry import (
    HEALTH_ALIVE,
    HEALTH_UNKNOWN,
    CandidateHealth,
    Destination,
    DestinationRegistry,
)


def make_scheduler(registry, fetch, *, clock, stale_after=60.0, on_event=None):
    return ProbeScheduler(
        registry,
        fetch,
        probe_timeout_seconds=1.0,
        heartbeat_interval_seconds=3600.0,
        stale_after_seconds=stale_after,
        clock=clock,
        on_event=on_event,
    )


@pytest.mark.asyncio
async def test_top_up_skips_attempt_at_staleness_boundary_then_probes_after_it():
    registry = DestinationRegistry(
        [
            Destination(id="fresh", base_url="http://fresh.invalid:1"),
            Destination(id="never", base_url="http://never.invalid:2"),
        ]
    )
    for base_url in ("http://fresh.invalid:1", "http://never.invalid:2"):
        registry.update_models(base_url, {"served-model": {}})
    registry.set_health(
        "http://fresh.invalid:1",
        CandidateHealth(state=HEALTH_UNKNOWN, last_attempt=40.0),
    )
    now = 100.0
    calls = []
    transitions = asyncio.Queue()

    def receive(event):
        if event.kind == "state_transition":
            transitions.put_nowait(event)

    async def fetch(candidate):
        calls.append(candidate.destination.id)
        return ["served-model"]

    scheduler = make_scheduler(registry, fetch, clock=lambda: now, on_event=receive)

    await scheduler.top_up(registry.candidates())
    first = await asyncio.wait_for(transitions.get(), timeout=1.0)
    assert first.target == "never"
    assert calls == ["never"]
    assert registry.health("http://fresh.invalid:1").state == HEALTH_UNKNOWN

    now = 101.0
    fresh = registry.candidates()[0]
    await scheduler.top_up([fresh])
    second = await asyncio.wait_for(transitions.get(), timeout=1.0)
    assert second.target == "fresh"
    assert calls == ["never", "fresh"]
    assert registry.health("http://fresh.invalid:1").state == HEALTH_ALIVE


@pytest.mark.asyncio
async def test_round_top_up_and_heartbeat_share_inflight_probe():
    registry = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    registry.update_models("http://d.invalid:1", {"m": {}})
    started = asyncio.Event()
    release = asyncio.Event()
    transitions = asyncio.Queue()
    calls = []

    def receive(event):
        if event.kind == "state_transition":
            transitions.put_nowait(event)

    async def fetch(candidate):
        calls.append(candidate.destination.id)
        started.set()
        await release.wait()
        return ["m"]

    scheduler = make_scheduler(registry, fetch, clock=lambda: 10.0, on_event=receive)
    candidate = registry.candidates()[0]

    try:
        await scheduler.top_up([candidate])
        await asyncio.wait_for(started.wait(), timeout=1.0)
        await scheduler.probe_round()
        scheduler.start()
        await asyncio.sleep(0)
        await scheduler.top_up([candidate])
        assert calls == ["d"]

        release.set()
        event = await asyncio.wait_for(transitions.get(), timeout=1.0)
        assert (event.target, event.old_state, event.new_state) == (
            "d",
            HEALTH_UNKNOWN,
            HEALTH_ALIVE,
        )
        await scheduler.top_up([candidate])
        assert calls == ["d"]
    finally:
        release.set()
        await scheduler.stop()
        await scheduler.stop()


@pytest.mark.asyncio
async def test_scheduler_stops_safely_and_restarts_with_current_model_set():
    registry = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    registry.update_models("http://d.invalid:1", {"m1": {}})
    model_ids = ["m1"]
    events = asyncio.Queue()

    def receive(event):
        events.put_nowait(event)

    async def fetch(candidate):
        return list(model_ids)

    scheduler = make_scheduler(registry, fetch, clock=lambda: 10.0, on_event=receive)

    await scheduler.stop()
    try:
        scheduler.start()
        first = await asyncio.wait_for(events.get(), timeout=1.0)
        assert (first.kind, first.old_state, first.new_state) == (
            "state_transition",
            HEALTH_UNKNOWN,
            HEALTH_ALIVE,
        )
        assert registry.health("http://d.invalid:1").state == HEALTH_ALIVE

        await scheduler.stop()
        await scheduler.stop()
        model_ids = ["m2"]
        scheduler.start()
        changed = await asyncio.wait_for(events.get(), timeout=1.0)
        assert (changed.kind, changed.old_state, changed.new_state) == (
            "model_set_change",
            "m1",
            "m2",
        )
        assert registry.select_candidates("m2", {})[0].destination.id == "d"
    finally:
        await scheduler.stop()
