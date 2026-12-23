"""Health probe scheduler + capability mapping (two-speed probing).

Single-event-loop confinement: probes are asyncio tasks on the single
event loop - no threads, no blocking calls. Registry mutations happen
on the loop, synchronously right after the probe await (never across
an await).

Advisory only: probe results NEVER gate admission. A probed-down
destination is still attempted with last-known capabilities (health
demotes it in selection order; connection-level failover covers real
down states). No probe failure is fatal: any exception moves the
candidate through the state machine below and the scheduler keeps
running.

Two-speed probing: the RELAXED HEARTBEAT
(``heartbeat_interval_seconds``) probes ALL candidates in the
background; the REQUEST-DRIVEN TOP-UP (:meth:`ProbeScheduler.top_up`)
probes ONLY the candidates serving the requested model whose last
probe ATTEMPT is older than ``stale_after_seconds`` (or never
attempted) - a server nobody requests is not probed. Both speeds share
ONE in-flight dedup set (candidate identity = normalized base URL)
under an asyncio.Lock: a server is NEVER probed twice concurrently
from any source. :func:`promote_served` completes the loop: a
successfully served (2xx) request promotes its serving candidate to
``alive`` directly.

State machine (per candidate identity = normalized base URL; the
current state is read from the registry's health record):

- probe success -> ``alive`` (``last_seen`` = scheduler clock;
  ``last_attempt`` recorded on EVERY attempt, success or failure).
- probe failure -> ``dead`` when the candidate was previously
  ``alive`` or ``dead`` (sticky: fresh evidence of a destination that
  is down); a candidate never observed ``alive`` stays ``unknown`` -
  a destination that ignores probes keeps neutral standing and is
  never permanently demoted for not answering pings. Repeated
  failures while ``dead`` are silent (anti-spam).
- request success (:func:`promote_served`) -> ``alive`` with
  ``last_seen`` = now (capability hints preserved). No availability
  event is emitted for this promotion - limitation: the registry is
  the live source for is_demoted/presented-view, so routing and view
  react immediately either way.

Availability events: the scheduler emits
:class:`~reallms_gateway.gateway.disclosure.AvailabilityEvent` ONLY
for ACTUAL transitions - state flips and model-set changes. No-change
probes are silent (anti-spam). ``consequence`` is left to the wiring
layer: stating presented-view consequences needs the model-group
mapping, which the scheduler does not hold.

Capability mapping: :func:`capability_metadata` is the pure derivation
of presented-view capability metadata from candidate model hints -
deterministic, no I/O.

No config imports: probe timeout / heartbeat interval / staleness gate
are constructor parameters (the config knobs are a thin family that
maps Config -> parameters).
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Awaitable, Callable, Iterable, Mapping

from reallms_gateway.gateway import adapter
from reallms_gateway.gateway.disclosure import (
    AvailabilityEvent, CapabilityDelta)
from reallms_gateway.gateway.registry import (
    HEALTH_ALIVE,
    HEALTH_DEAD,
    HEALTH_UNKNOWN,
    Candidate,
    CandidateHealth,
    DestinationRegistry,
)

logger = logging.getLogger(__name__)


def capability_metadata(model_sets: Iterable[Mapping[str, Mapping]]) -> dict:
    """Presented-view capability metadata from candidate model hints
    (pure, deterministic, no I/O).

    Returns ``{"context": int | None, "thinking": bool | None}``:
    ``context`` is the SMALLEST known context-window hint across all
    given model sets - under health demotion the routing outcome is
    unpredictable per request, so only the smallest window is
    guaranteed valid for ANY routing result; ``None`` when no integer
    hint exists anywhere. ``thinking`` is True when any model hint
    carries a truthy reasoning hint, False when reasoning hints exist
    but none are truthy, and None when no reasoning hint exists
    anywhere (advisory presence; the per-request snapshot carries the
    authoritative value). Non-integer context hints (bools included)
    are ignored."""
    context: int | None = None
    saw_reasoning = False
    any_reasoning = False
    for hints_by_model in model_sets:
        for hints in hints_by_model.values():
            ctx = hints.get("context")
            if isinstance(ctx, int) and not isinstance(ctx, bool):
                if context is None or ctx < context:
                    context = ctx
            reasoning = hints.get("reasoning")
            if isinstance(reasoning, bool):
                saw_reasoning = True
                any_reasoning = any_reasoning or reasoning
    return {"context": context,
            "thinking": any_reasoning if saw_reasoning else None}


def _model_set_label(model_ids: Iterable[str]) -> str:
    """Deterministic one-line label for a model-set change event."""
    ids = sorted(model_ids)
    return ", ".join(ids) if ids else "(empty)"


class ProbeScheduler:
    """Per-candidate health probing on the event loop (advisory).

    Two speeds: one asyncio task per candidate spawned by :meth:`start`
    - each task's FIRST probe runs immediately, then every
    ``heartbeat_interval_seconds`` (the RELAXED heartbeat over ALL
    candidates); plus :meth:`top_up`, the request-driven top-up called
    from the chat path for the candidates serving the requested model
    (model-scoped, advisory: scheduling only, never blocks the
    request). Both speeds share ONE in-flight dedup set so a server is
    never probed twice concurrently. :meth:`probe_round` runs a single
    round over all current candidates and is directly awaitable - the
    deterministic test unit (no sleep-based timing). Every probe is
    bounded by ``asyncio.wait_for(..., probe_timeout_seconds)``; the
    fetch function applies its own httpx transport underneath.

    The event sink is a synchronous callback receiving
    :class:`~reallms_gateway.gateway.disclosure.AvailabilityEvent`
    instances, called on the loop; the wiring layer renders them. A
    failing sink is logged and never crashes the scheduler.
    """

    def __init__(self, registry: DestinationRegistry,
                 fetch: Callable[[Candidate], Awaitable[list[str]]] \
                     = adapter.fetch_models,
                 *,
                 probe_timeout_seconds: float,
                 heartbeat_interval_seconds: float,
                 stale_after_seconds: float,
                 clock: Callable[[], float] = time.monotonic,
                 on_event: Callable[[AvailabilityEvent], None] | None = None):
        for name, value in (
                ("probe_timeout_seconds", probe_timeout_seconds),
                ("heartbeat_interval_seconds", heartbeat_interval_seconds),
                ("stale_after_seconds", stale_after_seconds)):
            if (isinstance(value, bool)
                    or not isinstance(value, (int, float)) or value <= 0):
                raise ValueError(
                    f"{name} must be a positive number, got {value!r}")
        self._registry = registry
        self._fetch = fetch
        self._timeout = probe_timeout_seconds
        self._heartbeat = heartbeat_interval_seconds
        self._stale_after = stale_after_seconds
        self._clock = clock
        self._on_event = on_event
        self._tasks: list[asyncio.Task] = []
        # Shared in-flight dedup: candidate identities (normalized base
        # URLs) with a probe in flight, from ANY source (heartbeat
        # loop, probe_round, top-up).
        self._inflight: set[str] = set()
        # Single-event-loop confinement means every synchronous section
        # here is already loop-atomic - a single-threaded loop cannot
        # interleave synchronous code. The asyncio.Lock (the
        # loop-native mutex - a threading.Lock would BLOCK the event
        # loop and is forbidden) makes the in-flight check-and-claim
        # invariant explicit and guards any critical section that ever
        # spans an await.
        self._probe_lock = asyncio.Lock()
        # background top-up tasks (stop() cancels + awaits them too -
        # no task leaks)
        self._top_up_tasks: set[asyncio.Task] = set()
        # A request that captured the OLD holder across a reload swap
        # can call top_up AFTER stop() completed - the stopped flag
        # makes that a no-op until start() re-arms the instance. False
        # initially: a fresh scheduler may top-up before its first
        # start().
        self._stopped = False

    def start(self) -> None:
        """Spawn one asyncio task per candidate identity; each task's
        first probe runs IMMEDIATELY, then every heartbeat interval.
        Candidates sharing a base URL (two destination ids CAN share
        one identity) collapse to ONE task. Probe results are NOT
        awaited: serving never waits for probes. Call once per
        instance; ``stop()`` then ``start()`` again restarts
        cleanly."""
        if self._tasks:
            raise RuntimeError("probe scheduler already started")
        self._stopped = False
        for candidate in self._dedupe_by_identity(self._registry.candidates()):
            self._tasks.append(asyncio.create_task(self._loop(candidate)))

    async def stop(self) -> None:
        """Cancel every task - heartbeat loops AND in-flight top-up
        tasks - and await completion: no task leaks. Safe before
        :meth:`start` and twice."""
        self._stopped = True  # first: no new top-up during the drain
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
        pending = list(self._top_up_tasks)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._top_up_tasks.clear()
        # A top-up task cancelled BEFORE its first step never runs its
        # finally, so its claim cannot be released there. After both
        # task sets are cancelled+awaited NO probe can be running:
        # every remaining claim is stale by definition.
        self._inflight.clear()

    async def probe_round(self) -> None:
        """One full round over all CURRENT candidate identities,
        concurrently - directly awaitable so tests drive rounds
        deterministically. Candidates sharing a base URL are deduped
        (first-seen order) and identities with a probe already in
        flight are SKIPPED (shared in-flight dedup). Isolation: one
        candidate's failure never affects another's probe (per-candidate
        catch + gather)."""
        targets = self._dedupe_by_identity(self._registry.candidates())
        await asyncio.gather(
            *(self._probe_guarded(candidate) for candidate in targets),
            return_exceptions=True)

    async def top_up(self, candidates: Iterable[Candidate]) -> None:
        """Request-driven top-up, called from the chat path AFTER
        selection (model-scoped: the candidates serving the requested
        model - NOT policy-scoped). For each input candidate, deduped
        by identity (first-seen order): an in-flight probe covers the
        identity (skip); a last ATTEMPT within ``stale_after_seconds``
        is fresh (skip); else a BACKGROUND task probes it. Scheduling
        only - the request proceeds on its admitted snapshot and the
        probe informs FUTURE requests. NEVER raises (the chat path must
        not fail because a probe did) and never blocks the caller (the
        probe result is not awaited here). A STOPPED scheduler
        schedules NOTHING (the reload window: a request may still hold
        the OLD holder after stop() completed)."""
        if self._stopped:
            return
        try:
            for candidate in self._dedupe_by_identity(candidates):
                base_url = candidate.base_url
                if not await self._try_begin(base_url):
                    continue  # in-flight probe covers this identity
                try:
                    last = self._registry.health(base_url).last_attempt
                    if last is not None and \
                            self._clock() - last <= self._stale_after:
                        self._end(base_url)  # fresh: release the claim
                        continue
                    task = asyncio.create_task(self._run_top_up(candidate))
                    self._top_up_tasks.add(task)
                    task.add_done_callback(self._top_up_tasks.discard)
                except Exception:
                    # a failure between the claim and the task handoff
                    # must release the claim AND keep the loop going -
                    # the remaining candidates still top up for this
                    # request.
                    self._end(base_url)
                    logger.warning("request top-up candidate failed: %s",
                                   candidate.source, exc_info=True)
        except Exception:
            # advisory machinery must never escalate into the request
            logger.warning("request top-up scheduling failed",
                           exc_info=True)

    async def _run_top_up(self, candidate: Candidate) -> None:
        """Background top-up probe: the in-flight claim was taken by
        :meth:`top_up`; release it when the probe finishes (however it
        ends - cancellation included, via finally)."""
        try:
            await self._probe_candidate(candidate)
        finally:
            self._end(candidate.base_url)

    async def _probe_guarded(self, candidate: Candidate) -> None:
        """One identity's probe under the shared in-flight dedup: SKIP
        when a probe is already in flight (busy) - the relaxed
        heartbeat retries next interval, no log spam."""
        if not await self._try_begin(candidate.base_url):
            return
        try:
            await self._probe_candidate(candidate)
        finally:
            self._end(candidate.base_url)

    async def _try_begin(self, base_url: str) -> bool:
        """Claim the identity for probing under the mutex: False when a
        probe is already in flight (the check-and-claim critical
        section the asyncio.Lock guards)."""
        async with self._probe_lock:
            if base_url in self._inflight:
                return False
            self._inflight.add(base_url)
            return True

    def _end(self, base_url: str) -> None:
        """Release the in-flight claim (synchronous set op - loop-atomic
        on the single event loop; no lock needed for a single
        mutation)."""
        self._inflight.discard(base_url)

    @staticmethod
    def _dedupe_by_identity(
            candidates: Iterable[Candidate]) -> list[Candidate]:
        """First-seen-order dedup by candidate identity: two
        destination ids CAN share one normalized base URL, and the
        server must be probed ONCE per round/top-up."""
        seen: set[str] = set()
        result: list[Candidate] = []
        for candidate in candidates:
            if candidate.base_url in seen:
                continue
            seen.add(candidate.base_url)
            result.append(candidate)
        return result

    async def _loop(self, candidate: Candidate) -> None:
        while True:
            # shared in-flight dedup: a top-up probe holding this
            # identity makes the heartbeat round SKIP (no concurrent
            # double-probe from any source; retries next interval)
            if await self._try_begin(candidate.base_url):
                try:
                    await self._probe_candidate(candidate)
                finally:
                    self._end(candidate.base_url)
            await asyncio.sleep(self._heartbeat)

    async def _probe_candidate(self, candidate: Candidate) -> None:
        base_url = candidate.base_url
        previous = self._registry.health(base_url)
        # The model-set baseline is the registry's CURRENT map for this
        # identity, NOT the passed candidate's copy - a top-up probe
        # carries a request-time snapshot, and a heartbeat probe may
        # have changed the set inside the narrow window (a stale
        # baseline double-reports an already-reported transition or
        # misses a real one). The passed candidate still supplies
        # source/fetch routing; the registry stays the source of truth.
        live = next((c for c in self._registry.candidates()
                     if c.base_url == base_url), candidate)
        old_ids = frozenset(live.models)
        # The capability record BEFORE this round overwrites it
        # (update_models replaces the model set, set_health replaces
        # the record): a one-level copy of the model set with hints -
        # the model-set-change event carries the delta so the sink can
        # state the presented-view consequence. Hint dicts are not
        # mutated by probe updates ({} hints merge), so one level
        # suffices.
        previous_models = {model_id: dict(hints)
                           for model_id, hints in live.models.items()}
        # The attempt clock is captured BEFORE the fetch await -
        # last_attempt records EVERY attempt, success or failure.
        attempted = self._clock()
        try:
            model_ids = await asyncio.wait_for(
                self._fetch(candidate), self._timeout)
        except Exception as exc:  # advisory only: never fatal
            self._record_failure(base_url, candidate.source, previous, exc,
                                  attempted)
            return
        merged = self._registry.update_models(
            base_url, {model_id: {} for model_id in model_ids})
        metadata = capability_metadata([merged])
        self._registry.set_health(base_url, CandidateHealth(
            state=HEALTH_ALIVE, last_seen=self._clock(),
            last_attempt=attempted,
            context=metadata["context"], thinking=metadata["thinking"]))
        if previous.state != HEALTH_ALIVE:
            self._emit(AvailabilityEvent(
                target=candidate.source, kind="state_transition",
                old_state=previous.state, new_state=HEALTH_ALIVE))
        new_ids = frozenset(model_ids)
        if new_ids != old_ids:
            # capability delta: the model-set-derived aggregates before
            # vs after - attached ONLY when they actually changed (a
            # hint-less set change carries no capability story).
            old_meta = capability_metadata([previous_models])
            delta = None
            if (old_meta["context"], old_meta["thinking"]) != \
                    (metadata["context"], metadata["thinking"]):
                delta = CapabilityDelta(
                    old_context=old_meta["context"],
                    old_thinking=old_meta["thinking"],
                    new_context=metadata["context"],
                    new_thinking=metadata["thinking"],
                    old_models=previous_models)
            self._emit(AvailabilityEvent(
                target=candidate.source, kind="model_set_change",
                old_state=_model_set_label(old_ids),
                new_state=_model_set_label(new_ids),
                capability_delta=delta))

    def _record_failure(self, base_url: str, source: str,
                        previous: CandidateHealth, exc: Exception,
                        attempted: float) -> None:
        # dead is sticky: alive -> dead on the first failure, and dead
        # stays dead while failures continue (silent, no spam). A
        # candidate never observed alive stays unknown - neutral
        # standing for probe-ignoring destinations. last_attempt
        # records the failure attempt; last_seen stays SUCCESS-only
        # (previous record).
        new_state = (HEALTH_DEAD if previous.state in (HEALTH_ALIVE,
                                                       HEALTH_DEAD)
                     else HEALTH_UNKNOWN)
        self._registry.set_health(base_url, CandidateHealth(
            state=new_state, last_seen=previous.last_seen,
            last_attempt=attempted,
            context=previous.context, thinking=previous.thinking))
        if new_state != previous.state:
            reason = (f"probe timed out after {self._timeout}s"
                      if isinstance(exc, TimeoutError)
                      else f"probe failed: {type(exc).__name__}")
            self._emit(AvailabilityEvent(
                target=source, kind="state_transition",
                old_state=previous.state, new_state=new_state,
                reason=reason))

    def _emit(self, event: AvailabilityEvent) -> None:
        if self._on_event is None:
            return
        try:
            self._on_event(event)
        except Exception:  # a broken sink must never crash the scheduler
            logger.warning("availability event sink failed for %s",
                           event.target)


def promote_served(registry: DestinationRegistry, candidate: Candidate,
                   clock: Callable[[], float] = time.monotonic) -> None:
    """Request-success promotion: a completed (2xx) request is direct
    liveness evidence for its serving candidate - flip the health
    record to ``alive`` (``last_seen`` = now; capability hints and the
    attempt history preserved). Already alive: NO-OP, no registry
    write on the hot path. No availability event emission - limitation:
    the registry is the live source for is_demoted / presented-view, so
    routing and the view react immediately either way; the sink simply
    does not narrate this promotion."""
    previous = registry.health(candidate.base_url)
    if previous.state == HEALTH_ALIVE:
        return
    registry.set_health(candidate.base_url, CandidateHealth(
        state=HEALTH_ALIVE, last_seen=clock(),
        last_attempt=previous.last_attempt,
        context=previous.context, thinking=previous.thinking))
