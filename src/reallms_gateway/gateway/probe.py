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
attempted); the top-up never fires for a server nobody requests
(the relaxed heartbeat still covers ALL candidates at its interval). Both speeds share
ONE in-flight dedup set (candidate identity = normalized base URL)
under an asyncio.Lock: a server is NEVER probed twice concurrently
from any source. :func:`promote_served` completes the loop: a
successfully served (2xx) request promotes its serving candidate to
``alive`` directly.

State machine (per candidate identity = normalized base URL; the
current state is read from the registry's health record):

- probe success -> ``alive`` (``last_seen`` = scheduler clock;
  ``last_attempt`` recorded on EVERY attempt, success or failure;
  ``discovery_ok`` set - a successful discovery is observed evidence).
- probe failure -> reconciled against the CURRENT registry record
  (the one captured before the fetch await may be stale: a request
  promotion can land DURING the await). A new positive record keeps
  its state and ``last_seen`` even when both clock readings coincide.
  Otherwise: ``dead`` when the candidate was previously ``alive`` or
  ``dead`` (sticky: fresh evidence of a destination that is down); a
  candidate never observed ``alive`` stays ``unknown`` - a destination
  that ignores probes keeps neutral standing and is never permanently
  demoted for not answering pings. A failed probe is outage evidence
  ONLY against discovery provenance: a chat-only destination
  (chat-proven, never successfully discovered) keeps its standing -
  serving requests without answering probes is not an outage.
  Repeated failures while ``dead`` are silent (anti-spam).
- A discovery response carrying an invalid model id (empty,
  non-string, or not UTF-8-encodable) counts as a probe failure:
  the catalog is never replaced partially.
- request success (:func:`promote_served`) -> ``alive`` with
  ``last_seen`` = now and the chat-proven marker set (attempt history,
  capability hints and discovery evidence preserved). Every successful
  chat records its evidence - repeated chats keep the record fresh, so
  a promotion landing during a probe's await is visible to that
  probe's failure reconcile. No availability event is emitted for this
  promotion - limitation: the registry is the live source for
  is_demoted/presented-view, so routing and view react immediately
  either way.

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
from collections.abc import Awaitable, Callable, Iterable, Mapping

from reallms_gateway.gateway import adapter
from reallms_gateway.gateway.disclosure import AvailabilityEvent, CapabilityDelta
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
    smallest = None
    saw_reason = False
    thinking = False
    for models in model_sets:
        for hints in models.values():
            value = hints.get("context")
            if (
                isinstance(value, int)
                and not isinstance(value, bool)
                and (smallest is None or value < smallest)
            ):
                smallest = value
            if "reasoning" in hints:
                saw_reason = True
                thinking = thinking or bool(hints["reasoning"])
    return {"context": smallest, "thinking": thinking if saw_reason else None}


def _model_label(models: Iterable[str]) -> str:
    """Deterministic one-line label for a model-set change event."""
    ordered = sorted(models)
    return ", ".join(ordered) if ordered else "(empty)"


def _validate_model_ids(identifiers: Iterable[str], base_url: str) -> None:
    """Discovery ids must be non-empty UTF-8-encodable strings BEFORE
    they replace the catalog: an empty or lone-surrogate id would
    poison the presented listing (its JSON serialization fails for
    the whole response), and a non-string id is not a model id at
    all. The WHOLE response is refused as malformed - never merged
    partially."""
    for model in identifiers:
        if not isinstance(model, str) or not model:
            raise adapter.AdapterError(
                f"malformed models response from {base_url}: "
                "entry id is not a non-empty string"
            )
        try:
            model.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise adapter.AdapterError(
                f"malformed models response from {base_url}: "
                "entry id is not UTF-8 encodable"
            ) from exc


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

    def __init__(  # noqa: PLR0913 -- the parameters are the scheduler's probe knobs
        self,
        registry: DestinationRegistry,
        fetch: Callable[[Candidate], Awaitable[list[str]]] = adapter.fetch_models,
        *,
        probe_timeout_seconds: float,
        heartbeat_interval_seconds: float,
        stale_after_seconds: float,
        clock: Callable[[], float] = time.monotonic,
        on_event: Callable[[AvailabilityEvent], None] | None = None,
    ):
        for name, value in (
            ("probe_timeout_seconds", probe_timeout_seconds),
            ("heartbeat_interval_seconds", heartbeat_interval_seconds),
            ("stale_after_seconds", stale_after_seconds),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive number, got {value!r}")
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
        for item in self._dedupe_by_identity(self._registry.candidates()):
            self._tasks.append(asyncio.create_task(self._loop(item)))

    async def stop(self) -> None:
        """Cancel every task - heartbeat loops AND in-flight top-up
        tasks - and await completion: no task leaks. Safe before
        :meth:`start` and twice."""
        self._stopped = True  # first: no new top-up during the drain
        tasks = self._tasks
        self._tasks = []
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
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
        await asyncio.gather(
            *(
                self._probe_guarded(item)
                for item in self._dedupe_by_identity(self._registry.candidates())
            ),
            return_exceptions=True,
        )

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
            for item in self._dedupe_by_identity(candidates):
                identity = item.base_url
                if not await self._try_begin(identity):
                    continue  # in-flight probe covers this identity
                try:
                    last = self._registry.health(identity).last_attempt
                    if last is not None and self._clock() - last <= self._stale_after:
                        self._end(identity)  # fresh: release the claim
                        continue
                    task = asyncio.create_task(self._run_top_up(item))
                    self._top_up_tasks.add(task)
                    task.add_done_callback(self._top_up_tasks.discard)
                except Exception:
                    # a failure between the claim and the task handoff
                    # must release the claim AND keep the loop going -
                    # the remaining candidates still top up for this
                    # request.
                    self._end(identity)
                    logger.warning(
                        "request top-up candidate failed: %s",
                        item.source,
                        exc_info=True,
                    )
        except Exception:
            # advisory machinery must never escalate into the request
            logger.warning("request top-up scheduling failed", exc_info=True)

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
    def _dedupe_by_identity(candidates: Iterable[Candidate]) -> list[Candidate]:
        """First-seen-order dedup by candidate identity: two
        destination ids CAN share one normalized base URL, and the
        server must be probed ONCE per round/top-up."""
        seen = set()
        unique = []
        for item in candidates:
            if item.base_url not in seen:
                seen.add(item.base_url)
                unique.append(item)
        return unique

    async def _loop(self, candidate: Candidate) -> None:
        while True:
            # shared in-flight dedup inside _probe_guarded: a top-up
            # probe holding this identity makes the heartbeat round
            # SKIP (no concurrent double-probe from any source; retries
            # next interval)
            await self._probe_guarded(candidate)
            await asyncio.sleep(self._heartbeat)

    async def _probe_candidate(self, candidate: Candidate) -> None:
        identity = candidate.base_url
        before = self._registry.health(identity)
        # The model-set baseline is the registry's CURRENT map for this
        # identity, NOT the passed candidate's copy - a top-up probe
        # carries a request-time snapshot, and a heartbeat probe may
        # have changed the set inside the narrow window (a stale
        # baseline double-reports an already-reported transition or
        # misses a real one). The passed candidate still supplies
        # source/fetch routing; the registry stays the source of truth.
        live = next(
            (item for item in self._registry.candidates() if item.base_url == identity),
            candidate,
        )
        old_models = {model: dict(hints) for model, hints in live.models.items()}
        old_names = frozenset(old_models)
        # The attempt clock is captured BEFORE the fetch await -
        # last_attempt records EVERY attempt, success or failure.
        attempt = self._clock()
        try:
            identifiers = await asyncio.wait_for(self._fetch(candidate), self._timeout)
            _validate_model_ids(identifiers, candidate.base_url)
        except Exception as exc:  # noqa: BLE001 -- advisory only: never fatal
            self._record_failure(candidate, exc, attempt, before)
            return
        latest = self._registry.health(identity)
        refreshed = self._registry.update_models(
            identity, {model: {} for model in identifiers}
        )
        current = capability_metadata([refreshed])
        self._registry.set_health(
            identity,
            CandidateHealth(
                HEALTH_ALIVE,
                self._clock(),
                attempt,
                current["context"],
                current["thinking"],
                chat_proven=latest.chat_proven,
                discovery_ok=True,
            ),
        )
        if latest.state != HEALTH_ALIVE:
            self._emit(
                AvailabilityEvent(
                    candidate.source, "state_transition", latest.state, HEALTH_ALIVE
                )
            )
        new_names = frozenset(identifiers)
        if old_names != new_names:
            # capability delta: the model-set-derived aggregates before
            # vs after - attached ONLY when they actually changed (a
            # hint-less set change carries no capability story).
            previous = capability_metadata([old_models])
            delta = None
            if (previous["context"], previous["thinking"]) != (
                current["context"],
                current["thinking"],
            ):
                delta = CapabilityDelta(
                    previous["context"],
                    previous["thinking"],
                    current["context"],
                    current["thinking"],
                    old_models,
                )
            self._emit(
                AvailabilityEvent(
                    candidate.source,
                    "model_set_change",
                    _model_label(old_names),
                    _model_label(new_names),
                    capability_delta=delta,
                )
            )

    def _record_failure(
        self,
        candidate: Candidate,
        error: Exception,
        attempt: float,
        before: CandidateHealth,
    ) -> None:
        # Probes for this identity cannot overlap. Each successful chat
        # replaces the immutable record, even twice in the same clock tick.
        identity = candidate.base_url
        current = self._registry.health(identity)
        newer_positive = current is not before and current.state == HEALTH_ALIVE
        # A failed probe is outage evidence ONLY against discovery
        # provenance: a chat-only destination (chat-proven, never
        # successfully discovered) keeps its standing - not answering
        # pings is not proof of outage for a server that serves
        # requests. Every other standing moves to dead (sticky while
        # failures continue); a candidate never observed alive stays
        # unknown - neutral standing for probe-ignoring destinations.
        # last_attempt records the failure attempt; last_seen stays
        # SUCCESS-only.
        chat_only = current.chat_proven and not current.discovery_ok
        if newer_positive or chat_only:
            state = current.state
        elif current.state in (HEALTH_ALIVE, HEALTH_DEAD):
            state = HEALTH_DEAD
        else:
            state = HEALTH_UNKNOWN
        self._registry.set_health(
            identity,
            CandidateHealth(
                state,
                current.last_seen,
                attempt,
                current.context,
                current.thinking,
                current.chat_proven,
                current.discovery_ok,
            ),
        )
        if state != current.state:
            message = (
                f"probe timed out after {self._timeout}s"
                if isinstance(error, TimeoutError)
                else f"probe failed: {type(error).__name__}"
            )
            self._emit(
                AvailabilityEvent(
                    candidate.source,
                    "state_transition",
                    current.state,
                    state,
                    reason=message,
                )
            )

    def _emit(self, event: AvailabilityEvent) -> None:
        if self._on_event is None:
            return
        try:
            self._on_event(event)
        except Exception:  # noqa: BLE001 -- a broken sink must never crash the scheduler
            logger.warning("availability event sink failed for %s", event.target)


def promote_served(
    registry: DestinationRegistry,
    candidate: Candidate,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Request-success promotion: a completed (2xx) request is direct
    liveness evidence for its serving candidate - the record flips to
    ``alive`` with ``last_seen`` = now and the chat-proven marker set
    (attempt history, capability hints and discovery evidence
    preserved). Every successful chat records its evidence (repeated
    chats keep the record fresh), so a promotion landing during a
    probe's await is visible to that probe's failure reconcile. No
    availability event emission - limitation: the registry is the live
    source for is_demoted / presented-view, so routing and the view
    react immediately either way; the sink simply does not narrate
    this promotion."""
    previous = registry.health(candidate.base_url)
    registry.set_health(
        candidate.base_url,
        CandidateHealth(
            HEALTH_ALIVE,
            clock(),
            previous.last_attempt,
            previous.context,
            previous.thinking,
            chat_proven=True,
            discovery_ok=previous.discovery_ok,
        ),
    )
