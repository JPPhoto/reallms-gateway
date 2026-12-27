"""Request-path state holder: the atomic swap mechanism.

The gateway request path must read the CURRENT state per request so a
SIGHUP reload can replace destinations, model groups, credentials and
strategy instances without a restart. ``AppState`` is the mutable box
the app captures; ``GatewayState`` is the immutable snapshot it points
at. A reload swaps by REBINDING ``AppState.current`` in ONE assignment
with no await around it - atomic by single-event-loop discipline: no
other coroutine can observe a half-swapped state.

Lifecycle bookkeeping lives on the box, not the snapshot:
``scheduler_started`` lets the app lifespan and the reload coordinate
the probe scheduler's running state across swaps (the reload stops the
old scheduler and starts the replacement only when the previous one
was running). ``shutting_down`` is set by the lifespan finally BEFORE
it stops the scheduler: a reload whose local ``was_started`` is stale
(resumed after shutdown began) skips starting the replacement - no
probe tasks spawn post-shutdown. ``on_sighup`` is the signal handler
the lifespan registers on the serving loop (None = no SIGHUP wiring).
``log_level`` is the knob the app was started with: the lifespan
re-applies the per-request logging gate at serve time.

No I/O here: pure state shapes and the pure knob derivation on them
(``per_request_log_level``). The rebuild/swap machinery lives in the
assembly (``reallms_gateway.__main__``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from reallms_gateway.gateway.policy import RoutingPolicy
from reallms_gateway.gateway.probe import ProbeScheduler
from reallms_gateway.gateway.registry import DestinationRegistry


@dataclass(frozen=True)
class GatewayState:
    """One immutable request-path state snapshot.

    Every field is read PER REQUEST by the app (the holder makes the
    reads current). The mappings are copies - the holder never
    re-shares the caller's dicts. ``scheduler`` is the current probe
    scheduler (None keeps the lifespan inert); the scheduler itself is
    rebuilt by a reload (probe history resets - neutral start) and its
    running state is preserved by the box-level ``scheduler_started``
    flag."""

    registry: DestinationRegistry
    groups: Mapping[str, str]
    degradation_policy: str
    # The credential surface is repr/str-excluded (the Config
    # discipline: secrets never appear in debug output).
    global_api_key: str | None = field(repr=False)
    model_keys: Mapping[str, str] = field(repr=False)
    selection_policy: RoutingPolicy | None
    selection_policy_overrides: Mapping[str, RoutingPolicy]
    # Host-header defense switch: False disables the unauthenticated-
    # mode Host check (bridge deployments where the published Host can
    # never match the socket's address). Fail-safe default: True.
    host_check: bool = True
    scheduler: ProbeScheduler | None = None
    # Body-size limits + request timeouts: read PER REQUEST like every
    # field above, so a reload swap applies the new values to
    # SUBSEQUENT requests while in-flight requests keep the values
    # they were admitted with. The defaults mirror the [gateway] knob
    # defaults.
    max_request_bytes: int = 16 * 1024 * 1024
    body_read_timeout_seconds: float = 30.0
    connect_timeout_seconds: float = 5.0
    inference_read_timeout_seconds: float = 7200.0


@dataclass
class AppState:
    """Mutable state box: the app captures THIS; a reload rebinds
    ``current`` in one assignment (atomic swap). ``on_sighup`` is
    the SIGHUP handler the app lifespan registers on the serving loop
    (None = no wiring). ``scheduler_started`` tracks whether the
    current probe scheduler is running (lifespan/reload coordination;
    the reload preserves it across swaps). ``log_level`` is the knob
    the app was STARTED with: the lifespan re-applies the per-request
    logging gate at serve time (after uvicorn's configure_logging
    ran); a committed reload keeps it current. ``host``/``port`` are
    the bind the listener was STARTED with: the socket lives OUTSIDE
    the swappable state, so a reload that changes them is refused
    before any swap."""

    current: GatewayState
    on_sighup: Callable[[], None] | None = None
    scheduler_started: bool = False
    shutting_down: bool = False
    log_level: str = "INFO"
    host: str = "127.0.0.1"
    port: int = 8083


def per_request_log_level(knob: str) -> int | str:
    """The level the PER-REQUEST log families (the httpx request
    traces, the uvicorn access log) follow: they emit ONLY at the
    DEBUG knob. The knob itself at DEBUG; WARNING at INFO (INFO
    per-request lines stay silent); the knob itself above INFO
    (WARNING and above already silence them). The SINGLE source of
    truth for that rule - the assembly's ``_apply_log_level`` and the
    app lifespan both call this. Pure derivation: no logger is
    touched; callers apply the returned level via ``setLevel``."""
    if knob == "DEBUG":
        return logging.DEBUG
    if knob == "INFO":
        return logging.WARNING
    return knob
