"""Destination registry + selection/failover.

Single-event-loop rule (documented, not enforced by locks): this
registry is a plain data structure - NO threads, NO locks. Every
mutation (:meth:`DestinationRegistry.register`,
:meth:`DestinationRegistry.update_models`,
:meth:`DestinationRegistry.set_health`) happens on the single asyncio
event loop (or before the loop starts, at startup). Never mutate from
another thread; if a blocking dependency ever forces
``asyncio.to_thread``, state crossing must go through
``loop.call_soon_threadsafe``.

Candidate identity rule: a candidate destination is identified by its
normalized base URL (scheme + host + port, no trailing slash, default
ports stripped). A ``[gateway.destinations.<id>]`` entry declares a
candidate with precedence; opencode providers merged by
:func:`reallms_gateway.gateway.opencode.merge_providers` become FULLY
FIRST-CLASS destinations (appended after the declared ones; a
provider whose origin matches a declared destination is anchored to
it and adds nothing new). A destination's ``models`` list seeds its
known model set (empty hints) at registry construction, so routing
and the presented view work before the first probe; a successful
probe REPLACES the set via :meth:`DestinationRegistry.update_models`.
An origin binds ONE key-file binding: destinations sharing an origin
must share the same ``api_key_file`` (or none) - registration refuses
conflicting bindings, because the model sets and health pool by origin
while the adapter sends each candidate's own key.

Selection: candidates whose known model set contains at least one
model mapping to the presented name via
:func:`~reallms_gateway.gateway.mapping.map_model`, sorted by
(priority, declaration order); candidates without priority come after
prioritized ones in declaration order. Deterministic, no randomness.

Health preference: a candidate whose health record is ``dead`` (fresh
probe evidence of down, after liveness was observed) sorts BELOW
alive/no-evidence candidates - never excluded (real requests are
always honored). The sort is stable, so base order is preserved within
each group; without health records every candidate is neutral and
selection is unchanged. The demotion rule has ONE source of truth:
:func:`is_demoted` (exported for the policy seam so health-aware
strategies can identify the non-demoted subset without reimplementing
the rule).

Failover scope: connection-level failures only - httpx ``ConnectError``
(refused/DNS) and ``ConnectTimeout``, i.e. before the request is sent.
Read timeouts after send, HTTP error statuses, and mid-stream failures
are NEVER failed over (propagate verbatim). When all candidates fail
at connect level the transport answers 503 with the OpenAI-style body
from :func:`all_candidates_failed_body`.

Security: API keys are never stored here - only the configured key
file PATH (``api_key_file``), secrets are read from files only when
needed and are never logged, repr'd, or cross-forwarded.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from reallms_gateway.gateway.mapping import map_model

_DEFAULT_PORTS = {"http": 80, "https": 443}

# Credential-shaped garbage urlsplit never parses as userinfo: an
# authority carrying a colon, with an @ later in the URL (a delimiter
# precedes the @), e.g. "http://user:sec/ret@host". Refusals never
# echo any part of it - the host urlsplit would extract from such an
# authority IS the garbage. A clean "host:port" authority with no @
# after a delimiter is untouched.
_CRED_GARBAGE = re.compile(r"//[^/?#]*:[^/?#]*(?=[/?#][\s\S]*@)")

# Refusal-message placeholder for when no origin can be obtained safely.
_NO_SAFE_ORIGIN = "<no safe origin>"


class RegistryError(Exception):
    """Invalid destination input; fail fast with a precise message."""


def _safe_origin(value: str) -> str:
    """The diagnostic-safe echo of a rejected URL: the normalized
    origin (scheme://host[:port], IPv6 re-bracketed, default port
    stripped) when it can be obtained safely, else
    ``_NO_SAFE_ORIGIN``. Refusal messages reach startup stderr AND
    the reload fail-safe log, and a pasted URL can carry a token in
    its userinfo, path, query or fragment - none of those ever reach
    the message (an origin excludes all of them by construction).
    Credential-shaped authority garbage is never echoed at all, and a
    malformed port is dropped from the echo (it is the offending
    field)."""
    if _CRED_GARBAGE.search(value):
        return _NO_SAFE_ORIGIN
    try:
        parts = urlsplit(value)
        host = parts.hostname
    except ValueError:
        return _NO_SAFE_ORIGIN
    if not host:
        return _NO_SAFE_ORIGIN
    if ":" in host:  # IPv6 literal: re-bracket for the wire
        host = f"[{host}]"
    try:
        port = parts.port
    except ValueError:
        port = None
    if port is not None and port != _DEFAULT_PORTS.get(parts.scheme):
        return f"{parts.scheme}://{host}:{port}"
    return f"{parts.scheme}://{host}"


def _split_origin(value: str, *, allow_path: bool) -> str:
    """Normalize a base URL to ``scheme://host[:port]`` (candidate identity).

    Embedded credentials, query, fragment, and (unless ``allow_path``)
    any path are rejected. Default ports are stripped; IPv6 hosts are
    re-bracketed. Refusals name the offending field and reason and
    echo only a safely-obtainable origin (``_safe_origin``): raw paths,
    query strings, fragments, userinfo and parser messages that echo
    input never reach startup stderr or the reload fail-safe log.
    """
    try:
        parts = urlsplit(value)
    except ValueError as exc:
        raise RegistryError(
            f"invalid base URL {_safe_origin(value)!r}: unparsable"
        ) from exc
    try:
        port = parts.port
    except ValueError as exc:
        raise RegistryError(
            f"invalid base URL {_safe_origin(value)!r}: invalid port"
        ) from exc
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise RegistryError(
            f"base URL must be http(s) with a host: {_safe_origin(value)!r}"
        )
    if parts.username is not None or parts.password is not None:
        raise RegistryError(
            f"embedded credentials are rejected: {_safe_origin(value)!r}"
        )
    if parts.query or parts.fragment:
        raise RegistryError(f"query/fragment are rejected: {_safe_origin(value)!r}")
    if not allow_path and parts.path not in ("", "/"):
        raise RegistryError(
            f"path is rejected (fixed origin required): {_safe_origin(value)!r}"
        )
    host = parts.hostname
    if ":" in host:  # IPv6 literal: re-bracket for the wire
        host = f"[{host}]"
    origin = f"{parts.scheme}://{host}"
    if port is not None and port != _DEFAULT_PORTS[parts.scheme]:
        origin += f":{port}"
    try:
        # Check the longest URL we send, including the route suffix.
        httpx.URL(origin + "/v1/chat/completions")
    except httpx.InvalidURL:
        raise RegistryError("invalid base URL: rejected by HTTPX") from None
    return origin


def normalize_base_url(value: str) -> str:
    """Normalized fixed origin for DECLARED destinations: scheme + host +
    port, no trailing slash, no path/query/fragment/credentials."""
    return _split_origin(value, allow_path=False)


def ingested_origin(value: str) -> str:
    """Origin identity for an ingested opencode baseURL. Ingested URLs
    may carry a path (observed: ``/v1``); identity is the ORIGIN - the
    path is never kept for routing (the merge layer normalizes
    path-carrying URLs to the origin + a warning, consistent with
    declared destinations). Credentials/query/fragment rejected."""
    return _split_origin(value, allow_path=True)


def provider_origin(name: str, url: str) -> str:
    """Normalized origin for an ingested provider URL; a refusal names
    the provider (the single wrap shared by the merge layer and the
    bake's provider classification)."""
    try:
        return ingested_origin(url)
    except RegistryError as exc:
        raise RegistryError(f"opencode provider {name!r}: {exc}") from exc


@dataclass(frozen=True)
class Destination:
    """One destination: declared in the gateway config or MERGED IN by
    the opencode merge (fully first-class either way). Validation
    happens at construction so config loading and runtime registration
    share one source of truth. Destinations are UNIFORM: every
    destination is an OpenAI-compatible endpoint. ``api_key_file`` is
    the configured key-file PATH; the secret itself is never stored
    here (read from the file only, when needed; never repr'd/logged)."""

    id: str
    base_url: str
    priority: int | None = None  # lower = earlier; None = declaration order
    api_key_file: Path | None = None
    # Seed of model ids the destination is known to serve (empty hints):
    # the registry pre-populates its known model set from this, so
    # routing and the presented view work before the first probe.
    models: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise RegistryError("destination id must be a non-empty string")
        object.__setattr__(self, "base_url", normalize_base_url(self.base_url))
        if self.priority is not None and (
            isinstance(self.priority, bool)
            or not isinstance(self.priority, int)
            or self.priority < 0
        ):
            raise RegistryError("priority must be an integer >= 0 or absent")
        if not all(isinstance(x, str) and x for x in self.models):
            raise RegistryError("models must be non-empty strings")


@dataclass(frozen=True)
class Candidate:
    """One routable candidate for selection (identity = ``base_url``).

    ``models`` is the known model set: model id -> hints (context,
    reasoning); seeded from the destination's ``models`` list (empty hints)
    at construction, empty for unseeded destinations until the first
    successful probe fills the model IDs - probes refresh model IDs and
    never add hints.
    ``request_url`` is the operational URL for routing and is the
    OpenAI-compatible API root: ``base_url + "/v1"`` - every candidate
    is a destination whose normalized origin never carries a path, so
    the root is always origin + ``/v1`` (never doubled). The
    destination adapter appends ONLY ``/models`` or ``/chat/completions``
    to it. ``source`` is the destination id (every candidate is a
    destination). Treat all fields as read-only."""

    base_url: str
    request_url: str
    models: dict[str, dict]
    source: str
    destination: Destination


HEALTH_ALIVE = "alive"
HEALTH_DEAD = "dead"
HEALTH_UNKNOWN = "unknown"


@dataclass(frozen=True)
class CandidateHealth:
    """One candidate's health record. ``state`` is ``alive`` / ``dead``
    / ``unknown``; ``unknown`` = no probe evidence (neutral standing).
    ``last_seen`` is the scheduler-clock time of the last SUCCESSFUL
    probe OR served request. ``last_attempt`` is the scheduler-clock
    time of the last probe ATTEMPT - recorded on EVERY attempt, success
    or failure (the request-driven top-up staleness gate reads it;
    None = never attempted). ``context`` / ``thinking`` are the
    capability snapshot derived from the candidate's model hints.
    ``chat_proven`` marks positive evidence that came from a
    successfully served request (set only by request-success
    promotion); ``discovery_ok`` marks a successfully observed
    discovery probe. The probe scheduler decides with these two
    whether a failed probe constitutes outage evidence: a failed
    discovery ping proves nothing about a chat-only destination (it
    serves requests without ever answering probes), while a
    discovery-proven candidate that stops answering is fresh outage
    evidence. ``dead`` means fresh probe evidence of down AFTER
    liveness was observed - a destination that ignores probes is kept
    ``unknown`` (never permanently demoted); that gate lives in the
    probe scheduler, this record stores what it is told. Replaced
    wholesale via :meth:`DestinationRegistry.set_health` on the event
    loop - never mutated in place."""

    state: str = HEALTH_UNKNOWN
    last_seen: float | None = None
    last_attempt: float | None = None
    context: int | None = None
    thinking: bool | None = None
    chat_proven: bool = False
    discovery_ok: bool = False


def validate_key_bindings(destinations: Iterable[Destination]) -> None:
    """Shared origin catalogs and health require one key-file binding per origin."""
    by_origin: dict[str, Destination] = {}
    for destination in destinations:
        first = by_origin.setdefault(destination.base_url, destination)
        if first.api_key_file != destination.api_key_file:
            raise RegistryError(
                f"conflicting key-file bindings at origin "
                f"{destination.base_url!r}: destinations {first.id!r} "
                f"and {destination.id!r} must share one binding"
            )


def _candidate(dest: Destination, models: dict[str, dict]) -> Candidate:
    """Candidate for a destination: the request URL is the OpenAI API
    root (origin + /v1), source is the destination id. The caller
    decides the model-set aliasing (defensive copy vs live)."""
    return Candidate(dest.base_url, dest.base_url + "/v1", models, dest.id, dest)


class DestinationRegistry:
    """Destinations and their known model sets (mutate only on the
    event loop; plain data structure, no locks). Every candidate is a
    destination."""

    def __init__(self, destinations: Iterable[Destination] = ()):
        self._destinations = list(destinations)
        validate_key_bindings(self._destinations)
        # normalized origin -> the destination's known model set
        # (seeded from `models`, refreshed by probes)
        self._models: dict[str, dict[str, dict]] = {}
        # candidate identity (normalized base URL) -> health record
        # (probe results); absent = never probed = neutral
        self._health: dict[str, CandidateHealth] = {}
        # Declared model seeds: a destination's `models` list
        # pre-populates its known model set (empty hints), so the
        # presented view and routing work before the first probe. A
        # successful probe later REPLACES the set (update_models); a
        # failed probe never touches it.
        for dest in self._destinations:
            if dest.models:
                known = self._models.setdefault(dest.base_url, {})
                for model in dest.models:
                    known.setdefault(model, {})

    @property
    def destinations(self) -> tuple[Destination, ...]:
        return tuple(self._destinations)

    def register(self, destination: Destination) -> None:
        """Runtime registration; call on the event loop. Duplicate
        ids are refused - one declared entry per destination id."""
        if any(item.id == destination.id for item in self._destinations):
            raise RegistryError(f"duplicate destination id: {destination.id!r}")
        validate_key_bindings([*self._destinations, destination])
        self._destinations.append(destination)

    def selection_key(self, candidate: Candidate) -> tuple[bool, bool, int]:
        """Prefer live or unknown candidates, then explicit priority.

        Stable sorting preserves declaration order for ties.
        """
        priority = candidate.destination.priority
        return is_demoted(self, candidate.base_url), priority is None, priority or 0

    def select_candidates(
        self, presented_model: str, groups: Mapping[str, str]
    ) -> list[Candidate]:
        """Selection for a presented model name: candidates whose
        known model set contains >=1 model mapping to ``presented_model``,
        sorted by (priority, declaration order); candidates without
        declared priority come after prioritized ones in declaration
        order. Deterministic. (Merged endpoints are destinations - no
        separate fallback enumeration.)"""
        result = []
        for dest in self._destinations:
            models = self._models.get(dest.base_url, {})
            if any(map_model(model, groups) == presented_model for model in models):
                # Freeze the request's catalog before a probe can update it in place.
                result.append(_candidate(dest, {m: dict(h) for m, h in models.items()}))
        result.sort(key=self.selection_key)
        return result

    def candidates(self) -> list[Candidate]:
        """Every candidate regardless of model coverage - the probe
        enumeration. DECLARED destinations only (merged endpoints are
        destinations by the time the registry is built). Order:
        declaration order. ``models`` is the registry's live model
        mapping for that identity (probe updates are visible through
        it)."""
        return [
            _candidate(d, self._models.get(d.base_url, {})) for d in self._destinations
        ]

    def health(self, base_url: str) -> CandidateHealth:
        """Health record for a candidate identity; the neutral default
        (``unknown``, no evidence) when never probed."""
        return self._health.get(base_url, CandidateHealth())

    def set_health(self, base_url: str, health: CandidateHealth) -> None:
        """Update a candidate's health record from probe results.
        Call on the event loop. Unknown candidate identities are
        refused (fail fast)."""
        self._require_candidate(base_url)
        self._health[base_url] = health

    def update_models(
        self, base_url: str, models: Mapping[str, Mapping]
    ) -> dict[str, dict]:
        """Refresh a candidate's known model set from probe results.
        The probed set REPLACES the known set - a model absent from it
        is dropped (no stale leakage) - and per-model hints merge per
        key (later wins), so probed model IDs keep any previously
        recorded capability hints. Destinations without a known-model
        entry get one (the first successful probe creates it). Returns
        a fresh copy of the resulting set. Call on the event loop.
        Unknown candidate identities are refused."""
        self._require_candidate(base_url)
        known = self._models.setdefault(base_url, {})
        for model, hints in models.items():
            known.setdefault(model, {}).update(hints)
        for model in tuple(known):
            if model not in models:
                del known[model]
        return {model: dict(hints) for model, hints in known.items()}

    def _require_candidate(self, base_url: str) -> None:
        """Fail fast on an unknown candidate identity (every candidate
        is a destination, so the check is the declared-destination base
        URLs only)."""
        if not any(d.base_url == base_url for d in self._destinations):
            raise RegistryError(f"unknown candidate: {base_url!r}")


def is_demoted(registry: DestinationRegistry, base_url: str) -> bool:
    """Health demotion predicate - the SINGLE SOURCE OF TRUTH for
    "fresh probed-down": True when the candidate's health record is
    ``dead``. :meth:`DestinationRegistry.select_candidates` demotes on
    this predicate, and the policy seam consumes it (via the ``demoted``
    input of apply_policy) so health-aware strategies can identify the
    non-demoted subset WITHOUT reimplementing the rule. Neutral
    identities (never probed, probe-ignoring) are not demoted; an
    unknown identity is neutral by construction."""
    return registry.health(base_url).state == HEALTH_DEAD


def failover_eligible(exc: BaseException) -> bool:
    """Failover decision: ONLY pre-send connection failures may
    failover - httpx ``ConnectError`` (refused/DNS) and
    ``ConnectTimeout``. Read timeouts after send, HTTP error statuses,
    and mid-stream failures return False and must propagate verbatim.
    The HTTP transport that executes failover consumes this."""
    return isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout))


def all_candidates_failed_body() -> dict:
    """503 OpenAI-style error body (all-down rule) for when every
    candidate failed at connect level. Never a fabricated 200/SSE."""
    return {
        "error": {
            "message": "no destination available: all candidates failed to connect",
            "type": "server_error",
            "code": "all_candidates_unreachable",
        }
    }
