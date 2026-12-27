"""Policy routing seam: pluggable decision function.

Extension point (policy-based routing): an operator policy REPLACES
the ordering of the selection steps and may subset the candidate list;
it never gates admission - real requests are always honored. The seam
sits AFTER registry selection, so its input candidates are already in
selection order; :func:`default_policy` keeps that order verbatim.

Invariants enforced by :func:`apply_policy` on top of any policy:

a. Never empty while the input is non-empty: an empty policy result
   (or one emptied by dropping invented candidates) falls back to the
   selection-ordered input, so a real request is always honored.
b. Never invent candidates: only objects present in the input list are
   kept (identity check, ``is``); unknown/invented candidates are
   dropped.
c. Deterministic: pure function - no I/O, no clock, no randomness;
   same inputs -> same output.

Capabilities are per-model capability hints (keys like ``"context"``,
``"reasoning"``) as opaque ``Mapping`` objects; the seam does not
interpret them - it only passes them to the policy unmodified.

Strategy menu: :func:`build_selection_policy` constructs the
operator-chosen strategy - ``precedence`` (the default pass-through),
``largest-context`` (deterministic sort by the context hint in the
capability snapshot, descending; hint-less candidates sort last), and
``round-robin`` (stateful rotation; state lives in the policy
instance). An unknown name raises
:class:`~reallms_gateway.config.ConfigError` AT CONSTRUCTION, so a bad
name fails at config-parse/startup, never at request time.

Health at the seam: :func:`apply_policy` accepts an OPTIONAL
``demoted`` input - a ``frozenset`` of demoted candidate identities
(``base_url``), computed by the caller from the registry's health
demotion predicate. ``None`` = no health information supplied:
health-aware strategies rotate the FULL selection-ordered set. When
supplied, it is forwarded to the policy as a FOURTH argument (the
wiring passes it only when non-empty); round-robin rotates WITHIN the
non-demoted subset and retains the demoted candidates as a tail
(connection-failure failover only),
largest-context ignores it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from reallms_gateway.gateway.registry import Candidate


class RoutingPolicy(Protocol):
    """A selection strategy: the presented model name, the candidate
    list, and the capability hints (+ the optional demoted identities)
    in, the selection order out. ``demoted`` is forwarded only when
    non-empty (the wiring passes it only then)."""

    def __call__(
        self,
        presented_model: str,
        candidates: list[Candidate],
        capabilities: Mapping[str, Mapping[str, object]],
        demoted: frozenset[str] | None = None,
        /,
    ) -> list[Candidate]: ...


SELECTION_POLICIES = ("precedence", "largest-context", "round-robin")


def default_policy(
    presented_model: str,
    candidates: list[Candidate],
    capabilities: Mapping[str, Mapping[str, object]],
    demoted=None,
) -> list[Candidate]:
    """Pass-through: input candidates are already in selection order.

    ``demoted`` (the seam's optional health input; see apply_policy)
    is accepted and ignored - precedence never demotes."""
    return list(candidates)


def apply_policy(
    policy: RoutingPolicy,
    presented_model: str,
    candidates: list[Candidate],
    capabilities: Mapping[str, Mapping[str, object]],
    demoted=None,
) -> list[Candidate]:
    """Run ``policy``, then enforce invariants a-c (module docstring).

    ``demoted`` is the optional health input: demoted candidate
    identities (``base_url``); forwarded to the policy as a fourth argument
    whenever supplied (the wiring passes it only when non-empty),
    ``None`` = no health information."""
    ordered = (
        policy(presented_model, candidates, capabilities)
        if demoted is None
        else policy(presented_model, candidates, capabilities, demoted)
    )
    kept = [item for item in ordered if any(item is source for source in candidates)]
    return kept if kept or not candidates else list(candidates)


def _context(
    item: Candidate, caps: Mapping[str, Mapping[str, object]]
) -> int | float | None:
    """Numeric context hint for one candidate, or ``None`` when absent /
    non-numeric. ``bool`` is rejected (bool is not a number); NaN is
    rejected because it would break the sort's determinism."""
    snapshot = caps.get(item.base_url)
    if not isinstance(snapshot, Mapping):
        return None
    value = snapshot.get("context")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:  # noqa: PLR0124 -- NaN != NaN is the only reliable NaN test
        return None
    return value


def _largest_context(
    model: str,
    candidates: list[Candidate],
    caps: Mapping[str, Mapping[str, object]],
    demoted: frozenset[str] | None = None,
) -> list[Candidate]:
    """Deterministic sort by context hint DESCENDING; ties and hint-less
    candidates keep the incoming selection order (stable sort). The
    health input (``demoted``) does not affect this strategy."""
    return sorted(
        candidates,
        key=lambda item: (_context(item, caps) is None, -(_context(item, caps) or 0)),
    )


def _round_robin() -> RoutingPolicy:
    """Stateful rotation policy: rotation state lives in THIS closure
    (the policy instance the wiring constructs per presented-model
    group). When the caller supplies the demoted identity set, rotation
    runs WITHIN the non-demoted subset and the demoted candidates are
    RETAINED as a tail - the adapter tries a tail candidate only on
    connection-level failures (HTTP statuses stay terminal), so a
    demoted destination remains the fallback instead of being
    discarded. An all-demoted input (or no health information) rotates
    the FULL selection-ordered set."""
    count = 0

    def rotate(model, candidates, caps, demoted=None):
        nonlocal count
        if not candidates:
            return []
        pool = candidates
        tail: list[Candidate] = []
        if demoted:
            active = [c for c in candidates if c.base_url not in demoted]
            if active:
                pool = active
                tail = [c for c in candidates if c.base_url in demoted]
        start = count % len(pool)
        count += 1
        return pool[start:] + pool[:start] + tail

    return rotate


def build_selection_policy(name: str) -> RoutingPolicy:
    """Construct the strategy named ``name`` (one of
    :data:`SELECTION_POLICIES`). ``precedence`` returns
    :func:`default_policy` itself. Unknown names raise
    :class:`~reallms_gateway.config.ConfigError` AT CONSTRUCTION."""
    if name not in SELECTION_POLICIES:
        # Lazy import: config.py imports this module for
        # SELECTION_POLICIES; a module-level import here would cycle.
        from reallms_gateway.config import ConfigError

        raise ConfigError(
            f"selection policy must be one of {SELECTION_POLICIES}, got {name!r}"
        )
    if name == "precedence":
        return default_policy
    if name == "largest-context":
        return _largest_context
    return _round_robin()
