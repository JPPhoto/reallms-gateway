"""Startup policy disclosure + availability lines.

Pure rendering: no I/O, no Config imports, no network. The wiring maps
Config + the registry's candidates into :class:`DisclosureInputs` and prints
the returned string once; log timestamps are the caller's, never
inside the rendered text.

Sanitization discipline: inputs carry NAMES ONLY - the credential
surface says configured/absent and which presented models have
overrides, never key material. The renderer never receives or emits
prompts, tool contents, or snapshot data.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

DEGRADATION_POLICIES = ("hide", "error")
EVENT_KINDS = ("state_transition", "registered", "removed", "model_set_change")
HEALTH_STATES = ("alive", "dead", "unknown")


@dataclass(frozen=True)
class CandidateSummary:
    """One candidate for a presented model, in EFFECTIVE order.

    ``source`` is the candidate source id (the destination id);
    ``provenance`` says where it came from; ``priority`` is the declared
    selection precedence (None = declaration order); ``health`` is the
    candidate's CURRENT probe state - one of :data:`HEALTH_STATES`
    ("unknown" = no probe evidence). The startup summary states the
    POLICY and renders every candidate as never probed; the refreshed
    candidate view renders ``health``."""

    source: str
    provenance: str
    priority: int | None
    health: str = "unknown"


@dataclass(frozen=True)
class DisclosureInputs:
    """Everything the startup summary needs, via an explicit interface.

    ``model_groups`` is presented name -> pattern in declaration order.
    ``candidates_by_model`` maps each presented model to its candidates
    in EFFECTIVE precedence order - the caller computes that order; the
    renderer never re-orders. The credential surface is structure only:
    names, never key material."""

    model_groups: Mapping[str, str]
    candidates_by_model: Mapping[str, tuple[CandidateSummary, ...]]
    probe_timeout_seconds: float | None
    heartbeat_interval_seconds: float | None
    stale_after_seconds: float | None
    degradation_policy: str
    global_key_configured: bool
    override_models: tuple[str, ...]
    # Selection strategy: the effective GLOBAL default +
    # per-presented-name overrides. Strategy NAMES only (sanitized by
    # construction: no keys, no URLs). None = not supplied: the renderer
    # omits the line.
    selection_policy: str | None = None
    selection_policy_overrides: Mapping[str, str] | None = None
    # Host-header defense switch. None = not supplied (the renderer adds
    # no line); the DISABLED line renders ONLY on an explicit False.
    host_check: bool | None = None


@dataclass(frozen=True)
class CapabilityDelta:
    """One candidate's capability-record transition carried on a
    model-set-change event. ``old_*``/``new_*`` are the capability
    aggregates before/after the probe round; ``old_models`` is the
    candidate's PREVIOUS known model set. Names and numbers only:
    sanitized by construction."""

    old_context: int | None
    old_thinking: bool | None
    new_context: int | None
    new_thinking: bool | None
    old_models: Mapping[str, Mapping]


@dataclass(frozen=True)
class AvailabilityEvent:
    """One topology-change event. ``kind`` is one of
    :data:`EVENT_KINDS`. ``reason`` is the human-readable cause;
    ``consequence`` is the presented-view consequence (None = none to
    report); ``capability_delta`` is the candidate's capability
    transition (None = none carried). The caller guarantees only ACTUAL
    changes are passed."""

    target: str
    kind: str
    old_state: str | None
    new_state: str
    reason: str | None = None
    consequence: str | None = None
    capability_delta: CapabilityDelta | None = None


def _seconds(value: float | None) -> str:
    return "not configured" if value is None else f"{value}s"


def _candidate(index: int, item: CandidateSummary, health: str) -> str:
    """One numbered candidate line - shared by the startup and
    refreshed views so both render the same shape."""
    priority = "none" if item.priority is None else str(item.priority)
    return f"    {index}. {item.source} | provenance={item.provenance} | priority={priority} | health: {health}"


def _health(state: str) -> str:
    if state not in HEALTH_STATES:
        # fixed menu only - the rejected value is NEVER echoed back
        raise ValueError(f"health must be one of {HEALTH_STATES}")
    return "unknown (not yet probed)" if state == "unknown" else state


def render_startup_policy(inputs: DisclosureInputs) -> str:
    """The startup summary: deterministic, no timestamps inside.

    Presented models, candidates in effective precedence order with
    provenance, per-candidate health as "unknown (not yet probed)" (the
    disclosure is the POLICY, not the health state), probe config,
    degradation policy, selection policy, credential-surface structure,
    and the Host-header defense state when explicitly disabled."""
    if inputs.degradation_policy not in DEGRADATION_POLICIES:
        raise ValueError(
            f"degradation policy must be one of {DEGRADATION_POLICIES}, got {inputs.degradation_policy!r}"
        )
    lines = ["gateway startup policy", "presented model groups (declaration order):"]
    lines.extend(
        f"  {name} = {pattern}" for name, pattern in inputs.model_groups.items()
    )
    lines.append("candidates per presented model (effective precedence order):")
    for model, candidates in inputs.candidates_by_model.items():
        if not candidates:
            lines.append(f"  {model}: (no candidates)")
        else:
            lines.append(f"  {model}:")
            lines.extend(
                _candidate(i, c, "unknown (not yet probed)")
                for i, c in enumerate(candidates, 1)
            )
    lines.append(
        f"probe config: timeout={_seconds(inputs.probe_timeout_seconds)} heartbeat={_seconds(inputs.heartbeat_interval_seconds)} stale-after={_seconds(inputs.stale_after_seconds)}"
    )
    lines.append(f"degradation policy: {inputs.degradation_policy}")
    if inputs.selection_policy is not None:
        pairs = inputs.selection_policy_overrides or {}
        override = (
            ", ".join(f"{name}={value}" for name, value in pairs.items()) or "none"
        )
        lines.append(
            f"selection policy: {inputs.selection_policy} | per-model overrides: {override}"
        )
    keys = ", ".join(inputs.override_models) if inputs.override_models else "none"
    global_key = "configured" if inputs.global_key_configured else "absent"
    lines.append(
        f"credential surface: global key: {global_key} | per-model overrides: {keys}"
    )
    # The defense-off state is an explicit configuration choice: state
    # it. True/None render NO line.
    if inputs.host_check is False:
        lines.append("host-header defense: DISABLED (host_check = false)")
    return "\n".join(lines)


def render_candidate_view(
    candidates_by_model: Mapping[str, tuple[CandidateSummary, ...]],
) -> str:
    """The refreshed candidate view: the same per-model grouping and
    candidate line shape as the startup summary's candidate block, but
    each candidate's health is its CURRENT probe state. Each candidate's
    ``health`` must be one of :data:`HEALTH_STATES`; anything else is
    refused with ValueError."""
    lines = [
        "gateway candidate health",
        "candidates per presented model (effective precedence order):",
    ]
    for model, candidates in candidates_by_model.items():
        if not candidates:
            lines.append(f"  {model}: (no candidates)")
            continue
        lines.append(f"  {model}:")
        lines.extend(
            _candidate(i, item, _health(item.health))
            for i, item in enumerate(candidates, 1)
        )
    return "\n".join(lines)


def render_availability_change(event: AvailabilityEvent) -> str | None:
    """The availability line renderer: one line per event (id, new state,
    reason, presented-view consequence, capability delta), or None
    when no line is warranted - a state or model-set "change" to the
    SAME value is not an actual transition."""
    if event.kind not in EVENT_KINDS:
        raise ValueError(f"event kind must be one of {EVENT_KINDS}, got {event.kind!r}")
    if event.old_state is not None and event.old_state == event.new_state:
        return None
    target = " ".join(event.target.split())
    old = " ".join((event.old_state or "unknown").split())
    new = " ".join(event.new_state.split())
    if event.kind == "registered":
        line = f"availability: {target} registered"
    elif event.kind == "removed":
        line = f"availability: {target} removed"
    elif event.kind == "model_set_change":
        line = f"availability: {target} model set {old} -> {new}"
    else:
        line = f"availability: {target} {old} -> {new}"
    if event.reason:
        line += f" (reason: {' '.join(event.reason.split())})"
    if event.consequence:
        line += f"; view: {' '.join(event.consequence.split())}"
    delta = event.capability_delta
    if delta:
        parts = []
        for name, before, after in (
            ("context", delta.old_context, delta.new_context),
            ("thinking", delta.old_thinking, delta.new_thinking),
        ):
            if before != after:
                left = "none" if before is None else str(before)
                right = "none" if after is None else str(after)
                parts.append(f"{name} {left} -> {right}")
        if parts:
            line += "; capabilities: " + ", ".join(parts)
    return line
