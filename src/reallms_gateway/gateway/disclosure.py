"""Startup policy disclosure + availability lines.

Pure rendering: no I/O, no Config imports, no network. The wiring maps
Config + ingestion results into :class:`DisclosureInputs` and prints
the returned string once; log timestamps are the caller's, never
inside the rendered text.

Sanitization discipline: inputs carry NAMES ONLY - the credential
surface says configured/absent and which presented models have
overrides, never key material. The renderer never receives or emits
prompts, tool contents, or snapshot data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

DEGRADATION_POLICIES = ("hide", "error")
EVENT_KINDS = ("state_transition", "registered", "removed",
               "model_set_change")
_HEALTH_UNKNOWN = "unknown (not yet probed)"
HEALTH_STATES = ("alive", "dead", "unknown")
_HEALTH_LABELS = {"alive": "alive", "dead": "dead",
                  "unknown": _HEALTH_UNKNOWN}


@dataclass(frozen=True)
class CandidateSummary:
    """One candidate for a presented model, in EFFECTIVE order.

    ``source`` is the candidate source id (the destination id - every
    candidate, declared or merged in, is a destination);
    ``provenance`` says where it came from (uniformly "declared");
    ``priority`` is the declared selection precedence (None =
    declaration order); ``health`` is the candidate's CURRENT probe
    state - one of :data:`HEALTH_STATES` ("unknown" = no probe
    evidence). The startup summary states the POLICY and renders
    every candidate as never probed regardless; the refreshed
    candidate view renders ``health``."""

    source: str
    provenance: str
    priority: int | None
    health: str = "unknown"


@dataclass(frozen=True)
class DisclosureInputs:
    """Everything the startup summary needs, via an explicit interface.

    ``model_groups`` is presented name -> pattern in declaration order.
    ``candidates_by_model`` maps each presented model (including
    unmapped passthrough models presented under their own ID) to its
    candidates in EFFECTIVE precedence order - the caller computes that
    order; the renderer never re-orders. The credential surface is
    structure only: names, never key material. The bake is a separate
    mode with its own summary - the serve-time disclosure never
    receives opencode inputs."""

    model_groups: Mapping[str, str]
    candidates_by_model: Mapping[str, tuple[CandidateSummary, ...]]
    probe_timeout_seconds: float | None
    heartbeat_interval_seconds: float | None
    stale_after_seconds: float | None
    degradation_policy: str
    global_key_configured: bool
    override_models: tuple[str, ...]
    # Selection strategy: the effective GLOBAL default +
    # per-presented-name overrides. Strategy NAMES only (validated at
    # config parse against the policy menu) - sanitized by construction
    # (no keys, no URLs). None = not supplied: the renderer omits the
    # line (backward compatible for callers that predate the field).
    selection_policy: str | None = None
    selection_policy_overrides: Mapping[str, str] | None = None
    # Host-header defense switch. None = not supplied (backward
    # compatible: the renderer adds no line); the DISABLED line
    # renders ONLY on an explicit False.
    host_check: bool | None = None


def _seconds(value: float | None) -> str:
    return "not configured" if value is None else f"{value}s"


def _candidate_line(index: int, candidate: CandidateSummary,
                    health_label: str) -> str:
    """One numbered candidate line - shared by the startup and
    refreshed views so both render the same shape."""
    priority = ("none" if candidate.priority is None
                else str(candidate.priority))
    return (f"    {index}. {candidate.source} "
            f"| provenance={candidate.provenance} "
            f"| priority={priority} "
            f"| health: {health_label}")


def _health_label(state: str) -> str:
    if state not in HEALTH_STATES:
        # fixed menu only - the rejected value is NEVER echoed back
        raise ValueError(f"health must be one of {HEALTH_STATES}")
    return _HEALTH_LABELS[state]


def render_startup_policy(inputs: DisclosureInputs) -> str:
    """The startup summary: deterministic, no timestamps inside.

    Presented models, candidates in effective precedence order with
    provenance, per-candidate health as
    "unknown (not yet probed)" (the disclosure is the POLICY, not the
    health state), probe config, degradation policy, selection policy
    (global default + per-model strategy overrides, names only),
    credential-surface structure, and the Host-header defense state
    when it is explicitly disabled. The bake is a separate mode - no
    opencode/merge/drop lines ever render here."""
    if inputs.degradation_policy not in DEGRADATION_POLICIES:
        raise ValueError(
            f"degradation policy must be one of {DEGRADATION_POLICIES}, "
            f"got {inputs.degradation_policy!r}")
    lines = ["gateway startup policy"]
    lines.append("presented model groups (declaration order):")
    for name, pattern in inputs.model_groups.items():
        lines.append(f"  {name} = {pattern}")
    lines.append("candidates per presented model "
                 "(effective precedence order):")
    for model, candidates in inputs.candidates_by_model.items():
        if not candidates:
            lines.append(f"  {model}: (no candidates)")
            continue
        lines.append(f"  {model}:")
        for index, candidate in enumerate(candidates, 1):
            lines.append(
                _candidate_line(index, candidate, _HEALTH_UNKNOWN))
    lines.append(
        f"probe config: timeout={_seconds(inputs.probe_timeout_seconds)} "
        f"heartbeat={_seconds(inputs.heartbeat_interval_seconds)} "
        f"stale-after={_seconds(inputs.stale_after_seconds)}")
    lines.append(f"degradation policy: {inputs.degradation_policy}")
    if inputs.selection_policy is not None:
        # Selection strategy: names only - strategy names + presented
        # names, sanitized by construction.
        strategy_overrides = (", ".join(
            f"{name}={strategy}"
            for name, strategy
            in (inputs.selection_policy_overrides or {}).items())
            or "none")
        lines.append(
            f"selection policy: {inputs.selection_policy} | "
            f"per-model overrides: {strategy_overrides}")
    overrides = (", ".join(inputs.override_models)
                 if inputs.override_models else "none")
    global_key = "configured" if inputs.global_key_configured else "absent"
    lines.append(
        f"credential surface: global key: {global_key} | "
        f"per-model overrides: {overrides}")
    # The defense-off state is an explicit configuration choice: state
    # it. True/None render NO line (byte-identical to the pre-knob
    # output).
    if inputs.host_check is False:
        lines.append("host-header defense: DISABLED "
                     "(host_check = false)")
    return "\n".join(lines)


def render_candidate_view(candidates_by_model: Mapping[
        str, tuple[CandidateSummary, ...]]) -> str:
    """The refreshed candidate view: the same per-model grouping and
    candidate line shape as the startup summary's candidate block,
    but each candidate's health is its CURRENT probe state.

    ``candidates_by_model`` maps each presented model (including
    unmapped passthrough models presented under their own ID) to its
    candidates in EFFECTIVE precedence order - the caller computes
    that order; the renderer never re-orders. Each candidate's
    ``health`` must be one of :data:`HEALTH_STATES`; anything else
    (key material, URLs) is refused with ValueError."""
    lines = ["gateway candidate health",
             "candidates per presented model "
             "(effective precedence order):"]
    for model, candidates in candidates_by_model.items():
        if not candidates:
            lines.append(f"  {model}: (no candidates)")
            continue
        lines.append(f"  {model}:")
        for index, candidate in enumerate(candidates, 1):
            lines.append(_candidate_line(
                index, candidate, _health_label(candidate.health)))
    return "\n".join(lines)


@dataclass(frozen=True)
class CapabilityDelta:
    """One candidate's capability-record transition carried on a
    model-set-change event. ``old_*``/``new_*`` are the candidate's
    capability aggregates before/after the probe round
    (capability_metadata semantics: context = smallest known
    context-window hint, thinking = ANY-truthy reasoning presence);
    ``old_models`` is the candidate's PREVIOUS known model set with
    hints, captured before the probe round overwrites it - the sink
    reconstructs the old presented view from it to decide whether the
    delta actually moves the view. Names and numbers only: sanitized
    by construction."""

    old_context: int | None
    old_thinking: bool | None
    new_context: int | None
    new_thinking: bool | None
    old_models: Mapping[str, Mapping]


@dataclass(frozen=True)
class AvailabilityEvent:
    """One topology-change event. ``kind`` is one of
    :data:`EVENT_KINDS`. ``reason`` is the human-readable cause (e.g.
    "connect timeout after 5.0s"); ``consequence`` is the
    presented-view consequence (None = none to report);
    ``capability_delta`` is the candidate's capability transition
    (None = none carried - additive, backward compatible). The caller
    guarantees only ACTUAL changes are passed."""

    target: str
    kind: str
    old_state: str | None
    new_state: str
    reason: str | None = None
    consequence: str | None = None
    capability_delta: CapabilityDelta | None = None


def _flat(value: str) -> str:
    """One line per event: composed text must never break it."""
    return " ".join(value.split())


def _capability_value(value: int | bool | None) -> str:
    return "none" if value is None else str(value)


def render_availability_change(event: AvailabilityEvent) -> str | None:
    """The availability line renderer: one line per event (id, new state,
    reason, presented-view consequence, capability delta), or None
    when no line is warranted - a state or model-set "change" to the
    SAME value is not an actual transition, and the renderer never
    invents spam."""
    if event.kind not in EVENT_KINDS:
        raise ValueError(
            f"event kind must be one of {EVENT_KINDS}, got {event.kind!r}")
    if (event.old_state is not None
            and event.old_state == event.new_state):
        return None
    target = _flat(event.target)
    if event.kind == "registered":
        head = f"availability: {target} registered"
    elif event.kind == "removed":
        head = f"availability: {target} removed"
    elif event.kind == "model_set_change":
        head = (f"availability: {target} model set "
                f"{_flat(event.old_state or 'unknown')} -> "
                f"{_flat(event.new_state)}")
    else:  # state_transition
        head = (f"availability: {target} "
                f"{_flat(event.old_state or 'unknown')} -> "
                f"{_flat(event.new_state)}")
    if event.reason:
        head += f" (reason: {_flat(event.reason)})"
    if event.consequence:
        head += f"; view: {_flat(event.consequence)}"
    if event.capability_delta is not None:
        delta = event.capability_delta
        parts = []
        if delta.old_context != delta.new_context:
            parts.append("context "
                         f"{_capability_value(delta.old_context)} -> "
                         f"{_capability_value(delta.new_context)}")
        if delta.old_thinking != delta.new_thinking:
            parts.append("thinking "
                         f"{_capability_value(delta.old_thinking)} -> "
                         f"{_capability_value(delta.new_thinking)}")
        if parts:
            head += "; capabilities: " + ", ".join(parts)
    return head
