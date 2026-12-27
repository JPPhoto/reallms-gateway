import pytest

from reallms_gateway.gateway.disclosure import (
    AvailabilityEvent,
    CandidateSummary,
    CapabilityDelta,
    DisclosureInputs,
    render_availability_change,
    render_candidate_view,
    render_startup_policy,
)


def test_startup_empty_inputs_and_unconfigured_probe_values():
    inputs = DisclosureInputs(
        model_groups={},
        candidates_by_model={},
        probe_timeout_seconds=None,
        heartbeat_interval_seconds=None,
        stale_after_seconds=None,
        degradation_policy="error",
        global_key_configured=False,
        override_models=(),
    )

    assert render_startup_policy(inputs) == (
        "gateway startup policy\n"
        "presented model groups (declaration order):\n"
        "candidates per presented model (effective precedence order):\n"
        "probe config: timeout=not configured heartbeat=not configured "
        "stale-after=not configured\n"
        "degradation policy: error\n"
        "credential surface: global key: absent | per-model overrides: none"
    )


def test_startup_optional_selection_and_disabled_host_check():
    inputs = DisclosureInputs(
        model_groups={"qwen4": "qwen4*"},
        candidates_by_model={
            "qwen4": (
                CandidateSummary(source="d1", provenance="declared", priority=0),
            ),
        },
        probe_timeout_seconds=0.0,
        heartbeat_interval_seconds=1.0,
        stale_after_seconds=2.0,
        degradation_policy="hide",
        global_key_configured=True,
        override_models=("qwen4",),
        selection_policy="precedence",
        selection_policy_overrides={"qwen4": "round_robin"},
        host_check=False,
    )

    assert render_startup_policy(inputs) == (
        "gateway startup policy\n"
        "presented model groups (declaration order):\n"
        "  qwen4 = qwen4*\n"
        "candidates per presented model (effective precedence order):\n"
        "  qwen4:\n"
        "    1. d1 | provenance=declared | priority=0 | "
        "health: unknown (not yet probed)\n"
        "probe config: timeout=0.0s heartbeat=1.0s stale-after=2.0s\n"
        "degradation policy: hide\n"
        "selection policy: precedence | per-model overrides: "
        "qwen4=round_robin\n"
        "credential surface: global key: configured | "
        "per-model overrides: qwen4\n"
        "host-header defense: DISABLED (host_check = false)"
    )


def test_startup_rejects_unsupported_degradation_policy():
    inputs = DisclosureInputs(
        model_groups={},
        candidates_by_model={},
        probe_timeout_seconds=None,
        heartbeat_interval_seconds=None,
        stale_after_seconds=None,
        degradation_policy="vibes",
        global_key_configured=False,
        override_models=(),
    )

    with pytest.raises(ValueError) as error:
        render_startup_policy(inputs)

    assert str(error.value) == (
        "degradation policy must be one of ('hide', 'error'), got 'vibes'"
    )


def test_candidate_view_empty_and_multiple_candidates():
    assert render_candidate_view({}) == (
        "gateway candidate health\n"
        "candidates per presented model (effective precedence order):"
    )

    output = render_candidate_view(
        {
            "qwen4": (
                CandidateSummary(
                    source="first",
                    provenance="declared",
                    priority=0,
                    health="alive",
                ),
                CandidateSummary(
                    source="second",
                    provenance="declared",
                    priority=9,
                    health="unknown",
                ),
            ),
            "empty": (),
        }
    )
    assert output == (
        "gateway candidate health\n"
        "candidates per presented model (effective precedence order):\n"
        "  qwen4:\n"
        "    1. first | provenance=declared | priority=0 | health: alive\n"
        "    2. second | provenance=declared | priority=9 | "
        "health: unknown (not yet probed)\n"
        "  empty: (no candidates)"
    )


def test_candidate_view_rejects_unsupported_health_state():
    candidates = {
        "qwen4": (
            CandidateSummary(
                source="d1",
                provenance="declared",
                priority=None,
                health="unreachable",
            ),
        ),
    }

    with pytest.raises(ValueError) as error:
        render_candidate_view(candidates)

    assert str(error.value) == "health must be one of ('alive', 'dead', 'unknown')"


def test_availability_event_kinds_render_exact_lines():
    outputs = [
        render_availability_change(
            AvailabilityEvent(
                target="d1",
                kind="registered",
                old_state=None,
                new_state="registered",
            )
        ),
        render_availability_change(
            AvailabilityEvent(
                target="d1",
                kind="removed",
                old_state="alive",
                new_state="removed",
            )
        ),
        render_availability_change(
            AvailabilityEvent(
                target="d1",
                kind="state_transition",
                old_state=None,
                new_state="alive",
            )
        ),
        render_availability_change(
            AvailabilityEvent(
                target="d1",
                kind="model_set_change",
                old_state="Model A",
                new_state="Model B",
                reason="probe refetch\ncompleted",
            )
        ),
    ]

    assert outputs == [
        "availability: d1 registered",
        "availability: d1 removed",
        "availability: d1 unknown -> alive",
        (
            "availability: d1 model set Model A -> Model B "
            "(reason: probe refetch completed)"
        ),
    ]


def test_availability_delta_and_event_kind_validation():
    event = AvailabilityEvent(
        target="d1",
        kind="state_transition",
        old_state=None,
        new_state="alive",
        capability_delta=CapabilityDelta(
            old_context=1,
            old_thinking=False,
            new_context=0,
            new_thinking=True,
            old_models={},
        ),
    )
    assert render_availability_change(event) == (
        "availability: d1 unknown -> alive; "
        "capabilities: context 1 -> 0, thinking False -> True"
    )

    invalid = AvailabilityEvent(
        target="d1", kind="heartbeat", old_state=None, new_state="alive"
    )
    with pytest.raises(ValueError) as error:
        render_availability_change(invalid)
    assert str(error.value) == (
        "event kind must be one of "
        "('state_transition', 'registered', 'removed', 'model_set_change'), "
        "got 'heartbeat'"
    )
