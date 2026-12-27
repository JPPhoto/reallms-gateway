from reallms_gateway.gateway.disclosure import (
    AvailabilityEvent,
    CapabilityDelta,
    render_availability_change,
)


def test_sink_silent_when_renderer_warrants_no_line():
    event = AvailabilityEvent(
        target="d1",
        kind="state_transition",
        old_state="alive",
        new_state="alive",
    )

    assert render_availability_change(event) is None


def test_sink_state_transition_renders_view_consequence():
    event = AvailabilityEvent(
        target="d1",
        kind="state_transition",
        old_state="unknown",
        new_state="alive",
        consequence="qwen4 served by d1",
    )

    assert render_availability_change(event) == (
        "availability: d1 unknown -> alive; view: qwen4 served by d1"
    )


def test_sink_model_set_change_renders_consequence_when_view_changes():
    event = AvailabilityEvent(
        target="d1",
        kind="model_set_change",
        old_state="Qwen4-A",
        new_state="Mini-X, Qwen4-A",
        consequence="mini, qwen4 served by d1",
    )

    assert render_availability_change(event) == (
        "availability: d1 model set Qwen4-A -> Mini-X, Qwen4-A; "
        "view: mini, qwen4 served by d1"
    )


def test_sink_model_set_change_no_view_clause_when_view_unchanged():
    event = AvailabilityEvent(
        target="d1",
        kind="model_set_change",
        old_state="Qwen4-A",
        new_state="Qwen4-A, Qwen4-B",
    )

    assert render_availability_change(event) == (
        "availability: d1 model set Qwen4-A -> Qwen4-A, Qwen4-B"
    )


def test_sink_empty_consequence_renders_cleanly():
    known_target = AvailabilityEvent(
        target="d1",
        kind="state_transition",
        old_state="unknown",
        new_state="alive",
    )
    unknown_target = AvailabilityEvent(
        target="ghost",
        kind="state_transition",
        old_state="unknown",
        new_state="alive",
    )

    assert [
        render_availability_change(known_target),
        render_availability_change(unknown_target),
    ] == [
        "availability: d1 unknown -> alive",
        "availability: ghost unknown -> alive",
    ]


def test_sink_no_change_event_stays_silent_with_context():
    event = AvailabilityEvent(
        target="d1",
        kind="state_transition",
        old_state="alive",
        new_state="alive",
        consequence="qwen4 served by d1",
    )

    assert render_availability_change(event) is None


def test_capability_delta_thinking_move_renders_clause():
    event = AvailabilityEvent(
        target="d1",
        kind="model_set_change",
        old_state="Qwen4-X",
        new_state="Qwen4-Y",
        capability_delta=CapabilityDelta(
            old_context=8192,
            old_thinking=True,
            new_context=None,
            new_thinking=None,
            old_models={"Qwen4-X": {"context": 8192, "reasoning": True}},
        ),
    )

    assert render_availability_change(event) == (
        "availability: d1 model set Qwen4-X -> Qwen4-Y; "
        "capabilities: context 8192 -> none, thinking True -> none"
    )
