"""Disclosure tests: startup policy + availability lines.

Pure rendering functions with an explicit input interface; fakes only -
never a real backend.

Covers: every startup-summary element (presented models,
candidates in effective order with provenance, probe
config, degradation policy, credential-surface
structure, "unknown (not yet probed)" health); the refreshed
candidate view with CURRENT health per candidate; the serve-time
disclosure never mentions opencode inputs (the bake is a separate
mode); determinism;
availability lines for each event kind; no secret material in any
rendered output; no line without an actual change (anti-spam).
"""

from __future__ import annotations

import pytest

from reallms_gateway.gateway.disclosure import (
    AvailabilityEvent,
    CandidateSummary,
    DisclosureInputs,
    render_availability_change,
    render_startup_policy,
)

# A secret-like string that must NEVER appear in any rendered output.
SECRET = "sk-live-SECRET-material-42"  # noqa: S105 -- fake fixture: a secret-like string that must never be rendered


def _inputs(**overrides) -> DisclosureInputs:
    """Fake disclosure inputs covering every rendered element."""
    base = {
        "model_groups": {"qwen4": "qwen4*", "llama": "llama*"},
        "candidates_by_model": {
            "qwen4": (
                CandidateSummary(
                    source="llama-main", provenance="declared", priority=0
                ),
                # Merged endpoints are destinations - provenance
                # reads "declared" uniformly.
                CandidateSummary(
                    source="merge-b", provenance="declared", priority=None
                ),
            ),
            "llama": (),
        },
        "probe_timeout_seconds": 5.0,
        "heartbeat_interval_seconds": 30.0,
        "stale_after_seconds": 45.0,
        "degradation_policy": "hide",
        "global_key_configured": True,
        "override_models": ("qwen4",),
    }
    base.update(overrides)
    return DisclosureInputs(**base)


# -- startup policy summary ---------------------------------------------------


def test_startup_summary_contains_every_disclosure_element():
    out = render_startup_policy(_inputs())
    # presented models + their patterns
    assert "qwen4" in out and "qwen4*" in out
    assert "llama" in out and "llama*" in out
    # candidates with provenance, effective order preserved
    assert "llama-main" in out
    assert "declared" in out  # provenance: declared destination
    # probe configuration (timeout, heartbeat, stale-after)
    assert "probe config: timeout=5.0s heartbeat=30.0s stale-after=45.0s" in out
    # degradation policy
    assert "hide" in out
    # credential-surface structure (names only)
    assert "configured" in out
    # per-candidate health (the disclosure states the POLICY, not health)
    assert "unknown (not yet probed)" in out


def test_startup_summary_never_mentions_opencode_inputs():
    # Converted from the merge-order / merged-endpoints / dropped-
    # providers line coverage: the bake is a SEPARATE mode (its own
    # summary), so the serve-time disclosure NEVER mentions opencode
    # files, merged endpoints, or dropped providers.
    out = render_startup_policy(_inputs())
    assert "opencode" not in out
    assert "merged" not in out
    assert "dropped" not in out
    assert "name collision" not in out


def test_startup_summary_preserves_caller_effective_order():
    # The renderer must NOT re-order: whatever effective order the caller
    # computed order is what gets rendered.
    inputs = _inputs(
        candidates_by_model={
            "qwen4": (
                CandidateSummary(source="zeta", provenance="declared", priority=None),
                CandidateSummary(source="alpha", provenance="declared", priority=0),
            )
        }
    )
    out = render_startup_policy(inputs)
    assert out.index("zeta") < out.index("alpha")


def test_startup_summary_is_deterministic():
    first = render_startup_policy(_inputs())
    second = render_startup_policy(_inputs())
    assert first == second


def test_startup_summary_empty_candidates_render_placeholder():
    out = render_startup_policy(_inputs(candidates_by_model={"qwen4": ()}))
    assert "no candidates" in out


def test_startup_summary_absent_credentials_render_plain():
    out = render_startup_policy(
        _inputs(global_key_configured=False, override_models=())
    )
    assert "none" in out
    assert "absent" in out


def test_startup_summary_includes_passthrough_models_without_group():
    # Unmapped destination models are presented under their own ID:
    # they appear in candidates_by_model without a model_groups entry.
    out = render_startup_policy(
        _inputs(
            candidates_by_model={
                "gpt-oss": (
                    CandidateSummary(
                        source="llama-main", provenance="declared", priority=0
                    ),
                ),
            }
        )
    )
    assert "gpt-oss" in out


def test_startup_summary_rejects_unknown_degradation_policy():
    with pytest.raises(ValueError):
        render_startup_policy(_inputs(degradation_policy="vibes"))


def test_startup_summary_never_contains_secret_material():
    # Hardening: SECRET is placed INTO the credential-surface
    # flag - a field the renderer DOES emit, but only as configured/
    # absent structure. The canary's absence is now a real check: a
    # renderer that echoed the flag's value would fail.
    out = render_startup_policy(_inputs(global_key_configured=SECRET))
    assert SECRET not in out
    assert "sk-live" not in out
    # credential surface shows structure, not material; non-secret
    # names ARE present (the field was processed, not dropped)
    assert "global key: configured" in out
    assert "per-model overrides: qwen4" in out


def test_host_check_false_renders_disabled_line():
    # host_check = False: the disclosure states the Host-header
    # defense is OFF (the operator turned it off deliberately).
    out = render_startup_policy(_inputs(host_check=False))
    assert "host-header defense: DISABLED (host_check = false)" in out


def test_host_check_disabled_line_follows_credential_surface():
    # Position pin: the line comes right after the credential-surface
    # line.
    out = render_startup_policy(_inputs(host_check=False))
    lines = out.splitlines()
    idx = next(
        i for i, line in enumerate(lines) if line.startswith("credential surface:")
    )
    assert lines[idx + 1] == "host-header defense: DISABLED (host_check = false)"


def test_host_check_true_or_none_renders_no_line():
    # True and None (not supplied): byte-identical to the pre-knob
    # output - no host-header line at all.
    baseline = render_startup_policy(_inputs())
    for value in (True, None):
        out = render_startup_policy(_inputs(host_check=value))
        assert "host-header" not in out
    assert render_startup_policy(_inputs(host_check=True)) == baseline


# -- refreshed candidate view -------------------------------------------------


def _view():
    """Fake presented-model -> candidates mapping carrying current
    health states (the default health = never probed)."""
    return {
        "qwen4": (
            CandidateSummary(
                source="llama-main", provenance="declared", priority=0, health="alive"
            ),
            CandidateSummary(
                source="merge-b", provenance="declared", priority=None, health="dead"
            ),
        ),
        "llama": (
            CandidateSummary(source="llama-side", provenance="declared", priority=None),
        ),
    }


def test_candidate_view_shows_current_health():
    from reallms_gateway.gateway.disclosure import render_candidate_view

    out = render_candidate_view(_view())
    assert "health: alive" in out
    assert "health: dead" in out
    # default health = never probed, rendered like the startup view
    assert "health: unknown (not yet probed)" in out


def test_candidate_view_line_shape_matches_startup_block():
    from reallms_gateway.gateway.disclosure import render_candidate_view

    out = render_candidate_view(_view())
    assert (
        "    1. llama-main | provenance=declared | priority=0 | health: alive"
    ) in out
    assert (
        "    2. merge-b | provenance=declared | priority=none | health: dead"
    ) in out


def test_candidate_view_groups_by_presented_model_in_caller_order():
    from reallms_gateway.gateway.disclosure import render_candidate_view

    out = render_candidate_view(_view())
    lines = out.splitlines()
    assert lines.index("  qwen4:") < lines.index("  llama:")
    # candidates sit under their model, effective order preserved
    qwen_idx = lines.index("  qwen4:")
    assert lines[qwen_idx + 1].startswith("    1. llama-main")
    assert lines[qwen_idx + 2].startswith("    2. merge-b")


def test_candidate_view_empty_candidates_render_placeholder():
    from reallms_gateway.gateway.disclosure import render_candidate_view

    out = render_candidate_view({"qwen4": ()})
    assert "  qwen4: (no candidates)" in out


def test_candidate_view_rejects_non_state_health():
    # Input handling matches the module's menu validation: key material
    # (or anything else) in the health field is refused, never rendered.
    from reallms_gateway.gateway.disclosure import render_candidate_view

    bad = {
        "qwen4": (
            CandidateSummary(
                source="llama-main", provenance="declared", priority=0, health=SECRET
            ),
        )
    }
    with pytest.raises(ValueError):
        render_candidate_view(bad)


def test_candidate_view_never_contains_secret_material():
    from reallms_gateway.gateway.disclosure import render_candidate_view

    out = render_candidate_view(_view())
    assert SECRET not in out
    assert "sk-live" not in out


# -- availability lines -------------------------------------------------------


def test_state_transition_line():
    line = render_availability_change(
        AvailabilityEvent(
            target="llama-main",
            kind="state_transition",
            old_state="alive",
            new_state="dead",
            reason="connect timeout after 5.0s",
            consequence="qwen4 now served by merge-b",
        )
    )
    assert line is not None
    assert "llama-main" in line
    assert "alive -> dead" in line
    assert "connect timeout after 5.0s" in line
    assert "qwen4 now served by merge-b" in line


def test_registered_line():
    line = render_availability_change(
        AvailabilityEvent(
            target="merge-b",
            kind="registered",
            old_state=None,
            new_state="registered",
            consequence="qwen4 now served by merge-b",
        )
    )
    assert line is not None
    assert "merge-b" in line and "registered" in line


def test_removed_line():
    line = render_availability_change(
        AvailabilityEvent(
            target="merge-b",
            kind="removed",
            old_state="alive",
            new_state="removed",
            reason="operator removed destination",
        )
    )
    assert line is not None
    assert "merge-b" in line and "removed" in line


def test_model_set_change_line():
    line = render_availability_change(
        AvailabilityEvent(
            target="llama-main",
            kind="model_set_change",
            old_state="qwen4-35b",
            new_state="qwen4-35b, qwen4-30b",
            reason="probe refetch",
        )
    )
    assert line is not None
    assert "llama-main" in line
    assert "qwen4-35b, qwen4-30b" in line


def test_no_line_without_actual_change():
    # Anti-spam: the renderer itself refuses to emit a line when nothing
    # actually changed, even if an event object says so.
    same = AvailabilityEvent(
        target="llama-main",
        kind="state_transition",
        old_state="alive",
        new_state="alive",
        reason="probe answered",
    )
    assert render_availability_change(same) is None
    same_set = AvailabilityEvent(
        target="llama-main",
        kind="model_set_change",
        old_state="qwen4-35b",
        new_state="qwen4-35b",
        reason="probe refetch",
    )
    assert render_availability_change(same_set) is None


def test_unknown_event_kind_rejected():
    with pytest.raises(ValueError):
        render_availability_change(
            AvailabilityEvent(
                target="llama-main", kind="heartbeat", old_state=None, new_state="alive"
            )
        )


def test_event_without_reason_or_consequence_renders():
    line = render_availability_change(
        AvailabilityEvent(
            target="llama-main",
            kind="state_transition",
            old_state="unknown",
            new_state="alive",
        )
    )
    assert line is not None
    assert "llama-main" in line and "alive" in line
    assert "reason" not in line
    assert "view" not in line


def test_availability_line_is_deterministic():
    event = AvailabilityEvent(
        target="llama-main",
        kind="state_transition",
        old_state="alive",
        new_state="dead",
        reason="connect timeout after 5.0s",
    )
    assert render_availability_change(event) == render_availability_change(event)


def test_availability_line_never_contains_secret_material():
    line = render_availability_change(
        AvailabilityEvent(
            target="llama-main",
            kind="state_transition",
            old_state="alive",
            new_state="dead",
            consequence="qwen4 now served by merge-b",
        )
    )
    assert line is not None
    assert SECRET not in line
    assert "sk-live" not in line


def test_availability_line_is_one_line():
    # One line per event - composed text must never break it.
    line = render_availability_change(
        AvailabilityEvent(
            target="llama-main",
            kind="state_transition",
            old_state="alive",
            new_state="dead",
            reason="connect timeout\nafter 5.0s",
            consequence="qwen4 now served\nby merge-b",
        )
    )
    assert line is not None
    assert "\n" not in line
