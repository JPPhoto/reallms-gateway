from reallms_gateway.gateway.disclosure import (
    CandidateSummary,
    DisclosureInputs,
    render_startup_policy,
)


def test_startup_disclosure_full_output_golden():
    inputs = DisclosureInputs(
        model_groups={"qwen4": "qwen4*"},
        candidates_by_model={
            "qwen4": (
                CandidateSummary(source="d1", provenance="declared", priority=0),
                CandidateSummary(source="d2", provenance="declared", priority=None),
            ),
        },
        probe_timeout_seconds=5.0,
        heartbeat_interval_seconds=300.0,
        stale_after_seconds=60.0,
        degradation_policy="hide",
        global_key_configured=False,
        override_models=(),
        selection_policy="precedence",
        selection_policy_overrides={},
        host_check=True,
    )

    assert render_startup_policy(inputs) == (
        "gateway startup policy\n"
        "presented model groups (declaration order):\n"
        "  qwen4 = qwen4*\n"
        "candidates per presented model "
        "(effective precedence order):\n"
        "  qwen4:\n"
        "    1. d1 | provenance=declared | priority=0 | "
        "health: unknown (not yet probed)\n"
        "    2. d2 | provenance=declared | priority=none | "
        "health: unknown (not yet probed)\n"
        "probe config: timeout=5.0s heartbeat=300.0s "
        "stale-after=60.0s\n"
        "degradation policy: hide\n"
        "selection policy: precedence | per-model overrides: none\n"
        "credential surface: global key: absent | "
        "per-model overrides: none"
    )
