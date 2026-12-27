from reallms_gateway.gateway.disclosure import (
    CandidateSummary,
    render_candidate_view,
)


def test_sink_logs_candidate_view_with_live_health():
    output = render_candidate_view(
        {
            "qwen4": (
                CandidateSummary(
                    source="d1",
                    provenance="declared",
                    priority=None,
                    health="dead",
                ),
            ),
        }
    )

    assert "    1. d1 | provenance=declared | priority=none | health: dead" in output
    assert "://" not in output


def test_sink_candidate_view_lists_passthrough_ids():
    output = render_candidate_view(
        {
            "qwen4": (
                CandidateSummary(source="d1", provenance="declared", priority=None),
            ),
            "other-model": (
                CandidateSummary(source="d1", provenance="declared", priority=None),
            ),
        }
    )

    assert "  qwen4:" in output
    assert "  other-model:" in output
