from reallms_gateway.gateway.probe import capability_metadata, promote_served
from reallms_gateway.gateway.registry import (
    HEALTH_ALIVE,
    HEALTH_DEAD,
    CandidateHealth,
    Destination,
    DestinationRegistry,
)


def test_capability_metadata_handles_empty_sets_and_combines_hints():
    assert capability_metadata([]) == {"context": None, "thinking": None}
    assert capability_metadata([{}]) == {"context": None, "thinking": None}
    assert capability_metadata(
        [
            {"small": {"context": 4096, "reasoning": False}},
            {"large": {"context": 32768, "reasoning": True}},
        ]
    ) == {"context": 4096, "thinking": True}
    assert capability_metadata([{"smallest": {"context": 0, "reasoning": False}}]) == {
        "context": 0,
        "thinking": False,
    }


def test_promote_served_marks_dead_and_unknown_candidates_alive():
    registry = DestinationRegistry(
        [
            Destination(
                id="preferred", base_url="http://preferred.invalid:1", priority=0
            ),
            Destination(
                id="fallback", base_url="http://fallback.invalid:2", priority=1
            ),
        ]
    )
    registry.update_models("http://preferred.invalid:1", {"m": {}})
    registry.update_models("http://fallback.invalid:2", {"m": {}})
    preferred, fallback = registry.select_candidates("m", {})
    registry.set_health(
        "http://preferred.invalid:1",
        CandidateHealth(state=HEALTH_DEAD),
    )

    result = promote_served(registry, preferred, clock=lambda: 123.0)
    assert result is None
    assert registry.health("http://preferred.invalid:1").state == HEALTH_ALIVE

    promote_served(registry, fallback, clock=lambda: 456.0)
    assert registry.health("http://fallback.invalid:2").state == HEALTH_ALIVE
