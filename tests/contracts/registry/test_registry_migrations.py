from __future__ import annotations

from reallms_gateway.gateway.registry import Destination, DestinationRegistry


def test_select_candidate_models_is_defensive_copy():
    destination = "http://destination.invalid:8082"
    registry = DestinationRegistry([Destination(id="d1", base_url=destination)])
    registry.update_models(destination, {"Qwen4-A": {"context": 8192}})
    candidates = registry.select_candidates("qwen4", {"qwen4": "qwen4*"})
    assert len(candidates) == 1

    candidates[0].models["injected"] = {}
    del candidates[0].models["Qwen4-A"]
    candidates[0].models["Qwen4-A"] = {"context": 1}
    fresh = registry.select_candidates("qwen4", {"qwen4": "qwen4*"})
    assert fresh[0].models == {"Qwen4-A": {"context": 8192}}


def test_update_models_does_not_leak_into_built_candidates():
    destination = "http://destination.invalid:8082"
    registry = DestinationRegistry([Destination(id="d1", base_url=destination)])
    registry.update_models(destination, {"Qwen4-A": {"context": 8192}})
    built = registry.select_candidates("qwen4", {"qwen4": "qwen4*"})

    registry.update_models(
        destination,
        {"Qwen4-A": {"context": 1024}, "Qwen4-B": {}},
    )
    assert built[0].models == {"Qwen4-A": {"context": 8192}}
    fresh = registry.select_candidates("qwen4", {"qwen4": "qwen4*"})
    assert fresh[0].models == {"Qwen4-A": {"context": 1024}, "Qwen4-B": {}}

    fresh[0].models["Qwen4-A"]["context"] = 999
    again = registry.select_candidates("qwen4", {"qwen4": "qwen4*"})
    assert again[0].models["Qwen4-A"]["context"] == 1024


def test_probe_enumeration_keeps_live_alias():
    destination = "http://destination.invalid:8082"
    registry = DestinationRegistry([Destination(id="d1", base_url=destination)])
    registry.update_models(destination, {"Qwen4-A": {"context": 8192}})
    live = registry.candidates()

    registry.update_models(destination, {"Qwen4-B": {}})
    assert "Qwen4-B" in live[0].models
