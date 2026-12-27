from __future__ import annotations

import re

import pytest

from reallms_gateway.gateway.mapping import map_model
from reallms_gateway.gateway.registry import (
    HEALTH_ALIVE,
    HEALTH_DEAD,
    HEALTH_UNKNOWN,
    CandidateHealth,
    Destination,
    DestinationRegistry,
    RegistryError,
    all_candidates_failed_body,
    failover_eligible,
    ingested_origin,
    is_demoted,
    normalize_base_url,
)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("http://a", "http://a"),
        ("HTTP://HOST.INVALID:80/", "http://host.invalid"),
        ("https://host.invalid:443/", "https://host.invalid"),
        ("https://host.invalid:65535/", "https://host.invalid:65535"),
        ("http://[::1]:8082/", "http://[::1]:8082"),
    ],
)
def test_normalize_base_url_returns_fixed_origin(value, expected):
    assert normalize_base_url(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        "http://host.invalid:65536",
        "http://host.invalid/v1",
        "http://user:secret@host.invalid",
        "http://host.invalid?version=1",
    ],
)
def test_normalize_base_url_rejects_non_origins(value):
    with pytest.raises(RegistryError):
        normalize_base_url(value)


def test_ingested_origin_discards_path_but_keeps_non_default_port():
    assert ingested_origin("https://HOST.INVALID:8443/v1/chat") == (
        "https://host.invalid:8443"
    )


def test_destination_constructor_normalizes_and_applies_defaults():
    destination = Destination(id="main", base_url="HTTP://HOST.INVALID:80/")
    assert destination.id == "main"
    assert destination.base_url == "http://host.invalid"
    assert destination.priority is None
    assert destination.api_key_file is None
    assert destination.models == ()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"id": "", "base_url": "http://host.invalid"},
        {"id": "main", "base_url": "http://host.invalid", "priority": -1},
        {"id": "main", "base_url": "http://host.invalid", "priority": True},
        {"id": "main", "base_url": "http://host.invalid", "priority": 1.5},
        {"id": "main", "base_url": "http://host.invalid", "models": ("<empty>", "")},
    ],
)
def test_destination_constructor_rejects_invalid_fields(kwargs):
    with pytest.raises(RegistryError):
        Destination(**kwargs)


def test_map_model_handles_glob_regex_order_and_passthrough():
    assert map_model("Qwen4-35B-A3B", {"qwen": "qwen4*"}) == "qwen"
    assert map_model("qwen4-extra", {"qwen": "qwen4*"}) == "qwen"
    assert map_model("pre-qwen4", {"qwen": "qwen4*"}) == "pre-qwen4"
    assert map_model("qwen", {"qwen": "qwen4*"}) == "qwen"
    assert (
        map_model("Qwen4-35B-A3B", {"first": "regex:35b", "second": "qwen4*"})
        == "first"
    )
    assert map_model("mystery", {}) == "mystery"


def test_map_model_regex_patterns_are_used_as_given():
    assert map_model("prefix-llama-3", {"llama": "regex:^llama"}) == "prefix-llama-3"
    assert map_model("prefix-llama-3", {"llama": "regex:llama"}) == "llama"
    with pytest.raises(re.error):
        map_model("anything", {"broken": "regex:("})


def test_empty_registry_and_rejected_unknown_identity():
    registry = DestinationRegistry()
    assert registry.destinations == ()
    assert registry.candidates() == []
    assert registry.select_candidates("model", {}) == []
    assert registry.health("http://unknown.invalid") == CandidateHealth()
    assert is_demoted(registry, "http://unknown.invalid") is False
    with pytest.raises(RegistryError):
        registry.update_models("http://unknown.invalid", {"model": {}})
    with pytest.raises(RegistryError):
        registry.set_health(
            "http://unknown.invalid", CandidateHealth(state=HEALTH_DEAD)
        )


def test_selection_prioritizes_candidates_then_demotes_dead_but_keeps_them():
    registry = DestinationRegistry(
        [
            Destination(
                id="first",
                base_url="http://first.invalid:1",
                priority=0,
                models=("Qwen4-A",),
            ),
            Destination(
                id="second",
                base_url="http://second.invalid:2",
                priority=1,
                models=("Qwen4-B",),
            ),
            Destination(
                id="later", base_url="http://later.invalid:3", models=("Qwen4-C",)
            ),
        ]
    )
    groups = {"qwen4": "qwen4*"}

    initial = registry.select_candidates("qwen4", groups)
    assert [candidate.source for candidate in initial] == ["first", "second", "later"]
    assert registry.health("http://first.invalid:1").state == HEALTH_UNKNOWN
    assert is_demoted(registry, "http://first.invalid:1") is False

    registry.set_health(
        "http://first.invalid:1", CandidateHealth(state=HEALTH_DEAD, last_attempt=2.0)
    )
    assert registry.health("http://first.invalid:1") == CandidateHealth(
        state=HEALTH_DEAD, last_attempt=2.0
    )
    assert is_demoted(registry, "http://first.invalid:1") is True
    demoted = registry.select_candidates("qwen4", groups)
    assert [candidate.source for candidate in demoted] == ["second", "later", "first"]

    registry.set_health("http://first.invalid:1", CandidateHealth(state=HEALTH_ALIVE))
    restored = registry.select_candidates("qwen4", groups)
    assert [candidate.source for candidate in restored] == ["first", "second", "later"]


def test_register_appends_destinations_and_rejects_duplicate_id():
    first = Destination(id="same", base_url="http://first.invalid")
    registry = DestinationRegistry([first])
    registry.register(Destination(id="next", base_url="http://next.invalid"))
    assert [destination.id for destination in registry.destinations] == ["same", "next"]
    with pytest.raises(RegistryError):
        registry.register(Destination(id="same", base_url="http://other.invalid"))


def test_failover_and_all_candidates_failed_response():
    assert failover_eligible(RuntimeError("ordinary failure")) is False
    assert failover_eligible(RegistryError("invalid destination")) is False
    assert all_candidates_failed_body() == {
        "error": {
            "message": "no destination available: all candidates failed to connect",
            "type": "server_error",
            "code": "all_candidates_unreachable",
        }
    }
