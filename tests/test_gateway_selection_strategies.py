"""Strategy-menu tests: selection strategies + config knobs.

Machinery for the policy seam: ``build_selection_policy`` constructs the
MVP menu (``precedence`` = the default pass-through, ``largest-context``,
``round-robin``); an unknown name fails AT CONSTRUCTION (ConfigError),
never at request time. Config knobs: ``[gateway] selection_policy`` plus
``[gateway.selection_policy_overrides]`` (per-presented-model,
``model_keys`` shape).
Deterministic: no sleeps, no clocks.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from reallms_gateway.config import ConfigError, load_config
from reallms_gateway.gateway.policy import (
    SELECTION_POLICIES,
    apply_policy,
    build_selection_policy,
    default_policy,
)
from reallms_gateway.gateway.registry import Candidate, Destination

BASE = """
[gateway]
"""


def _candidate(name: str) -> Candidate:
    return Candidate(
        base_url=f"http://{name}.invalid",
        request_url=f"http://{name}.invalid/v1",
        models={},
        source=name,
        destination=Destination(id=name, base_url=f"http://{name}.invalid"),
    )


def _load(tmp_path: Path, gateway_text: str):
    path = tmp_path / "config.toml"
    path.write_text(BASE + gateway_text)
    return load_config(path)


# -- factory: menu + unknown-name fail-fast --------------------------------------


def test_mvp_menu_is_pinned():
    assert set(SELECTION_POLICIES) == {"precedence", "largest-context", "round-robin"}
    for name in SELECTION_POLICIES:
        assert callable(build_selection_policy(name))


def test_unknown_policy_name_raises_config_error_at_construction():
    # Telemetry-gated menu items must NOT be accepted yet.
    for name in ("fastest-response", "most-concurrency", "bogus"):
        with pytest.raises(ConfigError):
            build_selection_policy(name)


def test_precedence_is_the_default_pass_through():
    assert build_selection_policy("precedence") is default_policy
    a, b, c = _candidate("a"), _candidate("b"), _candidate("c")
    candidates = [a, b, c]
    result = apply_policy(build_selection_policy("precedence"), "m", candidates, {})
    assert result == candidates  # declared order verbatim


# -- largest-context: telemetry sort + degradation rule ----------------------------


def test_largest_context_sorts_descending_ties_by_declared_order():
    a, b, c = _candidate("a"), _candidate("b"), _candidate("c")
    caps = {
        a.base_url: {"context": 4096},
        b.base_url: {"context": 8192},
        c.base_url: {"context": 4096},
    }
    policy = build_selection_policy("largest-context")
    assert apply_policy(policy, "m", [a, b, c], caps) == [b, a, c]
    # pure strategy: same input + same state -> same output
    assert apply_policy(policy, "m", [a, b, c], caps) == [b, a, c]


def test_largest_context_hintless_sort_last_in_declared_order():
    a, b, c, d = (_candidate(n) for n in "abcd")
    caps = {
        b.base_url: {"context": 8192},
        c.base_url: {"thinking": True},
    }  # no context key
    result = apply_policy(
        build_selection_policy("largest-context"), "m", [a, b, c, d], caps
    )
    assert result == [b, a, c, d]  # b biggest; a/c/d hint-less in declared order


def test_largest_context_all_hintless_is_precedence():
    a, b, c = _candidate("a"), _candidate("b"), _candidate("c")
    caps = {
        a.base_url: {"context": "8192"},  # non-numeric: hint-less
        b.base_url: {"context": None},
        c.base_url: {"context": True},
    }  # bool is not a hint
    policy = build_selection_policy("largest-context")
    assert apply_policy(policy, "m", [a, b, c], caps) == [a, b, c]
    assert apply_policy(policy, "m", [a, b, c], {}) == [a, b, c]


# -- round-robin: stateful rotation over the full selection-ordered set ---------------


def test_round_robin_rotates_across_successive_calls():
    a, b, c = _candidate("a"), _candidate("b"), _candidate("c")
    policy = build_selection_policy("round-robin")
    candidates = [a, b, c]
    assert apply_policy(policy, "m", candidates, {}) == [a, b, c]
    assert apply_policy(policy, "m", candidates, {}) == [b, c, a]
    assert apply_policy(policy, "m", candidates, {}) == [c, a, b]
    assert apply_policy(policy, "m", candidates, {}) == [a, b, c]


def test_round_robin_state_is_per_instance():
    # Same input + same state -> same output: two fresh instances, first
    # call each, identical result (state lives in the instance).
    a, b = _candidate("a"), _candidate("b")
    first = build_selection_policy("round-robin")
    second = build_selection_policy("round-robin")
    assert apply_policy(first, "m", [a, b], {}) == apply_policy(second, "m", [a, b], {})


def test_round_robin_covers_full_set_never_subsets():
    # Seam finding: select_candidates does NOT expose per-candidate
    # health at the seam (health lives in the registry), so rotation
    # runs over the FULL selection-ordered set. All-demoted -> full-set
    # rotation IS the fallback: attempt anyway.
    a, b, c = _candidate("a"), _candidate("b"), _candidate("c")
    policy = build_selection_policy("round-robin")
    firsts = []
    for _ in range(3):
        result = apply_policy(policy, "m", [a, b, c], {})
        assert {id(r) for r in result} == {id(a), id(b), id(c)}
        firsts.append(result[0])
    assert firsts == [a, b, c]  # every candidate leads exactly once


# -- invariants across the whole menu -------------------------------------------------


def test_empty_input_stays_empty_for_every_strategy():
    for name in SELECTION_POLICIES:
        policy = build_selection_policy(name)
        assert apply_policy(policy, "m", [], {}) == []


def test_strategies_only_reorder_never_invent():
    a, b, c = _candidate("a"), _candidate("b"), _candidate("c")
    caps = {a.base_url: {"context": 2048}}
    for name in ("largest-context", "round-robin"):
        policy = build_selection_policy(name)
        result = apply_policy(policy, "m", [a, b, c], caps)
        assert {id(r) for r in result} == {id(a), id(b), id(c)}


# -- config knobs --------------------------------------------------------------------


def test_selection_policy_defaults(tmp_path):
    config = _load(tmp_path, "")
    assert config.gateway_selection_policy == "precedence"
    assert config.gateway_selection_policy_overrides == {}


def test_selection_policy_knob_parses(tmp_path):
    config = _load(tmp_path, '\nselection_policy = "largest-context"\n')
    assert config.gateway_selection_policy == "largest-context"


def test_invalid_selection_policy_fails_validation(tmp_path):
    with pytest.raises(ConfigError, match="must be one of"):
        _load(tmp_path, '\nselection_policy = "fastest"\n')


def test_per_group_override_parses(tmp_path):
    text = (
        '\nselection_policy = "round-robin"\n\n'
        "[gateway.selection_policy_overrides]\n"
        'qwen4 = "largest-context"\n'
    )
    config = _load(tmp_path, text)
    assert config.gateway_selection_policy == "round-robin"
    assert config.gateway_selection_policy_overrides == {"qwen4": "largest-context"}


def test_invalid_override_value_fails_validation(tmp_path):
    text = '\n[gateway.selection_policy_overrides]\nqwen4 = "bogus"\n'
    with pytest.raises(ConfigError, match="must be one of"):
        _load(tmp_path, text)
