"""Policy seam tests: the decision function + invariants.

``apply_policy`` runs an operator policy then enforces the invariants:
(a) never empty while the input is non-empty (real requests are
always honored - an empty policy result falls back to the
selection-ordered input), (b) never invent candidates (identity
check; unknown/invented objects are dropped), (c) deterministic (pure:
same inputs -> same outputs). ``default_policy`` passes the
selection-ordered input through verbatim. Capabilities are opaque per-model hints passed to the policy
unmodified.
"""

from __future__ import annotations

from reallms_gateway.gateway.policy import RoutingPolicy, apply_policy, default_policy
from reallms_gateway.gateway.registry import Candidate, Destination


def _candidate(name: str) -> Candidate:
    return Candidate(
        base_url=f"http://{name}.invalid",
        request_url=f"http://{name}.invalid/v1",
        models={},
        source=name,
        destination=Destination(id=name, base_url=f"http://{name}.invalid"),
    )


# -- default policy: declared order preserved verbatim ----------------------------


def test_default_policy_preserves_order_verbatim():
    a, b, c = _candidate("a"), _candidate("b"), _candidate("c")
    candidates = [a, b, c]
    assert default_policy("m", candidates, {}) == [a, b, c]
    assert [
        x is y for x, y in zip(default_policy("m", candidates, {}), candidates)
    ] == [True, True, True]


def test_apply_default_policy_keeps_declared_order():
    a, b, c = _candidate("a"), _candidate("b"), _candidate("c")
    candidates = [a, b, c]
    result = apply_policy(default_policy, "m", candidates, {})
    assert result == [a, b, c]


# -- custom policy: reorder / subset (allowed) ----------------------------------


def test_custom_policy_reorders():
    a, b, c = _candidate("a"), _candidate("b"), _candidate("c")
    candidates = [a, b, c]

    def reversed_order(model, cands, capabilities):
        return list(reversed(cands))

    assert apply_policy(reversed_order, "m", candidates, {}) == [c, b, a]


def test_custom_policy_subset_allowed():
    a, b, c = _candidate("a"), _candidate("b"), _candidate("c")
    candidates = [a, b, c]

    def prefer_b(model, cands, capabilities):
        return [b]

    assert apply_policy(prefer_b, "m", candidates, {}) == [b]


# -- invariant (a): never empty while input non-empty -----------------------------


def test_empty_policy_result_falls_back_to_declared_order():
    a, b = _candidate("a"), _candidate("b")
    candidates = [a, b]

    def empty(model, cands, capabilities):
        return []

    result = apply_policy(empty, "m", candidates, {})
    assert result  # never empty: real requests always honored
    assert result == [a, b]  # fallback = selection-ordered input, verbatim


def test_all_invented_result_falls_back_to_declared_order():
    a, b = _candidate("a"), _candidate("b")
    candidates = [a, b]

    def invent(model, cands, capabilities):
        return [_candidate("x")]  # not among the input candidates

    result = apply_policy(invent, "m", candidates, {})
    assert result == [a, b]  # dropping emptied it -> rule (a) applies


# -- invariant (b): never invent candidates --------------------------------------


def test_invented_candidates_dropped():
    a, b = _candidate("a"), _candidate("b")
    fake = _candidate("fake")
    candidates = [a, b]

    def with_fake(model, cands, capabilities):
        return [fake, a, b]

    assert apply_policy(with_fake, "m", candidates, {}) == [a, b]


def test_identity_not_equality():
    # An equal-but-distinct Candidate object is STILL invented: the
    # invariant is an identity (``is``) check, not a value check.
    a = _candidate("a")
    lookalike = _candidate("a")  # same values, different object
    candidates = [a]

    def with_lookalike(model, cands, capabilities):
        return [lookalike]

    assert apply_policy(with_lookalike, "m", candidates, {}) == [a]


# -- empty input stays empty (no fallback needed) --------------------------------


def test_empty_input_stays_empty():
    assert apply_policy(default_policy, "m", [], {}) == []

    def empty(model, cands, capabilities):
        return []

    assert apply_policy(empty, "m", [], {}) == []

    def invent(model, cands, capabilities):
        return [_candidate("x")]

    assert apply_policy(invent, "m", [], {}) == []


# -- invariant (c): determinism ---------------------------------------------------


def test_determinism_repeated_and_equal_inputs():
    candidates = [_candidate("a"), _candidate("b"), _candidate("c")]
    caps = {"m": {"context": 4096}}

    def reversed_order(model, cands, capabilities):
        return list(reversed(cands))

    assert apply_policy(reversed_order, "m", candidates, caps) == apply_policy(
        reversed_order, "m", candidates, caps
    )
    assert apply_policy(default_policy, "m", candidates, caps) == apply_policy(
        default_policy, "m", candidates, caps
    )


# -- capabilities passed through opaquely -----------------------------------------


def test_capabilities_passed_through_opaquely():
    caps = {"m": {"context": 8192, "reasoning": True}}
    seen = {}

    def recording(model, cands, capabilities):
        seen["model"] = model
        seen["candidates"] = cands
        seen["capabilities"] = capabilities
        return list(cands)

    candidates = [_candidate("a")]
    apply_policy(recording, "m", candidates, caps)
    assert seen["model"] == "m"
    assert seen["candidates"] == candidates
    assert seen["capabilities"] is caps  # unmodified, same object


# -- public surface: importable, annotated -----------------------------------------


def test_routing_policy_importable_and_annotations_present():
    assert RoutingPolicy is not None
    assert set(apply_policy.__annotations__) == {
        "policy",
        "presented_model",
        "candidates",
        "capabilities",
        "return",
    }
    assert set(default_policy.__annotations__) == {
        "presented_model",
        "candidates",
        "capabilities",
        "return",
    }
