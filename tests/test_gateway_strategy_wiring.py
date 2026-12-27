"""Strategy wiring tests: strategy machinery + health-at-seam +
startup disclosure.

Covers (deterministic: injected fakes only, no sleeps/clocks):

- Health at the seam: the registry's health-demotion predicate is
  the SINGLE SOURCE OF TRUTH (exported, reused - never reimplemented);
  round-robin supplied demoted identities rotates WITHIN the
  non-demoted subset and retains the demoted candidates as a tail
  (tried only on connection-level failures); all-demoted -> full-set
  rotation (the fallback); demoted=None / empty -> full-set rotation
  (the default behavior); largest-context is unaffected by the health
  input.
- Assembly: ``_selection_policies`` builds ONE round-robin instance per
  presented-model name (state isolation: two groups rotate
  independently); precedence/largest-context are stateless (shared);
  an override REPLACES the global default for its presented name.
- Chat path: effective policy = overrides.get(presented, global);
  the demoted set travels through the seam when non-empty.
- Startup disclosure: the startup output shows the effective selection
  policy (global + per-name overrides, strategy NAMES only - no URLs,
  no key material); callers that supply no selection policy render
  exactly as before (additive field).

Fakes only - never a real backend.
"""

from __future__ import annotations

import httpx
from test_gateway_mapping import MINIMAL
from test_gateway_mapping import write_config as write_base_config
from test_gateway_selection_strategies import _candidate
from test_gateway_wiring import (
    _chat,
    _client,
    _counting_handler,
    _ok,
    _paired_registry,
    _post_default_chat,
)

from reallms_gateway.__main__ import _selection_policies
from reallms_gateway.config import load_config
from reallms_gateway.gateway.policy import (
    apply_policy,
    build_selection_policy,
    default_policy,
)
from reallms_gateway.gateway.registry import (
    HEALTH_DEAD,
    CandidateHealth,
    Destination,
    DestinationRegistry,
    is_demoted,
)
from reallms_gateway.gateway.upstream import create_gateway_app

# -- registry: the demotion predicate IS the health-demotion rule -------------------


def test_is_demoted_predicate_matches_select_candidates_demotion():
    # d2 declares priority 0, d1 priority 1: base (precedence) order is
    # [d2, d1]. Marking d2 probed-down must demote it BELOW d1 (health
    # demotion), and the exported predicate must agree with that order - the
    # predicate is the single source of truth, not a reimplementation.
    registry = DestinationRegistry(
        [
            Destination(id="d1", base_url="http://d1.invalid:1", priority=1),
            Destination(id="d2", base_url="http://d2.invalid:2", priority=0),
        ]
    )
    registry.update_models("http://d1.invalid:1", {"Qwen4-A": {}})
    registry.update_models("http://d2.invalid:2", {"Qwen4-B": {}})
    groups = {"qwen4": "qwen4*"}
    assert [c.base_url for c in registry.select_candidates("qwen4", groups)] == [
        "http://d2.invalid:2",
        "http://d1.invalid:1",
    ]  # priority order
    registry.set_health("http://d2.invalid:2", CandidateHealth(state=HEALTH_DEAD))
    assert [c.base_url for c in registry.select_candidates("qwen4", groups)] == [
        "http://d1.invalid:1",
        "http://d2.invalid:2",
    ]  # demoted below
    assert is_demoted(registry, "http://d2.invalid:2") is True
    assert is_demoted(registry, "http://d1.invalid:1") is False
    # neutral standing: an identity never probed is NOT demoted
    assert is_demoted(registry, "http://never-probed.invalid") is False


# -- policy level: round-robin + the demoted input -------------------------------


def test_round_robin_rotates_within_non_demoted_subset_with_demoted_tail():
    a, b, c = _candidate("a"), _candidate("b"), _candidate("c")
    policy = build_selection_policy("round-robin")
    demoted = frozenset({b.base_url})
    r1 = apply_policy(policy, "m", [a, b, c], {}, demoted)
    r2 = apply_policy(policy, "m", [a, b, c], {}, demoted)
    assert r1 == [a, c, b]  # rotation within the non-demoted subset ...
    assert r2 == [c, a, b]  # ... advancing within it; the demoted tail last
    # the demoted candidate never leads while a healthy one exists
    assert r1[0] is not b
    assert r2[0] is not b
    # ... but it is RETAINED as the failover tail: the adapter tries it
    # only on connection-level failures (HTTP statuses stay terminal)
    assert r1[-1] is b
    assert r2[-1] is b


def test_round_robin_all_demoted_falls_back_to_full_set_rotation():
    # Pin: all-demoted -> fallback (attempt anyway):
    # full-set rotation, never an empty result.
    a, b = _candidate("a"), _candidate("b")
    policy = build_selection_policy("round-robin")
    demoted = frozenset({a.base_url, b.base_url})
    r1 = apply_policy(policy, "m", [a, b], {}, demoted)
    r2 = apply_policy(policy, "m", [a, b], {}, demoted)
    assert r1 == [a, b]
    assert r2 == [b, a]


def test_round_robin_without_demoted_input_preserves_full_set_rotation():
    # demoted=None (the default): default behavior unchanged - rotation
    # over the FULL selection-ordered set.
    a, b, c = _candidate("a"), _candidate("b"), _candidate("c")
    policy = build_selection_policy("round-robin")
    assert apply_policy(policy, "m", [a, b, c], {}, None) == [a, b, c]
    assert apply_policy(policy, "m", [a, b, c], {}, None) == [b, c, a]


def test_round_robin_empty_demoted_set_rotates_full_set():
    # Supplied-but-empty: nothing is demoted -> full-set rotation.
    a, b = _candidate("a"), _candidate("b")
    policy = build_selection_policy("round-robin")
    assert apply_policy(policy, "m", [a, b], {}, frozenset()) == [a, b]
    assert apply_policy(policy, "m", [a, b], {}, frozenset()) == [b, a]


def test_largest_context_unaffected_by_demoted_input():
    a, b, c = _candidate("a"), _candidate("b"), _candidate("c")
    caps = {a.base_url: {"context": 4096}, b.base_url: {"context": 8192}}
    caps[c.base_url] = {}  # hint-less: sorts last in declared order
    policy = build_selection_policy("largest-context")
    without = apply_policy(policy, "m", [a, b, c], caps)
    with_demoted = apply_policy(
        policy, "m", [a, b, c], caps, frozenset({a.base_url, c.base_url})
    )
    assert without == [b, a, c]
    assert with_demoted == without  # health input changes nothing


# -- full request: the demoted tail is failover, not exclusion ----------------


def _tail_failover_registry():
    """Tail-failover fixture: two destinations serve the SAME presented
    ID; d2 carries an earlier failed probe (DEAD health) but can still
    serve - health is ADVISORY, real requests are always honored."""
    registry = DestinationRegistry(
        [
            Destination(id="d1", base_url="http://d1.invalid:1", priority=0),
            Destination(id="d2", base_url="http://d2.invalid:2", priority=1),
        ]
    )
    registry.update_models("http://d1.invalid:1", {"Qwen4-A": {}})
    registry.update_models("http://d2.invalid:2", {"Qwen4-A": {}})
    registry.set_health(
        "http://d2.invalid:2", CandidateHealth(state=HEALTH_DEAD, last_attempt=1.0)
    )
    return registry


def _tail_failover_handler(success: httpx.Response):
    """Transport for the tail-failover fixture: d1 refuses at connect
    level (the only failover trigger); d2 answers with ``success``.
    Returns (handler, contacted-hosts)."""
    contacted: list = []

    def handler(request):
        contacted.append(request.url.host)
        if request.url.host == "d1.invalid":
            raise httpx.ConnectError("connection refused", request=request)
        return success

    return handler, contacted


def _tail_failover_app(registry, handler, *, round_robin: bool = False):
    """One-group (qwen4) app over the tail-failover fixture: the
    round-robin policy when ``round_robin``, the precedence
    pass-through (no selection policy) otherwise."""
    policy = build_selection_policy("round-robin") if round_robin else None
    return create_gateway_app(
        registry,
        {"qwen4": "qwen4*"},
        transport=httpx.MockTransport(handler),
        selection_policy=policy,
    )


async def test_precedence_tries_the_demoted_destination_control():
    # Control for the round-robin tail behavior: under `precedence` (no
    # health subsetting) both destinations are tried and the request is
    # served - the defect was round-robin EXCLUDING the demoted
    # candidate, not the failover machinery.
    registry = _tail_failover_registry()
    handler, contacted = _counting_handler(refuse_host="d1.invalid")
    app = _tail_failover_app(registry, handler)
    async with _client(app) as client:
        r = await client.post("/v1/chat/completions", json=_chat("qwen4"))
    assert r.status_code == 200
    assert contacted == ["d1.invalid", "d2.invalid"]


async def test_round_robin_tail_fails_over_on_connect_failure():
    # Complete request over the tail-failover fixture: identical IDs;
    # d1 fails at connect level; d2 - demoted by an earlier failed
    # probe but able to serve - is RETAINED as the tail and answers.
    # Pre-fix the policy dropped d2 entirely: d1 alone -> 503.
    registry = _tail_failover_registry()
    handler, contacted = _counting_handler(refuse_host="d1.invalid")
    app = _tail_failover_app(registry, handler, round_robin=True)
    async with _client(app) as client:
        r = await client.post("/v1/chat/completions", json=_chat("qwen4"))
    assert r.status_code == 200  # pre-fix: 503 (d1 alone)
    assert contacted == ["d1.invalid", "d2.invalid"]


async def test_round_robin_tail_http_error_is_terminal():
    # The tail is tried on CONNECTION failures only: d2's HTTP 500 is
    # an authoritative answer - relayed verbatim, never retried, never
    # swallowed into a fabricated success. Pre-fix d2 was dropped
    # before the request even started: d1 alone -> 503.
    registry = _tail_failover_registry()
    handler, contacted = _tail_failover_handler(
        httpx.Response(500, json={"error": {"message": "destination said no"}})
    )
    app = _tail_failover_app(registry, handler, round_robin=True)
    async with _client(app) as client:
        r = await client.post("/v1/chat/completions", json=_chat("qwen4"))
    assert r.status_code == 500  # pre-fix: 503 (d1 alone)
    # the destination's text, verbatim (no rewrite, no retry)
    assert r.json() == {"error": {"message": "destination said no"}}
    assert contacted == ["d1.invalid", "d2.invalid"]  # tried once, not retried


async def test_round_robin_tail_fails_over_in_stream_mode():
    # The same failover in stream mode: the demoted tail serves SSE.
    registry = _tail_failover_registry()
    handler, contacted = _tail_failover_handler(
        httpx.Response(
            200,
            content=b'data: {"model": "Qwen4-A", "choices": []}\n\ndata: [DONE]\n\n',
            headers={"content-type": "text/event-stream"},
        )
    )
    app = _tail_failover_app(registry, handler, round_robin=True)
    async with (
        _client(app) as client,
        client.stream(
            "POST", "/v1/chat/completions", json=_chat("qwen4", stream=True)
        ) as r,
    ):
        assert r.status_code == 200  # pre-fix: 503 (d1 alone)
        async for _chunk in r.aiter_bytes():
            pass
    assert contacted == ["d1.invalid", "d2.invalid"]


# -- assembly: _selection_policies instance construction --------------------------


def test_selection_policies_builds_one_round_robin_per_name(tmp_path):
    # State isolation: two presented groups each get their OWN
    # round-robin instance (group A's rotation never advances group B's
    # state); the global fallback instance is separate too.
    text = (
        MINIMAL
        + """
selection_policy = "round-robin"

[gateway.model_groups]
qwen4 = "qwen4*"
mini = "mini*"
"""
    )
    config = load_config(write_base_config(tmp_path, text))
    global_policy, policies = _selection_policies(config)
    assert set(policies) == {"qwen4", "mini"}
    assert policies["qwen4"] is not policies["mini"]
    assert global_policy is not policies["qwen4"]
    assert global_policy is not policies["mini"]


def test_selection_policies_override_replaces_global_for_its_name(tmp_path):
    text = (
        MINIMAL
        + """
selection_policy = "round-robin"

[gateway.model_groups]
qwen4 = "qwen4*"

[gateway.selection_policy_overrides]
qwen4 = "precedence"
lfm3 = "largest-context"
"""
    )
    config = load_config(write_base_config(tmp_path, text))
    global_policy, policies = _selection_policies(config)
    # the override REPLACES the global default for its presented name
    assert policies["qwen4"] is default_policy
    # an override for a name that is NOT a model group (pass-through
    # presented ID) still gets an instance, built from its override
    assert policies["lfm3"] is build_selection_policy("largest-context")
    # the global instance stays the global strategy (round-robin here)
    assert global_policy is not default_policy


def test_selection_policies_stateless_strategies_are_shared(tmp_path):
    # precedence/largest-context carry no state: the factory returns
    # the same shareable object for every name.
    text = (
        MINIMAL
        + """
selection_policy = "precedence"

[gateway.model_groups]
qwen4 = "qwen4*"
mini = "mini*"

[gateway.selection_policy_overrides]
mini = "largest-context"
"""
    )
    config = load_config(write_base_config(tmp_path, text))
    global_policy, policies = _selection_policies(config)
    assert global_policy is default_policy
    assert policies["qwen4"] is default_policy  # no override -> global
    assert policies["mini"] is build_selection_policy("largest-context")


# -- chat path: effective resolution + demoted set through the seam ---------------


async def test_effective_policy_resolution_in_chat_path(monkeypatch):
    # override beats global for its presented name; a presented name
    # without an override (including a pass-through ID) -> global.
    recorded = []

    def spy(policy, presented, candidates, capabilities):
        recorded.append((presented, policy))
        return list(candidates)

    monkeypatch.setattr("reallms_gateway.gateway.upstream.apply_policy", spy)
    registry = DestinationRegistry(
        [
            Destination(id="d1", base_url="http://d1.invalid:1"),
            Destination(id="d2", base_url="http://d2.invalid:2"),
        ]
    )
    registry.update_models("http://d1.invalid:1", {"Qwen4-A": {}})
    registry.update_models("http://d2.invalid:2", {"Standalone-Z": {}})
    rr = build_selection_policy("round-robin")
    app = create_gateway_app(
        registry,
        {"qwen4": "qwen4*"},
        transport=httpx.MockTransport(_ok),
        selection_policy=rr,
        selection_policy_overrides={"qwen4": default_policy},
    )
    async with _client(app) as client:
        r1 = await client.post("/v1/chat/completions", json=_chat("qwen4"))
        r2 = await client.post("/v1/chat/completions", json=_chat("Standalone-Z"))
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert recorded[0][0] == "qwen4"
    assert recorded[0][1] is default_policy  # override REPLACES global
    assert recorded[1][0] == "Standalone-Z"  # unmapped id passes through
    assert recorded[1][1] is rr  # no override -> global


async def test_chat_path_passes_demoted_set_to_seam(monkeypatch):
    # fresh probed-down evidence reaches the seam as the demoted
    # identity set (identity = base_url), keyed by registry.health.
    recorded = {}

    def spy(policy, presented, candidates, capabilities, demoted=None):
        recorded["demoted"] = demoted
        return list(candidates)

    monkeypatch.setattr("reallms_gateway.gateway.upstream.apply_policy", spy)
    registry, _providers = _paired_registry()
    registry.set_health("http://d2.invalid:2", CandidateHealth(state=HEALTH_DEAD))
    r = await _post_default_chat(registry)
    assert r.status_code == 200  # the request is honored regardless
    assert recorded["demoted"] == frozenset({"http://d2.invalid:2"})


async def test_round_robin_rotates_per_group_independently():
    # qwen4 -> d1/d2, mini -> d3/d4 (declaration order, no priorities);
    # global round-robin with per-group instances. Interleaved requests
    # rotate each group independently: group A's rotation never
    # advances group B's offset.
    registry = DestinationRegistry(
        [
            Destination(id="d1", base_url="http://d1.invalid:1"),
            Destination(id="d2", base_url="http://d2.invalid:2"),
            Destination(id="d3", base_url="http://d3.invalid:3"),
            Destination(id="d4", base_url="http://d4.invalid:4"),
        ]
    )
    registry.update_models("http://d1.invalid:1", {"Qwen4-A": {}})
    registry.update_models("http://d2.invalid:2", {"Qwen4-B": {}})
    registry.update_models("http://d3.invalid:3", {"Mini-X": {}})
    registry.update_models("http://d4.invalid:4", {"Mini-Y": {}})
    groups = {"qwen4": "qwen4*", "mini": "mini*"}
    handler, contacted = _counting_handler()
    app = create_gateway_app(
        registry,
        groups,
        transport=httpx.MockTransport(handler),
        selection_policy=build_selection_policy("round-robin"),
        selection_policy_overrides={
            name: build_selection_policy("round-robin") for name in groups
        },
    )
    async with _client(app) as client:
        for model in ("qwen4", "mini", "qwen4", "mini", "qwen4", "mini"):
            r = await client.post("/v1/chat/completions", json=_chat(model))
            assert r.status_code == 200
    # independent offsets: qwen4 leads d1, d2, d1; mini leads d3, d4, d3.
    # (A shared instance would give d1, d4, d1, d4, d1, d4 instead.)
    assert contacted == [
        "d1.invalid",
        "d3.invalid",
        "d2.invalid",
        "d4.invalid",
        "d1.invalid",
        "d3.invalid",
    ]


async def test_pass_through_ids_share_one_rotation_offset():
    # Companion pin (README gateway.selection_policy row +
    # config.example.toml): a
    # pass-through presented ID - NEITHER a model-group key NOR an
    # override key - resolves to the GLOBAL policy instance, so
    # distinct pass-through IDs SHARE one rotation offset.
    # Group-name isolation is pinned by
    # test_round_robin_rotates_per_group_independently; this pin stops
    # a refactor from silently flipping the sharing behavior either
    # way.
    registry = DestinationRegistry(
        [
            Destination(id="d1", base_url="http://d1.invalid:1"),
            Destination(id="d2", base_url="http://d2.invalid:2"),
            Destination(id="d3", base_url="http://d3.invalid:3"),
        ]
    )
    registry.update_models("http://d1.invalid:1", {"Alpha": {}, "Bravo": {}})
    registry.update_models("http://d2.invalid:2", {"Alpha": {}, "Bravo": {}})
    registry.update_models("http://d3.invalid:3", {"Alpha": {}, "Bravo": {}})
    handler, contacted = _counting_handler()
    app = create_gateway_app(
        registry,
        {"qwen4": "qwen4*"},
        transport=httpx.MockTransport(handler),
        selection_policy=build_selection_policy("round-robin"),
    )
    # no overrides: "Alpha"/"Bravo" match no group and carry no
    # override key -> BOTH resolve to the one global instance.
    async with _client(app) as client:
        for model in ("Alpha", "Bravo", "Alpha", "Bravo"):
            r = await client.post("/v1/chat/completions", json=_chat(model))
            assert r.status_code == 200
    # one shared rotation: d1, d2, d3, d1. Independent per-name
    # instances would give d1, d1, d2, d2 instead.
    assert contacted == ["d1.invalid", "d2.invalid", "d3.invalid", "d1.invalid"]


# -- disclosure: effective selection policy (names only) ----------------------------


async def test_startup_disclosure_shows_selection_policy(monkeypatch, tmp_path, capsys):
    from reallms_gateway import __main__ as entry

    seen: dict = {}
    monkeypatch.setattr(
        "uvicorn.run", lambda app, *, host, port, log_level: seen.update(app=app)
    )
    text = (
        MINIMAL
        + """
selection_policy = "round-robin"

[gateway.model_groups]
qwen4 = "qwen4*"

[gateway.destinations.d1]
base_url = "http://d1.invalid:1"

[gateway.selection_policy_overrides]
qwen4 = "largest-context"
"""
    )
    config_path = write_base_config(tmp_path, text)
    assert entry.main(["--config", str(config_path)]) == 0
    out = capsys.readouterr().out
    assert out.count("gateway startup policy\n") == 1
    assert (
        "selection policy: round-robin | per-model overrides: qwen4=largest-context"
    ) in out
    # sanitization: the selection-policy line carries NAMES only -
    # no URLs, no key material (sanitization discipline)
    line = next(ln for ln in out.splitlines() if ln.startswith("selection policy:"))
    assert "://" not in line
    assert "key" not in line


async def test_startup_disclosure_selection_policy_without_overrides(
    monkeypatch, tmp_path, capsys
):
    from reallms_gateway import __main__ as entry

    monkeypatch.setattr("uvicorn.run", lambda app, *, host, port, log_level: None)
    text = (
        MINIMAL
        + """
selection_policy = "largest-context"

[gateway.model_groups]
qwen4 = "qwen4*"
"""
    )
    config_path = write_base_config(tmp_path, text)
    assert entry.main(["--config", str(config_path)]) == 0
    out = capsys.readouterr().out
    assert ("selection policy: largest-context | per-model overrides: none") in out


def test_disclosure_without_selection_policy_renders_unchanged():
    # Additive field: callers that supply no selection policy render
    # exactly as before (no new line, byte-identical structure).
    from reallms_gateway.gateway.disclosure import (
        DisclosureInputs,
        render_startup_policy,
    )

    inputs = DisclosureInputs(
        model_groups={"qwen4": "qwen4*"},
        candidates_by_model={},
        probe_timeout_seconds=None,
        heartbeat_interval_seconds=None,
        stale_after_seconds=None,
        degradation_policy="hide",
        global_key_configured=False,
        override_models=(),
    )
    out = render_startup_policy(inputs)
    assert "selection policy" not in out
    assert "degradation policy: hide" in out
