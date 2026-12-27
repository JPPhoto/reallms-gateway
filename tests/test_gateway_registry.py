"""Registry tests: destination registry + selection/failover.

Covers: base_url normalization + credential rejection; Destination field
validation; runtime registration (duplicate ids refused); config
``[gateway.destinations.<id>]`` validation (additive, mirrors the
backend_url discipline); opencode-provider attach by normalized base
URL (the fallback candidate class is EXTINCT - unknown origins
are refused); selection sorted by declared precedence (source-agnostic,
merged endpoints included); unmapped-passthrough interplay; failover
classification (ConnectError/ConnectTimeout eligible; read timeout,
HTTP status, mid-stream NOT); all-connect-fail 503 OpenAI-style body.

Fakes only - never a real backend.
"""

from __future__ import annotations

import logging

import httpx
import pytest

# Shared minimal-config template (dry-refactoring: single source of
# truth; test_gateway_mapping owns the template).
from test_gateway_mapping import MINIMAL, write_config

from reallms_gateway.config import ConfigError, load_config
from reallms_gateway.gateway.registry import (
    HEALTH_DEAD,
    CandidateHealth,
    Destination,
    DestinationRegistry,
    RegistryError,
    all_candidates_failed_body,
    failover_eligible,
    normalize_base_url,
)

# -- base_url normalization --------------------------------------------------


def test_normalize_keeps_origin_without_trailing_slash():
    assert normalize_base_url("http://h.invalid:8082/") == "http://h.invalid:8082"
    assert normalize_base_url("http://h.invalid:8082") == "http://h.invalid:8082"
    assert normalize_base_url("https://h.invalid") == "https://h.invalid"


def test_normalize_lowercases_and_strips_default_port():
    assert normalize_base_url("HTTP://H.Invalid:80") == "http://h.invalid"
    assert normalize_base_url("https://H.Invalid:443") == "https://h.invalid"


def test_normalize_brackets_ipv6_host():
    assert normalize_base_url("http://[::1]:8082") == "http://[::1]:8082"


@pytest.mark.parametrize(
    "bad",
    [
        "http://user:pw@h.invalid:1",  # embedded credentials
        "http://h.invalid:1/v1",  # path
        "http://h.invalid:1?q=1",  # query
        "http://h.invalid:1#frag",  # fragment
        "ftp://h.invalid:1",  # non-http scheme
        "http://",  # no host
        "http://h.invalid:99999",  # invalid port
    ],
)
def test_normalize_rejects_invalid_origins(bad):
    with pytest.raises(RegistryError):
        normalize_base_url(bad)


def test_normalize_checks_length_of_complete_chat_url():
    # The origin fits the URL parser's budget until the route is appended.
    with pytest.raises(RegistryError, match="invalid base URL"):
        normalize_base_url("https://" + "a" * 65520)


def test_normalize_rejects_unparsable_ipv6_literal():
    # urlsplit ITSELF raises on a malformed IPv6 literal (before port
    # or scheme inspection): fixed-wording refusal + the redacted URL,
    # never raw material echoed
    with pytest.raises(RegistryError, match="invalid base URL"):
        normalize_base_url("http://[oops]")


@pytest.mark.parametrize(
    "bad,reason",
    [
        ("http://user:pw@h.invalid:1", "embedded credentials"),
        ("http://user:pw@h.invalid:1/v1", "embedded credentials"),
        ("http://user:pw@h.invalid:1?q=1", "embedded credentials"),
        ("http://user:pw@h.invalid:1#frag", "embedded credentials"),
        ("ftp://user:pw@h.invalid:21", "must be http(s)"),
        ("http://user:pw@h.invalid:99999", "invalid base URL"),
        ("http://h.invalid:1/v1", "path is rejected"),
        ("http://h.invalid:1?q=1", "query/fragment are rejected"),
        ("http://h.invalid:1#frag", "query/fragment are rejected"),
    ],
)
def test_url_error_messages_redact_userinfo(bad, reason):
    # Refusal messages reach startup stderr AND the reload fail-safe
    # log: embedded credentials must NEVER appear in them (the URL's
    # userinfo is secret material). The redacted origin
    # (scheme://host:port) still names the offending URL.
    with pytest.raises(RegistryError) as excinfo:
        normalize_base_url(bad)
    message = str(excinfo.value)
    assert reason in message
    assert "user" not in message
    assert "pw" not in message
    assert "h.invalid" in message


@pytest.mark.parametrize(
    "bad",
    [
        "http://user:sec/ret@h.invalid:1/v1",  # @ inside the path
        "http://user:pw?q@h.invalid:1",  # @ inside the query
        "http://user:pw#f@h.invalid:1",  # @ inside the fragment
    ],
)
def test_url_error_messages_redact_delimiter_before_at(bad):
    # A delimiter BEFORE the @ keeps urlsplit from ever seeing
    # userinfo (the authority ends at the delimiter), so the
    # credential-shaped authority must still never reach the refusal
    # message - neither in the URL echo nor in the port-refusal text
    # (which would quote the offending garbage).
    with pytest.raises(RegistryError) as excinfo:
        normalize_base_url(bad)
    message = str(excinfo.value)
    assert "invalid base URL" in message
    assert "user" not in message
    assert "sec" not in message
    assert "pw" not in message


@pytest.mark.parametrize(
    "bad,marker",
    [
        ("http://h.invalid:1?q=tokEN1", "tokEN1"),  # marker in the query
        ("http://h.invalid:1#frag-tokEN2", "tokEN2"),  # marker in the fragment
        ("http://h.invalid:1/tokEN3", "tokEN3"),  # marker in the path
    ],
)
def test_url_error_messages_omit_query_fragment_path_markers(bad, marker):
    # Refusal messages reach startup stderr AND the reload fail-safe
    # log: a rejected URL's raw query, fragment or path can carry a
    # pasted token. The message names the offending field and reason
    # and echoes only the safely-obtainable origin - the marker must
    # never appear.
    with pytest.raises(RegistryError) as excinfo:
        normalize_base_url(bad)
    message = str(excinfo.value)
    assert marker not in message
    assert "h.invalid" in message  # the safe origin still names the URL


def test_url_error_messages_do_not_echo_parser_text():
    # urlsplit's port-refusal text QUOTES the offending port string,
    # and the raw value echo carries it too: parser messages and raw
    # input echoing the port must not reach the refusal - the fixed
    # reason names the failure without quoting the input.
    with pytest.raises(RegistryError) as excinfo:
        normalize_base_url("http://h.invalid:sec")
    message = str(excinfo.value)
    assert "invalid base URL" in message
    assert "sec" not in message


def test_unparsable_url_refusal_does_not_echo_parser_text():
    # Same discipline for the unparsable literal: urlsplit's parser
    # message quotes the offending fragment, and the raw value echo
    # carries it too - neither may reach the refusal.
    with pytest.raises(RegistryError) as excinfo:
        normalize_base_url("http://[oops]")
    message = str(excinfo.value)
    assert "invalid base URL" in message
    assert "oops" not in message


# -- Destination field validation --------------------------------------------


def test_destination_normalizes_base_url_at_construction():
    dest = Destination(id="d", base_url="http://h.invalid:8082/")
    assert dest.base_url == "http://h.invalid:8082"


def test_destination_defaults():
    dest = Destination(id="d", base_url="http://h.invalid:1")
    assert dest.priority is None
    assert dest.api_key_file is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"id": "", "base_url": "http://h:1"},
        {"id": "d", "base_url": "http://h:1", "priority": -1},
        {"id": "d", "base_url": "http://h:1", "priority": 1.5},
        {"id": "d", "base_url": "http://h:1", "models": ("ok", "")},
    ],
)
def test_destination_rejects_invalid_fields(kwargs):
    with pytest.raises(RegistryError):
        Destination(**kwargs)


# -- runtime registration (plain structure, loop-confined) ------------------------


def test_register_keeps_declaration_order_and_refuses_duplicate_id():
    reg = DestinationRegistry()
    a = Destination(id="a", base_url="http://a.invalid:1")
    b = Destination(id="b", base_url="http://b.invalid:2")
    reg.register(a)
    reg.register(b)
    assert reg.destinations == (a, b)
    with pytest.raises(RegistryError, match="duplicate"):
        reg.register(Destination(id="a", base_url="http://c.invalid:3"))


def test_constructor_takes_declared_destinations_in_order():
    a = Destination(id="a", base_url="http://a.invalid:1")
    b = Destination(id="b", base_url="http://b.invalid:2")
    reg = DestinationRegistry([a, b])
    assert reg.destinations == (a, b)


# -- one origin binds ONE key-file binding --------------------------------------


def test_registry_refuses_conflicting_key_bindings_both_orders(tmp_path):
    # The registry pools model sets and health by normalized origin
    # while the adapter sends each destination's own key: two accounts
    # at one origin would share catalogs (a probe for one account
    # erases the other's models) and requests could bill to the wrong
    # account. Registration refuses the conflict in EITHER order.
    keyed = Destination(
        id="keyed", base_url="http://h.invalid:1", api_key_file=tmp_path / "k.txt"
    )
    keyless = Destination(id="bare", base_url="http://h.invalid:1")
    with pytest.raises(RegistryError, match="key-file"):
        DestinationRegistry([keyed, keyless])
    with pytest.raises(RegistryError, match="key-file"):
        DestinationRegistry([keyless, keyed])


def test_registry_refuses_different_key_files_at_one_origin(tmp_path):
    a = Destination(
        id="a", base_url="http://h.invalid:1", api_key_file=tmp_path / "a.txt"
    )
    b = Destination(
        id="b", base_url="http://h.invalid:1", api_key_file=tmp_path / "b.txt"
    )
    with pytest.raises(RegistryError, match="key-file"):
        DestinationRegistry([a, b])


def test_registry_refuses_explicit_default_port_variant(tmp_path):
    # An explicit default port normalizes to the SAME origin as the
    # bare variant: the conflict must be caught through normalization.
    keyed = Destination(
        id="keyed", base_url="http://h.invalid:80", api_key_file=tmp_path / "k.txt"
    )
    bare = Destination(id="bare", base_url="http://h.invalid")
    assert keyed.base_url == bare.base_url == "http://h.invalid"
    with pytest.raises(RegistryError, match="key-file"):
        DestinationRegistry([keyed, bare])


def test_register_refuses_conflicting_key_binding(tmp_path):
    reg = DestinationRegistry([Destination(id="a", base_url="http://h.invalid:1")])
    with pytest.raises(RegistryError, match="key-file"):
        reg.register(
            Destination(
                id="b", base_url="http://h.invalid:1", api_key_file=tmp_path / "k.txt"
            )
        )
    # the refused destination is NOT appended
    assert [d.id for d in reg.destinations] == ["a"]


def test_equivalent_bindings_at_one_origin_stay_dedupable(tmp_path):
    # Two destinations sharing ONE origin AND one credential binding
    # are the legitimate dedup case: the pooled sets stay consistent.
    shared = tmp_path / "shared.txt"
    reg = DestinationRegistry(
        [
            Destination(id="a", base_url="http://h.invalid:1", api_key_file=shared),
            Destination(id="b", base_url="http://h.invalid:1", api_key_file=shared),
        ]
    )
    assert [d.id for d in reg.destinations] == ["a", "b"]
    keyless = DestinationRegistry(
        [
            Destination(id="a", base_url="http://h.invalid:1"),
            Destination(id="b", base_url="http://h.invalid:1"),
        ]
    )
    assert [d.id for d in keyless.destinations] == ["a", "b"]


def test_register_allows_equivalent_binding_at_one_origin(tmp_path):
    shared = tmp_path / "shared.txt"
    reg = DestinationRegistry(
        [Destination(id="a", base_url="http://h.invalid:1", api_key_file=shared)]
    )
    reg.register(
        Destination(id="b", base_url="http://h.invalid:1", api_key_file=shared)
    )
    assert [d.id for d in reg.destinations] == ["a", "b"]


def test_distinct_origins_keep_independent_key_bindings(tmp_path):
    reg = DestinationRegistry(
        [
            Destination(
                id="a", base_url="http://a.invalid:1", api_key_file=tmp_path / "a.txt"
            ),
            Destination(
                id="b", base_url="http://b.invalid:1", api_key_file=tmp_path / "b.txt"
            ),
        ]
    )
    assert [d.id for d in reg.destinations] == ["a", "b"]


def test_conflicting_bindings_fail_config_load(tmp_path):
    (tmp_path / "k1.txt").write_text("secret\n")
    text = MINIMAL + (
        '\n[gateway.destinations.one]\nbase_url = "http://h.invalid:1"'
        '\napi_key_file = "k1.txt"'
        '\n[gateway.destinations.two]\nbase_url = "http://h.invalid:1"\n'
    )
    with pytest.raises(ConfigError, match="conflicting key-file bindings"):
        load_config(write_config(tmp_path, text))


# -- config [gateway.destinations.<id>] validation --------------------------


DEST_FULL = """
[gateway.destinations.llama]
base_url = "http://llama.invalid:8082/"
priority = 3
api_key_file = "dest-key.txt"
"""


def test_gateway_destinations_loaded(tmp_path):
    (tmp_path / "dest-key.txt").write_text("dest-secret\n")
    text = MINIMAL + DEST_FULL
    config = load_config(write_config(tmp_path, text))
    dest = config.destinations["llama"]
    assert dest.id == "llama"
    assert dest.base_url == "http://llama.invalid:8082"  # normalized
    assert dest.priority == 3
    assert dest.api_key_file == tmp_path / "dest-key.txt"


def test_gateway_destination_defaults(tmp_path):
    text = (
        MINIMAL
        + '\n[gateway.destinations.main]\nbase_url = "http://main.invalid:8082"\n'
    )
    config = load_config(write_config(tmp_path, text))
    dest = config.destinations["main"]
    assert dest.priority is None
    assert dest.api_key_file is None


def test_gateway_destinations_default_empty(tmp_path):
    config = load_config(write_config(tmp_path))
    assert config.destinations == {}
    assert config.model_groups == {}


def test_gateway_destination_declaration_order_preserved(tmp_path):
    text = MINIMAL + (
        '\n[gateway.destinations.zeta]\nbase_url = "http://z.invalid:1"'
        '\n[gateway.destinations.alpha]\nbase_url = "http://a.invalid:1"\n'
    )
    config = load_config(write_config(tmp_path, text))
    assert list(config.destinations) == ["zeta", "alpha"]


def test_gateway_destination_missing_base_url(tmp_path):
    text = MINIMAL + "\n[gateway.destinations.main]\npriority = 1\n"
    with pytest.raises(ConfigError, match="base_url"):
        load_config(write_config(tmp_path, text))


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://user:pw@h.invalid:1",  # embedded credentials
        "http://h.invalid:1/v1",  # path
        "ftp://h.invalid:1",  # scheme
    ],
)
def test_gateway_destination_base_url_must_be_fixed_origin(tmp_path, bad_url):
    text = MINIMAL + f'\n[gateway.destinations.main]\nbase_url = "{bad_url}"\n'
    with pytest.raises(ConfigError, match="base_url"):
        load_config(write_config(tmp_path, text))


def test_gateway_destination_unknown_option_is_config_error(tmp_path):
    text = MINIMAL + (
        '\n[gateway.destinations.main]\nbase_url = "http://h.invalid:1"\nweight = 5\n'
    )
    with pytest.raises(ConfigError, match="weight"):
        load_config(write_config(tmp_path, text))


def test_gateway_destination_bad_priority_is_config_error(tmp_path):
    negative = MINIMAL + (
        '\n[gateway.destinations.main]\nbase_url = "http://h.invalid:1"'
        "\npriority = -1\n"
    )
    with pytest.raises(ConfigError, match="priority"):
        load_config(write_config(tmp_path, negative))
    non_integer = MINIMAL + (
        '\n[gateway.destinations.main]\nbase_url = "http://h.invalid:1"'
        "\npriority = 1.5\n"
    )
    with pytest.raises(ConfigError, match="priority"):
        load_config(write_config(tmp_path, non_integer))


def test_gateway_destination_probe_timeout_is_unknown_option(tmp_path):
    # An obsolete per-destination probe knob must fail as an unknown
    # option. The GLOBAL gateway.probe_timeout_seconds is untouched.
    text = MINIMAL + (
        '\n[gateway.destinations.main]\nbase_url = "http://h.invalid:1"'
        "\nprobe_timeout_seconds = 2.5\n"
    )
    with pytest.raises(ConfigError, match="probe_timeout_seconds"):
        load_config(write_config(tmp_path, text))


def test_gateway_destination_api_key_file_resolves_and_must_exist(tmp_path):
    # relative path resolves against the config file's directory
    sub = tmp_path / "etc"
    sub.mkdir()
    (sub / "dest-key.txt").write_text("dest-secret\n")
    text = MINIMAL + (
        '\n[gateway.destinations.main]\nbase_url = "http://h.invalid:1"'
        '\napi_key_file = "dest-key.txt"\n'
    )
    path = sub / "config.toml"
    path.write_text(text)
    config = load_config(path)
    assert config.destinations["main"].api_key_file == sub / "dest-key.txt"
    # a declared key file that does not exist fails fast
    missing = text.replace(
        'api_key_file = "dest-key.txt"', 'api_key_file = "nope-key.txt"'
    )
    with pytest.raises(ConfigError, match="nope-key"):
        load_config(write_config(tmp_path, missing))


def test_gateway_destinations_must_be_a_table(tmp_path):
    text = MINIMAL + "destinations = 5\n"
    with pytest.raises(ConfigError, match="destinations"):
        load_config(write_config(tmp_path, text))


def test_gateway_destination_entry_must_be_a_table(tmp_path):
    text = MINIMAL + "\n[gateway.destinations]\nmain = 5\n"
    with pytest.raises(ConfigError, match="main"):
        load_config(write_config(tmp_path, text))


def test_gateway_destination_empty_id_is_config_error(tmp_path):
    text = MINIMAL + '\n[gateway.destinations.""]\nbase_url = "http://h:1"\n'
    with pytest.raises(ConfigError, match="id"):
        load_config(write_config(tmp_path, text))


def test_gateway_destinations_coexist_with_model_groups(tmp_path):
    text = MINIMAL + (
        '\n[gateway.model_groups]\nqwen4 = "qwen4*"'
        '\n[gateway.destinations.main]\nbase_url = "http://h.invalid:1"\n'
    )
    config = load_config(write_config(tmp_path, text))
    assert config.model_groups == {"qwen4": "qwen4*"}
    assert set(config.destinations) == {"main"}


# -- declared model seeds (per-destination `models` key) ----------------------


def test_declared_models_seed_candidates_before_any_probe():
    reg = DestinationRegistry(
        [
            Destination(id="d", base_url="http://d.invalid:1", models=("m1", "m2")),
            Destination(id="e", base_url="http://e.invalid:1"),
        ]
    )
    candidates = {c.source: c for c in reg.candidates()}
    assert candidates["d"].models == {"m1": {}, "m2": {}}
    assert candidates["e"].models == {}
    # Selection sees the seed without any probe: m1 is routable now.
    selected = reg.select_candidates("m1", {})
    assert [c.source for c in selected] == ["d"]


def test_declared_models_seed_select_candidates_with_group_mapping():
    reg = DestinationRegistry(
        [
            Destination(
                id="d", base_url="http://d.invalid:1", models=("Qwen4-A", "Qwen4-B")
            ),
        ]
    )
    selected = reg.select_candidates("qwen4", {"qwen4": "qwen4*"})
    assert [c.source for c in selected] == ["d"]
    assert set(selected[0].models) == {"Qwen4-A", "Qwen4-B"}


def test_probe_failure_keeps_declared_seed():
    # A failed probe never touches the model set (the scheduler only
    # refreshes the set on success): the seed stays routable even when
    # the health record is dead (demoted, never excluded).
    reg = DestinationRegistry(
        [
            Destination(id="d", base_url="http://d.invalid:1", models=("m1",)),
        ]
    )
    reg.set_health("http://d.invalid:1", CandidateHealth(state=HEALTH_DEAD))
    selected = reg.select_candidates("m1", {})
    assert [c.source for c in selected] == ["d"]
    assert reg.candidates()[0].models == {"m1": {}}


def test_successful_probe_replaces_declared_seed():
    # Probe success REPLACES the seeded set (pull-only stays
    # authoritative): the seed's model is gone, the probed one in.
    reg = DestinationRegistry(
        [
            Destination(id="d", base_url="http://d.invalid:1", models=("seeded",)),
        ]
    )
    reg.update_models("http://d.invalid:1", {"probed": {}})
    assert reg.candidates()[0].models == {"probed": {}}


# -- known model set: seeding and refresh ---------------------------------------


def test_models_for_declared_origin_make_the_destination_selectable():
    # A destination's known model set (with hints) drives selection:
    # the seeded set maps to the presented name and the candidate is
    # the declared destination itself.
    reg = DestinationRegistry(
        [Destination(id="main", base_url="http://main.invalid:8082")]
    )
    reg.update_models("http://main.invalid:8082", {"Qwen4-35B-A3B": {"context": 4096}})
    candidates = reg.select_candidates("qwen4", {"qwen4": "qwen4*"})
    assert len(candidates) == 1
    assert candidates[0].base_url == "http://main.invalid:8082"
    assert candidates[0].models == {"Qwen4-35B-A3B": {"context": 4096}}
    assert candidates[0].destination is reg.destinations[0]


# -- selection --------------------------------------------------------------


def _declare_and_seed(reg: DestinationRegistry, *entries):
    """Declare destinations and seed each one's known model set."""
    for dest_id, priority in entries:
        reg.register(
            Destination(
                id=dest_id, base_url=f"http://{dest_id}.invalid:1", priority=priority
            )
        )
        reg.update_models(f"http://{dest_id}.invalid:1", {"qwen4-x": {}})


def test_selection_sorted_by_priority_then_declaration_order():
    reg = DestinationRegistry()
    # declaration order: late, early, tie-b, noprio-a, noprio-b
    _declare_and_seed(
        reg,
        ("late", 5),
        ("early", 1),
        ("tie-b", 1),
        ("noprio-a", None),
        ("noprio-b", None),
    )
    candidates = reg.select_candidates("qwen4-x", {})
    assert [c.destination.id for c in candidates] == [
        "early",
        "tie-b",
        "late",
        "noprio-a",
        "noprio-b",
    ]


def test_declared_precedence_is_source_agnostic():
    # Precedence declared in the gateway config applies to ANY
    # candidate for the presented model. Merged endpoints are
    # destinations appended AFTER declared ones (priority None) - a
    # merged endpoint "ingested first" still comes last.
    reg = DestinationRegistry(
        [Destination(id="main", base_url="http://main.invalid:8082", priority=2)]
    )
    # the merge layer appended this destination AFTER the declared one
    reg.register(Destination(id="ingested-first", base_url="http://fb.invalid:1"))
    reg.update_models("http://fb.invalid:1", {"qwen4-x": {}})
    reg.update_models("http://main.invalid:8082", {"qwen4-x": {}})
    candidates = reg.select_candidates("qwen4-x", {})
    assert [c.base_url for c in candidates] == [
        "http://main.invalid:8082",
        "http://fb.invalid:1",
    ]


def test_unmapped_passthrough_interplay():
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    reg.update_models("http://d.invalid:1", {"mystery-model": {}})
    groups = {"qwen4": "qwen4*"}
    # unmapped presented name: passthrough identity match selects the candidate
    assert len(reg.select_candidates("mystery-model", groups)) == 1
    # a different presented name matches nothing
    assert reg.select_candidates("qwen4", groups) == []


def test_static_only_destination_is_never_selected_until_probing():
    # expected behavior: static-only candidates contribute no models
    # until probing fills them in
    reg = DestinationRegistry([Destination(id="d", base_url="http://d.invalid:1")])
    assert reg.select_candidates("anything", {}) == []


def test_selection_is_deterministic():
    reg = DestinationRegistry()
    _declare_and_seed(reg, ("b", 2), ("a", 1), ("c", None))
    first = reg.select_candidates("qwen4-x", {})
    second = reg.select_candidates("qwen4-x", {})
    assert [c.base_url for c in first] == [c.base_url for c in second]
    assert [c.destination.id for c in first] == ["a", "b", "c"]


# -- failover decision ----------------------------------------------------------


def test_failover_eligible_is_connect_level_only():
    # pre-send connection failures: eligible
    assert failover_eligible(httpx.ConnectError("connection refused"))
    assert failover_eligible(httpx.ConnectTimeout("connect timed out"))
    # after-send / authoritative failures: NEVER failover
    assert not failover_eligible(httpx.ReadTimeout("read timed out"))
    assert not failover_eligible(httpx.ReadError("mid-stream failure"))
    assert not failover_eligible(httpx.RemoteProtocolError("mid-stream"))
    assert not failover_eligible(httpx.PoolTimeout("pool exhausted"))
    request = httpx.Request("GET", "http://h.invalid:1")
    status_error = httpx.HTTPStatusError(
        "500 Internal Server Error",
        request=request,
        response=httpx.Response(500, request=request),
    )
    assert not failover_eligible(status_error)


def test_all_candidates_failed_body_is_openai_style():
    body = all_candidates_failed_body()
    assert set(body) == {"error"}
    error = body["error"]
    assert {"message", "type", "code"} <= set(error)
    assert isinstance(error["message"], str) and error["message"]
    assert error["type"] == "server_error"
    assert error["code"] == "all_candidates_unreachable"
    # each call returns a fresh dict (callers cannot share-mutate)
    body["error"]["message"] = "mutated"
    assert all_candidates_failed_body()["error"]["message"] != "mutated"


# -- availability sink: zero registry view work above INFO -------------------


def test_sink_above_info_does_zero_registry_view_work(monkeypatch, caplog):
    # Skip enrichment and rendering entirely when INFO is disabled.
    # The request path still needs candidate selection at every log level.
    from reallms_gateway import __main__ as entry
    from reallms_gateway.gateway.disclosure import AvailabilityEvent

    registry = DestinationRegistry(
        [Destination(id="d1", base_url="http://d1.invalid:1")]
    )
    registry.update_models("http://d1.invalid:1", {"Qwen4-A": {}})
    groups = {"qwen4": "qwen4*"}

    calls: list = []
    real_select = registry.select_candidates
    real_candidates = registry.candidates

    def counting_select(*args, **kwargs):
        calls.append("select_candidates")
        return real_select(*args, **kwargs)

    def counting_candidates():
        calls.append("candidates")
        return real_candidates()

    monkeypatch.setattr(registry, "select_candidates", counting_select)
    monkeypatch.setattr(registry, "candidates", counting_candidates)
    caplog.set_level(logging.WARNING, logger=entry.__name__)

    emit = entry._availability_sink(registry, groups)
    # an ACTUAL transition (a line WOULD be warranted): with the level
    # above INFO the enrichment, the line and the view build must all
    # be skipped - zero registry view calls
    emit(
        AvailabilityEvent(
            target="d1",
            kind="state_transition",
            old_state="alive",
            new_state="dead",
            reason="probe failed: ConnectError",
        )
    )
    assert calls == []
