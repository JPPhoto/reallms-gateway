r"""Mapping tests: model groups + [gateway] config validation.

Glob-by-default (escape regex metacharacters except ``*``, ``*`` ->
``.*``, anchored to the full string via ``\Z``, case-insensitive),
``regex:`` prefix = raw
operator-controlled pattern (no re-anchoring), first-match-wins in
declaration order, unmapped destination IDs pass through. The operator's
example is pinned: glob ``qwen4*`` matches ``Qwen4-35B-A3B`` but NOT
``qwe`` (the naive-regex misreading where ``4*`` means zero-or-more
4s). Config side: ``[gateway.model_groups`` presented-name = pattern,
fail-fast validation mirroring existing config discipline.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from reallms_gateway.config import ConfigError, load_config
from reallms_gateway.gateway.mapping import map_model

MINIMAL = """
[gateway]
"""


def write_config(tmp_path: Path, text: str = MINIMAL) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


# -- mapping engine --------------------------------------------------------------


def test_operator_example_glob_qwen4():
    groups = {"qwen4": "qwen4*"}
    # case-insensitive glob: matches the destination's real model ID
    assert map_model("Qwen4-35B-A3B", groups) == "qwen4"
    assert map_model("qwen4", groups) == "qwen4"
    assert map_model("QWEN4-30B-A3B-Instruct", groups) == "qwen4"
    # naive-regex misreading guard: a naive `qwen4*` (4* =
    # zero-or-more 4s) maps bare "qwen" to "qwen4"; the correct glob
    # passes it through unchanged. ("qwe" alone does not discriminate:
    # the naive regex also rejects it, lacking the literal "qwen".)
    assert map_model("qwen", groups) == "qwen"
    assert map_model("qwen-turbo", groups) == "qwen-turbo"


def test_glob_is_anchored():
    groups = {"qwen4": "qwen4*"}
    assert map_model("pre-qwen4", groups) == "pre-qwen4"
    assert map_model("qwen4x", groups) == "qwen4"  # * matches "x"
    assert map_model("xqwen4", groups) == "xqwen4"


def test_glob_anchor_is_exact_not_before_trailing_newline():
    # `$` matches just before a trailing newline; the anchor
    # must be exact, so "qwen4\n" passes through unmapped.
    groups = {"qwen4": "qwen4*"}
    assert map_model("qwen4\n", groups) == "qwen4\n"


def test_glob_metacharacters_are_literal():
    groups = {"dot": "a.b", "plus": "a+b", "qmark": "a?b", "bracket": "a[b"}
    assert map_model("a.b", groups) == "dot"
    assert map_model("axb", groups) == "axb"  # . is literal, not any
    assert map_model("a+b", groups) == "plus"
    assert map_model("aab", groups) == "aab"  # ? is literal, not one
    assert map_model("a[b", groups) == "bracket"


def test_regex_prefix_is_raw_without_reanchoring():
    groups = {"llama": "regex:^llama", "any35b": "regex:35B"}
    assert map_model("llama-3-8b", groups) == "llama"
    assert map_model("pre-llama", groups) == "pre-llama"  # ^ respected
    # raw pattern, case-insensitive, no implicit anchors
    assert map_model("Qwen4-35B-A3B", groups) == "any35b"
    assert map_model("QWEN4-35B", groups) == "any35b"


def test_first_match_wins_in_declaration_order():
    groups = {"all": "regex:.*", "qwen4": "qwen4*"}
    assert map_model("Qwen4-35B-A3B", groups) == "all"
    groups_rev = {"qwen4": "qwen4*", "all": "regex:.*"}
    assert map_model("Qwen4-35B-A3B", groups_rev) == "qwen4"


def test_unmapped_passthrough_and_empty_groups():
    assert map_model("mystery-model", {"qwen4": "qwen4*"}) == "mystery-model"
    assert map_model("anything", {}) == "anything"


# -- [gateway] config validation --------------------------------------------------


def test_gateway_model_groups_loaded(tmp_path):
    text = MINIMAL + '\n[gateway.model_groups]\nqwen4 = "qwen4*"\n'
    config = load_config(write_config(tmp_path, text))
    assert config.model_groups == {"qwen4": "qwen4*"}


def test_gateway_section_defaults_empty(tmp_path):
    config = load_config(write_config(tmp_path))
    assert config.model_groups == {}


def test_gateway_unknown_option_is_config_error(tmp_path):
    text = MINIMAL + "mystery_knob = 1\n"
    with pytest.raises(ConfigError, match="mystery_knob"):
        load_config(write_config(tmp_path, text))


def test_gateway_must_be_a_table(tmp_path):
    text = MINIMAL + "\ngateway = 5\n"
    with pytest.raises(ConfigError, match="gateway"):
        load_config(write_config(tmp_path, text))


def test_model_groups_must_be_a_table(tmp_path):
    text = MINIMAL + '\nmodel_groups = "qwen4*"\n'
    with pytest.raises(ConfigError, match="model_groups"):
        load_config(write_config(tmp_path, text))


def test_model_group_pattern_must_be_non_empty_string(tmp_path):
    for value in ('""', "5", "true"):
        text = MINIMAL + f"\n[gateway.model_groups]\nqwen4 = {value}\n"
        with pytest.raises(ConfigError, match="qwen4"):
            load_config(write_config(tmp_path, text))


def test_model_group_name_must_be_non_empty(tmp_path):
    text = MINIMAL + '\n[gateway.model_groups]\n"" = "qwen4*"\n'
    with pytest.raises(ConfigError, match="name"):
        load_config(write_config(tmp_path, text))


def test_model_group_invalid_regex_pattern_is_config_error(tmp_path):
    # Fail-fast invariant: a "regex:" pattern that
    # fails to compile must NOT load clean and 500 every request at
    # first use - ConfigError at load, naming the group.
    text = MINIMAL + '\n[gateway.model_groups]\nqwen4 = "regex:(unclosed"\n'
    with pytest.raises(ConfigError, match="qwen4"):
        load_config(write_config(tmp_path, text))


def test_model_group_valid_regex_pattern_loads(tmp_path):
    # Guard against over-rejection: a COMPILING "regex:" pattern loads.
    text = MINIMAL + '\n[gateway.model_groups]\nqwen4 = "regex:^qwen.*"\n'
    config = load_config(write_config(tmp_path, text))
    assert config.model_groups == {"qwen4": "regex:^qwen.*"}


def test_glob_metacharacter_patterns_load_without_false_rejection(tmp_path):
    # Guard against over-rejection: a glob is escaped BEFORE compiling
    # (mapping._compile is the single source), so a legitimate glob
    # with a raw-regex-invalid metacharacter ("a[") must not be
    # rejected by the load-time compile validation.
    text = MINIMAL + '\n[gateway.model_groups]\nbracket = "a[b"\n'
    config = load_config(write_config(tmp_path, text))
    assert config.model_groups == {"bracket": "a[b"}
