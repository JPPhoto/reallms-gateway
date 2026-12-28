"""Config tests: the single ``[gateway]`` surface.

Only the ``[gateway]`` section is accepted: any other section (e.g.
``[proxy]``, ``[cache]``, ``[models]``) must be rejected as unknown,
and the listen/body knobs live inside ``[gateway]``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from reallms_gateway.config import ConfigError, load_config

MINIMAL = """
[gateway]
"""

PARSER_LIMIT_MARKER = "987654321"
PARSER_LIMIT_CASES = [
    pytest.param(
        MINIMAL
        + '[gateway.model_groups]\nq = "regex:a{'
        + PARSER_LIMIT_MARKER * 500
        + '}"\n',
        "pattern repetition count is out of range",
        id="regex-integer",
    ),
    pytest.param(
        MINIMAL + "connect_timeout_seconds = " + PARSER_LIMIT_MARKER * 500 + "\n",
        "value exceeds parser limits",
        id="toml-integer",
    ),
    pytest.param(
        MINIMAL
        + "models = "
        + "[" * 1500
        + f'"{PARSER_LIMIT_MARKER}"'
        + "]" * 1500
        + "\n",
        "value exceeds parser limits",
        id="toml-array",
    ),
    pytest.param(
        MINIMAL
        + '[gateway.model_groups]\nq = "regex:'
        + "(" * 1500
        + PARSER_LIMIT_MARKER
        + ")" * 1500
        + '"\n',
        "pattern nesting is too deep",
        id="regex-nesting",
    ),
]


def write(tmp_path: Path, text: str = MINIMAL, *, keys: bool = True) -> Path:
    if keys:
        (tmp_path / "upstream-key.txt").write_text(
            "\n  upstream-secret-1  \n\nsecond-not-used\n"
        )
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def test_minimal_gateway_section_only(tmp_path):
    config = load_config(write(tmp_path))
    assert config.host == "127.0.0.1"
    assert config.port == 8083
    assert config.max_request_bytes == 16 * 1024 * 1024
    assert config.body_read_timeout_seconds == 30.0
    assert config.model_groups == {}
    assert config.destinations == {}
    assert config.gateway_connect_timeout_seconds == 5.0
    assert config.gateway_inference_read_timeout_seconds == 7200.0
    assert config.gateway_probe_timeout_seconds == 5.0
    assert config.gateway_heartbeat_interval_seconds == 300.0
    assert config.gateway_stale_after_seconds == 60.0
    assert config.gateway_degradation_policy == "hide"
    assert config.gateway_selection_policy == "precedence"
    assert config.gateway_selection_policy_overrides == {}
    assert config.gateway_upstream_api_key is None
    assert config.gateway_model_keys == {}


def test_gateway_section_is_required(tmp_path):
    with pytest.raises(ConfigError, match="gateway"):
        load_config(write(tmp_path, ""))


@pytest.mark.parametrize("section", ["proxy", "cache", "models"])
def test_other_sections_are_rejected_as_unknown(tmp_path, section):
    text = MINIMAL + f"\n[{section}]\nx = 1\n"
    with pytest.raises(ConfigError, match="unknown section"):
        load_config(write(tmp_path, text))


def test_host_and_port_are_honored(tmp_path):
    text = MINIMAL + '\nhost = "localhost"\nport = 9999\n'
    config = load_config(write(tmp_path, text))
    assert config.host == "localhost"
    assert config.port == 9999


def test_port_range_is_validated(tmp_path):
    for bad in ("0", "70000"):
        text = MINIMAL.replace("[gateway]", f"[gateway]\nport = {bad}")
        with pytest.raises(ConfigError, match="port"):
            load_config(write(tmp_path, text))


def test_non_loopback_bind_is_keyless_and_warns(tmp_path, caplog):
    # The upstream key is optional for ALL binds, and an exposed bind
    # logs a startup WARNING instead of failing.
    text = MINIMAL + '\nhost = "0.0.0.0"\n'
    config = load_config(write(tmp_path, text, keys=False))
    assert config.gateway_upstream_api_key is None
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("0.0.0.0" in message for message in warnings)  # noqa: S104 -- the fixture exercises the exposed-bind warning itself
    # A configured key is still read exactly as before.
    text_with_key = text + ('\n[gateway.upstream]\napi_key_file = "upstream-key.txt"\n')
    config = load_config(write(tmp_path, text_with_key))
    assert config.gateway_upstream_api_key == "upstream-secret-1"


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "8.8.8.8", "myhost"])  # noqa: S104 -- fixture hosts for the exposed-bind warning test
def test_exposed_bind_logs_startup_warning(tmp_path, caplog, host):
    # Exposed binds (unspecified 0.0.0.0/::, public IP literals,
    # non-loopback hostnames - privacy not provable without DNS) warn at
    # load time; the warning names the host.
    text = MINIMAL + f'\nhost = "{host}"\n'
    config = load_config(write(tmp_path, text, keys=False))
    assert config.host == host
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any(host in message for message in warnings)


@pytest.mark.parametrize(
    "host",
    ["127.0.0.1", "::1", "localhost", "192.168.1.50", "10.1.2.3", "169.254.10.20"],
)
def test_local_bind_logs_no_warning(tmp_path, caplog, host):
    # Loopback, private (RFC1918), and link-local literals stay
    # SILENT - a private-LAN bind must not warn.
    text = MINIMAL + f'\nhost = "{host}"\n'
    config = load_config(write(tmp_path, text, keys=False))
    assert config.host == host
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_upstream_key_file_missing_is_config_error(tmp_path):
    text = MINIMAL + '\n[gateway.upstream]\napi_key_file = "nope.txt"\n'
    with pytest.raises(ConfigError, match="nope"):
        load_config(write(tmp_path, text, keys=False))


def test_upstream_inline_key_is_rejected(tmp_path):
    text = MINIMAL + '\n[gateway.upstream]\napi_key = "inline"\n'
    with pytest.raises(ConfigError, match="api_key"):
        load_config(write(tmp_path, text))


def test_secrets_absent_from_repr(tmp_path):
    text = MINIMAL + '\n[gateway.upstream]\napi_key_file = "upstream-key.txt"\n'
    config = load_config(write(tmp_path, text))
    assert config.gateway_upstream_api_key == "upstream-secret-1"
    assert "upstream-secret-1" not in repr(config)


def test_destinations_surface(tmp_path):
    (tmp_path / "dest-key.txt").write_text("dest-secret\n")
    text = (
        MINIMAL
        + """
[gateway.destinations.main]
base_url = "http://dest.invalid:8080"
priority = 2
api_key_file = "dest-key.txt"
"""
    )
    config = load_config(write(tmp_path, text, keys=False))
    dest = config.destinations["main"]
    assert dest.base_url == "http://dest.invalid:8080"
    assert dest.priority == 2
    assert dest.api_key_file == tmp_path / "dest-key.txt"


def test_destination_models_key_accepted(tmp_path):
    text = (
        MINIMAL
        + """
[gateway.destinations.main]
base_url = "http://dest.invalid:8080"
models = ["m1", "m2"]
"""
    )
    config = load_config(write(tmp_path, text, keys=False))
    assert config.destinations["main"].models == ("m1", "m2")


# -- key-file decoding + conversion overflow: refuse at the boundary ---------

_CONTENT_MARKER = "MARKER-KEY-CONTENT"


def _dest_config(key_ref: str = "dest-key.txt") -> str:
    return (
        MINIMAL
        + f"""
[gateway.destinations.main]
base_url = "http://dest.invalid:8080"
api_key_file = "{key_ref}"
"""
    )


def test_upstream_key_invalid_utf8_is_config_error(tmp_path):
    # Explicit key decoding: a client key file with invalid UTF-8 bytes
    # is a clean ConfigError (the exit-2 class in BOTH CLI modes), never
    # a UnicodeDecodeError escaping the loader - and the message never
    # quotes file content.
    (tmp_path / "upstream-key.txt").write_bytes(
        b"first-line\n" + _CONTENT_MARKER.encode() + b"\x80\n"
    )
    text = MINIMAL + '\n[gateway.upstream]\napi_key_file = "upstream-key.txt"\n'
    with pytest.raises(ConfigError) as excinfo:
        load_config(write(tmp_path, text, keys=False))
    assert _CONTENT_MARKER not in str(excinfo.value)


def test_destination_key_invalid_utf8_refused_at_load(tmp_path):
    # A destination key file with invalid bytes is refused at load /
    # assembly with a sanitized error - never an HTTP 500 at request
    # time.
    (tmp_path / "dest-key.txt").write_bytes(b"\xff\xfe" + _CONTENT_MARKER.encode())
    with pytest.raises(ConfigError) as excinfo:
        load_config(write(tmp_path, _dest_config(), keys=False))
    assert _CONTENT_MARKER not in str(excinfo.value)


def test_destination_key_bom_refused_at_load(tmp_path):
    # A UTF-8 byte-order mark is refused at the boundary too: the BOM
    # is not header-encodable and would fail at request time.
    (tmp_path / "dest-key.txt").write_bytes("\ufeffdest-secret\n".encode("utf-8"))
    with pytest.raises(ConfigError, match="byte-order mark"):
        load_config(write(tmp_path, _dest_config(), keys=False))


def test_destination_key_non_ascii_not_header_encodable_refused(tmp_path):
    # The key is sent as an HTTP header value (ASCII-encodable at the
    # HTTP client layer): a valid-UTF-8 but non-ASCII key would fail at
    # request time - refuse at the boundary instead.
    (tmp_path / "dest-key.txt").write_text("café-secret\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(write(tmp_path, _dest_config(), keys=False))


def test_blank_destination_key_file_still_loads(tmp_path):
    # A blank key file is NOT a load-time error: the request-time
    # fail-closed 503 semantics stay. The boundary refuses only keys
    # that cannot be SENT (undecodable, BOM, non-encodable).
    (tmp_path / "dest-key.txt").write_text("\n  \n")
    config = load_config(write(tmp_path, _dest_config(), keys=False))
    assert config.destinations["main"].api_key_file == tmp_path / "dest-key.txt"


@pytest.mark.parametrize(
    "key",
    [
        "body_read_timeout_seconds",
        "connect_timeout_seconds",
        "probe_timeout_seconds",
    ],
)
def test_oversized_timeout_is_config_error(tmp_path, key):
    # An oversized integer timeout overflows float() at conversion:
    # validate the converted value at the boundary (clean ConfigError)
    # instead of letting an OverflowError escape.
    text = MINIMAL.replace("[gateway]", f"[gateway]\n{key} = {10**400}")
    with pytest.raises(ConfigError, match=key):
        load_config(write(tmp_path, text))


def test_oversized_max_request_mib_is_config_error(tmp_path):
    # max_request_mib as a huge float: the byte conversion overflows
    # (the product is infinite) - clean ConfigError, not OverflowError.
    text = MINIMAL.replace("[gateway]", "[gateway]\nmax_request_mib = 1e308")
    with pytest.raises(ConfigError, match="max_request_mib"):
        load_config(write(tmp_path, text))


def test_regex_repetition_overflow_is_config_error(tmp_path):
    # A repetition count beyond the regex engine's limit raises
    # OverflowError at compile time - caught at the configuration
    # boundary (clean ConfigError naming the group).
    text = MINIMAL + '\n[gateway.model_groups]\nq = "regex:a{4294967296}"\n'
    with pytest.raises(ConfigError, match="repetition"):
        load_config(write(tmp_path, text))


@pytest.mark.parametrize("text,diagnostic", PARSER_LIMIT_CASES)
@pytest.mark.parametrize("mode", ["serve", "import"])
def test_cli_config_parser_limits_exit_2(tmp_path, capsys, text, diagnostic, mode):
    from reallms_gateway import __main__ as entry

    path = write(tmp_path, text, keys=False)
    original = path.read_bytes()
    args = ["--config", str(path)]
    if mode == "import":
        opencode = tmp_path / "oc.json"
        opencode.write_text("{}\n")
        args.extend(["--merge-opencode-config", str(opencode)])

    assert entry.main(args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("configuration error:")
    assert diagnostic in captured.err
    assert PARSER_LIMIT_MARKER not in captured.err
    assert path.read_bytes() == original


def test_destination_models_default_and_empty_list(tmp_path):
    # No models key -> (); an empty list is valid and seeds nothing.
    text = MINIMAL + (
        '\n[gateway.destinations.main]\nbase_url = "http://d.invalid:1"\n'
        '\n[gateway.destinations.empty]\nbase_url = "http://e.invalid:1"\n'
        "models = []\n"
    )
    config = load_config(write(tmp_path, text, keys=False))
    assert config.destinations["main"].models == ()
    assert config.destinations["empty"].models == ()


def test_destination_models_non_list_rejected(tmp_path):
    text = MINIMAL + (
        '\n[gateway.destinations.main]\nbase_url = "http://d.invalid:1"\n'
        'models = "m1"\n'
    )
    with pytest.raises(ConfigError, match="models"):
        load_config(write(tmp_path, text, keys=False))


def test_destination_models_empty_string_element_rejected(tmp_path):
    text = MINIMAL + (
        '\n[gateway.destinations.main]\nbase_url = "http://d.invalid:1"\n'
        'models = ["", "m1"]\n'
    )
    with pytest.raises(ConfigError, match="models"):
        load_config(write(tmp_path, text, keys=False))


def test_destination_models_non_string_element_rejected(tmp_path):
    text = MINIMAL + (
        '\n[gateway.destinations.main]\nbase_url = "http://d.invalid:1"\n'
        'models = ["m1", 5]\n'
    )
    with pytest.raises(ConfigError, match="models"):
        load_config(write(tmp_path, text, keys=False))


def test_destination_base_url_is_required(tmp_path):
    text = MINIMAL + "\n[gateway.destinations.main]\npriority = 1\n"
    with pytest.raises(ConfigError, match="base_url"):
        load_config(write(tmp_path, text))


def test_destination_bad_base_url_is_config_error(tmp_path):
    for bad in ("ftp://x:1", "http://", "http://h:1/path", "http://user:pw@h:1"):
        text = MINIMAL + f'\n[gateway.destinations.main]\nbase_url = "{bad}"\n'
        with pytest.raises(ConfigError, match="base_url"):
            load_config(write(tmp_path, text))


def test_destination_lifecycle_options_are_rejected(tmp_path):
    for option in (
        'adapter = "llama.cpp"',
        'cache_directory = "cache"',
        'lock_file = ".lock"',
    ):
        text = (
            MINIMAL
            + '\n[gateway.destinations.main]\nbase_url = "http://h:1"\n'
            + option
            + "\n"
        )
        with pytest.raises(ConfigError, match="unknown option"):
            load_config(write(tmp_path, text))


def test_unknown_option_in_gateway_is_config_error(tmp_path):
    text = MINIMAL.replace("[gateway]", "[gateway]\nportt = 1")
    with pytest.raises(ConfigError, match="portt"):
        load_config(write(tmp_path, text))


def test_unknown_section_is_config_error(tmp_path):
    with pytest.raises(ConfigError, match="extra"):
        load_config(write(tmp_path, MINIMAL + "\n[extra]\nx = 1\n"))


def test_missing_file_is_config_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.toml")


def test_malformed_toml_is_config_error(tmp_path):
    with pytest.raises(ConfigError, match="line 1"):
        load_config(write(tmp_path, "[gateway\nhost=1"))


def test_non_utf8_config_is_config_error(tmp_path):
    path = tmp_path / "config.toml"
    path.write_bytes(b"[gateway]\nhost = '\xff'\n")
    with pytest.raises(ConfigError, match="not valid UTF-8"):
        load_config(path)


def test_max_request_mib_knob(tmp_path):
    text = MINIMAL.replace("[gateway]", "[gateway]\nmax_request_mib = 2")
    assert load_config(write(tmp_path, text)).max_request_bytes == 2 * 1024 * 1024
    for bad in ("0", "-1"):
        text = MINIMAL.replace("[gateway]", f"[gateway]\nmax_request_mib = {bad}")
        with pytest.raises(ConfigError, match="max_request_mib"):
            load_config(write(tmp_path, text))


def test_body_read_timeout_knob(tmp_path):
    text = MINIMAL.replace("[gateway]", "[gateway]\nbody_read_timeout_seconds = 5")
    assert load_config(write(tmp_path, text)).body_read_timeout_seconds == 5.0
    zero = MINIMAL.replace("[gateway]", "[gateway]\nbody_read_timeout_seconds = 0")
    with pytest.raises(ConfigError, match="must be > 0"):
        load_config(write(tmp_path, zero))


@pytest.mark.parametrize(
    "key,value",
    [
        ("max_request_mib", "inf"),  # inf * _MIB -> int() OverflowError
        ("max_request_mib", "nan"),
        ("connect_timeout_seconds", "inf"),
        ("body_read_timeout_seconds", "inf"),
        ("heartbeat_interval_seconds", "inf"),
        ("stale_after_seconds", "inf"),
        ("stale_after_seconds", "nan"),
    ],
)
def test_non_finite_numbers_are_config_errors(tmp_path, key, value):
    # TOML inf/nan slip past the gt/ge checks (inf > 0 is
    # True) and later crash an int()/float() conversion instead of a
    # clean ConfigError - reject non-finite values at validation
    text = MINIMAL.replace("[gateway]", f"[gateway]\n{key} = {value}")
    with pytest.raises(ConfigError, match=key):
        load_config(write(tmp_path, text))


def test_host_check_knob(tmp_path):
    # host_check: TOML boolean, default True.
    text = MINIMAL + "\nhost_check = false\n"
    assert load_config(write(tmp_path, text)).gateway_host_check is False
    text = MINIMAL + "\nhost_check = true\n"
    assert load_config(write(tmp_path, text)).gateway_host_check is True
    # default (absent) -> True
    assert load_config(write(tmp_path)).gateway_host_check is True


@pytest.mark.parametrize("value", ['"false"', "0", "1"])
def test_host_check_non_boolean_rejected(tmp_path, value):
    # TOML booleans are true/false only: strings and integers are
    # refused, the message names the option.
    text = MINIMAL + f"\nhost_check = {value}\n"
    with pytest.raises(ConfigError, match="must be a boolean"):
        load_config(write(tmp_path, text))


def test_host_check_false_logs_warning(tmp_path, caplog):
    # Turning the Host-header defense off is an explicit decision:
    # load logs a WARNING (startup AND SIGHUP reload both load).
    text = MINIMAL + "\nhost_check = false\n"
    load_config(write(tmp_path, text))
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("host_check" in message for message in warnings)


def test_host_check_default_logs_no_warning(tmp_path, caplog):
    # The default (True) stays silent: no host_check warning.
    load_config(write(tmp_path))
    assert not [
        r
        for r in caplog.records
        if r.levelname == "WARNING" and "host_check" in r.getMessage()
    ]


def test_log_level_default_is_info(tmp_path):
    # Default (absent) -> "INFO": existing configs keep loading and
    # behavior is unchanged.
    assert load_config(write(tmp_path)).gateway_log_level == "INFO"


@pytest.mark.parametrize("level", ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
def test_log_level_valid_values_accepted(tmp_path, level):
    text = MINIMAL + f'\nlog_level = "{level}"\n'
    config = load_config(write(tmp_path, text))
    assert config.gateway_log_level == level


@pytest.mark.parametrize(
    "level", ["debug", "info", "warning", "error", "critical", "DeBuG"]
)
def test_log_level_matched_case_insensitively_and_uppercased(tmp_path, level):
    text = MINIMAL + f'\nlog_level = "{level}"\n'
    config = load_config(write(tmp_path, text))
    assert config.gateway_log_level == level.upper()


@pytest.mark.parametrize("level", ["TRACE", "warn", "debugg", "INFORM", ""])
def test_log_level_invalid_string_rejected(tmp_path, level):
    # Rejected by value validation (the key itself is recognized):
    # the refusal names the option and its allowed values.
    text = MINIMAL + f'\nlog_level = "{level}"\n'
    with pytest.raises(ConfigError, match="must be"):
        load_config(write(tmp_path, text))


def test_log_level_invalid_string_message_lists_allowed_values(tmp_path):
    # The refusal names the option and the allowed values.
    text = MINIMAL + '\nlog_level = "TRACE"\n'
    with pytest.raises(ConfigError) as excinfo:
        load_config(write(tmp_path, text))
    message = str(excinfo.value)
    assert "log_level" in message
    for allowed in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        assert allowed in message


@pytest.mark.parametrize("value", ["5", "true", "false", "1.5", '["DEBUG"]'])
def test_log_level_non_string_rejected(tmp_path, value):
    # Strings only: numbers, booleans, and arrays are refused, the
    # message names the option.
    text = MINIMAL + f"\nlog_level = {value}\n"
    with pytest.raises(ConfigError, match="must be"):
        load_config(write(tmp_path, text))


def test_full_example_config_loads(tmp_path):
    """The shipped example config must stay valid (all knobs parse)."""
    example = Path(__file__).resolve().parents[1] / "config.example.toml"
    text = example.read_text()
    (tmp_path / "upstream-api-key.txt").write_text("upstream\n")
    text = text.replace(
        '# api_key_file = "upstream-api-key.txt"',
        'api_key_file = "upstream-api-key.txt"',
    )
    path = tmp_path / "config.toml"
    path.write_text(text)
    config = load_config(path)
    assert config.host == "127.0.0.1"
    assert config.port == 8083
    assert config.max_request_bytes == 16 * 1024 * 1024
    assert config.body_read_timeout_seconds == 30.0
    assert config.gateway_upstream_api_key == "upstream"


@pytest.mark.parametrize(
    "text",
    [
        "gateway = 1\n",
        "[gateway]\nhost = 123\n",
        '[gateway]\nhost = ""\n',
        "[gateway]\nport = true\n",
        '[gateway]\nport = "8083"\n',
        "[gateway]\nport = 1.5\n",
        "[gateway]\nmax_request_mib = true\n",
        '[gateway]\nmax_request_mib = "16"\n',
        '[gateway]\nbody_read_timeout_seconds = "30"\n',
        "[gateway]\nbody_read_timeout_seconds = true\n",
        "[gateway]\nconnect_timeout_seconds = inf\n",
        "[gateway]\nheartbeat_interval_seconds = nan\n",
        "[gateway]\ndegradation_policy = 1\n",
        "[gateway]\nselection_policy = 1\n",
        '[gateway]\nmodel_groups = "x"\n',
        "[gateway]\ndestinations = []\n",
        "[gateway]\nupstream = []\n",
        "[gateway]\nselection_policy_overrides = []\n",
        '[gateway.model_groups]\ng = ""\n',
        "[gateway.model_groups]\ng = 1\n",
        '[gateway.model_groups]\ng = "regex:["\n',
        "[gateway.destinations]\nd = 1\n",
        "[gateway.destinations.d]\nbase_url = 1\n",
        "[gateway.destinations.d]\napi_key_file = 1\n",
        '[gateway.destinations.d]\napi_key_file = ""\n',
        "[gateway.destinations.d]\npriority = true\n",
        "[gateway.destinations.d]\npriority = 1.5\n",
        "[gateway.destinations.d]\nunknown = 1\n",
        "[gateway.upstream]\napi_key_file = 1\n",
        "[gateway.upstream]\nunknown = 1\n",
        "[gateway.model_keys]\nm = 1\n",
        '[gateway.model_keys]\nm = ""\n',
    ],
)
def test_wrong_type_and_defensive_branches_are_config_errors(tmp_path, text):
    with pytest.raises(ConfigError):
        load_config(write(tmp_path, text))
