import pytest

from reallms_gateway.config import Config, ConfigError, load_config


def write_config(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_minimal_config_uses_selection_defaults(tmp_path):
    config = load_config(write_config(tmp_path, "[gateway]\n"))
    assert isinstance(config, Config)
    assert config.gateway_selection_policy == "precedence"
    assert config.gateway_selection_policy_overrides == {}
    assert config.model_groups == {}
    assert config.destinations == {}


@pytest.mark.parametrize("port", [1, 65535])
def test_port_range_includes_both_endpoints(tmp_path, port):
    config = load_config(write_config(tmp_path, f"[gateway]\nport = {port}\n"))
    assert config.port == port


@pytest.mark.parametrize("port", [0, 65536])
def test_port_outside_range_is_rejected(tmp_path, port):
    with pytest.raises(ConfigError, match="port"):
        load_config(write_config(tmp_path, f"[gateway]\nport = {port}\n"))


def test_valid_destination_probe_policy_and_credentials_are_loaded(tmp_path):
    (tmp_path / "upstream.key").write_text(
        "  upstream-token  \nignored-token\n", encoding="utf-8"
    )
    (tmp_path / "destination.key").write_text("destination-token\n", encoding="utf-8")
    text = """[gateway]
host = "127.0.0.1"
selection_policy = "round-robin"
probe_timeout_seconds = 0.25
heartbeat_interval_seconds = 1.5
stale_after_seconds = 0.5

[gateway.model_groups]
alpha = "alpha*"

[gateway.selection_policy_overrides]
standalone = "precedence"

[gateway.destinations.primary]
base_url = "http://primary.invalid:8080"
priority = 0
models = ["alpha-small"]
api_key_file = "destination.key"

[gateway.upstream]
api_key_file = "upstream.key"
"""
    config = load_config(write_config(tmp_path, text))

    assert config.gateway_probe_timeout_seconds == 0.25
    assert config.gateway_heartbeat_interval_seconds == 1.5
    assert config.gateway_stale_after_seconds == 0.5
    assert config.model_groups == {"alpha": "alpha*"}
    assert config.gateway_selection_policy_overrides == {"standalone": "precedence"}
    assert config.gateway_upstream_api_key == "upstream-token"
    destination = config.destinations["primary"]
    assert destination.base_url == "http://primary.invalid:8080"
    assert destination.priority == 0
    assert destination.models == ("alpha-small",)
    assert destination.api_key_file == tmp_path / "destination.key"


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("[extra]\nvalue = 1\n[gateway]\n", "unknown section"),
        ('[gateway]\nselection_policy = "fastest"\n', "selection_policy"),
        (
            "[gateway]\nprobe_timeout_seconds = inf\n",
            "probe_timeout_seconds",
        ),
        (
            '[gateway]\n[gateway.model_groups]\nalpha = "regex:(unclosed"\n',
            "alpha",
        ),
    ],
)
def test_invalid_section_policy_number_or_pattern_is_rejected(tmp_path, body, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write_config(tmp_path, body))
