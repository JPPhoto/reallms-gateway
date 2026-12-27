"""Opt-in live verification of the operator's real opencode config.

Inert unless ``LCP_LIVE_OPENCODE_CONFIG`` names an existing file; CI
never sets it. The file is read at runtime only - nothing from it is
stored in the repo. Key material is never printed: the sanitized
summary shows provider names, base URLs, and model IDs only, and a
leak failure prints the field PATH only.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

ENV_VAR = "LCP_LIVE_OPENCODE_CONFIG"
_LIVE_PATH = os.environ.get(ENV_VAR, "")
pytestmark = pytest.mark.skipif(
    not (_LIVE_PATH and Path(_LIVE_PATH).is_file()),
    reason=f"{ENV_VAR} unset or not an existing file (opt-in live test)",
)


def test_live_config_parses_and_ingests():
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    result = ingest_opencode_configs([os.environ[ENV_VAR]])
    assert isinstance(result, dict)


def test_live_config_determines_models_and_endpoints():
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    result = ingest_opencode_configs([os.environ[ENV_VAR]])
    assert result, "ingestion result empty"
    for provider, entry in result.items():
        assert "base_url" in entry and "models" in entry
        assert isinstance(entry["models"], dict)
        for model_id, hints in entry["models"].items():
            assert model_id and isinstance(hints, dict)
    for provider in sorted(result):
        entry = result[provider]
        print(
            f"[live opencode] {provider}: base_url={entry['base_url']!r} "
            f"models={sorted(entry['models'])}"
        )


_SECRET_NAME_PARTS = ("key", "token", "secret", "password")


def _secret_like_fields(data):
    """(field path, value) for every string under key-like key names."""
    found: list[tuple[str, str]] = []

    def walk(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                if (
                    isinstance(key, str)
                    and any(part in key.lower() for part in _SECRET_NAME_PARTS)
                    and isinstance(value, str)
                ):
                    found.append((f"{path}.{key}", value))
                walk(value, f"{path}.{key}")
        elif isinstance(node, list):
            for index, item in enumerate(node):
                walk(item, f"{path}[{index}]")

    walk(data, "")
    return found


def test_live_config_keys_never_reach_result():
    from reallms_gateway.gateway import jsonc
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    path = Path(os.environ[ENV_VAR])
    secrets = _secret_like_fields(jsonc.loads(path.read_text(encoding="utf-8")))
    assert secrets, "no secret-like fields found; canary would be vacuous"
    print(f"[live opencode] canary: {len(secrets)} secret-like field(s)")

    result = ingest_opencode_configs([str(path)])
    rendered = str(result) + "\n" + repr(result)
    strings: list[str] = []

    def walk_strings(node):
        if isinstance(node, dict):
            for value in node.values():
                walk_strings(value)
        elif isinstance(node, list):
            for value in node:
                walk_strings(value)
        elif isinstance(node, str):
            strings.append(node)

    walk_strings(result)
    leaked = next(
        (
            field_path
            for field_path, value in secrets
            if value in rendered or any(value == s for s in strings)
        ),
        None,
    )
    assert leaked is None, (
        f"secret leaked into ingestion result at field path: {leaked}"
    )
