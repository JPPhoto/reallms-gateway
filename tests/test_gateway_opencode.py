"""Ingestion + merge + BAKE tests: --merge-opencode-config parsing,
provider merge, and the bake-and-exit CLI path (the flag merges the
opencode providers into the --config file ON DISK and exits WITHOUT
serving).

Schema is the minimal observed opencode layout: root ``providers``
object with ``settings.baseURL``, ``models.<id>.limit.context`` and
``models.<id>.capabilities.reasoning.supported`` hints. Unknown keys
are ignored; ``apiKey`` is NEVER ingested. Malformed/missing files fail
fast with an error naming the file. Ingestion feeds
``merge_providers``, which turns unmatched providers into FULLY
FIRST-CLASS destinations; the old ``--opencode-config`` flag is GONE
(argparse rejects it, no alias).
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from reallms_gateway.config import ConfigError

FILE_A = """
{
  // two providers, one with hints
  "providers": {
    "alpha": {
      "package": "@opencode/ai/providers/openai-compatible",
      "name": "Alpha",
      "settings": {
        "baseURL": "http://a.invalid:1/v1",
        "apiKey": "alpha-secret-never-ingest",
        "headerTimeout": 3600000
      },
      "models": {
        "m1": {
          "name": "M One",
          "limit": {"context": 1000, "input": 900, "output": 100},
          "capabilities": {"tools": true, "reasoning": {"supported": true}}
        },
        "m2": {"name": "M Two"}
      }
    },
    "beta": {
      "settings": {"baseURL": "http://b.invalid:2/v1"},
      "models": {}
    }
  }
}
"""

FILE_B = """
{
  "providers": {
    "alpha": {
      "settings": {"baseURL": "http://a2.invalid:3/v1"},
      "models": {
        "m1": {"limit": {"context": 2000}},
        "m3": {"limit": {"context": 4096}}
      }
    }
  }
}
"""


def write_opencode(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def write_config(tmp_path: Path) -> Path:
    path = tmp_path / "config.toml"
    path.write_text("[gateway]\n")
    return path


def write_collision_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Name-collision fixture: the gateway config declares "foo" at one
    origin; the opencode file carries a provider "foo" at a DIFFERENT
    origin. Returns ``(config_path, opencode_path)``."""
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        '[gateway]\n\n[gateway.destinations.foo]\nbase_url = "http://foo.invalid:1"\n'
    )
    oc = tmp_path / "oc.json"
    oc.write_text(
        json.dumps(
            {
                "providers": {
                    "foo": {
                        "settings": {"baseURL": "http://other.invalid:2/v1"},
                        "models": {"Other-Model": {}},
                    }
                }
            }
        )
    )
    return config_path, oc


def _assert_no_temp_leftovers(tmp_path, kept):
    """No temp-file leftovers in the fixture dir beyond `kept`."""
    leftovers = [p.name for p in tmp_path.iterdir() if p.name not in kept]
    assert leftovers == []


def _assert_bake_refusal(rc, capsys):
    """A refused bake: exit 2 + the clean "configuration error:" prefix
    on stderr (never a traceback). Returns the captured stderr for the
    test's own further assertions."""
    assert rc == 2
    err = capsys.readouterr().err
    assert err.startswith("configuration error:")
    return err


# -- ingestion ------------------------------------------------------------------


def test_ingest_single_file(tmp_path):
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    result = ingest_opencode_configs([str(write_opencode(tmp_path, "a.jsonc", FILE_A))])
    assert result["alpha"]["base_url"] == "http://a.invalid:1/v1"
    assert result["alpha"]["models"]["m1"] == {"context": 1000, "reasoning": True}
    assert result["alpha"]["models"]["m2"] == {}
    assert result["beta"]["base_url"] == "http://b.invalid:2/v1"
    assert result["beta"]["models"] == {}


def test_api_key_never_ingested(tmp_path):
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    result = ingest_opencode_configs([str(write_opencode(tmp_path, "a.jsonc", FILE_A))])
    assert "alpha-secret-never-ingest" not in json.dumps(result)


def test_unknown_keys_ignored(tmp_path):
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    result = ingest_opencode_configs([str(write_opencode(tmp_path, "a.jsonc", FILE_A))])
    dump = json.dumps(result)
    assert "package" not in dump
    assert "headerTimeout" not in dump
    assert "tools" not in dump
    assert "name" not in dump


def test_merge_later_file_overrides_earlier_per_provider_model(tmp_path):
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    a = write_opencode(tmp_path, "a.jsonc", FILE_A)
    b = write_opencode(tmp_path, "b.json", FILE_B)
    result = ingest_opencode_configs([str(a), str(b)])
    # later base URL wins for alpha; beta untouched
    assert result["alpha"]["base_url"] == "http://a2.invalid:3/v1"
    assert result["beta"]["base_url"] == "http://b.invalid:2/v1"
    # m1: later context wins, earlier reasoning hint preserved
    assert result["alpha"]["models"]["m1"] == {"context": 2000, "reasoning": True}
    # m2 from the earlier file survives; m3 is new
    assert result["alpha"]["models"]["m2"] == {}
    assert result["alpha"]["models"]["m3"] == {"context": 4096}


def test_launch_order_matters(tmp_path):
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    a = write_opencode(tmp_path, "a.jsonc", FILE_A)
    b = write_opencode(tmp_path, "b.json", FILE_B)
    result = ingest_opencode_configs([str(b), str(a)])
    assert result["alpha"]["base_url"] == "http://a.invalid:1/v1"
    assert result["alpha"]["models"]["m1"]["context"] == 1000


def test_empty_providers_object_is_valid(tmp_path):
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    path = write_opencode(tmp_path, "e.json", '{"providers": {}}')
    assert ingest_opencode_configs([str(path)]) == {}


def test_file_without_providers_key_is_empty(tmp_path):
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    path = write_opencode(tmp_path, "e.json", '{"model": "x"}')
    assert ingest_opencode_configs([str(path)]) == {}


def test_singular_provider_key_is_not_accepted(tmp_path):
    # Stay strict on the observed
    # ``providers`` form - a config using the SINGULAR ``provider``
    # key ingests as EMPTY (no guessing beyond the observed schema)
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    text = json.dumps(
        {
            "provider": {
                "p": {
                    "settings": {"baseURL": "http://p.invalid:1/v1"},
                    "models": {"m1": {"limit": {"context": 1000}}},
                }
            }
        }
    )
    path = write_opencode(tmp_path, "singular.json", text)
    assert ingest_opencode_configs([str(path)]) == {}


def test_malformed_file_fails_fast_naming_file(tmp_path):
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    bad = write_opencode(tmp_path, "bad.jsonc", '{"providers": {')
    with pytest.raises(ConfigError, match=r"bad.jsonc"):
        ingest_opencode_configs([str(bad)])


def test_deeply_nested_file_fails_fast_naming_file(tmp_path):
    # Nesting past the JSON scanner's recursion budget
    # raises RecursionError - it must surface as the documented
    # ConfigError naming the file (the request-side tuple precedent in
    # upstream.py), never a raw traceback at startup.
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    deep = write_opencode(tmp_path, "deep.jsonc", "[" * 50_000 + "]" * 50_000)
    with pytest.raises(ConfigError, match=r"deep.jsonc"):
        ingest_opencode_configs([str(deep)])


def test_missing_file_fails_fast_naming_file(tmp_path):
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    missing = tmp_path / "nope.jsonc"
    with pytest.raises(ConfigError, match=r"nope.jsonc"):
        ingest_opencode_configs([str(missing)])


def test_undecodable_file_fails_fast_naming_file(tmp_path):
    # bytes that are not valid UTF-8: the read refusal is a ConfigError
    # naming the file - never a raw UnicodeDecodeError at the CLI
    # boundary (the bake/serve startup path)
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    bad = tmp_path / "binary.jsonc"
    bad.write_bytes(b'{"providers": {\xff\xfe\x00}}')
    with pytest.raises(ConfigError, match=r"binary.jsonc"):
        ingest_opencode_configs([str(bad)])


def test_providers_not_an_object_fails_naming_file(tmp_path):
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    bad = write_opencode(tmp_path, "bad.json", '{"providers": []}')
    with pytest.raises(ConfigError, match=r"bad.json"):
        ingest_opencode_configs([str(bad)])


def test_models_as_list_is_rejected_naming_file(tmp_path):
    # Wire contract: "`models` as a list: not
    # accepted; observed object form only." A future relaxation to
    # accept a models list must fail HERE (the sibling tests cover
    # different shapes: providers-as-list, non-dict model spec).
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    bad = write_opencode(
        tmp_path, "list-form.json", '{"providers": {"p": {"models": ["m1"]}}}'
    )
    with pytest.raises(ConfigError, match=r"list-form.json"):
        ingest_opencode_configs([str(bad)])


def test_zero_or_negative_context_is_no_hint(tmp_path):
    # limit.context = 0 or absent means "no
    # hint"; negatives likewise carry no context metadata.
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    text = json.dumps(
        {
            "providers": {
                "p": {
                    "models": {
                        "zero": {"limit": {"context": 0}},
                        "negative": {"limit": {"context": -5}},
                        "positive": {"limit": {"context": 100}},
                    }
                }
            }
        }
    )
    path = write_opencode(tmp_path, "ctx.json", text)
    result = ingest_opencode_configs([str(path)])
    assert result["p"]["models"]["zero"] == {}
    assert result["p"]["models"]["negative"] == {}
    assert result["p"]["models"]["positive"] == {"context": 100}


def test_non_dict_model_spec_fails_fast_naming_file(tmp_path):
    # A non-dict model spec (typo or schema drift) is a
    # structural error - reject naming the file, like sibling checks.
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    bad = write_opencode(
        tmp_path, "bad.json", '{"providers": {"p": {"models": {"m1": "oops"}}}}'
    )
    with pytest.raises(ConfigError, match=r"bad.json"):
        ingest_opencode_configs([str(bad)])


# -- CLI wiring (__main__): bake-and-exit ---------------------------------------


def _stub_uvicorn(monkeypatch):
    """Record uvicorn.run calls (bake mode must NEVER serve; the
    recording also guarantees no real port is bound if the code
    regresses)."""
    calls: list = []
    monkeypatch.setattr(
        "uvicorn.run", lambda app, *, host, port: calls.append((host, port))
    )
    return calls


def test_main_rejects_old_opencode_config_flag(tmp_path):
    # The old --opencode-config flag is GONE - argparse
    # rejects it (SystemExit 2, no alias).
    from reallms_gateway.__main__ import main

    write_config(tmp_path)
    with pytest.raises(SystemExit) as excinfo:
        main(["--opencode-config", "whatever.json"])
    assert excinfo.value.code == 2


def test_main_rejects_malformed_opencode_config_exit_2_naming_file(
    tmp_path, capsys, monkeypatch
):
    from reallms_gateway import __main__ as entry

    _stub_uvicorn(monkeypatch)
    config_path = write_config(tmp_path)
    original = config_path.read_text()
    bad = write_opencode(tmp_path, "bad.jsonc", "{ broken")
    assert (
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(bad)])
        == 2
    )
    err = capsys.readouterr().err
    assert "bad.jsonc" in err
    # the config file is untouched by a failed bake
    assert config_path.read_text() == original


def test_main_rejects_missing_opencode_config_exit_2(tmp_path, capsys, monkeypatch):
    from reallms_gateway import __main__ as entry

    _stub_uvicorn(monkeypatch)
    config_path = write_config(tmp_path)
    original = config_path.read_text()
    assert (
        entry.main(
            [
                "--config",
                str(config_path),
                "--merge-opencode-config",
                str(tmp_path / "gone.jsonc"),
            ]
        )
        == 2
    )
    assert "gone.jsonc" in capsys.readouterr().err
    assert config_path.read_text() == original


def test_main_rejects_invalid_provider_url_exit_2(tmp_path, capsys, monkeypatch):
    # An opencode file that parses cleanly but carries a provider with
    # a structurally invalid base URL (non-http scheme) is invalid
    # configuration: the CLI surfaces a clean "configuration error:"
    # message and exit code 2 - never a raw traceback / exit 1 (the
    # merge layer refuses it with a RegistryError, which is NOT a
    # ConfigError subclass). The config file stays untouched.
    from reallms_gateway import __main__ as entry

    _stub_uvicorn(monkeypatch)
    config_path = write_config(tmp_path)
    original = config_path.read_text()
    bad = write_opencode(
        tmp_path,
        "bad.json",
        json.dumps(
            {
                "providers": {
                    "bad": {
                        "settings": {"baseURL": "ftp://x.invalid:21/v1"},
                        "models": {},
                    }
                }
            }
        ),
    )
    err = _assert_bake_refusal(
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(bad)]),
        capsys,
    )
    assert "bad" in err
    assert "Traceback" not in err
    assert config_path.read_text() == original


@pytest.mark.parametrize("second_key", ["", 'api_key_file = "second.key"\n'])
@pytest.mark.parametrize("reverse", [False, True])
def test_bake_refuses_conflicting_origin_bindings(
    tmp_path, capsys, monkeypatch, second_key, reverse
):
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = write_config(tmp_path)
    blocks = [
        (
            '\n[gateway.destinations.first]\nbase_url = "https://same.invalid"\n'
            'api_key_file = "first.key"\n'
        ),
        '\n[gateway.destinations.second]\nbase_url = "https://same.invalid:443/"\n'
        + second_key,
    ]
    if reverse:
        blocks.reverse()
    (tmp_path / "first.key").write_text("FIRST-SECRET\n")
    (tmp_path / "second.key").write_text("SECOND-SECRET\n")
    config_path.write_text(config_path.read_text() + "".join(blocks))
    original = config_path.read_bytes()
    oc = write_opencode(tmp_path, "oc.jsonc", FILE_A)
    err = _assert_bake_refusal(
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)]),
        capsys,
    )
    assert "conflicting key-file bindings at origin 'https://same.invalid'" in err
    assert "FIRST-SECRET" not in err and "SECOND-SECRET" not in err
    assert config_path.read_bytes() == original
    assert calls == []


@pytest.mark.parametrize("hostname", ["☃.invalid", "démo.invalid"])
@pytest.mark.parametrize("mode", ["serve", "import"])
def test_cli_checks_destination_host_with_httpx(
    tmp_path, capsys, monkeypatch, hostname, mode
):
    from reallms_gateway import __main__ as entry
    from reallms_gateway.config import load_config

    calls = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: calls.append(app))
    path = write_config(tmp_path)
    args = ["--config", str(path)]
    origin = f"https://{hostname}"
    if mode == "import":
        provider = json.dumps(
            {"providers": {"demo": {"settings": {"baseURL": f"{origin}/MARKER-PATH"}}}}
        )
        oc = write_opencode(tmp_path, "oc.json", provider)
        args.extend(["--merge-opencode-config", str(oc)])
    else:
        path.write_text(
            f'[gateway.destinations.demo]\nbase_url = "{origin}"\n',
            encoding="utf-8",
        )
    original = path.read_bytes()

    rc = entry.main(args)

    if hostname == "démo.invalid":
        assert rc == 0
        assert bool(calls) is (mode == "serve")
        assert load_config(path).destinations["demo"].base_url == origin
    else:
        err = _assert_bake_refusal(rc, capsys)
        assert "invalid base URL" in err
        assert "demo" in err
        assert "Invalid IDNA hostname" not in err
        assert "MARKER-PATH" not in err
        assert calls == []
        assert path.read_bytes() == original


def test_bake_mode_never_calls_uvicorn(tmp_path, monkeypatch):
    # BAKE-AND-EXIT: a successful bake prints the summary and exits 0
    # WITHOUT starting the server - uvicorn.run is NEVER called.
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = write_config(tmp_path)
    good = write_opencode(tmp_path, "a.jsonc", FILE_A)
    assert (
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(good)])
        == 0
    )
    assert calls == []


def test_bake_appends_destination_blocks(tmp_path, capsys, monkeypatch):
    # The bake merges the opencode providers into the config file ON
    # DISK: the original bytes are preserved (a text append - comments
    # survive) and the appended blocks carry base_url + seeded models
    # only (NO priority, NO api_key_file). The baked file loads and
    # seeds the destinations' model sets.
    from reallms_gateway import __main__ as entry
    from reallms_gateway.config import load_config

    calls = _stub_uvicorn(monkeypatch)
    config_path = tmp_path / "config.toml"
    original = (
        "# operator comment - must survive byte-identical\n"
        "[gateway]\n\n[gateway.destinations.decl1]\n"
        'base_url = "http://decl.invalid:1"\n'
    )
    config_path.write_text(original)
    oc = write_opencode(tmp_path, "a.jsonc", FILE_A)
    assert (
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)])
        == 0
    )
    data = config_path.read_text()
    # original prefix byte-identical; appended blocks AFTER it
    assert data.startswith(original)
    appended = data[len(original) :]
    assert '[gateway.destinations."alpha"]' in appended
    assert 'base_url = "http://a.invalid:1"' in appended
    assert 'models = ["m1", "m2"]' in appended
    assert '[gateway.destinations."beta"]' in appended
    assert "models = []" in appended
    assert "priority" not in appended
    assert "api_key_file" not in appended
    # the baked file loads; the models seed the destinations
    config = load_config(config_path)
    assert config.destinations["alpha"].models == ("m1", "m2")
    assert config.destinations["beta"].base_url == "http://b.invalid:2"
    # summary: appended ids + model counts
    out = capsys.readouterr().out
    assert "alpha" in out and "beta" in out
    assert calls == []


def test_bake_anchored_provider_writes_nothing(tmp_path, capsys, monkeypatch):
    # A provider whose origin matches a DECLARED destination anchors:
    # nothing appended, the file untouched, the pair reported.
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = tmp_path / "config.toml"
    original = (
        '[gateway]\n\n[gateway.destinations.decl1]\nbase_url = "http://a.invalid:1"\n'
    )
    config_path.write_text(original)
    oc = write_opencode(
        tmp_path,
        "anchor.json",
        json.dumps(
            {
                "providers": {
                    "alpha": {
                        "settings": {"baseURL": "http://a.invalid:1/v1"},
                        "models": {"m1": {}},
                    }
                }
            }
        ),
    )
    assert (
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)])
        == 0
    )
    assert config_path.read_text() == original
    out = capsys.readouterr().out
    assert "alpha -> decl1" in out
    assert calls == []


def test_bake_name_collision_dropped_with_warning(tmp_path, capsys, monkeypatch):
    # Converted from the runtime-merge collision coverage (the
    # disclosure-visible drop + the assembly config-wins regression):
    # the gateway config wins (the declared destination keeps its
    # origin), the colliding provider is dropped with a summary
    # warning, and the file is untouched (nothing to append).
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path, oc = write_collision_fixture(tmp_path)
    original = config_path.read_text()
    assert (
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)])
        == 0
    )
    assert config_path.read_text() == original
    out = capsys.readouterr().out
    assert "foo" in out
    assert "name collision" in out
    assert calls == []


def test_bake_idempotent_rerun_leaves_file_untouched(tmp_path, monkeypatch):
    # A second bake with the same inputs: every provider is now a
    # declared destination -> nothing to append -> the file is NOT
    # touched at all (bytes AND mtime identical).
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = tmp_path / "config.toml"
    config_path.write_text("# comment\n[gateway]\n")
    oc = write_opencode(tmp_path, "a.jsonc", FILE_A)
    args = ["--config", str(config_path), "--merge-opencode-config", str(oc)]
    assert entry.main(args) == 0
    first = config_path.read_bytes()
    stat_first = config_path.stat()
    assert entry.main(args) == 0
    assert config_path.read_bytes() == first
    assert config_path.stat().st_mtime_ns == stat_first.st_mtime_ns
    assert calls == []


@pytest.mark.parametrize("failure", ["replace", "tempfile"])
def test_bake_write_failure_leaves_original_intact(
    tmp_path, capsys, monkeypatch, failure
):
    # Atomicity: a temp-creation or os.replace failure leaves the
    # ORIGINAL file intact, exits 2 with the "configuration error:"
    # convention, and leaves no temp-file leftovers.
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = tmp_path / "config.toml"
    original = "[gateway]\n"
    config_path.write_text(original)
    oc = write_opencode(tmp_path, "a.jsonc", FILE_A)

    def boom(*args, **kwargs):
        raise OSError(18, "simulated write failure")

    if failure == "replace":
        monkeypatch.setattr("os.replace", boom)
    else:
        monkeypatch.setattr("tempfile.NamedTemporaryFile", boom)
    err = _assert_bake_refusal(
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)]),
        capsys,
    )
    assert config_path.read_text() == original
    assert "Traceback" not in err
    _assert_no_temp_leftovers(tmp_path, ("config.toml", "a.jsonc"))
    assert calls == []


def test_bake_mode_invalid_utf8_key_file_exits_2_leaves_config_intact(
    tmp_path, capsys, monkeypatch
):
    # BAKE mode loads the config too: a client key file with invalid
    # UTF-8 bytes exits 2 cleanly (the boundary decodes explicitly),
    # the config file is untouched (the bake never reached the write),
    # and the file content is never quoted.
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = tmp_path / "config.toml"
    original = '[gateway]\n\n[gateway.upstream]\napi_key_file = "bad.key"\n'
    config_path.write_text(original)
    (tmp_path / "bad.key").write_bytes(b"MARKER-KEYCONTENT\x80\n")
    oc = write_opencode(
        tmp_path,
        "oc.json",
        json.dumps(
            {
                "providers": {
                    "alpha": {
                        "settings": {"baseURL": "http://a.invalid:1/v1"},
                        "models": {},
                    }
                }
            }
        ),
    )
    err = _assert_bake_refusal(
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)]),
        capsys,
    )
    assert config_path.read_text() == original
    assert "MARKER-KEYCONTENT" not in err
    assert "Traceback" not in err
    _assert_no_temp_leftovers(tmp_path, ("config.toml", "bad.key", "oc.json"))
    assert calls == []


def test_bake_multi_file_merge_order(tmp_path, monkeypatch):
    # Converted from the per-file provenance-lines coverage: files
    # merge in launch order (later overrides earlier per
    # provider/model); the appended blocks reflect the merged result -
    # one block per destination, models deduped in first-seen order.
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = tmp_path / "config.toml"
    config_path.write_text("[gateway]\n")
    a = write_opencode(tmp_path, "a.jsonc", FILE_A)
    b = write_opencode(tmp_path, "b.json", FILE_B)
    assert (
        entry.main(
            [
                "--config",
                str(config_path),
                "--merge-opencode-config",
                str(a),
                "--merge-opencode-config",
                str(b),
            ]
        )
        == 0
    )
    data = config_path.read_text()
    # alpha: the later file's base URL wins; models merged first-seen
    assert 'base_url = "http://a2.invalid:3"' in data
    assert 'models = ["m1", "m2", "m3"]' in data
    # beta from the first file is appended too; merge order alpha<beta
    assert data.index('"alpha"') < data.index('"beta"')
    assert calls == []


def test_bake_survives_opencode_file_vanishing_after_read(
    monkeypatch, tmp_path, capsys
):
    # Converted from the disclosure-provenance survivor coverage: the
    # bake reads each opencode file EXACTLY ONCE (the single ingestion
    # pass); a file vanishing right after its read cannot make the
    # bake fail - the summary renders from the in-memory ingestion.
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = write_config(tmp_path)
    oc = write_opencode(tmp_path, "a.jsonc", FILE_A)

    real_read_text = Path.read_text
    reads: list[str] = []

    def spy_read(self, *args, **kwargs):
        text = real_read_text(self, *args, **kwargs)
        reads.append(str(self))
        if str(self) == str(oc):
            oc.unlink()
        return text

    monkeypatch.setattr(Path, "read_text", spy_read)
    assert (
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)])
        == 0
    )
    # the opencode file was read EXACTLY ONCE
    assert reads.count(str(oc)) == 1
    out = capsys.readouterr().out
    assert "alpha" in out and "beta" in out
    assert calls == []


def test_bake_path_warning_in_summary(tmp_path, capsys, monkeypatch):
    # Converted from the assembly warning-loop coverage: the path
    # normalization warning reaches the bake summary (names + origins
    # only), and the appended block carries the ORIGIN (path dropped).
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = write_config(tmp_path)
    oc = write_opencode(
        tmp_path,
        "oc.json",
        json.dumps(
            {
                "providers": {
                    "p": {
                        "settings": {"baseURL": "http://p.invalid:1/api/v1"},
                        "models": {"m": {}},
                    }
                }
            }
        ),
    )
    assert (
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)])
        == 0
    )
    out = capsys.readouterr().out
    assert "carries a path" in out
    data = config_path.read_text()
    assert 'base_url = "http://p.invalid:1"' in data
    assert calls == []


def test_bake_torture_ids_round_trip_exactly(tmp_path, monkeypatch):
    # Escaping round-trip: model ids AND provider names (destination
    # ids in quoted table headers) carrying every hostile character
    # class - quote, backslash, newline, tab, #, ], [, dotted keys,
    # header-injection payload text, control chars, DEL, NUL, BMP
    # unicode, astral emoji - serialize into the appended blocks and
    # round-trip EXACTLY through load_config. The injection payload
    # stays ONE literal destination id: no extra key/section is
    # created by the baked text.
    from reallms_gateway import __main__ as entry
    from reallms_gateway.config import load_config

    calls = _stub_uvicorn(monkeypatch)
    config_path = write_config(tmp_path)
    injection = 'x"]\npriority = 999\n[gateway.upstream]\napi_key_file = "evil"'
    torture = [
        'mod"el',
        "back\\slash",
        "hash#id",
        "brack]et",
        "brack[et",
        "dotted.key",
        "new\nline",
        "tab\tchar",
        "del\x7fchar",
        "ctrl\x01char",
        "nul\x00char",
        injection,
        "\U0001f600-emoji",
        "emo\x00ji\U0001f600",
    ]
    providers = {}
    # every torture string as a MODEL id (models list values)...
    providers["allmodels"] = {
        "settings": {"baseURL": "http://t.invalid:1/v1"},
        "models": {tid: {} for tid in torture},
    }
    # ...and every torture string as a PROVIDER name (a quoted table
    # header key / destination id)
    for i, tid in enumerate(torture):
        providers[f"p{i}"] = {
            "settings": {"baseURL": f"http://p{i}.invalid:1/v1"},
            "models": {},
        }
    # the torture strings ALSO as provider names: one provider per
    # torture id (the header-key path)
    for i, tid in enumerate(torture):
        providers[tid] = {
            "settings": {"baseURL": f"http://tname{i}.invalid:1/v1"},
            "models": {},
        }
    oc = write_opencode(tmp_path, "torture.json", json.dumps({"providers": providers}))
    assert (
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)])
        == 0
    )
    config = load_config(config_path)
    # every torture id round-trips EXACTLY as a model id
    assert config.destinations["allmodels"].models == tuple(torture)
    # every torture string round-trips EXACTLY as a destination id
    ids = set(config.destinations)
    for tid in torture:
        assert tid in ids
    # the header-injection payload created NO extra key: exactly the
    # expected destinations (2 fixed + len(torture) torture-named)
    expected = {"allmodels"} | {f"p{i}" for i in range(len(torture))} | set(torture)
    assert ids == expected
    # the injection text is one literal id: no priority key was created
    assert config.destinations[injection].priority is None
    assert calls == []


@pytest.mark.parametrize("which", ["model_id", "provider_name", "base_url"])
def test_bake_lone_surrogate_refused_exit_2_naming_file(
    tmp_path, capsys, monkeypatch, which
):
    # Lone surrogates (code points U+D800..U+DFFF, reachable via
    # \udXXX escapes in the opencode JSON) are REFUSED at ingestion:
    # exit 2 with the clean "configuration error:" convention naming
    # the file, the original config untouched, zero temp leftovers.
    # Without the refusal the bake would write a config file no TOML
    # parser can load (or crash on the UTF-8 encode of the temp).
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = write_config(tmp_path)
    original = config_path.read_text()
    SUR = "\ud800"
    if which == "model_id":
        providers = {
            "p": {
                "settings": {"baseURL": "http://a.invalid:1/v1"},
                "models": {f"{SUR}bad": {}},
            }
        }
    elif which == "provider_name":
        providers = {
            f"{SUR}prov": {
                "settings": {"baseURL": "http://a.invalid:1/v1"},
                "models": {},
            }
        }
    else:
        providers = {
            "p": {"settings": {"baseURL": f"http://a.invalid:1/{SUR}v1"}, "models": {}}
        }
    oc = write_opencode(tmp_path, "oc.json", json.dumps({"providers": providers}))
    err = _assert_bake_refusal(
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)]),
        capsys,
    )
    assert "oc.json" in err
    assert "surrogate" in err
    assert "Traceback" not in err
    assert config_path.read_text() == original
    _assert_no_temp_leftovers(tmp_path, ("config.toml", "oc.json"))
    assert calls == []


def test_bake_inline_table_destinations_refused_exit_2(tmp_path, capsys, monkeypatch):
    # destinations declared as an INLINE table (loader-valid) plus the
    # appended [gateway.destinations."<id>"] header = a TOML double
    # table declaration. The post-write verification gate must catch
    # the unloadable temp file BEFORE it replaces the original: exit 2
    # with the clean convention, original intact, zero temp leftovers.
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = tmp_path / "config.toml"
    original = (
        '[gateway]\ndestinations = { decl1 = { base_url = "http://d.invalid:1" } }\n'
    )
    config_path.write_text(original)
    oc = write_opencode(
        tmp_path,
        "oc.json",
        json.dumps(
            {
                "providers": {
                    "extra": {
                        "settings": {"baseURL": "http://inline.invalid:9/v1"},
                        "models": {},
                    }
                }
            }
        ),
    )
    err = _assert_bake_refusal(
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)]),
        capsys,
    )
    assert "Traceback" not in err
    assert config_path.read_text() == original
    _assert_no_temp_leftovers(tmp_path, ("config.toml", "oc.json"))
    assert calls == []


def test_bake_gate_catches_concurrent_table_edit(tmp_path, capsys, monkeypatch):
    # A concurrent editor adds a table between the merge's config read
    # and the snapshot read: the bake would append a SECOND declaration
    # of that table. The gate validates the temp file before replacing
    # anything: exit 2, the on-disk file (with the concurrent edit) is
    # NOT replaced, zero temp leftovers.
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = tmp_path / "config.toml"
    original = "[gateway]\n"
    config_path.write_text(original)
    oc = write_opencode(
        tmp_path,
        "oc.json",
        json.dumps(
            {
                "providers": {
                    "alpha": {
                        "settings": {"baseURL": "http://a.invalid:1/v1"},
                        "models": {},
                    }
                }
            }
        ),
    )

    concurrent = b'\n[gateway.destinations."alpha"]\nbase_url = "http://a.invalid:1"\n'
    real_read_bytes = Path.read_bytes
    raced: list[bool] = []

    def spy_read_bytes(self):
        data = real_read_bytes(self)
        if not raced and self == config_path:
            raced.append(True)
            # the editor's write lands AND the snapshot observes it
            data = data + concurrent
            self.write_bytes(data)
        return data

    monkeypatch.setattr(Path, "read_bytes", spy_read_bytes)
    err = _assert_bake_refusal(
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)]),
        capsys,
    )
    assert "Traceback" not in err
    # the on-disk file keeps the concurrent edit EXACTLY ONCE (the
    # bake's duplicate append was refused, not written)
    data = config_path.read_text()
    assert data.count('[gateway.destinations."alpha"]') == 1
    _assert_no_temp_leftovers(tmp_path, ("config.toml", "oc.json"))
    assert calls == []


def test_bake_buffered_pipe_failure_preserves_process_status(tmp_path):
    config = write_config(tmp_path)
    oc = write_opencode(tmp_path, "oc.json", FILE_B)
    reader, writer = os.pipe()
    os.close(reader)
    with os.fdopen(writer, "wb") as output:
        result = subprocess.run(  # noqa: S603 -- local module and fixture files
            [
                sys.executable,
                "-E",
                "-m",
                "reallms_gateway",
                "--config",
                str(config),
                "--merge-opencode-config",
                str(oc),
            ],
            cwd=Path(__file__).resolve().parents[1] / "src",
            stdout=output,
            stderr=subprocess.PIPE,
            timeout=10,
        )
    assert "alpha" in config.read_text()
    assert result.returncode == 0, result.stderr
    assert b"BrokenPipeError" not in result.stderr


def test_bake_closed_output_still_commits(tmp_path, monkeypatch):
    from reallms_gateway import __main__ as entry

    config = write_config(tmp_path)
    oc = write_opencode(tmp_path, "oc.json", FILE_B)
    closed = io.StringIO()
    closed.close()
    monkeypatch.setattr(sys, "stdout", closed)
    assert (
        entry.main(["--config", str(config), "--merge-opencode-config", str(oc)]) == 0
    )
    assert "alpha" in config.read_text()


def test_bake_broken_output_pipe_after_replace_still_commits(tmp_path, monkeypatch):
    # The replace is the COMMIT point: a broken output pipe DURING the
    # summary must not flip the exit code to the configuration-refusal 2
    # (which would tell the caller the file is unchanged). The bake has
    # already committed; the reporting failure is handled, not propagated.
    from reallms_gateway import __main__ as entry

    config_path = tmp_path / "config.toml"
    config_path.write_text("[gateway]\n")
    oc = write_opencode(
        tmp_path,
        "oc.json",
        json.dumps(
            {
                "providers": {
                    "alpha": {
                        "settings": {"baseURL": "http://a.invalid:1/v1"},
                        "models": {"m": {}},
                    }
                }
            }
        ),
    )

    stderr_lines: list[str] = []

    def broken_stdout_print(*args, file=None, **kwargs):
        # stdout is a broken pipe; stderr stays usable (the reviewer's
        # scenario: the summary write fails, the refusal message still
        # reaches stderr and the CLI exits 2).
        if file is None or file is sys.stdout:
            raise BrokenPipeError(32, "simulated broken output pipe")
        stderr_lines.append(" ".join(str(a) for a in args))

    monkeypatch.setattr("builtins.print", broken_stdout_print)
    rc = entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)])
    assert rc == 0, "a post-commit reporting failure must not exit 2"
    # the appended block is on disk (the bake committed)
    assert "alpha" in config_path.read_text()


def test_bake_nonascii_provider_name_ascii_output_does_not_raise(tmp_path, monkeypatch):
    # A non-ASCII provider name must not make the post-commit summary
    # raise on an output stream that cannot encode it (ASCII-only): the
    # bake still commits, the exit code stays 0, and the report is
    # re-emitted ASCII-safe instead of escaping as an uncaught error.
    from reallms_gateway import __main__ as entry

    provider = "ünicode-prov"
    config_path = tmp_path / "config.toml"
    config_path.write_text("[gateway]\n")
    oc = write_opencode(
        tmp_path,
        "oc.json",
        json.dumps(
            {
                "providers": {
                    provider: {
                        "settings": {"baseURL": "http://u.invalid:1/v1"},
                        "models": {"m": {}},
                    }
                }
            }
        ),
    )
    reported: list[str] = []

    def ascii_only_print(*args, **kwargs):
        text = " ".join(str(a) for a in args)
        text.encode("ascii")  # raises UnicodeEncodeError on non-ASCII
        reported.append(text)

    monkeypatch.setattr("builtins.print", ascii_only_print)
    rc = entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)])
    assert rc == 0, "an output-encoding failure must not raise or exit 2"
    # the bake committed: the provider block is on disk
    assert provider in config_path.read_text()
    # the report still landed, ASCII-safe (the raw name was escaped)
    assert reported, "the summary must still be emitted after encoding"
    assert provider not in reported[0]


def test_bake_dropped_provider_models_do_not_leak_into_sibling(
    tmp_path, capsys, monkeypatch
):
    # A provider DROPPED for a name collision AND a second provider
    # sharing the dropped provider's origin: the dropped provider's
    # models must NOT appear in the sibling's appended block (the
    # gateway config wins for the dropped name; the sibling keeps only
    # its own models), and the summary reports the collision as a DROP
    # - not as an anchor to the sibling.
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        '[gateway]\n\n[gateway.destinations.foo]\nbase_url = "http://foo.invalid:1"\n'
    )
    oc = write_opencode(
        tmp_path,
        "oc.json",
        json.dumps(
            {
                "providers": {
                    "foo": {
                        "settings": {"baseURL": "http://other.invalid:2/v1"},
                        "models": {"LEAK-model": {}},
                    },
                    "bar": {
                        "settings": {"baseURL": "http://other.invalid:2/v1"},
                        "models": {"bar-model": {}},
                    },
                }
            }
        ),
    )
    assert (
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)])
        == 0
    )
    data = config_path.read_text()
    # the dropped provider's models stay OUT of the sibling's block
    assert "LEAK-model" not in data
    assert 'models = ["bar-model"]' in data
    out = capsys.readouterr().out
    # the collision is reported as a DROP, not anchored to the sibling
    assert "name collision" in out
    assert "foo ->" not in out
    assert calls == []


@pytest.mark.parametrize("order", [("foo", "bar"), ("bar", "foo")])
def test_bake_sibling_collision_outcome_is_order_independent(
    tmp_path, capsys, monkeypatch, order
):
    # The gateway declares foo at one origin; imported providers foo and
    # bar share a DIFFERENT origin. The outcome must be IDENTICAL in
    # both provider orders: foo is dropped (name collision, gateway
    # config wins), bar is appended with ONLY its own models, and the
    # collision is reported. A declared-name conflict is applied BEFORE
    # any merge into a newly-added sibling, so reordering the providers
    # cannot change what is baked.
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        '[gateway]\n\n[gateway.destinations.foo]\nbase_url = "http://foo.invalid:1"\n'
    )
    by_name = {
        "foo": {
            "settings": {"baseURL": "http://other.invalid:2/v1"},
            "models": {"FOO-MODEL": {}},
        },
        "bar": {
            "settings": {"baseURL": "http://other.invalid:2/v1"},
            "models": {"bar-model": {}},
        },
    }
    ordered = {name: by_name[name] for name in order}
    oc = write_opencode(tmp_path, "oc.json", json.dumps({"providers": ordered}))
    assert (
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)])
        == 0
    )
    data = config_path.read_text()
    # the dropped provider's model never leaks into the sibling's block
    assert "FOO-MODEL" not in data
    assert 'models = ["bar-model"]' in data
    out = capsys.readouterr().out
    assert "name collision" in out
    assert "foo ->" not in out
    assert calls == []


def test_bake_same_origin_providers_one_block_first_seen_dedupe(
    tmp_path, capsys, monkeypatch
):
    # TWO providers sharing ONE origin with overlapping model ids:
    # ONE appended block, models deduped FIRST-SEEN (p1 [m2, m1] +
    # p2 [m1, m3] -> ["m2", "m1", "m3"]); the non-creator p2 is
    # reported anchored to the creator p1.
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = write_config(tmp_path)
    oc = write_opencode(
        tmp_path,
        "oc.json",
        json.dumps(
            {
                "providers": {
                    "p1": {
                        "settings": {"baseURL": "http://shared.invalid:1/v1"},
                        "models": {"m2": {}, "m1": {}},
                    },
                    "p2": {
                        "settings": {"baseURL": "http://shared.invalid:1/v1"},
                        "models": {"m1": {}, "m3": {}},
                    },
                }
            }
        ),
    )
    assert (
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)])
        == 0
    )
    data = config_path.read_text()
    # ONE block, deduped first-seen order
    assert data.count("[gateway.destinations.") == 1
    assert 'models = ["m2", "m1", "m3"]' in data
    out = capsys.readouterr().out
    assert "p2 -> p1" in out
    assert calls == []


def test_bake_completes_dangling_last_line(tmp_path, monkeypatch):
    # A config file NOT ending in a newline: the bake completes the
    # dangling line, the original prefix stays byte-identical, the
    # appended blocks are well-formed, and the file ends with a
    # newline.
    from reallms_gateway import __main__ as entry
    from reallms_gateway.config import load_config

    calls = _stub_uvicorn(monkeypatch)
    config_path = tmp_path / "config.toml"
    original = b"[gateway]\nport = 8083"  # dangling: no trailing newline
    config_path.write_bytes(original)
    oc = write_opencode(
        tmp_path,
        "oc.json",
        json.dumps(
            {
                "providers": {
                    "dl": {
                        "settings": {"baseURL": "http://dangle.invalid:7/v1"},
                        "models": {"dl-model": {}},
                    }
                }
            }
        ),
    )
    assert (
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)])
        == 0
    )
    data = config_path.read_bytes()
    # the original prefix is byte-identical
    assert data.startswith(original)
    # the dangling line is completed AND a blank line separates the
    # original content from the appended blocks
    appended = data[len(original) :]
    assert appended.startswith(b"\n\n")
    # well-formed: the file loads; the block carries the provider
    config = load_config(config_path)
    assert config.destinations["dl"].models == ("dl-model",)
    # the file ends with a newline
    assert data.endswith(b"\n")
    assert calls == []


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows has no POSIX file-mode bits"
)
def test_bake_preserves_config_file_mode(tmp_path, monkeypatch):
    # The temp file is created 0600 and os.replace carries that mode
    # onto the config - a bake must PRESERVE the original file's mode
    # (a 0644 config shared for reading stays 0644, not 0600).
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = tmp_path / "config.toml"
    config_path.write_text("[gateway]\n")
    config_path.chmod(0o644)
    oc = write_opencode(
        tmp_path,
        "oc.json",
        json.dumps(
            {
                "providers": {
                    "modecheck": {
                        "settings": {"baseURL": "http://mode.invalid:3/v1"},
                        "models": {},
                    }
                }
            }
        ),
    )
    assert (
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)])
        == 0
    )
    assert config_path.stat().st_mode & 0o777 == 0o644
    assert calls == []


@pytest.mark.skipif(
    sys.platform == "win32", reason="symlinks need admin or developer mode on Windows"
)
def test_bake_symlinked_config_updates_the_target(tmp_path, monkeypatch):
    # --config given through a symlink: the write resolves the link -
    # the link STAYS a symlink and the bake lands on its TARGET
    # (os.replace onto the link path would replace the symlink with a
    # regular file and leave the target untouched).
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    real = tmp_path / "real.toml"
    real.write_text("[gateway]\n")
    link = tmp_path / "config.toml"
    link.symlink_to(real)
    oc = write_opencode(
        tmp_path,
        "oc.json",
        json.dumps(
            {
                "providers": {
                    "symcheck": {
                        "settings": {"baseURL": "http://sym.invalid:4/v1"},
                        "models": {},
                    }
                }
            }
        ),
    )
    assert entry.main(["--config", str(link), "--merge-opencode-config", str(oc)]) == 0
    # the link is STILL a symlink; the TARGET carries the bake
    assert link.is_symlink()
    data = real.read_text()
    assert '[gateway.destinations."symcheck"]' in data
    # the link reads the updated target
    assert link.read_text() == data
    assert calls == []


# -- merge: providers -> first-class destinations ---------------------------------


def _dest(dest_id: str, base_url: str, priority=None):
    from reallms_gateway.gateway.registry import Destination

    return Destination(id=dest_id, base_url=base_url, priority=priority)


def test_merge_matching_origin_creates_no_duplicate():
    # Normalized origin matches a declared destination -> the provider
    # is ANCHORED to it (reported, no new destination, no appended
    # block in bake mode).
    from reallms_gateway.gateway.opencode import merge_providers

    result = merge_providers(
        [_dest("main", "http://main.invalid:8082")],
        {
            "opencode-main": {
                "base_url": "http://main.invalid:8082/v1",
                "models": {"m": {}},
            }
        },
    )
    assert result.destinations == ()
    assert result.merged_ids == ()
    assert result.warnings == ()


def test_merge_unmatched_provider_becomes_new_destination():
    # No origin match -> a new Destination (priority None, no key
    # file), appended in merge order AFTER declared destinations.
    from reallms_gateway.gateway.opencode import merge_providers

    result = merge_providers(
        [],
        {
            "extra": {"base_url": "http://extra.invalid:1/v1", "models": {"m": {}}},
        },
    )
    assert result.merged_ids == ("extra",)
    assert result.warnings == ()
    assert len(result.destinations) == 1
    dest = result.destinations[0]
    assert dest.id == "extra"
    assert dest.base_url == "http://extra.invalid:1"  # normalized origin
    assert dest.priority is None
    assert dest.api_key_file is None


def test_merge_skips_provider_without_base_url():
    # Providers without a base URL stay non-candidates (skipped).
    from reallms_gateway.gateway.opencode import merge_providers

    result = merge_providers(
        [],
        {
            "static": {"base_url": None, "models": {"m": {}}},
        },
    )
    assert result.destinations == ()
    assert result.merged_ids == ()
    assert result.warnings == ()


def test_merge_appends_in_provider_order():
    # Merge order = provider dict order (deterministic).
    from reallms_gateway.gateway.opencode import merge_providers

    result = merge_providers(
        [],
        {
            "p-a": {"base_url": "http://a.invalid:1/v1", "models": {}},
            "p-b": {"base_url": "http://b.invalid:2/v1", "models": {}},
            "p-c": {"base_url": "http://c.invalid:3/v1", "models": {}},
        },
    )
    assert result.merged_ids == ("p-a", "p-b", "p-c")
    assert [d.base_url for d in result.destinations] == [
        "http://a.invalid:1",
        "http://b.invalid:2",
        "http://c.invalid:3",
    ]


def test_merge_name_collision_gateway_config_wins_with_warning():
    # Provider name == a declared destination id with a DIFFERENT
    # base URL -> the gateway config WINS (no new destination) + a
    # WARNING in the result (disclosure-visible, NOT fail-fast).
    from reallms_gateway.gateway.opencode import merge_providers

    result = merge_providers(
        [_dest("alpha", "http://alpha.invalid:1")],
        {"alpha": {"base_url": "http://other.invalid:2/v1", "models": {}}},
    )
    assert result.destinations == ()
    assert result.merged_ids == ()
    assert len(result.warnings) == 1
    assert "alpha" in result.warnings[0]
    # the dropped provider is recorded so the caller can keep it out of
    # the ingestion handed to the registry (its origin matches no
    # declared destination)
    assert result.dropped == ("alpha",)


def test_merge_origin_match_beats_name_collision():
    # Branch order: an origin match attaches (no duplicate, no
    # warning) even when the provider name collides with ANOTHER
    # declared destination id.
    from reallms_gateway.gateway.opencode import merge_providers

    result = merge_providers(
        [
            _dest("alpha", "http://alpha.invalid:1"),
            _dest("beta", "http://beta.invalid:2"),
        ],
        {"beta": {"base_url": "http://alpha.invalid:1/v1", "models": {}}},
    )
    assert result.destinations == ()
    assert result.merged_ids == ()
    assert result.warnings == ()
    assert result.dropped == ()


def test_bake_refusal_redacts_credentials(tmp_path, capsys, monkeypatch):
    # Converted from the reload fail-safe coverage: a provider URL
    # carrying embedded credentials is refused (exit 2) and the
    # credential material is NEVER echoed into the refusal message
    # (the redacted origin still appears); the config file is intact.
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = write_config(tmp_path)
    oc = write_opencode(
        tmp_path,
        "oc.json",
        json.dumps(
            {
                "providers": {
                    "bad": {
                        "settings": {"baseURL": "http://u:pw@h.invalid:1/v1"},
                        "models": {},
                    }
                }
            }
        ),
    )
    err = _assert_bake_refusal(
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)]),
        capsys,
    )
    assert "u:pw" not in err
    assert "h.invalid:1" in err
    assert config_path.read_text() == "[gateway]\n"
    assert calls == []


def _assert_bake_refuses_malformed_models(
    tmp_path, capsys, monkeypatch, models_spec: str
):
    """A provider model spec that is malformed JSONC: the bake exits 2
    with the config file byte-identical and no temp leftovers."""
    from reallms_gateway import __main__ as entry

    calls = _stub_uvicorn(monkeypatch)
    config_path = write_config(tmp_path)
    before = config_path.read_bytes()
    oc = write_opencode(
        tmp_path,
        "oc.json",
        '{"providers": {"foo": {"settings": {"baseURL": "http://foo.invalid:1/v1"},'
        ' "models": ' + models_spec + "}}}",
    )
    _assert_bake_refusal(
        entry.main(["--config", str(config_path), "--merge-opencode-config", str(oc)]),
        capsys,
    )
    assert config_path.read_bytes() == before
    _assert_no_temp_leftovers(tmp_path, ("config.toml", "oc.json"))
    assert calls == []


def test_bake_refuses_comma_only_object_model_spec(tmp_path, capsys, monkeypatch):
    # A malformed JSONC construct (an object containing only a comma)
    # as a provider's model specification is refused: exit 2, the
    # configuration file keeps its EXACT original bytes, and no
    # appended block is written (the parser must not silently repair
    # the malformed object into an empty one).
    _assert_bake_refuses_malformed_models(tmp_path, capsys, monkeypatch, '{"m": {,}}')


def test_bake_refuses_block_comment_between_digits(tmp_path, capsys, monkeypatch):
    # A block comment between two digits is refused. The digits sit in
    # a context hint: joined into one number (12) the input would be a
    # valid-but-wrong hint and bake silently succeeded. The comment
    # becomes whitespace instead, the digits stay separate tokens, and
    # the malformed input exits 2 with the file untouched.
    _assert_bake_refuses_malformed_models(
        tmp_path,
        capsys,
        monkeypatch,
        '{"m": {"limit": {"context": 1/*x*/2}}}',
    )


def test_merge_url_with_path_normalizes_to_origin_with_warning():
    # A path-carrying provider baseURL normalizes to the ORIGIN
    # (consistent with declared destinations) + a WARNING.
    from reallms_gateway.gateway.opencode import merge_providers

    result = merge_providers(
        [],
        {
            "p": {"base_url": "http://p.invalid:1/api/v1", "models": {}},
        },
    )
    assert len(result.destinations) == 1
    assert result.destinations[0].base_url == "http://p.invalid:1"
    assert len(result.warnings) == 1
    assert "p.invalid:1" in result.warnings[0]


def test_merge_path_warning_omits_the_raw_path():
    # A nonstandard provider path must NOT appear verbatim in the
    # import warning. The warning names the field and the reason and
    # carries only the safe normalized origin (a query/fragment/path
    # marker in the URL is dropped by origin normalization, so the
    # warning must not echo it).
    from reallms_gateway.gateway.opencode import merge_providers

    result = merge_providers(
        [],
        {
            "p": {"base_url": "http://p.invalid:1/MARKER-PATH-SEGMENT", "models": {}},
        },
    )
    assert len(result.warnings) == 1
    assert "MARKER-PATH-SEGMENT" not in result.warnings[0]
    # the safe normalized origin is still reported
    assert "http://p.invalid:1" in result.warnings[0]


def test_merge_same_origin_providers_become_one_destination():
    # candidate identity rule survives the merge: two providers sharing
    # an unknown origin become ONE destination (the second provider is
    # anchored to the creator; in bake mode both contribute their
    # models to the single appended block).
    from reallms_gateway.gateway.opencode import merge_providers

    result = merge_providers(
        [],
        {
            "p1": {"base_url": "http://x.invalid:1/v1", "models": {}},
            "p2": {"base_url": "http://x.invalid:1/v1", "models": {}},
        },
    )
    assert result.merged_ids == ("p1",)
    assert len(result.destinations) == 1


@pytest.mark.parametrize(
    "providers",
    [
        {"": {"base_url": "http://x.invalid:1/v1", "models": {}}},
        {"p": {"base_url": "http://u:pw@x.invalid:1/v1", "models": {}}},
    ],
)
def test_merge_destination_construction_failure_propagates(providers):
    # Fail fast - a Destination construction failure (invalid id,
    # invalid URL) propagates; the merge never swallows it.
    from reallms_gateway.gateway.opencode import merge_providers
    from reallms_gateway.gateway.registry import RegistryError

    with pytest.raises(RegistryError):
        merge_providers([], providers)


def test_merged_destination_request_url_is_origin_v1_root():
    # The fallback request_url class (path-keeping) is extinct - a
    # merged candidate's request_url is ALWAYS origin + /v1 (the
    # ingested path is dropped at merge, never doubled).
    from reallms_gateway.gateway.opencode import merge_providers
    from reallms_gateway.gateway.registry import DestinationRegistry

    providers = {"p": {"base_url": "http://p.invalid:1/openai/v1", "models": {"m": {}}}}
    result = merge_providers([], providers)
    reg = DestinationRegistry(result.destinations)
    reg.update_models("http://p.invalid:1", {"m": {}})
    candidates = reg.select_candidates("m", {})
    assert len(candidates) == 1
    assert candidates[0].request_url == "http://p.invalid:1/v1"
    assert candidates[0].request_url.count("/v1") == 1


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"providers": []},
        {"providers": {"p": []}},
        {"providers": {"": {}}},
        {"providers": {"p": {"settings": []}}},
        {"providers": {"p": {"settings": {"baseURL": 1}}}},
        {"providers": {"p": {"settings": {"baseURL": ""}}}},
        {"providers": {"p": {"models": []}}},
        {"providers": {"p": {"models": {"": {}}}}},
        {"providers": {"p": {"models": {"m": []}}}},
    ],
)
def test_opencode_wrong_type_branches_are_config_errors(tmp_path, payload):
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    path = tmp_path / "opencode.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ConfigError):
        ingest_opencode_configs([path])


@pytest.mark.parametrize("context", [True, "1000", 0, -1, 1.5])
def test_opencode_wrong_type_context_hint_is_ignored(tmp_path, context):
    from reallms_gateway.gateway.opencode import ingest_opencode_configs

    payload = {
        "providers": {
            "p": {
                "models": {
                    "m": {
                        "limit": {"context": context},
                        "capabilities": {"reasoning": {"supported": "yes"}},
                    }
                }
            }
        }
    }
    path = tmp_path / "opencode.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert ingest_opencode_configs([path])["p"]["models"]["m"] == {}
