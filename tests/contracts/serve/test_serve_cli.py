import runpy
import sys
from pathlib import Path

import pytest

from reallms_gateway.__main__ import main


def test_main_fails_fast_for_config_without_gateway_section(tmp_path, capsys):
    config_path = tmp_path / "empty.toml"
    config_path.write_text("", encoding="utf-8", newline="\n")

    results = [main(["--config", str(config_path)]) for _ in range(2)]

    captured = capsys.readouterr()
    assert results == [2, 2]
    assert captured.out == ""
    assert captured.err == (
        "configuration error: missing required [gateway] section\n"
        "configuration error: missing required [gateway] section\n"
    )


def test_module_entrypoint_reports_missing_config_and_exits_two(tmp_path, capsys):
    config_path = tmp_path / "missing.toml"
    project_root = Path(__file__).parents[3]
    entry_path = project_root / "src" / "reallms_gateway" / "__main__.py"
    previous_argv = sys.argv
    sys.argv = [str(entry_path), "--config", str(config_path)]
    try:
        with pytest.raises(SystemExit) as exc_info:
            runpy.run_path(str(entry_path), run_name="__main__")
    finally:
        sys.argv = previous_argv

    captured = capsys.readouterr()
    assert exc_info.value.code == 2
    assert captured.out == ""
    assert captured.err == (
        f"configuration error: config file not found: {config_path}\n"
    )
