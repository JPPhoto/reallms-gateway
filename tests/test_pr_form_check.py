"""Tests for the PR-form checker (.github/scripts/check_pr_form.py)."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github" / "scripts" / "check_pr_form.py"
TEMPLATE = ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md"


def load_checker():
    spec = importlib.util.spec_from_file_location("check_pr_form", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def checker():
    return load_checker()


def _run(checker, tmp_path, capsys, body, template=TEMPLATE):
    body_file = tmp_path / "body.md"
    body_file.write_text(body, encoding="utf-8")
    code = checker.main(["--body", str(body_file), "--template", str(template)])
    return code, capsys.readouterr().out


# A body that fills every template section with real content and checks
# every checklist box - the shape the checker must accept.
GOOD_BODY = """## Summary

This PR adds a CI check that enforces the pull-request template.

## Motivation

GitHub cannot require template sections natively, so incomplete PR
descriptions slip through. The check makes the template binding.

## Tests

New pytest module covers the checker: pass case, missing headings,
untouched template, retained placeholder, template self-sync, empty body.
The full suite and the duplication gate pass.

- [x] Added or updated tests for the behavioral change
- [x] `pytest -q` passes locally
- [x] The `jscpd` duplication gate passes (0 clones)
- [x] Every tracked file ends with a trailing newline

## Docs

- [x] Updated README / `config.example.toml` if behavior or configuration
      changed

## Checklist

- [x] Branch is from `main`
- [x] No new runtime dependency added (or one was proposed in an issue first)
- [x] The public face is still the two OpenAI endpoints (no backend
      management routes)
- [x] CI is green
"""

# Freeform prose with no headings at all - the shape an incomplete PR
# description actually has.
PROSE_BODY = """I rewrote the upstream relay so streamed responses are forwarded
chunk by chunk instead of being buffered. The old path stalled large
responses; this one does not. I ran the gateway against a fake backend
and the streaming tests still pass.
"""


def test_well_formed_body_passes(checker, tmp_path, capsys):
    code, out = _run(checker, tmp_path, capsys, GOOD_BODY)
    assert code == 0
    assert out == ""


def test_prose_body_fails_per_missing_heading(checker, tmp_path, capsys):
    code, out = _run(checker, tmp_path, capsys, PROSE_BODY)
    assert code == 1
    assert out.splitlines() == [
        "missing section: ## Summary",
        "missing section: ## Motivation",
        "missing section: ## Tests",
        "missing section: ## Docs",
        "missing section: ## Checklist",
    ]


def test_untouched_template_fails(checker, tmp_path, capsys):
    template = TEMPLATE.read_text(encoding="utf-8")
    code, out = _run(checker, tmp_path, capsys, template)
    assert code == 1
    assert "body is the untouched template" in out.splitlines()


def test_retained_placeholder_fails(checker, tmp_path, capsys):
    body = GOOD_BODY.replace(
        "This PR adds a CI check that enforces the pull-request template.",
        "[What does this PR change, in one or two sentences?]",
    )
    code, out = _run(checker, tmp_path, capsys, body)
    assert code == 1
    findings = out.splitlines()
    assert (
        "placeholder text left behind: "
        "[What does this PR change, in one or two sentences?]"
    ) in findings
    assert not any(f.startswith("missing section:") for f in findings)


def test_template_self_sync(checker, tmp_path, capsys):
    template = tmp_path / "template.md"
    template.write_text(
        TEMPLATE.read_text(encoding="utf-8") + "\n## New Section\n\n[Why?]\n",
        encoding="utf-8",
    )
    # A body that filled the original template now misses the new section.
    code, out = _run(checker, tmp_path, capsys, GOOD_BODY, template=template)
    assert code == 1
    assert "missing section: ## New Section" in out.splitlines()
    # Filling the new section makes the same template pass again.
    body = GOOD_BODY + "\n## New Section\n\nBecause the template grew.\n"
    code, out = _run(checker, tmp_path, capsys, body, template=template)
    assert code == 0


def test_motivation_instructions_are_not_an_answer(checker):
    template = TEMPLATE.read_text(encoding="utf-8")
    body = template.replace("[Why is this change needed? Describe the use case.]", "")
    assert "empty section: ## Motivation" in checker.check(body, template)


def test_empty_body_fails(checker, tmp_path, capsys):
    for body in ("", "   \n\n  \t "):
        code, out = _run(checker, tmp_path, capsys, body)
        assert code == 1
        assert "empty body" in out.splitlines()


def test_headings_only_body_fails(checker, tmp_path, capsys):
    # A body of only the five headings carries no answers; the old
    # checker accepted it because every heading was present and no
    # single-line placeholder matched verbatim.
    body = "## Summary\n\n## Motivation\n\n## Tests\n\n## Docs\n\n## Checklist\n"
    code, out = _run(checker, tmp_path, capsys, body)
    assert code == 1
    findings = out.splitlines()
    assert "empty section: ## Summary" in findings
    assert "empty section: ## Motivation" in findings
    assert "empty section: ## Tests" in findings
    # Checklist-only sections keep their purpose: boxes, not prose.
    assert not any("Docs" in f or "Checklist" in f for f in findings)


def test_partially_filled_template_fails_on_multiline_prompt(checker, tmp_path, capsys):
    # The template's Tests prompt spans three lines, so the old
    # single-line placeholder pattern never matched it; replacing just
    # Summary and Motivation used to pass the check.
    template = TEMPLATE.read_text(encoding="utf-8")
    body = template.replace(
        "[What does this PR change, in one or two sentences?]",
        "This PR fixes the streaming relay.",
    ).replace(
        "[Why is this change needed? Describe the use case.]",
        "Large responses used to stall.",
    )
    code, out = _run(checker, tmp_path, capsys, body)
    assert code == 1
    findings = out.splitlines()
    assert any(f.startswith("placeholder text left behind:") for f in findings)
    assert not any("Docs" in f or "Checklist" in f for f in findings)
