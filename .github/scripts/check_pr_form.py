#!/usr/bin/env python3
"""Check that a pull-request body fills the pull-request template.

Required headings, prose prompts, and checklist sections are derived
from the template itself, so adding a section to the template
enforces it automatically.
"""

import argparse
import re
import sys
from pathlib import Path

# A template section heading; the heading text follows "## ".
_HEADING = re.compile(r"^## ")
# A bracketed fill-in prompt, which may span several lines.
_PROMPT = re.compile(r"\[.*?\]", re.DOTALL)
# A checklist item line; checklist items are not prose answers.
_CHECKBOX = re.compile(r"^\s*- \[[ xX]\]")
# HTML comments, possibly spanning several lines.
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def _sections(text):
    """Map each "## " heading to the lines under it, in file order."""
    sections = {}
    current = None
    for line in text.splitlines():
        if _HEADING.match(line):
            current = line.strip()
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    return sections


def _prose_lines(lines):
    return [line for line in lines if line.strip() and not _CHECKBOX.match(line)]


def _prompts(lines):
    """The bracketed fill-in prompts in a section, whitespace-normalized.

    Checklist lines are dropped first: their "[ ]" boxes are not prompts.
    """
    text = "\n".join(line for line in lines if not _CHECKBOX.match(line))
    return [" ".join(match.group(0).split()) for match in _PROMPT.finditer(text)]


def _normalize(text):
    # Comments carry no author content; collapse whitespace so formatting
    # differences do not hide an untouched-template paste.
    return " ".join(_COMMENT.sub("", text).split())


def check(body, template):
    findings = []
    if not body.strip():
        findings.append("empty body")
        return findings
    body_sections = _sections(_COMMENT.sub("", body))
    template_sections = _sections(_COMMENT.sub("", template))
    for heading, template_lines in template_sections.items():
        prompts = _prompts(template_lines)
        if heading not in body_sections:
            findings.append(f"missing section: {heading}")
            continue
        if not prompts:
            # Checklist-only section: its purpose is the checkboxes,
            # not prose; nothing to enforce here.
            continue
        answer = " ".join(_prose_lines(body_sections[heading]))
        answer = " ".join(answer.split())
        if not answer:
            findings.append(f"empty section: {heading}")
            continue
        for prompt in prompts:
            if prompt in answer:
                findings.append(f"placeholder text left behind: {prompt}")
    if _normalize(body) == _normalize(template):
        findings.append("body is the untouched template")
    return findings


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Check a PR body against the pull-request template."
    )
    parser.add_argument("--body", required=True, help="file holding the PR body")
    parser.add_argument("--template", required=True, help="template file")
    args = parser.parse_args(argv)
    try:
        body = Path(args.body).read_text(encoding="utf-8")
        template = Path(args.template).read_text(encoding="utf-8")
    except OSError as exc:
        print(f"error: cannot read input: {exc}", file=sys.stderr)
        return 2
    findings = check(body, template)
    for finding in findings:
        print(finding)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
