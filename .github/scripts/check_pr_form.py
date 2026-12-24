#!/usr/bin/env python3
"""Check that a pull-request body fills the pull-request template.

Required headings and placeholder lines are derived from the template
itself, so adding a section to the template enforces it automatically.
"""

import argparse
import re
import sys
from pathlib import Path

# A template section heading; the heading text follows "## ".
_HEADING = re.compile(r"^## ")
# A fill-in placeholder: the whole line is a bracketed prompt.
_PLACEHOLDER = re.compile(r"^\[.*\]$")
# HTML comments, possibly spanning several lines.
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def _required_headings(template):
    return [line.strip() for line in template.splitlines() if _HEADING.match(line)]


def _placeholder_lines(template):
    return [line.strip() for line in template.splitlines() if _PLACEHOLDER.match(line)]


def _normalize(text):
    # Comments carry no author content; collapse whitespace so formatting
    # differences do not hide an untouched-template paste.
    return " ".join(_COMMENT.sub("", text).split())


def check(body, template):
    findings = []
    if not body.strip():
        findings.append("empty body")
        return findings
    body_lines = [line.strip() for line in body.splitlines()]
    for heading in _required_headings(template):
        if heading not in body_lines:
            findings.append(f"missing section: {heading}")
    for placeholder in _placeholder_lines(template):
        if placeholder in body_lines:
            findings.append(f"placeholder text left behind: {placeholder}")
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
