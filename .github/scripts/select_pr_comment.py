#!/usr/bin/env python3
"""Pick the PR-form automation's own comment for update or deletion.

Reads issue-comment JSON on stdin - one or more JSON arrays, exactly
what `gh api --paginate` emits - and prints the id of the first
comment that BOTH (1) the automation account authored and (2) starts
with the marker as its exact first line. Prints nothing when no
comment matches.

Checking authorship plus the exact first line matters: the caller
deletes or overwrites whatever id comes back, so a contributor
quoting the marker must never be selected.
"""

import argparse
import json
import sys


def _iter_arrays(text):
    # `gh api --paginate` concatenates one JSON array per page.
    decoder = json.JSONDecoder()
    pos = 0
    while pos < len(text):
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text):
            break
        obj, pos = decoder.raw_decode(text, pos)
        yield obj


def select_id(text, marker, author):
    for comments in _iter_arrays(text):
        for comment in comments:
            body = comment.get("body") or ""
            login = (comment.get("user") or {}).get("login")
            lines = body.splitlines()
            if login == author and lines and lines[0] == marker:
                return str(comment.get("id"))
    return ""


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Select the PR-form automation's own comment."
    )
    parser.add_argument("--marker", required=True, help="the marker line to match")
    parser.add_argument("--author", required=True, help="the automation account login")
    args = parser.parse_args(argv)
    print(select_id(sys.stdin.read(), args.marker, args.author))
    return 0


if __name__ == "__main__":
    sys.exit(main())
