"""Tests for the PR-form comment selector (.github/scripts/select_pr_comment.py)."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github" / "scripts" / "select_pr_comment.py"

MARKER = "<!-- pr-form-check -->"
BOT = "github-actions[bot]"


def load_selector():
    spec = importlib.util.spec_from_file_location("select_pr_comment", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bot_comment(comment_id, body):
    return {"id": comment_id, "user": {"login": BOT}, "body": body}


def _select(selector, text):
    return selector.select_id(text, MARKER, BOT)


def test_quoted_marker_before_genuine_comment_selects_the_bot_comment():
    # The attack: a contributor quotes the marker before the automation
    # ever commented. An author-less selector picks the contributor's id,
    # and the workflow then deletes or overwrites that comment.
    selector = load_selector()
    contributor = {
        "id": 111,
        "user": {"login": "contributor"},
        "body": "Quoting for reference:\n" + MARKER + "\nThe findings look wrong.",
    }
    genuine = _bot_comment(222, MARKER + "\n\nmissing section: ## Tests")
    text = json.dumps([contributor, genuine])
    assert _select(selector, text) == "222"


def test_genuine_comment_selected():
    selector = load_selector()
    genuine = _bot_comment(333, MARKER + "\n\nmissing section: ## Docs")
    assert _select(selector, json.dumps([genuine])) == "333"


def test_marker_not_first_line_never_matches():
    # The workflow always writes the marker as the first line; a body
    # that merely contains it later is not the automation's comment.
    selector = load_selector()
    spoof = _bot_comment(444, "See below:\n" + MARKER)
    assert _select(selector, json.dumps([spoof])) == ""


def test_contributor_first_line_marker_never_matches():
    selector = load_selector()
    impostor = {
        "id": 555,
        "user": {"login": "contributor"},
        "body": MARKER + "\nlook at this",
    }
    assert _select(selector, json.dumps([impostor])) == ""


def test_no_comments():
    selector = load_selector()
    assert _select(selector, "[]") == ""
    assert _select(selector, "") == ""


def test_paginated_pages_are_all_searched():
    # `gh api --paginate` concatenates one JSON array per page.
    selector = load_selector()
    page1 = json.dumps([{"id": 666, "user": {"login": "contributor"}, "body": "chat"}])
    page2 = json.dumps([_bot_comment(777, MARKER + "\n\nfinding")])
    assert _select(selector, page1 + "\n" + page2) == "777"
