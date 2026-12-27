"""jsonc tests: minimal stdlib-only JSONC parsing.

Covers: ``//`` line comments, ``/* */`` block comments (string-aware:
markers inside string literals must NOT be stripped), trailing commas,
escaped quotes, and malformed input (unterminated comment/string) as
precise errors.
"""

from __future__ import annotations

import pytest

from reallms_gateway.gateway.jsonc import JsoncError, loads


def test_plain_json_passes_through():
    assert loads('{"a": 1, "b": [true, null, "x"]}') == {"a": 1, "b": [True, None, "x"]}


def test_line_comments_stripped():
    text = '// leading\n{"a": 1} // trailing\n/* not here */'
    assert loads(text) == {"a": 1}


def test_line_comment_at_end_without_newline():
    assert loads('{"a": 1} //') == {"a": 1}


def test_block_comments_stripped_single_and_multiline():
    text = '{ /* one */ "a": 1, /* two\n  still comment\n  three */ }'
    assert loads(text) == {"a": 1}


def test_trailing_commas_allowed():
    assert loads('{"a": 1, "b": [2, 3,],}') == {"a": 1, "b": [2, 3]}


def test_trailing_comma_with_comment_before_closer():
    text = '{"a": 1, // note\n "b": [2,] /* x */ ,}'
    assert loads(text) == {"a": 1, "b": [2]}


def test_comment_markers_inside_strings_preserved():
    assert loads('{"url": "http://example.invalid:8082/v1"}') == {
        "url": "http://example.invalid:8082/v1"
    }
    assert loads('{"a": "b//c"}') == {"a": "b//c"}
    assert loads('{"a": "x/*y*/z"}') == {"a": "x/*y*/z"}


def test_trailing_comma_inside_string_preserved():
    assert loads('{"a": "1,}", "b": 2}') == {"a": "1,}", "b": 2}


def test_escaped_quote_does_not_end_string():
    # JSON value is: he said "//" ok — the escaped quotes keep the
    # comment markers inside the string literal.
    assert loads(r'{"a": "he said \"//\" ok"}') == {"a": 'he said "//" ok'}
    # A trailing escaped backslash must not swallow the closing quote.
    assert loads(r'{"a": "q\\", "b": 2}') == {"a": "q\\", "b": 2}


def test_unterminated_block_comment_is_error():
    with pytest.raises(JsoncError, match="line 1"):
        loads('{"a": 1} /* forever')


def test_unterminated_string_is_error():
    with pytest.raises(JsoncError, match="line 2"):
        loads('{"a": 1,\n"b": "open string')


def test_malformed_json_is_error():
    with pytest.raises(ValueError):
        loads('{"a": }')


def test_empty_and_whitespace_input_errors():
    with pytest.raises(ValueError):
        loads("")


def test_comma_only_object_is_malformed_not_repaired():
    # An object containing only a comma is malformed JSONC. The parser
    # must NOT silently repair it into an empty object.
    with pytest.raises(ValueError):
        loads("{,}")


def test_block_comment_between_digits_does_not_join_them():
    # A block comment between two digits must not fuse them into one
    # number: the comment becomes whitespace, so the digits stay
    # separate tokens and the input is malformed.
    with pytest.raises(ValueError):
        loads("1/*x*/2")


def test_removed_comments_preserve_line_boundaries():
    # A multi-line block comment becomes whitespace that keeps line
    # boundaries: a malformed token after it is reported at its true
    # line, not shifted up by the comment's dropped internal newlines.
    text = '{\n  /* block\n     comment */\n  "b": 1 2\n}'
    with pytest.raises(ValueError) as excinfo:
        loads(text)
    assert "line 4" in str(excinfo.value)
