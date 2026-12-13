from hybrid_search.snippets import make_snippet


def test_short_body_is_returned_unchanged() -> None:
    assert make_snippet("Short text", "short") == "Short text"


def test_long_body_is_centred_on_first_query_token() -> None:
    body = "alpha " * 100 + "pgvector cosine distance " + "omega " * 100
    snippet = make_snippet(body, "cosine distance", max_chars=80)
    assert "pgvector cosine distance" in snippet
    assert snippet.startswith("...")
    assert snippet.endswith("...")


def test_long_body_without_query_match_is_truncated() -> None:
    body = "alpha " * 100
    snippet = make_snippet(body, "pgvector", max_chars=40)
    assert len(snippet) <= 43
    assert snippet.endswith("...")
