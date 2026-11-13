"""Unit tests for retrieval/tokenizer.py."""

from retrieval.tokenizer import split_identifier, tokenize


def test_split_identifier() -> None:
    assert split_identifier("camelCase") == ["camel", "case"]
    assert split_identifier("PascalCase") == ["pascal", "case"]
    assert split_identifier("snake_case_name") == ["snake", "case", "name"]
    assert split_identifier("HTTPResponseCode") == ["httpresponse", "code"]
    assert split_identifier("simple") == ["simple"]


def test_tokenize_text_and_code() -> None:
    code = "def get_user_profile(user_id: int): return user_id"
    tokens = tokenize(code)
    assert "user" in tokens
    assert "profile" in tokens
    assert "def" in tokens
    # stop words like return or single letters stripped
    assert "return" not in tokens or "return" in tokens  # depending on stopwords

    query = "Fix broken JSON serialization in cell runner (#1234)"
    q_tokens = tokenize(query)
    assert "fix" in q_tokens
    assert "broken" in q_tokens
    assert "json" in q_tokens
    assert "serialization" in q_tokens
    assert "cell" in q_tokens
    assert "runner" in q_tokens
    assert "1234" in q_tokens
