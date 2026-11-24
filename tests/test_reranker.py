"""Unit tests for retrieval/reranker.py."""

import sys
from unittest.mock import MagicMock, patch

import pytest

from retrieval.chunking import CodeChunk
from retrieval.reranker import CrossEncoderReranker, MockReranker, Reranker, ScoredChunk


def make_chunk(chunk_id: str, content: str) -> CodeChunk:
    return CodeChunk(
        chunk_id=chunk_id,
        path="marimo/core.py",
        start_line=1,
        end_line=10,
        content=content,
        kind="function",
    )


def test_protocol_conformance() -> None:
    mock_reranker = MockReranker()
    assert isinstance(mock_reranker, Reranker)
    cross_reranker = CrossEncoderReranker()
    assert isinstance(cross_reranker, Reranker)


def test_mock_reranker_term_overlap() -> None:
    c1 = make_chunk("c1", "def parse_ast_tree(node): pass")
    c2 = make_chunk("c2", "def calculate_loss(y_true, y_pred): pass")
    c3 = make_chunk("c3", "def parse_yaml_file(path): pass")

    reranker = MockReranker()
    results = reranker.rerank("parse ast tree", [c1, c2, c3], top_k=2)

    assert len(results) == 2
    assert isinstance(results[0], ScoredChunk)
    # c1 has 3 overlapping terms ('parse', 'ast', 'tree')
    assert results[0].chunk.chunk_id == "c1"
    assert results[0].score == 3.0
    # c3 has 1 overlapping term ('parse')
    assert results[1].chunk.chunk_id == "c3"
    assert results[1].score == 1.0


def test_mock_reranker_fixed_scores_and_multiplier() -> None:
    c1 = make_chunk("c1", "content one")
    c2 = make_chunk("c2", "content two")

    reranker = MockReranker(fixed_scores={"c1": 9.5, "c2": 2.0}, score_multiplier=2.0)
    results = reranker.rerank("query", [c2, c1], top_k=5)
    assert len(results) == 2
    assert results[0].chunk.chunk_id == "c1"
    assert results[0].score == 9.5
    assert results[1].chunk.chunk_id == "c2"
    assert results[1].score == 2.0


def test_mock_reranker_empty_or_zero_top_k() -> None:
    reranker = MockReranker()
    assert reranker.rerank("query", [], top_k=5) == []
    c1 = make_chunk("c1", "some content")
    assert reranker.rerank("query", [c1], top_k=0) == []
    assert reranker.rerank("query", [c1], top_k=-1) == []


def test_cross_encoder_custom_score_fn() -> None:
    c1 = make_chunk("c1", "alpha")
    c2 = make_chunk("c2", "beta")

    # Custom score function assigns static scores
    def mock_score(pairs: list[tuple[str, str]]) -> list[float]:
        return [0.1 if "alpha" in doc else 0.9 for _, doc in pairs]

    reranker = CrossEncoderReranker(score_fn=mock_score)
    results = reranker.rerank("test query", [c1, c2], top_k=2)

    assert len(results) == 2
    assert results[0].chunk.chunk_id == "c2"
    assert results[0].score == 0.9
    assert results[1].chunk.chunk_id == "c1"
    assert results[1].score == 0.1


def test_cross_encoder_empty_inputs() -> None:
    reranker = CrossEncoderReranker()
    assert reranker.score_pairs([]) == []
    assert reranker.rerank("query", [], top_k=5) == []
    c1 = make_chunk("c1", "content")
    assert reranker.rerank("query", [c1], top_k=0) == []


def test_cross_encoder_missing_library_raises() -> None:
    reranker = CrossEncoderReranker()
    with patch.dict(sys.modules, {"sentence_transformers": None}), pytest.raises(
        ImportError, match="sentence-transformers is required"
    ):
        reranker.rerank("query", [make_chunk("c1", "content")])


def test_cross_encoder_with_mocked_model() -> None:
    c1 = make_chunk("c1", "hello world")
    c2 = make_chunk("c2", "foo bar")

    mock_model_cls = MagicMock()
    mock_instance = MagicMock()
    mock_instance.predict.return_value = [0.85, 0.42]
    mock_model_cls.return_value = mock_instance

    mock_sentence_transformers = MagicMock()
    mock_sentence_transformers.CrossEncoder = mock_model_cls

    with patch.dict(sys.modules, {"sentence_transformers": mock_sentence_transformers}):
        reranker = CrossEncoderReranker(model_name="test-model", device="cpu")
        results = reranker.rerank("greeting", [c1, c2], top_k=2)

        mock_model_cls.assert_called_once_with("test-model", device="cpu")
        mock_instance.predict.assert_called_once_with([("greeting", "hello world"), ("greeting", "foo bar")])
        assert len(results) == 2
        assert results[0].chunk.chunk_id == "c1"
        assert results[0].score == 0.85
        assert results[1].chunk.chunk_id == "c2"
        assert results[1].score == 0.42
