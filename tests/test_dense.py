"""Unit tests for retrieval/dense.py."""

import math
import sys
from unittest.mock import MagicMock, patch

import pytest

from retrieval.dense import MockVectorEncoder, SentenceTransformerEncoder
from retrieval.hybrid import VectorEncoder


def test_protocol_conformance() -> None:
    mock_enc: VectorEncoder = MockVectorEncoder()
    assert callable(mock_enc.embed_query)
    assert callable(mock_enc.embed_documents)

    st_enc: VectorEncoder = SentenceTransformerEncoder()
    assert callable(st_enc.embed_query)
    assert callable(st_enc.embed_documents)


def test_mock_vector_encoder_dimensions_and_normalization() -> None:
    encoder = MockVectorEncoder(dim=16, normalize=True)
    vec = encoder.embed_query("import marimo as mo")
    assert len(vec) == 16
    norm = math.sqrt(sum(v * v for v in vec))
    assert math.isclose(norm, 1.0, rel_tol=1e-5)

    docs = ["def func(): pass", "class MyClass: pass"]
    doc_vecs = encoder.embed_documents(docs)
    assert len(doc_vecs) == 2
    assert all(len(v) == 16 for v in doc_vecs)
    for v in doc_vecs:
        doc_norm = math.sqrt(sum(x * x for x in v))
        assert math.isclose(doc_norm, 1.0, rel_tol=1e-5)


def test_mock_vector_encoder_empty_inputs() -> None:
    encoder = MockVectorEncoder(dim=8)
    assert encoder.embed_query("") == [0.0] * 8
    assert encoder.embed_documents([]) == []


def test_sentence_transformer_custom_encode_fn() -> None:
    def fake_encode(texts: list[str], normalize: bool) -> list[list[float]]:
        return [[float(len(t)), 1.0] for t in texts]

    encoder = SentenceTransformerEncoder(encode_fn=fake_encode, normalize_embeddings=True)
    query_vec = encoder.embed_query("search term")
    assert query_vec == [11.0, 1.0]

    doc_vecs = encoder.embed_documents(["a", "abc"])
    assert doc_vecs == [[1.0, 1.0], [3.0, 1.0]]


def test_sentence_transformer_empty_inputs() -> None:
    encoder = SentenceTransformerEncoder()
    assert encoder.encode([]) == []
    assert encoder.embed_documents([]) == []


def test_sentence_transformer_missing_library_raises() -> None:
    encoder = SentenceTransformerEncoder()
    with patch.dict(sys.modules, {"sentence_transformers": None}), pytest.raises(
        ImportError, match="sentence-transformers is required"
    ):
        encoder.embed_query("query")


def test_sentence_transformer_mocked_model() -> None:
    mock_model_cls = MagicMock()
    mock_instance = MagicMock()
    mock_instance.encode.return_value = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    mock_model_cls.return_value = mock_instance

    mock_sentence_transformers = MagicMock()
    mock_sentence_transformers.SentenceTransformer = mock_model_cls

    with patch.dict(sys.modules, {"sentence_transformers": mock_sentence_transformers}):
        encoder = SentenceTransformerEncoder(
            model_name="test-model",
            device="cpu",
            normalize_embeddings=True,
            batch_size=16,
        )
        res = encoder.embed_documents(["doc1", "doc2"])
        mock_model_cls.assert_called_once_with("test-model", device="cpu")
        mock_instance.encode.assert_called_once_with(
            ["doc1", "doc2"],
            batch_size=16,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        assert res == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
