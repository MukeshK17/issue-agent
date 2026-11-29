"""Unit tests for retrieval/prf.py (Pseudo-Relevance Feedback)."""

from retrieval.prf import PseudoRelevanceFeedback, expand_query_prf


def test_prf_extract_feedback_terms_basic() -> None:
    query = "button click event"
    docs = [
        "def on_click(self, event): self.trigger_callback(event)",
        "def trigger_callback(self, event): pass # handle callback invocation",
        "class ButtonComponent: def render(self): return '<button>Click</button>'",
    ]

    prf = PseudoRelevanceFeedback(num_terms=3, min_term_len=3)
    terms = prf.extract_feedback_terms(query, docs)

    assert len(terms) > 0
    term_names = [t[0] for t in terms]
    # 'trigger' or 'callback' should appear prominently
    assert any(expected in term_names for expected in ("callback", "trigger"))
    # Query terms should be excluded
    assert "button" not in term_names
    assert "click" not in term_names
    assert "event" not in term_names


def test_prf_excludes_stopwords() -> None:
    query = "database connection"
    docs = ["the connection is about this and that and which with some result"]

    prf = PseudoRelevanceFeedback(num_terms=5)
    terms = prf.extract_feedback_terms(query, docs)
    term_names = [t[0] for t in terms]

    assert "about" not in term_names
    assert "with" not in term_names
    assert "some" not in term_names
    assert "result" in term_names


def test_prf_empty_inputs() -> None:
    prf = PseudoRelevanceFeedback()
    assert prf.extract_feedback_terms("query", []) == []
    assert prf.expand("", ["doc1", "doc2"]) == ""
    assert prf.expand("query", []) == "query"


def test_expand_query_prf_helper() -> None:
    query = "parse ast"
    docs = [
        "def parse_module(tree): return visitor.visit(tree)",
        "class ASTVisitor: def visit(self, node): pass",
    ]

    expanded, terms = expand_query_prf(query, docs, num_terms=2)
    assert query in expanded
    assert len(terms) <= 2
    for term, score in terms:
        assert term in expanded
        assert score > 0.0
        assert term not in ("parse", "ast")
