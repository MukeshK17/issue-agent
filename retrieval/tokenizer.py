"""Code and text tokenization for BM25 and lexical retrieval.

Handles identifier sub-token splitting (camelCase, snake_case), punctuation stripping,
and stopword removal.
"""

import re

# Future feature hook: Support configurable domain-specific stopwords or stemming (e.g. Porter/Snowball)
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "below", "between",
    "both", "but", "by", "can", "did", "do", "does", "doing", "don", "down", "during",
    "each", "few", "for", "from", "further", "had", "has", "have", "having", "he", "her",
    "here", "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no", "nor",
    "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves",
    "out", "over", "own", "s", "same", "she", "should", "so", "some", "such", "t", "than",
    "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with",
    "you", "your", "yours", "yourself", "yourselves", "self", "none", "true", "false",
}

CAMEL_REGEX = re.compile(r"([a-z0-9])([A-Z])")
SPLIT_REGEX = re.compile(r"[^a-zA-Z0-9_]+")


def split_identifier(ident: str) -> list[str]:
    """Split an identifier like camelCase or snake_case into sub-words."""
    # Convert camelCase to camel_case
    s1 = CAMEL_REGEX.sub(r"\1_\2", ident)
    parts = s1.split("_")
    return [p.lower() for p in parts if p]


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize code or issue query text into normalized tokens."""
    tokens: list[str] = []
    # Split on non-alphanumeric (except underscore)
    raw_words = SPLIT_REGEX.split(text)
    for raw in raw_words:
        if not raw:
            continue
        sub_tokens = split_identifier(raw)
        for t in sub_tokens:
            if len(t) <= 1:
                continue
            if remove_stopwords and t in STOPWORDS:
                continue
            tokens.append(t)
    return tokens
