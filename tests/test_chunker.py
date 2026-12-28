"""Unit tests for paragraph splitting."""

from types import SimpleNamespace

from sloppedin.chunker import _split_paragraphs_with_lines, build_chunks


class _WhitespaceTokenizer:
    def __init__(self):
        self._ids = {}
        self._words = {}

    def _id(self, word):
        if word not in self._ids:
            token_id = len(self._ids)
            self._ids[word] = token_id
            self._words[token_id] = word
        return self._ids[word]

    def encode(self, text, add_special_tokens=False):
        ids = [self._id(word) for word in text.split()]
        if add_special_tokens:
            ids = [-1, *ids, -1]
        return SimpleNamespace(ids=ids)

    def decode(self, ids):
        return " ".join(self._words[i] for i in ids)


def test_split_paragraphs_with_lines():
    text = "Line one\nline two.\n\nSecond paragraph.\n\n\nThird\nparagraph."
    paras = _split_paragraphs_with_lines(text)
    assert paras == [
        ("Line one line two.", 1, 2),
        ("Second paragraph.", 4, 4),
        ("Third paragraph.", 7, 8),
    ]


def test_oversized_sentence_after_partial_chunk_is_split():
    tokenizer = _WhitespaceTokenizer()
    chunks = build_chunks(
        "One two. Three four five six seven eight.",
        tokenizer,
        max_tokens=5,
        min_words=1,
    )

    assert chunks
    assert all(chunk.token_count <= 5 for chunk in chunks)
    assert " ".join(chunk.text for chunk in chunks) == (
        "One two. Three four five six seven eight."
    )
