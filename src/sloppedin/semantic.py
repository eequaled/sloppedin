"""Optional local semantic guard using MiniLM sentence embeddings.

Model: Xenova/all-MiniLM-L6-v2 (Apache-2.0), quantized ONNX (~22 MB).
The model is downloaded on demand by ``sloppedin setup --semantic``; it is not
bundled in the repository.
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from sloppedin.config import (
    SEMANTIC_FILES,
    SEMANTIC_MAX_LENGTH,
    SEMANTIC_MODEL_FILENAME,
    SEMANTIC_TOKENIZER_FILENAME,
    get_semantic_cache_dir,
    semantic_model_installed,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class SemanticUnavailableError(RuntimeError):
    """The semantic guard was required but its model is missing/unusable."""


def split_sentences(text: str) -> list[str]:
    """Heuristic sentence splitter for coverage checks."""
    normalized = re.sub(r"[ \t]+", " ", text.strip())
    raw = [s.strip() for s in _SENTENCE_SPLIT_RE.split(normalized) if s.strip()]
    # Drop headings/hashtag-only fragments from coverage requirements.
    useful = [s for s in raw if len(re.findall(r"[A-Za-z0-9\u0080-\uffff]", s)) >= 3]
    return useful or ([normalized] if normalized else [])


class MiniLMEmbedder:
    """Normalized MiniLM embeddings from a quantized ONNX model."""

    name = "minilm-l6-v2"

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir or get_semantic_cache_dir()
        self.model_path = self.cache_dir / SEMANTIC_MODEL_FILENAME
        self.tokenizer_path = self.cache_dir / SEMANTIC_TOKENIZER_FILENAME
        if not self.model_path.is_file() or not self.tokenizer_path.is_file():
            raise SemanticUnavailableError(
                f"Semantic model files not found in {self.cache_dir}.\n"
                "Run: sloppedin setup --semantic"
            )
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self.tokenizer.enable_truncation(max_length=SEMANTIC_MAX_LENGTH)
        self.tokenizer.no_padding()
        ort.set_default_logger_severity(3)
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {i.name for i in self.session.get_inputs()}
        self._output_name = self.session.get_outputs()[0].name
        self._dim: int | None = None

    def _embed_one(self, text: str) -> np.ndarray:
        enc = self.tokenizer.encode(text or " ")
        ids = enc.ids or [0]
        mask = enc.attention_mask or [1] * len(ids)
        input_ids = np.array([ids], dtype=np.int64)
        attention_mask = np.array([mask], dtype=np.int64)
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids)
        output = self.session.run([self._output_name], feeds)[0]
        if output.ndim == 3:
            weights = attention_mask[..., None].astype(np.float32)
            pooled = (output * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
        elif output.ndim == 2:
            pooled = output
        else:
            pooled = output.reshape(1, -1)
        vec = np.asarray(pooled[0], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        return vec

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized embeddings with shape (len(texts), dim)."""
        if not texts:
            return np.zeros((0, self._dim or 384), dtype=np.float32)
        vectors = [self._embed_one(t) for t in texts]
        arr = np.vstack(vectors).astype(np.float32)
        self._dim = int(arr.shape[1])
        return arr


def load_semantic_embedder(
    *,
    required: bool = False,
    cache_dir: Path | None = None,
) -> tuple[MiniLMEmbedder | None, str | None]:
    """Load the semantic embedder if installed.

    Returns ``(embedder, warning)``. Raises SemanticUnavailableError when
    ``required`` is True and the model cannot be loaded.
    """
    base = cache_dir or get_semantic_cache_dir()
    if not (base / SEMANTIC_MODEL_FILENAME).is_file() or not (
        base / SEMANTIC_TOKENIZER_FILENAME
    ).is_file():
        message = (
            f"Semantic guard model is not installed in {base}.\n"
            "Run `sloppedin setup --semantic` to download it "
            "(~23 MB, one time), or pass --semantic off."
        )
        if required:
            raise SemanticUnavailableError(message)
        return None, message
    try:
        return MiniLMEmbedder(cache_dir=base), None
    except Exception as exc:  # corrupt model / runtime issue
        message = f"Could not load semantic guard model from {base}: {exc}"
        if required:
            raise SemanticUnavailableError(message) from exc
        return None, message


def compute_semantic_metrics(
    embedder: MiniLMEmbedder,
    original: str,
    candidate: str,
) -> dict:
    """Compute document cosine similarity and per-sentence coverage."""
    orig_sentences = split_sentences(original)
    cand_sentences = split_sentences(candidate)
    orig_emb = embedder.embed([original])
    cand_emb = embedder.embed([candidate])
    doc_similarity = float(np.dot(orig_emb[0], cand_emb[0]))

    sentence_details: list[dict] = []
    if orig_sentences and cand_sentences:
        o_vecs = embedder.embed(orig_sentences)
        c_vecs = embedder.embed(cand_sentences)
        sims = o_vecs @ c_vecs.T
        best = sims.max(axis=1)
        coverages = [float(x) for x in best]
        sentence_details = [
            {"sentence": sent, "coverage": round(cov, 4)}
            for sent, cov in zip(orig_sentences, coverages)
        ]
        mean_cov = float(np.mean(coverages))
        min_cov = float(np.min(coverages))
    else:
        mean_cov = 0.0
        min_cov = 0.0

    worst = sorted(sentence_details, key=lambda item: item["coverage"])[:5]
    return {
        "doc_similarity": round(doc_similarity, 4),
        "sentence_coverage": round(mean_cov, 4),
        "min_sentence_coverage": round(min_cov, 4),
        "sentences": len(orig_sentences),
        "worst_sentences": worst,
    }


def _download_file(url: str, dest: Path, timeout: float = 120.0) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "sloppedin/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, open(tmp, "wb") as fh:
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                fh.write(chunk)
        if tmp.stat().st_size == 0:
            raise RuntimeError(f"Downloaded empty file from {url}")
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def download_semantic_model(progress=None, cache_dir: Path | None = None) -> Path:
    """Download MiniLM quantized ONNX + tokenizer JSONs into the cache."""
    base = cache_dir or get_semantic_cache_dir()
    base.mkdir(parents=True, exist_ok=True)
    for filename, url in SEMANTIC_FILES.items():
        dest = base / filename
        if dest.is_file() and dest.stat().st_size > 0:
            if progress:
                progress(f"already present: {dest}")
            continue
        if progress:
            progress(f"downloading {filename} ...")
        _download_file(url, dest)
        if progress:
            progress(f"saved {dest} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")
    if not semantic_model_installed():
        raise RuntimeError(f"Semantic model download incomplete in {base}")
    return base
