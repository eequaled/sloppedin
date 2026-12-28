"""Configuration, model identifiers, and cache paths for sloppedin."""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "sloppedin"
__version__ = "0.1.0"

MODEL_REPO_ID = "desklib/ai-text-detector-v1.01"
MAX_SEQ_LENGTH = 768
DEFAULT_THRESHOLD = 0.5
DEFAULT_VARIANT = "fp16"
DEFAULT_BACKEND = "desklib"
MODEL_FILENAMES = {
    "int8": "model_int8.onnx",
    "fp16": "model_fp16.onnx",
    "fp32": "model_fp32.onnx",
}
TOKENIZER_FILENAME = "tokenizer.json"

SEMANTIC_REPO_ID = "Xenova/all-MiniLM-L6-v2"
SEMANTIC_MODEL_FILENAME = "model_quantized.onnx"
SEMANTIC_TOKENIZER_FILENAME = "tokenizer.json"
SEMANTIC_MAX_LENGTH = 256
SEMANTIC_FILES = {
    SEMANTIC_MODEL_FILENAME: f"https://huggingface.co/{SEMANTIC_REPO_ID}/resolve/main/onnx/{SEMANTIC_MODEL_FILENAME}",
    SEMANTIC_TOKENIZER_FILENAME: f"https://huggingface.co/{SEMANTIC_REPO_ID}/resolve/main/{SEMANTIC_TOKENIZER_FILENAME}",
    "tokenizer_config.json": f"https://huggingface.co/{SEMANTIC_REPO_ID}/resolve/main/tokenizer_config.json",
}


class ConfigError(RuntimeError):
    """Raised when a configured path or option is invalid."""


def get_cache_root() -> Path:
    """Root cache directory (override with SLOPPEDIN_CACHE_DIR)."""
    env = os.environ.get("SLOPPEDIN_CACHE_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / APP_NAME


def get_export_cache_dir() -> Path:
    """Directory where exported detector models are written."""
    env = os.environ.get("SLOPPEDIN_DETECTOR_CACHE")
    if env:
        return Path(env).expanduser()
    return get_cache_root() / "desklib-v1.01"


def _has_detector_artifacts(path: Path) -> bool:
    if not (path / TOKENIZER_FILENAME).is_file():
        return False
    return any((path / name).is_file() for name in MODEL_FILENAMES.values())


def get_detector_cache_dir() -> Path:
    """Resolve the detector cache directory.

    Priority:
    1. SLOPPEDIN_DETECTOR_CACHE
    2. DETECTIVE_CACHE_DIR (compatibility with a local detective export)
    3. SLOPPEDIN_CACHE_DIR/desklib-v1.01
    4. ~/.cache/sloppedin/desklib-v1.01 if it has artifacts
    5. ~/.cache/detective/desklib-v1.01 if it has artifacts (reuse)
    6. ~/.cache/sloppedin/desklib-v1.01 (default export target)
    """
    for env in ("SLOPPEDIN_DETECTOR_CACHE", "DETECTIVE_CACHE_DIR"):
        value = os.environ.get(env)
        if value:
            return Path(value).expanduser()

    env_root = os.environ.get("SLOPPEDIN_CACHE_DIR")
    if env_root:
        return Path(env_root).expanduser() / "desklib-v1.01"

    own = get_cache_root() / "desklib-v1.01"
    if _has_detector_artifacts(own):
        return own
    detective = Path.home() / ".cache" / "detective" / "desklib-v1.01"
    if _has_detector_artifacts(detective):
        return detective
    return own


def get_model_path(variant: str = DEFAULT_VARIANT, cache_dir: Path | None = None) -> Path:
    """Return the ONNX detector path for a precision variant."""
    if variant not in MODEL_FILENAMES:
        known = ", ".join(MODEL_FILENAMES)
        raise ValueError(f"Unknown model variant {variant!r}. Choose from: {known}")
    base = cache_dir or get_detector_cache_dir()
    return base / MODEL_FILENAMES[variant]


def get_tokenizer_path(cache_dir: Path | None = None) -> Path:
    """Return the fast tokenizer JSON path."""
    base = cache_dir or get_detector_cache_dir()
    return base / TOKENIZER_FILENAME


def get_semantic_cache_dir() -> Path:
    """Directory holding the optional MiniLM semantic-guard model."""
    env = os.environ.get("SLOPPEDIN_SEMANTIC_CACHE")
    if env:
        return Path(env).expanduser()
    return get_cache_root() / "minilm-l6-v2"


def semantic_model_installed() -> bool:
    base = get_semantic_cache_dir()
    return (base / SEMANTIC_MODEL_FILENAME).is_file() and (
        base / SEMANTIC_TOKENIZER_FILENAME
    ).is_file()
