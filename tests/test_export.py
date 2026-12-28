"""Tests for safe detector-export cache maintenance."""

from sloppedin.export import _prune_export_cache


def test_export_cache_prune_preserves_unrelated_and_int8_data(tmp_path):
    unrelated = tmp_path / "notes.txt"
    unrelated.write_text("keep me", encoding="utf-8")
    int8_data = tmp_path / "model_int8.onnx.data"
    int8_data.write_bytes(b"weights")
    sidecars = [tmp_path / "tokenizer_config.json", tmp_path / "special_tokens_map.json"]
    for sidecar in sidecars:
        sidecar.write_text("{}", encoding="utf-8")

    _prune_export_cache(tmp_path)

    assert unrelated.read_text(encoding="utf-8") == "keep me"
    assert int8_data.read_bytes() == b"weights"
    assert all(not sidecar.exists() for sidecar in sidecars)
