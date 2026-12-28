#!/usr/bin/env python3
"""Measure model load, cold/warm inference, scores, and peak RSS.

Examples:
    python scripts/bench.py tests/fixtures/ai_slop.txt tests/fixtures/human_note.txt
    python scripts/bench.py --variant int8 --json draft1.txt draft2.txt

Numbers are environment-specific. Run the script on your own machine rather
than trusting the README's reference run.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024 * 1024)
    return usage / 1024


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def environment() -> dict:
    import onnxruntime as ort
    import tokenizers

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "tokenizers": tokenizers.__version__,
        "sloppedin": _version(),
    }


def _version() -> str:
    try:
        from sloppedin import __version__

        return __version__
    except Exception:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "files",
        nargs="*",
        help="Text files to score (default: bundled synthetic fixtures).",
    )
    parser.add_argument("--variant", default="fp16", choices=["fp16", "int8", "fp32"])
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--json", action="store_true", help="Print JSON only.")
    args = parser.parse_args(argv)

    paths = (
        [Path(p) for p in args.files]
        if args.files
        else [
            REPO_ROOT / "tests" / "fixtures" / "ai_slop.txt",
            REPO_ROOT / "tests" / "fixtures" / "human_note.txt",
        ]
    )
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        print(f"error: file not found: {', '.join(missing)}", file=sys.stderr)
        return 2

    from sloppedin.detectors import get_backend

    env = environment()
    t0 = time.perf_counter()
    backend = get_backend("desklib", variant=args.variant, threads=args.threads)
    load_ms = (time.perf_counter() - t0) * 1000.0

    rows = []
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="replace")

        t1 = time.perf_counter()
        cold = backend.analyze(text, threshold=args.threshold, include_paragraphs=False)
        first_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        warm = backend.analyze(text, threshold=args.threshold, include_paragraphs=False)
        warm_ms = (time.perf_counter() - t2) * 1000.0

        rows.append(
            {
                "name": path.name,
                "words": cold.total_words,
                "tokens": cold.total_tokens,
                "score": round(warm.overall_probability, 4),
                "verdict": "ai" if warm.is_ai else "human",
                "first_inference_ms": round(first_ms, 1),
                "warm_inference_ms": round(warm_ms, 1),
                "cold_total_ms": round(load_ms + first_ms, 1),
                "score_delta_cold_vs_warm": round(
                    abs(cold.overall_probability - warm.overall_probability), 6
                ),
            }
        )

    result = {
        "variant": args.variant,
        "threads": args.threads or "runtime-default",
        "model_load_ms": round(load_ms, 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "environment": env,
        "files": rows,
    }

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    print(f"sloppedin {env['sloppedin']} · variant={args.variant} · threads={result['threads']}")
    print(
        f"cpu={env['cpu_model']} · {env['cpu_count']} logical CPUs · "
        f"python={env['python']} · onnxruntime={env['onnxruntime']} · "
        f"tokenizers={env['tokenizers']}"
    )
    print(
        f"model load: {result['model_load_ms']:.0f} ms · "
        f"peak RSS: {result['peak_rss_mb']:.0f} MB"
    )
    print()
    print(
        f"{'file':<20} {'words':>6} {'score':>7} {'verdict':<8} "
        f"{'first ms':>9} {'warm ms':>9} {'cold total ms':>14}"
    )
    for row in rows:
        print(
            f"{row['name']:<20} {row['words']:>6} {row['score']:>7.4f} "
            f"{row['verdict']:<8} {row['first_inference_ms']:>9.1f} "
            f"{row['warm_inference_ms']:>9.1f} {row['cold_total_ms']:>14.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
