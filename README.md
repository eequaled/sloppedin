# sloppedin

Local-first AI-text detector and a bounded, fidelity-guarded humanizing loop,
shipped as a CLI and an Agent Skill.

`sloppedin` checks text with a local ONNX dialog detector
([`desklib/ai-text-detector-v1.01`](https://huggingface.co/desklib/ai-text-detector-v1.01)),
reports document and paragraph scores with source lines, and can optionally run
a small rewrite loop. The loop only accepts a rewrite when a fidelity guard
confirms that numbers, dates, names, quotes, identifiers, certainty, and overall
meaning survived, **and** the detector score strictly improved. A rejected
rewrite is rolled back.

> **A detector score is a statistical signal, not proof of authorship.** In our
> own measurements below, two human-written LinkedIn posts scored 0.9846 and
> 0.9191 (flagged as AI), zerogpt had the same problem, while a deliberate slop paragraph scored 1.0000.
> Report scores as signals; never accuse a writer based on a score alone.

## What is in the box

- **Detector-first CLI (`sloppedin check`)**: literal text, stdin, files
  (`.md`, `.txt`, `.typ`, `.tex`, with format-aware extraction and original line
  numbers), and optional `http(s)` URLs through an Ardia adapter.
- **Local ONNX detector backend**: FP16 is the default. `--variant int8` is
  available as a faster coarse pass, but it is less reliable (see benchmarks).
  The backend interface is pluggable for future models.
- **Optional semantic guard**: local quantized MiniLM embeddings
  (`Xenova/all-MiniLM-L6-v2`, Apache-2.0) for document similarity and
  per-sentence coverage.
- **Deterministic fidelity guard (`sloppedin guard`)**: numbers/units, dates,
  URLs/emails/handles/hashtags, direct quotes, code/identifiers/acronyms,
  proper nouns, key-term retention, negation, certainty/hedges, quantity
  bounds, and length ratio.
- **Bounded humanizing loop (`sloppedin humanize`)**: default 2 passes,
  external rewriter command via the `sloppedin-rewrite/v1` JSON protocol,
  guard + rescore, rollback on failure, early stop at the target threshold.
- **Agent Skill (`skills/sloppedin/SKILL.md`)**: detector-first workflow with
  an integrated 26-pattern Pass 1 (`humanizer`) and a light STE80 Pass 2,
  both adapted from MIT-licensed sources with attribution.
- **Optional Ardia adapter**: fetches post/page text from a URL using the
  user's running Ardia browser CLI. Ardia is never a hard dependency; if it is
  missing or unreachable you get a clear fallback message with paste/file/stdin
  alternatives.

## Install

Requires Python 3.11–3.13 and Linux/macOS. [uv](https://docs.astral.sh/uv/)
is assumed below; plain `pip install -e ".[dev]"` in a virtualenv works too.

```bash
git clone https://github.com/eequaled/sloppedin.git
cd sloppedin
uv sync --extra dev
uv run sloppedin --version
```

### Detector model (one-time)

`sloppedin` does not bundle model weights. The default desklib backend looks
for `tokenizer.json` plus `model_fp16.onnx` in, in order:

1. `$SLOPPEDIN_DETECTOR_CACHE`
2. `$DETECTIVE_CACHE_DIR`
3. `$SLOPPEDIN_CACHE_DIR/desklib-v1.01`
4. `~/.cache/sloppedin/desklib-v1.01`
5. `~/.cache/detective/desklib-v1.01` (reuses an existing detective export)

To export it yourself (downloads the MIT-licensed model from Hugging Face once;
needs the larger `export` extra with PyTorch/Transformers):

```bash
uv sync --extra export
uv run sloppedin export-model --variants fp16 int8
```

Or reuse a local detective cache:

```bash
export SLOPPEDIN_DETECTOR_CACHE=~/.cache/detective/desklib-v1.01
```

Check what is installed:

```bash
uv run sloppedin setup --check
```

### Optional semantic guard (one-time, ~23 MB)

```bash
uv run sloppedin setup --semantic
```

This downloads the quantized MiniLM model and tokenizer into
`~/.cache/sloppedin/minilm-l6-v2` (override with `$SLOPPEDIN_SEMANTIC_CACHE`).
`--semantic auto` (the default) uses it when present and records a warning when
absent; `--semantic required` exits 2 if it is missing; `--semantic off`
disables it. The deterministic checks always run.

## Quick start

```bash
# File: format detected from extension; code fences and comments are stripped
sloppedin check draft.md

# Stdin
cat draft.md | sloppedin check
sloppedin check - < draft.md

# Literal text (use --text when the string could look like a path)
sloppedin check "Thrilled to announce our groundbreaking new platform!" --json

# Public LinkedIn or other page URL (needs Ardia; see below)
sloppedin check "https://www.linkedin.com/posts/..." --json
sloppedin fetch "https://www.linkedin.com/posts/..." --json

# Fidelity guard between two versions
sloppedin guard --original-file original.txt --candidate-file candidate.txt --json

# Bounded humanizing loop with an external rewriter command
sloppedin humanize draft.md \
  --rewriter-cmd 'python my_rewriter.py' \
  --max-passes 2 \
  --out clean.md \
  --json
```

On a fresh `uv sync --extra dev`, run commands with `uv run sloppedin ...` or
activate `.venv` first.

### Inputs and formats

| Input | Behavior |
| --- | --- |
| Existing file path | Read as file. `.md`/`.markdown`/`.mdx` → Markdown, `.typ` → Typst, `.tex`/`.latex` → LaTeX, other → plain text. |
| `-` or no arguments with piped stdin | Read stdin as plain text (unless `--format` is set). |
| `http(s)://...` | Fetched via the Ardia adapter, then checked as plain text. |
| Anything else | Treated as literal text. A missing path with a supported extension (`.md`, `.txt`, `.typ`, `.tex`, ...) is an error; quote text or pass `--text`. |
| `--file PATH` | Forces a file; repeatable. Missing files are an error. |
| `--text` | Forces positional arguments to be literal text, even if they name existing files. |
| `--format markdown\|typst\|latex\|plain` | Overrides auto-detection. |
| `--raw` | Disables syntax stripping and scores the raw text. |

### Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Below threshold; informational command succeeded; or `--no-fail-on-ai` was passed. |
| `1` | `check`: text at/above threshold. `guard`: at least one critical fidelity finding. `humanize`: final text is still at/above threshold after the bounded loop. |
| `2` | Usage error, missing file, URL fetch failure or missing Ardia, missing model artifacts, or `--semantic required` with no semantic model. |

### JSON output

`--json` prints one JSON object for a single input, or an array for multiple
inputs. The `check` schema is stable (`schema_version: 1`):

```json
{
  "schema_version": 1,
  "command": "check",
  "source": "draft.md",
  "kind": "file",
  "format": "markdown",
  "backend": "desklib",
  "variant": "fp16",
  "fetcher": null,
  "overall_probability": 0.7612,
  "verdict": "ai",
  "threshold": 0.5,
  "total_words": 120,
  "total_tokens": 164,
  "window_count": 1,
  "inference_ms": 512.3,
  "paragraphs": [
    {
      "index": 1,
      "lines": [1, 4],
      "words": 55,
      "tokens": 71,
      "probability": 0.8401,
      "verdict": "ai",
      "preview": "First paragraph text..."
    }
  ]
}
```

`guard --json` includes `passed`, `findings`, `critical`, `warnings`,
`metrics`, and `semantic` (when enabled). `humanize --json` adds `original`,
`final_text`, `initial_probability`, `final_probability`, `acceptances`,
`rejections`, `passed`, `verdict`, and per-pass records. Full schemas and
output examples are in [`docs/SPEC.md`](docs/SPEC.md) and
[`skills/sloppedin/references/guard.md`](skills/sloppedin/references/guard.md).

## Fidelity guard

The guard compares a candidate rewrite against the original text. Any
`critical` finding rejects the candidate; `warning` findings are informational.

- **Numbers and units**: integers, decimals, percentages, currency, ranges,
  versions, ordinals, and common unit aliases (`14 minutes` ≡ `14 min`);
  missing or newly added numbers are critical.
- **Dates**: month and weekday names must be preserved verbatim; new ones are
  critical.
- **URLs, emails, handles, hashtags**: URLs/emails/handles and any additions are
  critical; hashtag changes are warnings.
- **Direct quotes**: every quoted span in double or curly quotes must appear
  verbatim in the candidate (straight/curly quote style is normalized for
  matching only).
- **Code and technical terms**: backticked spans, CLI flags, paths, versions,
  snake/camel/dotted identifiers, and acronyms (e.g. `USTHB`, `API`).
- **Proper nouns**: capitalized names, including sentence-start names when they
  are not common sentence openers, and elided forms like `d'Informatique`; new
  names are also flagged.
- **Key terms**: content-term retention must stay at least 0.70 of the
  original's terms (word or simple stem match); below 0.85 also warns.
- **Negation**: negation count must match, so polarity cannot silently flip.
- **Certainty and hedges**: possibility/probability/absolute marker groups
  present in the original may not disappear; new markers warn.
- **Quantity bounds**: `up to`, `at least`, `less than`, `more than`, and
  similar must be preserved; new bounds warn.
- **Length ratio**: word-count ratio within 0.6–1.4 (HumanizerBench's penalty
  thresholds; inputs under 4 words use a 0.5 floor).
- **Semantic check** (when MiniLM is installed): document cosine similarity
  ≥ 0.60 and each original sentence must have a candidate sentence with cosine
  ≥ 0.45. Worst-covered sentences are listed.

Tuning flags: `--min-length-ratio`, `--max-length-ratio`,
`--min-key-term-retention`, `--min-semantic-similarity`,
`--min-sentence-coverage`, `--semantic auto|off|required`.

**Limits.** This is a drift detector, not a formal proof of entailment.
Number/name/date preservation catches the most damaging factual losses, but it
cannot verify every logical relation, tone, or subtle meaning change. A passing
guard means "no automated red flags", not "safe for legal, medical, financial,
or safety-critical use".

## Bounded humanizing loop

`sloppedin humanize` rewrites flagged text only through an external command you
provide. It never edits with blind synonym swaps, and it never trusts the
rewriter's output blindly.

1. Pre-score the input. If it is already below the target threshold, return it
   unchanged. If no `--rewriter-cmd` is given and the text is at/above the
   target, exit 2 with an explanation.
2. For each pass up to `--max-passes` (default 2):
   - Send JSON to `--rewriter-cmd` on stdin (`sloppedin-rewrite/v1`).
   - Reject immediately if the command fails, times out, returns empty output,
     or returns the current text unchanged.
   - Run the fidelity guard against the **original**. On any critical finding,
     reject and feed the findings back to the next pass.
   - Score the candidate. Accept only if the score is strictly lower than the
     current draft by more than `--min-improvement` (default 0.0001); otherwise
     roll back and tell the next pass the scores. `--allow-no-improve` relaxes
     this to "not worse".
   - Stop early when the accepted text is below `--target-threshold` (defaults
     to `--threshold`).
3. Return the last accepted candidate, or the original if nothing passed.

Rewriter protocol `sloppedin-rewrite/v1`:

- **stdin**:
  `{"protocol":"sloppedin-rewrite/v1","pass":1,"max_passes":2,`
  `"text":"<current draft>","original_text":"<original>",`
  `"detector":{...},"guard_feedback":[...],"instructions":"..."}`
- **stdout**: `{"text":"<full rewrite>"}` (preferred), a bare JSON string, or
  plain text. Fenced ```` ```json ```` blocks are unwrapped.
- The command is split with shell-like quoting and executed directly (no shell).
  Non-zero exit, timeout (`--rewriter-timeout`, default 180 s), empty output, or
  malformed JSON is a rejected pass.

See [`skills/sloppedin/references/guard.md`](skills/sloppedin/references/guard.md)
for a complete example payload and JSON result.

## Agent Skill

[`skills/sloppedin/SKILL.md`](skills/sloppedin/SKILL.md) packages the detector-first
workflow for coding agents. It:

- runs `sloppedin check ... --json` first and reports the signal before editing;
- uses `sloppedin fetch` for URLs and falls back to asking for pasted text when
  Ardia is unavailable;
- applies Pass 1 AI-tell cleanup
  ([`references/patterns.md`](skills/sloppedin/references/patterns.md), 26
  patterns adapted from MIT-licensed `blader/humanizer` v5.0.2), then a light
  Pass 2 STE80 structure pass
  ([`references/ste80.md`](skills/sloppedin/references/ste80.md) and
  [`references/word-swaps.md`](skills/sloppedin/references/word-swaps.md),
  adapted from MIT-licensed `Dodaios/ste80-humanizer` v4.2.0);
- validates every candidate with `sloppedin guard`, accepts only strict score
  improvements, and stops after at most two passes;
- preserves voice and refuses to rewrite legal text, code, commands, URLs, and
  direct quotes.

To install it into an agent skills root, symlink the directory (adjust the root
for your harness):

```bash
ln -s "$PWD/skills/sloppedin" ~/.agents/skills/sloppedin
```

## Ardia URL fetching (optional)

`sloppedin` never imports Ardia or hard-depends on it. When you pass an
`http(s)` URL, it checks for an `ardia` CLI on `PATH` and runs a read-only
`ardia browse script --close -e <script>` extraction that targets the post body
(`main [data-testid="expandable-text-box"]`, legacy LinkedIn text classes, then
`article`/`main`). If Ardia is missing, not running, times out, or returns no
text, the command exits 2 with a message that lists the alternatives: paste the
text, save it to a file, or pipe it on stdin.

Only `http` and `https` URLs are accepted. `sloppedin` does not store cookies,
tokens, or raw page chrome, and Ardia's untrusted-page output wrapper is parsed
as data only. Respect the site's terms and only fetch content you are allowed
to access.

## Privacy and scope

- Detection runs locally with ONNX Runtime. No telemetry, no hosted API.
- Network access happens only when you explicitly fetch a URL (through your
  local Ardia browser), run `setup --semantic` (Hugging Face), or run
  `export-model` (Hugging Face).
- Model caches live under `~/.cache/sloppedin` (or the env vars above).
- Fetched page text is passed to the detector in memory and is not persisted by
  `sloppedin` (unless you redirect output or use `--out`).

## Benchmarks (measured)

These numbers were measured on 2026-12-28 with the final v0.1.0 code using
[`scripts/bench.py`](scripts/bench.py) and the default thread count. They are
environment-specific; run the script on your machine instead of trusting them.

Environment: AMD Ryzen 5 3600 (6 cores / 12 threads), Linux
`7.3.8-201.nobara.fc44.x86_64`, Python 3.12.16, `onnxruntime` 1.32.0,
`tokenizers` 0.23.3.

### Bundled synthetic fixtures (reproducible)

`tests/fixtures/ai_slop.txt` (68 words) vs `tests/fixtures/human_note.txt`
(34 words):

| Variant | Model load | Peak RSS | File | Words | Score | Verdict | First inference | Warm inference |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| `fp16` (default) | 3438 ms | 2418 MB | `ai_slop.txt` | 68 | 1.0000 | ai | 758 ms | 689 ms |
| `fp16` (default) | 3438 ms | 2418 MB | `human_note.txt` | 34 | 0.1738 | human | 504 ms | 559 ms |
| `int8` | 3380 ms | 2084 MB | `ai_slop.txt` | 68 | 1.0000 | ai | 220 ms | 216 ms |
| `int8` | 3380 ms | 2084 MB | `human_note.txt` | 34 | 0.7621 | **ai** | 112 ms | 110 ms |

On disk: FP16 model 830 MiB, INT8 model 986 MiB. ONNX Runtime's peak resident
memory is roughly 2.4 GiB for FP16 and 2.1 GiB for INT8 during load/inference.
Note the INT8 row for `human_note.txt`: it flips a plain human note to AI at
0.7621, while FP16 scores it 0.1738. That is why FP16 is the default and INT8
is only a coarse fast pass. Cold and warm scores matched exactly in every run.

### Human-written LinkedIn samples (local set, not in repo)

To check the "human text can score high" caveat, two human-written LinkedIn
posts from a local sample set (79 and 157 words, not included here) were
scored with FP16:

| Sample | Words | FP16 score | Verdict | Warm inference |
| --- | ---: | ---: | --- | ---: |
| LinkedIn post 1 | 79 | 0.9846 | ai | 905 ms |
| LinkedIn post 2 | 157 | 0.9191 | ai | 800 ms |
| Synthetic slop (45 words) | 45 | 1.0000 | ai | 494 ms |

Both human posts were flagged by the detector. Treat scores as a signal and use
the paragraph view and your judgment; do not use a score as evidence of
authorship.

### Reproduce

```bash
python scripts/bench.py tests/fixtures/ai_slop.txt tests/fixtures/human_note.txt
python scripts/bench.py --variant int8 tests/fixtures/ai_slop.txt tests/fixtures/human_note.txt
python scripts/bench.py --json draft1.txt draft2.txt
```

## Tests

```bash
uv run pytest
```

The suite has unit tests for formats, chunking, fidelity guard, semantic guard
(with a stub embedder), loop accept/rollback, fetchers (mocked Ardia), backend
registry, CLI, the Agent Skill references, and a privacy scan for personal paths
and secret patterns. Integration tests run the real CLI and real detector,
MiniLM semantic guard, and humanize loop when the model caches are present, and
skip cleanly when they are not. Real Ardia network fetching is not part of the
automated suite.

## Research context and design

The guard thresholds and rewrite rules were informed by published
HumanizerBench methodology (length-ratio penalties at 0.6/1.4 and meaning-drift
concerns) and by the MIT-licensed `blader/humanizer` and
`Dodaios/ste80-humanizer` skills. `sloppedin` is not benchmarked on and does not
claim any rank on HumanizerBench or any detector leaderboard. See
[`docs/SPEC.md`](docs/SPEC.md) for the full design, CLI contract, and limits.

## License and third-party notices

MIT. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
for adapted code and documentation (`detective`, `humanizer`, `ste80-humanizer`)
and external models (`desklib/ai-text-detector-v1.01`, MIT;
`Xenova/all-MiniLM-L6-v2`, Apache-2.0, with a copy at
[`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt)). Model weights are not
redistributed in this repository.
