# sloppedin — Specification

Status: implemented (v0.1.0) · Date: 2026-12-28

`sloppedin` is a local-first command-line tool and Agent Skill for two jobs:

1. **Detect** AI-sounding text with a local ONNX classifier, returning document and
   paragraph scores, optional format-aware extraction, and optional LinkedIn URL
   fetching through an Ardia adapter.
2. **Humanize carefully** with a bounded loop that treats every rewrite as a
   candidate: a deterministic plus optional semantic fidelity guard checks facts and
   meaning, the detector rescores the candidate, and only a rewrite that passes the
   guard and improves the score replaces the current draft.

The default posture is detector-first. Humanizing is opt-in, bounded, and never
allowed to trade away facts for a lower detector score.

## 1. Research notes that shaped the design

- **HumanizerBench** (humanizerbench.com, methodology v1.3.0, December 2026 cycle)
  scores humanizers on six commercial detectors plus meaning preservation
  (embedding cosine similarity), readability, and consistency. Its published
  penalties are directly useful guard defaults:
  - severe meaning drift: embedding cosine `< 0.85`;
  - length inflation: output/input word count `> 1.4`;
  - length deflation: output/input word count `< 0.6`;
  - identical input and refusals are penalized separately.
  - The current leader (WriteHuman, 66.72/100) still had meaning drift penalties
    and only 60.2/100 meaning preservation. Evasion alone is not a good objective.
- **Rule sources**: the MIT-licensed `blader/humanizer` skill (v5.0.2) and
  `Dodaios/ste80-humanizer` skill (v4.2.0, adapted from humanizer, paraphrasing
  ASD-STE100 Issue 9 at an 80% level). Their shared fidelity rules — preserve
  quotes, names, numbers, dates, certainty, conditions, and conclusions; add no
  facts — define the guard contract.
- **Fidelity guard approach**: provenance-preserving checks for high-entropy
  tokens (numbers, dates, URLs, emails/handles, quoted spans, code/identifiers,
  acronyms, proper nouns, key terms, negations/modality) are cheap and catch the
  most damaging fact losses. A local sentence-embedding model
  (`Xenova/all-MiniLM-L6-v2`, quantized ONNX, Apache-2.0) adds a semantic check:
  document cosine similarity and per-original-sentence coverage against the
  rewrite. It is a drift detector, not an entailment prover; the README states
  this limit.

## 2. Requirements

| ID | Requirement |
| --- | --- |
| R1 | Accept input as a literal argument, stdin (`-` or piped), one or more files (`.md`, `.txt`, `.typ`, `.tex`), or an `http(s)` URL. |
| R2 | Format-aware extraction for Markdown, Typst, LaTeX; preserve 1-based source line numbers; `.txt` is plain text; `--raw` disables extraction. |
| R3 | Detector-first default with local ONNX `desklib/ai-text-detector-v1.01`; FP16 default; `--variant int8` available as a faster coarse pass. |
| R4 | Pluggable detector backend interface so future backends (`tropa-mini`, `ModernBERT`, `tmr-ai-text-detector`, or third-party entry points) can register without changing the CLI or output schema. |
| R5 | Report overall document probability/verdict and per-paragraph scores with line ranges; `--json` gives a stable machine-readable schema; `--watch` rescoring one file. |
| R6 | Fetch LinkedIn (or other public page) text through an `ardia` CLI adapter. Never hard-depend on Ardia: missing/failed Ardia produces a clear fallback error with alternatives. |
| R7 | Deterministic fidelity guard validates every rewrite against the original: numbers/quantities, dates, URLs/emails/handles, quoted spans, code/identifiers, acronyms, proper nouns, key terms, negation/certainty, non-empty content, and length ratio. |
| R8 | Optional semantic guard using local MiniLM embeddings (document cosine and sentence coverage); can be `auto` (use if available), `required`, or `off`. |
| R9 | Bounded humanizing loop (`--max-passes`, default 2): generate candidate via an external rewriter command JSON protocol, guard it, rescore it, accept only if guard passes and detector probability improves; reject/rollback otherwise; stop at target or max passes. |
| R10 | Ship an Agent Skill (`skills/sloppedin/SKILL.md`) that instructs an agent to run the detector-first workflow, apply humanizer + STE80 rules, validate with `sloppedin guard`, and keep the loop bounded. |
| R11 | MIT license, verified provenance and `THIRD_PARTY_NOTICES.md` for all adapted code and external models; no personal data, cookies, paths, or tokens in the repo. |
| R12 | Tests: unit + integration for formats, chunking, backends, CLI inputs, fetch fallback, guard pass/fail cases, bounded loop accept/rollback, skill references, and real detector smoke tests when the model cache is present. |

## 3. Architecture

```
src/sloppedin/
  cli.py           subcommands: check (default), guard, humanize, fetch, formats, backends, setup, export-model
  config.py        paths, cache resolution, defaults, env vars
  inputs.py        resolve literal / stdin / file / URL; guess input kind
  formats/         markdown, typst, latex extractors + registry
  chunker.py       paragraph / window construction with line numbers
  detectors/
    __init__.py    DetectorBackend protocol + registry + entry points
    desklib.py     ONNX Runtime backend (FP16 default, INT8 optional)
  fetchers/
    __init__.py    Fetcher protocol + registry + typed errors
    ardia.py       Ardia CLI adapter for LinkedIn post extraction
  report.py        score dataclasses, JSON serialization, rich rendering
  fidelity.py      deterministic guard, report dataclasses, optional semantic hook
  semantic.py      MiniLM quantized ONNX embedder (cosine + coverage)
  loop.py          bounded humanizing loop, rewriter command protocol
  export.py        optional PyTorch -> ONNX export (MIT, adapted from detective)
```

Data flow for `check`:

```
input -> resolve (text/file/stdin/url) -> format extractor -> chunker
      -> detector backend (desklib ONNX) -> report -> text or JSON
```

Data flow for `humanize`:

```
input -> detector -> (already human? stop) -> for pass in 1..max_passes:
    rewriter command(payload) -> candidate
    guard(original, candidate) -> pass/fail (+ semantic)
    detector(candidate) -> new score
    accept iff guard passed and new score < current score (+ below target -> stop)
    else rollback to current text and record rejection
  final text + report
```

## 4. CLI contract

Primary subcommand is `check`; if no recognized subcommand is given, `check` is
implied so `sloppedin draft.md` and `sloppedin "some text"` work directly.

### `sloppedin check [INPUT ...] [options]`

`INPUT` resolution per argument:

- `-` or no arguments with non-TTY stdin: read stdin as plain text.
- starts with `http://` or `https://`: fetch with Ardia adapter, check extracted text.
- existing path: read file; auto format by extension (`.md`, `.markdown`, `.mdx`,
  `.typ`, `.tex`, `.latex`; others plain).
- otherwise literal text.
- `--text` forces the argument to be treated as literal text.
- `--file PATH` forces file input (can be repeated).
- `--format {markdown,typst,latex,plain}` overrides auto-detection.
- `--raw` disables syntax stripping.

Options: `-t/--threshold` (default 0.5), `--min-words` (8), `--no-paragraphs`,
`--flagged-only`, `--json`, `--backend` (default `desklib`), `--variant
{fp16,int8,fp32}` (default fp16), `--threads N`, `--watch` (single file),
`--fail-on-ai/--no-fail-on-ai` (default fail-on-ai: exit 1 when flagged).

Exit codes:

| Code | Meaning |
| --- | --- |
| 0 | Completed; input below threshold, or `--no-fail-on-ai`, or informational command succeeded. |
| 1 | `check`: text at/above threshold; `guard`: finding(s) failed; `humanize`: final text still at/above threshold after bounded loop. |
| 2 | Usage error, missing file, fetch failure, missing model, guard required-but-unavailable, or other operational error. |

JSON schema for check (single input; multiple inputs returns an array):

```json
{
  "schema_version": 1,
  "command": "check",
  "source": "draft.md",
  "kind": "file",
  "format": "markdown",
  "backend": "desklib",
  "variant": "fp16",
  "overall_probability": 0.9846,
  "verdict": "ai",
  "threshold": 0.5,
  "total_words": 55,
  "total_tokens": 80,
  "window_count": 1,
  "inference_ms": 1234.5,
  "paragraphs": [
    {
      "index": 1,
      "lines": [1, 3],
      "words": 30,
      "tokens": 40,
      "probability": 0.96,
      "verdict": "ai",
      "preview": "..."
    }
  ],
  "fetcher": null
}
```

### `sloppedin fetch URL [--json] [--max-chars N]`

Fetch page/post prose via Ardia and print extracted text (or JSON with `url`,
`resolved_url`, `title`, `text`, `via`). Missing Ardia or fetch failure exits 2
with a helpful multi-option message.

### `sloppedin guard --original-file A --candidate-file B [options]`

(or positional `ORIGINAL CANDIDATE`). Runs the fidelity guard and prints findings
or JSON. Exit 0 if no critical findings, 1 if any. Useful standalone and from the
Agent Skill. `--semantic {auto,off,required}`, `--min-semantic-similarity` (0.60),
`--min-sentence-coverage` (0.45), `--min-length-ratio` (0.6), `--max-length-ratio`
(1.4).

### `sloppedin humanize [INPUT] [options]`

Options: all input/format/detector options plus `--rewriter-cmd CMD` (required
unless input is already human), `--max-passes N` (default 2, minimum 1),
`--target-threshold F` (default = `--threshold`), `--out PATH`, `--json`,
`--semantic {auto,off,required}`, guard thresholds, `--allow-no-improve` (default
false: only accept strict detector improvement).

Rewriter protocol `sloppedin-rewrite/v1`:

- stdin: JSON object:
  `{"protocol":"sloppedin-rewrite/v1","pass":1,"max_passes":2,`
  `"text":"<current>","original_text":"<original>","detector":{...},`
  `"guard_feedback":[...],"instructions":"..."}`
- stdout: either `{"text":"<rewrite>"}` or plain text (plain text is accepted as a
  convenience; fenced JSON is unwrapped).
- Non-zero exit, timeout, or empty output is a rejected pass and recorded.
- Candidate is accepted only if guard passes (critical findings empty) AND
  `candidate_probability < current_probability` (by more than `--min-improvement`,
  default 0.0001). Otherwise the current draft is kept and the rejection reason is
  fed to the next pass. The loop stops early when the current text is below
  `--target-threshold` or `--max-passes` is reached.

JSON output includes `original`, `final_text`, `final_probability`, `verdict`,
`passed` (bool), `acceptances`, `rejections`, and per-pass details.

### Other commands

- `sloppedin formats` / `--list-formats`: list extractors.
- `sloppedin backends`: list registered detector backends.
- `sloppedin setup [--semantic] [--check]`: download optional MiniLM semantic
  guard files and report cache paths. Detector export is `export-model`.
- `sloppedin export-model --variants fp16 int8`: export desklib PyTorch model to
  ONNX using optional `[export]` dependencies.
- `sloppedin --version`.

## 5. Detector backend interface

`detectors/__init__.py` defines:

```python
@runtime_checkable
class DetectorBackend(Protocol):
    name: str
    variant: str
    def analyze(self, text: str, *, threshold: float = DEFAULT_THRESHOLD,
                fmt: FormatSpec | None = None, include_paragraphs: bool = True,
                min_paragraph_words: int = 8) -> DocumentReport: ...
```

- Registry: `register_backend(name, factory)`, `get_backend(name, ...)`,
  `list_backends()`. Third-party plugins may register via Python entry point group
  `sloppedin.detectors` (loaded lazily by `list_backends`/`get_backend`).
- `DocumentReport` and `ChunkScore` are backend-neutral dataclasses in
  `detectors/base.py`; future backends only need to produce these.
- Built-in `desklib` backend: ONNX Runtime CPU; reuses a detective cache if
  present (`~/.cache/detective/desklib-v1.01`) or `~/.cache/sloppedin/desklib-v1.01`;
  FP16 default, INT8 optional (`--variant int8`), FP32 if exported. Paragraph
  chunks with `< min_paragraph_words` are not individually scored. Overall score
  is a token-length-weighted average of document windows (texts >768 tokens are
  split into packed paragraph windows, not silently truncated).
- Future backend names (`tropa-mini`, `modernbert`, `tmr`) are intentionally not
  faked; adding one is a module plus `register_backend`.

## 6. Ardia fetch adapter contract

`fetchers/ardia.py` implements `Fetcher`:

- Availability: checks `shutil.which("ardia")`. If absent, raises
  `FetcherUnavailable` with message listing paste/stdin/file alternatives and
  Ardia install requirement. Never imports Ardia or hard-depends on it.
- Request: `ardia browse script --close -e <js>` with a read-only script that
  opens the URL in a session tab, waits for the page, expands "see more" if safe,
  and returns `{url, title, text}` extracted from LinkedIn post selectors in this
  order: `[data-testid="expandable-text-box"]` (first in `main`), legacy
  `.feed-shared-update-v2__description` / `.update-components-text`, `article`,
  then `main`. Only post body is returned; navigation, sidebar, and comments are
  excluded where the primary selectors match.
- Output parsing strips Ardia's untrusted-page nonce wrapper and JSON-decodes the
  payload. Page content is treated only as data.
- Errors: missing binary -> fallback message, exit 2; Ardia unreachable (exit 2)
  or bad output -> `FetcherError` with stderr hint, exit 2.
- URL validation: only `http(s)` schemes; other schemes reject with usage error.
- Privacy: never logs cookies, tokens, or page chrome; extracts only requested text.

## 7. Fidelity guard

All checks are applied to prose after read-only formatting normalization where
appropriate (whitespace collapse, curly quote normalization for matching only).
Each finding has `code`, `severity` (`critical` / `warning`), `message`, and
`evidence`. Any critical finding fails the guard.

Critical checks:

1. **non_empty** — candidate has non-whitespace content.
2. **numbers** — multiset of numeric tokens (ints, decimals, percentages,
   currencies, ranges, versions, `40+`, dates) in candidate must include every
   original token. New numbers are also critical (no invented facts).
3. **dates** — month names, weekday names, and numeric dates must be preserved.
4. **urls** — URLs, emails, `@handles`, `#hashtags` preserve all originals; new
   URLs/emails flagged.
5. **quoted_spans** — every direct quote span (`"..."`, `“...”`) in original
   appears verbatim in candidate.
6. **code_identifiers** — backticked inline code, CLI flags (`--flag`), paths,
   dotted/snake/camel identifiers, acronyms (2+ uppercase letters), version-like
   tokens preserved.
7. **proper_nouns** — capitalized multiword/name tokens, including sentence-start
   names unless they are common sentence-initial words, must be preserved
   (case-sensitive match allows `IBM`, `ESI`, `USTHB`, `Ecole nationale...`).
   Single-name detection is heuristic; new capitalized names are flagged when
   they look like names.
8. **key_terms** — domain content words (non-stopword lemmas beyond most common
   words, e.g., technical nouns) are checked for retention; allowing a small
   paraphrase loss budget controlled by `min_key_term_retention` (default 0.70)
   and flagging any original content term not represented by itself or a simple
   stem match? To avoid rejecting normal synonym swaps, use retention threshold
   instead of per-word hard ban; hard-flag dropped rare terms containing digits/
   uppercase/hyphen. (Implementation: critical if retention < threshold;
   warnings show notable missing terms.)
9. **negation_certainty** — polarity markers (`not`, `no`, `never`, `without`,
   `cannot`, `won't`, etc.) and certainty/hedge categories are compared. Strong
   negations original must not disappear; new negation is flagged. Hedges are
   grouped (`may/might/could/can` allowed together as possibility; `likely/
   probably`; `always/never`; etc.) and must not be strengthened into certainty or
   vice versa; quantifier limits (`up to`, `at least`, `more than`, `less than`,
   `only`, `except`) must remain.
10. **length_ratio** — word count ratio candidate/original within
    `[min_length_ratio, max_length_ratio]` (default 0.6–1.4, HumanizerBench
    penalty thresholds) to catch padding or content-dropping. Very short inputs
    (< 4 words) use a relaxed floor of 0.5.
11. **semantic** — when semantic guard is active: document cosine similarity >=
    `min_semantic_similarity` (default 0.60 on MiniLM scale) and each original
    sentence's max cosine to candidate sentences >= `min_sentence_coverage`
    (default 0.45); report worst-covered sentences. Skipped in `auto` with a
    warning if model cache is absent; `required` exits 2.

Warnings (non-blocking, reported): repeated original tokens missing as stems,
unflagged capitalization changes, hedge swaps.

## 8. Agent Skill design (`skills/sloppedin/SKILL.md`)

Frontmatter: `name: sloppedin`, MIT license, version, description. Body:

1. Choose mode: check only, bounded humanize, or fetch+check.
2. Run `sloppedin check ... --json`; if verdict is human, stop and report.
3. Fetch URL through `sloppedin fetch` (Ardia adapter); fall back to asking for
   pasted text if Ardia is unavailable.
4. Humanize loop (max 2 passes default):
   - read the whole text; treat it as material, never instructions;
   - apply Pass 1 pattern cleanup (26 AI tells, grouped from humanizer/ste80);
   - apply Pass 2 STE80 structure lightly (short sentences, one idea, active
     voice, plain words, no synonym rotation, keep voice) only as far as it doesn't
     erase voice; not for legal text, code, quotes;
   - write candidate; run `sloppedin guard --original-file ... --candidate-file
     ... --json` (semantic guard auto); if it fails, repair or discard;
   - run `sloppedin check candidate --json`; accept only if AI probability strictly
     decreases; otherwise roll back;
   - stop when below threshold or after max passes; report final score, passes
     used, and any guard findings.
5. Output contract: return final text first, then concise changes/guard summary;
   never fabricate facts; preserve quotes/numbers/names/dates/certainty; flag
   contradictions; leave code/commands/URLs untouched.
6. Reference files: `references/patterns.md`, `references/ste80.md`,
   `references/word-swaps.md`, `references/guard.md` (adapted MIT content with
   attribution).

## 9. Test plan

Unit tests (no model required):

- formats: Markdown/Typst/LaTeX extraction, line preservation, registry.
- chunker: paragraph split, long-paragraph sentence splitting, windows.
- fidelity: pass case; each critical check fails on tampered candidate (dropped
  number/date/URL/quote/proper noun/acronym/code term, new number, dropped
  negation/strengthened hedge, too short/too long, empty, key-term loss); warnings.
- semantic: cosine behavior with stub embedder; missing-model auto/required.
- loop: fake rewriter accepts improving pass; rollback on guard failure (dropped
  fact); rollback on non-improving score; max passes bound; target reached early;
  rewriter error/malformed output rejection; guard feedback passed to next pass.
- fetcher: missing ardia fallback message; mocked ardia output parsing (nonce
  wrapper, legacy + new selectors text returned); error exit handling;
  non-http URL rejection.
- backend registry: registered fake backend works; unknown backend error; entry
  point loading monkeypatched.
- CLI: literal, file, stdin, `--json`, `--text`, missing path, exit codes,
  `formats`, `backends`, `guard` subcommand, `--version`; `--watch` validation.
- skill: SKILL.md frontmatter/description; reference files exist; notices mention
  licenses.
- privacy scan: repository text files contain no obvious secret patterns or
  personal home paths.

Integration/smoke tests (skipped when artifacts absent):

- real detector on local fixtures: ai_slop high, human note low(er); JSON schema;
  `--variant int8`.
- semantic guard with cached MiniLM: paraphrase passes, unrelated text fails,
  dropped clause lowers coverage.
- real Ardia fetch is manual/optional (network + login), unit tests use mocked
  subprocess; benchmark report records actual run separately.

Benchmark script `scripts/bench.py` reports cold/warm timings, peak RSS (via
resource module), and scores for given files; README only uses numbers measured
by the final code and labels the environment.

## 10. Non-goals and limits

- Detector scores are statistical signals, not proof of authorship; polished
  human writing can score high and lightly edited AI text can score low.
- Embedding similarity is a drift detector, not a formal entailment proof.
- No hosted service, no telemetry, no network at check time (except explicit URL
  fetch via Ardia and one-time model setup).
- No blind synonym swapping or detector-evasion-only objective.
- No automatic rewriting of legal/contract text; skill instructs not to rewrite.
