# Third-party notices and provenance

`sloppedin` is MIT licensed (see `LICENSE`). It adapts code and skill text
from the MIT-licensed projects below and runs two external models that are not
redistributed in this repository.

## Adapted code and documentation

### detective

- Source: https://github.com/speedybeaver/detective (commit `5b60d666577dc3829d53c5caf39f34311d0e10c2`)
- License: MIT, Copyright (c) 2026 detective contributors
- Adapted portions:
  - ONNX Runtime detector engine and FP16 export conversion
    (`src/sloppedin/detectors/desklib.py`, `src/sloppedin/export.py`)
  - Format-aware Markdown/Typst/LaTeX extractors
    (`src/sloppedin/formats/markdown.py`, `typst.py`, `latex.py`,
    `formats/__init__.py`)
  - Paragraph/chunk windowing (`src/sloppedin/chunker.py`)
  - CLI/report structure (`src/sloppedin/report.py`, `src/sloppedin/cli.py`)

```
MIT License

Copyright (c) 2026 detective contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### humanizer (blader/humanizer)

- Source: https://github.com/blader/humanizer (v5.0.2, commit `772ddef05eaca885ea74a24eb3ff56c96a200a3b`)
- License: MIT, Copyright (c) 2025 Siqi Chen
- Adapted portions: the 26-pattern Pass 1 AI-tell taxonomy and rewrite
  guidance in `skills/sloppedin/SKILL.md` and
  `skills/sloppedin/references/patterns.md`, condensed and integrated with the
  fidelity rules and guard workflow.

```
MIT License

Copyright (c) 2025 Siqi Chen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### ste80-humanizer (Dodaios/ste80-humanizer)

- Source: https://github.com/Dodaios/ste80-humanizer (v4.2.0, commit `cec946b5cd81ebe39f90b7a308c5f8d0e9419791`)
- License: MIT, Copyright (c) 2026 Dodaios
- Adapted portions: the Pass 1 AI-tell catalog ordering and descriptions, the
  STE80 Pass 2 structure rules (S1–S15), and the plain-word swap list in
  `skills/sloppedin/SKILL.md`, `skills/sloppedin/references/patterns.md`,
  `skills/sloppedin/references/ste80.md`, and
  `skills/sloppedin/references/word-swaps.md`, condensed and adapted. The
  STE80 rules are themselves a paraphrase of ASD-STE100 Issue 9; this project
  is not affiliated with or endorsed by ASD.

```
MIT License

Copyright (c) 2026 Dodaios

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## External models (downloaded, not bundled)

These model artifacts are not included in this repository or its Python
package. Users download them separately from Hugging Face.

### desklib/ai-text-detector-v1.01

- Source: https://huggingface.co/desklib/ai-text-detector-v1.01
- License: MIT (as declared on the model repository)
- Use: local AI-text detector backbone; exported locally to ONNX by
  `sloppedin export-model` (FP16 default, INT8 optional). `sloppedin` does not
  redistribute the weights.

### Xenova/all-MiniLM-L6-v2

- Source: https://huggingface.co/Xenova/all-MiniLM-L6-v2
- License: Apache License 2.0 (see `LICENSES/Apache-2.0.txt`); derived from
  `sentence-transformers/all-MiniLM-L6-v2`.
- Use: optional local semantic fidelity guard (quantized ONNX, ~23 MB),
  downloaded by `sloppedin setup --semantic`. `sloppedin` does not redistribute
  the weights.

## Runtime dependencies

`sloppedin` depends on third-party Python packages listed in `pyproject.toml`
(`numpy`, `onnxruntime`, `rich`, `tokenizers`, `watchfiles`, and optional
`export` and `dev` extras). They are installed separately and retain their own
licenses; none are vendored in this repository.
