# localats

[![PyPI](https://img.shields.io/pypi/v/localats.svg)](https://pypi.org/project/localats/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](https://github.com/cognical-si/localats/blob/main/LICENSE)

Offline, evidence-grounded resume-to-job-description auditing for Python.

`localats` extracts job requirements, matches each requirement to supporting lines in a resume, computes weighted coverage and timeline checks, and returns structured verdicts with quoted evidence spans. Everything runs locally on your machine with zero cloud uploads.

## Installation

```sh
pip install "localats[onnx]"
```

Requires Python 3.10 or newer. Pre-built native wheels are provided for Linux (`x86_64`, `aarch64`), macOS (`arm64`, `x86_64`), and Windows (`x64`).

## Getting a Model Pack

Place the three files for a verified model pack (for example, `localats-v2-24m-tech-en`) in a local directory:

- `localats-v2-24m-tech-en.onnx`
- `tokenizer.json`
- `model_manifest.json`

Download the open Apache-2.0 24M model from [Hugging Face](https://huggingface.co/cognical/localats-v2-24m-tech-en), or install it into the default managed cache (`~/.cache/localats/models/localats-v2-24m-tech-en/2.0.0`) with:

```sh
npx @cognical/localats-mcp model install localats-v2-24m-tech-en
```

## Quick Start (Python SDK)

```python
from pathlib import Path
from localats import LocalATS

model_dir = Path.home() / ".cache/localats/models/localats-v2-24m-tech-en/2.0.0"

with LocalATS.from_onnx(model_dir) as client:
    report = client.audit(
        resume=Path("resume.txt").read_text(encoding="utf-8"),
        job_description=Path("job.txt").read_text(encoding="utf-8"),
        evaluation_date="2026-12-31",
    )

    print(f"{report.score.verdict} ({report.score.match_score}%)")
    for finding in report.findings:
        quote = finding.evidenceSpans[0]["quote"] if finding.evidenceSpans else ""
        print(f"[{finding.label}] {finding.text} -> {quote}")
```

## Command-Line Interface (`localats-py`)

```sh
# Check that a verified model pack is present
localats-py model-status --model-dir /path/to/model-pack --json

# Audit a UTF-8 resume against a job description
localats-py audit resume.txt job.txt --model-dir /path/to/model-pack --json

# Include quoted evidence spans from the resume
localats-py audit resume.txt job.txt --model-dir /path/to/model-pack --include-quotes --json
```

If `--model-dir` (or `LOCALATS_MODEL_DIR`) is omitted, `localats-py` checks the default cache directory at `${XDG_CACHE_HOME:-$HOME/.cache}/localats/models`.

| Command | Exit 0 | Exit 2 | Exit 1 |
| --- | --- | --- | --- |
| `audit` | Strong Match | Valid non-strong match | Error |
| `model-status` | Verified pack ready | Model missing | Integrity failure or error |

## Models & Privacy

- All commands run offline and verify model weights and tokenizers against pinned SHA-256 digests and exact byte sizes before loading.
- Input files are capped at 25 MiB UTF-8 text, with character limits of 200,000 characters for resumes and 20,000 characters for job descriptions.
- Audit summaries omit document wording unless `--include-quotes` is explicitly requested.
- See [localats.com](https://localats.com/) and [localats.com/benchmarks/](https://localats.com/benchmarks/) for model tiers, benchmarks, and licenses.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](https://github.com/cognical-si/localats/blob/main/LICENSE).
