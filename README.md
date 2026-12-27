# ConStruct-UA

**Structured Extraction from Ukrainian Procurement Contracts**

ConStruct-UA is a benchmark for schema-driven structured information extraction from real Ukrainian public procurement contracts sourced from [Prozorro](https://prozorro.gov.ua/uk) (2016–2026).

- **63 manually curated contracts** across 12 procurement domains (`493` files, `1,715` rendered pages, ~974 MB)
- **Real-world document complexity**: scans, Ukrainian handwriting, multi-page specifications, office documents (`.docx`, `.doc`, `.rtf`, `.xlsx`), archives (`.zip`, `.7z`), and additional agreements that amend earlier contract terms
- **Schema-driven evaluation**: 45 leaf fields nested up to 4 levels deep (`src/schemas/full_schema.json`), scored with per-field exact match, fuzzy match (`token_set_ratio >= 0.7`), greedy array alignment, and `_alternatives` support, reporting micro and macro F1

## Paper

The paper LaTeX source and figures are located in [`paper/`](paper/):

- LaTeX source: [`paper/main.tex`](paper/main.tex)
- Figures: [`paper/imgs/`](paper/imgs/)

To compile the PDF locally (requires a LaTeX distribution with Cyrillic/Ukrainian Babel support, e.g. TeX Live with `texlive-lang-cyrillic`):

```bash
cd paper
latexmk -pdf main.tex
```

## Quick Setup for Benchmarking

### 1. Prerequisites

- Python 3.12 (`>=3.9`) and [`uv`](https://docs.astral.sh/uv/) (or `pip`)
- **LibreOffice** (`soffice` on `PATH`) — converts `.doc`, `.docx`, `.rtf`, `.xlsx`, etc. to PDF before page rendering
- **7-Zip** (`7z` on `PATH`) — unpacks `.zip` / `.7z` / `.rar` attachments

On Debian/Ubuntu:

```bash
sudo apt-get install libreoffice p7zip-full
```

### 2. Clone and Install Dependencies

```bash
git clone https://github.com/horch-labs/construct-ua-bench.git
cd construct-ua-bench
uv sync
```

<details>
<summary>Alternative: pip or including the Prozorro API docs submodule</summary>

With `pip`:

```bash
pip install -r requirements.txt
```

To also fetch the optional Prozorro API documentation submodule (`.context/openprocurement.api`):

```bash
git submodule update --init --recursive
```

</details>

### 3. Get the Benchmark Dataset

The contract files are not committed to git. Download the [ConStruct-UA dataset folder](https://drive.google.com/drive/folders/13lPpHatOFHesjns2aR-5LlCqpaV479rg) into `./bench` so that each contract follows the layout:

```text
bench/
├── domains.csv
└── <contract-id>/
    ├── contract.json
    └── documents/
```

Alternatively, you can mirror the folder via the Google Drive API using `uv run python -m src.download` (see the docstring in [`src/download.py`](src/download.py) for OAuth setup).

### 4. Configure API Keys

Create a `.env` file in the repository root with the API key(s) for the provider(s) you plan to evaluate (LiteLLM convention):

```env
GEMINI_API_KEY=...
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
DEEPSEEK_API_KEY=...
MISTRAL_API_KEY=...
COHERE_API_KEY=...
XAI_API_KEY=...
ZAI_API_KEY=...
OPENROUTER_API_KEY=...
GROQ_API_KEY=...
```

Supported `--provider` values: `openai`, `anthropic`, `gemini`, `deepseek`, `groq`, `zai`, `cohere`, `mistral`, `openrouter`, `xai`, and `vllm`.

### 5. Run the Benchmark

Run on a single contract first to verify your setup:

```bash
uv run python -m src.bench gemini-4-hydrogen --provider gemini --contract UA-2016-10-10-001036-b-b1
```

Run on all 63 contracts:

```bash
uv run python -m src.bench gemini-4-hydrogen --provider gemini
```

Run against a self-hosted OpenAI-compatible / vLLM endpoint:

```bash
uv run python -m src.bench <served-model-name> --provider vllm --api-base http://localhost:8000/v1
```

Results (predictions, reasoning traces, token usage, cost, and errors) are written incrementally to `results/bench.sqlite`. Re-running the same command automatically resumes from where it stopped; pass `--retry-failed` to re-run previously failed contracts.

Common CLI flags (`uv run python -m src.bench --help`):

- `--provider`: LiteLLM provider name (default: `openai`)
- `--contract <ID>`: run only the specified contract ID (repeatable)
- `--schema full|det`: schema and prompt variant (default: `full`)
- `--reasoning-effort none|minimal|low|medium|high`: reasoning effort for reasoning models (default: `medium`)
- `--max-tokens <N>`: max completion tokens per request (default: `32768`)
- `--wait <SECONDS>`: minimum pause between requests for rate-limited tiers
- `--bench <PATH>` / `--db <PATH>`: custom dataset directory or SQLite output path

You can also evaluate a standalone prediction JSON against a gold `contract.json`:

```bash
uv run python -m src.eval_jsons path/to/pred.json bench/<contract-id>/contract.json
```

## Repository Layout

- [`paper/`](paper/) — Paper LaTeX source (`main.tex`) and figures (`imgs/`)
- [`src/bench.py`](src/bench.py) — Benchmark runner and SQLite result logger
- [`src/eval.py`](src/eval.py) & [`src/normalize.py`](src/normalize.py) — Schema-driven evaluator and Ukrainian text/abbreviation normalizer
- [`src/doc.py`](src/doc.py) — Document-to-JPEG page renderer (PDF, images, Office docs, archives)
- [`src/schemas/`](src/schemas/) — Extraction JSON schemas (`full_schema.json`, `det_schema.json`, `api_schema.json`)
- [`src/prompts.py`](src/prompts.py) — Zero-shot extraction prompt templates
- [`smoke-bench.sh`](smoke-bench.sh) — One-contract smoke test across providers
