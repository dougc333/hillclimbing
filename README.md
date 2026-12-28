# Multimodal Structured Extraction Hillclimbing

Two public, replicable multimodal structured extraction benchmarks set up for **Gemini (`GEMINI_API_KEY`)**:

1. **[`cord-v2/`](./cord-v2/)** — `naver-clova-ix/cord-v2` (receipt images → hierarchical line-item JSON) with a self-contained deterministic eval harness and reflective hillclimbing loop.
2. **[`extract-bench/`](./extract-bench/)** — `llamaindex/ExtractBench` (multi-page enterprise PDFs with arbitrary JSON schemas) using the official `run-llama/ExtractBench` harness and built-in Gemini pipelines.

---

## 1. CORD-v2 (Receipts → Hierarchical JSON)

### What's included
- `data/validation/` (100 receipts) and `data/test/` (100 receipts) downloaded from Hugging Face (`naver-clova-ix/cord-v2`).
- `schema.py` — Pydantic `CordReceipt` schema for Gemini structured outputs (`response_schema`).
- `metrics.py` — Deterministic scorer computing order-invariant **Mean Field F1**, **Exact JSON Match**, **Total Price Accuracy**, and **Schema Valid Rate**, plus per-receipt missing/extra field diffs.
- `extract.py` — Runs Gemini over any split and saves artifacts to `runs/<run_name>/`.
- `hillclimb.py` — Reflective hillclimbing loop: evaluates baseline on `validation`, feeds worst failure diffs to a proposer Gemini model (`gemini-2.5-pro`), accepts mutations only when validation Mean Field F1 improves, and checks the winner on held-out `test`.

### Quick Start
```bash
cd /Users/dc/hillclimbing/cord-v2
export GEMINI_API_KEY="your-key"   # or copy .env.example -> .env

# 1. Run unit tests for the deterministic scorer
uv run pytest -v

# 2. Run the baseline prompt on 20 validation receipts
uv run python extract.py --split validation --limit 20 --model gemini-2.5-flash

# 3. Run 4 iterations of reflective hillclimbing + held-out test check
uv run python hillclimb.py --iterations 4 --val-limit 20 --test-limit 20 \
  --model gemini-2.5-flash --proposer-model gemini-2.5-pro
```

To also download the 800-receipt `train` split (e.g., for few-shot selection):
```bash
uv run python download_data.py --splits train
```

---

## 2. ExtractBench (Enterprise PDFs → Dynamic JSON Schemas)

### What's included
- Official `run-llama/ExtractBench` repo synced with `uv sync --extra google-gemini`.
- The 6-document `--test` subset is pre-downloaded in `extract-bench/data/test/`.

### Quick Start
```bash
cd /Users/dc/hillclimbing/extract-bench
export GEMINI_API_KEY="your-key"   # or add to .env (see .env.example)

# Inspect dataset status & available Gemini pipelines
uv run extract-bench status --test
uv run extract-bench pipelines | grep -i gemini

# Run a Gemini one-shot baseline on the 6-document test subset
uv run extract-bench run gemini_3_5_flash_extract_oneshot_structured_output_file --test

# View interactive HTML report
uv run extract-bench serve gemini_3_5_flash_extract_oneshot_structured_output_file
```

To download the full 370-document ExtractBench dataset (or ExtractBench Pro):
```bash
uv run extract-bench download
# or: uv run extract-bench download --dataset pro
```
# hillclimbing
