# Bettervester

Phase 2 workspace for the redesigned BM25 engine, hard-negative mining, Matryoshka dense retriever, cross-encoder reranker, and quantized indexing — isolated from frozen Arcvester 1.0 in `/home/rahul/searchis`.

## Layout

- **`creatia/`** — New BM25 implementation and Phase 2 training/indexing code , lexical pipeline name
- **`croatia/`** — The to be trained model name
- **`eval/`** — Editable copy of the evaluation harness, pool builder, judge scripts, and scorecard comparator.
- **`eval/results/` & `eval/results_curated_300/`** — Copied frozen Arcvester 1.0 baseline JSON scorecards for paired comparisons (`.bm25_cache` intentionally omitted).
- **`runs/`** — Local writable directory for new BM25 indexes, caches, checkpoints, and scorecards.
- **`arcvester_2.0_plan.md`, `build_dataset.py`, `audit-dataset.py`, `review_ui.py`, `optimaztion-decisions.txt`, `requirements.txt`** — Copied from `/home/rahul/searchis` (original repo stays clean at `f4b7007`).

## Symlinked Shared Assets (Treat as Read-Only)

| Path | Target |
| :--- | :--- |
| `.venv` | `/home/rahul/searchis/.venv` |
| `legacy_engine` | `/home/rahul/searchis/core_engine` |
| `dataset` | `/home/rahul/searchis/dataset` |
| `data/processed/subset_150k.parquet` | `/home/rahul/searchis/data/processed/subset_150k.parquet` |
| `data/beir/*` | `/home/rahul/searchis/data/beir/{scifact,arxiv_silver_synth*}` |
| `kaggle/beir_cache`, `kaggle/qwen3_150k_embs` | `/home/rahul/searchis/kaggle/...` |
| `judge_runs`, `judge_runs_306` | `/home/rahul/searchis/judge_runs{,_306}` |

> **Warning:** Never pass a symlinked directory (`kaggle/beir_cache`, `data/beir/*`) as a writable `--cache-dir` or `--output-dir`, or writes will mutate `/home/rahul/searchis`. Always write new indexes and scorecards under `runs/` (or another local directory inside `/home/rahul/bettervester`).

## Baseline Compatibility (`legacy_engine`)

Arcvester 1.0's `core_engine` uses internal `from core_engine...` imports and pickled `arcvester_bm25.pkl` references `core_engine.inverted_index.InvertedIndex`. `eval/beir_harness.py` resolves `legacy_engine`'s target parent (`/home/rahul/searchis`) onto `sys.path` only when `core_engine` is not already importable, so `legacy_engine` stays cleanly separated from `bettervester/` while existing baselines and pickles keep working.

## Quick Verification

```bash
.venv/bin/python eval/test_scorecards.py
```
