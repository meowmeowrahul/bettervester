# Bettervester

Phase 2 workspace for the redesigned BM25 engine, hard-negative mining, Matryoshka dense retriever, cross-encoder reranker, and quantized indexing — isolated from frozen Arcvester 1.0 in `/home/rahul/searchis`.

## Layout

- **`creatia/`** — New BM25 implementation (PISA wrapper) and Phase 2 lexical indexing code.
- **`croatia/`** — The to-be-trained model workspace.
- **`docs/`** — `arcvester_2.0_plan.md` and `pisa_fusion_benchmarks.md`.
- **`eval/`** — Active evaluation harness, fusion sweep, lock/miss-audit tooling, `analyze_codex_judge.py` (imported by `miss_audit_300.py`), scorecard comparator, and tests.
- **`eval/results/` & `eval/results_curated_300/`** — Copied frozen Arcvester 1.0 baseline JSON scorecards for paired comparisons.
- **`scripts/`** — Kaggle GPU runner (`kaggle_run_beir_dense.sh`).
- **`runs/`** — Local writable directory for new BM25 indexes, caches, checkpoints, and organized scorecards (`runs/pisa_eval/{arcvester_bm25,dense_baselines,depth_fusion_check,k1b_sweep,legacy_r1,locked_sweeps,logs,miss_audits,rankings,rankings_k1b,stopword_ablation}/`).
- **Deleted/archived files** are moved into local gitignored `.bin/` (never permanently removed). Shared dataset/review scripts (`scripts/{audit_dataset,build_dataset,review_ui}.py`) and v1 judge/pool scripts live solely in `/home/rahul/searchis`.

## Symlinked Shared Assets (Treat as Read-Only)

| Path | Target |
| :--- | :--- |
| `.venv` | `/home/rahul/searchis/.venv` |
| `legacy_engine` | `/home/rahul/searchis/core_engine` |
| `data/raw` | `/home/rahul/searchis/data/raw` |
| `data/processed/{corpus_clean,subset_150k}.parquet` | `/home/rahul/searchis/data/processed/{corpus_clean,subset_150k}.parquet` |
| `data/beir/*` | `/home/rahul/searchis/data/beir/{scifact,arxiv_silver_synth*}` |
| `data/arcvester_bm25` | `/home/rahul/searchis/data/arcvester_bm25` |
| `data/judge_runs/{pilot_50,full_306}` | `/home/rahul/searchis/data/judge_runs/{pilot_50,full_306}` |
| `kaggle/{beir_cache,beir_data,beir_embs,beir_results,qwen3_150k_embs,rankings}` | `/home/rahul/searchis/kaggle/...` |

> **Warning:** Never pass a symlinked directory (`kaggle/*`, `data/beir/*`, `data/arcvester_bm25`, `data/judge_runs/*`) as a writable `--cache-dir` or `--output-dir`, or writes will mutate `/home/rahul/searchis`. Always write new indexes and scorecards under `runs/` (or another local directory inside `/home/rahul/bettervester`).

## Baseline Compatibility (`legacy_engine`)

Arcvester 1.0's `core_engine` uses internal `from core_engine...` imports and pickled `arcvester_bm25.pkl` references `core_engine.inverted_index.InvertedIndex`. `eval/beir_harness.py` resolves `legacy_engine`'s target parent (`/home/rahul/searchis`) onto `sys.path` only when `core_engine` is not already importable, so `legacy_engine` stays cleanly separated from `bettervester/` while existing baselines and pickles keep working.

## Quick Verification

```bash
.venv/bin/python eval/test_scorecards.py
```
