# PISA BM25, Stopwords (`lucene33`), and Hybrid Fusion Benchmarks

All Parts A, B, and C evaluations were run by pairing local **PISA BM25** (`concat`, `title_repeat=2`, `pisa_default`, `porter2`, `block_simdbp`, `block_max_wand`, `k1=1.50`, `b=0.80`, `top_k=500`) against Kaggle GPU T4 dense outputs symlinked read-only from `/home/rahul/searchis/kaggle/` (`beir_data`, `beir_cache`, `beir_embs`, `beir_results`, `rankings`, `qwen3_150k_embs`) into `/home/rahul/bettervester/kaggle/`. `/home/rahul/searchis` remains clean and untouched.

> **Post-hoc disclosure (Historical Sections 1–3 vs. Phase 1 Closeout Sections 5–9):** Sections 1–3 preserve the earlier exploratory Parts A–C benchmark suite where `title_repeat=2` (`r=2`) and the per-dataset maximum fusion weights (such as `curated_300` `convex_minmax_a0.50`) were identified **post-hoc** in-sample. **Sections 5–9** document the tightened **Phase 1 Closeout** (`nosw` default), which locks BM25 `(k1, b, top_k)` across all 4 datasets, evaluates out-of-sample global fusion rules via LODO minimax-regret (`max_abs_drop <= 0.005` primary + `<= 0.010` sensitivity) and 5-fold query CV ceilings (`repeats=1`, single-arm fallback enabled), fixes `convex_dbsf` `+3σ` upper-clamp ties, and audits all rank-1 misses on `curated_300`.

---

## Historical Parts A–C Reference (Post-Hoc `title_repeat=2` & In-Sample Maxima)

## 1. PISA BM25 + Stopwords (`nosw` vs. `lucene33`, Local CPU)

| Dataset (Docs, Queries) | SW | nDCG@10 | MRR@10 | S@1 | R@100 | Total MB | Serving MB | Build s | p50 / p95 ms (int.) | `q_bh` (`nosw`→`luc33`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SciFact** (`5,183`, `n=300`) | `nosw` | 0.6923 | 0.6578 | 0.5667 | 0.9193 | 11.82 | 2.10 | 1.10 | 0.35 / 0.86 | — |
| | `lucene33` | 0.6916 | 0.6579 | 0.5700 | 0.9193 | **9.81** | **2.01** | 1.12 | **0.18 / 0.42** (`-49%`) | `1.00` (ns) |
| **SCIDOCS** (`25,657`, `n=1,000`) | `nosw` | 0.1610 | 0.2802 | 0.1910 | 0.3650 | 46.76 | 7.59 | 5.43 | 0.81 / 1.90 | — |
| | `lucene33` | 0.1612 | 0.2803 | 0.1890 | 0.3656 | **37.71** | **7.17** | 6.36 | **0.45 / 1.04** (`-44%`) | `0.95` (ns) |
| **curated_300** (`150,001`, `n=300`) | `nosw` | 0.9313 | 0.9284 | 0.9067 | 0.9883 | 242.50 | 30.35 | 19.15 | 4.01 / 9.56 | — |
| | `lucene33` | 0.9282 | 0.9245 | 0.9033 | 0.9850 | **193.88** | **28.23** | 19.33 | **2.69 / 6.25** (`-33%`) | `0.0625` (ns) |
| **TREC-COVID** (`171,332`, `n=50`) | `nosw` | 0.6093 | 0.8557 | 0.7800 | 0.1108 | 277.68 | 35.37 | 22.02 | 6.57 / 12.29 | — |
| | `lucene33` | 0.5901 | 0.8833 | 0.8200 | 0.1094 | **226.41** | **33.05** | 23.56 | **3.11 / 9.09** (`-53%`) | `0.104` (ns) |

> **Note:** `lucene33` cuts internal `p50` by **33–53%** and total disk by **17–20%** (`serving` bytes drop 4–7%) with no FDR-significant quality loss on any dataset (though `curated_300` `nDCG@10` dips `-0.0031` and pooled `low+medium` `n=68` `MRR@10` dips `0.8176 → 0.8043`). All 33 Lucene English function words survived PISA's `Porter2Stemmer` intact (`was` remains `was`). For Phase 1 closeout, **`nosw` stays the default** everywhere until 3.27M full-corpus scale benchmarking.

## 2. Historical Fusion Sweeps (`nDCG@10`, 10k boot/perm, BH-FDR `m=80`, `α=0.05`, Post-Hoc In-Sample Maxima)

Best fusion delta is measured against the **stronger single arm** (`bm25_only` or `dense_only`). These numbers reflect the original 12-arm grid (`a ∈ {0.30, 0.40, 0.50, 0.60, 0.70}`) and report in-sample maxima without out-of-sample locking.

| Dataset | PISA SW | Dense Model | `bm25` | `dense` | `rrf_k60` | `a=0.30` | `a=0.40` | `a=0.50` | Best In-Sample (`Δ` vs best single, `q_bh`, post-hoc) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **curated_300** | `nosw` | `Qwen3-0.6B` | 0.9313 | 0.9240 | 0.9474 | 0.9608 | 0.9663 | **0.9686** | `convex a=0.50` (`+0.0374`, `q=0.0007` **SIG**) |
| **curated_300** | `lucene33` | `Qwen3-0.6B` | 0.9282 | 0.9240 | 0.9435 | 0.9603 | 0.9661 | **0.9665** | `convex a=0.50` (`+0.0383`, `q=0.0007` **SIG**) |
| **SciFact** | `nosw` | `MiniLM` | 0.6923 | 0.6553 | 0.7189 | 0.7120 | 0.7260 | 0.7312 | `convex a=0.60` `0.7339` (`+0.0416`, `q=0.0002` **SIG**) |
| **SciFact** | `nosw` | `bge-small` | 0.6923 | 0.7128 | 0.7299 | 0.7329 | **0.7412** | 0.7367 | `convex a=0.40` (`+0.0285`, `q=0.0141` **SIG**) |
| **SciFact** | `nosw` | `Qwen3-0.6B` | 0.6923 | 0.6999 | 0.7376 | 0.7347 | 0.7381 | 0.7442 | `convex a=0.60` `0.7444` (`+0.0445`, `q=0.0062` **SIG**) |
| **SciFact** | `lucene33` | `MiniLM` | 0.6916 | 0.6553 | 0.7190 | 0.7112 | 0.7260 | **0.7315** | `convex a=0.50` (`+0.0399`, `q=0.0002` **SIG**) |
| **SciFact** | `lucene33` | `bge-small` | 0.6916 | 0.7128 | 0.7258 | 0.7321 | **0.7391** | 0.7339 | `convex a=0.40` (`+0.0263`, `q=0.0320` **SIG**) |
| **SciFact** | `lucene33` | `Qwen3-0.6B` | 0.6916 | 0.6999 | 0.7321 | 0.7312 | 0.7384 | **0.7425** | `convex a=0.50` (`+0.0426`, `q=0.0063` **SIG**) |
| **SCIDOCS** | `nosw` | `MiniLM` | 0.1610 | 0.2158 | 0.2029 | **0.2175** | 0.2129 | 0.2082 | `convex a=0.30` (`+0.0017`, `q=0.58` ns) |
| **SCIDOCS** | `nosw` | `bge-small` | 0.1610 | 0.2054 | 0.1974 | **0.2069** | 0.2045 | 0.2004 | `convex a=0.30` (`+0.0015`, `q=0.68` ns) |
| **SCIDOCS** | `nosw` | `Qwen3-0.6B` | 0.1610 | **0.2274** | 0.2039 | 0.2238 | 0.2193 | 0.2106 | `convex a=0.30` (`-0.0036`, `q=0.15` ns) |
| **SCIDOCS** | `lucene33` | `MiniLM` | 0.1612 | 0.2158 | 0.2029 | **0.2181** | 0.2138 | 0.2086 | `convex a=0.30` (`+0.0023`, `q=0.46` ns) |
| **SCIDOCS** | `lucene33` | `bge-small` | 0.1612 | 0.2054 | 0.1979 | **0.2073** | 0.2049 | 0.2017 | `convex a=0.30` (`+0.0019`, `q=0.54` ns) |
| **SCIDOCS** | `lucene33` | `Qwen3-0.6B` | 0.1612 | **0.2274** | 0.2049 | 0.2240 | 0.2196 | 0.2116 | `convex a=0.30` (`-0.0035`, `q=0.17` ns) |
| **TREC-COVID** | `nosw` | `MiniLM` | 0.6093 | 0.4603 | 0.6719 | 0.5646 | 0.6062 | 0.6594 | `convex a=0.60` `0.6779` (`+0.0687`, `q=0.0007` **SIG**) |
| **TREC-COVID** | `nosw` | `bge-small` | 0.6093 | 0.7587 | 0.7662 | 0.7828 | **0.7889** | 0.7676 | `convex a=0.40` (`+0.0301`, `q=0.099` ns) |
| **TREC-COVID** | `nosw` | `Qwen3-0.6B` | 0.6093 | **0.8922** | 0.8415 | 0.8813 | 0.8690 | 0.8331 | `wrrf 0.30/0.70` `0.8820` (`-0.0103`, `q=0.39` ns) |
| **TREC-COVID** | `lucene33` | `MiniLM` | 0.5901 | 0.4603 | 0.6606 | 0.5627 | 0.6103 | 0.6509 | `wrrf 0.60/0.40` `0.6618` (`+0.0717`, `q=0.0013` **SIG**) |
| **TREC-COVID** | `lucene33` | `bge-small` | 0.5901 | 0.7587 | 0.7666 | **0.7831** | 0.7811 | 0.7643 | `convex a=0.30` (`+0.0244`, `q=0.12` ns) |
| **TREC-COVID** | `lucene33` | `Qwen3-0.6B` | 0.5901 | **0.8922** | 0.8425 | 0.8819 | 0.8705 | 0.8377 | `wrrf 0.30/0.70` `0.8825` (`-0.0097`, `q=0.48` ns) |

## 3. Historical Post-Hoc `curated_300` (`Qwen3-0.6B`) Highlights (`convex_minmax_a0.50`, `nosw`)

- **`MRR@10`:** **`0.9670`** (`+0.0386`, 95% CI `[0.0204, 0.0584]`, `q_bh=0.0007` vs. BM25; **`+0.0502`**, `[0.0267, 0.0754]`, `q_bh=0.0011` vs. Qwen3-0.6B)
- **`S@1`:** **`0.9533`** (`+0.0467`, `q_bh=0.0042` vs. BM25; `+0.0667`, `q_bh=0.0021` vs. Qwen3-0.6B), **`R@100`:** **`1.0000`**
- **Pooled `low+medium` (`n=68`) `MRR@10`:** **`0.9357`** (`+0.1180`, `q_bh=0.0040` vs. BM25; `+0.0343`, `q_bh=0.58` ns vs. Qwen3-0.6B). With `lucene33` + `a=0.40`, `low+medium` hits **`0.9441`**.
- Unweighted `rrf_k60` was **not** FDR-significant on `MRR@10` on `curated_300` (`q_bh=0.317` vs. BM25, `0.116` vs. Qwen3-0.6B).

## 4. Historical Source Reports

- `curated_300`: `runs/pisa_eval/stopword_ablation/fusion_curated300_pisa_r2_nosw_qwen3.json`, `runs/pisa_eval/stopword_ablation/fusion_curated300_pisa_r2_lucene33_qwen3.json`
- Stopword comparisons: `runs/pisa_eval/stopword_ablation/compare_scifact_sw_lucene33.json`, `runs/pisa_eval/stopword_ablation/compare_arxiv150k_sw_lucene33.json`, `runs/pisa_eval/stopword_ablation/compare_scidocs_sw_lucene33.json`, `runs/pisa_eval/stopword_ablation/compare_trec_covid_sw_lucene33.json`
- BEIR fusion sweeps: `runs/pisa_eval/stopword_ablation/fusion_{scifact,scidocs,trec-covid}_pisa_r2_{nosw,lucene33}_*.json`

---

## Tightened Phase 1 Closeout (`nosw` Default, Steps 1–4)

## 5. Verified Data Provenance, Embedding Parity & Resolved Model Artifacts

- **Full arXiv Corpus Scale:** `data/processed/corpus_clean.parquet` contains **`3,268,322` rows (`3.27M`)** — full-scale Phase 2+ evaluations target `3.27M` documents rather than `3.06M`.
- **4/4 Bit-for-Bit SHA-256 Parity Verified** across `corpus.jsonl`, `queries.jsonl`, and `qrels/test.tsv` against Kaggle inputs (`kaggle/beir_data/*` and `data/beir/arxiv_silver_synth_curated/`):

| Dataset | Docs | Queries | `corpus_sha256` | `queries_sha256` | `qrels_sha256` |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **`curated_300`** (`arxiv_silver_synth`) | `150,001` | `300` | `2861fb7f2da8ffb71ad46342d1ff3055b00ac2f53564fe599dcffc6fa5891566` | `d0a1841e4659f793c5a584f421c0431b369ecb65641b92dff52e02ff4267ae1c` | `425c7edb076fe293d334210f111ff0f57e5ffe8f7b4bf5347fa6740cba6966dc` |
| **`scifact`** | `5,183` | `300` | `dec31c8182f3d744c7d2c09423756fd1d17cbef75808db13ba01cc0aab4d1ac6` | `8ff84a7c903f722981cd8d595c022660140c51867b27608a6d4910db86080313` | `0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c` |
| **`scidocs`** | `25,657` | `1,000` | `328bb38854179c83ee40d4f49fae2ef7209ede7163785193cbdcd5906b28eecc` | `3c85b68419bd579ff52edb58f9e7b32eb3d18bc83435edb71dbb68aaf79531d6` | `dcd3d7f77417294bb6f338537f3c28d8a5ea72b30fe6633f407fa85528767e35` |
| **`trec-covid`** | `171,332` | `50` | `aded69896598665082316d00df487d22212cc5a8611db05db34eb40d04ed00d7` | `78f4b76bfef251a0baf37a6cea5c4ba8376cb4536c34635709aaa4a2783b208c` | `10669ab7d526cb04f52079139fd88c3d467a0776441b046567f540582798982b` |

- `curated_300` `silver_manifest.json` SHA-256: `67a5d59275c5cedaf6aac8be742de77a54d8dc51a13d453eeb0642252dddd2c8`.
- **Dense Embedding Parity & Resolved `SciFact` `MiniLM` Discrepancy:**
  - All cached document embeddings (`kaggle/beir_cache/arxiv_silver_synth/`, `kaggle/beir_embs/{scifact,scidocs,trec-covid}/`, `kaggle/qwen3_150k_embs/`) use `max_seq_length=512`, `dtype="float16"`, and `doc_prefix=""` (no document prefix; `Qwen/Qwen3-Embedding-0.6B` uses its built-in `query_prompt_name="query"` with `attn_implementation="sdpa"` at query time only).
  - For Step 3 (`curated_300` `MiniLM` and `bge-small`), **only the 300 queries** were encoded locally on CPU while reusing verified fp16 document embeddings from `kaggle/beir_cache` (`encode_sec=0.0`, SHA-256 verified).
  - The prior `SciFact` `MiniLM` discrepancy (`0.6451` old baseline vs. `0.6553` Kaggle) was traced to sequence truncation + dtype: the old `eval/results/beir_scifact_sentence-transformers__all-MiniLM-L6-v2.json` cache used `MiniLM`'s default `256`-token limit (`float32`), whereas Kaggle encoded with `max_seq_length=512` (`float16`, rowwise cosine `min=0.7611`, `p05=0.9108`, `mean=0.9703`, `max=1.000`).

---

## 6. Step 1 — Locking BM25 `(k1, b)` & Serving Candidate Depth (`nosw`, All 4 Datasets)

### 6.1 `(k1, b)` Ablation (`concat`, `r=2` post-hoc, `pisa_default`, `porter2`, `block_simdbp`, `block_max_wand`, `nosw`, `top_k=500`)

Paired deltas vs. `(k1=1.50, b=0.80)` use `10,000` bootstrap resamples / paired permutations with BH-FDR (`m=8` tests per dataset = `2` alternative pairs × `4` metrics, `α=0.05`). For the `curated_300 low+medium` (`n=68`) exploratory sub-slice, reported exact permutation `p`-values sit outside each dataset's primary `m=8` BH-FDR family.

| Dataset (`n`) | `(k1, b)` | nDCG@10 (`Δ`, `q_bh` / `p`) | MRR@10 (`Δ`, `q_bh` / `p`) | S@1 (`Δ`, `q_bh` / `p`) | R@100 (`Δ`, `q_bh` / `p`) | p50 / p95 ms (int.) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`curated_300`** (`300`) | **`(1.50, 0.80)`** | `0.9313` (ref) | `0.9284` (ref) | `0.9067` (ref) | `0.9883` (ref) | `4.010 / 9.563` | Baseline |
| | `(1.20, 0.75)` | `0.9331` (`+0.0019`, `q=0.4375`) | `0.9303` (`+0.0019`, `q=0.4375`) | `0.9067` (`0.0000`, `q=1.0000`) | `0.9883` (`0.0000`, `q=1.0000`) | `4.188 / 10.242` | ns |
| | `(0.90, 0.40)` | `0.9429` (`+0.0116`, `q=0.0312` **SIG**) | `0.9402` (`+0.0117`, `q=0.0312` **SIG**) | `0.9167` (`+0.0100`, `q=0.4375`) | `0.9883` (`0.0000`, `q=1.0000`) | `3.978 / 9.799` | Dataset-specific |
| **`curated_300` `low+med`** (`68`, unadj. exact `p`) | `(1.50, 0.80)` | `0.8250` (ref) | `0.8176` (ref) | `0.7794` (ref) | `0.9485` (ref) | — | Reference slice |
| | `(1.20, 0.75)` | `0.8237` (`-0.0013`, `p=1.0`) | `0.8158` (`-0.0018`, `p=1.0`) | `0.7794` (`0.0000`, `p=1.0`) | `0.9485` (`0.0000`, `p=1.0`) | — | ns |
| | `(0.90, 0.40)` | `0.8371` (`+0.0121`, `p=0.3145`) | `0.8280` (`+0.0103`, `p=0.3516`) | `0.7941` (`+0.0147`, `p=1.0`) | `0.9485` (`0.0000`, `p=1.0`) | — | ns |
| **`SciFact`** (`300`) | **`(1.50, 0.80)`** | `0.6923` (ref) | `0.6578` (ref) | `0.5667` (ref) | `0.9193` (ref) | `0.350 / 0.864` | Baseline |
| | `(1.20, 0.75)` | `0.6940` (`+0.0017`, `q=1.0000`) | `0.6581` (`+0.0003`, `q=1.0000`) | `0.5633` (`-0.0033`, `q=1.0000`) | `0.9193` (`0.0000`, `q=1.0000`) | `0.365 / 0.910` | ns |
| | `(0.90, 0.40)` | `0.6839` (`-0.0084`, `q=1.0000`) | `0.6515` (`-0.0063`, `q=1.0000`) | `0.5633` (`-0.0033`, `q=1.0000`) | `0.9203` (`+0.0010`, `q=1.0000`) | `0.364 / 0.903` | Degrades |
| **`SCIDOCS`** (`1,000`) | **`(1.50, 0.80)`** | **`0.1610`** (ref) | **`0.2802`** (ref) | `0.1910` (ref) | **`0.3650`** (ref) | `0.810 / 1.900` | Baseline (best) |
| | `(1.20, 0.75)` | `0.1585` (`-0.0025`, `q=0.0146` **SIG DROP**) | `0.2771` (`-0.0030`, `q=0.2570`) | `0.1880` (`-0.0030`, `q=0.6329`) | `0.3621` (`-0.0029`, `q=0.0696`) | `0.770 / 1.730` | **Hurts `n=1,000`** |
| | `(0.90, 0.40)` | `0.1520` (`-0.0090`, `q=0.0004` **SIG DROP**) | `0.2638` (`-0.0163`, `q=0.0008` **SIG DROP**) | `0.1770` (`-0.0140`, `q=0.0708`) | `0.3521` (`-0.0129`, `q=0.0004` **SIG DROP**) | `0.749 / 1.681` | **Hurts `n=1,000`** |
| **`TREC-COVID`** (`50`) | **`(1.50, 0.80)`** | `0.6093` (ref) | `0.8557` (ref) | `0.7800` (ref) | `0.1108` (ref) | `6.568 / 12.288` | Baseline |
| | `(1.20, 0.75)` | `0.6232` (`+0.0140`, `q=0.5277`) | `0.8912` (`+0.0356`, `q=0.5277`) | `0.8400` (`+0.0600`, `q=0.5277`) | `0.1105` (`-0.0003`, `q=0.9994`) | `6.779 / 12.749` | `n=50` ns |
| | `(0.90, 0.40)` | `0.5935` (`-0.0158`, `q=0.7423`) | `0.8490` (`-0.0067`, `q=0.9994`) | `0.7800` (`0.0000`, `q=1.0000`) | `0.1070` (`-0.0038`, `q=0.5277`) | `6.226 / 12.095` | Degrades |

- **Lock Decision (`(k1=1.50, b=0.80)` LOCKED):** Neither alternative holds broadly across all 4 datasets. `(1.20, 0.75)` significantly drops `nDCG@10` on the largest query set (`SCIDOCS` `n=1,000`, `q_bh=0.0146`), while `(0.90, 0.40)` significantly improves only `curated_300` while inflicting significant drops on `SCIDOCS` (`nDCG@10`, `MRR@10`, `R@100`) and non-significant drops on `SciFact` and `TREC-COVID`.

### 6.2 Serving Depth Check (`top_k ∈ {100, 200, 500}` Internal Latency & Locked-Fusion Quality)

PISA internal latency (`PisaBM25Searcher.batch_search(..., measure_internal_latency=True)`) on the locked `(1.50, 0.80, nosw)` indexes paired with depth-truncated fusion under each encoder's primary locked rule (`Qwen3` `convex_bm25cap_a0.15`, `bge-small` `convex_dbsf_a0.30`, `MiniLM` `convex_dbsf_a0.40`):

> **Latency jitter note:** `top_k=500` on `curated_300` measured `4.010 / 9.563 ms` in Section 6.1 and `4.145 / 10.292 ms` in the standalone depth sweep below (normal cross-run CPU measurement jitter across separate PISA `batch_search` invocations).

| Dataset | `top_k=100` p50 / p95 ms | `top_k=200` p50 / p95 ms | `top_k=500` p50 / p95 ms | `Qwen3` (`bm25cap_a0.15`) nDCG / R@100 (`100 → 200 → 500`) | `bge-small` (`dbsf_a0.30`) nDCG / R@100 (`100 → 200 → 500`) | `MiniLM` (`dbsf_a0.40`) nDCG / R@100 (`100 → 200 → 500`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`curated_300`** (`150k`) | `3.304 / 8.836` | `3.512 / 9.098` | `4.145 / 10.292` | `0.9350 / 1.0000` → `0.9330 / 0.9983` → `0.9332 / 0.9983` | `0.9235 / 0.9983` → `0.9328 / 0.9950` → `0.9365 / 0.9983` | `0.9202 / 0.9967` → `0.9242 / 0.9933` → `0.9263 / 0.9983` |
| **`SciFact`** (`5.2k`) | `0.245 / 0.727` | `0.288 / 0.787` | `0.375 / 0.902` | `0.7071 / 0.9600` → `0.7073 / 0.9500` → `0.7042 / 0.9500` | `0.7356 / 0.9583` → `0.7398 / 0.9683` → `0.7400 / 0.9683` | `0.7323 / 0.9550` → `0.7328 / 0.9617` → `0.7309 / 0.9650` |
| **`SCIDOCS`** (`25.7k`) | `0.515 / 1.337` | `0.619 / 1.482` | `0.826 / 1.921` | `0.2268 / 0.4723` → `0.2268 / 0.4935` → `0.2278 / 0.4936` | `0.2071 / 0.4621` → `0.2060 / 0.4668` → `0.2067 / 0.4688` | `0.2137 / 0.5023` → `0.2133 / 0.4976` → `0.2128 / 0.4881` |
| **`TREC-COVID`** (`171k`) | `4.672 / 10.478` | `5.540 / 11.773` | `6.828 / 13.743` | `0.8837 / 0.1674` → `0.8831 / 0.1864` → `0.8875 / 0.1870` | `0.7801 / 0.1342` → `0.7849 / 0.1409` → `0.7902 / 0.1474` | `0.5933 / 0.0953` → `0.6253 / 0.0993` → `0.6466 / 0.1094` |

- **Depth Decision (`top_k=500` LOCKED):** Truncating to `top_k=100` loses `-0.0533` `nDCG@10` on `TREC-COVID` (`MiniLM`), `-0.0213` `R@100` on `SCIDOCS` (`Qwen3`), `-0.0130` `nDCG@10` on `curated_300` (`bge-small`), and `-0.0141` `R@100` on `TREC-COVID` (`MiniLM`). Keeping `top_k=500` retains `<7 ms` PISA internal `p50` across all corpora up to `171k` docs (`top_k=200` remains a fast secondary fallback at `3.5–5.5 ms` `p50`).

---

## 7. Step 2 — Upgraded Fusion Specifications, DBSF Clipping Fix & Statistical Protocol

- **34-Arm Grid (`eval/fusion_sweep.py`):** `bm25_only`, `dense_only`, unweighted `rrf_k60` (`1.0/1.0`), 4 `wrrf_k60` configs (`0.30/0.70`, `0.40/0.60`, `0.60/0.40`, `0.70/0.30`; inputs deduplicated via `_dedup_hits`), and 27 convex combinations (`alpha_bm25 ∈ {0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70}`, `alpha_dense = 1 - alpha_bm25`) across 3 normalization modes at candidate depth `500`:
  - **`convex_minmax`:** Per-query `(s - min) / (max - min)` on each ranked list; missing doc from a list defaults to `0.0`. Edge rules: empty list → `{}`; singleton (`len == 1`) → `1.0`; constant tie (`len > 1, max == min`) → `0.5`.
  - **`convex_dbsf` (unclipped upper tail):** Per-query **`max(0.0, 0.5 + (s - mu) / (6.0 * sigma))`** with population std (`ddof=0`), missing doc = `0.0`, empty → `{}`, `len == 1` → `1.0`, `len > 1, sigma == 0` → `0.5`. Removing the upper `+1.0` clamp (`s > mu + 3*sigma`) keeps extreme top hits strictly monotonic (`> 1.0`) while retaining the `0.0` lower clamp so retrieved low-tail docs never drop below missing-doc `0.0`.
  - **`convex_bm25cap`:** BM25 uses saturated non-spiky normalization `max(0.0, s) / (max(0.0, s) + c)` with **fixed constant `c = 10.0`** (not tuned on test sets); dense uses per-query min-max normalization (`empty → {}`, `len == 1 → 1.0`, `len > 1 const → 0.5`); missing doc = `0.0`.
- **Root-Cause Diagnosis & Fix for Earlier `convex_dbsf` Hard `+3σ` Clamp Collapse:**
  - *Original pathology (`clip(..., 0.0, 1.0)`):* Because top-500 score distributions are right-skewed relative to the 500-doc tail, `s > mu + 3*sigma` occurred regularly (~`7` docs per query). On `curated_300` (`Qwen3-0.6B`), the hard `+3σ` upper clamp flattened a mean of **`7.12` BM25 docs** (`median=7, max=17`) and **`7.29` dense docs** (`median=7, max=14`) to exact **`1.0`**, with **`297/300` queries having `>1` doc clamped to `1.0` in both lists**. Under `convex_dbsf_a0.50`, **`189/300` queries tied at exact fused score `1.0` (`>1` doc)**, and **`166/189` (`87.8%`) lost rank `#1` purely to lexicographical `doc_id` sorting** (`(-score, doc_id)` ordering earlier `1109.xxxx–25xx.xxxx` distractors ahead of `26xx.xxxxx` 2026 targets). Even on `TREC-COVID` (`n=50`), `48/50` (`MiniLM`) and `42/50` (`Qwen3`) queries had `>1` doc clamped to `1.0` in both lists.
  - *Verified fix (`max(0.0, ...)` without upper clamp):* Re-running all 12 sweeps recorded **`0` `clamped_to_0_0_docs`** everywhere while tracking `2,135` BM25 (`300/300` queries) and `2,168–2,188` dense (`300/300` queries) unclipped upper-tail docs on `curated_300`. Rank-1 score ties under `convex_dbsf` dropped to **`0/108`** arms on `curated_300`, `SciFact`, `SCIDOCS`, and `Qwen3`/`bge-small` `TREC-COVID` (only `1` tie at `a=0.60/0.70` on `TREC-COVID` `MiniLM`). On `curated_300` `Qwen3`, `convex_dbsf_a0.40` reached **`0.9717` `nDCG@10`** and **`convex_dbsf_a0.50` hit `0.9707`**, while `empty`/`singleton_1_0`/`zero_std_0_5`/`clamped_negative`/`tie_const_0_5` triggers remained **`0`** across all `12` sweeps.
- **Unclipped `convex_dbsf` Peak Leverage Caveat (for `3.27M` extrapolation):** Removing the upper clamp fixes `+3σ` ties, but BM25 top-500 distributions are more right-skewed than dense cosine tails across all 4 datasets, shifting effective peak leverage toward BM25 (`bm25_max / dense_max`): `curated_300` (`Qwen3`) BM25 peak med `2.129` (`p95=3.093, max=3.692`) vs. dense `1.792` (`p95=2.513, max=3.031`, ratio med **`1.192×`**, `p95=1.625×`, `max=1.874×`); `SciFact` (`MiniLM`) med `1.903` (`max=3.657`) vs. `1.459` (`max=2.743`); `SCIDOCS` (`Qwen3`) med `1.466` (`max=2.796`) vs. `1.367` (`max=2.221`); `TREC-COVID` (`Qwen3`) med `1.298` (`max=2.314`) vs. `1.193` (`max=1.732`). Thus nominal `alpha_bm25` does **not** correspond to equal peak score scaling when extrapolating to `3.27M` docs.
- **Scale-Safe LODO Minimax-Regret Locking (`eval/lock_fusion.py`):**
  1. Select one global rule per encoder over all 4 datasets prioritizing configs whose `max_abs_drop <= max_drop` (`0.005` primary; `0.010` sensitivity) in `nDCG@10` vs. stronger single arm on **every** dataset, breaking ties by `max mean_rel_gain`; fallback minimizes max relative regret `(best_single_d - fused_d) / best_single_d`.
  2. **LODO Coarseness Caveat:** Leave-One-Dataset-Out fits on 3 heterogeneous datasets only (`lodo_limitation_note` recorded in JSON).
  3. **5-Fold Query-CV Ceiling (`cv_candidates = ["bm25_only", "dense_only"] + fusion_names`, `repeats=1` everywhere):** Including single arms allows CV to abstain when fusion hurts (e.g., `TREC-COVID` `Qwen3` picks `dense_only` `5/5` folds), and `repeats=1` on `TREC-COVID` avoids repeat-averaged variance compression while preserving strictly binary `{0, 1}` `success@1` exact Wilson CIs and uninflated permutation `p`-values.
- **Provenance & BH-FDR Family Sizes (`10,000` boot/perm, `α=0.05`):**
  - `_validate_and_group_sweeps` enforces equality across encoders on SHAs, `qids`, `bm25_arm`, `candidate_depth`, `bm25_extra_meta.pisa_config`, and all 4 `bm25_only` per-query metric arrays.
  - Family sizes: individual sweep files `m = 256`; locked `vs_best_single`, `vs_bm25_only`, `vs_dense_only`, and `query_cv_vs_best_single` `m = 48` (`3 × 4 × 4`) per regime; cross-model comparisons `m = 32` (`2 × 4 × 4`) per regime; exploratory `curated_300 low+medium` `m = 8`.

---

## 8. Step 3 — Locked Global Hybrid Benchmarks (`4 × 3` Matrix)

### 8.1 Primary Locked Global Rule (`max_abs_drop <= 0.005`) vs. Best Single, LODO OOF & Query-CV Ceiling

Every encoder satisfied `max_abs_drop <= 0.005` without fallback (`fallback=False` for all 3 encoders):

| Encoder (`Locked Rule`, Max Drop) | Dataset (`Best Single`) | Best Single nDCG | Locked nDCG (`q_best` / `q_bm25` / `q_dense`, `m=48`) | Locked MRR@10 | Locked S@1 | Locked R@100 | LODO OOF nDCG (Fold Rule) | 5-Fold QCV Ceiling nDCG (`repeats=1`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MiniLM-L6-v2`** (`convex_dbsf_a0.40`, `0.0050`) | **`curated_300`** (`bm25_only`) | `0.9313` | `0.9263` (`1.0000` / `0.7013` / **`0.0003`**) | `0.9167` | `0.8833` | `0.9983` | `0.9263` (`dbsf_a0.40`) | `0.9417` (`dbsf_a0.60/0.70`) |
| | **`SciFact`** (`bm25_only`) | `0.6923` | **`0.7309`** (**`0.0048`** / **`0.0005`** / **`0.0003`**) | `0.6959` | `0.5967` | `0.9650` | `0.7309` (`dbsf_a0.40`) | `0.7310` (`dbsf_a0.50/0.60, minmax_a0.60`) |
| | **`SCIDOCS`** (`dense_only`) | `0.2158` | `0.2128` (`0.7535` / **`0.0003`** / `0.5332`) | `0.3562` | `0.2500` | `0.4881` | `0.1965` (`dbsf_a0.60`) | `0.2207` (`dbsf_a0.15` 5/5) |
| | **`TREC-COVID`** (`bm25_only`) | `0.6093` | `0.6466` (`0.5000` / `0.2560` / **`0.0003`**) | `0.8291` | `0.7400` | `0.1094` | `0.6466` (`dbsf_a0.40`) | `0.6999` (`dbsf_a0.60` 5/5) |
| **`bge-small-en-v1.5`** (`convex_dbsf_a0.30`, `-0.0013`) | **`curated_300`** (`bm25_only`) | `0.9313` | `0.9365` (`1.0000` / `0.7205` / **`0.0003`**) | `0.9305` | `0.9067` | `0.9983` | `0.8911` (`bm25cap_a0.40`) | `0.9471` (`dbsf_a0.60` 4/5, `minmax_a0.60` 1/5) |
| | **`SciFact`** (`dense_only`) | `0.7128` | **`0.7400`** (**`0.0296`** / **`0.0005`** / **`0.0108`**) | `0.7061` | `0.6267` | `0.9683` | `0.7400` (`dbsf_a0.30`) | `0.7393` (`bm25cap_a0.70` 4/5, `dbsf_a0.50` 1/5) |
| | **`SCIDOCS`** (`dense_only`) | `0.2054` | `0.2067` (`1.0000` / **`0.0003`** / `0.8518`) | `0.3488` | `0.2400` | `0.4688` | `0.2041` (`dbsf_a0.40`) | `0.2100` (`dbsf_a0.15/0.20`) |
| | **`TREC-COVID`** (`dense_only`) | `0.7587` | `0.7902` (`0.1852` / **`0.0003`** / `0.0812`) | `0.9629` | `0.9400` | `0.1474` | `0.7902` (`dbsf_a0.30`) | `0.7859` (`bm25cap_a0.40/0.25, minmax_a0.40`) |
| **`Qwen3-Embedding-0.6B`** (`convex_bm25cap_a0.15`, `0.0048`) | **`curated_300`** (`bm25_only`) | `0.9313` | `0.9332` (`1.0000` / `0.9477` / **`0.0019`**) | `0.9273` | `0.9000` | `0.9983` | `0.9332` (`bm25cap_a0.15`) | `0.9679` (`dbsf_a0.40/0.50`) |
| | **`SciFact`** (`dense_only`) | `0.6999` | `0.7042` (`0.6268` / `0.6548` / `0.4626`) | `0.6694` | `0.5733` | `0.9500` | `0.7002` (`bm25cap_a0.10`) | `0.7499` (`dbsf_a0.50` 5/5) |
| | **`SCIDOCS`** (`dense_only`) | `0.2274` | `0.2278` (`1.0000` / **`0.0003`** / `0.9136`) | `0.3792` | `0.2580` | `0.4936` | `0.2278` (`bm25cap_a0.15`) | `0.2289` (`dbsf_a0.10` 5/5) |
| | **`TREC-COVID`** (`dense_only`) | `0.8922` | `0.8875` (`0.6498` / **`0.0003`** / `0.4716`) | `0.9567` | `0.9200` | `0.1870` | `0.8799` (`dbsf_a0.20`) | `0.8922` (**`dense_only` 5/5**) |

### 8.2 Sensitivity Comparison (`max_abs_drop <= 0.010`) & `TREC-COVID` `n=50` Noise-Cliff Caveat

> **Why report `<= 0.010` sensitivity without promoting it post-hoc:** Because `TREC-COVID` has only **`n=50` queries**, a hard `max_abs_drop <= 0.005` cutoff acts as a noise-sensitive cliff whenever a strong dense encoder (`Qwen3` `0.8922`) outperforms BM25 (`0.6093`). Under `<= 0.005`, `Qwen3` barely clears the cutoff with **`convex_bm25cap_a0.15`** (`max_drop = 0.0048`, `mean_rel_gain = +0.0011` / `+0.11%`), throttling BM25 weight. At `<= 0.010` (`max_drop = 0.0076`, just `0.0026` past the `0.005` cliff / `+0.0028` above `bm25cap_a0.15`'s drop), `Qwen3` unlocks **`convex_dbsf_a0.15`** (**`mean_rel_gain = +0.0146` / `+1.46%`**, **`12.8×` (`~13×`) higher**), showing that the apparent `Qwen3` `SciFact` deficit under `<= 0.005` came from BM25 throttling. However, **do not promote `<= 0.010` post-hoc** as primary: under `<= 0.010`, `MiniLM` moves to `convex_dbsf_a0.50` and suffers an **FDR-significant `nDCG@10` drop on `SCIDOCS` (`n=1,000`, `0.2158 → 0.2059`, `Δ = -0.0099`, `95% CI [-0.0174, -0.0026]`, `p_perm = 0.0093`, `q_bh = 0.0466` SIG DROP)**.

| Encoder (`Sensitivity Rule <= 0.010`, Max Drop, Mean Rel Gain) | Dataset | Sens. nDCG (`q_best`, `m=48`) | Sens. MRR@10 | Sens. S@1 | Sens. R@100 | LODO OOF nDCG (Fold Rule) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`MiniLM-L6-v2`** (`convex_dbsf_a0.50`, `0.0099`, **`+0.0355`**) | `curated_300` | `0.9357` (`0.7960`) | `0.9304` | `0.9067` | `1.0000` | `0.9357` (`dbsf_a0.50`) |
| | `SciFact` | **`0.7349`** (**`0.0010`**) | `0.7012` | `0.6067` | `0.9650` | `0.7349` (`dbsf_a0.50`) |
| | `SCIDOCS` | `0.2059` (`0.0466` **DROP**) | `0.3460` | `0.2390` | `0.4741` | `0.1965` (`dbsf_a0.60`) |
| | `TREC-COVID` | **`0.6835`** (**`0.0213`**) | `0.8750` | `0.8000` | `0.1198` | `0.6466` (`dbsf_a0.40`) |
| **`bge-small-en-v1.5`** (`convex_dbsf_a0.30`, `-0.0013`, `+0.0229`) | *(unchanged across all 4 datasets)* | `0.9365 / 0.7400 / 0.2067 / 0.7902` | `0.9305 / 0.7061 / 0.3488 / 0.9629` | `0.9067 / 0.6267 / 0.2400 / 0.9400` | `0.9983 / 0.9683 / 0.4688 / 0.1474` | *(same as `<=0.005`)* |
| **`Qwen3-Embedding-0.6B`** (`convex_dbsf_a0.15`, `0.0076`, **`+0.0146`**) | `curated_300` | **`0.9565`** (`0.1089`) | **`0.9539`** | **`0.9367`** | **`1.0000`** | `0.9565` (`dbsf_a0.15`) |
| | `SciFact` | **`0.7262`** (**`0.0096`**) | `0.6904` | `0.5967` | `0.9600` | `0.7262` (`dbsf_a0.15`) |
| | `SCIDOCS` | `0.2279` (`0.8724`) | `0.3825` | `0.2630` | `0.4925` | `0.2253` (`minmax_a0.25`) |
| | `TREC-COVID` | `0.8846` (`0.4508`) | `0.9500` | `0.9000` | `0.1880` | `0.8799` (`dbsf_a0.20`) |

### 8.3 `curated_300` Pooled `low+medium` Lexical-Overlap Slice (`n=68`)

| Regime | System (`Locked Rule`) | MRR@10 | nDCG@10 | S@1 | R@100 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline** | Best Single (`PISA BM25`) | `0.8176` | `0.8250` | `0.7794` | `0.9485` |
| **Primary `<=0.005`** | PISA + `MiniLM` (`convex_dbsf_a0.40`) | `0.8385` | `0.8571` | `0.7794` | `1.0000` |
| | PISA + `bge-small` (`convex_dbsf_a0.30`) | `0.8506` | `0.8685` | `0.7941` | `1.0000` |
| | PISA + `Qwen3-0.6B` (`convex_bm25cap_a0.15`) | `0.9142` | `0.9157` | `0.8824` | `1.0000` |
| **Sensitivity `<=0.010`** | PISA + `MiniLM` (`convex_dbsf_a0.50`) | `0.8526` | `0.8662` | `0.8088` | `1.0000` |
| | PISA + `Qwen3-0.6B` (`convex_dbsf_a0.15`) | **`0.9436`** | **`0.9436`** | **`0.9265`** | **`1.0000`** |

### 8.4 Cross-Model Paired Comparisons (`m=32` Primary Family; `Qwen3` vs. `bge-small` / `MiniLM`)

All deltas are **`(PISA + Qwen3) − (PISA + Comparator)`**:

| Regime | Comparison | Dataset | Δ nDCG@10 (`q_bh`) | Δ MRR@10 (`q_bh`) | Δ S@1 (`q_bh`) | Δ R@100 (`q_bh`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`<=0.005`** | **`Qwen3 [bm25cap_a0.15] − bge-small [dbsf_a0.30]`** | `curated_300` (`300`) | `-0.0033` (`0.9522`) | `-0.0032` (`0.9733`) | `-0.0067` (`0.9903`) | `0.0000` (`1.0000`) |
| | | `SciFact` (`300`) | **`-0.0358`** (`0.0177` **SIG**) | **`-0.0367`** (`0.0426` **SIG**) | `-0.0533` (`0.0519`) | `-0.0183` (`0.2188`) |
| | | `SCIDOCS` (`1,000`) | **`+0.0211`** (`0.0005` **SIG**) | **`+0.0304`** (`0.0043` **SIG**) | `+0.0180` (`0.2857`) | **`+0.0248`** (`0.0005` **SIG**) |
| | | `TREC-COVID` (`50`) | **`+0.0972`** (`0.0005` **SIG**) | `-0.0062` (`1.0000`) | `-0.0200` (`1.0000`) | **`+0.0395`** (`0.0005` **SIG**) |
| **`<=0.005`** | **`Qwen3 [bm25cap_a0.15] − MiniLM [dbsf_a0.40]`** | `curated_300` (`300`) | `+0.0069` (`0.7399`) | `+0.0105` (`0.6911`) | `+0.0167` (`0.7279`) | `0.0000` (`1.0000`) |
| | | `SciFact` (`300`) | `-0.0267` (`0.1508`) | `-0.0265` (`0.2236`) | `-0.0233` (`0.6634`) | `-0.0150` (`0.4184`) |
| | | `SCIDOCS` (`1,000`) | **`+0.0150`** (`0.0018` **SIG**) | **`+0.0230`** (`0.0269` **SIG**) | `+0.0080` (`0.7331`) | `+0.0055` (`0.4184`) |
| | | `TREC-COVID` (`50`) | **`+0.2409`** (`0.0005` **SIG**) | **`+0.1276`** (`0.0020` **SIG**) | **`+0.1800`** (`0.0125` **SIG**) | **`+0.0776`** (`0.0005` **SIG**) |
| **`<=0.010`** | **`Qwen3 [dbsf_a0.15] − bge-small [dbsf_a0.30]`** | `curated_300` (`300`) | `+0.0200` (`0.0890`) | `+0.0235` (`0.0890`) | `+0.0300` (`0.1804`) | `+0.0017` (`1.0000`) |
| | | `SciFact` (`300`) | `-0.0138` (`0.3074` ns) | `-0.0157` (`0.3074` ns) | `-0.0300` (`0.2347` ns) | `-0.0083` (`0.5714`) |
| | | `SCIDOCS` (`1,000`) | **`+0.0213`** (`0.0004` **SIG**) | **`+0.0337`** (`0.0004` **SIG**) | `+0.0230` (`0.0890`) | **`+0.0237`** (`0.0004` **SIG**) |
| | | `TREC-COVID` (`50`) | **`+0.0944`** (`0.0004` **SIG**) | `-0.0129` (`0.5714`) | `-0.0400` (`0.5714`) | **`+0.0406`** (`0.0004` **SIG**) |
| **`<=0.010`** | **`Qwen3 [dbsf_a0.15] − MiniLM [dbsf_a0.50]`** | `curated_300` (`300`) | `+0.0208` (`0.0890`) | `+0.0235` (`0.0890`) | `+0.0300` (`0.1804`) | `0.0000` (`1.0000`) |
| | | `SciFact` (`300`) | `-0.0087` (`0.5714` ns) | `-0.0108` (`0.5714` ns) | `-0.0100` (`0.8269` ns) | `-0.0050` (`0.8269`) |
| | | `SCIDOCS` (`1,000`) | **`+0.0221`** (`0.0004` **SIG**) | **`+0.0365`** (`0.0004` **SIG**) | `+0.0240` (`0.0890`) | **`+0.0184`** (`0.0010` **SIG**) |
| | | `TREC-COVID` (`50`) | **`+0.2012`** (`0.0004` **SIG**) | `+0.0750` (`0.0890`) | `+0.1000` (`0.2738`) | **`+0.0682`** (`0.0004` **SIG**) |

- **Exploratory `curated_300` `low+medium` (`n=68`) Cross-Model Comparisons (`m=8` Separate Family, `q_bh_exploratory`):**
  - Primary `<=0.005` (`Qwen3 [bm25cap_a0.15]`):
    - `Qwen3 − bge-small`: `MRR@10` `+0.0636` (`p=0.1229`, `q_exp=0.2387` ns); `nDCG@10` `+0.0471` (`q_exp=0.2387`); `S@1` `+0.0882` (`q_exp=0.2781`); `R@100` `0.0000` (`1.0000`).
    - `Qwen3 − MiniLM`: `MRR@10` `+0.0757` (`p=0.0889`, `q_exp=0.2387` ns); `nDCG@10` `+0.0586` (`q_exp=0.2387`); `S@1` `+0.1029` (`q_exp=0.2387`); `R@100` `0.0000` (`1.0000`).
  - Sensitivity `<=0.010` (`Qwen3 [dbsf_a0.15]`):
    - `Qwen3 − bge-small`: `MRR@10` **`+0.0930`** (`p=0.0097`, **`q_exp=0.0366` SIG**); `nDCG@10` **`+0.0751`** (`p=0.0072`, **`q_exp=0.0366` SIG**); `S@1` **`+0.1324`** (`p=0.0229`, **`q_exp=0.0366` SIG**); `R@100` `0.0000`.
    - `Qwen3 − MiniLM`: `MRR@10` **`+0.0910`** (`p=0.0210`, **`q_exp=0.0366` SIG**); `nDCG@10` **`+0.0775`** (`p=0.0190`, **`q_exp=0.0366` SIG**); `S@1` `+0.1176` (`p=0.0558`, `q_exp=0.0744` ns); `R@100` `0.0000`.

---

## 9. Step 4 — Read-Only Rank-1 Miss Audits (`curated_300`) & Source Reports

Audited against frozen 4-system blind two-seed `gpt-6-luna` judgments (`data/judge_runs/full_306/`, `pools_306_key.jsonl`):

| Audit Run (`locked_config`, Scope) | S@1 (`Hits / 300`) | Rank-1 Misses | Pool Classification | Judged Relation | Target Rank #1 in BM25 / Dense | By Style (`kw / meth / q / vague`) | By Overlap (`high / med / low`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Primary `<=0.005`** (`convex_bm25cap_a0.15`) | `0.9000` (`270/300`) | **`30`** | **`30/30 judged_in_pool`**, **`0` out-of-pool** | **`30/30 target_strictly_higher_genuine_miss`** | `bm25=1`: **`22/30`**, `dense=1`: **`0/30`** | `6 / 10 / 4 / 10` | `22 / 7 / 1` |
| **Sensitivity `<=0.010`** (`convex_dbsf_a0.15`) | **`0.9367`** (`281/300`) | **`19`** | **`19/19 judged_in_pool`**, **`0` out-of-pool** | **`19/19 target_strictly_higher_genuine_miss`** | `bm25=1`: **`11/19`**, `dense=1`: **`0/19`** | `1 / 9 / 1 / 8` | `14 / 4 / 1` |

- Across every miss in both audits, the rank-1 distractor came from `Qwen3`'s top-10 (`30/30` primary; `19/19` sensitivity) while **`0` out-of-pool PISA-only errors** occurred, confirming PISA introduces zero unjudged false positives at rank `#1`. Switching from saturated `convex_bm25cap_a0.15` to unclipped `convex_dbsf_a0.15` eliminates `11` of those `22` exact-match BM25 overrides (`keyword` misses drop `6 → 1`, `question` misses drop `4 → 1`).
- Primary miss examples (`convex_bm25cap_a0.15`, all canonical `(3, 3)`): `synth_0006` (`keyword`, `bm25_r=1`, `qwen3_r=2` → `fused_r=2`, `2610.12303` vs `1808.02123` `(2,2)`); `synth_0167` (`vague`, `bm25_r=1`, `qwen3_r=2` → `fused_r=2`, `2601.11876` vs `2301.01704` `(2,2)`); `synth_0008` (`methodology`, `bm25_r=4`, `qwen3_r=91` → `fused_r=49`, `2609.01051` vs `2512.00884` `(2,2)`); `synth_0027` (`vague`, `bm25_r=3`, `qwen3_r=4` → `fused_r=2`, `2605.11365` vs `2404.16663` `(2,3)`); `synth_0135` (`vague`, `bm25_r=None`, `qwen3_r=31` → `fused_r=35`, `2604.25850` vs `2611.22299` `(2,3)`).

### Phase 1 Closeout Source Artifacts (`/home/rahul/bettervester/runs/pisa_eval/`)

- Step 1 `(k1, b)` & depth latency:
  - `runs/pisa_eval/k1b_sweep/compare_{curated300,scifact,scidocs,trec_covid}_k1b.json`
  - `runs/pisa_eval/depth_latency_check.json`
- Step 3 locked sweeps, LODO/QCV summary & depth checks:
  - `runs/pisa_eval/locked_sweeps/fusion_{curated300,scifact,scidocs,trec_covid}_{minilm,bge,qwen3}.json`
  - `runs/pisa_eval/locked_fusion_summary.json`
  - `runs/pisa_eval/depth_fusion_check/{curated300,scifact,scidocs,trec_covid}_{minilm,bge,qwen3}_d{100,200}.json`
- Step 4 read-only miss audits:
  - `runs/pisa_eval/miss_audits/curated300_miss_audit.json` (`<=0.005` primary `convex_bm25cap_a0.15`)
  - `runs/pisa_eval/miss_audits/curated300_miss_audit_sens010.json` (`<=0.010` sensitivity `convex_dbsf_a0.15`)
