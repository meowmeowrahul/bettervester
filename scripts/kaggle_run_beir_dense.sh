#!/usr/bin/env bash
# Kaggle GPU T4 runner for Parts A & C:
#   1) Curated 300 Qwen3-Embedding-0.6B top-500 ranking dump (reuses attached fp16 cache)
#   2) BEIR downloads (scifact, scidocs, trec-covid) + sharded fp16 encoding
#   3) Dense-only scoring + top-500 ranking dumps for MiniLM, bge-small, and Qwen3-0.6B
#
# Run inside a Kaggle GPU T4 notebook via "Save Version -> Save & Run All"
# after attaching your curated dataset + qwen3_150k_embs input (adjust paths below).
set -euo pipefail

REPO_DIR="${REPO_DIR:-/kaggle/working/bettervester}"
CURATED_DIR="${CURATED_DIR:-/kaggle/input/arxiv-silver-synth-curated}"
QWEN3_150K_DIR="${QWEN3_150K_DIR:-/kaggle/input/qwen3-150k-embs}"
BEIR_DIR="${BEIR_DIR:-/kaggle/working/beir_data}"
EMB_OUT="${EMB_OUT:-/kaggle/working/beir_embs}"
RESULTS_OUT="${RESULTS_OUT:-/kaggle/working/beir_results}"
RANKINGS_OUT="${RANKINGS_OUT:-/kaggle/working/rankings}"

mkdir -p "${BEIR_DIR}" "${EMB_OUT}" "${RESULTS_OUT}" "${RANKINGS_OUT}"
cd "${REPO_DIR}"

echo "=== [1/4] Curated 300: Qwen3-Embedding-0.6B top-500 rankings (reuses fp16 cache) ==="
python3 eval/beir_harness.py \
  --dataset arxiv_silver_synth \
  --dataset-dir "${CURATED_DIR}" \
  --emb-cache-dir "${QWEN3_150K_DIR}" \
  --cache-dir /kaggle/working/tmp_cache \
  --results-dir "${RESULTS_OUT}" \
  --model Qwen/Qwen3-Embedding-0.6B \
  --batch-size 32 \
  --dense-only \
  --save-rankings "${RANKINGS_OUT}" \
  --rankings-top-k 500

echo "=== [2/4] Download BEIR datasets (scifact, scidocs, trec-covid) ==="
for ds in scifact scidocs trec-covid; do
  if [ ! -d "${BEIR_DIR}/${ds}" ]; then
    python3 -c "import os, urllib.request, zipfile; ds='${ds}'; out='${BEIR_DIR}'; zp=os.path.join(out, ds+'.zip'); urllib.request.urlretrieve(f'https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{ds}.zip', zp); zipfile.ZipFile(zp).extractall(out); os.remove(zp); print('Downloaded', ds)"
  fi
done

echo "=== [3/4] Sharded fp16 encoding (resumable against Kaggle timeouts) ==="
for ds in scifact scidocs trec-covid; do
  # MiniLM-L6-v2
  python3 eval/encode_corpus_shards.py \
    --corpus-path "${BEIR_DIR}/${ds}/corpus.jsonl" \
    --dataset "${ds}" \
    --output-dir "${EMB_OUT}/${ds}" \
    --model sentence-transformers/all-MiniLM-L6-v2 \
    --batch-size 128 \
    --shard-size 25000 \
    --cleanup-shards

  # BGE-small-en-v1.5
  python3 eval/encode_corpus_shards.py \
    --corpus-path "${BEIR_DIR}/${ds}/corpus.jsonl" \
    --dataset "${ds}" \
    --output-dir "${EMB_OUT}/${ds}" \
    --model BAAI/bge-small-en-v1.5 \
    --batch-size 128 \
    --shard-size 25000 \
    --cleanup-shards

  # Qwen3-Embedding-0.6B (~1-2m scifact, ~10m scidocs, ~65-75m trec-covid on T4)
  python3 eval/encode_corpus_shards.py \
    --corpus-path "${BEIR_DIR}/${ds}/corpus.jsonl" \
    --dataset "${ds}" \
    --output-dir "${EMB_OUT}/${ds}" \
    --model Qwen/Qwen3-Embedding-0.6B \
    --batch-size 32 \
    --shard-size 10000 \
    --cleanup-shards
done

echo "=== [4/4] Dense-only scoring + top-500 ranking dumps on BEIR ==="
for ds in scifact scidocs trec-covid; do
  for model in sentence-transformers/all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5 Qwen/Qwen3-Embedding-0.6B; do
    bs=128
    if [ "${model}" = "Qwen/Qwen3-Embedding-0.6B" ]; then bs=32; fi
    python3 eval/beir_harness.py \
      --dataset "${ds}" \
      --dataset-dir "${BEIR_DIR}/${ds}" \
      --emb-cache-dir "${EMB_OUT}/${ds}" \
      --cache-dir /kaggle/working/tmp_cache \
      --results-dir "${RESULTS_OUT}" \
      --model "${model}" \
      --batch-size "${bs}" \
      --dense-only \
      --save-rankings "${RANKINGS_OUT}" \
      --rankings-top-k 500
  done
done

echo "=== Done! Download ${RANKINGS_OUT}, ${RESULTS_OUT}, and ${BEIR_DIR}/{scidocs,trec-covid} ==="
echo "Local follow-up:"
echo "  1. Run PISA BM25 (nosw + lucene33, concat r=2) on scidocs & trec-covid with --save-rankings runs/pisa_eval/rankings"
echo "  2. Run eval/fusion_sweep.py on curated_300 (pisa_bm25 + Qwen3-0.6B) and out-of-sample on scifact/scidocs/trec-covid"
