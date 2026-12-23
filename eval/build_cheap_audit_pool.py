#!/usr/bin/env python3
"""Build blind retrieval candidate pools from Arcvester BM25 and dense models.

Backward compatible with the original 50-query, 3-system setup (BM25, BGE-small,
MiniLM), and extended for uniform Step 2 pooling across all 306 queries with
Qwen3-Embedding-0.6B (`--all-queries --include-qwen3`) and repeatable read-only
`--emb-cache-dir` paths.

Dense document embeddings are validated via SHA-256 metadata before any model
weights are loaded, and read-only BM25 caches inside `--emb-cache-dir` are
reused without mutating those directories.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.beir_harness import (  # noqa: E402
    doc_ids_sha256,
    encode_doc_texts_normalized,
    encode_query_texts_normalized,
    format_doc_text,
    get_model_cfg,
    init_dense_encoder,
    load_beir,
    resolve_cached_dense_artifacts,
    run_bm25_arm,
    sha256_file,
    validate_embedding_cache,
    write_embedding_metadata,
)


DATASET = "arxiv_silver_synth"
BASE_MODELS = (
    ("bge_small_en_v1_5", "BAAI/bge-small-en-v1.5"),
    ("minilm_l6_v2", "sentence-transformers/all-MiniLM-L6-v2"),
)
QWEN3_MODEL = ("qwen3_0_6b", "Qwen/Qwen3-Embedding-0.6B")
MODELS = BASE_MODELS


def corpus_fingerprint(doc_ids: list[str], corpus: dict) -> str:
    digest = hashlib.sha256()
    for doc_id in doc_ids:
        fields = corpus[doc_id]
        for value in (doc_id, fields["title"], fields["text"]):
            digest.update(value.encode("utf-8"))
            digest.update(b"\0")
    return digest.hexdigest()


def write_json_atomic(path: Path, value: object) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value), encoding="utf-8")
    os.replace(temp, path)


def resolve_bm25_cache_readonly(
    search_dirs: list[Path],
    dataset_name: str,
    corpus_sha256: str,
    num_docs: int,
    *,
    allow_unverified_cache: bool = False,
) -> Path | None:
    """Find and verify a read-only BM25 index inside explicit cache dirs."""
    for base in search_dirs:
        if not base.exists():
            raise FileNotFoundError(f"--emb-cache-dir does not exist: {base}")
        for cand_dir in (base / dataset_name, base):
            index_path = cand_dir / "arcvester_bm25.pkl"
            meta_path = Path(str(index_path) + ".meta.json")
            if not index_path.exists():
                continue
            if not meta_path.exists():
                if allow_unverified_cache:
                    print(
                        f"[{DATASET}] WARNING: using unverified BM25 cache (missing .meta.json): {index_path}"
                    )
                    return index_path
                raise ValueError(
                    f"BM25 cache missing metadata file: {meta_path} "
                    "(pass --allow-unverified-cache to use it anyway)."
                )
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Corrupt BM25 metadata at {meta_path}: {exc}") from exc
            if (
                not isinstance(meta, dict)
                or meta.get("corpus_sha256") != corpus_sha256
                or meta.get("num_docs") != num_docs
                or meta.get("index_sha256") != sha256_file(index_path)
            ):
                raise ValueError(
                    f"Stale or mismatched BM25 cache at {index_path} "
                    f"(expected corpus_sha256={corpus_sha256}, num_docs={num_docs})"
                )
            return index_path
    return None


def search_bm25_readonly(
    index_path: Path,
    queries: dict[str, str],
    *,
    b: float,
    k1: float,
    top_k: int,
) -> dict[str, list[str]]:
    from core_engine.lexical_searcher import LexicalSearcher

    print(f"[{DATASET}] Using verified read-only BM25 cache: {index_path}")
    searcher = LexicalSearcher(str(index_path))
    run: dict[str, list[str]] = {}
    for qid, qtext in queries.items():
        hits = searcher.search(qtext, top_k=top_k, b=b, k1=k1)
        run[qid] = [str(doc_id) for doc_id, _ in hits]
    del searcher
    gc.collect()
    return run


def load_validated_dense_cache_from_dirs(
    *,
    dataset_name: str,
    model_name: str,
    cfg: dict,
    doc_ids: list[str],
    corpus_sha256: str | None,
    cache_dir: Path,
    emb_cache_dirs: list[Path],
    max_seq_length: int = 512,
    allow_unverified_cache: bool = False,
):
    """Look up and SHA-256 validate cached dense embeddings across 1+ dirs."""
    import numpy as np

    safe_model = model_name.replace("/", "__")
    if emb_cache_dirs:
        for emb_root in emb_cache_dirs:
            if not emb_root.exists():
                raise FileNotFoundError(f"--emb-cache-dir does not exist: {emb_root}")
        found = resolve_cached_dense_artifacts(emb_cache_dirs, dataset_name, safe_model)
        if found is None:
            checked = ", ".join(str(p) for p in emb_cache_dirs)
            raise FileNotFoundError(
                f"Missing cached embeddings for {model_name} under explicit --emb-cache-dir "
                f"path(s): [{checked}] (checked <dir>/{dataset_name} and <dir>)."
            )
    else:
        found = resolve_cached_dense_artifacts([cache_dir], dataset_name, safe_model)
        if found is None:
            return None

    emb_path, ids_path, meta_path = found
    cached_embs = np.load(emb_path, mmap_mode="r")
    cached_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    meta = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_path.exists()
        else None
    )
    validate_embedding_cache(
        expected_doc_ids=doc_ids,
        corpus_sha256=corpus_sha256,
        model_name=model_name,
        cfg=cfg,
        cached_ids=cached_ids,
        cached_shape=cached_embs.shape,
        meta=meta,
        max_seq_length=max_seq_length,
        cached_dtype=cached_embs.dtype,
        emb_path=emb_path,
        ids_path=ids_path,
        require_meta=not allow_unverified_cache,
        verify_embs_sha256=True,
    )
    return cached_embs, str(np.dtype(cached_embs.dtype)), emb_path


def dense_run_with_resumable_cache(
    corpus: dict,
    queries: dict[str, str],
    model_name: str,
    cache_dir: Path,
    batch_size: int,
    checkpoint_docs: int,
    top_k: int,
    *,
    emb_cache_dir: Path | None = None,
    emb_cache_dirs: list[Path] | None = None,
    corpus_path: Path | None = None,
    corpus_sha256: str | None = None,
    allow_unverified_cache: bool = False,
) -> dict[str, list[str]]:
    import faiss
    import numpy as np
    import torch

    doc_ids = list(corpus)
    cfg = get_model_cfg(model_name)
    resolved_corpus_sha = (
        corpus_sha256
        if corpus_sha256 is not None
        else (sha256_file(corpus_path) if corpus_path is not None and corpus_path.exists() else None)
    )
    if resolved_corpus_sha is None and not allow_unverified_cache:
        raise ValueError(
            "Cannot verify corpus SHA-256 in dense_run_with_resumable_cache: "
            "pass corpus_path or corpus_sha256 (or allow_unverified_cache=True)."
        )

    explicit_dirs: list[Path] = []
    if emb_cache_dirs:
        explicit_dirs.extend(Path(p) for p in emb_cache_dirs)
    if emb_cache_dir is not None:
        p = Path(emb_cache_dir)
        if p not in explicit_dirs:
            explicit_dirs.append(p)

    safe_model = model_name.replace("/", "__")

    # Validate existing cache or explicit --emb-cache-dir path(s) BEFORE loading model onto GPU
    cached = load_validated_dense_cache_from_dirs(
        dataset_name=DATASET,
        model_name=model_name,
        cfg=cfg,
        doc_ids=doc_ids,
        corpus_sha256=resolved_corpus_sha,
        cache_dir=Path(cache_dir),
        emb_cache_dirs=explicit_dirs,
        max_seq_length=512,
        allow_unverified_cache=allow_unverified_cache,
    )

    model, cfg, device, _, model_revision = init_dense_encoder(
        model_name, max_seq_length=512
    )

    model_cache = Path(cache_dir) / DATASET
    model_cache.mkdir(parents=True, exist_ok=True)
    emb_path = model_cache / f"embs_{safe_model}.npy"
    ids_path = model_cache / f"ids_{safe_model}.json"
    meta_path = model_cache / f"embs_{safe_model}.meta.json"
    partial_path = model_cache / f"embs_{safe_model}.partial.npy"
    progress_path = model_cache / f"embs_{safe_model}.progress.json"
    fingerprint = resolved_corpus_sha or corpus_fingerprint(doc_ids, corpus)

    if cached is not None:
        doc_embs, cache_dtype_str, c_emb_path = cached
        print(f"[{model_name}] Using completed embedding cache ({cache_dtype_str}): {c_emb_path}")
    else:
        get_dim = getattr(model, "get_embedding_dimension", None)
        dimension = int(get_dim() if callable(get_dim) else model.get_sentence_embedding_dimension())
        expected_state = {
            "model": model_name,
            "fingerprint": fingerprint,
            "rows": len(doc_ids),
            "dimension": dimension,
            "dtype": "float16",
            "max_seq_length": 512,
            "doc_prefix": cfg["doc_prefix"],
            "query_prefix": cfg["query_prefix"],
            "query_prompt_name": cfg["query_prompt_name"],
        }
        completed = 0
        state = None
        if partial_path.exists() and progress_path.exists():
            try:
                state = json.loads(progress_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                state = None
        if state and all(state.get(k) == v for k, v in expected_state.items()):
            completed = min(int(state.get("completed_rows", 0)), len(doc_ids))
            doc_embs = np.load(partial_path, mmap_mode="r+")
            if doc_embs.shape != (len(doc_ids), dimension) or doc_embs.dtype != np.float16:
                doc_embs = None
                completed = 0
        else:
            doc_embs = None
        if doc_embs is None:
            partial_path.unlink(missing_ok=True)
            progress_path.unlink(missing_ok=True)
            doc_embs = np.lib.format.open_memmap(
                partial_path,
                mode="w+",
                dtype=np.float16,
                shape=(len(doc_ids), dimension),
            )
            write_json_atomic(
                progress_path,
                {**expected_state, "completed_rows": 0},
            )

        print(
            f"[{model_name}] Encoding {len(doc_ids):,} docs on {device}; "
            f"resuming at {completed:,}."
        )
        doc_prefix = cfg["doc_prefix"]
        for start in range(completed, len(doc_ids), checkpoint_docs):
            end = min(start + checkpoint_docs, len(doc_ids))
            texts = [
                format_doc_text(corpus[doc_id], doc_prefix)
                for doc_id in doc_ids[start:end]
            ]
            encoded = encode_doc_texts_normalized(
                model, texts, batch_size=batch_size, show_progress_bar=False
            )
            if not np.isfinite(encoded).all():
                raise RuntimeError(
                    f"Non-finite values in encoded batch {start}..{end} for {model_name}"
                )
            doc_embs[start:end] = np.ascontiguousarray(encoded.astype(np.float16))
            doc_embs.flush()
            write_json_atomic(
                progress_path,
                {**expected_state, "completed_rows": end},
            )
            print(f"[{model_name}] Cached {end:,}/{len(doc_ids):,} documents.")

        del doc_embs
        # Write ids and meta BEFORE moving partial_path -> emb_path so partial crash stays resumable
        partial_sha = sha256_file(partial_path)
        write_json_atomic(ids_path, doc_ids)
        write_embedding_metadata(
            meta_path,
            {
                "model_name": model_name,
                "model_revision": model_revision,
                "dataset": DATASET,
                "corpus_sha256": resolved_corpus_sha,
                "doc_ids_sha256": doc_ids_sha256(doc_ids),
                "num_docs": len(doc_ids),
                "dimension": dimension,
                "dtype": "float16",
                "normalized": True,
                "l2_normalized_before_fp16_cast": True,
                "max_seq_length": 512,
                "doc_prefix": cfg["doc_prefix"],
                "query_prefix": cfg["query_prefix"],
                "query_prompt_name": cfg["query_prompt_name"],
                "attn_implementation": cfg["attn_implementation"],
                "embs_filename": emb_path.name,
                "embs_sha256": partial_sha,
                "ids_filename": ids_path.name,
                "ids_sha256": sha256_file(ids_path),
            },
        )
        os.replace(partial_path, emb_path)
        progress_path.unlink(missing_ok=True)
        doc_embs = np.load(emb_path, mmap_mode="r")

    index = faiss.IndexFlatIP(int(doc_embs.shape[1]))
    index.add(np.ascontiguousarray(doc_embs, dtype=np.float32))

    q_embs, _ = encode_query_texts_normalized(model, queries, cfg)
    run: dict[str, list[str]] = {}
    for qid, query_emb in q_embs.items():
        _, hits = index.search(query_emb, top_k)
        run[qid] = [doc_ids[i] for i in hits[0] if i >= 0]

    del model, index, doc_embs
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return run


def write_jsonl(path: Path, rows: list[dict], overwrite: bool) -> None:
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/beir/arxiv_silver_synth"))
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/beir/arxiv_silver_synth/.pool_retrieval_cache"),
    )
    parser.add_argument(
        "--emb-cache-dir",
        dest="emb_cache_dirs",
        action="append",
        type=Path,
        default=[],
        help=(
            "Read-only prebuilt cache folder (repeatable; e.g. --emb-cache-dir kaggle/beir_cache "
            "--emb-cache-dir kaggle/qwen3_150k_embs). Fails loudly if missing or stale."
        ),
    )
    parser.add_argument(
        "--include-qwen3",
        action="store_true",
        help="Include Qwen/Qwen3-Embedding-0.6B (`qwen3_0_6b`) alongside BM25, BGE-small, and MiniLM.",
    )
    parser.add_argument(
        "--all-queries",
        action="store_true",
        help=(
            "Pool all queries from queries.jsonl (using canonical doc_id from silver_manifest.json "
            "and recording all_qrel_doc_ids from qrels/test.tsv) instead of human_review_50.jsonl."
        ),
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=None,
        help="Optional override path for silver_manifest.json (default: <data-dir>/silver_manifest.json).",
    )
    parser.add_argument(
        "--allow-unverified-cache",
        action="store_true",
        help="Allow legacy embedding caches lacking .meta.json (skips SHA-256 verification).",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--checkpoint-docs", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--judge-output",
        type=Path,
        default=Path("data/beir/arxiv_silver_synth/pools_cheap_judge_view.jsonl"),
    )
    parser.add_argument(
        "--key-output",
        type=Path,
        default=Path("data/beir/arxiv_silver_synth/pools_cheap_key.jsonl"),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_target_rows(
    *,
    data_dir: Path,
    all_queries_dict: dict[str, str],
    qrels: dict[str, dict[str, int]],
    corpus: dict,
    all_queries_mode: bool,
    manifest_path: Path | None = None,
) -> list[dict]:
    if not all_queries_mode:
        review_rows = [
            json.loads(line)
            for line in (data_dir / "human_review_50.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not review_rows:
            raise ValueError("Expected non-empty human_review_50.jsonl audit rows")
        target_rows = []
        for row in review_rows:
            qid = str(row["qid"])
            target_id = str(row["target_doc_id"])
            if qid not in all_queries_dict:
                raise KeyError(f"Audit qid {qid!r} is absent from queries.jsonl")
            if target_id not in corpus:
                raise ValueError(f"Target document {target_id!r} is absent from corpus")
            all_qrel_ids = sorted(qrels.get(qid, {}).keys())
            if target_id not in all_qrel_ids:
                all_qrel_ids = sorted(set(all_qrel_ids) | {target_id})
            target_rows.append(
                {
                    "qid": qid,
                    "target_doc_id": target_id,
                    "all_qrel_doc_ids": all_qrel_ids,
                }
            )
        return target_rows

    resolved_manifest = manifest_path or (data_dir / "silver_manifest.json")
    if not resolved_manifest.exists():
        raise FileNotFoundError(
            f"Missing silver_manifest.json at {resolved_manifest} (required for --all-queries "
            "to determine canonical target doc_id)"
        )
    manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    manifest_queries = manifest.get("queries")
    if not isinstance(manifest_queries, dict):
        raise ValueError(f"Invalid manifest at {resolved_manifest}: missing dict 'queries'")

    target_rows = []
    for qid in sorted(all_queries_dict):
        m_entry = manifest_queries.get(qid)
        if not isinstance(m_entry, dict) or not m_entry.get("doc_id"):
            raise KeyError(
                f"Query {qid!r} missing canonical 'doc_id' in {resolved_manifest}"
            )
        target_id = str(m_entry["doc_id"])
        if target_id not in corpus:
            raise ValueError(f"Target document {target_id!r} for qid={qid!r} is absent from corpus")
        all_qrel_ids = sorted(qrels.get(qid, {}).keys())
        if target_id not in all_qrel_ids:
            raise ValueError(
                f"Canonical target {target_id!r} for qid={qid!r} is missing from qrels/test.tsv "
                f"(found {all_qrel_ids})"
            )
        target_rows.append(
            {
                "qid": qid,
                "target_doc_id": target_id,
                "all_qrel_doc_ids": all_qrel_ids,
            }
        )
    return target_rows


def main() -> None:
    args = parse_args()
    data_dir = (ROOT / args.data_dir).resolve()
    cache_dir = (ROOT / args.cache_dir).resolve()
    emb_cache_dirs = [(ROOT / p).resolve() for p in args.emb_cache_dirs]
    judge_path = (ROOT / args.judge_output).resolve()
    key_path = (ROOT / args.key_output).resolve()
    manifest_path = (ROOT / args.manifest_path).resolve() if args.manifest_path else None
    if not args.overwrite and (judge_path.exists() or key_path.exists()):
        raise FileExistsError(
            "Pool output already exists; choose new output paths or pass --overwrite."
        )
    if args.batch_size < 1 or args.checkpoint_docs < 1 or args.top_k < 1:
        raise ValueError("batch size, checkpoint size, and top-k must be positive")

    corpus, all_queries, qrels = load_beir(
        DATASET, cache_dir=str(data_dir.parent), dataset_dir=str(data_dir)
    )
    corpus_sha = sha256_file(data_dir / "corpus.jsonl")
    target_rows = load_target_rows(
        data_dir=data_dir,
        all_queries_dict=all_queries,
        qrels=qrels,
        corpus=corpus,
        all_queries_mode=args.all_queries,
        manifest_path=manifest_path,
    )
    queries = {row["qid"]: all_queries[row["qid"]] for row in target_rows}
    selected_models = BASE_MODELS + ((QWEN3_MODEL,) if args.include_qwen3 else ())

    # Keep this first so BM25 indexing/search happens before torch is imported.
    ro_bm25 = (
        resolve_bm25_cache_readonly(
            emb_cache_dirs,
            DATASET,
            corpus_sha,
            len(corpus),
            allow_unverified_cache=args.allow_unverified_cache,
        )
        if emb_cache_dirs
        else None
    )
    if ro_bm25 is not None:
        bm25_run = search_bm25_readonly(ro_bm25, queries, b=0.80, k1=1.50, top_k=args.top_k)
    else:
        (cache_dir / DATASET).mkdir(parents=True, exist_ok=True)
        bm25_run, _, _ = run_bm25_arm(
            DATASET,
            corpus,
            queries,
            b=0.80,
            k1=1.50,
            top_k=args.top_k,
            cache_dir=str(cache_dir),
            corpus_path=str(data_dir / "corpus.jsonl"),
        )
    runs = {"arcvester_bm25": bm25_run}
    for system, model_name in selected_models:
        runs[system] = dense_run_with_resumable_cache(
            corpus,
            queries,
            model_name,
            cache_dir,
            args.batch_size,
            args.checkpoint_docs,
            args.top_k,
            emb_cache_dirs=emb_cache_dirs,
            corpus_sha256=corpus_sha,
            allow_unverified_cache=args.allow_unverified_cache,
        )

    candidate_systems = list(runs)
    rng = random.Random(args.seed)
    target_counts = Counter()
    missed_all_count = 0
    judge_rows, key_rows = [], []
    for entry in target_rows:
        qid = entry["qid"]
        target_id = entry["target_doc_id"]
        all_qrel_doc_ids = entry["all_qrel_doc_ids"]
        source_map: dict[str, set[str]] = {}
        for system, run in runs.items():
            for doc_id in dict.fromkeys(map(str, run.get(qid, []))):
                source_map.setdefault(doc_id, set()).add(system)
        target_retrieved_by = [
            system for system in candidate_systems if system in source_map.get(target_id, set())
        ]
        if not target_retrieved_by:
            missed_all_count += 1
        target_counts.update(target_retrieved_by)
        source_map.setdefault(target_id, set())

        doc_ids = sorted(source_map)
        rng.shuffle(doc_ids)
        label_to_doc_id, label_to_systems, candidates = {}, {}, []
        for position, doc_id in enumerate(doc_ids, start=1):
            label = f"C{position:02d}"
            label_to_doc_id[label] = doc_id
            label_to_systems[label] = sorted(source_map[doc_id])
            candidates.append(
                {
                    "label": label,
                    "title": corpus[doc_id]["title"],
                    "abstract": corpus[doc_id]["text"],
                }
            )
        target_label = next(
            label for label, doc_id in label_to_doc_id.items() if doc_id == target_id
        )
        judge_rows.append({"qid": qid, "query": queries[qid], "candidates": candidates})
        key_rows.append(
            {
                "qid": qid,
                "target_label": target_label,
                "target_doc_id": target_id,
                "target_retrieved_by": target_retrieved_by,
                "all_qrel_doc_ids": all_qrel_doc_ids,
                "label_to_doc_id": label_to_doc_id,
                "label_to_systems": label_to_systems,
            }
        )

    judge_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(judge_path, judge_rows, args.overwrite)
    write_jsonl(key_path, key_rows, args.overwrite)
    try:
        key_path.chmod(0o600)
    except OSError:
        pass

    mean_pool_size = sum(len(row["candidates"]) for row in judge_rows) / len(judge_rows)
    print(f"Queries: {len(judge_rows)} | mean pool size: {mean_pool_size:.2f} | systems: {candidate_systems}")
    for system in candidate_systems:
        print(f"Target retrieved by {system}: {target_counts[system]}/{len(judge_rows)}")
    print(f"Target missed by ALL systems: {missed_all_count}/{len(judge_rows)}")
    print(f"Judge view: {judge_path}")
    print(f"Private key: {key_path}")


if __name__ == "__main__":
    main()
