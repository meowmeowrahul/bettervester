#!/usr/bin/env python3
"""Fusion sweep over cached BM25 + dense top-K (doc_id, score) rankings JSONs.

Evaluates:
  - Single-arm baselines: bm25_only, dense_only
  - Unweighted RRF (rrf_k=60, w=1.0/1.0)
  - Weighted RRF (rrf_k=60, w_bm25/w_dense in {(0.60,0.40),(0.70,0.30),(0.40,0.60),(0.30,0.70)})
  - Convex score fusion across alpha_bm25 in
    {0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70}
    with three normalization modes:
      - `convex_minmax`: per-query min-max on both lists; missing doc = 0.0;
        constant non-empty lists map len==1 -> 1.0, len>1 tie -> 0.5, empty -> {}.
      - `convex_dbsf`: per-query DBSF `max(0.0, 0.5 + (s - mu) / (6 * sigma))`
        (population std, ddof=0; unbounded upper tail preserves ranking above +3*sigma
        without exact-1.0 ties; lower-clamped at 0.0 so retrieved docs never fall below
        missing doc = 0.0); sigma==0 maps len==1 -> 1.0, len>1 tie -> 0.5, empty -> {}.
      - `convex_bm25cap`: BM25 uses fixed saturated normalization `s / (s + c)`
        (default fixed constant c = 10.0, never tuned on test data; negatives clamped
        to 0.0); dense uses per-query min-max; missing doc = 0.0.

Supports `--bm25-depth` and `--dense-depth` truncation (default 500) directly on
cached top-500 rankings, logs normalization edge-case trigger counts, enforces strict
SHA-256 provenance parity, and applies BH-FDR across the full sweep family.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from creatia.pisa_bm25 import assert_safe_writable_dir  # noqa: E402
from eval.beir_harness import load_beir, score_run, sha256_file  # noqa: E402
from eval.compare_scorecards import (  # noqa: E402
    apply_bh_fdr_to_pairs,
    compute_mean_ci,
    derived_seed,
    load_manifest_slices_strict,
    paired_delta_ci,
    paired_permutation_test,
)

DEFAULT_METRICS = ["mrr@10", "ndcg@10", "success@1", "recall@100"]
WEIGHTED_RRF_WEIGHTS = [
    (0.60, 0.40),
    (0.70, 0.30),
    (0.40, 0.60),
    (0.30, 0.70),
]
CONVEX_ALPHAS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70]
CONVEX_NORMS = ("convex_minmax", "convex_dbsf", "convex_bm25cap")
DEFAULT_BM25_CAP_C = 10.0


def _load_ranking_file(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Ranking JSON not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    for key in (
        "dataset",
        "arm",
        "corpus_sha256",
        "queries_sha256",
        "qrels_sha256",
        "qids",
        "rankings",
    ):
        if key not in data:
            raise ValueError(f"Ranking JSON {p} missing required field: {key!r}")
    return data


def validate_ranking_provenance(
    bm25_data: dict[str, Any],
    dense_data: dict[str, Any],
    *,
    dataset: str,
    corpus_sha256: str,
    queries_sha256: str,
    qrels_sha256: str,
    qids_sorted: list[str],
) -> None:
    for label, data in (("bm25", bm25_data), ("dense", dense_data)):
        if data["dataset"] != dataset:
            raise ValueError(
                f"{label} dataset mismatch: {data['dataset']!r} != {dataset!r}"
            )
        for field, expected in (
            ("corpus_sha256", corpus_sha256),
            ("queries_sha256", queries_sha256),
            ("qrels_sha256", qrels_sha256),
        ):
            if data[field] != expected:
                raise ValueError(
                    f"{label} {field} mismatch: {data[field]} != {expected}"
                )
        if data["qids"] != qids_sorted:
            raise ValueError(f"{label} qids list does not match dataset qrels/test.tsv")


def _dedup_hits(hits: list[tuple[str, float]]) -> list[tuple[str, float]]:
    if not hits:
        return []
    seen: dict[str, float] = {}
    for doc_id, score in hits:
        d = str(doc_id)
        s = float(score)
        if d not in seen or s > seen[d]:
            seen[d] = s
    return list(seen.items())


def weighted_rrf_fuse(
    bm25_hits: list[tuple[str, float]],
    dense_hits: list[tuple[str, float]],
    *,
    w_bm25: float,
    w_dense: float,
    rrf_k: int = 60,
    top_k: int = 100,
    tie_stats: dict[str, int] | None = None,
) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for rank, (doc_id, _) in enumerate(_dedup_hits(bm25_hits), start=1):
        scores[doc_id] += w_bm25 / (rrf_k + rank)
    for rank, (doc_id, _) in enumerate(_dedup_hits(dense_hits), start=1):
        scores[doc_id] += w_dense / (rrf_k + rank)
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    if tie_stats is not None and len(ranked) >= 2 and abs(ranked[0][1] - ranked[1][1]) <= 1e-12:
        tie_stats["rank1_score_ties"] = tie_stats.get("rank1_score_ties", 0) + 1
    return [doc_id for doc_id, _ in ranked[:top_k]]


def _minmax_normalize(
    hits: list[tuple[str, float]],
    stats: dict[str, int] | None = None,
) -> dict[str, float]:
    clean = _dedup_hits(hits)
    if not clean:
        if stats is not None:
            stats["empty"] = stats.get("empty", 0) + 1
        return {}
    if len(clean) == 1:
        if stats is not None:
            stats["singleton_1_0"] = stats.get("singleton_1_0", 0) + 1
        return {clean[0][0]: 1.0}
    vals = [s for _, s in clean]
    lo = min(vals)
    hi = max(vals)
    if hi - lo <= 1e-12:
        if stats is not None:
            stats["tie_const_0_5"] = stats.get("tie_const_0_5", 0) + 1
        return {doc_id: 0.5 for doc_id, _ in clean}
    span = hi - lo
    if stats is not None:
        stats["normal"] = stats.get("normal", 0) + 1
    return {doc_id: (s - lo) / span for doc_id, s in clean}


def _dbsf_normalize(
    hits: list[tuple[str, float]],
    stats: dict[str, int] | None = None,
) -> dict[str, float]:
    """Distribution-based score fusion: max(0.0, 0.5 + (s - mu) / (6 * sigma))."""
    clean = _dedup_hits(hits)
    if not clean:
        if stats is not None:
            stats["empty"] = stats.get("empty", 0) + 1
        return {}
    if len(clean) == 1:
        if stats is not None:
            stats["singleton_1_0"] = stats.get("singleton_1_0", 0) + 1
        return {clean[0][0]: 1.0}
    arr = np.asarray([s for _, s in clean], dtype=np.float64)
    mu = float(arr.mean())
    sigma = float(arr.std(ddof=0))
    if sigma <= 1e-12:
        if stats is not None:
            stats["zero_std_0_5"] = stats.get("zero_std_0_5", 0) + 1
        return {doc_id: 0.5 for doc_id, _ in clean}
    denom = 6.0 * sigma
    if stats is not None:
        stats["normal"] = stats.get("normal", 0) + 1
    out: dict[str, float] = {}
    q_clamped_zero = False
    q_above_one = False
    for doc_id, s in clean:
        val = 0.5 + (s - mu) / denom
        if val <= 0.0:
            out[doc_id] = 0.0
            if stats is not None:
                stats["clamped_to_0_0_docs"] = stats.get("clamped_to_0_0_docs", 0) + 1
            q_clamped_zero = True
        else:
            out[doc_id] = val
            if val > 1.0:
                if stats is not None:
                    stats["above_1_0_docs"] = stats.get("above_1_0_docs", 0) + 1
                q_above_one = True
    if stats is not None:
        if q_clamped_zero:
            stats["clamped_to_0_0_queries"] = stats.get("clamped_to_0_0_queries", 0) + 1
        if q_above_one:
            stats["above_1_0_queries"] = stats.get("above_1_0_queries", 0) + 1
    return out


def _bm25cap_normalize(
    hits: list[tuple[str, float]],
    *,
    c: float = DEFAULT_BM25_CAP_C,
    stats: dict[str, int] | None = None,
) -> dict[str, float]:
    """Fixed-cap BM25 saturation: max(0, s) / (max(0, s) + c), missing doc = 0.0."""
    if c <= 0:
        raise ValueError(f"bm25_cap_c must be > 0, got {c}")
    clean = _dedup_hits(hits)
    if not clean:
        if stats is not None:
            stats["empty"] = stats.get("empty", 0) + 1
        return {}
    if stats is not None:
        stats["normal"] = stats.get("normal", 0) + 1
    out: dict[str, float] = {}
    for doc_id, s in clean:
        if s < 0.0:
            if stats is not None:
                stats["clamped_negative"] = stats.get("clamped_negative", 0) + 1
            pos = 0.0
        else:
            pos = s
        out[doc_id] = pos / (pos + c)
    return out


def _combine_normalized(
    nb: dict[str, float],
    nd: dict[str, float],
    *,
    alpha_bm25: float,
    top_k: int,
    tie_stats: dict[str, int] | None = None,
) -> list[str]:
    all_docs = set(nb.keys()) | set(nd.keys())
    fused: list[tuple[str, float]] = []
    w_d = 1.0 - alpha_bm25
    for doc_id in all_docs:
        s = alpha_bm25 * nb.get(doc_id, 0.0) + w_d * nd.get(doc_id, 0.0)
        fused.append((doc_id, s))
    fused.sort(key=lambda item: (-item[1], item[0]))
    if tie_stats is not None and len(fused) >= 2 and abs(fused[0][1] - fused[1][1]) <= 1e-12:
        tie_stats["rank1_score_ties"] = tie_stats.get("rank1_score_ties", 0) + 1
    return [doc_id for doc_id, _ in fused[:top_k]]


def convex_minmax_fuse(
    bm25_hits: list[tuple[str, float]],
    dense_hits: list[tuple[str, float]],
    *,
    alpha_bm25: float,
    top_k: int = 100,
) -> list[str]:
    nb = _minmax_normalize(bm25_hits)
    nd = _minmax_normalize(dense_hits)
    return _combine_normalized(nb, nd, alpha_bm25=alpha_bm25, top_k=top_k)


def convex_dbsf_fuse(
    bm25_hits: list[tuple[str, float]],
    dense_hits: list[tuple[str, float]],
    *,
    alpha_bm25: float,
    top_k: int = 100,
) -> list[str]:
    nb = _dbsf_normalize(bm25_hits)
    nd = _dbsf_normalize(dense_hits)
    return _combine_normalized(nb, nd, alpha_bm25=alpha_bm25, top_k=top_k)


def convex_bm25cap_fuse(
    bm25_hits: list[tuple[str, float]],
    dense_hits: list[tuple[str, float]],
    *,
    alpha_bm25: float,
    bm25_cap_c: float = DEFAULT_BM25_CAP_C,
    top_k: int = 100,
) -> list[str]:
    nb = _bm25cap_normalize(bm25_hits, c=bm25_cap_c)
    nd = _minmax_normalize(dense_hits)
    return _combine_normalized(nb, nd, alpha_bm25=alpha_bm25, top_k=top_k)


def _build_pooled_slices(
    per_q: dict[str, list[float]],
    qids_sorted: list[str],
    slice_meta: dict[str, dict[str, str]],
    *,
    metrics: list[str],
    arm_name: str,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, qid in enumerate(qids_sorted):
        b = slice_meta[qid].get("overlap_bucket", "unknown")
        groups[b].append(i)
        if b in ("low", "medium"):
            groups["low+medium"].append(i)
    out: dict[str, Any] = {}
    for bucket in ("high", "medium", "low", "low+medium"):
        idxs = groups.get(bucket, [])
        if not idxs:
            continue
        entry: dict[str, Any] = {"n": len(idxs), "metrics": {}}
        for metric in metrics:
            vals = [float(per_q[metric][i]) for i in idxs]
            entry["metrics"][metric] = compute_mean_ci(
                vals,
                n_boot=n_boot,
                seed=derived_seed(seed, "fusion_slice", arm_name, bucket, metric),
            )
        out[bucket] = entry
    return out


def _empty_norm_stats() -> dict[str, dict[str, dict[str, int]]]:
    def _dbsf_side() -> dict[str, int]:
        return {
            "empty": 0,
            "singleton_1_0": 0,
            "zero_std_0_5": 0,
            "normal": 0,
            "clamped_to_0_0_docs": 0,
            "clamped_to_0_0_queries": 0,
            "above_1_0_docs": 0,
            "above_1_0_queries": 0,
        }

    return {
        "convex_minmax": {
            "bm25": {"empty": 0, "singleton_1_0": 0, "tie_const_0_5": 0, "normal": 0},
            "dense": {"empty": 0, "singleton_1_0": 0, "tie_const_0_5": 0, "normal": 0},
        },
        "convex_dbsf": {
            "bm25": _dbsf_side(),
            "dense": _dbsf_side(),
        },
        "convex_bm25cap": {
            "bm25": {"empty": 0, "clamped_negative": 0, "normal": 0},
            "dense": {"empty": 0, "singleton_1_0": 0, "tie_const_0_5": 0, "normal": 0},
        },
    }


def _normalization_specs_block(
    *,
    bm25_cap_c: float,
    norm_stats: dict[str, dict[str, dict[str, int]]],
) -> dict[str, Any]:
    return {
        "convex_minmax": {
            "formula": "(s - min) / (max - min) per query; missing doc = 0.0",
            "edge_cases": {"empty": "{}", "len_eq_1": "1.0", "len_gt_1_const": "0.5"},
            "trigger_counts": norm_stats["convex_minmax"],
        },
        "convex_dbsf": {
            "formula": (
                "max(0.0, 0.5 + (s - mu) / (6.0 * sigma)) with population std (ddof=0); "
                "unbounded upper tail above 1.0 preserves rank order above +3*sigma without exact-1.0 ties; "
                "lower-clamped at 0.0 so retrieved docs never fall below missing doc = 0.0"
            ),
            "edge_cases": {"empty": "{}", "len_eq_1": "1.0", "len_gt_1_sigma_eq_0": "0.5"},
            "trigger_counts": norm_stats["convex_dbsf"],
        },
        "convex_bm25cap": {
            "bm25_formula": (
                f"max(0.0, s) / (max(0.0, s) + c) with fixed constant c = {bm25_cap_c} "
                "(not tuned on test set); missing doc = 0.0"
            ),
            "dense_formula": "per-query min-max normalization; missing doc = 0.0",
            "bm25_cap_c": bm25_cap_c,
            "edge_cases": {
                "dense_empty": "{}",
                "dense_len_eq_1": "1.0",
                "dense_len_gt_1_const": "0.5",
            },
            "trigger_counts": norm_stats["convex_bm25cap"],
        },
    }


def run_fusion_sweep(
    *,
    dataset: str,
    bm25_rankings_path: str | Path,
    dense_rankings_path: str | Path,
    output_json: str | Path,
    dataset_dir: str | None = None,
    cache_dir: str = "runs/beir_data",
    manifest_path: str | None = None,
    rrf_k: int = 60,
    top_k: int = 100,
    bm25_depth: int = 500,
    dense_depth: int = 500,
    bm25_cap_c: float = DEFAULT_BM25_CAP_C,
    alphas: list[float] | None = None,
    norms: list[str] | None = None,
    include_rrf: bool = True,
    n_boot: int = 10_000,
    n_perm: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
    metrics: list[str] | None = None,
) -> dict[str, Any]:
    if bm25_depth < 1 or dense_depth < 1:
        raise ValueError(
            f"bm25_depth and dense_depth must be >= 1, got {bm25_depth}, {dense_depth}"
        )
    if bm25_cap_c <= 0:
        raise ValueError(f"bm25_cap_c must be > 0, got {bm25_cap_c}")

    out_path = Path(output_json)
    safe_parent = assert_safe_writable_dir(out_path.parent)
    safe_parent.mkdir(parents=True, exist_ok=True)
    eval_metrics = list(metrics or DEFAULT_METRICS)
    use_alphas = [float(x) for x in (alphas if alphas is not None else CONVEX_ALPHAS)]
    use_norms = list(norms if norms is not None else CONVEX_NORMS)
    for norm_name in use_norms:
        if norm_name not in CONVEX_NORMS:
            raise ValueError(
                f"Unknown normalization mode {norm_name!r}; expected subset of {CONVEX_NORMS}."
            )

    corpus, queries, qrels = load_beir(
        dataset, cache_dir=cache_dir, dataset_dir=dataset_dir
    )
    ds_dir = (
        Path(dataset_dir).resolve()
        if dataset_dir
        else Path(cache_dir).resolve() / dataset
    )
    corpus_sha256 = sha256_file(ds_dir / "corpus.jsonl")
    queries_sha256 = sha256_file(ds_dir / "queries.jsonl")
    qrels_sha256 = sha256_file(ds_dir / "qrels" / "test.tsv")
    qids_sorted = sorted(qrels.keys())

    bm25_data = _load_ranking_file(bm25_rankings_path)
    dense_data = _load_ranking_file(dense_rankings_path)
    validate_ranking_provenance(
        bm25_data,
        dense_data,
        dataset=dataset,
        corpus_sha256=corpus_sha256,
        queries_sha256=queries_sha256,
        qrels_sha256=qrels_sha256,
        qids_sorted=qids_sorted,
    )

    slice_meta: dict[str, dict[str, str]] | None = None
    manifest_sha256: str | None = None
    if manifest_path:
        slice_meta, manifest_sha256 = load_manifest_slices_strict(
            manifest_path, qids_sorted
        )

    bm25_hits_by_q: dict[str, list[tuple[str, float]]] = {
        qid: _dedup_hits([(str(d), float(s)) for d, s in bm25_data["rankings"].get(qid, [])])[:bm25_depth]
        for qid in qids_sorted
    }
    dense_hits_by_q: dict[str, list[tuple[str, float]]] = {
        qid: _dedup_hits([(str(d), float(s)) for d, s in dense_data["rankings"].get(qid, [])])[:dense_depth]
        for qid in qids_sorted
    }

    # Precompute normalized per-query dicts once across all 300/1000 queries (also logs edge counts)
    norm_stats = _empty_norm_stats()
    pre_norm: dict[str, tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]] = {}
    if "convex_minmax" in use_norms:
        pre_norm["convex_minmax"] = (
            {qid: _minmax_normalize(bm25_hits_by_q[qid], norm_stats["convex_minmax"]["bm25"]) for qid in qids_sorted},
            {qid: _minmax_normalize(dense_hits_by_q[qid], norm_stats["convex_minmax"]["dense"]) for qid in qids_sorted},
        )
    if "convex_dbsf" in use_norms:
        pre_norm["convex_dbsf"] = (
            {qid: _dbsf_normalize(bm25_hits_by_q[qid], norm_stats["convex_dbsf"]["bm25"]) for qid in qids_sorted},
            {qid: _dbsf_normalize(dense_hits_by_q[qid], norm_stats["convex_dbsf"]["dense"]) for qid in qids_sorted},
        )
    if "convex_bm25cap" in use_norms:
        pre_norm["convex_bm25cap"] = (
            {qid: _bm25cap_normalize(bm25_hits_by_q[qid], c=bm25_cap_c, stats=norm_stats["convex_bm25cap"]["bm25"]) for qid in qids_sorted},
            {qid: _minmax_normalize(dense_hits_by_q[qid], norm_stats["convex_bm25cap"]["dense"]) for qid in qids_sorted},
        )

    configs: list[tuple[str, dict[str, Any]]] = [
        ("bm25_only", {"method": "single_bm25"}),
        ("dense_only", {"method": "single_dense"}),
    ]
    if include_rrf:
        configs.append(
            (
                f"rrf_k{rrf_k}_1.00_1.00",
                {"method": "rrf", "rrf_k": rrf_k, "w_bm25": 1.0, "w_dense": 1.0},
            )
        )
        for wb, wd in WEIGHTED_RRF_WEIGHTS:
            configs.append(
                (
                    f"wrrf_k{rrf_k}_{wb:.2f}_{wd:.2f}",
                    {"method": "rrf", "rrf_k": rrf_k, "w_bm25": wb, "w_dense": wd},
                )
            )
    for norm_name in use_norms:
        for a in use_alphas:
            extra = {"bm25_cap_c": bm25_cap_c} if norm_name == "convex_bm25cap" else {}
            configs.append(
                (
                    f"{norm_name}_a{a:.2f}",
                    {
                        "method": norm_name,
                        "alpha_bm25": a,
                        "alpha_dense": round(1.0 - a, 4),
                        **extra,
                    },
                )
            )

    runs_pq: dict[str, dict[str, list[float]]] = {}
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm_name, cfg in configs:
        run: dict[str, list[str]] = {}
        method = cfg["method"]
        tie_stats: dict[str, int] = {"rank1_score_ties": 0}
        if method in pre_norm:
            nb_map, nd_map = pre_norm[method]
            a_bm25 = cfg["alpha_bm25"]
            for qid in qids_sorted:
                run[qid] = _combine_normalized(
                    nb_map[qid],
                    nd_map[qid],
                    alpha_bm25=a_bm25,
                    top_k=top_k,
                    tie_stats=tie_stats,
                )
        else:
            for qid in qids_sorted:
                bh = bm25_hits_by_q[qid]
                dh = dense_hits_by_q[qid]
                if method == "single_bm25":
                    if len(bh) >= 2 and abs(bh[0][1] - bh[1][1]) <= 1e-12:
                        tie_stats["rank1_score_ties"] += 1
                    run[qid] = [d for d, _ in bh[:top_k]]
                elif method == "single_dense":
                    if len(dh) >= 2 and abs(dh[0][1] - dh[1][1]) <= 1e-12:
                        tie_stats["rank1_score_ties"] += 1
                    run[qid] = [d for d, _ in dh[:top_k]]
                elif method == "rrf":
                    run[qid] = weighted_rrf_fuse(
                        bh,
                        dh,
                        w_bm25=cfg["w_bm25"],
                        w_dense=cfg["w_dense"],
                        rrf_k=cfg["rrf_k"],
                        top_k=top_k,
                        tie_stats=tie_stats,
                    )
                else:
                    raise ValueError(f"Unexpected fusion method: {method!r}")

        _, per_q = score_run(run, qrels, n_boot=1000, seed=seed)
        runs_pq[arm_name] = per_q
        entry: dict[str, Any] = {
            "config": cfg,
            "rank1_score_ties": tie_stats["rank1_score_ties"],
            "metrics": {
                metric: compute_mean_ci(
                    per_q[metric],
                    n_boot=n_boot,
                    seed=derived_seed(seed, "fusion_arm", arm_name, metric),
                )
                for metric in eval_metrics
            },
            "per_query": {
                metric: [float(v) for v in per_q[metric]]
                for metric in (
                    "ndcg@10",
                    "recall@10",
                    "recall@100",
                    "mrr@10",
                    "success@1",
                    "success@5",
                    "success@10",
                )
            },
        }
        if slice_meta is not None:
            entry["overlap_slices"] = _build_pooled_slices(
                per_q,
                qids_sorted,
                slice_meta,
                metrics=eval_metrics,
                arm_name=arm_name,
                n_boot=n_boot,
                seed=seed,
            )
        arm_summaries[arm_name] = entry

    pairs: list[dict[str, Any]] = []
    fusion_names = [name for name, _ in configs if name not in ("bm25_only", "dense_only")]
    for base_name in ("bm25_only", "dense_only"):
        for f_name in fusion_names:
            metric_res: dict[str, Any] = {}
            for metric in eval_metrics:
                sa = runs_pq[base_name][metric]
                sb = runs_pq[f_name][metric]
                ci = paired_delta_ci(
                    sa,
                    sb,
                    n_boot=n_boot,
                    seed=derived_seed(seed, "fusion_boot", base_name, f_name, metric),
                )
                perm = paired_permutation_test(
                    sa,
                    sb,
                    n_perm=n_perm,
                    seed=derived_seed(seed, "fusion_perm", base_name, f_name, metric),
                )
                lo, hi = ci["ci95"]
                metric_res[metric] = {
                    "mean_a": round(float(np.mean(sa)), 4),
                    "mean_b": round(float(np.mean(sb)), 4),
                    "delta": ci["delta"],
                    "ci95": ci["ci95"],
                    "includes_zero": bool(lo <= 0.0 <= hi),
                    **perm,
                }
            pairs.append(
                {
                    "label": f"{f_name} - {base_name}",
                    "arm_a": base_name,
                    "arm_b": f_name,
                    "metrics": metric_res,
                }
            )

    family_size = apply_bh_fdr_to_pairs(pairs, eval_metrics, alpha=alpha)

    low_med_pairs: list[dict[str, Any]] = []
    low_med_family = 0
    if slice_meta is not None:
        lm_idxs = [
            i
            for i, qid in enumerate(qids_sorted)
            if slice_meta[qid].get("overlap_bucket") in ("low", "medium")
        ]
        if lm_idxs:
            for base_name in ("bm25_only", "dense_only"):
                for f_name in fusion_names:
                    metric_res = {}
                    for metric in eval_metrics:
                        sa = [runs_pq[base_name][metric][i] for i in lm_idxs]
                        sb = [runs_pq[f_name][metric][i] for i in lm_idxs]
                        ci = paired_delta_ci(
                            sa,
                            sb,
                            n_boot=n_boot,
                            seed=derived_seed(seed, "fusion_lm_boot", base_name, f_name, metric),
                        )
                        perm = paired_permutation_test(
                            sa,
                            sb,
                            n_perm=n_perm,
                            seed=derived_seed(seed, "fusion_lm_perm", base_name, f_name, metric),
                        )
                        lo, hi = ci["ci95"]
                        metric_res[metric] = {
                            "mean_a": round(float(np.mean(sa)), 4),
                            "mean_b": round(float(np.mean(sb)), 4),
                            "delta": ci["delta"],
                            "ci95": ci["ci95"],
                            "includes_zero": bool(lo <= 0.0 <= hi),
                            **perm,
                        }
                    low_med_pairs.append(
                        {
                            "label": f"{f_name} - {base_name} [low+medium n={len(lm_idxs)}]",
                            "arm_a": base_name,
                            "arm_b": f_name,
                            "n_queries": len(lm_idxs),
                            "metrics": metric_res,
                        }
                    )
            low_med_family = apply_bh_fdr_to_pairs(low_med_pairs, eval_metrics, alpha=alpha)

    bm25_stored_k = bm25_data.get("top_k")
    dense_stored_k = dense_data.get("top_k")
    report: dict[str, Any] = {
        "dataset": dataset,
        "num_docs": len(corpus),
        "num_queries": len(qids_sorted),
        "corpus_sha256": corpus_sha256,
        "queries_sha256": queries_sha256,
        "qrels_sha256": qrels_sha256,
        "manifest_sha256": manifest_sha256,
        "qids": qids_sorted,
        "bm25_arm": bm25_data["arm"],
        "bm25_rankings_path": str(Path(bm25_rankings_path)),
        "bm25_top_k": bm25_stored_k,
        "bm25_extra_meta": bm25_data.get("extra_meta") or {},
        "dense_arm": dense_data["arm"],
        "dense_rankings_path": str(Path(dense_rankings_path)),
        "dense_top_k": dense_stored_k,
        "candidate_depth": {
            "requested_bm25_depth": bm25_depth,
            "requested_dense_depth": dense_depth,
            "bm25_stored_top_k": bm25_stored_k,
            "dense_stored_top_k": dense_stored_k,
            "effective_bm25_depth": min(bm25_depth, int(bm25_stored_k))
            if bm25_stored_k is not None
            else bm25_depth,
            "effective_dense_depth": min(dense_depth, int(dense_stored_k))
            if dense_stored_k is not None
            else dense_depth,
            "fusion_eval_top_k": top_k,
        },
        "normalization_specs": _normalization_specs_block(
            bm25_cap_c=bm25_cap_c, norm_stats=norm_stats
        ),
        "grid": {
            "alphas": use_alphas,
            "norms": use_norms,
            "include_rrf": include_rrf,
            "rrf_k": rrf_k,
            "weighted_rrf_weights": WEIGHTED_RRF_WEIGHTS if include_rrf else [],
        },
        "rrf_k": rrf_k,
        "top_k": top_k,
        "seed": seed,
        "n_boot": n_boot,
        "n_perm": n_perm,
        "alpha": alpha,
        "fdr_family_size": family_size,
        "low_medium_fdr_family_size": low_med_family,
        "note": (
            "Multiple fusion weights and normalizations are evaluated on the same queries; "
            "interpret gains using BH-FDR q-values and use eval/lock_fusion.py for "
            "leakage-free LODO/CV selection."
        ),
        "arms": arm_summaries,
        "pairs": pairs,
        "low_medium_pairs": low_med_pairs,
    }
    tmp_out = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    tmp_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_out, out_path)
    return report


def _print_summary(report: dict[str, Any]) -> None:
    cd = report["candidate_depth"]
    print(
        f"\n=== Fusion Sweep: {report['dataset']} "
        f"({report['bm25_arm']} + {report['dense_arm']}, n={report['num_queries']}, "
        f"depth={cd['effective_bm25_depth']}/{cd['effective_dense_depth']}) ==="
    )
    print(
        f"{'Arm':<28} {'nDCG@10':>8} {'MRR@10':>8} {'S@1':>8} {'R@100':>8}"
        + ("   low+med MRR" if report["low_medium_pairs"] else "")
    )
    for name, info in report["arms"].items():
        m = info["metrics"]
        line = (
            f"{name:<28} {m['ndcg@10']['mean']:>8.4f} {m['mrr@10']['mean']:>8.4f} "
            f"{m['success@1']['mean']:>8.4f} {m['recall@100']['mean']:>8.4f}"
        )
        lm = info.get("overlap_slices", {}).get("low+medium")
        if lm:
            line += f"   {lm['metrics']['mrr@10']['mean']:>8.4f} (n={lm['n']})"
        print(line)
    print(f"\nBH-FDR family size: {report['fdr_family_size']} (alpha={report['alpha']})")


def _parse_float_list(raw: str | None) -> list[float] | None:
    if raw is None:
        return None
    vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError("--alphas must be a non-empty comma-separated float list.")
    return vals


def _parse_str_list(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    vals = [x.strip() for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError("--norms must be a non-empty comma-separated list.")
    return vals


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run RRF / weighted RRF / convex fusion sweep.")
    p.add_argument("--dataset", required=True)
    p.add_argument("--bm25-rankings", required=True)
    p.add_argument("--dense-rankings", required=True)
    p.add_argument("--dataset-dir", default=None)
    p.add_argument("--cache-dir", default="runs/beir_data")
    p.add_argument("--manifest", default=None)
    p.add_argument("--rrf-k", type=int, default=60)
    p.add_argument("--top-k", type=int, default=100)
    p.add_argument("--bm25-depth", type=int, default=500)
    p.add_argument("--dense-depth", type=int, default=500)
    p.add_argument("--bm25-cap-c", type=float, default=DEFAULT_BM25_CAP_C)
    p.add_argument("--alphas", default=None, help="Optional comma-separated alpha_bm25 list.")
    p.add_argument("--norms", default=None, help="Optional comma-separated normalization modes.")
    p.add_argument("--no-rrf", action="store_true", help="Skip RRF/wRRF configs.")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--n-perm", type=int, default=10_000)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-json", required=True)
    args = p.parse_args(argv)

    report = run_fusion_sweep(
        dataset=args.dataset,
        bm25_rankings_path=args.bm25_rankings,
        dense_rankings_path=args.dense_rankings,
        output_json=args.output_json,
        dataset_dir=args.dataset_dir,
        cache_dir=args.cache_dir,
        manifest_path=args.manifest,
        rrf_k=args.rrf_k,
        top_k=args.top_k,
        bm25_depth=args.bm25_depth,
        dense_depth=args.dense_depth,
        bm25_cap_c=args.bm25_cap_c,
        alphas=_parse_float_list(args.alphas),
        norms=_parse_str_list(args.norms),
        include_rrf=not args.no_rrf,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
        alpha=args.alpha,
        seed=args.seed,
    )
    _print_summary(report)
    print(f"Saved -> {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
