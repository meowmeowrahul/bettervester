#!/usr/bin/env python3
"""Fusion sweep over cached BM25 + dense top-K (doc_id, score) rankings JSONs.

Evaluates:
  - Single-arm baselines: bm25_only, dense_only
  - Unweighted RRF (rrf_k=60, w=1.0/1.0)
  - Weighted RRF (rrf_k=60, w_bm25/w_dense in {(0.60,0.40),(0.70,0.30),(0.40,0.60),(0.30,0.70)})
  - Convex score fusion with per-query min-max normalization:
      alpha * norm(s_bm25) + (1 - alpha) * norm(s_dense), alpha in {0.3, 0.4, 0.5, 0.6, 0.7}

Enforces strict SHA-256 dataset/query/qrels/qids provenance parity, applies
BH-FDR across the full fusion family (paired bootstrap CI + sign-flip
permutation test via `eval/compare_scorecards.py`), and reports the pooled
`low+medium` slice whenever `--manifest` is supplied.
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
CONVEX_ALPHAS = [0.3, 0.4, 0.5, 0.6, 0.7]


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


def weighted_rrf_fuse(
    bm25_hits: list[tuple[str, float]],
    dense_hits: list[tuple[str, float]],
    *,
    w_bm25: float,
    w_dense: float,
    rrf_k: int = 60,
    top_k: int = 100,
) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for rank, (doc_id, _) in enumerate(bm25_hits, start=1):
        scores[doc_id] += w_bm25 / (rrf_k + rank)
    for rank, (doc_id, _) in enumerate(dense_hits, start=1):
        scores[doc_id] += w_dense / (rrf_k + rank)
    return [
        doc_id
        for doc_id, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[
            :top_k
        ]
    ]


def _minmax_normalize(hits: list[tuple[str, float]]) -> dict[str, float]:
    if not hits:
        return {}
    vals = [float(s) for _, s in hits]
    lo = min(vals)
    hi = max(vals)
    if hi - lo <= 1e-12:
        # Constant non-empty hit list stays above absent documents (0.0)
        return {doc_id: 1.0 for doc_id, _ in hits}
    span = hi - lo
    return {doc_id: (float(s) - lo) / span for doc_id, s in hits}


def convex_minmax_fuse(
    bm25_hits: list[tuple[str, float]],
    dense_hits: list[tuple[str, float]],
    *,
    alpha_bm25: float,
    top_k: int = 100,
) -> list[str]:
    nb = _minmax_normalize(bm25_hits)
    nd = _minmax_normalize(dense_hits)
    all_docs = set(nb.keys()) | set(nd.keys())
    fused: list[tuple[str, float]] = []
    w_d = 1.0 - alpha_bm25
    for doc_id in all_docs:
        s = alpha_bm25 * nb.get(doc_id, 0.0) + w_d * nd.get(doc_id, 0.0)
        fused.append((doc_id, s))
    fused.sort(key=lambda item: (-item[1], item[0]))
    return [doc_id for doc_id, _ in fused[:top_k]]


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
    n_boot: int = 10_000,
    n_perm: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
    metrics: list[str] | None = None,
) -> dict[str, Any]:
    out_path = Path(output_json)
    safe_parent = assert_safe_writable_dir(out_path.parent)
    safe_parent.mkdir(parents=True, exist_ok=True)
    eval_metrics = list(metrics or DEFAULT_METRICS)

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
        qid: [(str(d), float(s)) for d, s in bm25_data["rankings"].get(qid, [])]
        for qid in qids_sorted
    }
    dense_hits_by_q: dict[str, list[tuple[str, float]]] = {
        qid: [(str(d), float(s)) for d, s in dense_data["rankings"].get(qid, [])]
        for qid in qids_sorted
    }

    configs: list[tuple[str, dict[str, Any]]] = [
        ("bm25_only", {"method": "single_bm25"}),
        ("dense_only", {"method": "single_dense"}),
        (
            f"rrf_k{rrf_k}_1.00_1.00",
            {"method": "rrf", "rrf_k": rrf_k, "w_bm25": 1.0, "w_dense": 1.0},
        ),
    ]
    for wb, wd in WEIGHTED_RRF_WEIGHTS:
        configs.append(
            (
                f"wrrf_k{rrf_k}_{wb:.2f}_{wd:.2f}",
                {"method": "rrf", "rrf_k": rrf_k, "w_bm25": wb, "w_dense": wd},
            )
        )
    for a in CONVEX_ALPHAS:
        configs.append(
            (
                f"convex_minmax_a{a:.2f}",
                {"method": "convex_minmax", "alpha_bm25": a, "alpha_dense": round(1.0 - a, 4)},
            )
        )

    runs_pq: dict[str, dict[str, list[float]]] = {}
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm_name, cfg in configs:
        run: dict[str, list[str]] = {}
        method = cfg["method"]
        for qid in qids_sorted:
            bh = bm25_hits_by_q[qid]
            dh = dense_hits_by_q[qid]
            if method == "single_bm25":
                run[qid] = [d for d, _ in bh[:top_k]]
            elif method == "single_dense":
                run[qid] = [d for d, _ in dh[:top_k]]
            elif method == "rrf":
                run[qid] = weighted_rrf_fuse(
                    bh,
                    dh,
                    w_bm25=cfg["w_bm25"],
                    w_dense=cfg["w_dense"],
                    rrf_k=cfg["rrf_k"],
                    top_k=top_k,
                )
            else:
                run[qid] = convex_minmax_fuse(
                    bh,
                    dh,
                    alpha_bm25=cfg["alpha_bm25"],
                    top_k=top_k,
                )
        m_dict, per_q = score_run(run, qrels, n_boot=1000, seed=seed)
        runs_pq[arm_name] = per_q
        entry: dict[str, Any] = {
            "config": cfg,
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
                for metric in ("ndcg@10", "recall@10", "recall@100", "mrr@10", "success@1", "success@5", "success@10")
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

    # Paired comparisons for every fusion rule against bm25_only and dense_only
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

    # Also build exploratory low+medium pooled paired deltas (separate FDR family)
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
        "bm25_top_k": bm25_data.get("top_k"),
        "dense_arm": dense_data["arm"],
        "dense_rankings_path": str(Path(dense_rankings_path)),
        "dense_top_k": dense_data.get("top_k"),
        "rrf_k": rrf_k,
        "top_k": top_k,
        "n_boot": n_boot,
        "n_perm": n_perm,
        "alpha": alpha,
        "fdr_family_size": family_size,
        "low_medium_fdr_family_size": low_med_family,
        "note": (
            "Multiple fusion weights are evaluated on the same queries; interpret "
            "gains using BH-FDR q-values and confirm out-of-sample on external BEIR sets."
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
    print(
        f"\n=== Fusion Sweep: {report['dataset']} "
        f"({report['bm25_arm']} + {report['dense_arm']}, n={report['num_queries']}) ==="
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
