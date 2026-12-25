#!/usr/bin/env python3
"""Strictly read-only miss audit for locked PISA + Qwen3-0.6B on curated_300.

Finds every query in `curated_300` where the locked global `PISA + Qwen3-0.6B`
system misses rank #1 (`rank1_doc_id not in qrels[qid]`), joins against
`data/beir/arxiv_silver_synth_full_audit/pools_306_key.jsonl` and
`data/judge_runs/full_306/gpt-6-luna_seed{1,2}.jsonl`, and classifies each rank-1 paper as:
  - `judged_in_pool` (with seed1/seed2 grades & reasons vs canonical target)
  - `out_of_pool_pisa_only` (absent from `pools_306_key.jsonl` and retrieved only by PISA)
  - `out_of_pool_dense_only` / `out_of_pool_both` / `out_of_pool_unknown`

Never mutates any dataset, judge, or audit file; writes only under `runs/`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from creatia.pisa_bm25 import assert_safe_writable_dir  # noqa: E402
from eval.analyze_codex_judge import read_jsonl_by_qid, unblind_seed  # noqa: E402
from eval.beir_harness import load_beir, score_run, sha256_file  # noqa: E402
from eval.compare_scorecards import load_manifest_slices_strict  # noqa: E402
from eval.fusion_sweep import (  # noqa: E402
    DEFAULT_BM25_CAP_C,
    convex_bm25cap_fuse,
    convex_dbsf_fuse,
    convex_minmax_fuse,
    weighted_rrf_fuse,
)

QWEN3_ARM = "dense:Qwen/Qwen3-Embedding-0.6B"


def fuse_for_config(
    bh: list[tuple[str, float]],
    dh: list[tuple[str, float]],
    cfg: dict[str, Any],
    *,
    top_k: int = 100,
) -> list[str]:
    method = cfg["method"]
    if method == "single_bm25":
        return [d for d, _ in bh[:top_k]]
    if method == "single_dense":
        return [d for d, _ in dh[:top_k]]
    if method == "rrf":
        return weighted_rrf_fuse(
            bh,
            dh,
            w_bm25=float(cfg["w_bm25"]),
            w_dense=float(cfg["w_dense"]),
            rrf_k=int(cfg.get("rrf_k", 60)),
            top_k=top_k,
        )
    if method == "convex_minmax":
        return convex_minmax_fuse(bh, dh, alpha_bm25=float(cfg["alpha_bm25"]), top_k=top_k)
    if method == "convex_dbsf":
        return convex_dbsf_fuse(bh, dh, alpha_bm25=float(cfg["alpha_bm25"]), top_k=top_k)
    if method == "convex_bm25cap":
        return convex_bm25cap_fuse(
            bh,
            dh,
            alpha_bm25=float(cfg["alpha_bm25"]),
            bm25_cap_c=float(cfg.get("bm25_cap_c", DEFAULT_BM25_CAP_C)),
            top_k=top_k,
        )
    raise ValueError(f"Unsupported fusion method in locked config: {method!r}")


def _rank_and_score(hits: list[tuple[str, float]], doc_id: str) -> tuple[int | None, float | None]:
    for rank, (d, s) in enumerate(hits, start=1):
        if d == doc_id:
            return rank, float(s)
    return None, None


def run_miss_audit(
    *,
    locked_summary_path: str | Path,
    bm25_rankings_path: str | Path,
    dense_rankings_path: str | Path,
    dataset_dir: str | Path,
    manifest_path: str | Path,
    pool_key_path: str | Path,
    judge_dir: str | Path,
    output_json: str | Path,
    cache_dir: str | Path = "runs/tmp_cache",
    sensitivity_regime: str | None = None,
    judge_model_tag: str = "gpt-6-luna",
    dataset: str = "arxiv_silver_synth",
) -> dict[str, Any]:
    out_path = Path(output_json)
    assert_safe_writable_dir(out_path.parent).mkdir(parents=True, exist_ok=True)
    safe_cache = assert_safe_writable_dir(Path(cache_dir))

    locked_summary_p = Path(locked_summary_path)
    locked_summary_sha = sha256_file(locked_summary_p)
    summary = json.loads(locked_summary_p.read_text(encoding="utf-8"))
    if sensitivity_regime:
        sens_map = summary.get("sensitivity_analyses") or {}
        if sensitivity_regime not in sens_map:
            raise KeyError(
                f"Sensitivity regime {sensitivity_regime!r} missing from {locked_summary_path}; "
                f"available={sorted(sens_map.keys())}"
            )
        enc_summary_map = sens_map[sensitivity_regime]["encoders_summary"]
    else:
        enc_summary_map = summary["encoders_summary"]
    if QWEN3_ARM not in enc_summary_map:
        raise KeyError(f"{QWEN3_ARM!r} missing from {locked_summary_path}")
    q3_blk = enc_summary_map[QWEN3_ARM]
    locked_cfg_name = q3_blk["locked_config"]
    locked_cfg = q3_blk["locked_config_params"]
    ds_entry = q3_blk["datasets"][dataset]
    locked_metrics_blk = ds_entry["locked_global"]["metrics"]
    expected_s1 = float(locked_metrics_blk["success@1"]["mean"])

    prov_ds = summary["provenance"][dataset]
    cand_depth = prov_ds.get("candidate_depth") or {}
    bm25_depth = int(cand_depth.get("requested_bm25_depth", 500))
    dense_depth = int(cand_depth.get("requested_dense_depth", 500))
    eval_top_k = int(cand_depth.get("fusion_eval_top_k", 100))

    corpus, queries, qrels = load_beir(
        dataset, cache_dir=str(safe_cache), dataset_dir=str(dataset_dir)
    )
    ds_root = Path(dataset_dir).resolve()
    c_sha = sha256_file(ds_root / "corpus.jsonl")
    q_sha = sha256_file(ds_root / "queries.jsonl")
    qr_sha = sha256_file(ds_root / "qrels" / "test.tsv")
    qids_sorted = sorted(qrels.keys())

    if c_sha != prov_ds["corpus_sha256"] or q_sha != prov_ds["queries_sha256"] or qr_sha != prov_ds["qrels_sha256"]:
        raise ValueError("Provenance SHA-256 mismatch between dataset_dir and locked_fusion_summary.json")

    bm25_data = json.loads(Path(bm25_rankings_path).read_text(encoding="utf-8"))
    dense_data = json.loads(Path(dense_rankings_path).read_text(encoding="utf-8"))
    for tag, rdata in (("bm25", bm25_data), ("dense", dense_data)):
        if (
            rdata["dataset"] != dataset
            or rdata["corpus_sha256"] != c_sha
            or rdata["queries_sha256"] != q_sha
            or rdata["qrels_sha256"] != qr_sha
            or rdata["qids"] != qids_sorted
        ):
            raise ValueError(f"{tag} rankings provenance mismatch against {dataset_dir}")

    slice_meta, manifest_sha = load_manifest_slices_strict(manifest_path, qids_sorted)
    manifest_raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))

    fused_run: dict[str, list[str]] = {}
    bm25_hits_by_q: dict[str, list[tuple[str, float]]] = {}
    dense_hits_by_q: dict[str, list[tuple[str, float]]] = {}
    for qid in qids_sorted:
        bh = [(str(d), float(s)) for d, s in bm25_data["rankings"].get(qid, [])[:bm25_depth]]
        dh = [(str(d), float(s)) for d, s in dense_data["rankings"].get(qid, [])[:dense_depth]]
        bm25_hits_by_q[qid] = bh
        dense_hits_by_q[qid] = dh
        fused_run[qid] = fuse_for_config(bh, dh, locked_cfg, top_k=eval_top_k)

    scored_m, per_q = score_run(fused_run, qrels, n_boot=100, seed=42)
    for chk_metric in ("success@1", "ndcg@10", "mrr@10"):
        if chk_metric not in locked_metrics_blk:
            continue
        expected_v = float(locked_metrics_blk[chk_metric]["mean"])
        recomputed_v = float(scored_m[chk_metric]["mean"])
        if abs(recomputed_v - expected_v) > 1e-4:
            raise ValueError(
                f"Recomputed {chk_metric} ({recomputed_v:.4f}) does not match locked summary "
                f"({expected_v:.4f}) for {locked_cfg_name}."
            )

    j_dir = Path(judge_dir)
    j1 = read_jsonl_by_qid(j_dir / f"{judge_model_tag}_seed1.jsonl")
    j2 = read_jsonl_by_qid(j_dir / f"{judge_model_tag}_seed2.jsonl")
    m1 = read_jsonl_by_qid(j_dir / "private" / f"{judge_model_tag}_seed1_map.jsonl")
    m2 = read_jsonl_by_qid(j_dir / "private" / f"{judge_model_tag}_seed2_map.jsonl")
    key_rows = read_jsonl_by_qid(Path(pool_key_path))
    u1 = unblind_seed(j1, m1, key_rows)
    u2 = unblind_seed(j2, m2, key_rows)

    miss_entries: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    grade_rel_counts: Counter[str] = Counter()
    style_counts: Counter[str] = Counter()
    bucket_counts: Counter[str] = Counter()

    for idx, qid in enumerate(qids_sorted):
        if per_q["success@1"][idx] == 1.0:
            continue
        ranked = fused_run[qid]
        rank1_doc = ranked[0] if ranked else None
        qrel_docs = sorted(qrels[qid].keys())
        canonical_target = str(manifest_raw["queries"][qid]["doc_id"])

        fused_canonical_rank, _ = _rank_and_score(
            [(d, 0.0) for d in ranked], canonical_target
        )
        fused_best_qrel_rank = next(
            (r for r, d in enumerate(ranked, start=1) if d in qrels[qid]),
            None,
        )
        bm25_t_rank, _ = _rank_and_score(bm25_hits_by_q[qid], canonical_target)
        dense_t_rank, _ = _rank_and_score(dense_hits_by_q[qid], canonical_target)

        r1_bm25_rank, r1_bm25_score = (
            _rank_and_score(bm25_hits_by_q[qid], rank1_doc) if rank1_doc else (None, None)
        )
        r1_dense_rank, r1_dense_score = (
            _rank_and_score(dense_hits_by_q[qid], rank1_doc) if rank1_doc else (None, None)
        )

        g1_map = u1[qid]["doc_grades"]
        g2_map = u2[qid]["doc_grades"]
        c_s1 = int(g1_map[canonical_target]["grade"])
        c_s2 = int(g2_map[canonical_target]["grade"])

        entry: dict[str, Any] = {
            "qid": qid,
            "query": queries[qid],
            "style": slice_meta[qid]["style"],
            "overlap_bucket": slice_meta[qid]["overlap_bucket"],
            "canonical_target_doc_id": canonical_target,
            "canonical_target_title": corpus[canonical_target]["title"],
            "all_qrel_doc_ids": qrel_docs,
            "canonical_seed1_grade": c_s1,
            "canonical_seed2_grade": c_s2,
            "fused_target_rank": fused_canonical_rank,
            "fused_best_qrel_rank": fused_best_qrel_rank,
            "bm25_target_rank": bm25_t_rank,
            "dense_target_rank": dense_t_rank,
            "rank1_doc_id": rank1_doc,
            "rank1_title": corpus[rank1_doc]["title"] if rank1_doc and rank1_doc in corpus else None,
            "rank1_pisa_bm25_rank": r1_bm25_rank,
            "rank1_pisa_bm25_score": r1_bm25_score,
            "rank1_qwen3_dense_rank": r1_dense_rank,
            "rank1_qwen3_dense_score": r1_dense_score,
        }

        style_counts[entry["style"]] += 1
        bucket_counts[entry["overlap_bucket"]] += 1

        if rank1_doc is not None and rank1_doc in g1_map and rank1_doc in g2_map:
            classification = "judged_in_pool"
            r1_g1 = int(g1_map[rank1_doc]["grade"])
            r1_g2 = int(g2_map[rank1_doc]["grade"])
            mean_r1 = 0.5 * (r1_g1 + r1_g2)
            mean_c = 0.5 * (c_s1 + c_s2)
            if r1_g1 == 3 and r1_g2 == 3 and c_s1 == 3 and c_s2 == 3:
                rel = "tied_both_3_3_possible_false_negative"
            elif abs(mean_r1 - mean_c) <= 1e-12:
                rel = "tied_same_mean_grade"
            elif mean_r1 > mean_c:
                rel = "rank1_higher_than_canonical"
            else:
                rel = "target_strictly_higher_genuine_miss"
            grade_rel_counts[rel] += 1
            entry.update(
                {
                    "classification": classification,
                    "grade_relation": rel,
                    "rank1_seed1_grade": r1_g1,
                    "rank1_seed1_reason": g1_map[rank1_doc]["reason"],
                    "rank1_seed2_grade": r1_g2,
                    "rank1_seed2_reason": g2_map[rank1_doc]["reason"],
                    "rank1_pool_systems": list(g1_map[rank1_doc]["systems"]),
                }
            )
        else:
            retrieved_by_pisa = r1_bm25_rank is not None
            retrieved_by_dense = r1_dense_rank is not None
            if retrieved_by_pisa and not retrieved_by_dense:
                classification = "out_of_pool_pisa_only"
            elif retrieved_by_dense and not retrieved_by_pisa:
                classification = "out_of_pool_dense_only"
            elif retrieved_by_pisa and retrieved_by_dense:
                classification = "out_of_pool_both"
            else:
                classification = "out_of_pool_unknown"
            entry.update(
                {
                    "classification": classification,
                    "grade_relation": "unjudged_out_of_pool",
                    "retrieved_by_pisa": retrieved_by_pisa,
                    "retrieved_by_dense": retrieved_by_dense,
                    "rank1_pool_systems": [],
                    "note": (
                        "Rank-1 document is absent from the 4-system pools_306_key.jsonl "
                        f"(source={classification}); do not assume error."
                    ),
                }
            )
        class_counts[classification] += 1
        miss_entries.append(entry)

    report = {
        "dataset": dataset,
        "regime": sensitivity_regime or "primary",
        "sensitivity_regime": sensitivity_regime,
        "num_queries": len(qids_sorted),
        "locked_config_name": locked_cfg_name,
        "locked_config": locked_cfg,
        "candidate_depth": {
            "bm25_depth": bm25_depth,
            "dense_depth": dense_depth,
            "eval_top_k": eval_top_k,
        },
        "recomputed_metrics": {k: v["mean"] for k, v in scored_m.items()},
        "provenance": {
            "locked_summary_path": str(locked_summary_path),
            "locked_summary_sha256": locked_summary_sha,
            "corpus_sha256": c_sha,
            "queries_sha256": q_sha,
            "qrels_sha256": qr_sha,
            "manifest_sha256": manifest_sha,
            "pool_key_path": str(pool_key_path),
            "judge_dir": str(judge_dir),
            "judge_model_tag": judge_model_tag,
        },
        "summary": {
            "total_rank1_misses": len(miss_entries),
            "rank1_hit_count": len(qids_sorted) - len(miss_entries),
            "classification_counts": dict(sorted(class_counts.items())),
            "judged_grade_relation_counts": dict(sorted(grade_rel_counts.items())),
            "by_style": dict(sorted(style_counts.items())),
            "by_overlap_bucket": dict(sorted(bucket_counts.items())),
        },
        "misses": miss_entries,
    }

    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--locked-summary", required=True)
    p.add_argument("--bm25-rankings", required=True)
    p.add_argument("--dense-rankings", required=True)
    p.add_argument("--dataset-dir", default="data/beir/arxiv_silver_synth_curated")
    p.add_argument(
        "--manifest",
        default="data/beir/arxiv_silver_synth_curated/silver_manifest.json",
    )
    p.add_argument(
        "--pool-key",
        default="data/beir/arxiv_silver_synth_full_audit/pools_306_key.jsonl",
    )
    p.add_argument("--judge-dir", default="data/judge_runs/full_306")
    p.add_argument("--cache-dir", default="runs/tmp_cache")
    p.add_argument("--sensitivity-regime", default=None)
    p.add_argument("--judge-model-tag", default="gpt-6-luna")
    p.add_argument("--dataset", default="arxiv_silver_synth")
    p.add_argument("--output-json", required=True)
    args = p.parse_args(argv)

    rep = run_miss_audit(
        locked_summary_path=args.locked_summary,
        bm25_rankings_path=args.bm25_rankings,
        dense_rankings_path=args.dense_rankings,
        dataset_dir=args.dataset_dir,
        manifest_path=args.manifest,
        pool_key_path=args.pool_key,
        judge_dir=args.judge_dir,
        cache_dir=args.cache_dir,
        sensitivity_regime=args.sensitivity_regime,
        judge_model_tag=args.judge_model_tag,
        dataset=args.dataset,
        output_json=args.output_json,
    )
    s = rep["summary"]
    print(
        f"Miss Audit Complete | {rep['locked_config_name']} | "
        f"S@1={rep['recomputed_metrics']['success@1']:.4f} "
        f"({s['rank1_hit_count']}/{rep['num_queries']}) | misses={s['total_rank1_misses']}"
    )
    print(f"Classifications: {s['classification_counts']}")
    print(f"Judged grade relations: {s['judged_grade_relation_counts']}")
    print(f"Saved -> {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
