#!/usr/bin/env python3
"""Leakage-free LODO global fusion locking, query-level CV ceiling, and paired
cross-model comparisons over Step 2 fusion sweep JSONs.

Selects ONE global `(norm, alpha / rrf)` rule per encoder using scale-safe
minimax-regret over `nDCG@10`:
  - Primary constraint: among fusion configs whose max absolute drop vs. the
    stronger single arm (`max(bm25_only, dense_only)`) across every training-fold
    dataset is <= `--max-drop` (default 0.005 nDCG@10), maximize mean relative
    nDCG@10 gain over best single arm.
  - Fallback (if none satisfy `<= max_drop`): minimize max relative regret
    `(best_single - fusion) / best_single` across training-fold datasets.

Never selects by raw arithmetic mean nDCG@10 across heterogeneous datasets.
Reports LODO fold stability, explicit 4-dataset LODO coarseness caveat,
sensitivity analyses (e.g. `--max-drop 0.010` on n=50 `trec-covid`),
per-dataset query-level 5-fold CV ceilings (including single-arm fallback, with
`repeats=1` on `trec-covid` to preserve exact binary Wilson CIs and uninflated
paired permutation p-values), and paired locked cross-model deltas
(`Qwen3 - bge-small` and `Qwen3 - MiniLM`, including `curated_300` pooled
`low+medium`), with BH-FDR across `vs_best_single`, `vs_bm25_only`, and
`vs_dense_only`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from creatia.pisa_bm25 import assert_safe_writable_dir  # noqa: E402
from eval.compare_scorecards import (  # noqa: E402
    apply_bh_fdr_to_pairs,
    compute_mean_ci,
    derived_seed,
    load_manifest_slices_strict,
    paired_delta_ci,
    paired_permutation_test,
)

DEFAULT_METRICS = ["mrr@10", "ndcg@10", "success@1", "recall@100"]
DATASET_DISPLAY_ORDER = ("arxiv_silver_synth", "scifact", "scidocs", "trec-covid")
ENCODER_DISPLAY_ORDER = (
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
    "Qwen/Qwen3-Embedding-0.6B",
)
QWEN3_ARM = "dense:Qwen/Qwen3-Embedding-0.6B"
BGE_ARM = "dense:BAAI/bge-small-en-v1.5"
MINILM_ARM = "dense:sentence-transformers/all-MiniLM-L6-v2"


def select_minimax_regret(
    train_datasets: list[str],
    sweeps_by_ds: dict[str, dict[str, Any]],
    candidate_names: list[str],
    *,
    max_abs_drop: float = 0.005,
) -> dict[str, Any]:
    """Scale-safe minimax-regret selector over `train_datasets` on `nDCG@10`."""
    if not train_datasets:
        raise ValueError("train_datasets must be non-empty.")
    if not candidate_names:
        raise ValueError("candidate_names must be non-empty.")

    best_single_ndcg: dict[str, float] = {}
    for ds in train_datasets:
        arms = sweeps_by_ds[ds]["arms"]
        bm25_v = float(np.mean(arms["bm25_only"]["per_query"]["ndcg@10"]))
        dense_v = float(np.mean(arms["dense_only"]["per_query"]["ndcg@10"]))
        best_single_ndcg[ds] = max(bm25_v, dense_v)

    scored: list[dict[str, Any]] = []
    for cname in candidate_names:
        abs_drops: dict[str, float] = {}
        rel_gains: dict[str, float] = {}
        rel_regrets: dict[str, float] = {}
        for ds in train_datasets:
            cand_v = float(np.mean(sweeps_by_ds[ds]["arms"][cname]["per_query"]["ndcg@10"]))
            ref_v = best_single_ndcg[ds]
            if ref_v <= 0:
                raise ValueError(f"Non-positive best_single nDCG@10 on {ds}: {ref_v}")
            abs_drop = ref_v - cand_v
            rel_gain = (cand_v - ref_v) / ref_v
            abs_drops[ds] = round(abs_drop, 6)
            rel_gains[ds] = round(rel_gain, 6)
            rel_regrets[ds] = round(-rel_gain, 6)

        max_drop = max(abs_drops.values())
        max_regret = max(rel_regrets.values())
        mean_gain = float(np.mean(list(rel_gains.values())))
        scored.append(
            {
                "config": cname,
                "feasible": max_drop <= max_abs_drop + 1e-12,
                "max_abs_drop": round(max_drop, 6),
                "max_rel_regret": round(max_regret, 6),
                "mean_rel_gain": round(mean_gain, 6),
                "abs_drops_by_dataset": abs_drops,
                "rel_gains_by_dataset": rel_gains,
            }
        )

    feasible = [s for s in scored if s["feasible"]]
    if feasible:
        feasible.sort(
            key=lambda s: (
                -s["mean_rel_gain"],
                s["max_abs_drop"],
                s["max_rel_regret"],
                s["config"],
            )
        )
        chosen = feasible[0]
        ranking = feasible + sorted(
            [s for s in scored if not s["feasible"]],
            key=lambda s: (s["max_rel_regret"], -s["mean_rel_gain"], s["config"]),
        )
        used_fallback = False
        rule = f"feasible_max_drop<={max_abs_drop}_max_mean_rel_gain"
    else:
        scored.sort(
            key=lambda s: (
                s["max_rel_regret"],
                -s["mean_rel_gain"],
                s["max_abs_drop"],
                s["config"],
            )
        )
        chosen = scored[0]
        ranking = scored
        used_fallback = True
        rule = "fallback_minimax_rel_regret"

    return {
        "selected": chosen["config"],
        "selection_rule": rule,
        "used_fallback": used_fallback,
        "feasible_count": len(feasible),
        "chosen_stats": chosen,
        "top_5_candidates": ranking[:5],
    }


def _best_single_arm_name(sweep: dict[str, Any]) -> str:
    arms = sweep["arms"]
    bm25_v = float(np.mean(arms["bm25_only"]["per_query"]["ndcg@10"]))
    dense_v = float(np.mean(arms["dense_only"]["per_query"]["ndcg@10"]))
    return "bm25_only" if bm25_v >= dense_v else "dense_only"


def _paired_metric_block(
    scores_a: list[float],
    scores_b: list[float],
    *,
    tag_prefix: str,
    n_boot: int,
    n_perm: int,
    seed: int,
) -> dict[str, Any]:
    ci = paired_delta_ci(
        scores_a,
        scores_b,
        n_boot=n_boot,
        seed=derived_seed(seed, f"{tag_prefix}_boot"),
    )
    perm = paired_permutation_test(
        scores_a,
        scores_b,
        n_perm=n_perm,
        seed=derived_seed(seed, f"{tag_prefix}_perm"),
    )
    lo, hi = ci["ci95"]
    return {
        "mean_a": round(float(np.mean(scores_a)), 4),
        "mean_b": round(float(np.mean(scores_b)), 4),
        "delta": ci["delta"],
        "ci95": ci["ci95"],
        "ci_method": "bootstrap_pct",
        "includes_zero": bool(lo <= 0.0 <= hi),
        **perm,
    }


def compute_query_cv_ceiling(
    sweep: dict[str, Any],
    fusion_names: list[str],
    metrics: list[str],
    *,
    k_folds: int,
    repeats: int,
    n_boot: int,
    n_perm: int,
    seed: int,
) -> dict[str, Any]:
    """Per-dataset K-fold (or repeated K-fold) CV ceiling on cached per_query arrays."""
    dataset = sweep["dataset"]
    n_q = int(sweep["num_queries"])
    if n_q < k_folds:
        raise ValueError(f"Dataset {dataset} has only {n_q} queries < k_folds={k_folds}.")

    arms = sweep["arms"]
    ndcg_mat = np.stack(
        [np.asarray(arms[c]["per_query"]["ndcg@10"], dtype=np.float64) for c in fusion_names]
    )  # shape (C, N)
    metric_mats = {
        m: np.stack([np.asarray(arms[c]["per_query"][m], dtype=np.float64) for c in fusion_names])
        for m in metrics
    }

    oof_accum = {m: np.zeros(n_q, dtype=np.float64) for m in metrics}
    repeat_ndcg_means: list[float] = []
    fold_picks: Counter[str] = Counter()

    for rep in range(repeats):
        rng = np.random.default_rng(derived_seed(seed, "qcv_split", dataset, str(rep)))
        perm = rng.permutation(n_q)
        folds = np.array_split(perm, k_folds)
        rep_oof = {m: np.empty(n_q, dtype=np.float64) for m in metrics}
        for k in range(k_folds):
            val_idx = folds[k]
            train_mask = np.ones(n_q, dtype=bool)
            train_mask[val_idx] = False
            train_means = ndcg_mat[:, train_mask].mean(axis=1)
            best_idx = int(np.argmax(train_means))
            # Tie-break deterministically by lexicographical config name if exact tie
            best_val = train_means[best_idx]
            tied = [i for i, v in enumerate(train_means) if abs(v - best_val) <= 1e-12]
            if len(tied) > 1:
                best_idx = min(tied, key=lambda i: fusion_names[i])
            fold_picks[fusion_names[best_idx]] += 1
            for m in metrics:
                rep_oof[m][val_idx] = metric_mats[m][best_idx, val_idx]
        repeat_ndcg_means.append(round(float(rep_oof["ndcg@10"].mean()), 4))
        for m in metrics:
            oof_accum[m] += rep_oof[m]

    oof_avg = {m: (oof_accum[m] / repeats).tolist() for m in metrics}
    best_single_name = _best_single_arm_name(sweep)

    metrics_out: dict[str, Any] = {}
    vs_best_single: dict[str, Any] = {}
    for m in metrics:
        metrics_out[m] = compute_mean_ci(
            oof_avg[m],
            n_boot=n_boot,
            seed=derived_seed(seed, "qcv_metric", dataset, sweep["dense_arm"], m),
        )
        base_vals = [float(v) for v in arms[best_single_name]["per_query"][m]]
        vs_best_single[m] = _paired_metric_block(
            base_vals,
            oof_avg[m],
            tag_prefix=f"qcv_vs_{best_single_name}_{dataset}_{sweep['dense_arm']}_{m}",
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed,
        )

    return {
        "k_folds": k_folds,
        "repeats": repeats,
        "best_single_arm": best_single_name,
        "cv_candidate_arms": list(fusion_names),
        "fold_selection_counts": dict(fold_picks.most_common()),
        "repeat_ndcg10_mean": round(float(np.mean(repeat_ndcg_means)), 4),
        "repeat_ndcg10_std": round(float(np.std(repeat_ndcg_means, ddof=0)), 4),
        "repeat_ndcg10_range": [min(repeat_ndcg_means), max(repeat_ndcg_means)],
        "metrics": metrics_out,
        "vs_best_single": vs_best_single,
        "per_query_oof": oof_avg,
    }


def _static_pisa_config_view(sc: dict[str, Any]) -> dict[str, Any] | None:
    pisa_cfg = (sc.get("bm25_extra_meta") or {}).get("pisa_config")
    if not isinstance(pisa_cfg, dict):
        return None
    keys = (
        "mode",
        "title_repeat",
        "title_weight",
        "abstract_weight",
        "tokenizer_mode",
        "stemmer",
        "encoding",
        "algorithm",
        "block_size",
        "stopwords_name",
        "stopwords_sha256",
        "k1",
        "b",
    )
    return {k: pisa_cfg.get(k) for k in keys if k in pisa_cfg}


def _bm25_cap_c_from_sweep(sc: dict[str, Any]) -> Any:
    return ((sc.get("normalization_specs") or {}).get("convex_bm25cap") or {}).get("bm25_cap_c")


def _validate_and_group_sweeps(
    sweep_paths: list[str],
) -> tuple[dict[str, dict[str, dict[str, Any]]], list[str], list[str], dict[str, list[str]]]:
    loaded = [(p, json.loads(Path(p).read_text(encoding="utf-8"))) for p in sweep_paths]
    if not loaded:
        raise ValueError("No sweep JSON files provided.")

    by_encoder: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    by_dataset: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)

    for path, data in loaded:
        ds = data["dataset"]
        enc = data["dense_arm"]
        if ds in by_encoder[enc]:
            raise ValueError(f"Duplicate sweep for dataset={ds!r}, dense_arm={enc!r}: {path}")
        by_encoder[enc][ds] = {**data, "_source_path": path}
        by_dataset[ds].append((path, data))

    datasets_present = sorted(
        by_dataset.keys(),
        key=lambda d: (DATASET_DISPLAY_ORDER.index(d) if d in DATASET_DISPLAY_ORDER else 999, d),
    )
    ref_enc_list = sorted(
        by_encoder.keys(),
        key=lambda e: (
            ENCODER_DISPLAY_ORDER.index(e.split(":", 1)[1])
            if ":" in e and e.split(":", 1)[1] in ENCODER_DISPLAY_ORDER
            else 999,
            e,
        ),
    )

    # Validate provenance & identical BM25 baseline across all encoders within each dataset
    qids_by_dataset: dict[str, list[str]] = {}
    for ds, items in by_dataset.items():
        if len(items) != len(ref_enc_list):
            raise ValueError(
                f"Incomplete encoder coverage on dataset={ds!r}: "
                f"got {len(items)}, expected {len(ref_enc_list)}."
            )
        ref_path, ref_sc = items[0]
        qids_by_dataset[ds] = list(ref_sc["qids"])
        ref_bm25_pq = ref_sc["arms"]["bm25_only"]["per_query"]
        ref_depth = ref_sc.get("candidate_depth")
        ref_pisa = _static_pisa_config_view(ref_sc)
        ref_cap_c = _bm25_cap_c_from_sweep(ref_sc)
        for other_path, other_sc in items[1:]:
            for field in (
                "corpus_sha256",
                "queries_sha256",
                "qrels_sha256",
                "manifest_sha256",
                "qids",
                "bm25_arm",
                "n_boot",
                "n_perm",
                "alpha",
                "seed",
            ):
                if other_sc.get(field) != ref_sc.get(field):
                    raise ValueError(
                        f"Provenance mismatch on dataset={ds!r} field={field!r} "
                        f"between {ref_path} and {other_path}."
                    )
            if _bm25_cap_c_from_sweep(other_sc) != ref_cap_c:
                raise ValueError(
                    f"bm25_cap_c mismatch on {ds!r} between {ref_path} and {other_path}: "
                    f"{ref_cap_c} != {_bm25_cap_c_from_sweep(other_sc)}."
                )
            if other_sc.get("candidate_depth") != ref_depth:
                raise ValueError(
                    f"candidate_depth mismatch on {ds!r} between {ref_path} and {other_path}: "
                    f"{ref_depth} != {other_sc.get('candidate_depth')}."
                )
            if _static_pisa_config_view(other_sc) != ref_pisa:
                raise ValueError(
                    f"bm25_extra_meta.pisa_config mismatch on {ds!r} between {ref_path} and {other_path}: "
                    f"{ref_pisa} != {_static_pisa_config_view(other_sc)}."
                )
            other_bm25_pq = other_sc["arms"]["bm25_only"]["per_query"]
            if set(other_bm25_pq.keys()) != set(ref_bm25_pq.keys()):
                raise ValueError(
                    f"bm25_only per_query metric keys differ on {ds!r} between {ref_path} and {other_path}."
                )
            for m_key, m_vals in ref_bm25_pq.items():
                if other_bm25_pq[m_key] != m_vals:
                    raise ValueError(
                        f"bm25_only per_query[{m_key!r}] differs on {ds!r} between {ref_path} and {other_path}."
                    )

    return dict(by_encoder), datasets_present, ref_enc_list, qids_by_dataset


def _parse_dataset_manifests(raw_items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in raw_items or []:
        if "=" not in item:
            raise ValueError(f"Expected <dataset>=<manifest_path>, got {item!r}")
        ds, path = item.split("=", 1)
        out[ds.strip()] = path.strip()
    return out


def _evaluate_locked_regime(
    *,
    by_encoder: dict[str, dict[str, dict[str, Any]]],
    datasets: list[str],
    encoders: list[str],
    qids_by_ds: dict[str, list[str]],
    fusion_names: list[str],
    slice_meta_by_ds: dict[str, tuple[dict[str, dict[str, str]], str]],
    eval_metrics: list[str],
    max_abs_drop: float,
    n_boot: int,
    n_perm: int,
    alpha: float,
    seed: int,
    qcv_by_enc_ds: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    encoder_blocks: dict[str, Any] = {}
    locked_vs_best_refs: list[dict[str, Any]] = []
    locked_vs_bm25_refs: list[dict[str, Any]] = []
    locked_vs_dense_refs: list[dict[str, Any]] = []

    for enc in encoders:
        sweeps_by_ds = by_encoder[enc]

        global_sel = select_minimax_regret(
            datasets, sweeps_by_ds, fusion_names, max_abs_drop=max_abs_drop
        )
        locked_cfg = global_sel["selected"]

        lodo_folds: dict[str, Any] = {}
        lodo_chosen_list: list[str] = []
        for held_out in datasets:
            train_ds = [d for d in datasets if d != held_out]
            fold_sel = select_minimax_regret(
                train_ds, sweeps_by_ds, fusion_names, max_abs_drop=max_abs_drop
            )
            fold_cfg = fold_sel["selected"]
            lodo_chosen_list.append(fold_cfg)

            held_sweep = sweeps_by_ds[held_out]
            best_single = _best_single_arm_name(held_sweep)
            held_arms = held_sweep["arms"]
            fold_metrics = {}
            fold_vs_best = {}
            for m in eval_metrics:
                vals_f = [float(v) for v in held_arms[fold_cfg]["per_query"][m]]
                vals_bs = [float(v) for v in held_arms[best_single]["per_query"][m]]
                fold_metrics[m] = compute_mean_ci(
                    vals_f,
                    n_boot=n_boot,
                    seed=derived_seed(seed, "lodo_metric", enc, held_out, fold_cfg, m),
                )
                fold_vs_best[m] = _paired_metric_block(
                    vals_bs,
                    vals_f,
                    tag_prefix=f"lodo_{enc}_{held_out}_{fold_cfg}_{m}",
                    n_boot=n_boot,
                    n_perm=n_perm,
                    seed=seed,
                )
            lodo_folds[held_out] = {
                "train_datasets": train_ds,
                "selected": fold_cfg,
                "selection_rule": fold_sel["selection_rule"],
                "used_fallback": fold_sel["used_fallback"],
                "best_single_arm": best_single,
                "matches_global_locked": fold_cfg == locked_cfg,
                "metrics": fold_metrics,
                "vs_best_single": fold_vs_best,
            }

        unique_fold_cfgs = sorted(set(lodo_chosen_list))
        fold_stability = {
            "fold_configs": {d: lodo_folds[d]["selected"] for d in datasets},
            "unique_configs": unique_fold_cfgs,
            "all_folds_identical": len(unique_fold_cfgs) == 1,
            "agreement_with_global": sum(
                1 for d in datasets if lodo_folds[d]["matches_global_locked"]
            ),
            "num_folds": len(datasets),
            "lodo_limitation_note": (
                f"LODO CV spans only {len(datasets)} heterogeneous datasets ({', '.join(datasets)}); "
                "each fold fits on 3 datasets only, so cross-dataset generalization estimates remain coarse."
            ),
        }

        per_dataset_out: dict[str, Any] = {}
        for ds in datasets:
            sw = sweeps_by_ds[ds]
            arms = sw["arms"]
            best_single = _best_single_arm_name(sw)

            locked_metrics = {}
            vs_best = {}
            vs_bm25 = {}
            vs_dense = {}
            for m in eval_metrics:
                v_lock = [float(v) for v in arms[locked_cfg]["per_query"][m]]
                v_best = [float(v) for v in arms[best_single]["per_query"][m]]
                v_bm25 = [float(v) for v in arms["bm25_only"]["per_query"][m]]
                v_dense = [float(v) for v in arms["dense_only"]["per_query"][m]]
                locked_metrics[m] = compute_mean_ci(
                    v_lock,
                    n_boot=n_boot,
                    seed=derived_seed(seed, "locked_metric", enc, ds, locked_cfg, m),
                )
                vs_best[m] = _paired_metric_block(
                    v_best,
                    v_lock,
                    tag_prefix=f"locked_best_{enc}_{ds}_{m}",
                    n_boot=n_boot,
                    n_perm=n_perm,
                    seed=seed,
                )
                vs_bm25[m] = _paired_metric_block(
                    v_bm25,
                    v_lock,
                    tag_prefix=f"locked_bm25_{enc}_{ds}_{m}",
                    n_boot=n_boot,
                    n_perm=n_perm,
                    seed=seed,
                )
                vs_dense[m] = _paired_metric_block(
                    v_dense,
                    v_lock,
                    tag_prefix=f"locked_dense_{enc}_{ds}_{m}",
                    n_boot=n_boot,
                    n_perm=n_perm,
                    seed=seed,
                )
            locked_vs_best_refs.append({"metrics": vs_best})
            locked_vs_bm25_refs.append({"metrics": vs_bm25})
            locked_vs_dense_refs.append({"metrics": vs_dense})

            ds_entry: dict[str, Any] = {
                "num_queries": sw["num_queries"],
                "best_single_arm": best_single,
                "single_arm_means_ndcg10": {
                    "bm25_only": round(float(np.mean(arms["bm25_only"]["per_query"]["ndcg@10"])), 4),
                    "dense_only": round(float(np.mean(arms["dense_only"]["per_query"]["ndcg@10"])), 4),
                },
                "locked_global": {
                    "config": locked_cfg,
                    "metrics": locked_metrics,
                    "vs_best_single": vs_best,
                    "vs_bm25_only": vs_bm25,
                    "vs_dense_only": vs_dense,
                },
                "lodo_heldout": lodo_folds[ds],
            }
            if qcv_by_enc_ds is not None and (enc, ds) in qcv_by_enc_ds:
                ds_entry["query_cv_ceiling"] = qcv_by_enc_ds[(enc, ds)]
            if "low+medium" in (arms[locked_cfg].get("overlap_slices") or {}):
                ds_entry["locked_global"]["low_medium_slice"] = arms[locked_cfg]["overlap_slices"]["low+medium"]
                ds_entry["best_single_low_medium_slice"] = arms[best_single]["overlap_slices"]["low+medium"]
            per_dataset_out[ds] = ds_entry

        encoder_blocks[enc] = {
            "locked_config": locked_cfg,
            "locked_config_params": sweeps_by_ds[datasets[0]]["arms"][locked_cfg]["config"],
            "global_selection": global_sel,
            "lodo_fold_stability": fold_stability,
            "datasets": per_dataset_out,
        }

    locked_fdr_size = apply_bh_fdr_to_pairs(
        locked_vs_best_refs, eval_metrics, alpha=alpha
    )
    locked_vs_bm25_fdr_size = apply_bh_fdr_to_pairs(
        locked_vs_bm25_refs, eval_metrics, alpha=alpha
    )
    locked_vs_dense_fdr_size = apply_bh_fdr_to_pairs(
        locked_vs_dense_refs, eval_metrics, alpha=alpha
    )

    cross_model_pairs: list[dict[str, Any]] = []
    exploratory_lm_pairs: list[dict[str, Any]] = []
    for base_enc in (BGE_ARM, MINILM_ARM):
        if QWEN3_ARM not in encoder_blocks or base_enc not in encoder_blocks:
            continue
        cfg_q3 = encoder_blocks[QWEN3_ARM]["locked_config"]
        cfg_base = encoder_blocks[base_enc]["locked_config"]
        for ds in datasets:
            sw_q3 = by_encoder[QWEN3_ARM][ds]
            pq_q3 = sw_q3["arms"][cfg_q3]["per_query"]
            pq_base = by_encoder[base_enc][ds]["arms"][cfg_base]["per_query"]
            m_res: dict[str, Any] = {}
            for m in eval_metrics:
                sa = [float(v) for v in pq_base[m]]
                sb = [float(v) for v in pq_q3[m]]
                m_res[m] = _paired_metric_block(
                    sa,
                    sb,
                    tag_prefix=f"xmodel_{base_enc}_{cfg_base}_vs_{QWEN3_ARM}_{cfg_q3}_{ds}_{m}",
                    n_boot=n_boot,
                    n_perm=n_perm,
                    seed=seed,
                )
            cross_model_pairs.append(
                {
                    "label": f"(PISA + Qwen3 [{cfg_q3}]) - (PISA + {base_enc.split(':', 1)[1]} [{cfg_base}])",
                    "dataset": ds,
                    "n_queries": sw_q3["num_queries"],
                    "arm_a": base_enc,
                    "arm_a_locked_config": cfg_base,
                    "arm_b": QWEN3_ARM,
                    "arm_b_locked_config": cfg_q3,
                    "metrics": m_res,
                }
            )

            if ds in slice_meta_by_ds:
                s_meta, _ = slice_meta_by_ds[ds]
                lm_idxs = [
                    i
                    for i, qid in enumerate(qids_by_ds[ds])
                    if s_meta[qid].get("overlap_bucket") in ("low", "medium")
                ]
                if lm_idxs:
                    lm_res: dict[str, Any] = {}
                    for m in eval_metrics:
                        sa_lm = [float(pq_base[m][i]) for i in lm_idxs]
                        sb_lm = [float(pq_q3[m][i]) for i in lm_idxs]
                        lm_res[m] = _paired_metric_block(
                            sa_lm,
                            sb_lm,
                            tag_prefix=f"xmodel_lm_{base_enc}_{cfg_base}_vs_{QWEN3_ARM}_{cfg_q3}_{ds}_{m}",
                            n_boot=n_boot,
                            n_perm=n_perm,
                            seed=seed,
                        )
                    exploratory_lm_pairs.append(
                        {
                            "label": (
                                f"(PISA + Qwen3 [{cfg_q3}]) - (PISA + {base_enc.split(':', 1)[1]} [{cfg_base}]) "
                                f"[{ds} low+medium n={len(lm_idxs)}]"
                            ),
                            "dataset": ds,
                            "slice": "low+medium",
                            "n_queries": len(lm_idxs),
                            "arm_a": base_enc,
                            "arm_a_locked_config": cfg_base,
                            "arm_b": QWEN3_ARM,
                            "arm_b_locked_config": cfg_q3,
                            "metrics": lm_res,
                        }
                    )

    xmodel_fdr_size = (
        apply_bh_fdr_to_pairs(cross_model_pairs, eval_metrics, alpha=alpha)
        if cross_model_pairs
        else 0
    )
    lm_fdr_size = (
        apply_bh_fdr_to_pairs(
            exploratory_lm_pairs,
            eval_metrics,
            alpha=alpha,
            q_key="q_bh_exploratory",
            sig_key="significant_fdr_exploratory",
            update_significant=False,
        )
        if exploratory_lm_pairs
        else 0
    )

    return {
        "max_abs_drop_ndcg10": max_abs_drop,
        "parameters": {
            "max_abs_drop_ndcg10": max_abs_drop,
            "locked_vs_best_fdr_family_size": locked_fdr_size,
            "locked_vs_bm25_fdr_family_size": locked_vs_bm25_fdr_size,
            "locked_vs_dense_fdr_family_size": locked_vs_dense_fdr_size,
            "cross_model_fdr_family_size": xmodel_fdr_size,
            "exploratory_low_medium_fdr_family_size": lm_fdr_size,
            "alpha": alpha,
            "n_boot": n_boot,
            "n_perm": n_perm,
            "seed": seed,
        },
        "locked_vs_best_fdr_family_size": locked_fdr_size,
        "locked_vs_bm25_fdr_family_size": locked_vs_bm25_fdr_size,
        "locked_vs_dense_fdr_family_size": locked_vs_dense_fdr_size,
        "encoders_summary": encoder_blocks,
        "cross_model_locked_comparisons": {
            "fdr_family_size": xmodel_fdr_size,
            "alpha": alpha,
            "pairs": cross_model_pairs,
        },
        "exploratory_low_medium_cross_model": {
            "fdr_family_note": (
                "Exploratory low+medium slice cross-model comparisons use a separate "
                "BH-FDR family and are NOT pooled with the primary 4-dataset family."
            ),
            "fdr_family_size": lm_fdr_size,
            "alpha": alpha,
            "pairs": exploratory_lm_pairs,
        },
    }


def lock_and_summarize(
    *,
    sweep_paths: list[str],
    output_json: str | Path,
    dataset_manifests: dict[str, str] | None = None,
    metrics: list[str] | None = None,
    max_abs_drop: float = 0.005,
    sensitivity_max_drops: list[float] | None = None,
    cv_folds: int = 5,
    trec_repeats: int = 1,
    trec_dataset: str = "trec-covid",
    n_boot: int = 10_000,
    n_perm: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    out_path = Path(output_json)
    assert_safe_writable_dir(out_path.parent).mkdir(parents=True, exist_ok=True)
    eval_metrics = list(metrics or DEFAULT_METRICS)

    by_encoder, datasets, encoders, qids_by_ds = _validate_and_group_sweeps(sweep_paths)

    manifests = dict(dataset_manifests or {})
    slice_meta_by_ds: dict[str, tuple[dict[str, dict[str, str]], str]] = {}
    for ds, mpath in manifests.items():
        if ds in qids_by_ds:
            slice_meta_by_ds[ds] = load_manifest_slices_strict(mpath, qids_by_ds[ds])

    # Require identical arm coverage across all sweeps instead of silently intersecting
    ref_enc = encoders[0]
    ref_ds = datasets[0]
    ref_arms = set(by_encoder[ref_enc][ref_ds]["arms"].keys())
    for enc in encoders:
        for ds in datasets:
            arm_keys = set(by_encoder[enc][ds]["arms"].keys())
            if arm_keys != ref_arms:
                missing = sorted(ref_arms - arm_keys)
                extra = sorted(arm_keys - ref_arms)
                raise ValueError(
                    f"Arm set mismatch on ({enc}, {ds}) vs ({ref_enc}, {ref_ds}): "
                    f"missing={missing}, extra={extra}."
                )
    fusion_names = sorted(a for a in ref_arms if a not in ("bm25_only", "dense_only"))
    if not fusion_names:
        raise ValueError("No common fusion configurations found across all sweep files.")

    # Query-level CV candidate pool includes single arms so CV can abstain cleanly when fusion hurts
    cv_candidates = ["bm25_only", "dense_only"] + fusion_names
    qcv_by_enc_ds: dict[tuple[str, str], dict[str, Any]] = {}
    qcv_vs_best_refs: list[dict[str, Any]] = []
    for enc in encoders:
        for ds in datasets:
            sw = by_encoder[enc][ds]
            reps = trec_repeats if ds == trec_dataset else 1
            qcv = compute_query_cv_ceiling(
                sw,
                cv_candidates,
                eval_metrics,
                k_folds=cv_folds,
                repeats=reps,
                n_boot=n_boot,
                n_perm=n_perm,
                seed=seed,
            )
            qcv_vs_best_refs.append({"metrics": qcv["vs_best_single"]})
            qcv_by_enc_ds[(enc, ds)] = {k: v for k, v in qcv.items() if k != "per_query_oof"}
    qcv_fdr_size = apply_bh_fdr_to_pairs(
        qcv_vs_best_refs, eval_metrics, alpha=alpha
    )

    primary = _evaluate_locked_regime(
        by_encoder=by_encoder,
        datasets=datasets,
        encoders=encoders,
        qids_by_ds=qids_by_ds,
        fusion_names=fusion_names,
        slice_meta_by_ds=slice_meta_by_ds,
        eval_metrics=eval_metrics,
        max_abs_drop=max_abs_drop,
        n_boot=n_boot,
        n_perm=n_perm,
        alpha=alpha,
        seed=seed,
        qcv_by_enc_ds=qcv_by_enc_ds,
    )

    sens_drops = [0.010] if sensitivity_max_drops is None else list(sensitivity_max_drops)
    sensitivity_analyses: dict[str, Any] = {}
    for s_drop in sens_drops:
        if abs(s_drop - max_abs_drop) <= 1e-12:
            continue
        key = f"max_drop_{s_drop:.3f}"
        sensitivity_analyses[key] = _evaluate_locked_regime(
            by_encoder=by_encoder,
            datasets=datasets,
            encoders=encoders,
            qids_by_ds=qids_by_ds,
            fusion_names=fusion_names,
            slice_meta_by_ds=slice_meta_by_ds,
            eval_metrics=eval_metrics,
            max_abs_drop=s_drop,
            n_boot=n_boot,
            n_perm=n_perm,
            alpha=alpha,
            seed=seed,
            qcv_by_enc_ds=None,
        )

    summary = {
        "datasets": datasets,
        "encoders": encoders,
        "metrics": eval_metrics,
        "parameters": {
            "max_abs_drop_ndcg10": max_abs_drop,
            "sensitivity_max_drops": [s for s in sens_drops if abs(s - max_abs_drop) > 1e-12],
            "cv_folds": cv_folds,
            "cv_includes_single_arms": True,
            "trec_dataset": trec_dataset,
            "trec_cv_repeats": trec_repeats,
            "n_boot": n_boot,
            "n_perm": n_perm,
            "alpha": alpha,
            "seed": seed,
            "locked_vs_best_fdr_family_size": primary["locked_vs_best_fdr_family_size"],
            "locked_vs_bm25_fdr_family_size": primary["locked_vs_bm25_fdr_family_size"],
            "locked_vs_dense_fdr_family_size": primary["locked_vs_dense_fdr_family_size"],
            "query_cv_vs_best_fdr_family_size": qcv_fdr_size,
            "cross_model_fdr_family_size": primary["cross_model_locked_comparisons"]["fdr_family_size"],
            "exploratory_low_medium_fdr_family_size": primary["exploratory_low_medium_cross_model"]["fdr_family_size"],
        },
        "provenance": {
            ds: {
                "num_docs": by_encoder[encoders[0]][ds]["num_docs"],
                "num_queries": by_encoder[encoders[0]][ds]["num_queries"],
                "corpus_sha256": by_encoder[encoders[0]][ds]["corpus_sha256"],
                "queries_sha256": by_encoder[encoders[0]][ds]["queries_sha256"],
                "qrels_sha256": by_encoder[encoders[0]][ds]["qrels_sha256"],
                "manifest_sha256": slice_meta_by_ds[ds][1] if ds in slice_meta_by_ds else None,
                "bm25_arm": by_encoder[encoders[0]][ds]["bm25_arm"],
                "bm25_extra_meta": by_encoder[encoders[0]][ds].get("bm25_extra_meta"),
                "candidate_depth": by_encoder[encoders[0]][ds].get("candidate_depth"),
            }
            for ds in datasets
        },
        "source_sweeps": sorted(sweep_paths),
        "encoders_summary": primary["encoders_summary"],
        "cross_model_locked_comparisons": primary["cross_model_locked_comparisons"],
        "exploratory_low_medium_cross_model": primary["exploratory_low_medium_cross_model"],
        "sensitivity_methodology_note": (
            "Because n=50 on trec-covid has wide sampling variance, a hard max_abs_drop <= 0.005 "
            "cliff can throttle dense-heavy encoders; max_drop=0.010 sensitivity is reported "
            "alongside the unchanged primary <=0.005 regime."
        )
        if sensitivity_analyses
        else None,
        "sensitivity_analyses": sensitivity_analyses,
    }

    tmp_out = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    tmp_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_out, out_path)
    return summary


def _print_report(summary: dict[str, Any]) -> None:
    print("\n=== Locked Global Fusion Rules (LODO Minimax-Regret) ===")
    for enc, block in summary["encoders_summary"].items():
        stab = block["lodo_fold_stability"]
        gs = block["global_selection"]
        print(
            f"\n[{enc}] locked={block['locked_config']} "
            f"(rule={gs['selection_rule']}, fallback={gs['used_fallback']}, "
            f"LODO identical={stab['all_folds_identical']}, folds={stab['fold_configs']})"
        )
        print(
            f"  {'Dataset':<20} {'BestSingle':>10} {'Locked':>8} {'Delta':>8} {'q_bh':>9} "
            f"{'LODO_OOF':>8} {'QCV_Ceil':>8} {'LockedCfg':<22}"
        )
        for ds in summary["datasets"]:
            d_ent = block["datasets"][ds]
            lg = d_ent["locked_global"]
            nd_lock = lg["metrics"]["ndcg@10"]["mean"]
            nd_bs = max(d_ent["single_arm_means_ndcg10"].values())
            vs_b = lg["vs_best_single"]["ndcg@10"]
            lodo_v = d_ent["lodo_heldout"]["metrics"]["ndcg@10"]["mean"]
            qcv_v = d_ent["query_cv_ceiling"]["metrics"]["ndcg@10"]["mean"]
            print(
                f"  {ds:<20} {nd_bs:>10.4f} {nd_lock:>8.4f} {vs_b['delta']:>+8.4f} "
                f"{vs_b['q_bh']:>9.5f} {lodo_v:>8.4f} {qcv_v:>8.4f} {lg['config']:<22}"
            )

    print(
        f"\n=== Cross-Model Locked Comparisons (FDR m={summary['cross_model_locked_comparisons']['fdr_family_size']}) ==="
    )
    for p in summary["cross_model_locked_comparisons"]["pairs"]:
        print(f"  {p['dataset']} | {p['label']} (n={p['n_queries']}):")
        for m in summary["metrics"]:
            mi = p["metrics"][m]
            sig = "SIG_FDR" if mi["significant_fdr"] else "ns"
            print(
                f"    {m:<11} {mi['mean_a']:.4f} -> {mi['mean_b']:.4f} "
                f"({mi['delta']:+.4f}, CI={mi['ci95']}, p={mi['p_perm']:.5f}, q={mi['q_bh']:.5f} [{sig}])"
            )

    lm_blk = summary["exploratory_low_medium_cross_model"]
    if lm_blk["pairs"]:
        print(
            f"\n=== Exploratory low+medium Cross-Model (FDR m={lm_blk['fdr_family_size']}) ==="
        )
        for p in lm_blk["pairs"]:
            print(f"  {p['label']}:")
            for m in summary["metrics"]:
                mi = p["metrics"][m]
                sig = "SIG_FDR" if mi["significant_fdr_exploratory"] else "ns"
                print(
                    f"    {m:<11} {mi['mean_a']:.4f} -> {mi['mean_b']:.4f} "
                    f"({mi['delta']:+.4f}, CI={mi['ci95']}, p={mi['p_perm']:.5f}, "
                    f"q_exp={mi['q_bh_exploratory']:.5f} [{sig}])"
                )


    for key, sens in (summary.get("sensitivity_analyses") or {}).items():
        print(f"\n=== Sensitivity Regime: {key} (max_drop={sens['max_abs_drop_ndcg10']}) ===")
        for enc, block in sens["encoders_summary"].items():
            gs = block["global_selection"]
            print(
                f"  [{enc}] {block['locked_config']} ({gs['selection_rule']}, "
                f"max_drop={gs['chosen_stats']['max_abs_drop']:.4f}, "
                f"mean_rel_gain={gs['chosen_stats']['mean_rel_gain']:+.4f})"
            )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--sweeps",
        nargs="+",
        required=True,
        help="Fusion sweep JSON files (or glob patterns) covering 4 datasets x 3 encoders.",
    )
    p.add_argument(
        "--dataset-manifests",
        nargs="*",
        default=[],
        help="Optional `<dataset>=<silver_manifest.json>` pairs for low+medium cross-model slices.",
    )
    p.add_argument("--max-drop", type=float, default=0.005)
    p.add_argument(
        "--sensitivity-max-drops",
        nargs="*",
        type=float,
        default=[0.010],
        help="Optional additional max_abs_drop thresholds for sensitivity comparisons (pass empty to skip).",
    )
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--trec-repeats", type=int, default=1)
    p.add_argument("--trec-dataset", default="trec-covid")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--n-perm", type=int, default=10_000)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-json", required=True)
    args = p.parse_args(argv)

    expanded: list[str] = []
    for raw in args.sweeps:
        matches = sorted(glob.glob(raw))
        expanded.extend(matches if matches else [raw])

    summary = lock_and_summarize(
        sweep_paths=expanded,
        output_json=args.output_json,
        dataset_manifests=_parse_dataset_manifests(args.dataset_manifests),
        max_abs_drop=args.max_drop,
        sensitivity_max_drops=args.sensitivity_max_drops,
        cv_folds=args.cv_folds,
        trec_repeats=args.trec_repeats,
        trec_dataset=args.trec_dataset,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
        alpha=args.alpha,
        seed=args.seed,
    )
    _print_report(summary)
    print(f"\nSaved -> {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
