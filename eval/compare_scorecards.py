"""Compare BEIR harness scorecards using paired bootstrap CIs, paired permutation
tests, Benjamini-Hochberg FDR correction, slice CIs, and exact Wilson bounds.

Reuses `paired_delta_ci` from `eval/beir_harness.py` and strictly validates
dataset, ordered `qids`, and SHA-256 provenance before computing any paired delta.

Modes:
  1. Explicit pair(s):
       python eval/compare_scorecards.py \
         --pair path/to/a.json:hybrid_rrf:BAAI/bge-small-en-v1.5 \
                path/to/b.json:dense:Qwen/Qwen3-Embedding-0.6B \
         --output-json eval/results_curated_300/pair_comparison.json
  2. Summary matrix across multiple scorecards:
       python eval/compare_scorecards.py \
         --scorecards eval/results_curated_300/beir_*.json \
         --manifest data/beir/arxiv_silver_synth_curated/silver_manifest.json \
         --output-json eval/results_curated_300/comparison_curated_300.json
"""

import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np  # noqa: E402

from eval.beir_harness import paired_delta_ci, sha256_file  # noqa: E402

DEFAULT_METRICS = ("mrr@10", "ndcg@10", "success@1", "recall@100")
PROVENANCE_FIELDS = ("dataset", "corpus_sha256", "queries_sha256", "qrels_sha256")
HIGHLIGHTED_ARM_A = "hybrid_rrf:BAAI/bge-small-en-v1.5"
HIGHLIGHTED_ARM_B = "dense:Qwen/Qwen3-Embedding-0.6B"
WILSON_Z_95 = 1.959963984540054
SLICE_FIELDS = ("overlap_bucket", "style")
SIGNIFICANCE_NOTE = (
    "`significant_fdr` (paired sign-flip permutation p_perm with Benjamini-Hochberg "
    "FDR correction across the primary unique (pair, metric) family) is the "
    "authoritative significance flag. `includes_zero` is strictly descriptive of the "
    "paired bootstrap 95% CI."
)


def qids_sha256(qids: list[str]) -> str:
    h = hashlib.sha256()
    for qid in qids:
        h.update(str(qid).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def derived_seed(base_seed: int, *parts: str) -> int:
    """Deterministically derives a 64-bit RNG seed independent of pair ordering."""
    payload = "|".join([str(base_seed), *parts]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big")


def is_binary_array(arr: np.ndarray) -> bool:
    return bool(arr.size > 0 and np.all((arr == 0.0) | (arr == 1.0)))


def wilson_ci95(k: int, n: int, z: float = WILSON_Z_95) -> list[float]:
    """Exact two-sided 95% Wilson score interval for binomial proportion k / n."""
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def bootstrap_mean_ci95(
    arr: np.ndarray, *, n_boot: int, seed: int, chunk_size: int = 2048
) -> list[float]:
    n = int(arr.size)
    if n == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, chunk_size):
        step = min(chunk_size, n_boot - start)
        idx = rng.integers(0, n, size=(step, n))
        means[start : start + step] = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def compute_mean_ci(
    scores: list[float], *, n_boot: int = 10_000, seed: int = 42
) -> dict:
    """Uses exact Wilson 95% CI iff all scores are strictly in {0, 1}; else bootstrap."""
    arr = np.asarray(scores, dtype=np.float64)
    n = int(arr.size)
    mean_val = round(float(arr.mean()), 4) if n > 0 else 0.0
    if is_binary_array(arr):
        k = int(np.sum(arr == 1.0))
        return {
            "mean": mean_val,
            "ci95": wilson_ci95(k, n),
            "ci_method": "wilson",
            "is_binary": True,
            "n": n,
            "successes": k,
        }
    return {
        "mean": mean_val,
        "ci95": bootstrap_mean_ci95(arr, n_boot=n_boot, seed=seed),
        "ci_method": "bootstrap_pct",
        "is_binary": False,
        "n": n,
    }


def paired_permutation_test(
    scores_a: list[float],
    scores_b: list[float],
    *,
    n_perm: int = 10_000,
    seed: int = 42,
    exact_max_nonzero: int = 12,
    tol: float = 1e-12,
    chunk_size: int = 2048,
) -> dict:
    """Two-sided paired sign-flip permutation test on diff = scores_b - scores_a.

    Uses exact enumeration over all 2**n_nonzero sign flips when
    n_nonzero <= exact_max_nonzero (no +1 Monte Carlo adjustment), and
    Monte Carlo Phipson-Smyth `(exceed + 1) / (n_perm + 1)` otherwise.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(
            f"Paired permutation expects equal-length 1D arrays, got {a.shape} vs {b.shape}."
        )
    diff = b - a
    nz = diff[diff != 0.0]
    n_nonzero = int(nz.size)
    if n_nonzero == 0:
        return {
            "p_perm": 1.0,
            "perm_method": "exact",
            "n_nonzero": 0,
            "n_perm_used": 1,
            "exceed_count": 1,
        }

    obs_abs = abs(float(nz.sum()))
    thresh = obs_abs - tol

    if n_nonzero <= exact_max_nonzero:
        total = 1 << n_nonzero
        bit_shifts = np.arange(n_nonzero, dtype=np.int64)
        exceed = 0
        for start in range(0, total, chunk_size):
            end = min(total, start + chunk_size)
            masks = np.arange(start, end, dtype=np.int64)[:, None]
            signs = ((masks >> bit_shifts) & 1).astype(np.float64) * 2.0 - 1.0
            perm_sums = signs @ nz
            exceed += int(np.sum(np.abs(perm_sums) >= thresh))
        return {
            "p_perm": round(exceed / total, 8),
            "perm_method": "exact",
            "n_nonzero": n_nonzero,
            "n_perm_used": total,
            "exceed_count": exceed,
        }

    rng = np.random.default_rng(seed)
    exceed = 0
    for start in range(0, n_perm, chunk_size):
        step = min(chunk_size, n_perm - start)
        signs = rng.integers(0, 2, size=(step, n_nonzero), dtype=np.int8) * 2.0 - 1.0
        perm_sums = signs @ nz
        exceed += int(np.sum(np.abs(perm_sums) >= thresh))
    p_val = (exceed + 1) / (n_perm + 1)
    return {
        "p_perm": round(float(p_val), 8),
        "perm_method": "monte_carlo",
        "n_nonzero": n_nonzero,
        "n_perm_used": n_perm,
        "exceed_count": exceed,
    }


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    arr = np.asarray(p_values, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("BH-FDR received invalid p-value outside [0, 1].")
    order = np.argsort(arr, kind="mergesort")
    ranked = arr[order]
    q = np.empty(m, dtype=np.float64)
    q[-1] = min(1.0, float(ranked[-1]))
    for i in range(m - 2, -1, -1):
        rank = i + 1
        q[i] = min(q[i + 1], float(ranked[i]) * m / rank)
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return [round(float(x), 8) for x in out]


def apply_bh_fdr_to_pairs(
    pairs: list[dict],
    metrics: list[str],
    *,
    alpha: float,
    q_key: str = "q_bh",
    sig_key: str = "significant_fdr",
    update_significant: bool = True,
) -> int:
    """Applies BH-FDR once across unique `(pair, metric)` entries in `pairs`."""
    refs: list[dict] = []
    p_vals: list[float] = []
    for pair in pairs:
        for metric in metrics:
            m_info = pair["metrics"][metric]
            refs.append(m_info)
            p_vals.append(float(m_info["p_perm"]))
    q_vals = benjamini_hochberg(p_vals)
    for m_info, qv in zip(refs, q_vals):
        is_sig = bool(qv < alpha)
        m_info[q_key] = qv
        m_info[sig_key] = is_sig
        if update_significant:
            m_info["significant"] = is_sig
    return len(p_vals)


def parse_arm_spec(spec: str) -> tuple[str, str]:
    """Splits `<scorecard.json>:<arm_name>` while preserving colons inside arm names."""
    marker = ".json:"
    idx = spec.find(marker)
    if idx != -1:
        path = spec[: idx + 5]
        arm = spec[idx + 6 :]
    elif ":" in spec:
        path, arm = spec.split(":", 1)
    else:
        raise ValueError(
            f"Invalid arm spec {spec!r}; expected '<scorecard.json>:<arm_name>'."
        )
    if not path or not arm:
        raise ValueError(
            f"Invalid arm spec {spec!r}; both scorecard path and arm name are required."
        )
    return path, arm


def load_scorecard(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Scorecard JSON not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid scorecard JSON in {p}: expected object.")
    return data


def load_manifest_slices_strict(
    manifest_path: str | Path, qids: list[str]
) -> tuple[dict[str, dict[str, str]], str]:
    """Loads `overlap_bucket` and `style` from manifest, verifying every qid exists."""
    p = Path(manifest_path)
    if not p.exists():
        raise FileNotFoundError(f"Manifest JSON not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("queries"), dict):
        raise ValueError(f"Invalid manifest JSON at {p}: expected dict with 'queries'.")
    qmap = data["queries"]
    missing = [qid for qid in qids if qid not in qmap]
    if missing:
        raise ValueError(
            f"Manifest {p} is missing {len(missing)} scorecard qid(s): {missing[:10]}"
        )
    slice_meta: dict[str, dict[str, str]] = {}
    for qid in qids:
        entry = qmap[qid]
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest {p} entry for qid={qid!r} is not an object.")
        slice_meta[qid] = {
            "overlap_bucket": str(entry.get("overlap_bucket", "unknown")),
            "style": str(entry.get("style", "unknown")),
        }
    return slice_meta, sha256_file(p)


def cross_check_scorecard_slices(
    scorecard_slices: dict | None,
    per_q: dict,
    qids: list[str],
    slice_meta: dict[str, dict[str, str]],
    arm_name: str,
    source_path: str,
    *,
    tol: float = 1e-4,
) -> None:
    """Verifies recomputed slice means match scorecard `slices` within `tol`."""
    if not isinstance(scorecard_slices, dict):
        return
    for field in SLICE_FIELDS:
        saved_field = scorecard_slices.get(field)
        if not isinstance(saved_field, dict):
            continue
        grouped: dict[str, list[int]] = defaultdict(list)
        for i, qid in enumerate(qids):
            val = slice_meta[qid].get(field, "unknown")
            if val and val != "unknown":
                grouped[val].append(i)
        if set(saved_field.keys()) != set(grouped.keys()):
            raise ValueError(
                f"Slice key mismatch in {source_path} [{arm_name}] ({field}): "
                f"scorecard={sorted(saved_field.keys())} != manifest={sorted(grouped.keys())}"
            )
        for val, idxs in sorted(grouped.items()):
            saved = saved_field[val]
            if saved.get("n") != len(idxs):
                raise ValueError(
                    f"Slice count mismatch in {source_path} [{arm_name}] ({field}={val}): "
                    f"scorecard={saved.get('n')} != manifest={len(idxs)}"
                )
            for check_metric in ("mrr@10", "success@10"):
                if check_metric in saved and check_metric in per_q:
                    recomputed = float(np.mean([per_q[check_metric][i] for i in idxs]))
                    recorded = float(saved[check_metric])
                    if abs(recomputed - recorded) > tol:
                        raise ValueError(
                            f"Slice mean mismatch in {source_path} [{arm_name}] "
                            f"({field}={val}, {check_metric}): "
                            f"recomputed={recomputed:.6f} != scorecard={recorded:.6f}"
                        )


def compute_arm_slice_cis(
    per_q: dict,
    qids: list[str],
    slice_meta: dict[str, dict[str, str]],
    slice_metrics: list[str],
    *,
    arm_name: str,
    n_boot: int,
    seed: int,
) -> dict:
    out: dict[str, dict] = {}
    for field in SLICE_FIELDS:
        grouped: dict[str, list[int]] = defaultdict(list)
        for i, qid in enumerate(qids):
            val = slice_meta[qid].get(field, "unknown")
            if val and val != "unknown":
                grouped[val].append(i)
        if not grouped:
            continue
        out[field] = {}
        for val, idxs in sorted(grouped.items()):
            bucket_entry: dict = {"n": len(idxs), "metrics": {}}
            for metric in slice_metrics:
                if metric not in per_q:
                    continue
                vals = [float(per_q[metric][i]) for i in idxs]
                m_ci = compute_mean_ci(
                    vals,
                    n_boot=n_boot,
                    seed=derived_seed(seed, "arm_slice", arm_name, field, val, metric),
                )
                bucket_entry["metrics"][metric] = m_ci
            # Convenience top-level keys matching existing scorecard slice shape
            for compat_metric in ("mrr@10", "success@10"):
                if compat_metric in bucket_entry["metrics"]:
                    bucket_entry[compat_metric] = bucket_entry["metrics"][compat_metric]["mean"]
            out[field][val] = bucket_entry
    return out


def compute_exploratory_slice_comparisons(
    pair_specs: list[tuple[str, str, dict, str, dict, str]],
    qids: list[str],
    slice_meta: dict[str, dict[str, str]],
    metrics: list[str],
    *,
    n_boot: int,
    n_perm: int,
    exact_max_nonzero: int,
    alpha: float,
    seed: int,
) -> dict:
    """Computes paired slice deltas/CIs/permutations with a SEPARATE exploratory FDR family."""
    results: list[dict] = []
    for arm_a, arm_b, sc_a, src_a, sc_b, src_b in pair_specs:
        for field in SLICE_FIELDS:
            grouped: dict[str, list[int]] = defaultdict(list)
            for i, qid in enumerate(qids):
                val = slice_meta[qid].get(field, "unknown")
                if val and val != "unknown":
                    grouped[val].append(i)
            for val, idxs in sorted(grouped.items()):
                metric_results: dict = {}
                for metric in metrics:
                    full_a = extract_per_query(sc_a, arm_a, metric, src_a, len(qids))
                    full_b = extract_per_query(sc_b, arm_b, metric, src_b, len(qids))
                    sub_a = [full_a[i] for i in idxs]
                    sub_b = [full_b[i] for i in idxs]
                    boot_res = paired_delta_ci(
                        sub_a,
                        sub_b,
                        n_boot=n_boot,
                        seed=derived_seed(seed, "slice_boot", arm_a, arm_b, field, val, metric),
                    )
                    perm_res = paired_permutation_test(
                        sub_a,
                        sub_b,
                        n_perm=n_perm,
                        seed=derived_seed(seed, "slice_perm", arm_a, arm_b, field, val, metric),
                        exact_max_nonzero=exact_max_nonzero,
                    )
                    lo, hi = boot_res["ci95"]
                    includes_zero = bool(lo <= 0.0 <= hi)
                    metric_results[metric] = {
                        "mean_a": round(float(np.mean(sub_a)), 4),
                        "mean_b": round(float(np.mean(sub_b)), 4),
                        "delta": boot_res["delta"],
                        "ci95": boot_res["ci95"],
                        "ci_method": "bootstrap_pct",
                        "includes_zero": includes_zero,
                        **perm_res,
                    }
                results.append(
                    {
                        "label": f"{arm_b} - {arm_a}",
                        "arm_a": arm_a,
                        "arm_b": arm_b,
                        "slice_field": field,
                        "slice_value": val,
                        "n_queries": len(idxs),
                        "metrics": metric_results,
                    }
                )

    fam_size = apply_bh_fdr_to_pairs(
        results,
        metrics,
        alpha=alpha,
        q_key="q_bh_exploratory",
        sig_key="significant_fdr_exploratory",
        update_significant=False,
    )
    return {
        "fdr_family_note": (
            "Exploratory slice comparisons use their own separate Benjamini-Hochberg "
            "FDR family and are NOT pooled with the primary comparison family."
        ),
        "fdr_family_size": fam_size,
        "alpha": alpha,
        "comparisons": results,
    }


def _extract_qids(scorecard: dict, label: str) -> list[str]:
    qids = scorecard.get("qids")
    if not isinstance(qids, list) or not qids:
        raise ValueError(
            f"Scorecard {label} is missing required non-empty top-level 'qids' list."
        )
    if not all(isinstance(q, str) for q in qids):
        raise ValueError(f"Scorecard {label} 'qids' must be a list of strings.")
    if len(set(qids)) != len(qids):
        raise ValueError(f"Scorecard {label} 'qids' contains duplicate query IDs.")
    return qids


def validate_provenance(
    sc_a: dict,
    sc_b: dict,
    label_a: str,
    label_b: str,
    *,
    allow_mismatched_provenance: bool = False,
) -> list[str]:
    """Validates dataset, exact ordered qids, and SHA-256 provenance fields."""
    qids_a = _extract_qids(sc_a, label_a)
    qids_b = _extract_qids(sc_b, label_b)
    if qids_a != qids_b:
        if len(qids_a) != len(qids_b):
            raise ValueError(
                f"qids length mismatch between {label_a} ({len(qids_a)}) and "
                f"{label_b} ({len(qids_b)})."
            )
        for i, (qa, qb) in enumerate(zip(qids_a, qids_b)):
            if qa != qb:
                raise ValueError(
                    f"qids order mismatch between {label_a} and {label_b} at index {i}: "
                    f"{qa!r} != {qb!r}."
                )

    issues: list[str] = []
    for field in PROVENANCE_FIELDS:
        va = sc_a.get(field)
        vb = sc_b.get(field)
        if va is None or vb is None:
            issues.append(
                f"missing {field} ({label_a}={va!r}, {label_b}={vb!r})"
            )
        elif va != vb:
            issues.append(
                f"mismatched {field} ({label_a}={va!r} != {label_b}={vb!r})"
            )

    if issues:
        msg = (
            f"Provenance check failed between {label_a} and {label_b}: "
            + "; ".join(issues)
        )
        if allow_mismatched_provenance:
            print(f"[warn] {msg} (--allow-mismatched-provenance set)", file=sys.stderr)
            return issues
        raise ValueError(msg)
    return []


def extract_per_query(
    scorecard: dict,
    arm_name: str,
    metric: str,
    label: str,
    expected_len: int,
) -> list[float]:
    arms = scorecard.get("arms")
    if not isinstance(arms, dict) or arm_name not in arms:
        available = sorted(arms.keys()) if isinstance(arms, dict) else []
        raise ValueError(
            f"Arm {arm_name!r} not found in {label}. Available arms: {available}"
        )
    per_q = arms[arm_name].get("per_query")
    if not isinstance(per_q, dict) or metric not in per_q:
        available = sorted(per_q.keys()) if isinstance(per_q, dict) else []
        raise ValueError(
            f"Metric {metric!r} missing in {label} [{arm_name}] per_query. "
            f"Available metrics: {available}"
        )
    vals = per_q[metric]
    if not isinstance(vals, list) or len(vals) != expected_len:
        raise ValueError(
            f"Metric {metric!r} length mismatch in {label} [{arm_name}]: "
            f"got {len(vals) if isinstance(vals, list) else type(vals).__name__}, "
            f"expected {expected_len}."
        )
    out = []
    for i, v in enumerate(vals):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(
                f"Non-finite or invalid score in {label} [{arm_name}] {metric}[{i}]: {v!r}"
            )
        out.append(float(v))
    return out


def assert_identical_per_query(
    pq_existing: dict,
    pq_new: dict,
    arm_name: str,
    qids: list[str],
    existing_sources: list[str],
    new_source: str,
) -> None:
    if not isinstance(pq_existing, dict) or not isinstance(pq_new, dict):
        raise ValueError(
            f"Repeated arm {arm_name!r} is missing 'per_query' dict when comparing "
            f"{existing_sources[0]} vs {new_source}."
        )
    if set(pq_existing.keys()) != set(pq_new.keys()):
        raise ValueError(
            f"Repeated arm {arm_name!r} has mismatched per_query metric keys between "
            f"{existing_sources[0]} ({sorted(pq_existing.keys())}) and "
            f"{new_source} ({sorted(pq_new.keys())})."
        )
    for metric in sorted(pq_existing.keys()):
        vals_1 = pq_existing[metric]
        vals_2 = pq_new[metric]
        if len(vals_1) != len(vals_2) or len(vals_1) != len(qids):
            raise ValueError(
                f"Repeated arm {arm_name!r} metric {metric!r} length mismatch between "
                f"{existing_sources[0]} ({len(vals_1)}) and {new_source} ({len(vals_2)})."
            )
        for i, (v1, v2) in enumerate(zip(vals_1, vals_2)):
            if float(v1) != float(v2):
                raise ValueError(
                    f"Repeated arm {arm_name!r} differs in per_query[{metric!r}] at "
                    f"index {i} (qid={qids[i]!r}) between {existing_sources[0]} ({v1!r}) "
                    f"and {new_source} ({v2!r})."
                )


def aggregate_latency_runs(latency_runs: list[dict]) -> dict:
    if not latency_runs:
        return {}
    if len(latency_runs) == 1:
        single = latency_runs[0]
        out: dict = {}
        if "p50" in single and single["p50"] is not None:
            out["p50"] = round(float(single["p50"]), 2)
        if "p95" in single and single["p95"] is not None:
            out["p95"] = round(float(single["p95"]), 2)
        return out
    p50s = [float(r["p50"]) for r in latency_runs if r.get("p50") is not None]
    p95s = [float(r["p95"]) for r in latency_runs if r.get("p95") is not None]
    out = {"n_runs": len(latency_runs), "per_run": latency_runs}
    if p50s:
        out["p50"] = round(float(np.median(p50s)), 2)
        out["p50_mean"] = round(float(np.mean(p50s)), 2)
        out["p50_range"] = [round(float(min(p50s)), 2), round(float(max(p50s)), 2)]
    if p95s:
        out["p95"] = round(float(np.median(p95s)), 2)
        out["p95_mean"] = round(float(np.mean(p95s)), 2)
        out["p95_range"] = [round(float(min(p95s)), 2), round(float(max(p95s)), 2)]
    return out


def recompute_arm_metrics(
    per_q: dict,
    *,
    arm_name: str,
    n_boot: int,
    seed: int,
) -> dict:
    """Recomputes arm metrics with exact Wilson CI on strictly binary arrays and bootstrap otherwise."""
    out: dict[str, dict] = {}
    for metric, vals in per_q.items():
        clean = [float(v) for v in vals]
        out[metric] = compute_mean_ci(
            clean,
            n_boot=n_boot,
            seed=derived_seed(seed, "arm_metric", arm_name, metric),
        )
    return out


def compare_two_arms(
    sc_a: dict,
    arm_a: str,
    source_a: str,
    sc_b: dict,
    arm_b: str,
    source_b: str,
    metrics: list[str],
    *,
    n_boot: int = 10_000,
    n_perm: int = 10_000,
    exact_max_nonzero: int = 12,
    seed: int = 42,
    allow_mismatched_provenance: bool = False,
    highlighted: bool = False,
) -> dict:
    validate_provenance(
        sc_a,
        sc_b,
        source_a,
        source_b,
        allow_mismatched_provenance=allow_mismatched_provenance,
    )
    qids = sc_a["qids"]
    n_queries = len(qids)

    metric_results = {}
    for metric in metrics:
        scores_a = extract_per_query(sc_a, arm_a, metric, source_a, n_queries)
        scores_b = extract_per_query(sc_b, arm_b, metric, source_b, n_queries)
        boot_seed = derived_seed(seed, "pair_boot", arm_a, arm_b, metric)
        perm_seed = derived_seed(seed, "pair_perm", arm_a, arm_b, metric)
        res = paired_delta_ci(scores_a, scores_b, n_boot=n_boot, seed=boot_seed)
        perm = paired_permutation_test(
            scores_a,
            scores_b,
            n_perm=n_perm,
            seed=perm_seed,
            exact_max_nonzero=exact_max_nonzero,
        )
        lo, hi = res["ci95"]
        includes_zero = bool(lo <= 0.0 <= hi)
        metric_results[metric] = {
            "mean_a": round(float(np.mean(scores_a)), 4),
            "mean_b": round(float(np.mean(scores_b)), 4),
            "delta": res["delta"],
            "ci95": res["ci95"],
            "ci_method": "bootstrap_pct",
            "includes_zero": includes_zero,
            **perm,
        }

    return {
        "label": f"{arm_b} - {arm_a}",
        "arm_a": arm_a,
        "source_a": source_a,
        "arm_b": arm_b,
        "source_b": source_b,
        "n_queries": n_queries,
        "highlighted": highlighted,
        "metrics": metric_results,
    }


def collect_unique_arms(
    scorecards: list[tuple[str, dict]],
    *,
    n_boot: int,
    seed: int,
    slice_meta: dict[str, dict[str, str]] | None = None,
    slice_metrics: list[str] | None = None,
    allow_mismatched_provenance: bool = False,
) -> tuple[dict[str, dict], dict[str, tuple[str, dict]]]:
    """Validates provenance, deduplicates repeated arms, aggregates shared-arm latency,
    and recomputes metric/slice CIs with exact Wilson bounds for strictly binary arrays."""
    if not scorecards:
        raise ValueError("No scorecards provided.")
    ref_path, ref_sc = scorecards[0]
    ref_qids = _extract_qids(ref_sc, ref_path)
    for path, sc in scorecards[1:]:
        validate_provenance(
            ref_sc,
            sc,
            ref_path,
            path,
            allow_mismatched_provenance=allow_mismatched_provenance,
        )

    arm_meta: dict[str, dict] = {}
    arm_owner: dict[str, tuple[str, dict]] = {}
    latency_by_arm: dict[str, list[dict]] = defaultdict(list)

    for path, sc in scorecards:
        arms = sc.get("arms")
        if not isinstance(arms, dict):
            raise ValueError(f"Scorecard {path} is missing 'arms' dict.")
        for arm_name, entry in arms.items():
            lat = entry.get("latency_ms")
            if isinstance(lat, dict) and ("p50" in lat or "p95" in lat):
                latency_by_arm[arm_name].append(
                    {
                        "source": path,
                        "p50": lat.get("p50"),
                        "p95": lat.get("p95"),
                    }
                )
            if slice_meta is not None and isinstance(entry.get("per_query"), dict):
                cross_check_scorecard_slices(
                    entry.get("slices"),
                    entry["per_query"],
                    ref_qids,
                    slice_meta,
                    arm_name,
                    path,
                )

            if arm_name in arm_meta:
                owner_path, owner_sc = arm_owner[arm_name]
                assert_identical_per_query(
                    owner_sc["arms"][arm_name].get("per_query"),
                    entry.get("per_query"),
                    arm_name,
                    ref_qids,
                    arm_meta[arm_name]["source_files"],
                    path,
                )
                arm_meta[arm_name]["source_files"].append(path)
                continue

            arm_owner[arm_name] = (path, sc)
            per_q = entry.get("per_query")
            if isinstance(per_q, dict) and per_q:
                metrics_out = recompute_arm_metrics(
                    per_q, arm_name=arm_name, n_boot=n_boot, seed=seed
                )
            else:
                metrics_out = entry.get("metrics", {})

            summary_entry = {
                "source_files": [path],
                "metrics": metrics_out,
                "latency_ms": entry.get("latency_ms", {}),
            }
            for opt_key in (
                "index_sec",
                "index_size_mb",
                "bm25_rss_mb",
                "bm25_rss_delta_mb",
                "encode_sec",
                "vector_bytes_mb",
                "emb_cache_path",
                "embs_sha256",
                "model_revision",
                "model_config",
                "rerank_top_k",
                "rerank_only_latency_ms",
            ):
                if opt_key in entry:
                    summary_entry[opt_key] = entry[opt_key]

            if slice_meta is not None and isinstance(per_q, dict):
                summary_entry["slices"] = compute_arm_slice_cis(
                    per_q,
                    ref_qids,
                    slice_meta,
                    slice_metrics or list(DEFAULT_METRICS),
                    arm_name=arm_name,
                    n_boot=n_boot,
                    seed=seed,
                )
            elif "slices" in entry:
                summary_entry["slices"] = entry["slices"]

            hw = sc.get("hardware")
            if isinstance(hw, dict) and hw.get("device") is not None:
                summary_entry["device"] = hw.get("device")
            arm_meta[arm_name] = summary_entry

    for arm_name, summary_entry in arm_meta.items():
        if latency_by_arm.get(arm_name):
            summary_entry["latency_ms"] = aggregate_latency_runs(latency_by_arm[arm_name])

    return arm_meta, arm_owner


def build_matrix_pairs(arm_names: list[str]) -> list[tuple[str, str, bool]]:
    """Selects highlighted, cross-model, hybrid-vs-dense, and vs-BM25 pairs (a, b, highlighted)."""
    name_set = set(arm_names)
    pairs: list[tuple[str, str, bool]] = []
    seen: set[tuple[str, str]] = set()

    def add(a: str, b: str, highlighted: bool = False) -> None:
        if a in name_set and b in name_set and a != b and (a, b) not in seen:
            seen.add((a, b))
            pairs.append((a, b, highlighted))

    # 1. Highlighted comparison first
    add(HIGHLIGHTED_ARM_A, HIGHLIGHTED_ARM_B, highlighted=True)

    dense_arms = [a for a in arm_names if a.startswith("dense:")]
    hybrid_arms = [a for a in arm_names if a.startswith("hybrid_rrf:")]
    rerank_arms = [a for a in arm_names if a.startswith("hybrid+rerank:")]

    # 2. Cross-model dense and hybrid comparisons (all ordered pairs j > i)
    for group in (dense_arms, hybrid_arms):
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                add(group[i], group[j])

    # 3. Within-model hybrid minus dense
    for h_arm in hybrid_arms:
        model = h_arm.split(":", 1)[1]
        add(f"dense:{model}", h_arm)

    # 4. All dense and hybrid arms vs BM25
    if "arcvester_bm25" in name_set:
        for arm in dense_arms + hybrid_arms:
            add("arcvester_bm25", arm)

    # 5. Any reranker arms vs corresponding hybrid/dense arms
    for r_arm in rerank_arms:
        for arm in hybrid_arms + dense_arms:
            add(arm, r_arm)

    return pairs


def ordered_arm_names(arm_names: list[str]) -> list[str]:
    """Deterministic display order: bm25, then each model's dense/hybrid, then rerankers."""
    ordered: list[str] = []
    if "arcvester_bm25" in arm_names:
        ordered.append("arcvester_bm25")
    seen_models: list[str] = []
    for name in arm_names:
        if name.startswith("dense:") or name.startswith("hybrid_rrf:"):
            model = name.split(":", 1)[1]
            if model not in seen_models:
                seen_models.append(model)
    for model in seen_models:
        for prefix in ("dense:", "hybrid_rrf:"):
            cand = f"{prefix}{model}"
            if cand in arm_names:
                ordered.append(cand)
    for name in arm_names:
        if name not in ordered:
            ordered.append(name)
    return ordered


def normalize_metrics(raw_metrics: list[str]) -> list[str]:
    metrics: list[str] = []
    for item in raw_metrics:
        for part in item.split(","):
            m = part.strip()
            if m and m not in metrics:
                metrics.append(m)
    if not metrics:
        raise ValueError("At least one metric is required.")
    return metrics


def format_ci_line(metric: str, info: dict) -> str:
    lo, hi = info["ci95"]
    inc_zero = "includes 0" if info["includes_zero"] else "excludes 0"
    sig_tag = "SIG_FDR" if info["significant_fdr"] else "not_sig_fdr"
    pm = info.get("perm_method", "?")
    return (
        f"  {metric:<11} mean_a={info['mean_a']:.4f}  mean_b={info['mean_b']:.4f}  "
        f"delta={info['delta']:+.4f}  95% CI=[{lo:+.4f}, {hi:+.4f}] ({inc_zero})  "
        f"nz={info['n_nonzero']:<3} p={info['p_perm']:.6f} ({pm})  "
        f"q_bh={info['q_bh']:.6f} [{sig_tag}]"
    )


def print_arm_table(arm_meta: dict[str, dict], display_order: list[str]) -> None:
    print("\n=== Summary Matrix (Unique Arms) ===")
    print(
        f"{'Arm':<48} {'nDCG@10':>8} {'MRR@10':>8} {'S@1':>8} {'S@5':>8} "
        f"{'S@10':>8} {'R@10':>8} {'R@100':>8} {'p50 ms':>8} {'p95 ms':>8} {'dev':>5}"
    )
    for name in display_order:
        entry = arm_meta[name]
        m = entry["metrics"]
        lat = entry.get("latency_ms", {})
        print(
            f"{name:<48} "
            f"{m['ndcg@10']['mean']:>8.4f} "
            f"{m['mrr@10']['mean']:>8.4f} "
            f"{m['success@1']['mean']:>8.4f} "
            f"{m['success@5']['mean']:>8.4f} "
            f"{m['success@10']['mean']:>8.4f} "
            f"{m['recall@10']['mean']:>8.4f} "
            f"{m['recall@100']['mean']:>8.4f} "
            f"{lat.get('p50', 0.0):>8.2f} "
            f"{lat.get('p95', 0.0):>8.2f} "
            f"{str(entry.get('device', '-')):>5}"
        )
        if lat.get("n_runs", 1) > 1:
            print(
                f"  [latency n={lat['n_runs']}] p50 median={lat['p50']:.2f} "
                f"mean={lat['p50_mean']:.2f} range={lat['p50_range']} | "
                f"p95 median={lat['p95']:.2f} mean={lat['p95_mean']:.2f} "
                f"range={lat['p95_range']}"
            )
        r100 = m.get("recall@100", {})
        if r100.get("ci_method") == "wilson":
            print(
                f"  [R@100 wilson] {r100['mean']:.4f} 95% CI={r100['ci95']} "
                f"({r100.get('successes')}/{r100.get('n')} binary)"
            )
    deduped = {k: v["source_files"] for k, v in arm_meta.items() if len(v["source_files"]) > 1}
    for name, srcs in deduped.items():
        print(f"[dedup] Verified identical per_query scores for {name!r} across {len(srcs)} scorecards.")


def print_pairs(pairs: list[dict], metrics: list[str], *, fdr_family_size: int, alpha: float) -> None:
    highlighted = [p for p in pairs if p.get("highlighted")]
    others = [p for p in pairs if not p.get("highlighted")]
    print(f"\n[FDR] Benjamini-Hochberg across {fdr_family_size} unique primary (pair, metric) tests (alpha={alpha}).")

    for p in highlighted:
        print(f"\n=== HIGHLIGHTED: {p['arm_b']} MINUS {p['arm_a']} (n={p['n_queries']}) ===")
        for metric in metrics:
            print(format_ci_line(metric, p["metrics"][metric]))

    if others:
        print("\n=== Paired Comparisons (b - a) ===")
        for p in others:
            print(f"{p['arm_b']} - {p['arm_a']} (n={p['n_queries']}):")
            for metric in metrics:
                print(format_ci_line(metric, p["metrics"][metric]))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=(
            "Compare BEIR harness scorecards with paired bootstrap CIs, paired "
            "sign-flip permutation tests, BH-FDR correction, slice CIs, and exact Wilson bounds."
        )
    )
    p.add_argument(
        "--pair",
        action="append",
        nargs=2,
        metavar=("JSON_A:ARM_A", "JSON_B:ARM_B"),
        default=None,
        help="Explicit comparison computing b - a (repeatable).",
    )
    p.add_argument(
        "--scorecards",
        nargs="+",
        default=None,
        help="Scorecard JSONs for summary matrix and pairwise deltas.",
    )
    p.add_argument(
        "--manifest",
        default=None,
        help="Optional silver_manifest.json path for slice CIs and cross-checking scorecard slices.",
    )
    p.add_argument(
        "--metrics",
        nargs="+",
        default=list(DEFAULT_METRICS),
        help="Metrics to compare (default: mrr@10 ndcg@10 success@1 recall@100).",
    )
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--n-perm", type=int, default=10_000)
    p.add_argument("--exact-perm-max-nonzero", type=int, default=12)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--allow-mismatched-provenance",
        action="store_true",
        help="Bypass dataset and SHA-256 provenance mismatch errors (still enforces exact qids).",
    )
    p.add_argument(
        "--output-json",
        default=None,
        help="Optional path to write full JSON comparison report.",
    )
    args = p.parse_args(argv)

    if not args.pair and not args.scorecards:
        p.error("Specify at least one of --pair or --scorecards.")
    if args.n_boot < 1:
        p.error("--n-boot must be >= 1.")
    if args.n_perm < 1:
        p.error("--n-perm must be >= 1.")
    if args.exact_perm_max_nonzero < 0:
        p.error("--exact-perm-max-nonzero must be >= 0.")
    if not (0.0 < args.alpha < 1.0):
        p.error("--alpha must be strictly between 0 and 1.")

    metrics = normalize_metrics(args.metrics)
    loaded_cache: dict[str, dict] = {}

    def get_sc(path: str) -> dict:
        if path not in loaded_cache:
            loaded_cache[path] = load_scorecard(path)
        return loaded_cache[path]

    all_sources: list[str] = []
    arm_meta: dict[str, dict] = {}
    arm_owner: dict[str, tuple[str, dict]] = {}
    display_order: list[str] = []
    pair_results: list[dict] = []
    provenance: dict | None = None
    ref_qids: list[str] | None = None
    slice_meta: dict[str, dict[str, str]] | None = None
    manifest_sha: str | None = None
    slice_metrics = sorted(set(metrics) | {"mrr@10", "success@10"})
    exploratory_slice_specs: list[tuple[str, str, dict, str, dict, str]] = []

    if args.scorecards:
        sc_items = [(path, get_sc(path)) for path in args.scorecards]
        all_sources.extend(args.scorecards)
        ref_path, ref_sc = sc_items[0]
        ref_qids = _extract_qids(ref_sc, ref_path)
        if args.manifest:
            slice_meta, manifest_sha = load_manifest_slices_strict(args.manifest, ref_qids)
        arm_meta, arm_owner = collect_unique_arms(
            sc_items,
            n_boot=args.n_boot,
            seed=args.seed,
            slice_meta=slice_meta,
            slice_metrics=slice_metrics,
            allow_mismatched_provenance=args.allow_mismatched_provenance,
        )
        display_order = ordered_arm_names(list(arm_meta.keys()))
        provenance = {
            "dataset": ref_sc.get("dataset"),
            "num_docs": ref_sc.get("num_docs"),
            "num_queries": ref_sc.get("num_queries"),
            "n_queries": len(ref_qids),
            "corpus_sha256": ref_sc.get("corpus_sha256"),
            "queries_sha256": ref_sc.get("queries_sha256"),
            "qrels_sha256": ref_sc.get("qrels_sha256"),
            "qids_sha256": qids_sha256(ref_qids),
            "manifest_path": args.manifest,
            "manifest_sha256": manifest_sha,
            "n_boot": args.n_boot,
            "n_perm": args.n_perm,
            "exact_perm_max_nonzero": args.exact_perm_max_nonzero,
            "alpha": args.alpha,
        }
        for arm_a, arm_b, highlighted in build_matrix_pairs(display_order):
            src_a, sc_a = arm_owner[arm_a]
            src_b, sc_b = arm_owner[arm_b]
            pair_results.append(
                compare_two_arms(
                    sc_a,
                    arm_a,
                    src_a,
                    sc_b,
                    arm_b,
                    src_b,
                    metrics,
                    n_boot=args.n_boot,
                    n_perm=args.n_perm,
                    exact_max_nonzero=args.exact_perm_max_nonzero,
                    seed=args.seed,
                    allow_mismatched_provenance=args.allow_mismatched_provenance,
                    highlighted=highlighted,
                )
            )
            if highlighted:
                exploratory_slice_specs.append((arm_a, arm_b, sc_a, src_a, sc_b, src_b))

    if args.pair:
        for spec_a, spec_b in args.pair:
            path_a, arm_a = parse_arm_spec(spec_a)
            path_b, arm_b = parse_arm_spec(spec_b)
            if path_a not in all_sources:
                all_sources.append(path_a)
            if path_b not in all_sources:
                all_sources.append(path_b)
            sc_a = get_sc(path_a)
            sc_b = get_sc(path_b)
            is_hl = arm_a == HIGHLIGHTED_ARM_A and arm_b == HIGHLIGHTED_ARM_B
            res = compare_two_arms(
                sc_a,
                arm_a,
                path_a,
                sc_b,
                arm_b,
                path_b,
                metrics,
                n_boot=args.n_boot,
                n_perm=args.n_perm,
                exact_max_nonzero=args.exact_perm_max_nonzero,
                seed=args.seed,
                allow_mismatched_provenance=args.allow_mismatched_provenance,
                highlighted=is_hl,
            )
            pair_results.append(res)
            if ref_qids is None:
                ref_qids = _extract_qids(sc_a, path_a)
            if args.manifest and slice_meta is None:
                slice_meta, manifest_sha = load_manifest_slices_strict(args.manifest, ref_qids)
            if provenance is None:
                provenance = {
                    "dataset": sc_a.get("dataset"),
                    "num_docs": sc_a.get("num_docs"),
                    "num_queries": sc_a.get("num_queries"),
                    "n_queries": len(ref_qids),
                    "corpus_sha256": sc_a.get("corpus_sha256"),
                    "queries_sha256": sc_a.get("queries_sha256"),
                    "qrels_sha256": sc_a.get("qrels_sha256"),
                    "qids_sha256": qids_sha256(ref_qids),
                    "manifest_path": args.manifest,
                    "manifest_sha256": manifest_sha,
                    "n_boot": args.n_boot,
                    "n_perm": args.n_perm,
                    "exact_perm_max_nonzero": args.exact_perm_max_nonzero,
                    "alpha": args.alpha,
                }
            if is_hl or not args.scorecards:
                exploratory_slice_specs.append((arm_a, arm_b, sc_a, path_a, sc_b, path_b))

    # Apply BH-FDR ONCE over unique primary (pair, metric) tests BEFORE referencing highlighted_comparison.
    fdr_family_size = apply_bh_fdr_to_pairs(
        pair_results,
        metrics,
        alpha=args.alpha,
        q_key="q_bh",
        sig_key="significant_fdr",
        update_significant=True,
    )
    if provenance is not None:
        provenance["fdr_family_size"] = fdr_family_size
        provenance["fdr_method"] = "benjamini_hochberg"

    exploratory_slices = None
    if slice_meta is not None and ref_qids is not None and exploratory_slice_specs:
        exploratory_slices = compute_exploratory_slice_comparisons(
            exploratory_slice_specs,
            ref_qids,
            slice_meta,
            metrics,
            n_boot=args.n_boot,
            n_perm=args.n_perm,
            exact_max_nonzero=args.exact_perm_max_nonzero,
            alpha=args.alpha,
            seed=args.seed,
        )

    if arm_meta:
        print_arm_table(arm_meta, display_order)
    print_pairs(pair_results, metrics, fdr_family_size=fdr_family_size, alpha=args.alpha)

    highlighted_obj = next((p for p in pair_results if p.get("highlighted")), None)
    report = {
        "n_boot": args.n_boot,
        "n_perm": args.n_perm,
        "exact_perm_max_nonzero": args.exact_perm_max_nonzero,
        "alpha": args.alpha,
        "fdr_method": "benjamini_hochberg",
        "fdr_family_size": fdr_family_size,
        "significance_note": SIGNIFICANCE_NOTE,
        "seed": args.seed,
        "metrics": metrics,
        "allow_mismatched_provenance": args.allow_mismatched_provenance,
        "provenance": provenance,
        "sources": all_sources,
        "arms": {name: arm_meta[name] for name in display_order} if arm_meta else {},
        "highlighted_comparison": highlighted_obj,
        "pairs": pair_results,
        "exploratory_slice_comparisons": exploratory_slices,
    }

    if args.output_json:
        out_dir = os.path.dirname(os.path.abspath(args.output_json))
        os.makedirs(out_dir, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        print(f"\nSaved -> {args.output_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
