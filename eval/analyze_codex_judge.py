#!/usr/bin/env python3
"""Analyze blind Codex LLM judge outputs against private keys & human/Gemini labels.

Unblinds seed 1 and seed 2 judge runs via the private label->orig_label maps and
`pools_cheap_key.jsonl`, then compares against `human_review_50_merged_marked.jsonl`:
  - Target paper grade distribution & `target_is_best_match` rate
  - Competitors beating the target (by query, doc_id, and retrieving system)
  - Binary agreement & Cohen's kappa with human, Gemini, and merged labels
  - Inter-seed grade & best_labels stability across seeds 1 and 2
  - Rank-free pooled retrieval quality per system (`arcvester_bm25`, `bge_small_en_v1_5`, `minilm_l6_v2`)
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KEY_PATH = (
    REPO_ROOT / "data" / "beir" / "arxiv_silver_synth_audit" / "pools_cheap_key.jsonl"
)
DEFAULT_HUMAN_PATH = (
    REPO_ROOT / "data" / "beir" / "arxiv_silver_synth" / "human_review_50_merged_marked.jsonl"
)
DEFAULT_MANIFEST_PATH = (
    REPO_ROOT / "data" / "beir" / "arxiv_silver_synth" / "silver_manifest.json"
)
DEFAULT_JUDGE_DIR = REPO_ROOT / "data" / "judge_runs" / "pilot_50"


def load_dropped_qids_from_manifest(manifest_path: Path) -> set[str]:
    """Reads `audit_curation.dropped_qids` from a benchmark manifest if present."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return set()
    curation = data.get("audit_curation")
    if not isinstance(curation, dict):
        return set()
    dropped = curation.get("dropped_qids")
    if not isinstance(dropped, list):
        return set()
    out: set[str] = set()
    for item in dropped:
        if isinstance(item, dict) and item.get("qid") is not None:
            q = str(item["qid"]).strip()
            if q:
                out.add(q)
        elif isinstance(item, (str, int)):
            q = str(item).strip()
            if q:
                out.add(q)
    return out


def read_jsonl_by_qid(path: Path, allow_duplicates: bool = False) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line_no, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict) or "qid" not in obj or obj["qid"] is None:
            raise ValueError(f"Missing qid at {path}:{line_no}")
        qid = str(obj["qid"]).strip()
        if qid == "":
            raise ValueError(f"Empty qid at {path}:{line_no}")
        if qid in rows and not allow_duplicates:
            raise ValueError(
                f"Duplicate qid {qid!r} in {path}:{line_no} "
                "(pass --allow-duplicate-qids to keep last)"
            )
        rows[qid] = obj
    return rows


def cohen_kappa(labels_a: list, labels_b: list, categories: list | None = None) -> float | None:
    """Computes unweighted Cohen's kappa; returns None if undefined (n==0 or zero chance variance)."""
    n = len(labels_a)
    if n == 0 or n != len(labels_b):
        return None
    if categories is None:
        categories = sorted(set(labels_a) | set(labels_b))
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    p_o = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    p_e = sum((counts_a[c] / n) * (counts_b[c] / n) for c in categories)
    denom = 1.0 - p_e
    if abs(denom) < 1e-12:
        return None
    return round((p_o - p_e) / denom, 4)


def weighted_cohen_kappa(
    grades_a: list[int], grades_b: list[int], min_g: int = 0, max_g: int = 3
) -> float | None:
    """Computes quadratic-weighted Cohen's kappa over ordinal grades."""
    n = len(grades_a)
    if n == 0 or n != len(grades_b) or max_g <= min_g:
        return None
    k = max_g - min_g + 1
    obs = [[0] * k for _ in range(k)]
    hist_a = [0] * k
    hist_b = [0] * k
    for a, b in zip(grades_a, grades_b):
        if not (min_g <= a <= max_g and min_g <= b <= max_g):
            raise ValueError(f"Grade out of range [{min_g}, {max_g}]: {(a, b)}")
        ia, ib = a - min_g, b - min_g
        obs[ia][ib] += 1
        hist_a[ia] += 1
        hist_b[ib] += 1

    denom_span = float((k - 1) ** 2)
    num = 0.0
    den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / denom_span
            expected = (hist_a[i] * hist_b[j]) / n
            num += w * obs[i][j]
            den += w * expected
    if abs(den) < 1e-12:
        return None
    return round(1.0 - (num / den), 4)


def _rank_list(vals: list[float]) -> list[float]:
    n = len(vals)
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for m in range(i, j + 1):
            ranks[indexed[m][0]] = avg_rank
        i = j + 1
    return ranks


def pearson_r(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-12 or dy < 1e-12:
        return None
    return round(num / (dx * dy), 4)


def spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return pearson_r(_rank_list(xs), _rank_list(ys))


def binary_agreement(pred: list[bool], ref: list[bool]) -> dict:
    if len(pred) != len(ref):
        raise ValueError(
            f"binary_agreement length mismatch: len(pred)={len(pred)} != len(ref)={len(ref)}"
        )
    n = len(pred)
    if n == 0:
        return {
            "n": 0,
            "agreement": None,
            "cohen_kappa": None,
            "pred_pos_rate": None,
            "ref_pos_rate": None,
            "confusion": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
        }
    tp = sum(1 for p, r in zip(pred, ref) if p and r)
    fp = sum(1 for p, r in zip(pred, ref) if p and not r)
    fn = sum(1 for p, r in zip(pred, ref) if not p and r)
    tn = sum(1 for p, r in zip(pred, ref) if not p and not r)
    agree = round((tp + tn) / n, 4)
    return {
        "n": n,
        "agreement": agree,
        "cohen_kappa": cohen_kappa(pred, ref, [False, True]),
        "pred_pos_rate": round((tp + fp) / n, 4),
        "ref_pos_rate": round((tp + fn) / n, 4),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def unblind_seed(
    judge_rows: dict[str, dict],
    map_rows: dict[str, dict],
    key_rows: dict[str, dict],
) -> dict[str, dict]:
    """Maps relabeled seed outputs to canonical orig_label & doc_id per qid."""
    unblinded: dict[str, dict] = {}
    for qid, jrow in judge_rows.items():
        if qid not in map_rows:
            raise KeyError(f"Missing private label map for qid={qid}")
        if qid not in key_rows:
            raise KeyError(f"Missing pool key for qid={qid}")

        mrow = map_rows[qid]
        if jrow.get("seed") != mrow.get("seed"):
            raise ValueError(
                f"Seed mismatch for qid={qid}: judge seed={jrow.get('seed')!r} != map seed={mrow.get('seed')!r}"
            )

        new_to_orig = mrow["new_to_orig_label"]
        krow = key_rows[qid]
        label_to_doc = krow["label_to_doc_id"]
        label_to_sys = krow["label_to_systems"]
        target_orig = krow["target_label"]
        if target_orig not in label_to_doc:
            raise KeyError(f"Target label {target_orig!r} missing from pool key for qid={qid}")
        target_doc_id = label_to_doc[target_orig]

        if set(new_to_orig.values()) != set(label_to_doc.keys()):
            raise ValueError(
                f"Map/pool key label mismatch for qid={qid}: "
                f"{sorted(new_to_orig.values())} != {sorted(label_to_doc.keys())}"
            )

        graded_labels = [g["label"] for g in jrow["grades"]]
        if len(graded_labels) != len(set(graded_labels)) or set(graded_labels) != set(
            new_to_orig.keys()
        ):
            raise ValueError(
                f"Judge grades labels mismatch private map for qid={qid}"
            )

        doc_grades: dict[str, dict] = {}
        for g in jrow["grades"]:
            new_lbl = g["label"]
            orig_lbl = new_to_orig[new_lbl]
            doc_id = label_to_doc[orig_lbl]
            doc_grades[doc_id] = {
                "doc_id": doc_id,
                "orig_label": orig_lbl,
                "seed_label": new_lbl,
                "grade": g["grade"],
                "reason": g["reason"],
                "systems": label_to_sys.get(orig_lbl, []),
                "is_target": doc_id == target_doc_id,
            }

        if target_doc_id not in doc_grades:
            raise ValueError(f"Target doc {target_doc_id!r} missing from graded docs for qid={qid}")

        best_doc_ids = [
            label_to_doc[new_to_orig[new_lbl]] for new_lbl in jrow["best_labels"]
        ]
        target_grade = doc_grades[target_doc_id]["grade"]
        max_grade = max(d["grade"] for d in doc_grades.values())
        comp_grades = [
            d["grade"] for doc_id, d in doc_grades.items() if doc_id != target_doc_id
        ]
        max_comp_grade = max(comp_grades) if comp_grades else 0
        beaters = [
            d
            for doc_id, d in doc_grades.items()
            if doc_id != target_doc_id and d["grade"] > target_grade
        ]
        beaters.sort(key=lambda d: (-d["grade"], d["doc_id"]))

        unblinded[qid] = {
            "qid": qid,
            "seed": jrow.get("seed"),
            "target_doc_id": target_doc_id,
            "target_orig_label": target_orig,
            "target_retrieved_by": krow["target_retrieved_by"],
            "target_grade": target_grade,
            "max_grade": max_grade,
            "max_competitor_grade": max_comp_grade,
            "target_in_best_labels": target_doc_id in best_doc_ids,
            "target_tied_top_grade": (max_grade > 0 and target_grade == max_grade),
            "target_strict_winner": target_grade > max_comp_grade,
            "best_doc_ids": best_doc_ids,
            "beaters": beaters,
            "doc_grades": doc_grades,
            "meta": {
                "seed": jrow.get("seed"),
                "dry_run": jrow.get("dry_run", False),
                "codex_version": jrow.get("codex_version"),
                "requested_model": jrow.get("requested_model"),
                "reported_model": jrow.get("reported_model"),
                "reasoning_effort": jrow.get("reasoning_effort"),
                "prompt_sha256": jrow.get("prompt_sha256"),
                "pool_sha256": jrow.get("pool_sha256"),
                "attempts": jrow.get("attempts"),
                "elapsed_sec": jrow.get("elapsed_sec"),
            },
        }
    return unblinded


def collect_run_metadata(
    u1: dict[str, dict], u2: dict[str, dict], allow_mixed_meta: bool
) -> dict:
    """Aggregates metadata across all rows of both seeds and enforces run consistency."""
    all_rows = list(u1.values()) + list(u2.values())
    s1_seeds = {r["seed"] for r in u1.values()}
    s2_seeds = {r["seed"] for r in u2.values()}
    if len(s1_seeds) > 1:
        raise ValueError(
            f"Seed 1 output contains mixed seed values: {sorted(s1_seeds)}"
        )
    if len(s2_seeds) > 1:
        raise ValueError(
            f"Seed 2 output contains mixed seed values: {sorted(s2_seeds)}"
        )
    overlap_seeds = s1_seeds & s2_seeds
    if overlap_seeds:
        raise ValueError(
            f"Seed 1 and Seed 2 outputs share overlapping seed value(s): {sorted(overlap_seeds)}"
        )

    def _uniq(field: str, rows: list[dict]) -> list:
        vals = []
        for r in rows:
            v = r["meta"].get(field)
            if v not in vals:
                vals.append(v)
        return vals

    consistent_fields = (
        "codex_version",
        "requested_model",
        "reported_model",
        "reasoning_effort",
        "prompt_sha256",
        "pool_sha256",
        "dry_run",
    )
    inconsistencies = {}
    for field in consistent_fields:
        vals = _uniq(field, all_rows)
        if len(vals) > 1:
            inconsistencies[field] = vals

    if inconsistencies and not allow_mixed_meta:
        raise ValueError(
            f"Mixed metadata across judged rows/seeds: {inconsistencies}. "
            "Pass --allow-mixed-meta to analyze anyway."
        )

    return {
        "seed1_values": sorted(x for x in s1_seeds if x is not None),
        "seed2_values": sorted(x for x in s2_seeds if x is not None),
        "codex_versions": _uniq("codex_version", all_rows),
        "requested_models": _uniq("requested_model", all_rows),
        "reported_models": _uniq("reported_model", all_rows),
        "reasoning_efforts": _uniq("reasoning_effort", all_rows),
        "prompt_sha256s": _uniq("prompt_sha256", all_rows),
        "pool_sha256s": _uniq("pool_sha256", all_rows),
        "dry_run_flags": _uniq("dry_run", all_rows),
        "inconsistencies": inconsistencies,
    }


def summarize_seed_targets(unblinded: dict[str, dict], human_rows: dict[str, dict]) -> dict:
    qids = sorted(unblinded.keys())
    n = len(qids)
    if n == 0:
        return {
            "n": 0,
            "target_grade_distribution": {str(g): 0 for g in range(4)},
            "mean_target_grade": None,
            "target_in_best_labels_rate": None,
            "target_tied_top_grade_rate": None,
            "target_strict_winner_rate": None,
            "target_grade_ge2_rate": None,
            "target_grade_eq3_rate": None,
            "beaten_by_competitor_count": 0,
            "by_style": {},
        }

    grade_dist = Counter(unblinded[q]["target_grade"] for q in qids)
    in_best = sum(1 for q in qids if unblinded[q]["target_in_best_labels"])
    tied_top = sum(1 for q in qids if unblinded[q]["target_tied_top_grade"])
    strict_win = sum(1 for q in qids if unblinded[q]["target_strict_winner"])
    ge2 = sum(1 for q in qids if unblinded[q]["target_grade"] >= 2)
    eq3 = sum(1 for q in qids if unblinded[q]["target_grade"] == 3)
    beaten = sum(1 for q in qids if unblinded[q]["beaters"])

    by_style: dict[str, dict] = {}
    style_groups: dict[str, list[str]] = defaultdict(list)
    for q in qids:
        style = human_rows.get(q, {}).get("style", "unknown")
        style_groups[style].append(q)
    for style, sqids in sorted(style_groups.items()):
        sn = len(sqids)
        by_style[style] = {
            "n": sn,
            "mean_target_grade": round(
                sum(unblinded[q]["target_grade"] for q in sqids) / sn, 4
            ),
            "target_in_best_rate": round(
                sum(1 for q in sqids if unblinded[q]["target_in_best_labels"]) / sn, 4
            ),
            "target_ge2_rate": round(
                sum(1 for q in sqids if unblinded[q]["target_grade"] >= 2) / sn, 4
            ),
            "beaten_rate": round(
                sum(1 for q in sqids if unblinded[q]["beaters"]) / sn, 4
            ),
        }

    return {
        "n": n,
        "target_grade_distribution": {str(g): grade_dist.get(g, 0) for g in range(4)},
        "mean_target_grade": round(
            sum(unblinded[q]["target_grade"] for q in qids) / n, 4
        ),
        "target_in_best_labels_rate": round(in_best / n, 4),
        "target_tied_top_grade_rate": round(tied_top / n, 4),
        "target_strict_winner_rate": round(strict_win / n, 4),
        "target_grade_ge2_rate": round(ge2 / n, 4),
        "target_grade_eq3_rate": round(eq3 / n, 4),
        "beaten_by_competitor_count": beaten,
        "by_style": by_style,
    }


def analyze_competitors(
    u1: dict[str, dict], u2: dict[str, dict], human_rows: dict[str, dict]
) -> dict:
    """Identifies queries and retrieving systems where competitors outscored the target."""
    shared_qids = sorted(set(u1.keys()) & set(u2.keys()))
    both_beaten_cases = []
    either_beaten_cases = []
    sys_beater_counts_s1: Counter[str] = Counter()
    sys_beater_counts_s2: Counter[str] = Counter()

    for qid in shared_qids:
        b1 = u1[qid]["beaters"]
        b2 = u2[qid]["beaters"]
        for d in b1:
            sys_beater_counts_s1.update(d["systems"])
        for d in b2:
            sys_beater_counts_s2.update(d["systems"])

        if b1 or b2:
            h = human_rows.get(qid, {})
            d1_by_doc = {d["doc_id"]: d for d in b1}
            d2_by_doc = {d["doc_id"]: d for d in b2}
            common_docs = sorted(set(d1_by_doc) & set(d2_by_doc))
            entry = {
                "qid": qid,
                "style": h.get("style"),
                "query": h.get("query"),
                "target_doc_id": u1[qid]["target_doc_id"],
                "target_grade_seed1": u1[qid]["target_grade"],
                "target_grade_seed2": u2[qid]["target_grade"],
                "human_target_is_best_match": h.get("target_is_best_match"),
                "human_best_match": h.get("human_best_match"),
                "gemini_best_match": h.get("gemini_best_match"),
                "beaters_seed1": [
                    {
                        "doc_id": d["doc_id"],
                        "grade": d["grade"],
                        "systems": d["systems"],
                        "reason": d["reason"],
                    }
                    for d in b1
                ],
                "beaters_seed2": [
                    {
                        "doc_id": d["doc_id"],
                        "grade": d["grade"],
                        "systems": d["systems"],
                        "reason": d["reason"],
                    }
                    for d in b2
                ],
                "consistent_beater_doc_ids": common_docs,
            }
            either_beaten_cases.append(entry)
            if b1 and b2:
                both_beaten_cases.append(entry)

    return {
        "beaten_in_either_seed_count": len(either_beaten_cases),
        "beaten_in_both_seeds_count": len(both_beaten_cases),
        "beater_system_occurrences_seed1": dict(sys_beater_counts_s1),
        "beater_system_occurrences_seed2": dict(sys_beater_counts_s2),
        "both_seeds_cases": both_beaten_cases,
        "either_seed_cases": either_beaten_cases,
    }


def analyze_seed_stability(u1: dict[str, dict], u2: dict[str, dict]) -> dict:
    shared_qids = sorted(set(u1.keys()) & set(u2.keys()))
    cand_g1: list[int] = []
    cand_g2: list[int] = []
    confusion = [[0] * 4 for _ in range(4)]

    tgt_g1: list[int] = []
    tgt_g2: list[int] = []
    tgt_best1: list[bool] = []
    tgt_best2: list[bool] = []
    best_set_exact = 0
    best_jaccards = []

    for qid in shared_qids:
        dg1 = u1[qid]["doc_grades"]
        dg2 = u2[qid]["doc_grades"]
        for doc_id in sorted(set(dg1) & set(dg2)):
            g1 = dg1[doc_id]["grade"]
            g2 = dg2[doc_id]["grade"]
            if (
                not isinstance(g1, int)
                or isinstance(g1, bool)
                or not (0 <= g1 <= 3)
                or not isinstance(g2, int)
                or isinstance(g2, bool)
                or not (0 <= g2 <= 3)
            ):
                raise ValueError(
                    f"Invalid grade for qid={qid!r}, doc_id={doc_id!r}: "
                    f"seed1={g1!r}, seed2={g2!r} (expected int in 0..3)"
                )
            cand_g1.append(g1)
            cand_g2.append(g2)
            confusion[g1][g2] += 1

        tgt_g1.append(u1[qid]["target_grade"])
        tgt_g2.append(u2[qid]["target_grade"])
        tgt_best1.append(u1[qid]["target_in_best_labels"])
        tgt_best2.append(u2[qid]["target_in_best_labels"])

        s1 = set(u1[qid]["best_doc_ids"])
        s2 = set(u2[qid]["best_doc_ids"])
        if s1 == s2:
            best_set_exact += 1
        best_jaccards.append(len(s1 & s2) / len(s1 | s2) if (s1 | s2) else 1.0)

    nc = len(cand_g1)
    nq = len(shared_qids)
    return {
        "num_queries": nq,
        "num_candidate_pairs": nc,
        "candidate_exact_agreement": round(
            sum(1 for a, b in zip(cand_g1, cand_g2) if a == b) / nc, 4
        )
        if nc
        else None,
        "candidate_within_1_agreement": round(
            sum(1 for a, b in zip(cand_g1, cand_g2) if abs(a - b) <= 1) / nc, 4
        )
        if nc
        else None,
        "candidate_cohen_kappa": cohen_kappa(cand_g1, cand_g2, [0, 1, 2, 3]),
        "candidate_weighted_kappa": weighted_cohen_kappa(cand_g1, cand_g2, 0, 3),
        "candidate_pearson_r": pearson_r([float(x) for x in cand_g1], [float(y) for y in cand_g2]),
        "candidate_spearman_rho": spearman_rho(
            [float(x) for x in cand_g1], [float(y) for y in cand_g2]
        ),
        "candidate_confusion_matrix_0_to_3": confusion,
        "target_grade_exact_agreement": round(
            sum(1 for a, b in zip(tgt_g1, tgt_g2) if a == b) / nq, 4
        )
        if nq
        else None,
        "target_grade_weighted_kappa": weighted_cohen_kappa(tgt_g1, tgt_g2, 0, 3),
        "target_in_best_labels_agreement": binary_agreement(tgt_best1, tgt_best2),
        "best_doc_ids_exact_set_match": round(best_set_exact / nq, 4) if nq else None,
        "best_doc_ids_mean_jaccard": round(sum(best_jaccards) / nq, 4) if nq else None,
    }


def analyze_human_agreement(
    u1: dict[str, dict], u2: dict[str, dict], human_rows: dict[str, dict]
) -> dict:
    shared_qids = sorted(set(u1.keys()) & set(u2.keys()) & set(human_rows.keys()))
    codex_defs = {
        "seed1_target_in_best_labels": lambda q: u1[q]["target_in_best_labels"],
        "seed2_target_in_best_labels": lambda q: u2[q]["target_in_best_labels"],
        "both_seeds_target_in_best_labels": lambda q: (
            u1[q]["target_in_best_labels"] and u2[q]["target_in_best_labels"]
        ),
        "either_seed_target_in_best_labels": lambda q: (
            u1[q]["target_in_best_labels"] or u2[q]["target_in_best_labels"]
        ),
        "both_seeds_target_tied_top": lambda q: (
            u1[q]["target_tied_top_grade"] and u2[q]["target_tied_top_grade"]
        ),
        "mean_target_grade_ge2": lambda q: (
            (u1[q]["target_grade"] + u2[q]["target_grade"]) / 2.0 >= 2.0
        ),
    }

    ref_subsets = {
        "merged_target_is_best_match": [
            (q, bool(human_rows[q]["target_is_best_match"]))
            for q in shared_qids
            if human_rows[q].get("target_is_best_match") is not None
        ],
        "gemini_best_match": [
            (q, bool(human_rows[q]["gemini_best_match"]))
            for q in shared_qids
            if human_rows[q].get("gemini_best_match") is not None
        ],
        "human_best_match": [
            (q, bool(human_rows[q]["human_best_match"]))
            for q in shared_qids
            if human_rows[q].get("human_best_match") is not None
        ],
        "gemini_human_agree_subset": [
            (q, bool(human_rows[q]["target_is_best_match"]))
            for q in shared_qids
            if human_rows[q].get("label_source") == "gemini+human_agree"
            and human_rows[q].get("target_is_best_match") is not None
        ],
    }

    results: dict[str, dict] = {}
    for ref_name, pairs in ref_subsets.items():
        q_list = [q for q, _ in pairs]
        ref_vals = [val for _, val in pairs]
        results[ref_name] = {}
        for pred_name, pred_fn in codex_defs.items():
            pred_vals = [pred_fn(q) for q in q_list]
            results[ref_name][pred_name] = binary_agreement(pred_vals, ref_vals)

    disagreements = []
    for q in shared_qids:
        h = human_rows[q]
        if h.get("target_is_best_match") is None:
            continue
        ref_val = bool(h["target_is_best_match"])
        codex_both_best = u1[q]["target_in_best_labels"] and u2[q]["target_in_best_labels"]
        codex_either_best = u1[q]["target_in_best_labels"] or u2[q]["target_in_best_labels"]
        if codex_both_best != ref_val or codex_either_best != ref_val:
            disagreements.append(
                {
                    "qid": q,
                    "style": h.get("style"),
                    "query": h.get("query"),
                    "merged_target_is_best_match": h.get("target_is_best_match"),
                    "human_best_match": h.get("human_best_match"),
                    "gemini_best_match": h.get("gemini_best_match"),
                    "label_source": h.get("label_source"),
                    "target_grade_seed1": u1[q]["target_grade"],
                    "target_grade_seed2": u2[q]["target_grade"],
                    "target_in_best_seed1": u1[q]["target_in_best_labels"],
                    "target_in_best_seed2": u2[q]["target_in_best_labels"],
                    "beaters_seed1": [b["doc_id"] for b in u1[q]["beaters"]],
                    "beaters_seed2": [b["doc_id"] for b in u2[q]["beaters"]],
                }
            )

    return {"comparisons": results, "disagreements": disagreements}


def analyze_pooled_systems(
    u1: dict[str, dict], u2: dict[str, dict], key_rows: dict[str, dict]
) -> dict:
    """Computes rank-free top-10 set metrics per retriever using mean seed1/seed2 grades."""
    shared_qids = sorted(set(u1.keys()) & set(u2.keys()))
    systems = sorted(
        {
            sys_name
            for q in shared_qids
            for sys_list in key_rows[q]["label_to_systems"].values()
            for sys_name in sys_list
        }
    )

    out: dict[str, dict] = {}
    for sys_name in systems:
        hit_ge2 = 0
        hit_ge25 = 0
        p10_ge2 = []
        p10_ge25 = []
        mean_max_grade = []
        target_recalls = 0

        for q in shared_qids:
            if sys_name in key_rows[q]["target_retrieved_by"]:
                target_recalls += 1
            dg1 = u1[q]["doc_grades"]
            dg2 = u2[q]["doc_grades"]
            sys_grades = [
                (dg1[doc_id]["grade"] + dg2[doc_id]["grade"]) / 2.0
                for doc_id in dg1
                if sys_name in dg1[doc_id]["systems"] and doc_id in dg2
            ]
            if not sys_grades:
                p10_ge2.append(0.0)
                p10_ge25.append(0.0)
                mean_max_grade.append(0.0)
                continue
            if any(g >= 2.0 for g in sys_grades):
                hit_ge2 += 1
            if any(g >= 2.5 for g in sys_grades):
                hit_ge25 += 1
            p10_ge2.append(sum(1 for g in sys_grades if g >= 2.0) / len(sys_grades))
            p10_ge25.append(sum(1 for g in sys_grades if g >= 2.5) / len(sys_grades))
            mean_max_grade.append(max(sys_grades))

        nq = len(shared_qids)
        out[sys_name] = {
            "n": nq,
            "target_recall_at_10": round(target_recalls / nq, 4) if nq else None,
            "pooled_hit_at_10_ge2": round(hit_ge2 / nq, 4) if nq else None,
            "pooled_hit_at_10_ge2_5": round(hit_ge25 / nq, 4) if nq else None,
            "pooled_precision_at_10_ge2": round(sum(p10_ge2) / nq, 4) if nq else None,
            "pooled_precision_at_10_ge2_5": round(sum(p10_ge25) / nq, 4) if nq else None,
            "mean_max_grade_at_10": round(sum(mean_max_grade) / nq, 4) if nq else None,
        }
    return out


def _fmt_num(val: float | None, fmt: str = ".4f") -> str:
    if val is None:
        return "n/a"
    return format(val, fmt)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge-dir", type=Path, default=DEFAULT_JUDGE_DIR)
    parser.add_argument(
        "--model-tag",
        default="codex-default",
        help="Filename prefix `<model_tag>_seed1.jsonl` (matches safe_model_slug).",
    )
    parser.add_argument("--seed1", type=Path, default=None)
    parser.add_argument("--seed2", type=Path, default=None)
    parser.add_argument("--seed1-map", type=Path, default=None)
    parser.add_argument("--seed2-map", type=Path, default=None)
    parser.add_argument("--key-path", type=Path, default=DEFAULT_KEY_PATH)
    parser.add_argument("--human-path", type=Path, default=DEFAULT_HUMAN_PATH)
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument(
        "--exclude-qid",
        action="append",
        default=[],
        help="Additional qid to exclude before unblinding and scoring (repeatable).",
    )
    parser.add_argument(
        "--include-dropped",
        action="store_true",
        help="Keep qids listed in manifest audit_curation.dropped_qids instead of filtering them out.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--allow-duplicate-qids", action="store_true")
    parser.add_argument("--allow-mixed-meta", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    jdir = args.judge_dir.resolve()
    seed1_path = (args.seed1 or (jdir / f"{args.model_tag}_seed1.jsonl")).resolve()
    seed2_path = (args.seed2 or (jdir / f"{args.model_tag}_seed2.jsonl")).resolve()
    map1_path = (
        args.seed1_map or (jdir / "private" / f"{args.model_tag}_seed1_map.jsonl")
    ).resolve()
    map2_path = (
        args.seed2_map or (jdir / "private" / f"{args.model_tag}_seed2_map.jsonl")
    ).resolve()
    key_path = args.key_path.resolve()
    human_path = args.human_path.resolve()
    manifest_path = (
        args.manifest_path.resolve()
        if args.manifest_path is not None
        else DEFAULT_MANIFEST_PATH
    )
    if args.manifest_path is not None and not manifest_path.exists():
        raise FileNotFoundError(f"Required manifest not found: {manifest_path}")
    out_json = (args.output_json or (jdir / f"{args.model_tag}_analysis.json")).resolve()

    for p in (seed1_path, seed2_path, map1_path, map2_path, key_path, human_path):
        if not p.exists():
            raise FileNotFoundError(f"Required file not found: {p}")

    j1 = read_jsonl_by_qid(seed1_path, allow_duplicates=args.allow_duplicate_qids)
    j2 = read_jsonl_by_qid(seed2_path, allow_duplicates=args.allow_duplicate_qids)
    m1 = read_jsonl_by_qid(map1_path, allow_duplicates=args.allow_duplicate_qids)
    m2 = read_jsonl_by_qid(map2_path, allow_duplicates=args.allow_duplicate_qids)
    keys = read_jsonl_by_qid(key_path)
    human = read_jsonl_by_qid(human_path)

    exclude_qids: set[str] = {
        str(q).strip() for q in args.exclude_qid if str(q).strip()
    }
    if not args.include_dropped and manifest_path.exists():
        exclude_qids |= load_dropped_qids_from_manifest(manifest_path)

    excluded_present = sorted(
        exclude_qids
        & (set(j1) | set(j2) | set(m1) | set(m2) | set(keys) | set(human))
    )
    if exclude_qids:
        j1 = {q: r for q, r in j1.items() if q not in exclude_qids}
        j2 = {q: r for q, r in j2.items() if q not in exclude_qids}
        m1 = {q: r for q, r in m1.items() if q not in exclude_qids}
        m2 = {q: r for q, r in m2.items() if q not in exclude_qids}
        keys = {q: r for q, r in keys.items() if q not in exclude_qids}
        human = {q: r for q, r in human.items() if q not in exclude_qids}

    u1 = unblind_seed(j1, m1, keys)
    u2 = unblind_seed(j2, m2, keys)
    run_meta = collect_run_metadata(u1, u2, allow_mixed_meta=args.allow_mixed_meta)
    run_meta["excluded_qids"] = excluded_present

    s1_summary = summarize_seed_targets(u1, human)
    s2_summary = summarize_seed_targets(u2, human)
    comp_summary = analyze_competitors(u1, u2, human)
    stability = analyze_seed_stability(u1, u2)
    agreement = analyze_human_agreement(u1, u2, human)
    pooled_sys = analyze_pooled_systems(u1, u2, keys)

    report = {
        "model_tag": args.model_tag,
        "meta": run_meta,
        "seed1_summary": s1_summary,
        "seed2_summary": s2_summary,
        "competitors_beating_target": comp_summary,
        "seed_stability": stability,
        "human_gemini_agreement": agreement,
        "pooled_system_metrics": pooled_sys,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\n=== Codex Blind Judge Analysis ({args.model_tag} | "
        f"versions={run_meta['codex_versions']} | req_models={run_meta['requested_models']} | "
        f"reasoning={run_meta['reasoning_efforts']}) ==="
    )
    if excluded_present:
        print(
            f"Excluded dropped query ID(s) ({len(excluded_present)}): {excluded_present}"
        )
    for label, s in [("Seed 1", s1_summary), ("Seed 2", s2_summary)]:
        print(
            f"{label}: n={s['n']} | target_in_best={_fmt_num(s['target_in_best_labels_rate'])} | "
            f"tied_top={_fmt_num(s['target_tied_top_grade_rate'])} | "
            f"grade>=2={_fmt_num(s['target_grade_ge2_rate'])} | "
            f"mean_grade={_fmt_num(s['mean_target_grade'], '.3f')} | "
            f"beaten={s['beaten_by_competitor_count']}/{s['n']} | dist={s['target_grade_distribution']}"
        )

    print(
        f"\nCompetitors beating target: either_seed={comp_summary['beaten_in_either_seed_count']}, "
        f"both_seeds={comp_summary['beaten_in_both_seeds_count']}"
    )
    print(
        f"  Beater systems (seed1 / seed2): "
        f"{comp_summary['beater_system_occurrences_seed1']} / "
        f"{comp_summary['beater_system_occurrences_seed2']}"
    )

    print(
        f"\nInter-seed stability (n_cands={stability['num_candidate_pairs']}): "
        f"exact={_fmt_num(stability['candidate_exact_agreement'])}, "
        f"within1={_fmt_num(stability['candidate_within_1_agreement'])}, "
        f"kappa={_fmt_num(stability['candidate_cohen_kappa'])}, "
        f"kappa_w={_fmt_num(stability['candidate_weighted_kappa'])}, "
        f"spearman={_fmt_num(stability['candidate_spearman_rho'])}"
    )
    in_best_agree = stability["target_in_best_labels_agreement"]
    print(
        f"  Target stability: grade_exact={_fmt_num(stability['target_grade_exact_agreement'])}, "
        f"target_kappa_w={_fmt_num(stability['target_grade_weighted_kappa'])}, "
        f"in_best_agree={_fmt_num(in_best_agree['agreement'])} "
        f"(kappa={_fmt_num(in_best_agree['cohen_kappa'])}), "
        f"best_set_jaccard={_fmt_num(stability['best_doc_ids_mean_jaccard'])}"
    )

    print("\nAgreement vs. Human / Gemini (Codex = both_seeds_target_in_best_labels):")
    for ref_name in (
        "merged_target_is_best_match",
        "gemini_best_match",
        "human_best_match",
        "gemini_human_agree_subset",
    ):
        stats = agreement["comparisons"][ref_name]["both_seeds_target_in_best_labels"]
        print(
            f"  {ref_name:<28}: n={stats['n']:>2} | agree={_fmt_num(stats['agreement'])} | "
            f"kappa={_fmt_num(stats['cohen_kappa'])} | conf={stats['confusion']}"
        )

    print("\nPooled System Set Metrics (top-10, mean of seed1 & seed2):")
    for sys_name, sm in pooled_sys.items():
        print(
            f"  {sys_name:<20}: target_R@10={_fmt_num(sm['target_recall_at_10'])} | "
            f"Hit@10(>=2)={_fmt_num(sm['pooled_hit_at_10_ge2'])} | "
            f"P@10(>=2)={_fmt_num(sm['pooled_precision_at_10_ge2'])} | "
            f"MaxGrade={_fmt_num(sm['mean_max_grade_at_10'], '.3f')}"
        )
    print(f"\nSaved full analysis -> {out_json}")


if __name__ == "__main__":
    main()
