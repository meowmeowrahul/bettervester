#!/usr/bin/env python3
"""Uniform objective-defect filter across two-seed blind judge runs (306 queries).

Reuses validation and unblinding helpers from `eval/analyze_codex_judge.py`.
Drops ONLY objective query/target defects:
  1. Target graded <= `--drop-unanswerable-max-grade` (default 0) in BOTH seeds.
  2. Non-qrel competitor strictly outscores the target in BOTH seeds
     (`--consistent-beater-mode same_doc|any_doc`, default `same_doc`).

Secondary docs in `all_qrel_doc_ids` are NEVER treated as beaters.
A query is NEVER dropped because one or more retrievers missed its target.
Borderline cases (`<= 1` in both seeds, `|g1 - g2| >= 2`, single-seed beater,
or different-doc beater across seeds) are flagged `decision="manual_review"`
and kept in curated outputs unless manually dropped.

Writes non-destructively to `--output-dir` without copying or mutating `corpus.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.analyze_codex_judge import (  # noqa: E402
    collect_run_metadata,
    read_jsonl_by_qid,
    unblind_seed,
)

DEFAULT_JUDGE_DIR = REPO_ROOT / "judge_runs_306"
DEFAULT_KEY_PATH = (
    REPO_ROOT / "data" / "beir" / "arxiv_silver_synth_full_audit" / "pools_306_key.jsonl"
)
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "beir" / "arxiv_silver_synth"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "beir" / "arxiv_silver_synth_curated"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rate_block(total: int, dropped: int, review: int) -> dict:
    return {
        "n": total,
        "keep": total - dropped - review,
        "manual_review": review,
        "drop": dropped,
        "drop_rate": round(dropped / total, 4) if total else 0.0,
        "manual_review_rate": round(review / total, 4) if total else 0.0,
    }


def _group_breakdown(rows: list[dict], key_fn) -> dict[str, dict]:
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # total, drop, review
    for r in rows:
        k = str(key_fn(r))
        counts[k][0] += 1
        if r["decision"] == "drop":
            counts[k][1] += 1
        elif r["decision"] == "manual_review":
            counts[k][2] += 1
    return {
        k: _rate_block(v[0], v[1], v[2])
        for k, v in sorted(counts.items())
    }


def _distribution(rows: list[dict], field: str) -> dict[str, int]:
    c = Counter(str(r[field]) for r in rows)
    return dict(sorted(c.items()))


def _all_systems_from_keys(key_rows: dict[str, dict]) -> list[str]:
    systems: set[str] = set()
    for krow in key_rows.values():
        systems.update(krow.get("target_retrieved_by") or [])
        for sys_list in (krow.get("label_to_systems") or {}).values():
            systems.update(sys_list or [])
    return sorted(systems)


def evaluate_queries(
    *,
    u1: dict[str, dict],
    u2: dict[str, dict],
    key_rows: dict[str, dict],
    manifest_queries: dict[str, dict],
    drop_unanswerable_max_grade: int,
    consistent_beater_mode: str,
    review_low_grade_max: int,
    review_grade_gap: int,
    require_canonical_target_grade: int | None = None,
    pool_qrels_min_grade: int | None = None,
) -> tuple[list[dict], dict]:
    qids = sorted(key_rows.keys())
    all_systems = _all_systems_from_keys(key_rows)

    per_query: list[dict] = []
    drop_reason_counts: Counter[str] = Counter()
    review_flag_counts: Counter[str] = Counter()
    same_doc_both_count = 0
    any_doc_both_count = 0
    unanswerable_count = 0

    for qid in qids:
        r1 = u1[qid]
        r2 = u2[qid]
        krow = key_rows[qid]
        target_doc_id = str(r1["target_doc_id"])
        if target_doc_id != str(r2["target_doc_id"]):
            raise ValueError(
                f"Target doc mismatch across seeds for qid={qid}: "
                f"{target_doc_id!r} != {r2['target_doc_id']!r}"
            )
        if krow.get("target_doc_id") is not None and str(krow["target_doc_id"]) != target_doc_id:
            raise ValueError(
                f"Target doc mismatch vs pool key for qid={qid}: "
                f"{target_doc_id!r} != {krow['target_doc_id']!r}"
            )

        raw_qrel_ids = krow.get("all_qrel_doc_ids") or [target_doc_id]
        all_qrel_ids = sorted({str(d) for d in raw_qrel_ids} | {target_doc_id})
        all_qrel_set = set(all_qrel_ids)

        g1 = int(r1["target_grade"])
        g2 = int(r2["target_grade"])
        # Max grade across ALL valid qrels (canonical target + any pooled secondary qrels)
        max_qrel_g1 = max(
            int(info["grade"])
            for doc_id, info in r1["doc_grades"].items()
            if doc_id in all_qrel_set
        )
        max_qrel_g2 = max(
            int(info["grade"])
            for doc_id, info in r2["doc_grades"].items()
            if doc_id in all_qrel_set
        )

        # Non-qrel beaters only: secondary docs in all_qrel_doc_ids are never beaters.
        s1_beaters = sorted(
            doc_id
            for doc_id, info in r1["doc_grades"].items()
            if doc_id not in all_qrel_set and int(info["grade"]) > g1
        )
        s2_beaters = sorted(
            doc_id
            for doc_id, info in r2["doc_grades"].items()
            if doc_id not in all_qrel_set and int(info["grade"]) > g2
        )
        ignored_qrel_higher = sorted(
            (
                {
                    doc_id
                    for doc_id, info in r1["doc_grades"].items()
                    if doc_id in all_qrel_set and doc_id != target_doc_id and int(info["grade"]) > g1
                }
                | {
                    doc_id
                    for doc_id, info in r2["doc_grades"].items()
                    if doc_id in all_qrel_set and doc_id != target_doc_id and int(info["grade"]) > g2
                }
            )
        )

        same_doc_beaters = sorted(set(s1_beaters) & set(s2_beaters))
        any_doc_both_seeds = bool(s1_beaters) and bool(s2_beaters)
        if same_doc_beaters:
            same_doc_both_count += 1
        if any_doc_both_seeds:
            any_doc_both_count += 1

        drop_reasons: list[str] = []
        review_flags: list[str] = []

        # Only drop as unanswerable when NO valid qrel doc clears the threshold in either seed.
        if max_qrel_g1 <= drop_unanswerable_max_grade and max_qrel_g2 <= drop_unanswerable_max_grade:
            drop_reasons.append("unanswerable_both_seeds")
            unanswerable_count += 1

        if (
            require_canonical_target_grade is not None
            and (g1 < require_canonical_target_grade or g2 < require_canonical_target_grade)
        ):
            drop_reasons.append(f"canonical_target_below_{require_canonical_target_grade}_both_seeds")

        if consistent_beater_mode == "same_doc":
            if same_doc_beaters:
                drop_reasons.append("consistently_beaten_same_doc")
        else:
            if any_doc_both_seeds:
                drop_reasons.append("consistently_beaten_any_doc")

        pooled_doc_ids_for_query = (
            sorted(
                doc_id
                for doc_id in r1["doc_grades"]
                if doc_id in r2["doc_grades"]
                and int(r1["doc_grades"][doc_id]["grade"]) >= pool_qrels_min_grade
                and int(r2["doc_grades"][doc_id]["grade"]) >= pool_qrels_min_grade
            )
            if pool_qrels_min_grade is not None
            else list(all_qrel_ids)
        )

        if drop_reasons:
            decision = "drop"
            for r in drop_reasons:
                drop_reason_counts[r] += 1
        else:
            if max_qrel_g1 <= review_low_grade_max and max_qrel_g2 <= review_low_grade_max:
                review_flags.append("low_target_grade_both_seeds")
            if abs(g1 - g2) >= review_grade_gap:
                review_flags.append("inter_seed_grade_instability")
            if bool(s1_beaters) != bool(s2_beaters):
                review_flags.append("single_seed_beater")
            if consistent_beater_mode == "same_doc" and any_doc_both_seeds and not same_doc_beaters:
                review_flags.append("different_doc_beater_each_seed")

            if review_flags:
                decision = "manual_review"
                for f in review_flags:
                    review_flag_counts[f] += 1
            else:
                decision = "keep"

        m_entry = manifest_queries.get(qid, {}) if isinstance(manifest_queries, dict) else {}
        retrieved_by = list(krow.get("target_retrieved_by") or [])

        per_query.append(
            {
                "qid": qid,
                "decision": decision,
                "drop_reasons": drop_reasons,
                "review_flags": review_flags,
                "target_doc_id": target_doc_id,
                "all_qrel_doc_ids": all_qrel_ids,
                "curated_qrel_doc_ids": pooled_doc_ids_for_query,
                "seed1_target_grade": g1,
                "seed2_target_grade": g2,
                "seed1_max_qrel_grade": max_qrel_g1,
                "seed2_max_qrel_grade": max_qrel_g2,
                "seed1_non_qrel_beaters": s1_beaters,
                "seed2_non_qrel_beaters": s2_beaters,
                "consistent_same_doc_beaters": same_doc_beaters,
                "any_doc_beater_both_seeds": any_doc_both_seeds,
                "ignored_qrel_higher_than_target": ignored_qrel_higher,
                "target_retrieved_by": retrieved_by,
                "target_retrieved_by_count": len(retrieved_by),
                "style": str(m_entry.get("style", "unknown")),
                "overlap_bucket": str(m_entry.get("overlap_bucket", "unknown")),
            }
        )

    survivors = [r for r in per_query if r["decision"] != "drop"]
    keep_count = sum(1 for r in per_query if r["decision"] == "keep")
    review_count = sum(1 for r in per_query if r["decision"] == "manual_review")
    drop_count = sum(1 for r in per_query if r["decision"] == "drop")

    per_system_bias: dict[str, dict] = {}
    for sys_name in all_systems:
        hit_rows = [r for r in per_query if sys_name in r["target_retrieved_by"]]
        miss_rows = [r for r in per_query if sys_name not in r["target_retrieved_by"]]
        per_system_bias[sys_name] = {
            "retrieved": _rate_block(
                len(hit_rows),
                sum(1 for r in hit_rows if r["decision"] == "drop"),
                sum(1 for r in hit_rows if r["decision"] == "manual_review"),
            ),
            "missed": _rate_block(
                len(miss_rows),
                sum(1 for r in miss_rows if r["decision"] == "drop"),
                sum(1 for r in miss_rows if r["decision"] == "manual_review"),
            ),
        }

    total_curated_qrel_pairs = sum(len(r["curated_qrel_doc_ids"]) for r in survivors)
    empty_qrel_survivors = [r["qid"] for r in survivors if not r["curated_qrel_doc_ids"]]
    extra_pooled_queries = [
        r for r in survivors if any(d != r["target_doc_id"] for d in r["curated_qrel_doc_ids"])
    ]
    extra_pooled_doc_count = sum(
        sum(1 for d in r["curated_qrel_doc_ids"] if d != r["target_doc_id"])
        for r in survivors
    )

    summary = {
        "total_queries": len(per_query),
        "keep_count": keep_count,
        "manual_review_count": review_count,
        "drop_count": drop_count,
        "surviving_curated_count": len(survivors),
        "drop_rate": round(drop_count / len(per_query), 4) if per_query else 0.0,
        "curated_qrel_pairs": total_curated_qrel_pairs,
        "empty_qrel_survivor_count": len(empty_qrel_survivors),
        "multi_qrel_query_count": len(extra_pooled_queries),
        "extra_pooled_qrel_doc_count": extra_pooled_doc_count,
        "drop_reason_counts": dict(sorted(drop_reason_counts.items())),
        "review_flag_counts": dict(sorted(review_flag_counts.items())),
        "unanswerable_both_seeds_count": unanswerable_count,
        "consistent_beater_same_doc_count": same_doc_both_count,
        "consistent_beater_any_doc_count": any_doc_both_count,
        "before_distributions": {
            "style": _distribution(per_query, "style"),
            "overlap_bucket": _distribution(per_query, "overlap_bucket"),
            "target_retrieved_by_count": _distribution(per_query, "target_retrieved_by_count"),
        },
        "after_distributions": {
            "style": _distribution(survivors, "style"),
            "overlap_bucket": _distribution(survivors, "overlap_bucket"),
            "target_retrieved_by_count": _distribution(survivors, "target_retrieved_by_count"),
        },
        "bias_checks": {
            "by_target_retrieved_by_count": _group_breakdown(
                per_query, lambda r: r["target_retrieved_by_count"]
            ),
            "by_style": _group_breakdown(per_query, lambda r: r["style"]),
            "by_overlap_bucket": _group_breakdown(per_query, lambda r: r["overlap_bucket"]),
            "by_system_hit_vs_miss": per_system_bias,
        },
    }
    return per_query, summary


def write_curated_outputs(
    *,
    output_dir: Path,
    data_dir: Path,
    manifest: dict,
    per_query: list[dict],
    report: dict,
    overwrite: bool,
) -> dict[str, str]:
    target_files = [
        output_dir / "filter_report.json",
        output_dir / "queries.jsonl",
        output_dir / "qrels" / "test.tsv",
        output_dir / "silver_manifest.json",
    ]
    if not overwrite:
        existing = [str(p) for p in target_files if p.exists()]
        if existing:
            raise FileExistsError(
                f"Curated output already exists: {existing}. Pass --overwrite to replace."
            )

    surviving_qids = {r["qid"] for r in per_query if r["decision"] != "drop"}

    # Read original queries.jsonl lines verbatim
    src_queries_path = data_dir / "queries.jsonl"
    kept_query_lines: list[str] = []
    for line in src_queries_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if str(obj["_id"]) in surviving_qids:
            kept_query_lines.append(line.strip())

    # Read original qrels/test.tsv header; either pool uniformly from both-seed grades or preserve source rows.
    src_qrels_path = data_dir / "qrels" / "test.tsv"
    qrel_lines = src_qrels_path.read_text(encoding="utf-8").splitlines()
    header = qrel_lines[0] if qrel_lines else "query-id\tcorpus-id\tscore"
    kept_qrel_lines = [header]
    kept_qrel_pairs = 0
    pool_qrels_min_grade = report["metadata"]["thresholds"].get("pool_qrels_min_grade")
    if pool_qrels_min_grade is not None:
        for r in sorted(per_query, key=lambda x: x["qid"]):
            if r["decision"] == "drop":
                continue
            qdocs = r["curated_qrel_doc_ids"]
            if not qdocs:
                raise ValueError(
                    f"Surviving query {r['qid']!r} would have empty qrels under "
                    f"--pool-qrels-min-grade={pool_qrels_min_grade}"
                )
            for doc_id in qdocs:
                kept_qrel_lines.append(f"{r['qid']}\t{doc_id}\t1")
                kept_qrel_pairs += 1
    else:
        for line in qrel_lines[1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            qid = str(parts[0])
            if qid in surviving_qids:
                kept_qrel_lines.append(line)
                if len(parts) >= 3 and int(float(parts[2])) > 0:
                    kept_qrel_pairs += 1

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "qrels").mkdir(parents=True, exist_ok=True)

    queries_out = output_dir / "queries.jsonl"
    qrels_out = output_dir / "qrels" / "test.tsv"
    manifest_out = output_dir / "silver_manifest.json"
    report_out = output_dir / "filter_report.json"

    queries_out.write_text("\n".join(kept_query_lines) + "\n", encoding="utf-8")
    qrels_out.write_text("\n".join(kept_qrel_lines) + "\n", encoding="utf-8")

    # Build updated manifest preserving prior audit provenance & exact corpus_sha256
    corpus_sha = report["metadata"]["corpus_sha256"]
    curated_manifest = dict(manifest)
    per_query_by_qid = {r["qid"]: r for r in per_query}
    curated_queries: dict = {}
    for qid, meta in (manifest.get("queries") or {}).items():
        if qid not in surviving_qids:
            continue
        q_entry = dict(meta) if isinstance(meta, dict) else meta
        if pool_qrels_min_grade is not None and isinstance(q_entry, dict):
            qdocs = per_query_by_qid[qid]["curated_qrel_doc_ids"]
            if len(qdocs) > 1:
                q_entry["qrels_mode"] = "pooled"
                q_entry["pooled_doc_ids"] = qdocs
            else:
                q_entry.pop("qrels_mode", None)
                q_entry.pop("pooled_doc_ids", None)
        curated_queries[qid] = q_entry
    curated_manifest["queries"] = curated_queries
    curated_manifest["corpus_note"] = (
        f"corpus.jsonl is intentionally NOT duplicated into {output_dir.name} so all cached "
        f"embeddings remain valid. eval/beir_harness.py has no --corpus-path flag and requires "
        f"corpus.jsonl inside --dataset-dir, so symlink it before running benchmarks: "
        f"ln -s {data_dir / 'corpus.jsonl'} {output_dir / 'corpus.jsonl'} "
        f"(SHA-256={corpus_sha})."
    )

    stats = dict(manifest.get("dataset_stats") or {})
    stats["num_queries"] = len(kept_query_lines)
    stats["num_qrels_pairs"] = kept_qrel_pairs
    stats["style_counts"] = report["summary"]["after_distributions"]["style"]
    stats["overlap_bucket_counts"] = report["summary"]["after_distributions"]["overlap_bucket"]
    curated_manifest["dataset_stats"] = stats

    prior_curation = manifest.get("audit_curation")
    dropped_entries = [
        {
            "qid": r["qid"],
            "drop_reasons": r["drop_reasons"],
            "seed1_target_grade": r["seed1_target_grade"],
            "seed2_target_grade": r["seed2_target_grade"],
            "seed1_max_qrel_grade": r["seed1_max_qrel_grade"],
            "seed2_max_qrel_grade": r["seed2_max_qrel_grade"],
            "seed1_non_qrel_beaters": r["seed1_non_qrel_beaters"],
            "seed2_non_qrel_beaters": r["seed2_non_qrel_beaters"],
            "consistent_same_doc_beaters": r["consistent_same_doc_beaters"],
            "any_doc_beater_both_seeds": r["any_doc_beater_both_seeds"],
            "target_retrieved_by": r["target_retrieved_by"],
        }
        for r in per_query
        if r["decision"] == "drop"
    ]
    manual_review_qids = [r["qid"] for r in per_query if r["decision"] == "manual_review"]

    rm = report["metadata"]["run_metadata"]
    uniform_block = {
        "source_dataset_dir": str(data_dir),
        "judge_models": rm.get("requested_models"),
        "reasoning_efforts": rm.get("reasoning_efforts"),
        "pool_sha256s": rm.get("pool_sha256s"),
        "prompt_sha256s": rm.get("prompt_sha256s"),
        "thresholds": report["metadata"]["thresholds"],
        "total_input_queries": report["summary"]["total_queries"],
        "keep_count": report["summary"]["keep_count"],
        "manual_review_count": report["summary"]["manual_review_count"],
        "drop_count": report["summary"]["drop_count"],
        "dropped_qids": dropped_entries,
        "manual_review_qids": manual_review_qids,
    }
    if isinstance(prior_curation, dict) and "prior_50_query_audit" in prior_curation:
        prior_block = prior_curation.get("prior_50_query_audit")
    else:
        prior_block = prior_curation

    # Keep top-level dropped_qids / pooled_qrels_qids / retrieval_valid_unanswerable_qids
    # for direct compatibility with `eval/analyze_codex_judge.py`.
    combined_dropped: list[dict] = []
    seen_dropped_qids: set[str] = set()
    for src_list in (
        (prior_block.get("dropped_qids") if isinstance(prior_block, dict) else None) or [],
        dropped_entries,
    ):
        for item in src_list:
            qid_key = str(item["qid"]) if isinstance(item, dict) and item.get("qid") is not None else str(item)
            if qid_key not in seen_dropped_qids:
                seen_dropped_qids.add(qid_key)
                combined_dropped.append(item)

    new_curation: dict = {
        "dropped_qids": combined_dropped,
        "prior_50_query_audit": prior_block,
        "uniform_306_audit": uniform_block,
    }
    if pool_qrels_min_grade is not None:
        uniform_pooled = {
            r["qid"]: {
                "rule": f"grade >= {pool_qrels_min_grade} in both seed1 and seed2 (binary score=1)",
                "doc_ids": r["curated_qrel_doc_ids"],
            }
            for r in sorted(per_query, key=lambda x: x["qid"])
            if r["decision"] != "drop" and len(r["curated_qrel_doc_ids"]) > 1
        }
        new_curation["pooled_qrels_qids"] = uniform_pooled
        uniform_block["pooled_qrels_qids"] = uniform_pooled
    elif isinstance(prior_block, dict) and "pooled_qrels_qids" in prior_block:
        new_curation["pooled_qrels_qids"] = prior_block["pooled_qrels_qids"]

    if isinstance(prior_block, dict) and "retrieval_valid_unanswerable_qids" in prior_block:
        new_curation["retrieval_valid_unanswerable_qids"] = prior_block["retrieval_valid_unanswerable_qids"]
    curated_manifest["audit_curation"] = new_curation

    out_hashes = {
        "corpus.jsonl": corpus_sha,
        "queries.jsonl": sha256_file(queries_out),
        "qrels/test.tsv": sha256_file(qrels_out),
    }
    curated_manifest["output_hashes"] = out_hashes

    manifest_out.write_text(json.dumps(curated_manifest, indent=2) + "\n", encoding="utf-8")
    report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return out_hashes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge-dir", type=Path, default=DEFAULT_JUDGE_DIR)
    parser.add_argument("--model-tag", default="gpt-6-luna")
    parser.add_argument("--seed1", type=int, default=1)
    parser.add_argument("--seed2", type=int, default=2)
    parser.add_argument("--seed1-path", type=Path, default=None)
    parser.add_argument("--seed1-map", type=Path, default=None)
    parser.add_argument("--seed2-path", type=Path, default=None)
    parser.add_argument("--seed2-map", type=Path, default=None)
    parser.add_argument("--pool-key-path", type=Path, default=DEFAULT_KEY_PATH)
    parser.add_argument(
        "--pool-path",
        type=Path,
        default=None,
        help="Optional blind pool JSONL path to verify pool_sha256 and label-set parity against.",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--drop-unanswerable-max-grade",
        type=int,
        default=0,
        help="Drop when target grade <= this threshold in BOTH seeds (default: 0).",
    )
    parser.add_argument(
        "--consistent-beater-mode",
        choices=["same_doc", "any_doc"],
        default="same_doc",
        help=(
            "Rule for consistent non-qrel beater drops across both seeds: "
            "'same_doc' (default) requires the same stronger doc in both seeds; "
            "'any_doc' drops if any stronger non-qrel doc appears in each seed."
        ),
    )
    parser.add_argument(
        "--review-low-grade-max",
        type=int,
        default=1,
        help="Flag for manual_review when target grade <= this in both seeds (default: 1).",
    )
    parser.add_argument(
        "--review-grade-gap",
        type=int,
        default=2,
        help="Flag for manual_review when |seed1 - seed2| >= this gap (default: 2).",
    )
    parser.add_argument(
        "--require-canonical-target-grade",
        type=int,
        default=None,
        help=(
            "If set (e.g. 3), uniformly drop any query whose canonical target scores "
            "below this grade in either seed."
        ),
    )
    parser.add_argument(
        "--pool-qrels-min-grade",
        type=int,
        default=None,
        help=(
            "If set (e.g. 3), uniformly construct qrels/test.tsv for surviving queries from "
            "all (qid, doc_id) pairs scoring >= this grade in BOTH seeds."
        ),
    )
    parser.add_argument("--allow-mixed-meta", action="store_true")
    parser.add_argument(
        "--allow-dry-run",
        action="store_true",
        help="Allow filtering outputs marked dry_run=true (intended for tests only).",
    )
    parser.add_argument("--allow-duplicate-qids", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir == data_dir:
        raise ValueError(
            f"--output-dir ({output_dir}) must differ from --data-dir ({data_dir}); "
            "refusing to mutate source dataset."
        )
    if args.drop_unanswerable_max_grade < 0 or args.drop_unanswerable_max_grade > 3:
        raise ValueError("--drop-unanswerable-max-grade must be in [0, 3]")
    if args.review_low_grade_max < 0 or args.review_low_grade_max > 3:
        raise ValueError("--review-low-grade-max must be in [0, 3]")
    if args.review_grade_gap < 1 or args.review_grade_gap > 3:
        raise ValueError("--review-grade-gap must be in [1, 3]")
    if args.require_canonical_target_grade is not None and not (0 <= args.require_canonical_target_grade <= 3):
        raise ValueError("--require-canonical-target-grade must be in [0, 3]")
    if args.pool_qrels_min_grade is not None and not (0 <= args.pool_qrels_min_grade <= 3):
        raise ValueError("--pool-qrels-min-grade must be in [0, 3]")

    judge_dir = args.judge_dir.resolve()
    seed1_path = (args.seed1_path or judge_dir / f"{args.model_tag}_seed{args.seed1}.jsonl").resolve()
    seed1_map = (
        args.seed1_map or judge_dir / "private" / f"{args.model_tag}_seed{args.seed1}_map.jsonl"
    ).resolve()
    seed2_path = (args.seed2_path or judge_dir / f"{args.model_tag}_seed{args.seed2}.jsonl").resolve()
    seed2_map = (
        args.seed2_map or judge_dir / "private" / f"{args.model_tag}_seed{args.seed2}_map.jsonl"
    ).resolve()
    key_path = args.pool_key_path.resolve()

    manifest_path = data_dir / "silver_manifest.json"
    corpus_path = data_dir / "corpus.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    corpus_sha = sha256_file(corpus_path)
    expected_corpus_sha = (manifest.get("output_hashes") or {}).get("corpus.jsonl")
    if expected_corpus_sha and expected_corpus_sha != corpus_sha:
        raise ValueError(
            f"Source corpus.jsonl SHA-256 mismatch vs manifest: {corpus_sha} != {expected_corpus_sha}"
        )

    allow_dups = args.allow_duplicate_qids
    j1 = read_jsonl_by_qid(seed1_path, allow_duplicates=allow_dups)
    m1 = read_jsonl_by_qid(seed1_map, allow_duplicates=allow_dups)
    j2 = read_jsonl_by_qid(seed2_path, allow_duplicates=allow_dups)
    m2 = read_jsonl_by_qid(seed2_map, allow_duplicates=allow_dups)
    key_rows = read_jsonl_by_qid(key_path, allow_duplicates=allow_dups)

    if set(j1) != set(j2) or set(j1) != set(key_rows):
        missing_s1 = sorted(set(key_rows) - set(j1))
        missing_s2 = sorted(set(key_rows) - set(j2))
        extra = sorted((set(j1) | set(j2)) - set(key_rows))
        raise ValueError(
            f"QID parity mismatch across seed1/seed2/pool key: "
            f"missing_in_seed1={missing_s1[:10]} ({len(missing_s1)}), "
            f"missing_in_seed2={missing_s2[:10]} ({len(missing_s2)}), "
            f"extra_not_in_key={extra[:10]} ({len(extra)})"
        )

    u1 = unblind_seed(j1, m1, key_rows)
    u2 = unblind_seed(j2, m2, key_rows)
    run_meta = collect_run_metadata(u1, u2, allow_mixed_meta=args.allow_mixed_meta)
    dry_flags = run_meta.get("dry_run_flags") or []
    if any(bool(flag) for flag in dry_flags) and not args.allow_dry_run:
        raise ValueError(
            f"Refusing to curate from dry_run=true judge outputs (dry_run_flags={dry_flags}). "
            "Run live judging first (or pass --allow-dry-run for tests)."
        )

    verified_pool_path: str | None = None
    if args.pool_path is not None:
        pool_path = args.pool_path.resolve()
        if not pool_path.exists():
            raise FileNotFoundError(f"Missing --pool-path: {pool_path}")
        actual_pool_sha = sha256_file(pool_path)
        reported_pool_shas = run_meta.get("pool_sha256s") or []
        if reported_pool_shas != [actual_pool_sha]:
            raise ValueError(
                f"pool_sha256 mismatch vs --pool-path ({pool_path}): "
                f"actual={actual_pool_sha} != judged={reported_pool_shas}"
            )
        pool_rows = read_jsonl_by_qid(pool_path, allow_duplicates=allow_dups)
        if set(pool_rows) != set(key_rows):
            raise ValueError(
                f"QID mismatch between --pool-path ({len(pool_rows)}) and pool key ({len(key_rows)})"
            )
        for qid, prow in pool_rows.items():
            pool_labels = {c["label"] for c in (prow.get("candidates") or [])}
            key_labels = set((key_rows[qid].get("label_to_doc_id") or {}).keys())
            if pool_labels != key_labels:
                raise ValueError(
                    f"Label-set mismatch between --pool-path and pool key for qid={qid}: "
                    f"{sorted(pool_labels)} != {sorted(key_labels)}"
                )
        verified_pool_path = str(pool_path)

    per_query, summary = evaluate_queries(
        u1=u1,
        u2=u2,
        key_rows=key_rows,
        manifest_queries=manifest.get("queries") or {},
        drop_unanswerable_max_grade=args.drop_unanswerable_max_grade,
        consistent_beater_mode=args.consistent_beater_mode,
        review_low_grade_max=args.review_low_grade_max,
        review_grade_gap=args.review_grade_gap,
        require_canonical_target_grade=args.require_canonical_target_grade,
        pool_qrels_min_grade=args.pool_qrels_min_grade,
    )

    report = {
        "metadata": {
            "corpus_sha256": corpus_sha,
            "run_metadata": run_meta,
            "thresholds": {
                "drop_unanswerable_max_grade": args.drop_unanswerable_max_grade,
                "consistent_beater_mode": args.consistent_beater_mode,
                "review_low_grade_max": args.review_low_grade_max,
                "review_grade_gap": args.review_grade_gap,
                "require_canonical_target_grade": args.require_canonical_target_grade,
                "pool_qrels_min_grade": args.pool_qrels_min_grade,
            },
            "input_paths": {
                "data_dir": str(data_dir),
                "pool_path": verified_pool_path,
                "pool_key_path": str(key_path),
                "seed1_path": str(seed1_path),
                "seed1_map": str(seed1_map),
                "seed2_path": str(seed2_path),
                "seed2_map": str(seed2_map),
            },
            "allow_dry_run": bool(args.allow_dry_run),
        },
        "summary": summary,
        "per_query": per_query,
    }

    out_hashes = write_curated_outputs(
        output_dir=output_dir,
        data_dir=data_dir,
        manifest=manifest,
        per_query=per_query,
        report=report,
        overwrite=args.overwrite,
    )

    print(
        f"Uniform filter complete | total={summary['total_queries']} "
        f"| keep={summary['keep_count']} | manual_review={summary['manual_review_count']} "
        f"| drop={summary['drop_count']} ({summary['drop_rate']:.2%})"
    )
    print(f"Drop reasons: {summary['drop_reason_counts']}")
    print(
        f"Consistent beaters: same_doc={summary['consistent_beater_same_doc_count']} "
        f"| any_doc={summary['consistent_beater_any_doc_count']}"
    )
    print(f"Review flags: {summary['review_flag_counts']}")
    print("Drop rate by target_retrieved_by_count:")
    for k, blk in summary["bias_checks"]["by_target_retrieved_by_count"].items():
        print(f"  {k} systems: drop={blk['drop']}/{blk['n']} ({blk['drop_rate']:.2%}), review={blk['manual_review']}")
    print(f"Curated outputs -> {output_dir} (corpus_sha256={out_hashes['corpus.jsonl']})")


if __name__ == "__main__":
    main()
