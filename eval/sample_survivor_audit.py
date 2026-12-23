#!/usr/bin/env python3
"""Sample a fresh random 50-survivor blind audit and score completed annotations.

Sampling mode (default):
  Reads `filter_report.json`, the blind 306-query pool view, and the private key,
  excludes previously reviewed qids from `human_review_50_merged_marked.jsonl`
  by default, deterministically samples `--audit-n` (default 50) survivors, and
  writes:
    - `<prefix>_blind.jsonl`    (schema compatible with `eval/preview_pooled_judge.py`)
    - `<prefix>_key.jsonl`      (chmod 0o600, private target/grade/retriever metadata)
    - `<prefix>_template.jsonl` (blank human annotation sheet)

Scoring mode (`--score-audit <annotated.jsonl>`):
  Computes post-filter defect rates with exact 95% Wilson score confidence
  intervals across the full sample and broken down by `style`, `overlap_bucket`,
  and `target_retrieved_by`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILTER_REPORT = (
    REPO_ROOT / "data" / "beir" / "arxiv_silver_synth_curated" / "filter_report.json"
)
DEFAULT_POOL_PATH = (
    REPO_ROOT
    / "data"
    / "beir"
    / "arxiv_silver_synth_full_audit"
    / "pools_306_judge_view.jsonl"
)
DEFAULT_POOL_KEY_PATH = (
    REPO_ROOT / "data" / "beir" / "arxiv_silver_synth_full_audit" / "pools_306_key.jsonl"
)
DEFAULT_EXCLUDE_REVIEWED = (
    REPO_ROOT
    / "data"
    / "beir"
    / "arxiv_silver_synth"
    / "human_review_50_merged_marked.jsonl"
)
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / "data" / "beir" / "arxiv_silver_synth_curated" / "survivor_audit_50"
)


def wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    """Computes the exact two-sided 95% Wilson score interval for proportion k/n."""
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def read_jsonl_by_qid(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        qid = obj.get("qid")
        if qid is None or str(qid).strip() == "":
            raise ValueError(f"Missing qid at {path}:{line_no}")
        qid_str = str(qid).strip()
        if qid_str in rows:
            raise ValueError(f"Duplicate qid {qid_str!r} in {path}:{line_no}")
        rows[qid_str] = obj
    return rows


def write_jsonl(path: Path, rows: list[dict], overwrite: bool, chmod_mode: int | None = None) -> None:
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if chmod_mode is not None:
        try:
            path.chmod(chmod_mode)
        except OSError:
            pass


def _rate_entry(k: int, n: int) -> dict:
    return {
        "defects": k,
        "n": n,
        "rate": round(k / n, 4) if n else 0.0,
        "wilson_ci95": wilson_ci95(k, n),
    }


def _slice_defect_stats(records: list[dict], key_fn) -> dict[str, dict]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        buckets[str(key_fn(r))].append(r)
    out = {}
    for k in sorted(buckets):
        items = buckets[k]
        n = len(items)
        out[k] = {
            "n": n,
            "retrieval_defect": _rate_entry(sum(1 for x in items if x["retrieval_defect"]), n),
            "answerability_defect": _rate_entry(
                sum(1 for x in items if x["answerability_defect"]), n
            ),
            "any_defect": _rate_entry(sum(1 for x in items if x["any_defect"]), n),
        }
    return out


def sample_audit(args: argparse.Namespace) -> None:
    report_path = args.filter_report.resolve()
    pool_path = args.pool_path.resolve()
    pool_key_path = args.pool_key_path.resolve()
    output_dir = args.output_dir.resolve()

    blind_out = output_dir / f"{args.prefix}_blind.jsonl"
    key_out = output_dir / f"{args.prefix}_key.jsonl"
    template_out = output_dir / f"{args.prefix}_template.jsonl"
    if not args.overwrite:
        existing = [str(p) for p in (blind_out, key_out, template_out) if p.exists()]
        if existing:
            raise FileExistsError(f"Audit output already exists: {existing}. Pass --overwrite.")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    per_query = report.get("per_query") or []
    allowed_decisions = {"keep"} if args.keep_only else {"keep", "manual_review"}

    excluded_qids: set[str] = set()
    if not args.allow_previously_reviewed:
        excl_path = args.exclude_reviewed_path.resolve()
        if not excl_path.exists():
            raise FileNotFoundError(
                f"Missing --exclude-reviewed-path {excl_path} "
                "(pass --allow-previously-reviewed to disable exclusion)."
            )
        excluded_qids = set(read_jsonl_by_qid(excl_path).keys())

    eligible = sorted(
        (
            r
            for r in per_query
            if r.get("decision") in allowed_decisions and str(r["qid"]) not in excluded_qids
        ),
        key=lambda r: str(r["qid"]),
    )
    if len(eligible) < args.audit_n:
        raise ValueError(
            f"Only {len(eligible)} eligible survivors available for --audit-n={args.audit_n} "
            f"(decisions={sorted(allowed_decisions)}, excluded_prior={len(excluded_qids)})."
        )

    rng = random.Random(args.audit_seed)
    sampled = rng.sample(eligible, args.audit_n)
    sampled.sort(key=lambda r: str(r["qid"]))

    pool_rows = read_jsonl_by_qid(pool_path)
    pool_keys = read_jsonl_by_qid(pool_key_path)
    all_systems = sorted(
        {
            s
            for krow in pool_keys.values()
            for s in (krow.get("target_retrieved_by") or [])
        }
        | {
            s
            for krow in pool_keys.values()
            for sys_list in (krow.get("label_to_systems") or {}).values()
            for s in (sys_list or [])
        }
    )

    blind_rows, key_rows, template_rows = [], [], []
    for r in sampled:
        qid = str(r["qid"])
        if qid not in pool_rows or qid not in pool_keys:
            raise KeyError(f"Sampled qid {qid!r} missing from blind pool or pool key")
        prow = pool_rows[qid]
        krow = pool_keys[qid]
        if set(prow) != {"qid", "query", "candidates"}:
            raise ValueError(f"Unexpected fields in blind pool row for qid={qid}: {set(prow)}")

        blind_rows.append(
            {
                "qid": qid,
                "query": prow["query"],
                "candidates": [
                    {
                        "label": c["label"],
                        "title": c["title"],
                        "abstract": c["abstract"],
                    }
                    for c in prow["candidates"]
                ],
            }
        )
        key_rows.append(
            {
                "qid": qid,
                "target_doc_id": r["target_doc_id"],
                "target_label": krow["target_label"],
                "target_retrieved_by": list(krow["target_retrieved_by"]),
                "all_systems": all_systems,
                "all_qrel_doc_ids": list(r.get("all_qrel_doc_ids") or [r["target_doc_id"]]),
                "style": r.get("style", "unknown"),
                "overlap_bucket": r.get("overlap_bucket", "unknown"),
                "decision": r["decision"],
                "seed1_target_grade": r["seed1_target_grade"],
                "seed2_target_grade": r["seed2_target_grade"],
                "seed1_non_qrel_beaters": r.get("seed1_non_qrel_beaters", []),
                "seed2_non_qrel_beaters": r.get("seed2_non_qrel_beaters", []),
                "consistent_same_doc_beaters": r.get("consistent_same_doc_beaters", []),
            }
        )
        template_rows.append(
            {
                "qid": qid,
                "answerable": None,
                "target_is_best_match": None,
                "notes": "",
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(blind_out, blind_rows, args.overwrite)
    write_jsonl(key_out, key_rows, args.overwrite, chmod_mode=0o600)
    write_jsonl(template_out, template_rows, args.overwrite)

    sampled_keep = sum(1 for r in sampled if r.get("decision") == "keep")
    sampled_review = sum(1 for r in sampled if r.get("decision") == "manual_review")
    print(
        f"Sampled {len(sampled)} survivors (seed={args.audit_seed}, "
        f"eligible={len(eligible)}, excluded_prior={len(excluded_qids)}, "
        f"keep={sampled_keep}, manual_review={sampled_review})"
    )
    print(f"Blind view: {blind_out}")
    print(f"Private key (0600): {key_out}")
    print(f"Annotation template: {template_out}")


def score_audit(args: argparse.Namespace) -> None:
    ann_path = args.score_audit.resolve()
    key_path = (args.key_path or (args.output_dir / f"{args.prefix}_key.jsonl")).resolve()

    annotations = read_jsonl_by_qid(ann_path)
    keys = read_jsonl_by_qid(key_path)

    unknown_qids = sorted(set(annotations) - set(keys))
    if unknown_qids:
        raise ValueError(
            f"Unknown qid(s) in {ann_path} not present in {key_path}: "
            f"{unknown_qids[:20]} ({len(unknown_qids)} total)"
        )

    all_systems: set[str] = set()
    for krow in keys.values():
        all_systems.update(krow.get("all_systems") or [])
        all_systems.update(krow.get("target_retrieved_by") or [])

    scored: list[dict] = []
    unannotated_qids: list[str] = []
    for qid in sorted(keys):
        if qid not in annotations:
            unannotated_qids.append(qid)
            continue
        ann = annotations[qid]
        ans = ann.get("answerable")
        best = ann.get("target_is_best_match")
        if ans is None or best is None:
            unannotated_qids.append(qid)
            continue
        if not isinstance(ans, bool) or not isinstance(best, bool):
            raise ValueError(
                f"Expected boolean answerable/target_is_best_match for qid={qid}, "
                f"got answerable={ans!r}, target_is_best_match={best!r}"
            )
        krow = keys[qid]
        retrieved_by = list(krow.get("target_retrieved_by") or [])
        scored.append(
            {
                "qid": qid,
                "answerable": ans,
                "target_is_best_match": best,
                "retrieval_defect": not best,
                "answerability_defect": not ans,
                "any_defect": (not ans) or (not best),
                "style": str(krow.get("style", "unknown")),
                "overlap_bucket": str(krow.get("overlap_bucket", "unknown")),
                "target_retrieved_by": retrieved_by,
                "target_retrieved_by_count": len(retrieved_by),
                "notes": ann.get("notes", ""),
            }
        )

    if not scored:
        raise ValueError(f"No fully annotated rows found in {ann_path} matching {key_path}")

    n = len(scored)
    per_system: dict[str, dict] = {}
    for sys_name in sorted(all_systems):
        hit = [r for r in scored if sys_name in r["target_retrieved_by"]]
        miss = [r for r in scored if sys_name not in r["target_retrieved_by"]]
        per_system[sys_name] = {
            "retrieved": {
                "n": len(hit),
                "retrieval_defect": _rate_entry(sum(1 for r in hit if r["retrieval_defect"]), len(hit)),
                "answerability_defect": _rate_entry(
                    sum(1 for r in hit if r["answerability_defect"]), len(hit)
                ),
                "any_defect": _rate_entry(sum(1 for r in hit if r["any_defect"]), len(hit)),
            },
            "missed": {
                "n": len(miss),
                "retrieval_defect": _rate_entry(sum(1 for r in miss if r["retrieval_defect"]), len(miss)),
                "answerability_defect": _rate_entry(
                    sum(1 for r in miss if r["answerability_defect"]), len(miss)
                ),
                "any_defect": _rate_entry(sum(1 for r in miss if r["any_defect"]), len(miss)),
            },
        }

    result = {
        "n_key_total": len(keys),
        "n_scored": n,
        "n_unannotated": len(unannotated_qids),
        "unannotated_qids": unannotated_qids,
        "overall": {
            "retrieval_defect": _rate_entry(sum(1 for r in scored if r["retrieval_defect"]), n),
            "answerability_defect": _rate_entry(
                sum(1 for r in scored if r["answerability_defect"]), n
            ),
            "any_defect": _rate_entry(sum(1 for r in scored if r["any_defect"]), n),
        },
        "by_style": _slice_defect_stats(scored, lambda r: r["style"]),
        "by_overlap_bucket": _slice_defect_stats(scored, lambda r: r["overlap_bucket"]),
        "by_target_retrieved_by_count": _slice_defect_stats(
            scored, lambda r: r["target_retrieved_by_count"]
        ),
        "by_system_hit_vs_miss": per_system,
    }

    if args.score_output is not None:
        out_path = args.score_output.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Saved score report -> {out_path}")

    print(json.dumps(result, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filter-report", type=Path, default=DEFAULT_FILTER_REPORT)
    parser.add_argument("--pool-path", type=Path, default=DEFAULT_POOL_PATH)
    parser.add_argument("--pool-key-path", type=Path, default=DEFAULT_POOL_KEY_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prefix", default="survivor_audit_50")
    parser.add_argument("--audit-n", type=int, default=50)
    parser.add_argument("--audit-seed", type=int, default=2026)
    parser.add_argument(
        "--keep-only",
        action="store_true",
        help=(
            "Sample only `decision == 'keep'` survivors, excluding `manual_review` rows. "
            "By default BOTH `keep` and `manual_review` are sampled so the estimated defect "
            "rate reflects the full curated benchmark."
        ),
    )
    parser.add_argument("--exclude-reviewed-path", type=Path, default=DEFAULT_EXCLUDE_REVIEWED)
    parser.add_argument(
        "--allow-previously-reviewed",
        action="store_true",
        help="Do not exclude qids already present in human_review_50_merged_marked.jsonl.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--score-audit",
        type=Path,
        default=None,
        help="Score a completed human annotation JSONL against `--key-path`.",
    )
    parser.add_argument(
        "--key-path",
        type=Path,
        default=None,
        help="Override private audit key path for `--score-audit`.",
    )
    parser.add_argument(
        "--score-output",
        type=Path,
        default=None,
        help="Optional JSON path to save `--score-audit` report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.score_audit is not None:
        score_audit(args)
    else:
        if args.audit_n < 1:
            raise ValueError("--audit-n must be >= 1")
        sample_audit(args)


if __name__ == "__main__":
    main()
