#!/usr/bin/env python3
"""Run a blind Codex LLM judge over the 50-query pooled retrieval set.

Reads ONLY the blind candidate pool (`pools_cheap_judge_view.jsonl`), masks arXiv
IDs, re-shuffles and relabels candidates per seed, invokes `codex exec` in an
isolated empty temporary directory (`-s read-only`, no web search, no tools),
validates structured JSON responses with retries, logs raw responses, and saves
resumable per-query outputs plus private label->orig_label maps.

Must be run from a terminal with Codex auth/network access (not a restricted sandbox).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POOL_PATH = (
    REPO_ROOT / "data" / "beir" / "arxiv_silver_synth_audit" / "pools_cheap_judge_view.jsonl"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "judge_runs"

JUDGE_PROMPT_TEMPLATE = """You are judging search results for an academic paper search engine. You will see one search query
and a list of candidate papers (title + abstract), labelled C01, C02, ... in random order.
You do not know which candidate the query was written from. Do not guess; judge each independently.

Judge ONLY from the title and abstract shown. Do not use web search, arXiv IDs, or outside
knowledge of specific papers.

Grade every candidate on this scale:
3 = Directly addresses the query's specific topic AND the specific aspects it asks about.
2 = Addresses the query's main topic, but misses or only partly covers a specific aspect.
1 = Related field or method, but would not satisfy someone who typed this query.
0 = Not relevant.

Rules:
- Specificity matters. A paper on the same broad subfield but a different problem is 1 at most.
- If several candidates deserve 3, give each a 3. Do not force a single winner.
- In "best_labels", list EVERY candidate tied at the highest grade you assigned (or [] if every candidate is graded 0).
- Do not reward length, fame, or how technical a paper sounds.

Return only JSON, no other text:
{{"qid": "...", "grades": [{{"label": "C01", "grade": 0-3, "reason": "<=15 words"}}, ...],
 "best_labels": ["C0x", ...]}}

QUERY: {query}
CANDIDATES: {candidates_json}"""

OUTPUT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["qid", "grades", "best_labels"],
    "properties": {
        "qid": {"type": "string"},
        "grades": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["label", "grade", "reason"],
                "properties": {
                    "label": {"type": "string"},
                    "grade": {"type": "integer", "minimum": 0, "maximum": 3},
                    "reason": {"type": "string"},
                },
            },
        },
        "best_labels": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
}

_LEGACY_ARCHIVES = (
    "acc-phys|adap-org|alg-geom|ao-sci|astro-ph|atom-ph|bayes-an|chao-dyn|"
    "chem-ph|cmp-lg|comp-gas|cond-mat|cs|dg-ga|funct-an|gr-qc|hep-ex|hep-lat|"
    "hep-ph|hep-th|math|math-ph|mtrl-th|nlin|nucl-ex|nucl-th|patt-sol|physics|"
    "plasm-ph|q-alg|q-bio|q-fin|quant-ph|solv-int|stat|supr-con"
)

ARXIV_ID_RE = re.compile(
    rf"(?:"
    rf"https?://(?:www\.)?arxiv\.org/(?:abs|pdf|html|e-print|src|ps|format)/[^\s)\]>]+"
    rf"|arXiv(?:\s*:\s*|\s+)(?:\d{{4}}\.\d{{4,5}}(?:v\d+)?|[a-z-]+(?:\.[a-z]{{2}})?/\d{{7}}(?:v\d+)?)"
    rf"|\b(?:{_LEGACY_ARCHIVES})(?:\.[a-z]{{2}})?/\d{{7}}(?:v\d+)?\b"
    rf")",
    re.IGNORECASE,
)

# Disabled Codex features (confirmed present in `codex features list` on codex-cli 0.172.0)
DISABLED_FEATURES = (
    "shell_tool",
    "unified_exec",
    "view_image",
    "apps",
    "browser_use",
    "computer_use",
    "multi_agent",
    "skill_search",
    "image_generation",
    "sleep_tool",
    "hooks",
    "plugins",
    "tool_suggest",
)


def mask_arxiv_ids(text: str) -> tuple[str, int]:
    """Masks arXiv identifiers and URLs in text so the judge cannot exploit them."""
    return ARXIV_ID_RE.subn("[ARXIV_ID]", text or "")


def safe_model_slug(model: str | None) -> str:
    if not model:
        return "codex-default"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model.strip()).strip("_") or "codex-default"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def shuffle_and_mask_candidates(
    row: dict, seed: int
) -> tuple[str, list[dict], dict[str, str], dict[str, str], int]:
    """Deterministically permutes candidates for (seed, qid), relabels C01.., and masks arXiv IDs."""
    qid = str(row["qid"])
    orig_cands = list(row.get("candidates") or [])
    if not orig_cands:
        raise ValueError(f"Query {qid!r} has an empty candidates list")

    masked_query, q_masks = mask_arxiv_ids((row.get("query") or "").strip())

    seed_bytes = hashlib.sha256(f"{seed}:{qid}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(seed_bytes[:8], "big"))
    indices = list(range(len(orig_cands)))
    rng.shuffle(indices)

    shuffled_cands = []
    new_to_orig: dict[str, str] = {}
    orig_to_new: dict[str, str] = {}
    total_masks = q_masks

    for new_pos, old_idx in enumerate(indices, start=1):
        cand = orig_cands[old_idx]
        new_label = f"C{new_pos:02d}"
        orig_label = str(cand["label"])
        new_to_orig[new_label] = orig_label
        orig_to_new[orig_label] = new_label

        masked_title, t_masks = mask_arxiv_ids((cand.get("title") or "").strip())
        masked_abs, a_masks = mask_arxiv_ids((cand.get("abstract") or "").strip())
        total_masks += t_masks + a_masks
        shuffled_cands.append(
            {
                "label": new_label,
                "title": masked_title,
                "abstract": masked_abs,
            }
        )

    return masked_query, shuffled_cands, new_to_orig, orig_to_new, total_masks


def build_prompt(qid: str, query: str, candidates: list[dict], retry_note: str = "") -> str:
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        query=f"{query}\nQID: {qid}",
        candidates_json=json.dumps(candidates, ensure_ascii=False, indent=2),
    )
    if retry_note:
        prompt += (
            f"\n\nVALIDATION ERROR ON PREVIOUS ATTEMPT: {retry_note}\n"
            "Return ONLY valid JSON matching every candidate label and including all tied top-grade labels in best_labels."
        )
    return prompt


def extract_json_payload(raw_text: str) -> dict:
    """Parses the first JSON object from model output, handling code fences and trailing prose."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("No valid JSON object found in model response")

    # Try parsing raw text before stripping code fences so valid JSON containing
    # triple backticks inside string values (or trailing fenced prose) stays intact.
    candidates: list[str] = [text]
    outer_fence = re.search(
        r"^```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if outer_fence:
        candidates.append(outer_fence.group(1).strip())
    for m in re.finditer(
        r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE
    ):
        inner = m.group(1).strip()
        if inner:
            candidates.append(inner)

    decoder = json.JSONDecoder()
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        idx = 0
        while True:
            start = cand.find("{", idx)
            if start == -1:
                break
            try:
                obj, _ = decoder.raw_decode(cand, start)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
            idx = start + 1

    raise ValueError("No valid JSON object found in model response")


def validate_judge_response(
    raw_text: str, qid: str, expected_labels: list[str]
) -> tuple[dict, list[str]]:
    """Validates schema, label coverage, grade bounds, and strict best_labels consistency."""
    if not expected_labels:
        raise ValueError("expected_labels cannot be empty")

    data = extract_json_payload(raw_text)
    if not isinstance(data, dict):
        raise ValueError("Response JSON must be an object")

    resp_qid = str(data.get("qid") if data.get("qid") is not None else "").strip()
    if resp_qid != qid:
        raise ValueError(f"Mismatched qid: expected {qid!r}, got {resp_qid!r}")

    grades = data.get("grades")
    if not isinstance(grades, list):
        raise ValueError("'grades' must be a list")

    expected_set = set(expected_labels)
    seen: dict[str, dict] = {}
    warnings: list[str] = []

    for item in grades:
        if not isinstance(item, dict):
            raise ValueError("Each grade entry must be an object")
        label = item.get("label")
        if not isinstance(label, str) or label not in expected_set:
            raise ValueError(f"Unexpected or missing candidate label: {label!r}")
        if label in seen:
            raise ValueError(f"Duplicate grade for label {label!r}")

        grade = item.get("grade")
        if isinstance(grade, bool) or not isinstance(grade, int) or not (0 <= grade <= 3):
            raise ValueError(f"Invalid grade {grade!r} for {label}; must be int 0..3")

        reason = item.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Missing non-empty reason for {label}")
        clean_reason = " ".join(reason.split())
        if len(clean_reason.split()) > 15:
            warnings.append(f"{label}:reason>15w")

        seen[label] = {
            "label": label,
            "grade": grade,
            "reason": clean_reason,
        }

    missing = sorted(expected_set - set(seen))
    if missing:
        raise ValueError(f"Missing candidate labels in grades: {missing}")

    if "best_labels" not in data or not isinstance(data["best_labels"], list):
        raise ValueError("'best_labels' must be a list")

    best_labels: list[str] = []
    seen_best = set()
    for lbl in data["best_labels"]:
        if not isinstance(lbl, str) or lbl not in expected_set:
            raise ValueError(f"Invalid label in best_labels: {lbl!r}")
        if lbl not in seen_best:
            seen_best.add(lbl)
            best_labels.append(lbl)

    max_grade = max(entry["grade"] for entry in seen.values())
    if max_grade > 0:
        all_max_labels = {
            lbl for lbl, entry in seen.items() if entry["grade"] == max_grade
        }
        if not best_labels:
            raise ValueError(
                f"best_labels cannot be empty when max_grade={max_grade}"
            )
        if set(best_labels) != all_max_labels:
            raise ValueError(
                f"best_labels {sorted(best_labels)} must equal all candidates tied at max_grade={max_grade} ({sorted(all_max_labels)})"
            )
    else:
        if best_labels:
            raise ValueError(
                f"best_labels must be empty when all grades are 0, got {best_labels}"
            )

    ordered_grades = [seen[lbl] for lbl in expected_labels]
    return {
        "qid": qid,
        "grades": ordered_grades,
        "best_labels": best_labels,
    }, warnings


def resolve_codex_binary(requested: str | None) -> str:
    candidate = requested or shutil.which("codex") or "/home/rahul/.local/bin/codex"
    if not os.path.sep in candidate and not os.path.exists(candidate):
        resolved = shutil.which(candidate)
        if resolved:
            candidate = resolved
    elif requested and os.path.sep not in requested:
        resolved = shutil.which(requested)
        if resolved:
            candidate = resolved

    if not os.path.exists(candidate):
        raise FileNotFoundError(f"Codex binary not found: {candidate}")
    if not os.path.isfile(candidate):
        raise ValueError(f"Codex binary path is not a regular file: {candidate}")
    if not os.access(candidate, os.X_OK):
        raise PermissionError(f"Codex binary is not executable: {candidate}")
    return candidate


def get_codex_version(codex_bin: str) -> str:
    proc = subprocess.run(
        [codex_bin, "--version"],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    return (proc.stdout or proc.stderr).strip()


def _find_model_in_obj(obj: object) -> str | None:
    if isinstance(obj, dict):
        for key in ("model", "model_name", "model_slug"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        for val in obj.values():
            found = _find_model_in_obj(val)
            if found:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _find_model_in_obj(item)
            if found:
                return found
    return None


def parse_codex_jsonl_events(stdout_text: str) -> dict:
    """Extracts model, agent message, warnings, and fatal turn errors from `codex exec --json`."""
    reported_model = None
    last_agent_message = None
    event_errors = []
    fatal_errors = []

    for line in (stdout_text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue

        if reported_model is None:
            reported_model = _find_model_in_obj(ev)

        ev_type = ev.get("type")
        if ev_type == "error":
            event_errors.append(ev.get("message") or ev)
        elif ev_type == "turn.failed":
            err_val = ev.get("error") or ev
            event_errors.append(err_val)
            fatal_errors.append(err_val)
        elif ev_type == "item.completed":
            item = ev.get("item")
            if (
                isinstance(item, dict)
                and item.get("type") == "agent_message"
                and isinstance(item.get("text"), str)
            ):
                last_agent_message = item["text"]

    return {
        "reported_model": reported_model,
        "last_agent_message": last_agent_message,
        "event_errors": event_errors,
        "fatal_errors": fatal_errors,
    }


def invoke_codex_once(
    codex_bin: str,
    prompt: str,
    model: str | None,
    reasoning_effort: str,
    timeout_sec: int,
) -> dict:
    """Runs one isolated `codex exec` call in an empty temp directory."""
    with (
        tempfile.TemporaryDirectory(prefix="codex_empty_cwd_") as empty_dir,
        tempfile.TemporaryDirectory(prefix="codex_out_") as out_dir,
    ):
        schema_path = Path(out_dir) / "judge_output_schema.json"
        schema_path.write_text(json.dumps(OUTPUT_SCHEMA, indent=2), encoding="utf-8")
        last_msg_path = Path(out_dir) / "last_message.txt"

        cmd = [
            codex_bin,
            "exec",
            "-s",
            "read-only",
            "-C",
            empty_dir,
            "--skip-git-repo-check",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "--color",
            "never",
            "--json",
            "--output-schema",
            str(schema_path),
            "-o",
            str(last_msg_path),
            "-c",
            'web_search="disabled"',
            "-c",
            "mcp_servers={}",
            "-c",
            f'model_reasoning_effort="{reasoning_effort}"',
        ]
        for feat in DISABLED_FEATURES:
            cmd.extend(["--disable", feat])
        if model:
            cmd.extend(["-m", model])
        cmd.append("-")

        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            input=prompt,
            cwd=empty_dir,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        elapsed_sec = round(time.perf_counter() - t0, 3)

        last_msg = (
            last_msg_path.read_text(encoding="utf-8") if last_msg_path.exists() else ""
        )
        parsed_events = parse_codex_jsonl_events(proc.stdout)
        candidate_text = last_msg.strip() or (parsed_events["last_agent_message"] or "")

        return {
            "returncode": proc.returncode,
            "elapsed_sec": elapsed_sec,
            "raw_response": candidate_text,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "reported_model": parsed_events["reported_model"],
            "event_errors": parsed_events["event_errors"],
            "fatal_errors": parsed_events["fatal_errors"],
        }


def _valid_qid(row: object) -> str | None:
    if not isinstance(row, dict) or "qid" not in row or row["qid"] is None:
        return None
    qid = str(row["qid"]).strip()
    return qid if qid != "" else None


def _rewrite_jsonl_atomic(
    path: Path, records: list[dict], chmod_mode: int | None = None
) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    if chmod_mode is not None:
        try:
            tmp_path.chmod(chmod_mode)
        except OSError:
            pass
    os.replace(tmp_path, path)


def _read_valid_jsonl_records(path: Path) -> tuple[list[tuple[int, dict]], bool]:
    """Reads valid JSON object lines and reports whether compaction/newline repair is needed."""
    if not path.exists():
        return [], False
    raw = path.read_text(encoding="utf-8")
    if not raw:
        return [], False
    needs_rewrite = not raw.endswith("\n")
    records: list[tuple[int, dict]] = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError:
            needs_rewrite = True
            continue
        if isinstance(row, dict):
            records.append((line_no, row))
        else:
            needs_rewrite = True
    return records, needs_rewrite


def load_resume_state(
    out_path: Path,
    map_path: Path,
    expected_meta: dict,
    allow_mixed_meta: bool,
    raw_path: Path | None = None,
) -> tuple[set[str], dict[str, dict[str, str]]]:
    """Loads completed qids & existing map entries, repairing partial writes and checking metadata."""
    if raw_path is not None:
        raw_records, raw_dirty = _read_valid_jsonl_records(raw_path)
        if raw_dirty:
            _rewrite_jsonl_atomic(raw_path, [rec for _, rec in raw_records])

    existing_maps: dict[str, dict[str, str]] = {}
    dedup_map_rows: list[dict] = []
    map_records, map_dirty = _read_valid_jsonl_records(map_path)
    for line_no, row in map_records:
        qid = _valid_qid(row)
        mapping = row.get("new_to_orig_label")
        if qid is None or not isinstance(mapping, dict):
            map_dirty = True
            continue
        prev_map = existing_maps.get(qid)
        if prev_map is not None:
            if prev_map != mapping:
                raise RuntimeError(
                    f"Conflicting duplicate map entry in {map_path} line {line_no} for qid={qid!r}"
                )
            map_dirty = True
            continue
        existing_maps[qid] = mapping
        dedup_map_rows.append(row)
    if map_dirty:
        _rewrite_jsonl_atomic(map_path, dedup_map_rows, chmod_mode=0o600)

    seen_out: dict[str, dict] = {}
    out_records, out_dirty = _read_valid_jsonl_records(out_path)
    orphan_count = 0
    for line_no, row in out_records:
        qid = _valid_qid(row)
        if qid is None:
            out_dirty = True
            continue
        if row.get("dry_run"):
            raise RuntimeError(
                f"Output file {out_path} contains dry-run mock rows (line {line_no}); "
                "remove it before running live Codex judging."
            )
        if not allow_mixed_meta:
            for key, expected_val in expected_meta.items():
                if key in row and row[key] != expected_val:
                    raise RuntimeError(
                        f"Resume metadata mismatch in {out_path} line {line_no} ({qid}): "
                        f"{key}={row[key]!r} != {expected_val!r}. "
                        "Use a new --output-dir/--model or pass --allow-mixed-meta."
                    )
        if qid not in existing_maps:
            # Strip orphaned rows without private mappings so re-running does not append duplicate qids.
            out_dirty = True
            orphan_count += 1
            continue
        if qid in seen_out:
            out_dirty = True
        seen_out[qid] = row

    if out_dirty:
        if orphan_count:
            print(
                f"Warning: removed {orphan_count} orphaned row(s) from {out_path} missing in {map_path}",
                file=sys.stderr,
            )
        _rewrite_jsonl_atomic(out_path, list(seen_out.values()))

    return set(seen_out.keys()), existing_maps


def run_dry_mock(qid: str, expected_labels: list[str]) -> dict:
    """Produces a deterministic synthetic valid response for `--dry-run` testing."""
    if not expected_labels:
        raise ValueError(f"Cannot mock empty candidate list for {qid!r}")
    grades = [
        {"label": lbl, "grade": 3 if i == 0 else 0, "reason": "dry run mock grade"}
        for i, lbl in enumerate(expected_labels)
    ]
    payload = {"qid": qid, "grades": grades, "best_labels": [expected_labels[0]]}
    return {
        "returncode": 0,
        "elapsed_sec": 0.0,
        "raw_response": json.dumps(payload),
        "stdout": "",
        "stderr": "",
        "reported_model": None,
        "event_errors": [],
        "fatal_errors": [],
    }


def load_unique_pool_rows(pool_path: Path) -> list[dict]:
    rows: list[dict] = []
    seen_qids: set[str] = set()
    for line_no, line in enumerate(
        pool_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        qid = _valid_qid(row)
        if qid is None:
            raise ValueError(f"Missing/empty qid at {pool_path}:{line_no}")
        if qid in seen_qids:
            raise ValueError(f"Duplicate qid {qid!r} in {pool_path}:{line_no}")
        cands = row.get("candidates")
        if not isinstance(cands, list) or not cands:
            raise ValueError(f"Empty candidates for qid {qid!r} at {pool_path}:{line_no}")
        seen_labels: set[str] = set()
        for cand in cands:
            label = cand.get("label") if isinstance(cand, dict) else None
            if not isinstance(label, str) or not label:
                raise ValueError(
                    f"Missing/empty candidate label for qid {qid!r} at {pool_path}:{line_no}"
                )
            if label in seen_labels:
                raise ValueError(
                    f"Duplicate candidate label {label!r} for qid {qid!r} at {pool_path}:{line_no}"
                )
            seen_labels.add(label)
        seen_qids.add(qid)
        rows.append(row)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-path", type=Path, default=DEFAULT_POOL_PATH)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: judge_runs/ for live runs, temp dir for --dry-run).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Codex model ID (e.g. gpt-5.4). Omit to use Codex CLI built-in default.",
    )
    parser.add_argument(
        "--reasoning-effort",
        default="medium",
        choices=["minimal", "low", "medium", "high", "xhigh"],
        help="Reasoning effort passed via -c model_reasoning_effort=...",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout-sec", type=int, default=180)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--codex-bin", default=None)
    parser.add_argument("--allow-mixed-meta", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate shuffling, masking, schema, and file I/O without calling Codex.",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if args.max_retries < 0:
        parser.error("--max-retries must be >= 0")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.timeout_sec <= 0:
        parser.error("--timeout-sec must be > 0")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be a non-empty list of unique integers")
    return args


def _append_jsonl_synced(path: Path, record: dict, chmod_mode: int | None = None) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    if chmod_mode is not None:
        try:
            path.chmod(chmod_mode)
        except OSError:
            pass


def main() -> None:
    args = parse_args()
    pool_path = args.pool_path.resolve()
    if not pool_path.exists():
        raise FileNotFoundError(f"Missing blind pool file: {pool_path}")

    pool_sha256 = sha256_file(pool_path)
    pool_rows = load_unique_pool_rows(pool_path)
    if args.limit is not None:
        pool_rows = pool_rows[: args.limit]

    if args.dry_run:
        codex_bin = ""
        codex_version = "dry-run"
    else:
        codex_bin = resolve_codex_binary(args.codex_bin)
        codex_version = get_codex_version(codex_bin)

    model_tag = safe_model_slug(args.model)
    dry_tmp_ctx = None
    if args.output_dir is not None:
        out_dir = args.output_dir.resolve()
    elif args.dry_run:
        dry_tmp_ctx = tempfile.TemporaryDirectory(prefix="codex_dry_run_")
        out_dir = Path(dry_tmp_ctx.name)
    else:
        out_dir = DEFAULT_OUTPUT_DIR.resolve()

    try:
        private_dir = out_dir / "private"
        raw_dir = out_dir / "raw_logs"
        out_dir.mkdir(parents=True, exist_ok=True)
        private_dir.mkdir(parents=True, exist_ok=True)
        raw_dir.mkdir(parents=True, exist_ok=True)
        try:
            private_dir.chmod(0o700)
        except OSError:
            pass

        prompt_sha256 = hashlib.sha256(JUDGE_PROMPT_TEMPLATE.encode("utf-8")).hexdigest()
        print(
            f"Codex Blind Judge | version={codex_version} | model={args.model or 'codex-default'} "
            f"| reasoning={args.reasoning_effort} | queries={len(pool_rows)} | seeds={args.seeds} "
            f"| out_dir={out_dir}"
        )

        total_failures = 0
        for seed in args.seeds:
            out_path = out_dir / f"{model_tag}_seed{seed}.jsonl"
            map_path = private_dir / f"{model_tag}_seed{seed}_map.jsonl"
            raw_path = raw_dir / f"{model_tag}_seed{seed}.raw.jsonl"

            expected_meta = {
                "seed": seed,
                "codex_version": codex_version,
                "requested_model": args.model or "codex-default",
                "reasoning_effort": args.reasoning_effort,
                "prompt_sha256": prompt_sha256,
                "pool_sha256": pool_sha256,
                "best_labels_policy": "all_max_grade",
            }
            if args.dry_run:
                completed_qids: set[str] = set()
                existing_maps: dict[str, dict[str, str]] = {}
            else:
                completed_qids, existing_maps = load_resume_state(
                    out_path,
                    map_path,
                    expected_meta,
                    args.allow_mixed_meta,
                    raw_path=raw_path,
                )

            pending = [r for r in pool_rows if str(r["qid"]) not in completed_qids]
            print(
                f"\n[seed={seed}] {len(completed_qids)} already completed, "
                f"{len(pending)} pending -> {out_path}"
            )
            if not pending:
                continue

            write_lock = threading.Lock()
            failures: list[tuple[str, str]] = []

            def _process_row(row: dict) -> tuple[str, dict | None, str | None]:
                qid = str(row["qid"])
                masked_query, shuffled_cands, new_to_orig, orig_to_new, mask_cnt = (
                    shuffle_and_mask_candidates(row, seed)
                )
                expected_labels = [c["label"] for c in shuffled_cands]

                retry_note = ""
                last_err = None
                for attempt in range(1, args.max_retries + 2):
                    prompt = build_prompt(qid, masked_query, shuffled_cands, retry_note)
                    if args.dry_run:
                        res = run_dry_mock(qid, expected_labels)
                    else:
                        try:
                            res = invoke_codex_once(
                                codex_bin=codex_bin,
                                prompt=prompt,
                                model=args.model,
                                reasoning_effort=args.reasoning_effort,
                                timeout_sec=args.timeout_sec,
                            )
                        except subprocess.TimeoutExpired:
                            res = {
                                "returncode": -1,
                                "elapsed_sec": float(args.timeout_sec),
                                "raw_response": "",
                                "stdout": "",
                                "stderr": f"Timed out after {args.timeout_sec}s",
                                "reported_model": None,
                                "event_errors": ["timeout"],
                                "fatal_errors": ["timeout"],
                            }

                    validated = None
                    warnings: list[str] = []
                    val_err = None
                    is_llm_validation_error = False

                    if res["returncode"] == 0 and not res["fatal_errors"] and res["raw_response"]:
                        try:
                            validated, warnings = validate_judge_response(
                                res["raw_response"], qid, expected_labels
                            )
                        except Exception as exc:
                            val_err = f"{type(exc).__name__}: {exc}"
                            is_llm_validation_error = True
                    else:
                        val_err = (
                            f"codex_rc={res['returncode']} "
                            f"fatal={res['fatal_errors']} "
                            f"errors={res['event_errors']} "
                            f"stderr={res['stderr'][:300]}"
                        )

                    raw_record = {
                        "qid": qid,
                        "seed": seed,
                        "attempt": attempt,
                        "ok": validated is not None,
                        "error": val_err,
                        "warnings": warnings,
                        "elapsed_sec": res["elapsed_sec"],
                        "returncode": res["returncode"],
                        "reported_model": res["reported_model"],
                        "event_errors": res["event_errors"],
                        "fatal_errors": res["fatal_errors"],
                        "raw_response": res["raw_response"],
                        "stdout": res["stdout"],
                        "stderr": res["stderr"],
                    }
                    with write_lock:
                        _append_jsonl_synced(raw_path, raw_record)

                    if validated is not None:
                        out_record = {
                            "qid": qid,
                            "seed": seed,
                            "dry_run": bool(args.dry_run),
                            "codex_version": codex_version,
                            "requested_model": args.model or "codex-default",
                            "reported_model": res["reported_model"],
                            "reasoning_effort": args.reasoning_effort,
                            "prompt_sha256": prompt_sha256,
                            "pool_sha256": pool_sha256,
                            "best_labels_policy": "all_max_grade",
                            "masked_arxiv_count": mask_cnt,
                            "attempts": attempt,
                            "elapsed_sec": res["elapsed_sec"],
                            "warnings": warnings,
                            "event_errors": res["event_errors"],
                            "grades": validated["grades"],
                            "best_labels": validated["best_labels"],
                        }
                        map_record = {
                            "qid": qid,
                            "seed": seed,
                            "new_to_orig_label": new_to_orig,
                            "orig_to_new_label": orig_to_new,
                        }
                        with write_lock:
                            prev_map = existing_maps.get(qid)
                            if prev_map is None:
                                _append_jsonl_synced(map_path, map_record, chmod_mode=0o600)
                                existing_maps[qid] = new_to_orig
                            elif prev_map != new_to_orig:
                                raise RuntimeError(
                                    f"Existing map mismatch for qid={qid}, seed={seed} in {map_path}"
                                )
                            _append_jsonl_synced(out_path, out_record)
                        return qid, out_record, None

                    last_err = val_err
                    # Only feed validation guidance back to the LLM when the LLM produced invalid JSON.
                    retry_note = val_err if is_llm_validation_error else ""

                return qid, None, last_err

            done_cnt = 0
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(_process_row, row) for row in pending]
                for fut in as_completed(futs):
                    done_cnt += 1
                    qid, out_rec, err = fut.result()
                    if out_rec is not None:
                        print(
                            f"  [seed={seed}] ({done_cnt}/{len(pending)}) {qid} "
                            f"ok in {out_rec['elapsed_sec']}s (attempts={out_rec['attempts']}, "
                            f"best={out_rec['best_labels']})"
                        )
                    else:
                        print(
                            f"  [seed={seed}] ({done_cnt}/{len(pending)}) {qid} FAILED: {err}",
                            file=sys.stderr,
                        )
                        failures.append((qid, err or "unknown"))

            if failures:
                total_failures += len(failures)
                print(
                    f"[seed={seed}] Completed with {len(failures)} failures "
                    f"(re-run the same command to resume): {[q for q, _ in failures]}",
                    file=sys.stderr,
                )

        if total_failures > 0:
            raise SystemExit(1)
    finally:
        if dry_tmp_ctx is not None:
            dry_tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
