"""Standalone, memory-mapped, SHA-256-pinned PISA BM25 backend.

Wraps the compiled C++ PISA CLI binaries (`parse_collection`, `invert`,
`create_wand_data`, `compress_inverted_index`, `evaluate_queries`, `queries`)
with strict path-safety guards, deterministic external<->internal doc-ID maps,
SHA-256 provenance manifests (`pisa_index.meta.json`), and honest separation of
PISA internal query latency vs. CLI subprocess overhead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
SEARCHIS_ROOT = Path("/home/rahul/searchis").resolve(strict=False)
LEGACY_ENGINE_LINK = REPO_ROOT / "legacy_engine"

DEFAULT_PISA_BIN_DIR = REPO_ROOT / "runs" / "pisa_build" / "bin"
DEFAULT_PISA_SRC_DIR = REPO_ROOT / "runs" / "pisa_src"

META_FILENAME = "pisa_index.meta.json"
DOC_IDS_FILENAME = "doc_ids.json"
STOPWORDS_EFFECTIVE_FILENAME = "stopwords.effective.txt"

# Standard 33 Lucene English function words (avoids Arcvester's aggressive domain-term list).
SIMPLER_STOPWORDS_LUCENE_33 = (
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "if",
    "in",
    "into",
    "is",
    "it",
    "no",
    "not",
    "of",
    "on",
    "or",
    "such",
    "that",
    "the",
    "their",
    "then",
    "there",
    "these",
    "they",
    "this",
    "to",
    "was",
    "will",
    "with",
)

VALID_MODES = ("concat", "dual")
VALID_TOKENIZER_MODES = ("pisa_default", "arcvester")
VALID_STEMMERS = ("porter2", "krovetz", "none")
VALID_ALGORITHMS = ("block_max_wand", "maxscore", "wand", "block_max_maxscore")

REQUIRED_BINARIES = (
    "parse_collection",
    "invert",
    "create_wand_data",
    "compress_inverted_index",
    "evaluate_queries",
)

FORBIDDEN_SYMLINK_RELPATHS = (
    ".venv",
    "legacy_engine",
    "data/raw",
    "data/processed",
    "data/beir",
    "data/judge_runs",
    "data/arcvester_bm25",
    "kaggle/beir_cache",
    "kaggle/beir_data",
    "kaggle/beir_embs",
    "kaggle/beir_results",
    "kaggle/qwen3_150k_embs",
    "kaggle/rankings",
)

_BATCH_MS_RE = re.compile(r"Time taken to process queries:\s*(\d+(?:\.\d+)?)ms")
_BATCH_PRINT_MS_RE = re.compile(
    r"Time taken to process queries with printing:\s*(\d+(?:\.\d+)?)ms"
)
_WS_RE = re.compile(r"\s+")


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def assert_safe_writable_dir(target_dir: str | Path) -> Path:
    """Refuses to write inside `/home/rahul/searchis` or through read-only symlinks."""
    raw_path = Path(os.path.abspath(os.fspath(target_dir)))
    resolved = raw_path.resolve(strict=False)

    if resolved == SEARCHIS_ROOT or _is_relative_to(resolved, SEARCHIS_ROOT):
        raise ValueError(
            f"Refusing to write to forbidden path inside {SEARCHIS_ROOT}: "
            f"{target_dir!r} resolves to {resolved}"
        )

    # Check if raw_path traverses any known read-only symlink under REPO_ROOT
    for rel in FORBIDDEN_SYMLINK_RELPATHS:
        forbidden = (REPO_ROOT / rel)
        if raw_path == forbidden or _is_relative_to(raw_path, forbidden):
            raise ValueError(
                f"Refusing to write through read-only path {forbidden}: {target_dir!r}"
            )
        # Also catch any symlink inside data/beir/*
        if rel == "data/beir" and _is_relative_to(raw_path, forbidden):
            raise ValueError(
                f"Refusing to write inside symlinked dataset path {forbidden}: {target_dir!r}"
            )

    # Walk ancestor chain to reject any symlink pointing into /home/rahul/searchis
    cur = raw_path
    while True:
        if cur.is_symlink():
            link_target = cur.resolve(strict=False)
            if link_target == SEARCHIS_ROOT or _is_relative_to(link_target, SEARCHIS_ROOT):
                raise ValueError(
                    f"Refusing to write through symlink {cur} -> {link_target} "
                    f"(inside {SEARCHIS_ROOT})"
                )
        if cur.parent == cur:
            break
        cur = cur.parent

    return resolved


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_doc_ids_sha256(doc_ids: list[str]) -> str:
    h = hashlib.sha256()
    for doc_id in doc_ids:
        h.update(str(doc_id).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def compute_corpus_sha256_from_mapping(corpus: Mapping[str, Mapping[str, str]]) -> str:
    """Fallback deterministic hash when corpus.jsonl path is not supplied."""
    h = hashlib.sha256()
    for doc_id, fields in corpus.items():
        title = fields.get("title") or ""
        text = fields.get("text") or ""
        row = json.dumps(
            {"_id": str(doc_id), "title": title, "text": text},
            ensure_ascii=False,
            sort_keys=True,
        )
        h.update(row.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _sanitize_single_line(text: str) -> str:
    if not text:
        return ""
    # Replace control chars/newlines/tabs with single spaces for PISA plaintext/query parsing
    cleaned = _WS_RE.sub(" ", text).strip()
    return cleaned


def _load_arcvester_tokenizer() -> Callable[[str], list[str]]:
    if LEGACY_ENGINE_LINK.exists():
        legacy_parent = str(LEGACY_ENGINE_LINK.resolve().parent)
        if legacy_parent not in sys.path:
            sys.path.append(legacy_parent)
    from core_engine.tokenizer import tokenizer as arc_tokenizer  # noqa: PLC0415

    return arc_tokenizer


def _get_pisa_git_sha(bin_dir: Path) -> str:
    # Infer sibling pisa_src next to pisa_build/bin when possible
    candidates = [DEFAULT_PISA_SRC_DIR]
    if bin_dir.name == "bin" and bin_dir.parent.name.endswith("_build"):
        src_cand = bin_dir.parent.parent / bin_dir.parent.name.replace("_build", "_src")
        candidates.insert(0, src_cand)
    for src in candidates:
        if (src / ".git").exists():
            try:
                out = subprocess.check_output(
                    ["git", "-C", str(src), "rev-parse", "HEAD"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip()
                if out:
                    return out
            except (OSError, subprocess.CalledProcessError):
                pass
    return "unknown"


def _rusage_maxrss_mb(ru_maxrss: int) -> float:
    if sys.platform == "darwin":
        return round(ru_maxrss / (1024 * 1024), 2)
    return round(ru_maxrss / 1024.0, 2)


def _run_subprocess_measured(
    cmd: list[str],
    *,
    stdin_path: Path | None = None,
    stdout_path: Path | None = None,
    stderr_path: Path | None = None,
) -> tuple[float, float, int]:
    """Runs a subprocess with file redirection and `os.wait4` for exact child peak RSS.

    Returns `(wall_ms, peak_rss_mb, returncode)`.
    """
    t0 = time.perf_counter()
    stdin_f = open(stdin_path, "rb") if stdin_path is not None else subprocess.DEVNULL
    stdout_f = open(stdout_path, "wb") if stdout_path is not None else subprocess.DEVNULL
    stderr_f = open(stderr_path, "wb") if stderr_path is not None else subprocess.DEVNULL
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=stdin_f,
            stdout=stdout_f,
            stderr=stderr_f,
        )
        _, status, ru = os.wait4(proc.pid, 0)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        rc = os.waitstatus_to_exitcode(status)
        proc.returncode = rc
        rss_mb = _rusage_maxrss_mb(ru.ru_maxrss)
        return wall_ms, rss_mb, rc
    finally:
        if stdin_path is not None:
            stdin_f.close()
        if stdout_path is not None:
            stdout_f.close()
        if stderr_path is not None:
            stderr_f.close()


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            fp = Path(root) / name
            if fp.is_file() and not fp.is_symlink():
                total += fp.stat().st_size
    return total


def _serving_size_bytes(index_dir: Path, cfg: PisaConfig) -> int:
    """Computes only runtime query-serving bytes (excludes build-time fwd/inv files)."""
    wand_name = _wand_filename(cfg.k1, cfg.b)
    subs = [index_dir] if cfg.mode == "concat" else [index_dir / "title", index_dir / "abstract"]
    total = 0
    for sub in subs:
        for fname in (f"index.{cfg.encoding}", wand_name, "fwd.doclex", "fwd.termlex"):
            fp = sub / fname
            if fp.is_file() and not fp.is_symlink():
                total += fp.stat().st_size
    for fname in (DOC_IDS_FILENAME, META_FILENAME, STOPWORDS_EFFECTIVE_FILENAME):
        fp = index_dir / fname
        if fp.is_file() and not fp.is_symlink():
            total += fp.stat().st_size
    return total


def _wand_filename(k1: float, b: float) -> str:
    return f"wand_k1_{k1:.4f}_b_{b:.4f}.bmw"


def _sha256_lines(lines: list[str]) -> str:
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def resolve_stopwords_input(
    spec: str | Path | None,
) -> tuple[str | None, list[str], str | None]:
    """Resolves `None`/`'none'`, `'lucene33'`, or a file path into `(name, words, source_sha256)`."""
    if spec is None:
        return None, [], None
    raw = str(spec).strip()
    if not raw or raw.lower() == "none":
        return None, [], None
    if raw.lower() == "lucene33":
        words = list(SIMPLER_STOPWORDS_LUCENE_33)
        return "lucene33", words, _sha256_lines(words)
    sw_path = Path(raw)
    if not sw_path.is_file():
        raise FileNotFoundError(f"Stopwords file not found: {sw_path}")
    words = [
        line.strip()
        for line in sw_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not words:
        raise ValueError(f"Stopwords file is empty: {sw_path}")
    return sw_path.name, words, sha256_file(sw_path)


def stem_stopwords_via_pisa(
    words: list[str],
    *,
    bin_dir: Path,
    tokenizer_mode: str,
    stemmer: str,
) -> list[str]:
    """Runs words through PISA's own `parse_collection` pipeline so StopWordRemover matches."""
    if tokenizer_mode != "pisa_default":
        raise ValueError(
            "Stopword files are only supported with tokenizer_mode='pisa_default' "
            "(arcvester tokenizer already applies its own stopword removal)."
        )
    if not words:
        return []
    with tempfile.TemporaryDirectory(prefix="pisa_sw_") as tmp:
        tdir = Path(tmp)
        col_path = tdir / "words.txt"
        col_path.write_text(
            "".join(f"{i} {_sanitize_single_line(w)}\n" for i, w in enumerate(words)),
            encoding="utf-8",
        )
        fwd_base = tdir / "fwd"
        stderr_log = tdir / "sw.err"
        cmd = [
            str(bin_dir / "parse_collection"),
            "-o",
            str(fwd_base),
            "-f",
            "plaintext",
            "-j",
            "1",
            "-L",
            "err",
            *_analyzer_args(tokenizer_mode, stemmer),
        ]
        _, _, rc = _run_subprocess_measured(
            cmd, stdin_path=col_path, stderr_path=stderr_log
        )
        if rc != 0:
            err = stderr_log.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"Failed to stem stopwords via PISA (rc={rc}): {err}")
        terms_path = tdir / "fwd.terms"
        if not terms_path.exists():
            raise RuntimeError("PISA parse_collection did not produce fwd.terms for stopwords.")
        stemmed = sorted(
            {
                line.strip()
                for line in terms_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
        )
        if not stemmed:
            raise ValueError("Stopword list became empty after PISA tokenization/stemming.")
        return stemmed


def _analyzer_args(
    tokenizer_mode: str,
    stemmer: str,
    *,
    stopwords_file: Path | None = None,
) -> list[str]:
    if tokenizer_mode == "arcvester":
        return ["--tokenizer", "whitespace"]
    if tokenizer_mode != "pisa_default":
        raise ValueError(f"Unsupported tokenizer_mode: {tokenizer_mode!r}")
    args = ["--tokenizer", "english", "-F", "lowercase"]
    if stemmer == "porter2":
        args.extend(["-F", "porter2"])
    elif stemmer == "krovetz":
        args.extend(["-F", "krovetz"])
    elif stemmer == "none":
        pass
    else:
        raise ValueError(f"Unsupported stemmer: {stemmer!r}")
    if stopwords_file is not None:
        args.extend(["--stopwords", str(stopwords_file)])
    return args


def _check_binaries(bin_dir: Path, *, require_queries_bin: bool = False) -> None:
    if not bin_dir.exists():
        raise FileNotFoundError(
            f"PISA bin directory not found: {bin_dir}. Build PISA first under runs/pisa_build."
        )
    needed = list(REQUIRED_BINARIES)
    if require_queries_bin:
        needed.append("queries")
    missing = [b for b in needed if not (bin_dir / b).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing PISA binaries in {bin_dir}: {', '.join(missing)}"
        )


def _format_doc_for_concat(
    doc: Mapping[str, str],
    *,
    title_repeat: int,
    arc_tok: Callable[[str], list[str]] | None,
) -> str:
    title = doc.get("title") or ""
    text = doc.get("text") or ""
    if arc_tok is not None:
        t_toks = arc_tok(title) if title else []
        a_toks = arc_tok(text) if text else []
        parts = t_toks * title_repeat + a_toks
        return " ".join(parts)
    title_clean = _sanitize_single_line(title)
    text_clean = _sanitize_single_line(text)
    parts: list[str] = []
    if title_clean:
        parts.extend([title_clean] * title_repeat)
    if text_clean:
        parts.append(text_clean)
    return " ".join(parts)


def _format_field_text(
    text: str,
    *,
    arc_tok: Callable[[str], list[str]] | None,
) -> str:
    if arc_tok is not None:
        return " ".join(arc_tok(text)) if text else ""
    return _sanitize_single_line(text)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@dataclass(frozen=True)
class PisaConfig:
    mode: str = "concat"
    title_repeat: int = 1
    title_weight: float = 1.5
    abstract_weight: float = 1.0
    tokenizer_mode: str = "pisa_default"
    stemmer: str = "porter2"
    encoding: str = "block_simdbp"
    algorithm: str = "block_max_wand"
    k1: float = 1.50
    b: float = 0.80
    block_size: int = 64
    threads: int = 1
    stopwords_name: str | None = None
    stopwords_sha256: str | None = None
    stopwords_source_sha256: str | None = None
    stopwords_count: int = 0

    def validate(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got {self.mode!r}")
        if self.title_repeat < 1:
            raise ValueError(f"title_repeat must be >= 1, got {self.title_repeat}")
        if self.tokenizer_mode not in VALID_TOKENIZER_MODES:
            raise ValueError(
                f"tokenizer_mode must be one of {VALID_TOKENIZER_MODES}, got {self.tokenizer_mode!r}"
            )
        if self.stemmer not in VALID_STEMMERS:
            raise ValueError(
                f"stemmer must be one of {VALID_STEMMERS}, got {self.stemmer!r}"
            )
        if self.algorithm not in VALID_ALGORITHMS:
            raise ValueError(
                f"algorithm must be one of {VALID_ALGORITHMS}, got {self.algorithm!r}"
            )
        if not math.isfinite(self.k1) or self.k1 < 0:
            raise ValueError(f"k1 must be finite and >= 0, got {self.k1}")
        if not math.isfinite(self.b) or not (0.0 <= self.b <= 1.0):
            raise ValueError(f"b must be in [0, 1], got {self.b}")
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")
        if self.threads < 1:
            raise ValueError(f"threads must be >= 1, got {self.threads}")


def _effective_stemmer(tokenizer_mode: str, stemmer: str) -> str:
    return "arcvester_custom" if tokenizer_mode == "arcvester" else stemmer


def _build_single_index(
    *,
    sub_dir: Path,
    lines: list[str],
    bin_dir: Path,
    cfg: PisaConfig,
    stopwords_file: Path | None = None,
    rebuild_wand_only: bool = False,
) -> dict[str, Any]:
    """Builds a single PISA index in `sub_dir` and returns build timings/RSS."""
    sub_dir.mkdir(parents=True, exist_ok=True)
    fwd_base = sub_dir / "fwd"
    inv_base = sub_dir / "inv"
    idx_file = sub_dir / f"index.{cfg.encoding}"
    wand_file = sub_dir / _wand_filename(cfg.k1, cfg.b)

    total_build_sec = 0.0
    peak_rss = 0.0
    stage_timings_ms: dict[str, float] = {}

    if not rebuild_wand_only:
        with tempfile.TemporaryDirectory(prefix="pisa_build_") as tmp:
            collection_path = Path(tmp) / "collection.txt"
            with open(collection_path, "w", encoding="utf-8") as f:
                for i, text in enumerate(lines):
                    f.write(f"{i} {text}\n")

            stderr_log = Path(tmp) / "stage.err"

            # 1. parse_collection
            cmd_parse = [
                str(bin_dir / "parse_collection"),
                "-o",
                str(fwd_base),
                "-f",
                "plaintext",
                "-j",
                str(cfg.threads),
                "-L",
                "err",
                *_analyzer_args(
                    cfg.tokenizer_mode, cfg.stemmer, stopwords_file=stopwords_file
                ),
            ]
            wall_ms, rss_mb, rc = _run_subprocess_measured(
                cmd_parse, stdin_path=collection_path, stderr_path=stderr_log
            )
            if rc != 0:
                err = stderr_log.read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(f"parse_collection failed (rc={rc}): {err}")
            stage_timings_ms["parse_collection"] = round(wall_ms, 2)
            total_build_sec += wall_ms / 1000.0
            peak_rss = max(peak_rss, rss_mb)

            # 2. invert
            cmd_invert = [
                str(bin_dir / "invert"),
                "-i",
                str(fwd_base),
                "-o",
                str(inv_base),
                "-j",
                str(cfg.threads),
                "-L",
                "err",
            ]
            wall_ms, rss_mb, rc = _run_subprocess_measured(
                cmd_invert, stderr_path=stderr_log
            )
            if rc != 0:
                err = stderr_log.read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(f"invert failed (rc={rc}): {err}")
            stage_timings_ms["invert"] = round(wall_ms, 2)
            total_build_sec += wall_ms / 1000.0
            peak_rss = max(peak_rss, rss_mb)

            # 3. compress_inverted_index
            cmd_compress = [
                str(bin_dir / "compress_inverted_index"),
                "-c",
                str(inv_base),
                "-o",
                str(idx_file),
                "-e",
                cfg.encoding,
                "-L",
                "err",
            ]
            wall_ms, rss_mb, rc = _run_subprocess_measured(
                cmd_compress, stderr_path=stderr_log
            )
            if rc != 0:
                err = stderr_log.read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(f"compress_inverted_index failed (rc={rc}): {err}")
            stage_timings_ms["compress_inverted_index"] = round(wall_ms, 2)
            total_build_sec += wall_ms / 1000.0
            peak_rss = max(peak_rss, rss_mb)

    # 4. create_wand_data (always keyed by k1, b)
    with tempfile.TemporaryDirectory(prefix="pisa_wand_") as tmp:
        stderr_log = Path(tmp) / "wand.err"
        cmd_wand = [
            str(bin_dir / "create_wand_data"),
            "-c",
            str(inv_base),
            "-o",
            str(wand_file),
            "-b",
            str(cfg.block_size),
            "-s",
            "bm25",
            "--bm25-k1",
            f"{cfg.k1:.6f}",
            "--bm25-b",
            f"{cfg.b:.6f}",
            "-L",
            "err",
        ]
        wall_ms, rss_mb, rc = _run_subprocess_measured(
            cmd_wand, stderr_path=stderr_log
        )
        if rc != 0:
            err = stderr_log.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"create_wand_data failed (rc={rc}): {err}")
        stage_timings_ms["create_wand_data"] = round(wall_ms, 2)
        total_build_sec += wall_ms / 1000.0
        peak_rss = max(peak_rss, rss_mb)

    return {
        "build_sec": round(total_build_sec, 4),
        "build_peak_rss_mb": round(peak_rss, 2),
        "stage_timings_ms": stage_timings_ms,
        "index_file": str(idx_file),
        "wand_file": str(wand_file),
    }


def _expected_meta_fields(
    *,
    corpus_sha256: str,
    doc_ids_sha256: str,
    num_docs: int,
    cfg: PisaConfig,
) -> dict[str, Any]:
    return {
        "corpus_sha256": corpus_sha256,
        "doc_ids_sha256": doc_ids_sha256,
        "num_docs": num_docs,
        "mode": cfg.mode,
        "title_repeat": cfg.title_repeat,
        "tokenizer_mode": cfg.tokenizer_mode,
        "stemmer": _effective_stemmer(cfg.tokenizer_mode, cfg.stemmer),
        "encoding": cfg.encoding,
        "block_size": cfg.block_size,
        "stopwords_name": cfg.stopwords_name,
        "stopwords_sha256": cfg.stopwords_sha256,
        "stopwords_source_sha256": cfg.stopwords_source_sha256,
        "stopwords_count": cfg.stopwords_count,
        "k1": round(float(cfg.k1), 6),
        "b": round(float(cfg.b), 6),
    }


def _validate_meta(
    meta: dict[str, Any],
    *,
    expected_corpus_sha256: str | None = None,
    expected_doc_ids_sha256: str | None = None,
    expected_num_docs: int | None = None,
    cfg: PisaConfig | None = None,
    check_algorithm: bool = False,
) -> None:
    if not isinstance(meta, dict):
        raise ValueError("Invalid pisa_index.meta.json: expected JSON object.")
    if expected_corpus_sha256 is not None and meta.get("corpus_sha256") != expected_corpus_sha256:
        raise ValueError(
            f"Stale PISA index: corpus_sha256 mismatch "
            f"({meta.get('corpus_sha256')} != {expected_corpus_sha256})"
        )
    if expected_doc_ids_sha256 is not None and meta.get("doc_ids_sha256") != expected_doc_ids_sha256:
        raise ValueError(
            f"Stale PISA index: doc_ids_sha256 mismatch "
            f"({meta.get('doc_ids_sha256')} != {expected_doc_ids_sha256})"
        )
    if expected_num_docs is not None and meta.get("num_docs") != expected_num_docs:
        raise ValueError(
            f"Stale PISA index: num_docs mismatch ({meta.get('num_docs')} != {expected_num_docs})"
        )
    if cfg is not None:
        exp = _expected_meta_fields(
            corpus_sha256=meta.get("corpus_sha256", ""),
            doc_ids_sha256=meta.get("doc_ids_sha256", ""),
            num_docs=meta.get("num_docs", 0),
            cfg=cfg,
        )
        for key in (
            "mode",
            "title_repeat",
            "tokenizer_mode",
            "stemmer",
            "encoding",
            "block_size",
        ):
            if meta.get(key) != exp[key]:
                raise ValueError(
                    f"Stale PISA index: {key} mismatch ({meta.get(key)!r} != {exp[key]!r})"
                )
        if (meta.get("stopwords_sha256") or None) != (exp["stopwords_sha256"] or None):
            raise ValueError(
                f"Stale PISA index: stopwords_sha256 mismatch "
                f"({meta.get('stopwords_sha256')!r} != {exp['stopwords_sha256']!r})"
            )
        for fkey in ("k1", "b"):
            recorded = meta.get(fkey)
            if recorded is None or abs(float(recorded) - float(exp[fkey])) > 1e-6:
                raise ValueError(
                    f"Stale PISA index: {fkey} mismatch ({recorded!r} != {exp[fkey]!r})"
                )
        if cfg.mode == "dual":
            for wkey, wval in (
                ("title_weight", cfg.title_weight),
                ("abstract_weight", cfg.abstract_weight),
            ):
                recorded = meta.get(wkey)
                if recorded is not None and abs(float(recorded) - float(wval)) > 1e-6:
                    raise ValueError(
                        f"Stale PISA index: {wkey} mismatch ({recorded!r} != {wval!r})"
                    )
        if check_algorithm and meta.get("algorithm") != cfg.algorithm:
            raise ValueError(
                f"Stale PISA index: algorithm mismatch "
                f"({meta.get('algorithm')!r} != {cfg.algorithm!r})"
            )


def _index_artifacts_exist(index_dir: Path, cfg: PisaConfig) -> bool:
    wand_name = _wand_filename(cfg.k1, cfg.b)
    if cfg.mode == "concat":
        subs = [index_dir]
    else:
        subs = [index_dir / "title", index_dir / "abstract"]
    for sub in subs:
        for req in (
            sub / f"index.{cfg.encoding}",
            sub / wand_name,
            sub / "fwd.doclex",
            sub / "fwd.termlex",
        ):
            if not req.exists():
                return False
    return (index_dir / DOC_IDS_FILENAME).exists() and (index_dir / META_FILENAME).exists()


def _base_inv_artifacts_exist(index_dir: Path, cfg: PisaConfig) -> bool:
    subs = [index_dir] if cfg.mode == "concat" else [index_dir / "title", index_dir / "abstract"]
    for sub in subs:
        for req in (
            sub / "inv.docs",
            sub / "inv.freqs",
            sub / "inv.sizes",
            sub / f"index.{cfg.encoding}",
            sub / "fwd.doclex",
            sub / "fwd.termlex",
        ):
            if not req.exists():
                return False
    return (index_dir / DOC_IDS_FILENAME).exists()


def build_pisa_index(
    corpus: Mapping[str, Mapping[str, str]],
    index_dir: str | Path,
    *,
    corpus_sha256: str | None = None,
    bin_dir: str | Path = DEFAULT_PISA_BIN_DIR,
    mode: str = "concat",
    title_repeat: int = 1,
    title_weight: float = 1.5,
    abstract_weight: float = 1.0,
    tokenizer_mode: str = "pisa_default",
    stemmer: str = "porter2",
    encoding: str = "block_simdbp",
    algorithm: str = "block_max_wand",
    k1: float = 1.50,
    b: float = 0.80,
    block_size: int = 64,
    threads: int = 1,
    stopwords: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Builds (or validates and reuses) a standalone PISA index under `index_dir`.

    Raises `ValueError` loudly if an existing index manifest is stale/mismatched
    and `overwrite=False`. When `overwrite=True` and only `(k1, b)` changed,
    regenerates only the WAND layer over the existing inverted index.
    """
    safe_dir = assert_safe_writable_dir(index_dir)
    bin_path = Path(bin_dir)
    _check_binaries(bin_path)

    sw_name, sw_raw_words, sw_source_sha = resolve_stopwords_input(stopwords)
    sw_effective_words: list[str] = []
    sw_effective_sha: str | None = None
    if sw_raw_words:
        sw_effective_words = stem_stopwords_via_pisa(
            sw_raw_words,
            bin_dir=bin_path,
            tokenizer_mode=tokenizer_mode,
            stemmer=stemmer,
        )
        sw_effective_sha = _sha256_lines(sw_effective_words)

    cfg = PisaConfig(
        mode=mode,
        title_repeat=title_repeat,
        title_weight=title_weight,
        abstract_weight=abstract_weight,
        tokenizer_mode=tokenizer_mode,
        stemmer=stemmer,
        encoding=encoding,
        algorithm=algorithm,
        k1=k1,
        b=b,
        block_size=block_size,
        threads=threads,
        stopwords_name=sw_name,
        stopwords_sha256=sw_effective_sha,
        stopwords_source_sha256=sw_source_sha,
        stopwords_count=len(sw_effective_words),
    )
    cfg.validate()

    doc_ids = [str(d) for d in corpus.keys()]
    ids_sha = compute_doc_ids_sha256(doc_ids)
    c_sha = (
        corpus_sha256
        if corpus_sha256 is not None
        else compute_corpus_sha256_from_mapping(corpus)
    )
    meta_path = safe_dir / META_FILENAME

    # Existing manifest check
    rebuild_wand_only = False
    if meta_path.exists():
        try:
            existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            if not overwrite:
                raise ValueError(
                    f"Corrupt PISA metadata at {meta_path}: {exc}. Pass overwrite=True to rebuild."
                ) from exc
            existing_meta = None

        if isinstance(existing_meta, dict):
            try:
                _validate_meta(
                    existing_meta,
                    expected_corpus_sha256=c_sha,
                    expected_doc_ids_sha256=ids_sha,
                    expected_num_docs=len(doc_ids),
                    cfg=cfg,
                )
                if _index_artifacts_exist(safe_dir, cfg):
                    return {**existing_meta, "reused": True}
            except ValueError:
                if not overwrite:
                    raise
                # Check if ONLY (k1, b) (or algorithm/weights) changed so we can reuse inv/index
                same_base = (
                    existing_meta.get("corpus_sha256") == c_sha
                    and existing_meta.get("doc_ids_sha256") == ids_sha
                    and existing_meta.get("num_docs") == len(doc_ids)
                    and existing_meta.get("mode") == cfg.mode
                    and existing_meta.get("title_repeat") == cfg.title_repeat
                    and existing_meta.get("tokenizer_mode") == cfg.tokenizer_mode
                    and existing_meta.get("stemmer")
                    == _effective_stemmer(cfg.tokenizer_mode, cfg.stemmer)
                    and existing_meta.get("encoding") == cfg.encoding
                    and existing_meta.get("block_size") == cfg.block_size
                    and (existing_meta.get("stopwords_sha256") or None)
                    == (cfg.stopwords_sha256 or None)
                    and _base_inv_artifacts_exist(safe_dir, cfg)
                )
                if same_base:
                    rebuild_wand_only = True

    if safe_dir.exists() and overwrite and not rebuild_wand_only:
        shutil.rmtree(safe_dir)
    safe_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if not rebuild_wand_only:
        _write_json_atomic(safe_dir / DOC_IDS_FILENAME, {"doc_ids": doc_ids})

    stopwords_file: Path | None = None
    if sw_effective_words:
        stopwords_file = safe_dir / STOPWORDS_EFFECTIVE_FILENAME
        tmp_sw = stopwords_file.with_name(f".{stopwords_file.name}.tmp.{os.getpid()}")
        tmp_sw.write_text("\n".join(sw_effective_words) + "\n", encoding="utf-8")
        os.replace(tmp_sw, stopwords_file)

    arc_tok = _load_arcvester_tokenizer() if cfg.tokenizer_mode == "arcvester" else None
    prep_ms = (time.perf_counter() - t0) * 1000.0

    stage_info: dict[str, Any] = {}
    build_peak_rss = 0.0
    total_build_sec = prep_ms / 1000.0

    if cfg.mode == "concat":
        t_prep = time.perf_counter()
        if rebuild_wand_only:
            lines: list[str] = []
        else:
            lines = [
                _format_doc_for_concat(
                    corpus[d], title_repeat=cfg.title_repeat, arc_tok=arc_tok
                )
                for d in doc_ids
            ]
        prep_concat_ms = (time.perf_counter() - t_prep) * 1000.0
        res = _build_single_index(
            sub_dir=safe_dir,
            lines=lines,
            bin_dir=bin_path,
            cfg=cfg,
            stopwords_file=stopwords_file,
            rebuild_wand_only=rebuild_wand_only,
        )
        total_build_sec += (prep_concat_ms / 1000.0) + res["build_sec"]
        build_peak_rss = max(build_peak_rss, res["build_peak_rss_mb"])
        stage_info["concat"] = {
            "python_prep_ms": round(prep_concat_ms, 2),
            **res["stage_timings_ms"],
        }
    else:
        for field_name, field_key in (("title", "title"), ("abstract", "text")):
            t_prep = time.perf_counter()
            if rebuild_wand_only:
                lines = []
            else:
                lines = [
                    _format_field_text(corpus[d].get(field_key) or "", arc_tok=arc_tok)
                    for d in doc_ids
                ]
            prep_field_ms = (time.perf_counter() - t_prep) * 1000.0
            res = _build_single_index(
                sub_dir=safe_dir / field_name,
                lines=lines,
                bin_dir=bin_path,
                cfg=cfg,
                stopwords_file=stopwords_file,
                rebuild_wand_only=rebuild_wand_only,
            )
            total_build_sec += (prep_field_ms / 1000.0) + res["build_sec"]
            build_peak_rss = max(build_peak_rss, res["build_peak_rss_mb"])
            stage_info[field_name] = {
                "python_prep_ms": round(prep_field_ms, 2),
                **res["stage_timings_ms"],
            }

    disk_bytes = _dir_size_bytes(safe_dir)
    meta: dict[str, Any] = {
        **_expected_meta_fields(
            corpus_sha256=c_sha,
            doc_ids_sha256=ids_sha,
            num_docs=len(doc_ids),
            cfg=cfg,
        ),
        "algorithm": cfg.algorithm,
        "title_weight": float(cfg.title_weight) if cfg.mode == "dual" else None,
        "abstract_weight": float(cfg.abstract_weight) if cfg.mode == "dual" else None,
        "pisa_git_sha": _get_pisa_git_sha(bin_path),
        "build_sec": round(total_build_sec, 4),
        "build_peak_rss_mb": round(build_peak_rss, 2),
        "index_disk_bytes": disk_bytes,
        "index_size_mb": round(disk_bytes / (1024 * 1024), 2),
        "serving_disk_bytes": 0,
        "serving_size_mb": 0.0,
        "wand_rebuilt_only": rebuild_wand_only,
        "stages_ms": stage_info,
        "reused": False,
    }
    _write_json_atomic(meta_path, meta)
    disk_bytes = _dir_size_bytes(safe_dir)
    serving_bytes = _serving_size_bytes(safe_dir, cfg)
    meta["index_disk_bytes"] = disk_bytes
    meta["index_size_mb"] = round(disk_bytes / (1024 * 1024), 2)
    meta["serving_disk_bytes"] = serving_bytes
    meta["serving_size_mb"] = round(serving_bytes / (1024 * 1024), 2)
    _write_json_atomic(meta_path, meta)
    return meta


def _parse_trec_results(
    trec_path: Path,
    qid_map: dict[str, str],
    doc_ids: list[str],
) -> dict[str, list[tuple[str, float]]]:
    results: dict[str, list[tuple[str, float]]] = {ext_qid: [] for ext_qid in qid_map.values()}
    with open(trec_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            int_qid, _, int_doc_id_str, _, score_str = parts[:5]
            ext_qid = qid_map.get(int_qid)
            if ext_qid is None:
                continue
            doc_idx = int(int_doc_id_str)
            if 0 <= doc_idx < len(doc_ids):
                results[ext_qid].append((doc_ids[doc_idx], float(score_str)))
    return results


def _eval_single_index_batch(
    *,
    sub_dir: Path,
    queries_file: Path,
    qid_map: dict[str, str],
    doc_ids: list[str],
    bin_dir: Path,
    cfg: PisaConfig,
    top_k: int,
    measure_internal_latency: bool,
    latency_runs: int,
    stopwords_file: Path | None = None,
) -> tuple[dict[str, list[tuple[str, float]]], dict[str, Any]]:
    idx_file = sub_dir / f"index.{cfg.encoding}"
    wand_file = sub_dir / _wand_filename(cfg.k1, cfg.b)
    doclex = sub_dir / "fwd.doclex"
    termlex = sub_dir / "fwd.termlex"

    with tempfile.TemporaryDirectory(prefix="pisa_eval_") as tmp:
        trec_out = Path(tmp) / "run.trec"
        stderr_out = Path(tmp) / "eval.err"

        cmd = [
            str(bin_dir / "evaluate_queries"),
            "-e",
            cfg.encoding,
            "-i",
            str(idx_file),
            "-w",
            str(wand_file),
            "--documents",
            str(doclex),
            "--terms",
            str(termlex),
            "-q",
            str(queries_file),
            "-k",
            str(top_k),
            "-a",
            cfg.algorithm,
            "-s",
            "bm25",
            "--bm25-k1",
            f"{cfg.k1:.6f}",
            "--bm25-b",
            f"{cfg.b:.6f}",
            "-j",
            str(cfg.threads),
            "-L",
            "info",
            "-r",
            "pisa",
            *_analyzer_args(
                cfg.tokenizer_mode, cfg.stemmer, stopwords_file=stopwords_file
            ),
        ]
        wall_ms, peak_rss_mb, rc = _run_subprocess_measured(
            cmd, stdout_path=trec_out, stderr_path=stderr_out
        )
        stderr_text = stderr_out.read_text(encoding="utf-8", errors="replace")
        if rc != 0:
            raise RuntimeError(f"evaluate_queries failed (rc={rc}): {stderr_text}")

        hits = _parse_trec_results(trec_out, qid_map, doc_ids)

        m_batch = _BATCH_MS_RE.search(stderr_text)
        m_print = _BATCH_PRINT_MS_RE.search(stderr_text)
        internal_batch_ms = float(m_batch.group(1)) if m_batch else None
        internal_batch_with_print_ms = float(m_print.group(1)) if m_print else None
        startup_overhead_ms = (
            max(0.0, wall_ms - internal_batch_with_print_ms)
            if internal_batch_with_print_ms is not None
            else None
        )

        stats: dict[str, Any] = {
            "subprocess_wall_ms": round(wall_ms, 2),
            "internal_batch_ms": round(internal_batch_ms, 2) if internal_batch_ms is not None else None,
            "internal_batch_with_print_ms": (
                round(internal_batch_with_print_ms, 2)
                if internal_batch_with_print_ms is not None
                else None
            ),
            "subprocess_startup_overhead_ms": (
                round(startup_overhead_ms, 2) if startup_overhead_ms is not None else None
            ),
            "query_peak_rss_mb": round(peak_rss_mb, 2),
        }

        if measure_internal_latency and (bin_dir / "queries").exists() and qid_map:
            q_json_out = Path(tmp) / "queries_bench.json"
            q_err_out = Path(tmp) / "queries_bench.err"
            cmd_q = [
                str(bin_dir / "queries"),
                "-e",
                cfg.encoding,
                "-i",
                str(idx_file),
                "-w",
                str(wand_file),
                "--terms",
                str(termlex),
                "-q",
                str(queries_file),
                "-k",
                str(top_k),
                "-a",
                cfg.algorithm,
                "-s",
                "bm25",
                "--bm25-k1",
                f"{cfg.k1:.6f}",
                "--bm25-b",
                f"{cfg.b:.6f}",
                "--runs",
                str(latency_runs),
                "-L",
                "err",
                *_analyzer_args(
                    cfg.tokenizer_mode, cfg.stemmer, stopwords_file=stopwords_file
                ),
            ]
            _, q_rss_mb, q_rc = _run_subprocess_measured(
                cmd_q, stdout_path=q_json_out, stderr_path=q_err_out
            )
            if q_rc == 0:
                try:
                    bench = json.loads(q_json_out.read_text(encoding="utf-8"))
                    median_entry = next(
                        (
                            t
                            for t in bench.get("times", [])
                            if t.get("query_aggregation") == "median"
                        ),
                        None,
                    )
                    if median_entry is not None:
                        stats["internal_query_ms"] = {
                            "p50": round(float(median_entry["q50"]) / 1000.0, 4),
                            "p90": round(float(median_entry["q90"]) / 1000.0, 4),
                            "p95": round(float(median_entry["q95"]) / 1000.0, 4),
                            "p99": round(float(median_entry["q99"]) / 1000.0, 4),
                            "mean": round(float(median_entry["mean"]) / 1000.0, 4),
                            "runs": latency_runs,
                            "source": "pisa_queries_cli_median_us",
                        }
                        stats["query_peak_rss_mb"] = round(
                            max(stats["query_peak_rss_mb"], q_rss_mb), 2
                        )
                except (OSError, json.JSONDecodeError, KeyError, TypeError):
                    pass

        return hits, stats


class PisaBM25Searcher:
    """Memory-mapped PISA BM25 searcher backed by compiled CLI binaries."""

    def __init__(
        self,
        index_dir: str | Path,
        *,
        bin_dir: str | Path = DEFAULT_PISA_BIN_DIR,
        algorithm: str | None = None,
        title_weight: float | None = None,
        abstract_weight: float | None = None,
        threads: int = 1,
        expected_corpus_sha256: str | None = None,
        expected_doc_ids: list[str] | None = None,
        expected_config: dict[str, Any] | None = None,
    ) -> None:
        self.index_dir = Path(index_dir).resolve(strict=False)
        self.bin_dir = Path(bin_dir)
        _check_binaries(self.bin_dir)

        meta_path = self.index_dir / META_FILENAME
        doc_ids_path = self.index_dir / DOC_IDS_FILENAME
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing PISA metadata manifest: {meta_path}")
        if not doc_ids_path.exists():
            raise FileNotFoundError(f"Missing PISA doc_ids map: {doc_ids_path}")

        self.metadata: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        raw_doc_ids = json.loads(doc_ids_path.read_text(encoding="utf-8"))
        self.doc_ids: list[str] = [str(d) for d in raw_doc_ids["doc_ids"]]

        # Always verify internal doc_ids_sha256 integrity
        actual_ids_sha = compute_doc_ids_sha256(self.doc_ids)
        if self.metadata.get("doc_ids_sha256") != actual_ids_sha:
            raise ValueError(
                f"Corrupt PISA index: doc_ids.json SHA-256 mismatch against {META_FILENAME}"
            )

        self.cfg = PisaConfig(
            mode=self.metadata["mode"],
            title_repeat=int(self.metadata["title_repeat"]),
            title_weight=(
                float(title_weight)
                if title_weight is not None
                else float(self.metadata.get("title_weight") or 1.5)
            ),
            abstract_weight=(
                float(abstract_weight)
                if abstract_weight is not None
                else float(self.metadata.get("abstract_weight") or 1.0)
            ),
            tokenizer_mode=self.metadata["tokenizer_mode"],
            stemmer=(
                "porter2"
                if self.metadata["tokenizer_mode"] == "arcvester"
                else str(self.metadata["stemmer"])
            ),
            encoding=str(self.metadata["encoding"]),
            algorithm=(
                str(algorithm)
                if algorithm is not None
                else str(self.metadata.get("algorithm") or "block_max_wand")
            ),
            k1=float(self.metadata["k1"]),
            b=float(self.metadata["b"]),
            block_size=int(self.metadata.get("block_size", 64)),
            threads=int(threads),
            stopwords_name=self.metadata.get("stopwords_name"),
            stopwords_sha256=self.metadata.get("stopwords_sha256") or None,
            stopwords_source_sha256=self.metadata.get("stopwords_source_sha256") or None,
            stopwords_count=int(self.metadata.get("stopwords_count") or 0),
        )
        self.cfg.validate()

        self.stopwords_file: Path | None = None
        if self.cfg.stopwords_sha256 is not None:
            sw_path = self.index_dir / STOPWORDS_EFFECTIVE_FILENAME
            if not sw_path.is_file():
                raise FileNotFoundError(
                    f"Missing effective stopwords file for PISA index: {sw_path}"
                )
            sw_lines = [
                line.strip()
                for line in sw_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            actual_sw_sha = _sha256_lines(sw_lines)
            if actual_sw_sha != self.cfg.stopwords_sha256:
                raise ValueError(
                    f"Corrupt PISA index: {STOPWORDS_EFFECTIVE_FILENAME} SHA-256 mismatch "
                    f"({actual_sw_sha} != {self.cfg.stopwords_sha256})"
                )
            self.stopwords_file = sw_path

        if expected_corpus_sha256 is not None:
            _validate_meta(
                self.metadata,
                expected_corpus_sha256=expected_corpus_sha256,
            )
        if expected_doc_ids is not None:
            _validate_meta(
                self.metadata,
                expected_doc_ids_sha256=compute_doc_ids_sha256(expected_doc_ids),
                expected_num_docs=len(expected_doc_ids),
            )
        if expected_config is not None:
            check_cfg = PisaConfig(
                mode=expected_config.get("mode", self.cfg.mode),
                title_repeat=expected_config.get("title_repeat", self.cfg.title_repeat),
                title_weight=expected_config.get("title_weight", self.cfg.title_weight),
                abstract_weight=expected_config.get(
                    "abstract_weight", self.cfg.abstract_weight
                ),
                tokenizer_mode=expected_config.get(
                    "tokenizer_mode", self.cfg.tokenizer_mode
                ),
                stemmer=expected_config.get("stemmer", self.cfg.stemmer),
                encoding=expected_config.get("encoding", self.cfg.encoding),
                algorithm=expected_config.get("algorithm", self.cfg.algorithm),
                k1=expected_config.get("k1", self.cfg.k1),
                b=expected_config.get("b", self.cfg.b),
                block_size=expected_config.get("block_size", self.cfg.block_size),
                threads=self.cfg.threads,
                stopwords_name=expected_config.get(
                    "stopwords_name", self.cfg.stopwords_name
                ),
                stopwords_sha256=expected_config.get(
                    "stopwords_sha256", self.cfg.stopwords_sha256
                ),
                stopwords_source_sha256=expected_config.get(
                    "stopwords_source_sha256", self.cfg.stopwords_source_sha256
                ),
                stopwords_count=expected_config.get(
                    "stopwords_count", self.cfg.stopwords_count
                ),
            )
            _validate_meta(self.metadata, cfg=check_cfg)

        if not _index_artifacts_exist(self.index_dir, self.cfg):
            raise FileNotFoundError(
                f"Incomplete PISA index artifacts under {self.index_dir} for config {asdict(self.cfg)}"
            )

        self.disk_bytes: int = _dir_size_bytes(self.index_dir)
        self.serving_disk_bytes: int = _serving_size_bytes(self.index_dir, self.cfg)
        self._arc_tok: Callable[[str], list[str]] | None = (
            _load_arcvester_tokenizer()
            if self.cfg.tokenizer_mode == "arcvester"
            else None
        )
        self.last_stats: dict[str, Any] = {}

    def _prepare_query_file(
        self, queries: Mapping[str, str], out_path: Path
    ) -> tuple[dict[str, str], list[str]]:
        qid_map: dict[str, str] = {}
        empty_qids: list[str] = []
        with open(out_path, "w", encoding="utf-8") as f:
            idx = 0
            for ext_qid, raw_text in queries.items():
                if self._arc_tok is not None:
                    q_text = " ".join(self._arc_tok(raw_text or ""))
                else:
                    q_text = _sanitize_single_line(raw_text or "")
                if not q_text:
                    empty_qids.append(str(ext_qid))
                    continue
                int_qid = str(idx)
                idx += 1
                qid_map[int_qid] = str(ext_qid)
                f.write(f"{int_qid}:{q_text}\n")
        return qid_map, empty_qids

    def batch_search(
        self,
        queries: Mapping[str, str],
        *,
        top_k: int = 100,
        measure_internal_latency: bool = True,
        latency_runs: int = 3,
    ) -> tuple[dict[str, list[tuple[str, float]]], dict[str, Any]]:
        """Executes all queries in one batch invocation per sub-index.

        Returns `(results_by_qid, latency_and_rss_stats)`.
        """
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        all_results: dict[str, list[tuple[str, float]]] = {
            str(qid): [] for qid in queries.keys()
        }
        if not queries:
            stats = {
                "num_queries": 0,
                "num_empty_queries": 0,
                "subprocess_wall_ms": 0.0,
                "internal_batch_ms": 0.0,
                "subprocess_startup_overhead_ms": 0.0,
                "query_peak_rss_mb": 0.0,
            }
            self.last_stats = stats
            return all_results, stats

        with tempfile.TemporaryDirectory(prefix="pisa_q_") as tmp:
            q_file = Path(tmp) / "queries.txt"
            qid_map, empty_qids = self._prepare_query_file(queries, q_file)

            if not qid_map:
                stats = {
                    "num_queries": len(queries),
                    "num_empty_queries": len(empty_qids),
                    "subprocess_wall_ms": 0.0,
                    "internal_batch_ms": 0.0,
                    "subprocess_startup_overhead_ms": 0.0,
                    "query_peak_rss_mb": 0.0,
                }
                self.last_stats = stats
                return all_results, stats

            if self.cfg.mode == "concat":
                hits, sub_stats = _eval_single_index_batch(
                    sub_dir=self.index_dir,
                    queries_file=q_file,
                    qid_map=qid_map,
                    doc_ids=self.doc_ids,
                    bin_dir=self.bin_dir,
                    cfg=self.cfg,
                    top_k=top_k,
                    measure_internal_latency=measure_internal_latency,
                    latency_runs=latency_runs,
                    stopwords_file=self.stopwords_file,
                )
                for qid, hlist in hits.items():
                    all_results[qid] = hlist
                stats = {
                    "num_queries": len(queries),
                    "num_nonempty_queries": len(qid_map),
                    "num_empty_queries": len(empty_qids),
                    **sub_stats,
                }
            else:
                depth = max(top_k * 5, 500)
                t_hits, t_stats = _eval_single_index_batch(
                    sub_dir=self.index_dir / "title",
                    queries_file=q_file,
                    qid_map=qid_map,
                    doc_ids=self.doc_ids,
                    bin_dir=self.bin_dir,
                    cfg=self.cfg,
                    top_k=depth,
                    measure_internal_latency=measure_internal_latency,
                    latency_runs=latency_runs,
                    stopwords_file=self.stopwords_file,
                )
                a_hits, a_stats = _eval_single_index_batch(
                    sub_dir=self.index_dir / "abstract",
                    queries_file=q_file,
                    qid_map=qid_map,
                    doc_ids=self.doc_ids,
                    bin_dir=self.bin_dir,
                    cfg=self.cfg,
                    top_k=depth,
                    measure_internal_latency=measure_internal_latency,
                    latency_runs=latency_runs,
                    stopwords_file=self.stopwords_file,
                )
                t_fuse0 = time.perf_counter()
                w_t = self.cfg.title_weight
                w_a = self.cfg.abstract_weight
                for qid in qid_map.values():
                    combined: dict[str, float] = {}
                    for doc_id, s in t_hits.get(qid, []):
                        combined[doc_id] = combined.get(doc_id, 0.0) + w_t * s
                    for doc_id, s in a_hits.get(qid, []):
                        combined[doc_id] = combined.get(doc_id, 0.0) + w_a * s
                    ranked = sorted(
                        combined.items(), key=lambda item: (-item[1], item[0])
                    )[:top_k]
                    all_results[qid] = ranked
                fuse_ms = (time.perf_counter() - t_fuse0) * 1000.0

                def _sum_opt(k: str) -> float | None:
                    va = t_stats.get(k)
                    vb = a_stats.get(k)
                    if va is None or vb is None:
                        return None
                    return round(float(va) + float(vb), 2)

                stats = {
                    "num_queries": len(queries),
                    "num_nonempty_queries": len(qid_map),
                    "num_empty_queries": len(empty_qids),
                    "dual_candidate_depth": depth,
                    "dual_fuse_ms": round(fuse_ms, 2),
                    "subprocess_wall_ms": round(
                        t_stats["subprocess_wall_ms"] + a_stats["subprocess_wall_ms"], 2
                    ),
                    "internal_batch_ms": _sum_opt("internal_batch_ms"),
                    "internal_batch_with_print_ms": _sum_opt(
                        "internal_batch_with_print_ms"
                    ),
                    "subprocess_startup_overhead_ms": _sum_opt(
                        "subprocess_startup_overhead_ms"
                    ),
                    "query_peak_rss_mb": round(
                        max(t_stats["query_peak_rss_mb"], a_stats["query_peak_rss_mb"]), 2
                    ),
                    "title_stats": t_stats,
                    "abstract_stats": a_stats,
                }
                if "internal_query_ms" in t_stats and "internal_query_ms" in a_stats:
                    tq = t_stats["internal_query_ms"]
                    aq = a_stats["internal_query_ms"]
                    stats["internal_query_ms"] = {
                        "p50": round(tq["p50"] + aq["p50"], 4),
                        "p90": round(tq["p90"] + aq["p90"], 4),
                        "p95": round(tq["p95"] + aq["p95"], 4),
                        "p99": round(tq["p99"] + aq["p99"], 4),
                        "mean": round(tq["mean"] + aq["mean"], 4),
                        "runs": latency_runs,
                        "source": "pisa_queries_cli_dual_sum_median_us",
                    }

        self.last_stats = stats
        return all_results, stats

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        measure_internal_latency: bool = False,
    ) -> list[tuple[str, float]]:
        res, _ = self.batch_search(
            {"q0": query},
            top_k=top_k,
            measure_internal_latency=measure_internal_latency,
        )
        return res["q0"]


def _load_beir_corpus(corpus_path: Path) -> dict[str, dict[str, str]]:
    corpus: dict[str, dict[str, str]] = {}
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            doc_id = str(row["_id"]).strip()
            corpus[doc_id] = {
                "title": (row.get("title") or "").strip(),
                "text": (row.get("text") or "").strip(),
            }
    return corpus


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build or query a standalone PISA BM25 index."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build a PISA index from BEIR corpus.jsonl")
    p_build.add_argument("--corpus", required=True, help="Path to corpus.jsonl")
    p_build.add_argument("--index-dir", required=True, help="Target index dir (under runs/)")
    p_build.add_argument("--bin-dir", default=str(DEFAULT_PISA_BIN_DIR))
    p_build.add_argument("--mode", choices=VALID_MODES, default="concat")
    p_build.add_argument("--title-repeat", type=int, default=1)
    p_build.add_argument("--title-weight", type=float, default=1.5)
    p_build.add_argument("--abstract-weight", type=float, default=1.0)
    p_build.add_argument("--tokenizer", choices=VALID_TOKENIZER_MODES, default="pisa_default")
    p_build.add_argument("--stemmer", choices=VALID_STEMMERS, default="porter2")
    p_build.add_argument("--encoding", default="block_simdbp")
    p_build.add_argument("--algorithm", choices=VALID_ALGORITHMS, default="block_max_wand")
    p_build.add_argument("--k1", type=float, default=1.50)
    p_build.add_argument("--b", type=float, default=0.80)
    p_build.add_argument("--block-size", type=int, default=64)
    p_build.add_argument("--threads", type=int, default=1)
    p_build.add_argument(
        "--stopwords",
        default=None,
        help="Optional stopwords: 'none', 'lucene33', or path to a UTF-8 stopword file.",
    )
    p_build.add_argument("--overwrite", action="store_true")

    p_search = sub.add_parser("search", help="Run a single query against a built PISA index")
    p_search.add_argument("--index-dir", required=True)
    p_search.add_argument("--bin-dir", default=str(DEFAULT_PISA_BIN_DIR))
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--top-k", type=int, default=10)
    p_search.add_argument("--algorithm", choices=VALID_ALGORITHMS, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "build":
        corpus_path = Path(args.corpus)
        corpus = _load_beir_corpus(corpus_path)
        meta = build_pisa_index(
            corpus,
            args.index_dir,
            corpus_sha256=sha256_file(corpus_path),
            bin_dir=args.bin_dir,
            mode=args.mode,
            title_repeat=args.title_repeat,
            title_weight=args.title_weight,
            abstract_weight=args.abstract_weight,
            tokenizer_mode=args.tokenizer,
            stemmer=args.stemmer,
            encoding=args.encoding,
            algorithm=args.algorithm,
            k1=args.k1,
            b=args.b,
            block_size=args.block_size,
            threads=args.threads,
            stopwords=args.stopwords,
            overwrite=args.overwrite,
        )
        print(json.dumps(meta, indent=2))
        return 0

    searcher = PisaBM25Searcher(
        args.index_dir, bin_dir=args.bin_dir, algorithm=args.algorithm
    )
    hits = searcher.search(args.query, top_k=args.top_k, measure_internal_latency=True)
    print(json.dumps({"hits": hits, "stats": searcher.last_stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
