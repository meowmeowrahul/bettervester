#!/usr/bin/env python3
"""Resumable, sharded corpus encoder aligned with eval/beir_harness.py.

Designed for Kaggle background sessions ("Save Version -> Save & Run All"):
  - Computes and pins the exact `corpus.jsonl` SHA-256 before encoding.
  - Reuses `eval/beir_harness.py` model initialization, document formatting
    (no prefix/prompt applied to documents), and L2 normalization.
  - Saves atomic fp16 shards to disk (`shards_<safe_model>/shard_00000.npy`, ...)
    so interrupted runs resume cleanly without losing completed work.
  - Merges shards into `<output_dir>/embs_<safe_model>.npy` (~300 MB fp16 for 150k
    Qwen3-0.6B vectors), `ids_<safe_model>.json` (preserving exact `corpus.jsonl`
    order), and `embs_<safe_model>.meta.json` so the next Kaggle session or
    `eval/beir_harness.py --emb-cache-dir` can attach and verify staleness directly.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.beir_harness import (  # noqa: E402
    doc_ids_sha256,
    encode_doc_texts_normalized,
    format_doc_text,
    get_model_cfg,
    init_dense_encoder,
    load_corpus_jsonl,
    sha256_file,
    validate_embedding_cache,
    write_embedding_metadata,
)


def _atomic_write_json(path: Path, payload: dict | list) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _atomic_write_npy(path: Path, arr: np.ndarray) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _shard_ranges(num_docs: int, shard_size: int) -> list[tuple[int, int, int]]:
    return [
        (idx, start, min(start + shard_size, num_docs))
        for idx, start in enumerate(range(0, num_docs, shard_size))
    ]


def _check_manifest_compatibility(
    manifest: dict,
    *,
    corpus_sha: str,
    ids_sha: str,
    num_docs: int,
    model_name: str,
    dtype_name: str,
    shard_size: int,
    max_seq_length: int,
    cfg: dict,
    source_desc: str,
) -> None:
    if not isinstance(manifest, dict) or not isinstance(manifest.get("completed_shards"), dict):
        raise RuntimeError(
            f"Corrupt or incomplete shard manifest ({source_desc}). "
            "Re-run with --overwrite to discard stale artifacts."
        )
    checks = [
        ("corpus_sha256", corpus_sha, "Corpus SHA-256 changed; stale shards must be redone"),
        ("doc_ids_sha256", ids_sha, "Document ID order/set changed; stale shards must be redone"),
        ("num_docs", num_docs, "Document count changed; stale shards must be redone"),
        ("model_name", model_name, "Model mismatch in existing shards"),
        ("dtype", dtype_name, "Dtype mismatch in existing shards"),
        ("shard_size", shard_size, "Shard size mismatch in existing shards"),
        ("max_seq_length", max_seq_length, "max_seq_length mismatch in existing shards"),
        ("doc_prefix", cfg["doc_prefix"], "doc_prefix mismatch in existing shards"),
        ("query_prefix", cfg["query_prefix"], "query_prefix mismatch in existing shards"),
        ("query_prompt_name", cfg["query_prompt_name"], "query_prompt_name mismatch in existing shards"),
        ("attn_implementation", cfg["attn_implementation"], "attn_implementation mismatch in existing shards"),
    ]
    for field, expected, msg in checks:
        actual = manifest.get(field)
        if actual != expected:
            raise RuntimeError(
                f"{msg} ({source_desc}: {field}={actual!r} != {expected!r}). "
                "Re-run with --overwrite to discard stale artifacts."
            )


def _is_valid_shard_file(
    shard_path: Path,
    *,
    start: int,
    end: int,
    expected_dim: int,
    np_dtype: np.dtype,
    shard_record: object,
) -> bool:
    if not shard_path.exists():
        return False
    if not isinstance(shard_record, dict):
        return False
    expected_rows = end - start
    if (
        shard_record.get("start") != start
        or shard_record.get("end") != end
        or shard_record.get("count") != expected_rows
    ):
        return False
    recorded_sha = shard_record.get("sha256")
    if not isinstance(recorded_sha, str) or not recorded_sha:
        return False
    if sha256_file(shard_path) != recorded_sha:
        return False
    try:
        arr = np.load(shard_path, mmap_mode="r")
        if arr.shape != (expected_rows, expected_dim) or arr.dtype != np_dtype:
            return False
        return bool(np.isfinite(arr).all())
    except Exception:
        return False


def merge_shards_to_final(
    *,
    ranges: list[tuple[int, int, int]],
    shards_dir: Path,
    embs_path: Path,
    ids_path: Path,
    meta_path: Path,
    doc_ids: list[str],
    num_docs: int,
    dimension: int,
    dtype_name: str,
    np_dtype: np.dtype,
    dataset_name: str,
    corpus_path: Path,
    corpus_sha: str,
    ids_sha: str,
    model_name: str,
    model_revision: str | None,
    cfg: dict,
    max_seq_length: int,
    shard_size: int,
    cleanup_shards: bool,
) -> None:
    """Streams shard .npy files into a single contiguous fp16/fp32 .npy via memmap."""
    tmp_embs_path = embs_path.with_name(f".{embs_path.name}.tmp.{os.getpid()}.npy")
    mm = None
    try:
        mm = np.lib.format.open_memmap(
            str(tmp_embs_path), mode="w+", dtype=np_dtype, shape=(num_docs, dimension)
        )
        for idx, start, end in ranges:
            shard_path = shards_dir / f"shard_{idx:05d}.npy"
            shard_arr = np.load(shard_path)
            if (
                shard_arr.shape != (end - start, dimension)
                or shard_arr.dtype != np_dtype
                or not np.isfinite(shard_arr).all()
            ):
                raise RuntimeError(
                    f"Corrupt shard {shard_path}: got shape={shard_arr.shape}, dtype={shard_arr.dtype}"
                )
            mm[start:end] = shard_arr
        mm.flush()
        del mm
        mm = None

        tmp_embs_sha = sha256_file(tmp_embs_path)
        tmp_ids_path = ids_path.with_name(f".{ids_path.name}.tmp.{os.getpid()}")
        tmp_ids_path.write_text(json.dumps(doc_ids), encoding="utf-8")
        os.replace(tmp_ids_path, ids_path)

        meta_payload = {
            "model_name": model_name,
            "model_revision": model_revision,
            "dataset": dataset_name,
            "corpus_filename": corpus_path.name,
            "corpus_path": str(corpus_path),
            "corpus_sha256": corpus_sha,
            "doc_ids_sha256": ids_sha,
            "num_docs": num_docs,
            "dimension": dimension,
            "dtype": dtype_name,
            "normalized": True,
            "l2_normalized_before_fp16_cast": dtype_name == "float16",
            "max_seq_length": max_seq_length,
            "doc_prefix": cfg["doc_prefix"],
            "query_prefix": cfg["query_prefix"],
            "query_prompt_name": cfg["query_prompt_name"],
            "attn_implementation": cfg["attn_implementation"],
            "shard_size": shard_size,
            "num_shards": len(ranges),
            "embs_filename": embs_path.name,
            "embs_sha256": tmp_embs_sha,
            "ids_filename": ids_path.name,
            "ids_sha256": sha256_file(ids_path),
        }
        write_embedding_metadata(meta_path, meta_payload)
        os.replace(tmp_embs_path, embs_path)
    except Exception:
        if mm is not None:
            del mm
        tmp_embs_path.unlink(missing_ok=True)
        raise

    # Final verification pass over merged artifacts
    verify_embs = np.load(embs_path, mmap_mode="r")
    verify_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    validate_embedding_cache(
        expected_doc_ids=doc_ids,
        corpus_sha256=corpus_sha,
        model_name=model_name,
        cfg=cfg,
        cached_ids=verify_ids,
        cached_shape=verify_embs.shape,
        meta=meta_payload,
        max_seq_length=max_seq_length,
        cached_dtype=verify_embs.dtype,
        emb_path=embs_path,
        ids_path=ids_path,
        require_meta=True,
        verify_embs_sha256=True,
    )
    if verify_embs.shape != (num_docs, dimension) or verify_embs.dtype != np_dtype:
        raise RuntimeError(
            f"Final merged shape/dtype mismatch: {verify_embs.shape}, {verify_embs.dtype}"
        )
    del verify_embs

    if cleanup_shards and shards_dir.exists():
        shutil.rmtree(shards_dir)


def run_sharded_encode(
    *,
    corpus_path: Path,
    output_dir: Path,
    dataset_name: str,
    model_name: str,
    batch_size: int,
    shard_size: int,
    max_seq_length: int,
    dtype_name: str,
    max_shards: int | None = None,
    cleanup_shards: bool = False,
    overwrite: bool = False,
    kaggle_dataset_id: str | None = None,
    encoder_loader=None,
) -> Path | None:
    if not corpus_path.exists():
        raise FileNotFoundError(f"Missing corpus file: {corpus_path}")
    if batch_size < 1 or shard_size < 1 or max_seq_length < 1:
        raise ValueError("batch_size, shard_size, and max_seq_length must be positive")
    if max_shards is not None and max_shards < 1:
        raise ValueError("max_shards must be >= 1 when set")

    np_dtype = np.dtype(dtype_name)
    corpus_sha = sha256_file(corpus_path)
    corpus = load_corpus_jsonl(corpus_path)
    doc_ids = list(corpus.keys())
    num_docs = len(doc_ids)
    if num_docs == 0:
        raise ValueError(f"Corpus file is empty: {corpus_path}")
    ids_sha = doc_ids_sha256(doc_ids)
    cfg = get_model_cfg(model_name)

    output_dir.mkdir(parents=True, exist_ok=True)
    safe_model = model_name.replace("/", "__")
    embs_path = output_dir / f"embs_{safe_model}.npy"
    ids_path = output_dir / f"ids_{safe_model}.json"
    meta_path = output_dir / f"embs_{safe_model}.meta.json"
    shards_dir = output_dir / f"shards_{safe_model}"
    shard_manifest_path = shards_dir / "manifest.json"

    print(
        f"Corpus: {corpus_path} ({num_docs:,} docs, sha256={corpus_sha[:12]}...) | "
        f"model={model_name} | dtype={dtype_name} | doc_prefix={cfg['doc_prefix']!r} | "
        f"query_prompt_name={cfg['query_prompt_name']!r}"
    )

    if overwrite:
        for p in (embs_path, ids_path, meta_path):
            p.unlink(missing_ok=True)
        if shards_dir.exists():
            shutil.rmtree(shards_dir)
    elif embs_path.exists():
        if not (ids_path.exists() and meta_path.exists()):
            raise RuntimeError(
                f"Incomplete final output in {output_dir} ({embs_path.name} missing ids/meta). "
                "Re-run with --overwrite to clean and rebuild."
            )
        existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        existing_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        existing_embs = np.load(embs_path, mmap_mode="r")
        validate_embedding_cache(
            expected_doc_ids=doc_ids,
            corpus_sha256=corpus_sha,
            model_name=model_name,
            cfg=cfg,
            cached_ids=existing_ids,
            cached_shape=existing_embs.shape,
            meta=existing_meta,
            max_seq_length=max_seq_length,
            cached_dtype=existing_embs.dtype,
            emb_path=embs_path,
            ids_path=ids_path,
            require_meta=True,
            verify_embs_sha256=True,
        )
        if existing_embs.dtype != np_dtype:
            raise RuntimeError(
                f"Existing merged embeddings dtype={existing_embs.dtype} != {dtype_name}. "
                "Pass --overwrite to rebuild."
            )
        del existing_embs
        if cleanup_shards and shards_dir.exists():
            shutil.rmtree(shards_dir)
        print(
            f"Verified existing complete output -> {embs_path} "
            f"({embs_path.stat().st_size / (1024 * 1024):.1f} MiB)"
        )
        if kaggle_dataset_id:
            _write_kaggle_metadata(output_dir, kaggle_dataset_id)
        return embs_path
    elif (ids_path.exists() or meta_path.exists()) and not shard_manifest_path.exists():
        raise RuntimeError(
            f"Orphan ids/meta files exist in {output_dir} without {embs_path.name} or shards manifest. "
            "Re-run with --overwrite to clean and rebuild."
        )

    ranges = _shard_ranges(num_docs, shard_size)
    expected_shard_names = {f"shard_{idx:05d}.npy" for idx, _, _ in ranges}
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_manifest: dict | None = None
    if shard_manifest_path.exists():
        try:
            shard_manifest = json.loads(shard_manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Corrupt shard manifest {shard_manifest_path}: {exc}. Pass --overwrite to rebuild."
            ) from exc
        _check_manifest_compatibility(
            shard_manifest,
            corpus_sha=corpus_sha,
            ids_sha=ids_sha,
            num_docs=num_docs,
            model_name=model_name,
            dtype_name=dtype_name,
            shard_size=shard_size,
            max_seq_length=max_seq_length,
            cfg=cfg,
            source_desc=str(shard_manifest_path),
        )
    else:
        # Never adopt unverified orphan shard files when manifest.json is missing
        for orphan in shards_dir.glob("shard_*.npy"):
            orphan.unlink(missing_ok=True)

    # Prune any extra shard files outside the expected shard indices
    for leftover in shards_dir.glob("shard_*.npy"):
        if leftover.name not in expected_shard_names:
            leftover.unlink(missing_ok=True)

    existing_dim = shard_manifest.get("dimension") if shard_manifest else None
    completed_map = (
        shard_manifest.get("completed_shards", {}) if shard_manifest else {}
    )
    missing_ranges: list[tuple[int, int, int]] = []
    if shard_manifest is not None and existing_dim is not None:
        for idx, start, end in ranges:
            rec = completed_map.get(str(idx))
            shard_path = shards_dir / f"shard_{idx:05d}.npy"
            if not _is_valid_shard_file(
                shard_path,
                start=start,
                end=end,
                expected_dim=int(existing_dim),
                np_dtype=np_dtype,
                shard_record=rec,
            ):
                missing_ranges.append((idx, start, end))
    else:
        missing_ranges = list(ranges)

    model_revision = shard_manifest.get("model_revision") if shard_manifest else None
    dimension = int(existing_dim) if existing_dim is not None else None

    if missing_ranges:
        loader = encoder_loader or init_dense_encoder
        model, loaded_cfg, device, runtime_dtype, resolved_rev = loader(
            model_name, max_seq_length=max_seq_length
        )
        cfg = loaded_cfg
        if shard_manifest is not None:
            _check_manifest_compatibility(
                shard_manifest,
                corpus_sha=corpus_sha,
                ids_sha=ids_sha,
                num_docs=num_docs,
                model_name=model_name,
                dtype_name=dtype_name,
                shard_size=shard_size,
                max_seq_length=max_seq_length,
                cfg=cfg,
                source_desc=str(shard_manifest_path),
            )
        model_revision = resolved_rev or model_revision
        model_dim = int(model.get_sentence_embedding_dimension())
        if dimension is not None and model_dim != dimension:
            raise RuntimeError(
                f"Model dimension changed ({dimension} -> {model_dim}); pass --overwrite."
            )
        dimension = model_dim

        if shard_manifest is None:
            shard_manifest = {
                "corpus_path": str(corpus_path),
                "corpus_sha256": corpus_sha,
                "doc_ids_sha256": ids_sha,
                "num_docs": num_docs,
                "dimension": dimension,
                "model_name": model_name,
                "model_revision": model_revision,
                "dtype": dtype_name,
                "shard_size": shard_size,
                "num_shards": len(ranges),
                "max_seq_length": max_seq_length,
                "doc_prefix": cfg["doc_prefix"],
                "query_prefix": cfg["query_prefix"],
                "query_prompt_name": cfg["query_prompt_name"],
                "attn_implementation": cfg["attn_implementation"],
                "completed_shards": {},
            }
        else:
            shard_manifest["model_revision"] = model_revision
            shard_manifest["dimension"] = dimension

        # Re-verify completed shards strictly using manifest SHA records; prune any unverified shard
        verified_completed: dict[str, dict] = {}
        final_missing: list[tuple[int, int, int]] = []
        for idx, start, end in ranges:
            shard_path = shards_dir / f"shard_{idx:05d}.npy"
            rec = shard_manifest.get("completed_shards", {}).get(str(idx))
            if _is_valid_shard_file(
                shard_path,
                start=start,
                end=end,
                expected_dim=dimension,
                np_dtype=np_dtype,
                shard_record=rec,
            ):
                verified_completed[str(idx)] = rec
            else:
                shard_path.unlink(missing_ok=True)
                final_missing.append((idx, start, end))
        shard_manifest["completed_shards"] = verified_completed
        _atomic_write_json(shard_manifest_path, shard_manifest)

        print(
            f"Encoding {len(final_missing)}/{len(ranges)} remaining shard(s) on "
            f"{device} (runtime={runtime_dtype}, saving={dtype_name}, shard_size={shard_size})..."
        )
        run_limit = final_missing[:max_shards] if max_shards is not None else final_missing
        try:
            for idx, start, end in run_limit:
                t0 = time.perf_counter()
                texts = [
                    format_doc_text(corpus[doc_id], cfg["doc_prefix"])
                    for doc_id in doc_ids[start:end]
                ]
                encoded_f32 = encode_doc_texts_normalized(
                    model, texts, batch_size=batch_size, show_progress_bar=False
                )
                if not np.isfinite(encoded_f32).all():
                    raise RuntimeError(f"Non-finite values in encoded shard {idx}")
                shard_arr = np.ascontiguousarray(encoded_f32.astype(np_dtype))
                shard_path = shards_dir / f"shard_{idx:05d}.npy"
                _atomic_write_npy(shard_path, shard_arr)
                shard_manifest["completed_shards"][str(idx)] = {
                    "filename": shard_path.name,
                    "start": start,
                    "end": end,
                    "count": end - start,
                    "sha256": sha256_file(shard_path),
                }
                _atomic_write_json(shard_manifest_path, shard_manifest)
                dt = time.perf_counter() - t0
                done_cnt = len(shard_manifest["completed_shards"])
                print(
                    f"  [shard {idx + 1}/{len(ranges)}] docs {start:,}..{end - 1:,} "
                    f"({dt:.1f}s) -> {shard_path.name} ({done_cnt}/{len(ranges)} complete)"
                )
                del encoded_f32, shard_arr, texts
                gc.collect()
        finally:
            del model
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    done_count = sum(
        1
        for idx, start, end in ranges
        if dimension is not None
        and shard_manifest is not None
        and _is_valid_shard_file(
            shards_dir / f"shard_{idx:05d}.npy",
            start=start,
            end=end,
            expected_dim=dimension,
            np_dtype=np_dtype,
            shard_record=shard_manifest.get("completed_shards", {}).get(str(idx)),
        )
    )
    if done_count < len(ranges):
        print(
            f"Paused cleanly after {done_count}/{len(ranges)} shards saved to {shards_dir}. "
            "Re-run the exact same command to resume."
        )
        return None

    assert dimension is not None
    print(f"Merging {len(ranges)} shards into {embs_path} ({dtype_name})...")
    merge_shards_to_final(
        ranges=ranges,
        shards_dir=shards_dir,
        embs_path=embs_path,
        ids_path=ids_path,
        meta_path=meta_path,
        doc_ids=doc_ids,
        num_docs=num_docs,
        dimension=dimension,
        dtype_name=dtype_name,
        np_dtype=np_dtype,
        dataset_name=dataset_name,
        corpus_path=corpus_path,
        corpus_sha=corpus_sha,
        ids_sha=ids_sha,
        model_name=model_name,
        model_revision=model_revision,
        cfg=cfg,
        max_seq_length=max_seq_length,
        shard_size=shard_size,
        cleanup_shards=cleanup_shards,
    )
    if kaggle_dataset_id:
        _write_kaggle_metadata(output_dir, kaggle_dataset_id)

    size_mb = embs_path.stat().st_size / (1024 * 1024)
    print(
        f"Done: {embs_path.name} ({num_docs:,} x {dimension}, {dtype_name}, {size_mb:.1f} MiB) | "
        f"corpus_sha256={corpus_sha}"
    )
    return embs_path


def _write_kaggle_metadata(output_dir: Path, dataset_id: str) -> None:
    slug_meta = {
        "title": dataset_id,
        "id": dataset_id,
        "licenses": [{"name": "CC0-1.0"}],
    }
    _atomic_write_json(output_dir / "dataset-metadata.json", slug_meta)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus-path",
        type=Path,
        default=None,
        help="Exact corpus.jsonl to encode (defaults to <cache-dir>/<dataset>/corpus.jsonl).",
    )
    parser.add_argument("--dataset", default="arxiv_silver_synth")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "data" / "beir")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for shards and merged files (defaults to <cache-dir>/<dataset>).",
    )
    parser.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--shard-size", type=int, default=10000)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--max-shards", type=int, default=None)
    parser.add_argument("--cleanup-shards", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--kaggle-dataset-id",
        default=None,
        help="Optional Kaggle dataset slug (e.g. meowmeowrahul/qwen3-150k-embs) to write dataset-metadata.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_dir = args.cache_dir.resolve()
    corpus_path = (
        args.corpus_path.resolve()
        if args.corpus_path is not None
        else (cache_dir / args.dataset / "corpus.jsonl").resolve()
    )
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else (cache_dir / args.dataset).resolve()
    )
    run_sharded_encode(
        corpus_path=corpus_path,
        output_dir=output_dir,
        dataset_name=args.dataset,
        model_name=args.model,
        batch_size=args.batch_size,
        shard_size=args.shard_size,
        max_seq_length=args.max_seq_length,
        dtype_name=args.dtype,
        max_shards=args.max_shards,
        cleanup_shards=args.cleanup_shards,
        overwrite=args.overwrite,
        kaggle_dataset_id=args.kaggle_dataset_id,
    )


if __name__ == "__main__":
    main()
