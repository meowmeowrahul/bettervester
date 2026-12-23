"""Unit tests for eval/fusion_sweep.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from eval import beir_harness, fusion_sweep  # noqa: E402


def _write_tiny_ds(ds_dir: Path) -> tuple[str, str, str, list[str]]:
    (ds_dir / "qrels").mkdir(parents=True, exist_ok=True)
    docs = [
        {"_id": "d1", "title": "Alpha", "text": "Quantum optics"},
        {"_id": "d2", "title": "Beta", "text": "Graph learning"},
        {"_id": "d3", "title": "Gamma", "text": "Sparse retrieval"},
    ]
    queries = [
        {"_id": "q1", "text": "alpha"},
        {"_id": "q2", "text": "beta"},
    ]
    (ds_dir / "corpus.jsonl").write_text(
        "\n".join(json.dumps(r) for r in docs) + "\n", encoding="utf-8"
    )
    (ds_dir / "queries.jsonl").write_text(
        "\n".join(json.dumps(r) for r in queries) + "\n", encoding="utf-8"
    )
    (ds_dir / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\nq2\td2\t1\n", encoding="utf-8"
    )
    return (
        beir_harness.sha256_file(ds_dir / "corpus.jsonl"),
        beir_harness.sha256_file(ds_dir / "queries.jsonl"),
        beir_harness.sha256_file(ds_dir / "qrels" / "test.tsv"),
        ["q1", "q2"],
    )


class TestFusionSweep(unittest.TestCase):
    def test_weighted_rrf_and_convex_minmax_math(self):
        b = [("d1", 10.0), ("d2", 5.0)]
        d = [("d2", 0.9), ("d3", 0.5)]
        # At 0.9/0.1, d2 (rank 2 BM25 + rank 1 dense) still edges d1 (rank 1 BM25 only)
        w_res_90 = fusion_sweep.weighted_rrf_fuse(b, d, w_bm25=0.9, w_dense=0.1, rrf_k=60, top_k=3)
        self.assertEqual(w_res_90[0], "d2")
        # At 0.99/0.01, heavy BM25 weight puts d1 ahead of d2
        w_res_99 = fusion_sweep.weighted_rrf_fuse(b, d, w_bm25=0.99, w_dense=0.01, rrf_k=60, top_k=3)
        self.assertEqual(w_res_99[0], "d1")
        # Constant-score list normalizes to 1.0 (above missing 0.0)
        c_res = fusion_sweep.convex_minmax_fuse(
            [("d1", 3.0)], [("d2", 0.8), ("d3", 0.2)], alpha_bm25=0.6, top_k=3
        )
        self.assertEqual(c_res[0], "d1")

    def test_sweep_runs_and_rejects_stale_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            c_sha, q_sha, qr_sha, qids = _write_tiny_ds(ds_dir)
            bm25_p = root / "bm25.json"
            dense_p = root / "dense.json"
            manifest_p = root / "manifest.json"
            out_p = root / "sweep.json"

            bm25_payload = {
                "dataset": "scifact",
                "arm": "pisa_bm25",
                "corpus_sha256": c_sha,
                "queries_sha256": q_sha,
                "qrels_sha256": qr_sha,
                "qids": qids,
                "top_k": 3,
                "rankings": {
                    "q1": [["d1", 8.0], ["d2", 3.0]],
                    "q2": [["d3", 7.0], ["d2", 2.0]],
                },
            }
            dense_payload = {
                "dataset": "scifact",
                "arm": "dense:test",
                "corpus_sha256": c_sha,
                "queries_sha256": q_sha,
                "qrels_sha256": qr_sha,
                "qids": qids,
                "top_k": 3,
                "rankings": {
                    "q1": [["d2", 0.9], ["d1", 0.7]],
                    "q2": [["d2", 0.95], ["d3", 0.4]],
                },
            }
            bm25_p.write_text(json.dumps(bm25_payload), encoding="utf-8")
            dense_p.write_text(json.dumps(dense_payload), encoding="utf-8")
            manifest_p.write_text(
                json.dumps(
                    {
                        "queries": {
                            "q1": {"overlap_bucket": "high", "style": "keyword"},
                            "q2": {"overlap_bucket": "low", "style": "vague"},
                        }
                    }
                ),
                encoding="utf-8",
            )

            report = fusion_sweep.run_fusion_sweep(
                dataset="scifact",
                bm25_rankings_path=bm25_p,
                dense_rankings_path=dense_p,
                output_json=out_p,
                dataset_dir=str(ds_dir),
                manifest_path=str(manifest_p),
                n_boot=200,
                n_perm=200,
            )
            self.assertEqual(len(report["arms"]), 12)  # 2 baselines + 1 rrf + 4 wrrf + 5 convex
            self.assertEqual(report["fdr_family_size"], 2 * 10 * 4)
            self.assertEqual(report["low_medium_fdr_family_size"], 2 * 10 * 4)
            self.assertIn("low+medium", report["arms"]["bm25_only"]["overlap_slices"])

            # Mutated corpus_sha256 must fail loudly
            bad = dict(dense_payload, corpus_sha256="0" * 64)
            bad_p = root / "bad_dense.json"
            bad_p.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                fusion_sweep.run_fusion_sweep(
                    dataset="scifact",
                    bm25_rankings_path=bm25_p,
                    dense_rankings_path=bad_p,
                    output_json=root / "bad_out.json",
                    dataset_dir=str(ds_dir),
                    n_boot=50,
                    n_perm=50,
                )


if __name__ == "__main__":
    unittest.main()
