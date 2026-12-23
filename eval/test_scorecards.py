"""Temp-directory unit tests for eval/beir_harness.py and eval/compare_scorecards.py."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from eval import beir_harness, compare_scorecards  # noqa: E402


EXPECTED_METRICS = (
    "ndcg@10",
    "recall@10",
    "recall@100",
    "mrr@10",
    "success@1",
    "success@5",
    "success@10",
)


def _write_tiny_beir(ds_dir: Path) -> tuple[str, str, str]:
    (ds_dir / "qrels").mkdir(parents=True, exist_ok=True)
    docs = [
        {"_id": "d1", "title": "Graph Neural Networks", "text": "message passing on molecular graphs"},
        {"_id": "d2", "title": "Sparse Retrieval", "text": "bm25 inverted index ranking algorithm"},
        {"_id": "d3", "title": "Diffusion Models", "text": "score matching generative image synthesis"},
        {"_id": "d4", "title": "Transformer Attention", "text": "self attention sequence modeling"},
        {"_id": "d5", "title": "Quantum Error Correction", "text": "surface code fault tolerant qubits"},
    ]
    queries = [
        {"_id": "q10", "text": "surface code quantum qubits"},
        {"_id": "q01", "text": "molecular graph message passing"},
        {"_id": "q05", "text": "bm25 inverted index ranking"},
        {"_id": "q03", "text": "generative diffusion score matching"},
    ]
    qrels_rows = [
        ("q10", "d5", 1),
        ("q01", "d1", 1),
        ("q01", "d4", 1),
        ("q05", "d2", 1),
        ("q03", "d3", 1),
    ]
    corpus_path = ds_dir / "corpus.jsonl"
    queries_path = ds_dir / "queries.jsonl"
    qrels_path = ds_dir / "qrels" / "test.tsv"
    corpus_path.write_text("\n".join(json.dumps(r) for r in docs) + "\n", encoding="utf-8")
    queries_path.write_text("\n".join(json.dumps(r) for r in queries) + "\n", encoding="utf-8")
    qrels_lines = ["query-id\tcorpus-id\tscore"] + [
        f"{q}\t{d}\t{s}" for q, d, s in qrels_rows
    ]
    qrels_path.write_text("\n".join(qrels_lines) + "\n", encoding="utf-8")
    return (
        beir_harness.sha256_file(corpus_path),
        beir_harness.sha256_file(queries_path),
        beir_harness.sha256_file(qrels_path),
    )


def _deterministic_fake_embs(n_rows: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.normal(size=(n_rows, dim)).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


class TestBeirHarnessAndCompare(unittest.TestCase):
    def _run_harness(
        self,
        *,
        ds_dir: Path,
        cache_dir: Path,
        results_dir: Path,
        model_name: str,
        seed: int,
        reranker: str | None = None,
    ) -> dict:
        dim = 8
        doc_embs = _deterministic_fake_embs(5, dim, seed=seed)

        def fake_init(name, max_seq_length=512):
            return object(), beir_harness.get_model_cfg(name), "cpu", "float32", "rev123"

        def fake_encode_docs(model, doc_texts, batch_size, show_progress_bar=False):
            return doc_embs

        def fake_encode_queries(model, queries, cfg):
            q_embs = {}
            lat = {}
            for i, qid in enumerate(queries.keys()):
                q_embs[qid] = doc_embs[i % len(doc_embs) : (i % len(doc_embs)) + 1].copy()
                lat[qid] = 1.0
            return q_embs, lat

        argv = [
            "beir_harness.py",
            "--dataset",
            "arxiv_silver_synth",
            "--dataset-dir",
            str(ds_dir),
            "--cache-dir",
            str(cache_dir),
            "--results-dir",
            str(results_dir),
            "--model",
            model_name,
            "--seed",
            "42",
        ]
        if reranker is not None:
            argv.extend(["--reranker", reranker, "--rerank-top-k", "3"])

        with mock.patch.object(sys, "argv", argv), mock.patch.object(
            beir_harness, "init_dense_encoder", side_effect=fake_init
        ), mock.patch.object(
            beir_harness, "encode_doc_texts_normalized", side_effect=fake_encode_docs
        ), mock.patch.object(
            beir_harness, "encode_query_texts_normalized", side_effect=fake_encode_queries
        ), mock.patch.object(
            beir_harness,
            "run_reranker_arm",
            return_value=(
                {
                    "q01": ["d4", "d1", "d2", "d3", "d5"],
                    "q03": ["d3", "d1", "d2", "d4", "d5"],
                    "q05": ["d1", "d2", "d3", "d4", "d5"],
                    "q10": ["d5", "d1", "d2", "d3", "d4"],
                },
                {"q01": 2.0, "q03": 2.0, "q05": 2.0, "q10": 2.0},
            ),
        ):
            beir_harness.main()

        safe_model = model_name.replace("/", "__")
        suffix = f"__rr_{reranker.replace('/', '__')}" if reranker else ""
        out_path = results_dir / f"beir_arxiv_silver_synth_{safe_model}{suffix}.json"
        return json.loads(out_path.read_text(encoding="utf-8"))

    def test_harness_schema_and_warm_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            cache_dir = root / "cache"
            results_dir = root / "results"
            corpus_sha, queries_sha, qrels_sha = _write_tiny_beir(ds_dir)

            sc1 = self._run_harness(
                ds_dir=ds_dir,
                cache_dir=cache_dir,
                results_dir=results_dir,
                model_name="BAAI/bge-small-en-v1.5",
                seed=7,
                reranker="fake/reranker",
            )
            self.assertEqual(sc1["qids"], ["q01", "q03", "q05", "q10"])
            self.assertEqual(sc1["corpus_sha256"], corpus_sha)
            self.assertEqual(sc1["queries_sha256"], queries_sha)
            self.assertEqual(sc1["qrels_sha256"], qrels_sha)

            expected_arms = [
                "arcvester_bm25",
                "dense:BAAI/bge-small-en-v1.5",
                "hybrid_rrf:BAAI/bge-small-en-v1.5",
                "hybrid+rerank:fake/reranker",
            ]
            for arm_name in expected_arms:
                self.assertIn(arm_name, sc1["arms"])
                pq = sc1["arms"][arm_name]["per_query"]
                for metric in EXPECTED_METRICS:
                    self.assertIn(metric, pq)
                    self.assertEqual(len(pq[metric]), len(sc1["qids"]))

            dense_entry = sc1["arms"]["dense:BAAI/bge-small-en-v1.5"]
            self.assertTrue(dense_entry["emb_cache_path"].endswith("embs_BAAI__bge-small-en-v1.5.npy"))
            self.assertEqual(len(dense_entry["embs_sha256"]), 64)

            s1 = sc1["paired_success1_deltas"]
            for key in (
                "dense_minus_bm25",
                "hybrid_minus_bm25",
                "hybrid_minus_dense",
                "rerank_minus_hybrid",
                "rerank_minus_dense",
            ):
                self.assertIn(key, s1)
            self.assertEqual(
                s1["dense_minus_bm25"],
                beir_harness.paired_delta_ci(
                    sc1["arms"]["arcvester_bm25"]["per_query"]["success@1"],
                    sc1["arms"]["dense:BAAI/bge-small-en-v1.5"]["per_query"]["success@1"],
                    seed=42,
                ),
            )
            self.assertEqual(
                s1["rerank_minus_hybrid"],
                beir_harness.paired_delta_ci(
                    sc1["arms"]["hybrid_rrf:BAAI/bge-small-en-v1.5"]["per_query"]["success@1"],
                    sc1["arms"]["hybrid+rerank:fake/reranker"]["per_query"]["success@1"],
                    seed=42,
                ),
            )
            self.assertEqual(
                s1["rerank_minus_dense"],
                beir_harness.paired_delta_ci(
                    sc1["arms"]["dense:BAAI/bge-small-en-v1.5"]["per_query"]["success@1"],
                    sc1["arms"]["hybrid+rerank:fake/reranker"]["per_query"]["success@1"],
                    seed=42,
                ),
            )

            # Warm cache run verifies encode_sec == 0.0 and index_sec == 0.0
            sc1_warm = self._run_harness(
                ds_dir=ds_dir,
                cache_dir=cache_dir,
                results_dir=results_dir,
                model_name="BAAI/bge-small-en-v1.5",
                seed=7,
            )
            self.assertEqual(sc1_warm["arms"]["arcvester_bm25"]["index_sec"], 0.0)
            self.assertEqual(sc1_warm["arms"]["dense:BAAI/bge-small-en-v1.5"]["encode_sec"], 0.0)
            self.assertEqual(
                sc1_warm["arms"]["dense:BAAI/bge-small-en-v1.5"]["embs_sha256"],
                dense_entry["embs_sha256"],
            )

    def test_compare_scorecards_exact_deltas_dedup_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            cache_dir = root / "cache"
            results_dir = root / "results"
            _write_tiny_beir(ds_dir)

            self._run_harness(
                ds_dir=ds_dir,
                cache_dir=cache_dir,
                results_dir=results_dir,
                model_name="BAAI/bge-small-en-v1.5",
                seed=11,
            )
            self._run_harness(
                ds_dir=ds_dir,
                cache_dir=cache_dir,
                results_dir=results_dir,
                model_name="Qwen/Qwen3-Embedding-0.6B",
                seed=29,
            )
            bge_path = results_dir / "beir_arxiv_silver_synth_BAAI__bge-small-en-v1.5.json"
            qwen_path = results_dir / "beir_arxiv_silver_synth_Qwen__Qwen3-Embedding-0.6B.json"
            out_matrix = root / "matrix.json"
            out_pair = root / "pair.json"

            # Summary matrix mode
            rc = compare_scorecards.main(
                [
                    "--scorecards",
                    str(bge_path),
                    str(qwen_path),
                    "--n-boot",
                    "500",
                    "--seed",
                    "123",
                    "--output-json",
                    str(out_matrix),
                ]
            )
            self.assertEqual(rc, 0)
            matrix = json.loads(out_matrix.read_text(encoding="utf-8"))
            self.assertEqual(
                list(matrix["arms"].keys()),
                [
                    "arcvester_bm25",
                    "dense:BAAI/bge-small-en-v1.5",
                    "hybrid_rrf:BAAI/bge-small-en-v1.5",
                    "dense:Qwen/Qwen3-Embedding-0.6B",
                    "hybrid_rrf:Qwen/Qwen3-Embedding-0.6B",
                ],
            )
            self.assertEqual(len(matrix["arms"]["arcvester_bm25"]["source_files"]), 2)

            bge_sc = json.loads(bge_path.read_text(encoding="utf-8"))
            qwen_sc = json.loads(qwen_path.read_text(encoding="utf-8"))
            hl = matrix["highlighted_comparison"]
            self.assertIsNotNone(hl)
            self.assertEqual(hl["arm_a"], "hybrid_rrf:BAAI/bge-small-en-v1.5")
            self.assertEqual(hl["arm_b"], "dense:Qwen/Qwen3-Embedding-0.6B")
            for metric in ("mrr@10", "ndcg@10", "success@1", "recall@100"):
                boot_seed = compare_scorecards.derived_seed(
                    123,
                    "pair_boot",
                    "hybrid_rrf:BAAI/bge-small-en-v1.5",
                    "dense:Qwen/Qwen3-Embedding-0.6B",
                    metric,
                )
                direct = beir_harness.paired_delta_ci(
                    bge_sc["arms"]["hybrid_rrf:BAAI/bge-small-en-v1.5"]["per_query"][metric],
                    qwen_sc["arms"]["dense:Qwen/Qwen3-Embedding-0.6B"]["per_query"][metric],
                    n_boot=500,
                    seed=boot_seed,
                )
                got = hl["metrics"][metric]
                self.assertEqual(got["delta"], direct["delta"])
                self.assertEqual(got["ci95"], direct["ci95"])
                self.assertEqual(got["includes_zero"], not direct["significant"])
                self.assertEqual(got["ci_method"], "bootstrap_pct")
                self.assertIn("p_perm", got)
                self.assertIn("q_bh", got)
                self.assertEqual(got["significant"], got["significant_fdr"])

            # Verify highlighted_comparison is NOT double-counted in BH-FDR family
            self.assertEqual(matrix["fdr_family_size"], len(matrix["pairs"]) * 4)
            self.assertEqual(matrix["provenance"]["fdr_family_size"], len(matrix["pairs"]) * 4)
            self.assertEqual(matrix["highlighted_comparison"], matrix["pairs"][0])
            # Shared-arm latency aggregated across both scorecards
            bm25_lat = matrix["arms"]["arcvester_bm25"]["latency_ms"]
            self.assertEqual(bm25_lat["n_runs"], 2)
            self.assertEqual(len(bm25_lat["per_run"]), 2)
            self.assertIn("p50_range", bm25_lat)
            self.assertIn("p95_range", bm25_lat)

            # Explicit --pair mode
            rc = compare_scorecards.main(
                [
                    "--pair",
                    f"{bge_path}:hybrid_rrf:BAAI/bge-small-en-v1.5",
                    f"{qwen_path}:dense:Qwen/Qwen3-Embedding-0.6B",
                    "--n-boot",
                    "500",
                    "--seed",
                    "123",
                    "--output-json",
                    str(out_pair),
                ]
            )
            self.assertEqual(rc, 0)
            pair_report = json.loads(out_pair.read_text(encoding="utf-8"))
            self.assertEqual(pair_report["fdr_family_size"], 4)
            self.assertEqual(
                pair_report["pairs"][0]["metrics"]["mrr@10"]["ci95"],
                hl["metrics"]["mrr@10"]["ci95"],
            )
            self.assertEqual(
                pair_report["pairs"][0]["metrics"]["mrr@10"]["p_perm"],
                hl["metrics"]["mrr@10"]["p_perm"],
            )

            # Mismatched qids, corpus_sha256, qrels_sha256, queries_sha256 must fail loudly
            bad_qids = json.loads(qwen_path.read_text(encoding="utf-8"))
            bad_qids["qids"] = list(reversed(bad_qids["qids"]))
            bad_qids_path = root / "bad_qids.json"
            bad_qids_path.write_text(json.dumps(bad_qids), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "qids order mismatch"):
                compare_scorecards.main(
                    ["--scorecards", str(bge_path), str(bad_qids_path)]
                )
            with self.assertRaisesRegex(ValueError, "qids order mismatch"):
                compare_scorecards.main(
                    [
                        "--scorecards",
                        str(bge_path),
                        str(bad_qids_path),
                        "--allow-mismatched-provenance",
                    ]
                )

            for field in ("corpus_sha256", "qrels_sha256", "queries_sha256"):
                bad = json.loads(qwen_path.read_text(encoding="utf-8"))
                bad[field] = "0" * 64
                bad_path = root / f"bad_{field}.json"
                bad_path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, field):
                    compare_scorecards.main(["--scorecards", str(bge_path), str(bad_path)])
                # Allowed only with explicit flag
                self.assertEqual(
                    compare_scorecards.main(
                        [
                            "--scorecards",
                            str(bge_path),
                            str(bad_path),
                            "--allow-mismatched-provenance",
                        ]
                    ),
                    0,
                )

            # Divergent arcvester_bm25 per_query must fail deduplication
            bad_bm25 = json.loads(qwen_path.read_text(encoding="utf-8"))
            bad_bm25["arms"]["arcvester_bm25"]["per_query"]["mrr@10"][0] = (
                bad_bm25["arms"]["arcvester_bm25"]["per_query"]["mrr@10"][0] + 0.25
            )
            bad_bm25_path = root / "bad_bm25.json"
            bad_bm25_path.write_text(json.dumps(bad_bm25), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differs in per_query"):
                compare_scorecards.main(
                    ["--scorecards", str(bge_path), str(bad_bm25_path)]
                )

            # Manifest slice CIs, separate exploratory FDR family, and slice cross-check mismatch
            manifest_path = root / "silver_manifest.json"
            manifest_data = {
                "queries": {
                    "q01": {"style": "question", "overlap_bucket": "high"},
                    "q03": {"style": "question", "overlap_bucket": "low"},
                    "q05": {"style": "vague", "overlap_bucket": "high"},
                    "q10": {"style": "vague", "overlap_bucket": "low"},
                }
            }
            manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
            out_manifest = root / "matrix_manifest.json"
            rc = compare_scorecards.main(
                [
                    "--scorecards",
                    str(bge_path),
                    str(qwen_path),
                    "--manifest",
                    str(manifest_path),
                    "--n-boot",
                    "400",
                    "--n-perm",
                    "400",
                    "--output-json",
                    str(out_manifest),
                ]
            )
            self.assertEqual(rc, 0)
            mm = json.loads(out_manifest.read_text(encoding="utf-8"))
            self.assertEqual(mm["provenance"]["manifest_sha256"], beir_harness.sha256_file(manifest_path))
            self.assertEqual(mm["fdr_family_size"], len(mm["pairs"]) * 4)
            exp = mm["exploratory_slice_comparisons"]
            self.assertIsNotNone(exp)
            # 1 highlighted pair * (2 styles + 2 buckets) * 4 metrics = 16
            self.assertEqual(exp["fdr_family_size"], 16)
            self.assertIn("overlap_bucket", mm["arms"]["arcvester_bm25"]["slices"])
            self.assertIn("metrics", mm["arms"]["arcvester_bm25"]["slices"]["overlap_bucket"]["high"])

            # Tampered scorecard slice mean must fail cross-check against --manifest
            bad_slice = json.loads(bge_path.read_text(encoding="utf-8"))
            bad_slice["arms"]["arcvester_bm25"]["slices"] = {
                "style": {
                    "question": {"n": 2, "mrr@10": 0.9999, "success@10": 1.0},
                    "vague": {"n": 2, "mrr@10": 0.0, "success@10": 0.0},
                }
            }
            bad_slice_path = root / "bad_slice.json"
            bad_slice_path.write_text(json.dumps(bad_slice), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Slice mean mismatch"):
                compare_scorecards.main(
                    [
                        "--scorecards",
                        str(bad_slice_path),
                        str(qwen_path),
                        "--manifest",
                        str(manifest_path),
                    ]
                )

    def test_statistical_primitives(self):
        # 1. Exact paired permutation tests
        p_same = compare_scorecards.paired_permutation_test([0.0, 1.0, 0.5], [0.0, 1.0, 0.5])
        self.assertEqual(p_same["perm_method"], "exact")
        self.assertEqual(p_same["n_nonzero"], 0)
        self.assertEqual(p_same["p_perm"], 1.0)

        # Mirrors Qwen3 hybrid - dense recall@100: 2 nonzero diffs [1.0, 0.5] -> 2/4 = 0.5
        p_sparse = compare_scorecards.paired_permutation_test(
            [1.0] * 298 + [0.0, 0.5], [1.0] * 300
        )
        self.assertEqual(p_sparse["perm_method"], "exact")
        self.assertEqual(p_sparse["n_nonzero"], 2)
        self.assertEqual(p_sparse["n_perm_used"], 4)
        self.assertEqual(p_sparse["p_perm"], 0.5)

        # Boundary: n_nonzero == 12 -> exact (4096), n_nonzero == 13 -> Monte Carlo (+1 correction)
        p_12 = compare_scorecards.paired_permutation_test([0.0] * 12, [1.0] * 12)
        self.assertEqual(p_12["perm_method"], "exact")
        self.assertEqual(p_12["n_perm_used"], 4096)
        self.assertEqual(p_12["p_perm"], round(2 / 4096, 8))

        p_13 = compare_scorecards.paired_permutation_test(
            [0.0] * 13, [1.0] * 13, n_perm=1000, seed=7
        )
        self.assertEqual(p_13["perm_method"], "monte_carlo")
        self.assertEqual(p_13["n_perm_used"], 1000)
        self.assertGreaterEqual(p_13["p_perm"], 1 / 1001)
        self.assertLessEqual(p_13["p_perm"], 1.0)

        # 2. Benjamini-Hochberg FDR exact values
        q_vals = compare_scorecards.benjamini_hochberg([0.001, 0.02, 0.03, 0.4])
        self.assertEqual(q_vals, [0.004, 0.04, 0.04, 0.4])
        # Preserves unsorted order
        q_unsorted = compare_scorecards.benjamini_hochberg([0.4, 0.03, 0.001, 0.02])
        self.assertEqual(q_unsorted, [0.4, 0.04, 0.004, 0.04])

        # 3. Wilson vs bootstrap gating
        c_ceil = compare_scorecards.compute_mean_ci([1.0] * 300)
        self.assertEqual(c_ceil["ci_method"], "wilson")
        self.assertTrue(c_ceil["is_binary"])
        self.assertEqual(c_ceil["ci95"], [0.9874, 1.0])

        c_frac = compare_scorecards.compute_mean_ci(
            [1.0] * 298 + [0.0, 0.5], n_boot=500, seed=42
        )
        self.assertEqual(c_frac["ci_method"], "bootstrap_pct")
        self.assertFalse(c_frac["is_binary"])

        # 4. Shared-arm latency aggregation
        agg = compare_scorecards.aggregate_latency_runs(
            [
                {"source": "a.json", "p50": 161.64, "p95": 422.02},
                {"source": "b.json", "p50": 164.69, "p95": 432.59},
                {"source": "c.json", "p50": 168.15, "p95": 447.55},
            ]
        )
        self.assertEqual(agg["n_runs"], 3)
        self.assertEqual(agg["p50"], 164.69)
        self.assertEqual(agg["p50_range"], [161.64, 168.15])
        self.assertEqual(agg["p95"], 432.59)
        self.assertEqual(agg["p95_range"], [422.02, 447.55])


if __name__ == "__main__":
    unittest.main()
