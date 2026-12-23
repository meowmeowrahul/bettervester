"""Unit and integration tests for creatia/pisa_bm25.py and beir_harness PISA wiring."""

from __future__ import annotations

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

from creatia import pisa_bm25  # noqa: E402


PISA_BUILT = all(
    (pisa_bm25.DEFAULT_PISA_BIN_DIR / b).exists() for b in pisa_bm25.REQUIRED_BINARIES
)


def _synthetic_corpus() -> dict[str, dict[str, str]]:
    return {
        "2401.12345": {
            "title": "Quantum Error Correction",
            "text": "Surface code fault tolerant qubits and syndrome decoding.",
        },
        "hep-th/9901001": {
            "title": "String Duality Notes",
            "text": "Gauge theory dualities with non-ASCII café naïve π symbols.",
        },
        "2305.00042v2": {
            "title": "Sparse Retrieval Methods",
            "text": "BM25 inverted index ranking, Block-Max WAND pruning, and compression.",
        },
        "2207.99999": {
            "title": "Molecular Graph Networks",
            "text": "Message passing neural networks for chemistry\twith\nnewlines.",
        },
        "empty-doc-1": {
            "title": "",
            "text": "",
        },
    }


def _write_tiny_beir(ds_dir: Path) -> None:
    (ds_dir / "qrels").mkdir(parents=True, exist_ok=True)
    corpus = _synthetic_corpus()
    docs = [
        {"_id": doc_id, "title": fields["title"], "text": fields["text"]}
        for doc_id, fields in corpus.items()
    ]
    queries = [
        {"_id": "q1", "text": "surface code quantum qubits"},
        {"_id": "q2", "text": "bm25 inverted index wand"},
        {"_id": "q3", "text": "molecular graph message passing"},
        {"_id": "q4", "text": ""},
    ]
    qrels_rows = [
        ("q1", "2401.12345", 1),
        ("q2", "2305.00042v2", 1),
        ("q3", "2207.99999", 1),
        ("q4", "hep-th/9901001", 1),
    ]
    (ds_dir / "corpus.jsonl").write_text(
        "\n".join(json.dumps(r) for r in docs) + "\n", encoding="utf-8"
    )
    (ds_dir / "queries.jsonl").write_text(
        "\n".join(json.dumps(r) for r in queries) + "\n", encoding="utf-8"
    )
    qrels_lines = ["query-id\tcorpus-id\tscore"] + [
        f"{q}\t{d}\t{s}" for q, d, s in qrels_rows
    ]
    (ds_dir / "qrels" / "test.tsv").write_text(
        "\n".join(qrels_lines) + "\n", encoding="utf-8"
    )


def _fake_embs(n_rows: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.normal(size=(n_rows, dim)).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


class TestPathSafetyGuard(unittest.TestCase):
    def test_rejects_searchis_and_readonly_symlinks(self):
        forbidden = [
            "/home/rahul/searchis",
            "/home/rahul/searchis/runs/foo",
            str(Path(REPO_ROOT) / "legacy_engine" / "pisa_idx"),
            str(Path(REPO_ROOT) / "data" / "beir" / "scifact" / "pisa_idx"),
            str(Path(REPO_ROOT) / "kaggle" / "beir_cache" / "pisa_idx"),
            str(Path(REPO_ROOT) / ".venv" / "pisa_idx"),
        ]
        for path in forbidden:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    pisa_bm25.assert_safe_writable_dir(path)

    def test_rejects_temp_symlink_into_searchis(self):
        with tempfile.TemporaryDirectory() as tmp:
            link = Path(tmp) / "sneaky_link"
            link.symlink_to("/home/rahul/searchis/sub")
            with self.assertRaises(ValueError):
                pisa_bm25.assert_safe_writable_dir(link / "index_dir")

    def test_allows_runs_subdir(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "pisa_ok"
            resolved = pisa_bm25.assert_safe_writable_dir(target)
            self.assertEqual(resolved, target.resolve(strict=False))


@unittest.skipUnless(PISA_BUILT, "PISA binaries not built under runs/pisa_build/bin")
class TestPisaEndToEnd(unittest.TestCase):
    def test_concat_roundtrip_edge_cases_and_latency_fields(self):
        corpus = _synthetic_corpus()
        with tempfile.TemporaryDirectory() as tmp:
            idx_dir = Path(tmp) / "idx_concat"
            meta = pisa_bm25.build_pisa_index(
                corpus,
                idx_dir,
                mode="concat",
                title_repeat=1,
                tokenizer_mode="pisa_default",
                k1=1.5,
                b=0.8,
            )
            self.assertEqual(meta["num_docs"], 5)
            self.assertFalse(meta["reused"])
            self.assertGreater(meta["index_disk_bytes"], 0)
            self.assertEqual(len(meta["corpus_sha256"]), 64)
            self.assertEqual(len(meta["doc_ids_sha256"]), 64)

            searcher = pisa_bm25.PisaBM25Searcher(
                idx_dir,
                expected_corpus_sha256=meta["corpus_sha256"],
                expected_doc_ids=list(corpus.keys()),
            )
            queries = {
                "q_arxiv": "surface code qubits",
                "q_slash": "gauge theory dualities",
                "q_colon": "ratio: bm25 wand pruning",
                "q_empty": "",
                "q_oov": "xyzzyplughnonexistentterm",
            }
            hits, stats = searcher.batch_search(
                queries, top_k=5, measure_internal_latency=True, latency_runs=2
            )
            self.assertEqual(hits["q_arxiv"][0][0], "2401.12345")
            self.assertEqual(hits["q_slash"][0][0], "hep-th/9901001")
            self.assertEqual(hits["q_colon"][0][0], "2305.00042v2")
            self.assertEqual(hits["q_empty"], [])
            self.assertEqual(hits["q_oov"], [])

            self.assertIn("subprocess_wall_ms", stats)
            self.assertIn("internal_batch_ms", stats)
            self.assertIn("subprocess_startup_overhead_ms", stats)
            self.assertIn("query_peak_rss_mb", stats)
            if "internal_query_ms" in stats:
                self.assertIn("p50", stats["internal_query_ms"])
                self.assertIn("p95", stats["internal_query_ms"])

            # Reuse check
            meta_reused = pisa_bm25.build_pisa_index(
                corpus,
                idx_dir,
                mode="concat",
                title_repeat=1,
                tokenizer_mode="pisa_default",
                k1=1.5,
                b=0.8,
            )
            self.assertTrue(meta_reused["reused"])

    def test_meta_staleness_rejections_and_wand_only_rebuild(self):
        corpus = _synthetic_corpus()
        with tempfile.TemporaryDirectory() as tmp:
            idx_dir = Path(tmp) / "idx_stale"
            pisa_bm25.build_pisa_index(
                corpus, idx_dir, mode="concat", title_repeat=1, k1=1.5, b=0.8
            )

            # 1. Corpus content changed
            mutated = dict(corpus)
            mutated["2401.12345"] = {"title": "Changed", "text": "Different text entirely."}
            with self.assertRaises(ValueError):
                pisa_bm25.build_pisa_index(mutated, idx_dir, k1=1.5, b=0.8)

            # 2. Document order changed
            keys = list(corpus.keys())
            reordered = {k: corpus[k] for k in reversed(keys)}
            with self.assertRaises(ValueError):
                pisa_bm25.build_pisa_index(reordered, idx_dir, k1=1.5, b=0.8)

            # 3. k1/b changed
            with self.assertRaises(ValueError):
                pisa_bm25.build_pisa_index(corpus, idx_dir, k1=0.9, b=0.8)
            with self.assertRaises(ValueError):
                pisa_bm25.build_pisa_index(corpus, idx_dir, k1=1.5, b=0.4)

            # 4. mode changed
            with self.assertRaises(ValueError):
                pisa_bm25.build_pisa_index(corpus, idx_dir, mode="dual", k1=1.5, b=0.8)

            # 5. tokenizer_mode changed
            with self.assertRaises(ValueError):
                pisa_bm25.build_pisa_index(
                    corpus, idx_dir, tokenizer_mode="arcvester", k1=1.5, b=0.8
                )

            # 6. overwrite=True with only (k1, b) changed regenerates only WAND layer
            meta_wand = pisa_bm25.build_pisa_index(
                corpus, idx_dir, k1=0.9, b=0.4, overwrite=True
            )
            self.assertTrue(meta_wand["wand_rebuilt_only"])
            self.assertAlmostEqual(meta_wand["k1"], 0.9, places=4)
            self.assertAlmostEqual(meta_wand["b"], 0.4, places=4)

            # 7. Tampered doc_ids.json rejected on load
            doc_ids_path = idx_dir / pisa_bm25.DOC_IDS_FILENAME
            raw = json.loads(doc_ids_path.read_text(encoding="utf-8"))
            raw["doc_ids"][0] = "tampered-id"
            doc_ids_path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                pisa_bm25.PisaBM25Searcher(idx_dir)

    def test_title_repeat_and_dual_score_combination(self):
        corpus = {
            "d_title": {"title": "catalyst synthesis", "text": "general chemistry overview"},
            "d_abs": {"title": "general overview", "text": "catalyst synthesis method details"},
            "d_other": {"title": "quantum optics", "text": "photons and lasers"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            idx_r1 = Path(tmp) / "concat_r1"
            idx_r2 = Path(tmp) / "concat_r2"
            idx_dual = Path(tmp) / "dual"
            pisa_bm25.build_pisa_index(corpus, idx_r1, mode="concat", title_repeat=1)
            pisa_bm25.build_pisa_index(corpus, idx_r2, mode="concat", title_repeat=2)
            pisa_bm25.build_pisa_index(
                corpus,
                idx_dual,
                mode="dual",
                title_weight=1.5,
                abstract_weight=1.0,
            )

            s_r1 = dict(pisa_bm25.PisaBM25Searcher(idx_r1).search("catalyst synthesis", top_k=3))
            s_r2 = dict(pisa_bm25.PisaBM25Searcher(idx_r2).search("catalyst synthesis", top_k=3))
            # With title_repeat=2, title match strictly outranks abstract-only match
            self.assertGreater(s_r2["d_title"], s_r2["d_abs"])
            self.assertGreater(s_r2["d_title"] - s_r2["d_abs"], s_r1["d_title"] - s_r1["d_abs"])

            # Verify exact dual combination formula: 1.5 * s_title + 1.0 * s_abs
            dual_hits = dict(
                pisa_bm25.PisaBM25Searcher(idx_dual).search("catalyst synthesis", top_k=3)
            )
            self.assertGreater(dual_hits["d_title"], dual_hits["d_abs"])

            # Compute manually from sub-indexes
            q_file = Path(tmp) / "q.txt"
            q_file.write_text("0:catalyst synthesis\n", encoding="utf-8")
            dual_searcher = pisa_bm25.PisaBM25Searcher(idx_dual)
            t_hits, _ = pisa_bm25._eval_single_index_batch(
                sub_dir=idx_dual / "title",
                queries_file=q_file,
                qid_map={"0": "q0"},
                doc_ids=dual_searcher.doc_ids,
                bin_dir=pisa_bm25.DEFAULT_PISA_BIN_DIR,
                cfg=dual_searcher.cfg,
                top_k=500,
                measure_internal_latency=False,
                latency_runs=1,
            )
            a_hits, _ = pisa_bm25._eval_single_index_batch(
                sub_dir=idx_dual / "abstract",
                queries_file=q_file,
                qid_map={"0": "q0"},
                doc_ids=dual_searcher.doc_ids,
                bin_dir=pisa_bm25.DEFAULT_PISA_BIN_DIR,
                cfg=dual_searcher.cfg,
                top_k=500,
                measure_internal_latency=False,
                latency_runs=1,
            )
            t_map = dict(t_hits["q0"])
            a_map = dict(a_hits["q0"])
            for doc_id in ("d_title", "d_abs"):
                expected = 1.5 * t_map.get(doc_id, 0.0) + 1.0 * a_map.get(doc_id, 0.0)
                self.assertAlmostEqual(dual_hits[doc_id], expected, places=5)

    def test_harness_pisa_and_compare_scorecards_integration(self):
        try:
            from eval import beir_harness, compare_scorecards  # noqa: PLC0415
        except ImportError as exc:
            self.skipTest(f"Harness dependencies unavailable in current python: {exc}")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            cache_dir = root / "cache"
            results_dir = root / "results"
            pisa_idx_dir = root / "pisa_idx"
            _write_tiny_beir(ds_dir)

            doc_embs = _fake_embs(5, 8, seed=13)

            def fake_init(name, max_seq_length=512):
                return object(), beir_harness.get_model_cfg(name), "cpu", "float32", "rev1"

            def fake_encode_docs(model, doc_texts, batch_size, show_progress_bar=False):
                return doc_embs

            def fake_encode_queries(model, queries, cfg):
                return (
                    {qid: doc_embs[i % 5 : (i % 5) + 1].copy() for i, qid in enumerate(queries)},
                    {qid: 1.0 for qid in queries},
                )

            with mock.patch.object(
                beir_harness, "init_dense_encoder", side_effect=fake_init
            ), mock.patch.object(
                beir_harness, "encode_doc_texts_normalized", side_effect=fake_encode_docs
            ), mock.patch.object(
                beir_harness, "encode_query_texts_normalized", side_effect=fake_encode_queries
            ):
                # 1. Baseline Arcvester run
                with mock.patch.object(
                    sys,
                    "argv",
                    [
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
                        "BAAI/bge-small-en-v1.5",
                        "--bm25-engine",
                        "arcvester",
                    ],
                ):
                    beir_harness.main()

                # 2. PISA run (with dense arm -> hybrid_rrf_pisa:<model>)
                pisa_out = results_dir / "pisa_full.json"
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "beir_harness.py",
                        "--dataset",
                        "arxiv_silver_synth",
                        "--dataset-dir",
                        str(ds_dir),
                        "--cache-dir",
                        str(cache_dir),
                        "--results-dir",
                        str(results_dir),
                        "--output-json",
                        str(pisa_out),
                        "--model",
                        "BAAI/bge-small-en-v1.5",
                        "--bm25-engine",
                        "pisa",
                        "--pisa-index-dir",
                        str(pisa_idx_dir),
                        "--pisa-mode",
                        "concat",
                        "--pisa-tokenizer",
                        "pisa_default",
                    ],
                ):
                    beir_harness.main()

                # 3. PISA bm25-only run
                pisa_only_out = results_dir / "pisa_only.json"
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "beir_harness.py",
                        "--dataset",
                        "arxiv_silver_synth",
                        "--dataset-dir",
                        str(ds_dir),
                        "--cache-dir",
                        str(cache_dir),
                        "--output-json",
                        str(pisa_only_out),
                        "--bm25-engine",
                        "pisa",
                        "--pisa-index-dir",
                        str(pisa_idx_dir),
                        "--bm25-only",
                    ],
                ):
                    beir_harness.main()

            arc_path = results_dir / "beir_arxiv_silver_synth_BAAI__bge-small-en-v1.5.json"
            pisa_sc = json.loads(pisa_out.read_text(encoding="utf-8"))
            self.assertIn("pisa_bm25", pisa_sc["arms"])
            self.assertIn("hybrid_rrf_pisa:BAAI/bge-small-en-v1.5", pisa_sc["arms"])
            self.assertIn("pisa_config", pisa_sc["config"])
            self.assertIn("index_disk_bytes", pisa_sc["arms"]["pisa_bm25"])
            self.assertIn("subprocess_wall_ms", pisa_sc["arms"]["pisa_bm25"])
            self.assertIn("internal_batch_ms", pisa_sc["arms"]["pisa_bm25"])

            pisa_only_sc = json.loads(pisa_only_out.read_text(encoding="utf-8"))
            self.assertEqual(list(pisa_only_sc["arms"].keys()), ["pisa_bm25"])
            self.assertTrue(pisa_only_sc["arms"]["pisa_bm25"]["pisa_config"]["reused"])

            # Verify compare_scorecards.py --pair works with strict provenance validation
            pair_out = root / "pair.json"
            rc = compare_scorecards.main(
                [
                    "--pair",
                    f"{arc_path}:arcvester_bm25",
                    f"{pisa_out}:pisa_bm25",
                    "--n-boot",
                    "200",
                    "--n-perm",
                    "200",
                    "--output-json",
                    str(pair_out),
                ]
            )
            self.assertEqual(rc, 0)
            pair_report = json.loads(pair_out.read_text(encoding="utf-8"))
            self.assertEqual(len(pair_report["pairs"]), 1)
            self.assertIn("mrr@10", pair_report["pairs"][0]["metrics"])

    def test_lucene33_stopwords_and_serving_disk_bytes(self):
        corpus = {
            "d1": {"title": "The Quantum Theory", "text": "It was in their paper with proofs."},
            "d2": {"title": "Graph Learning", "text": "Neural networks for graph classification."},
        }
        with tempfile.TemporaryDirectory() as tmp:
            idx_sw = Path(tmp) / "idx_sw"
            meta = pisa_bm25.build_pisa_index(
                corpus,
                idx_sw,
                mode="concat",
                title_repeat=2,
                tokenizer_mode="pisa_default",
                stopwords="lucene33",
            )
            self.assertEqual(meta["stopwords_name"], "lucene33")
            self.assertEqual(meta["stopwords_count"], 33)
            self.assertEqual(len(meta["stopwords_sha256"]), 64)
            self.assertGreater(meta["serving_disk_bytes"], 0)
            self.assertLess(meta["serving_disk_bytes"], meta["index_disk_bytes"])

            # Stopwords must actually filter stopword-only query terms
            searcher = pisa_bm25.PisaBM25Searcher(idx_sw)
            self.assertEqual(searcher.search("the was in their with", top_k=5), [])
            self.assertEqual(searcher.search("quantum theory", top_k=5)[0][0], "d1")
            self.assertLess(searcher.serving_disk_bytes, searcher.disk_bytes)

            # Staleness rejection when stopwords setting changes
            with self.assertRaises(ValueError):
                pisa_bm25.build_pisa_index(
                    corpus, idx_sw, mode="concat", title_repeat=2, stopwords=None
                )

            # Arcvester tokenizer rejects custom stopwords
            with self.assertRaises(ValueError):
                pisa_bm25.build_pisa_index(
                    corpus,
                    Path(tmp) / "idx_bad_sw",
                    tokenizer_mode="arcvester",
                    stopwords="lucene33",
                )

            # Tampered stopwords.effective.txt fails on load
            sw_file = idx_sw / pisa_bm25.STOPWORDS_EFFECTIVE_FILENAME
            sw_file.write_text("quantum\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                pisa_bm25.PisaBM25Searcher(idx_sw)

    def test_harness_dense_only_and_save_rankings(self):
        try:
            from eval import beir_harness  # noqa: PLC0415
        except ImportError as exc:
            self.skipTest(f"Harness dependencies unavailable: {exc}")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            cache_dir = root / "cache"
            results_dir = root / "results"
            rankings_dir = root / "rankings"
            _write_tiny_beir(ds_dir)
            doc_embs = _fake_embs(5, 8, seed=7)

            with mock.patch.object(
                beir_harness,
                "init_dense_encoder",
                side_effect=lambda name, max_seq_length=512: (
                    object(),
                    beir_harness.get_model_cfg(name),
                    "cpu",
                    "float32",
                    "rev1",
                ),
            ), mock.patch.object(
                beir_harness,
                "encode_doc_texts_normalized",
                side_effect=lambda *a, **kw: doc_embs,
            ), mock.patch.object(
                beir_harness,
                "encode_query_texts_normalized",
                side_effect=lambda model, queries, cfg: (
                    {q: doc_embs[i % 5 : (i % 5) + 1].copy() for i, q in enumerate(queries)},
                    {q: 1.0 for q in queries},
                ),
            ), mock.patch.object(
                sys,
                "argv",
                [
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
                    "BAAI/bge-small-en-v1.5",
                    "--dense-only",
                    "--save-rankings",
                    str(rankings_dir),
                    "--rankings-top-k",
                    "5",
                ],
            ):
                beir_harness.main()

            sc = json.loads(
                (results_dir / "beir_arxiv_silver_synth_dense_BAAI__bge-small-en-v1.5.json").read_text()
            )
            self.assertEqual(list(sc["arms"].keys()), ["dense:BAAI/bge-small-en-v1.5"])
            self.assertTrue(sc["config"]["dense_only"])
            r_file = rankings_dir / "arxiv_silver_synth_dense_BAAI__bge-small-en-v1.5.json"
            self.assertTrue(r_file.is_file())
            r_data = json.loads(r_file.read_text())
            self.assertEqual(r_data["corpus_sha256"], sc["corpus_sha256"])
            self.assertEqual(len(r_data["rankings"]["q1"]), 5)


if __name__ == "__main__":
    unittest.main()
