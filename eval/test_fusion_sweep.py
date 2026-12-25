"""Unit tests for eval/fusion_sweep.py and eval/lock_fusion.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from eval import beir_harness, fusion_sweep, lock_fusion, miss_audit_300  # noqa: E402


def _write_tiny_ds(ds_dir: Path) -> tuple[str, str, str, list[str]]:
    (ds_dir / "qrels").mkdir(parents=True, exist_ok=True)
    docs = [
        {"_id": "d1", "title": "Alpha", "text": "Quantum optics"},
        {"_id": "d2", "title": "Beta", "text": "Graph learning"},
        {"_id": "d3", "title": "Gamma", "text": "Sparse retrieval"},
        {"_id": "d4", "title": "Delta", "text": "Neural ranking"},
        {"_id": "d5", "title": "Epsilon", "text": "Corpus indexing"},
    ]
    queries = [{"_id": f"q{i}", "text": f"query {i}"} for i in range(1, 6)]
    (ds_dir / "corpus.jsonl").write_text(
        "\n".join(json.dumps(r) for r in docs) + "\n", encoding="utf-8"
    )
    (ds_dir / "queries.jsonl").write_text(
        "\n".join(json.dumps(r) for r in queries) + "\n", encoding="utf-8"
    )
    (ds_dir / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n"
        + "\n".join(f"q{i}\td{i}\t1" for i in range(1, 6))
        + "\n",
        encoding="utf-8",
    )
    return (
        beir_harness.sha256_file(ds_dir / "corpus.jsonl"),
        beir_harness.sha256_file(ds_dir / "queries.jsonl"),
        beir_harness.sha256_file(ds_dir / "qrels" / "test.tsv"),
        [f"q{i}" for i in range(1, 6)],
    )


class TestFusionSweep(unittest.TestCase):
    def test_weighted_rrf_and_normalizations_and_edge_cases(self):
        b = [("d1", 10.0), ("d2", 5.0)]
        d = [("d2", 0.9), ("d3", 0.5)]
        # At 0.9/0.1, d2 (rank 2 BM25 + rank 1 dense) still edges d1 (rank 1 BM25 only)
        w_res_90 = fusion_sweep.weighted_rrf_fuse(b, d, w_bm25=0.9, w_dense=0.1, rrf_k=60, top_k=3)
        self.assertEqual(w_res_90[0], "d2")
        w_res_99 = fusion_sweep.weighted_rrf_fuse(b, d, w_bm25=0.99, w_dense=0.01, rrf_k=60, top_k=3)
        self.assertEqual(w_res_99[0], "d1")

        # 0. weighted_rrf_fuse must deduplicate duplicate doc_ids instead of double-counting ranks
        w_dedup = fusion_sweep.weighted_rrf_fuse(
            [("d1", 10.0), ("d1", 9.0), ("d1", 8.0), ("d2", 5.0)],
            [("d2", 0.9), ("d3", 0.5)],
            w_bm25=0.5,
            w_dense=0.5,
            rrf_k=60,
            top_k=3,
        )
        self.assertEqual(w_dedup[0], "d2")  # d2 is rank 2 BM25 + rank 1 dense > d1 single rank 1 BM25

        # 1. convex_minmax: len==1 -> 1.0, len>1 constant tie -> 0.5, empty -> {}, missing -> 0.0
        mm_stats: dict[str, int] = {}
        self.assertEqual(fusion_sweep._minmax_normalize([], mm_stats), {})
        self.assertEqual(fusion_sweep._minmax_normalize([("d1", 3.0)], mm_stats), {"d1": 1.0})
        self.assertEqual(
            fusion_sweep._minmax_normalize([("d1", 3.0), ("d2", 3.0)], mm_stats),
            {"d1": 0.5, "d2": 0.5},
        )
        self.assertEqual(mm_stats, {"empty": 1, "singleton_1_0": 1, "tie_const_0_5": 1})
        # Missing doc on dense side gets 0.0 -> with len>1 tied bm25 (0.5 * 0.8 = 0.4) vs dense d3 (1.0 * 0.2 = 0.2)
        tied_fuse = fusion_sweep.convex_minmax_fuse(
            [("d1", 3.0), ("d2", 3.0)], [("d3", 0.9)], alpha_bm25=0.8, top_k=3
        )
        self.assertEqual(tied_fuse[:2], ["d1", "d2"])
        self.assertEqual(tied_fuse[2], "d3")

        # 2. convex_dbsf: max(0.0, 0.5 + (s - mu) / (6*sigma)) unclipped upper tail, lower-clamped at 0.0
        db_stats: dict[str, int] = {}
        self.assertEqual(fusion_sweep._dbsf_normalize([], db_stats), {})
        self.assertEqual(fusion_sweep._dbsf_normalize([("d1", 4.0)], db_stats), {"d1": 1.0})
        self.assertEqual(
            fusion_sweep._dbsf_normalize([("d1", 4.0), ("d2", 4.0)], db_stats),
            {"d1": 0.5, "d2": 0.5},
        )
        # Normal list: [1.0, 3.0] -> mu=2.0, sigma=1.0 -> 0.5 +- 1/6
        normed = fusion_sweep._dbsf_normalize([("d1", 1.0), ("d2", 3.0)], db_stats)
        self.assertAlmostEqual(normed["d1"], 0.5 - 1.0 / 6.0, places=9)
        self.assertAlmostEqual(normed["d2"], 0.5 + 1.0 / 6.0, places=9)
        # Upper outliers preserve strict ranking above +3*sigma (no 1.0 tie-collapse) while negative outliers clamp to 0.0
        tail_stats: dict[str, int] = {}
        outlier = fusion_sweep._dbsf_normalize(
            [(f"z{i}", 0.0) for i in range(80)] + [("lo", -100.0), ("hi2", 90.0), ("hi1", 100.0)],
            tail_stats,
        )
        self.assertGreater(outlier["hi1"], outlier["hi2"])
        self.assertGreater(outlier["hi2"], 1.0)
        self.assertEqual(outlier["lo"], 0.0)
        self.assertEqual(tail_stats["above_1_0_docs"], 2)
        self.assertEqual(tail_stats["above_1_0_queries"], 1)
        self.assertEqual(tail_stats["clamped_to_0_0_docs"], 1)
        self.assertEqual(tail_stats["clamped_to_0_0_queries"], 1)
        # Both lists having multiple >+3*sigma outliers still rank target highest without alphabetical tie loss
        high_target_bm25 = [(f"b{i}", 1.0) for i in range(30)] + [("2501.00001", 80.0), ("2601.00001", 120.0)]
        high_target_dense = [(f"b{i}", 0.1) for i in range(30)] + [("2501.00001", 0.7), ("2601.00001", 0.9)]
        ties_tracker: dict[str, int] = {}
        db_no_tie = fusion_sweep._combine_normalized(
            fusion_sweep._dbsf_normalize(high_target_bm25),
            fusion_sweep._dbsf_normalize(high_target_dense),
            alpha_bm25=0.5,
            top_k=5,
            tie_stats=ties_tracker,
        )
        self.assertEqual(db_no_tie[0], "2601.00001")
        self.assertEqual(ties_tracker.get("rank1_score_ties", 0), 0)
        # Missing doc on one side receives 0.0 in DBSF fusion
        db_fuse = fusion_sweep.convex_dbsf_fuse(
            [("d1", 1.0), ("d2", 3.0)], [("d3", 0.5)], alpha_bm25=0.2, top_k=3
        )
        self.assertEqual(db_fuse[0], "d3")  # 0.2*0 + 0.8*1.0 = 0.8 > max(0.2*(2/3), 0.133)

        # 3. convex_bm25cap: s / (s + c) for BM25, minmax for dense, missing=0.0
        cap_stats: dict[str, int] = {}
        self.assertEqual(fusion_sweep._bm25cap_normalize([], c=10.0, stats=cap_stats), {})
        cap_norm = fusion_sweep._bm25cap_normalize([("d1", 10.0), ("d2", -2.0)], c=10.0, stats=cap_stats)
        self.assertAlmostEqual(cap_norm["d1"], 0.5, places=9)
        self.assertEqual(cap_norm["d2"], 0.0)
        self.assertEqual(cap_stats["clamped_negative"], 1)
        # Verify weak flat BM25 list does not stretch to 1.0 under bm25cap unlike minmax
        weak_bm25 = [("d1", 1.0), ("d2", 0.5)]  # under c=10: d1=1/11=0.0909
        strong_dense = [("d2", 0.4), ("d3", 0.9)]  # under minmax: d3=1.0, d2=0.0
        cap_res = fusion_sweep.convex_bm25cap_fuse(
            weak_bm25, strong_dense, alpha_bm25=0.5, bm25_cap_c=10.0, top_k=3
        )
        self.assertEqual(cap_res[0], "d3")  # 0.5*0 + 0.5*1.0 = 0.5 > 0.5*(1/11)

    def test_depth_truncation_expanded_grid_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            c_sha, q_sha, qr_sha, qids = _write_tiny_ds(ds_dir)
            bm25_p = root / "bm25.json"
            dense_p = root / "dense.json"
            manifest_p = root / "manifest.json"
            out_full = root / "sweep_full.json"
            out_d1 = root / "sweep_d1.json"

            # Put relevant doc at rank 2 of dense and rank 1 of BM25 on q1..q5, EXCEPT q5 where relevant d5 is at rank 2 of BM25 and rank 2 of dense
            bm25_rankings = {
                f"q{i}": [[f"d{i}", 8.0], ["d5", 3.0]] if i < 5 else [["d1", 9.0], ["d5", 8.5]]
                for i in range(1, 6)
            }
            dense_rankings = {
                f"q{i}": [[f"d{i}", 0.9], ["d5", 0.5]] if i < 5 else [["d2", 0.95], ["d5", 0.94]]
                for i in range(1, 6)
            }
            bm25_payload = {
                "dataset": "scifact",
                "arm": "pisa_bm25",
                "corpus_sha256": c_sha,
                "queries_sha256": q_sha,
                "qrels_sha256": qr_sha,
                "qids": qids,
                "top_k": 5,
                "rankings": bm25_rankings,
            }
            dense_payload = {
                "dataset": "scifact",
                "arm": "dense:test",
                "corpus_sha256": c_sha,
                "queries_sha256": q_sha,
                "qrels_sha256": qr_sha,
                "qids": qids,
                "top_k": 5,
                "rankings": dense_rankings,
            }
            bm25_p.write_text(json.dumps(bm25_payload), encoding="utf-8")
            dense_p.write_text(json.dumps(dense_payload), encoding="utf-8")
            manifest_p.write_text(
                json.dumps(
                    {
                        "queries": {
                            "q1": {"overlap_bucket": "high", "style": "keyword"},
                            "q2": {"overlap_bucket": "high", "style": "question"},
                            "q3": {"overlap_bucket": "medium", "style": "vague"},
                            "q4": {"overlap_bucket": "low", "style": "vague"},
                            "q5": {"overlap_bucket": "low", "style": "methodology"},
                        }
                    }
                ),
                encoding="utf-8",
            )

            report = fusion_sweep.run_fusion_sweep(
                dataset="scifact",
                bm25_rankings_path=bm25_p,
                dense_rankings_path=dense_p,
                output_json=out_full,
                dataset_dir=str(ds_dir),
                manifest_path=str(manifest_p),
                bm25_depth=5,
                dense_depth=5,
                n_boot=200,
                n_perm=200,
            )
            # 2 baselines + 1 rrf + 4 wrrf + 3*9 convex = 34 arms; 32 fusion * 2 * 4 = 256 tests
            self.assertEqual(len(report["arms"]), 34)
            self.assertEqual(report["seed"], 42)
            self.assertEqual(report["fdr_family_size"], 2 * 32 * 4)
            self.assertEqual(report["low_medium_fdr_family_size"], 2 * 32 * 4)
            self.assertIn("convex_dbsf", report["normalization_specs"])
            self.assertIn("convex_bm25cap", report["normalization_specs"])
            self.assertIn("low+medium", report["arms"]["bm25_only"]["overlap_slices"])
            self.assertEqual(report["arms"]["convex_minmax_a0.50"]["metrics"]["recall@100"]["mean"], 1.0)

            # Deduplication before depth truncation: duplicate q5 top hit must not evict distinct rank-2 hit d5
            dup_bm25 = dict(bm25_payload, rankings=dict(bm25_rankings, q5=[["d1", 9.0], ["d1", 8.8], ["d5", 8.5]]))
            dup_bm25_p = root / "dup_bm25.json"
            dup_bm25_p.write_text(json.dumps(dup_bm25), encoding="utf-8")
            dup_rep = fusion_sweep.run_fusion_sweep(
                dataset="scifact",
                bm25_rankings_path=dup_bm25_p,
                dense_rankings_path=dense_p,
                output_json=root / "dup_out.json",
                dataset_dir=str(ds_dir),
                bm25_depth=2,
                dense_depth=2,
                n_boot=100,
                n_perm=100,
            )
            self.assertEqual(dup_rep["arms"]["bm25_only"]["metrics"]["recall@100"]["mean"], 1.0)

            # Truncating depth to 1 removes rank-2 d5 on q5 from fusion -> R@100 drops to 0.8
            report_d1 = fusion_sweep.run_fusion_sweep(
                dataset="scifact",
                bm25_rankings_path=bm25_p,
                dense_rankings_path=dense_p,
                output_json=out_d1,
                dataset_dir=str(ds_dir),
                bm25_depth=1,
                dense_depth=1,
                n_boot=100,
                n_perm=100,
            )
            self.assertEqual(report_d1["candidate_depth"]["effective_bm25_depth"], 1)
            self.assertEqual(report_d1["candidate_depth"]["effective_dense_depth"], 1)
            self.assertEqual(report_d1["arms"]["convex_minmax_a0.50"]["metrics"]["recall@100"]["mean"], 0.8)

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


class TestLockFusionSelector(unittest.TestCase):
    def test_minimax_regret_scale_safety_and_fallback(self):
        # Dataset A has high scores (~0.96, 1% gain = +0.0096); Dataset B has low scores (~0.20, 10% gain = +0.020)
        # Candidate C1 improves A slightly (+0.002 -> +0.21%) and hurts B slightly (-0.004 abs, WITHIN 0.005 -> -2.0% rel, mean rel = -0.896%)
        # Candidate C2 hurts A within 0.005 (-0.001 abs = -0.10% rel) and helps B strongly (+0.020 abs = +10.0% rel, mean rel = +4.95%)
        # Raw mean favors C2 (+0.0095 vs -0.001); rel mean ALSO favors C2!
        # Now construct C_raw_trap vs C_rel_best:
        # C_raw_trap: A = 0.990 (+0.030 abs, +3.125% rel), B = 0.1955 (-0.0045 abs <= 0.005, -2.25% rel) -> raw mean gain = +0.01275, mean rel gain = +0.4375%
        # C_rel_best: A = 0.962 (+0.002 abs, +0.208% rel), B = 0.210 (+0.010 abs, +5.0% rel) -> raw mean gain = +0.006, mean rel gain = +2.604%
        # Scale-safe selector MUST pick C_rel_best (not C_raw_trap)!
        def make_sweep(ds: str, bm: float, de: float, cand_scores: dict[str, float]) -> dict:
            def pq(val: float):
                return {"ndcg@10": [val] * 5, "mrr@10": [val] * 5, "success@1": [1.0] * 5, "recall@100": [1.0] * 5}

            arms = {"bm25_only": {"per_query": pq(bm), "config": {}}, "dense_only": {"per_query": pq(de), "config": {}}}
            for k, v in cand_scores.items():
                arms[k] = {"per_query": pq(v), "config": {"method": k}}
            return {"dataset": ds, "arms": arms}

        sweeps_ds = {
            "arxiv_silver_synth": make_sweep("arxiv_silver_synth", 0.960, 0.940, {"C_raw_trap": 0.990, "C_rel_best": 0.962}),
            "scidocs": make_sweep("scidocs", 0.150, 0.200, {"C_raw_trap": 0.1955, "C_rel_best": 0.210}),
        }
        sel = lock_fusion.select_minimax_regret(
            ["arxiv_silver_synth", "scidocs"],
            sweeps_ds,
            ["C_raw_trap", "C_rel_best"],
            max_abs_drop=0.005,
        )
        self.assertFalse(sel["used_fallback"])
        self.assertEqual(sel["selected"], "C_rel_best")

        # Fallback test: NO candidate satisfies <= 0.005 abs drop -> minimize max relative regret!
        # C_big_rel_loss: A=0.950 (-0.010 abs, -1.04% rel), B=0.180 (-0.020 abs, -10.0% rel) -> max_rel_regret=10%
        # C_safe_fallback: A=0.950 (-0.010 abs, -1.04% rel), B=0.194 (-0.006 abs, -3.0% rel) -> max_rel_regret=3%
        sweeps_fb = {
            "arxiv_silver_synth": make_sweep("arxiv_silver_synth", 0.960, 0.940, {"C_big_rel_loss": 0.950, "C_safe_fallback": 0.950}),
            "scidocs": make_sweep("scidocs", 0.150, 0.200, {"C_big_rel_loss": 0.180, "C_safe_fallback": 0.194}),
        }
        sel_fb = lock_fusion.select_minimax_regret(
            ["arxiv_silver_synth", "scidocs"],
            sweeps_fb,
            ["C_big_rel_loss", "C_safe_fallback"],
            max_abs_drop=0.005,
        )
        self.assertTrue(sel_fb["used_fallback"])
        self.assertEqual(sel_fb["selected"], "C_safe_fallback")

    def test_lock_fusion_end_to_end_repeated_cv_and_cross_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            datasets = ["arxiv_silver_synth", "scifact", "scidocs", "trec-covid"]
            encoders = [
                "sentence-transformers/all-MiniLM-L6-v2",
                "BAAI/bge-small-en-v1.5",
                "Qwen/Qwen3-Embedding-0.6B",
            ]
            cands = ["rrf_k60_1.00_1.00", "convex_minmax_a0.30", "convex_bm25cap_a0.30"]
            sweep_files: list[str] = []

            for d_idx, ds in enumerate(datasets):
                nq = 20 if ds == "trec-covid" else 15
                qids = [f"q{i:03d}" for i in range(nq)]
                for e_idx, enc in enumerate(encoders):
                    arms = {}
                    # Make convex_bm25cap_a0.30 consistently slightly above best_single for every encoder/dataset
                    base_b = [0.60 + 0.01 * ((i + d_idx) % 5) for i in range(nq)]
                    base_d = [0.62 + 0.02 * e_idx + 0.01 * (i % 4) for i in range(nq)]

                    def pack(vals):
                        return {
                            "config": {"method": "test"},
                            "per_query": {
                                "ndcg@10": vals,
                                "mrr@10": vals,
                                "success@1": [1.0 if v > 0.63 else 0.0 for v in vals],
                                "recall@100": [1.0] * nq,
                            },
                        }

                    arms["bm25_only"] = pack(base_b)
                    arms["dense_only"] = pack(base_d)
                    arms["rrf_k60_1.00_1.00"] = pack([max(b, d) - 0.02 for b, d in zip(base_b, base_d)])
                    arms["convex_minmax_a0.30"] = pack([max(b, d) + 0.005 for b, d in zip(base_b, base_d)])
                    arms["convex_bm25cap_a0.30"] = pack([max(b, d) + 0.02 for b, d in zip(base_b, base_d)])

                    payload = {
                        "dataset": ds,
                        "num_docs": 100 + d_idx,
                        "num_queries": nq,
                        "corpus_sha256": f"c{d_idx}" * 32,
                        "queries_sha256": f"q{d_idx}" * 32,
                        "qrels_sha256": f"r{d_idx}" * 32,
                        "qids": qids,
                        "bm25_arm": "pisa_bm25",
                        "dense_arm": f"dense:{enc}",
                        "arms": arms,
                    }
                    sp = root / f"sweep_{ds}_{e_idx}.json"
                    sp.write_text(json.dumps(payload), encoding="utf-8")
                    sweep_files.append(str(sp))

            out_p = root / "locked_summary.json"
            summary = lock_fusion.lock_and_summarize(
                sweep_paths=sweep_files,
                output_json=out_p,
                cv_folds=5,
                trec_repeats=1,
                n_boot=200,
                n_perm=200,
            )
            self.assertEqual(summary["cross_model_locked_comparisons"]["fdr_family_size"], 32)
            self.assertEqual(summary["parameters"]["locked_vs_bm25_fdr_family_size"], 48)
            self.assertEqual(summary["parameters"]["locked_vs_dense_fdr_family_size"], 48)
            self.assertIn("max_drop_0.010", summary["sensitivity_analyses"])
            sens_blk = summary["sensitivity_analyses"]["max_drop_0.010"]
            self.assertEqual(sens_blk["parameters"]["max_abs_drop_ndcg10"], 0.010)
            self.assertEqual(
                sens_blk["parameters"]["locked_vs_best_fdr_family_size"],
                summary["parameters"]["locked_vs_best_fdr_family_size"],
            )
            # Independent BH-FDR check across primary vs sensitivity regimes
            primary_q0 = summary["encoders_summary"]["dense:BAAI/bge-small-en-v1.5"]["datasets"]["scifact"]["locked_global"]["vs_best_single"]["ndcg@10"]["q_bh"]
            sens_q0 = sens_blk["encoders_summary"]["dense:BAAI/bge-small-en-v1.5"]["datasets"]["scifact"]["locked_global"]["vs_best_single"]["ndcg@10"]["q_bh"]
            self.assertAlmostEqual(primary_q0, sens_q0, places=9)
            for enc in encoders:
                blk = summary["encoders_summary"][f"dense:{enc}"]
                self.assertEqual(blk["locked_config"], "convex_bm25cap_a0.30")
                self.assertTrue(blk["lodo_fold_stability"]["all_folds_identical"])
                trec_qcv = blk["datasets"]["trec-covid"]["query_cv_ceiling"]
                self.assertEqual(trec_qcv["repeats"], 1)
                self.assertIn("bm25_only", trec_qcv["cv_candidate_arms"])
                self.assertEqual(trec_qcv["metrics"]["success@1"]["ci_method"], "wilson")
                self.assertEqual(blk["datasets"]["scifact"]["query_cv_ceiling"]["repeats"], 1)
                self.assertIn("q_bh", blk["datasets"]["scifact"]["locked_global"]["vs_bm25_only"]["ndcg@10"])
                self.assertIn("q_bh", blk["datasets"]["scifact"]["locked_global"]["vs_dense_only"]["ndcg@10"])

            # Verify CV single-arm fallback when ALL fusion arms hurt vs dense_only
            bad_fusion_sw = json.loads(Path(sweep_files[0]).read_text(encoding="utf-8"))
            for cname in cands:
                bad_fusion_sw["arms"][cname]["per_query"]["ndcg@10"] = [0.1] * len(bad_fusion_sw["qids"])
            qcv_fb = lock_fusion.compute_query_cv_ceiling(
                bad_fusion_sw,
                ["bm25_only", "dense_only"] + cands,
                ["ndcg@10", "mrr@10", "success@1", "recall@100"],
                k_folds=5,
                repeats=1,
                n_boot=100,
                n_perm=100,
                seed=42,
            )
            self.assertEqual(qcv_fb["fold_selection_counts"], {"dense_only": 5})

            # Verify _validate_and_group_sweeps catches candidate_depth, mrr@10, and pisa_config mismatches
            bad_mrr_path = root / "sweep_bad_mrr.json"
            bad_mrr = json.loads(Path(sweep_files[1]).read_text(encoding="utf-8"))
            bad_mrr["arms"]["bm25_only"]["per_query"]["mrr@10"][0] -= 0.1
            bad_mrr_path.write_text(json.dumps(bad_mrr), encoding="utf-8")
            with self.assertRaises(ValueError):
                lock_fusion._validate_and_group_sweeps([sweep_files[0], str(bad_mrr_path), sweep_files[2]])

            bad_depth_path = root / "sweep_bad_depth.json"
            bad_depth = json.loads(Path(sweep_files[1]).read_text(encoding="utf-8"))
            bad_depth["candidate_depth"] = {"requested_bm25_depth": 100}
            bad_depth_path.write_text(json.dumps(bad_depth), encoding="utf-8")
            with self.assertRaises(ValueError):
                lock_fusion._validate_and_group_sweeps([sweep_files[0], str(bad_depth_path), sweep_files[2]])

            bad_pisa_path = root / "sweep_bad_pisa.json"
            bad_pisa = json.loads(Path(sweep_files[1]).read_text(encoding="utf-8"))
            bad_pisa["bm25_extra_meta"] = {"pisa_config": {"k1": 1.2, "b": 0.75}}
            bad_pisa_path.write_text(json.dumps(bad_pisa), encoding="utf-8")
            with self.assertRaises(ValueError):
                lock_fusion._validate_and_group_sweeps([sweep_files[0], str(bad_pisa_path), sweep_files[2]])

            # Verify missing fusion arm raises ValueError rather than silently intersecting
            bad_arm_path = root / "sweep_missing_arm.json"
            bad_arm_data = json.loads(Path(sweep_files[0]).read_text(encoding="utf-8"))
            del bad_arm_data["arms"]["rrf_k60_1.00_1.00"]
            bad_arm_path.write_text(json.dumps(bad_arm_data), encoding="utf-8")
            with self.assertRaises(ValueError):
                lock_fusion.lock_and_summarize(
                    sweep_paths=[str(bad_arm_path)] + sweep_files[1:],
                    output_json=root / "should_fail.json",
                    n_boot=50,
                    n_perm=50,
                )


class TestMissAudit(unittest.TestCase):
    def test_miss_audit_judged_and_out_of_pool_pisa_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            (ds_dir / "qrels").mkdir(parents=True, exist_ok=True)
            docs = [
                {"_id": "d1", "title": "Target 1", "text": "t1"},
                {"_id": "d2", "title": "InPool Competitor", "text": "d2"},
                {"_id": "d3", "title": "Target 3", "text": "t3"},
                {"_id": "d4", "title": "PISA Only Paper", "text": "d4"},
                {"_id": "d5", "title": "Target 5", "text": "t5"},
            ]
            queries = [
                {"_id": "q1", "text": "query 1"},
                {"_id": "q2", "text": "query 2"},
                {"_id": "q3", "text": "query 3"},
            ]
            (ds_dir / "corpus.jsonl").write_text("\n".join(json.dumps(d) for d in docs) + "\n")
            (ds_dir / "queries.jsonl").write_text("\n".join(json.dumps(q) for q in queries) + "\n")
            (ds_dir / "qrels" / "test.tsv").write_text(
                "query-id\tcorpus-id\tscore\nq1\td1\t1\nq2\td3\t1\nq3\td5\t1\n"
            )
            c_sha = beir_harness.sha256_file(ds_dir / "corpus.jsonl")
            q_sha = beir_harness.sha256_file(ds_dir / "queries.jsonl")
            qr_sha = beir_harness.sha256_file(ds_dir / "qrels" / "test.tsv")
            qids = ["q1", "q2", "q3"]

            manifest_p = root / "silver_manifest.json"
            manifest_p.write_text(
                json.dumps(
                    {
                        "queries": {
                            "q1": {"doc_id": "d1", "style": "question", "overlap_bucket": "high"},
                            "q2": {"doc_id": "d3", "style": "vague", "overlap_bucket": "low"},
                            "q3": {"doc_id": "d5", "style": "keyword", "overlap_bucket": "high"},
                        }
                    }
                )
            )
            bm25_p = root / "bm25.json"
            dense_p = root / "dense.json"
            # q1: miss via in-pool d2, q2: miss via out-of-pool d4 (pisa-only #1, NOT retrieved by dense!), q3: hit d5 #1
            bm25_p.write_text(
                json.dumps(
                    {
                        "dataset": "arxiv_silver_synth",
                        "arm": "pisa_bm25",
                        "corpus_sha256": c_sha,
                        "queries_sha256": q_sha,
                        "qrels_sha256": qr_sha,
                        "qids": qids,
                        "top_k": 5,
                        "rankings": {
                            "q1": [["d2", 9.0], ["d1", 1.0]],
                            "q2": [["d4", 10.0], ["d3", 1.0]],
                            "q3": [["d5", 10.0], ["d1", 1.0]],
                        },
                    }
                )
            )
            dense_p.write_text(
                json.dumps(
                    {
                        "dataset": "arxiv_silver_synth",
                        "arm": "dense:Qwen/Qwen3-Embedding-0.6B",
                        "corpus_sha256": c_sha,
                        "queries_sha256": q_sha,
                        "qrels_sha256": qr_sha,
                        "qids": qids,
                        "top_k": 5,
                        "rankings": {
                            "q1": [["d2", 0.9], ["d1", 0.1]],
                            "q2": [["d5", 0.9], ["d3", 0.1]],
                            "q3": [["d5", 0.9], ["d1", 0.1]],
                        },
                    }
                )
            )
            summary_p = root / "locked_summary.json"
            summary_p.write_text(
                json.dumps(
                    {
                        "provenance": {
                            "arxiv_silver_synth": {
                                "corpus_sha256": c_sha,
                                "queries_sha256": q_sha,
                                "qrels_sha256": qr_sha,
                                "candidate_depth": {
                                    "requested_bm25_depth": 5,
                                    "requested_dense_depth": 5,
                                    "fusion_eval_top_k": 5,
                                },
                            }
                        },
                        "encoders_summary": {
                            "dense:Qwen/Qwen3-Embedding-0.6B": {
                                "locked_config": "convex_minmax_a0.50",
                                "locked_config_params": {"method": "convex_minmax", "alpha_bm25": 0.5},
                                "datasets": {
                                    "arxiv_silver_synth": {
                                        "locked_global": {
                                            "metrics": {"success@1": {"mean": round(1 / 3, 4)}}
                                        }
                                    }
                                },
                            }
                        },
                    }
                )
            )
            pool_key_p = root / "pool_key.jsonl"
            pool_keys = [
                {
                    "qid": "q1",
                    "target_label": "C01",
                    "target_doc_id": "d1",
                    "target_retrieved_by": ["qwen3_0_6b"],
                    "label_to_doc_id": {"C01": "d1", "C02": "d2"},
                    "label_to_systems": {"C01": ["qwen3_0_6b"], "C02": ["arcvester_bm25"]},
                },
                {
                    "qid": "q2",
                    "target_label": "C01",
                    "target_doc_id": "d3",
                    "target_retrieved_by": ["qwen3_0_6b"],
                    "label_to_doc_id": {"C01": "d3"},
                    "label_to_systems": {"C01": ["qwen3_0_6b"]},
                },
                {
                    "qid": "q3",
                    "target_label": "C01",
                    "target_doc_id": "d5",
                    "target_retrieved_by": ["qwen3_0_6b"],
                    "label_to_doc_id": {"C01": "d5"},
                    "label_to_systems": {"C01": ["qwen3_0_6b"]},
                },
            ]
            pool_key_p.write_text("".join(json.dumps(k) + "\n" for k in pool_keys))
            judge_dir = root / "judge"
            (judge_dir / "private").mkdir(parents=True)
            for seed in (1, 2):
                jrows = [
                    {
                        "qid": "q1",
                        "seed": seed,
                        "grades": [
                            {"label": "C01", "grade": 3, "reason": "target ok"},
                            {"label": "C02", "grade": 3, "reason": "tied alt"},
                        ],
                        "best_labels": ["C01", "C02"],
                    },
                    {
                        "qid": "q2",
                        "seed": seed,
                        "grades": [{"label": "C01", "grade": 3, "reason": "target ok"}],
                        "best_labels": ["C01"],
                    },
                    {
                        "qid": "q3",
                        "seed": seed,
                        "grades": [{"label": "C01", "grade": 3, "reason": "target ok"}],
                        "best_labels": ["C01"],
                    },
                ]
                mrows = [
                    {
                        "qid": r["qid"],
                        "seed": seed,
                        "new_to_orig_label": {g["label"]: g["label"] for g in r["grades"]},
                    }
                    for r in jrows
                ]
                (judge_dir / f"gpt-6-luna_seed{seed}.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in jrows)
                )
                (judge_dir / "private" / f"gpt-6-luna_seed{seed}_map.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in mrows)
                )

            out_p = root / "miss_audit.json"
            unused_cache = root / "unused_cache"
            rep = miss_audit_300.run_miss_audit(
                locked_summary_path=summary_p,
                bm25_rankings_path=bm25_p,
                dense_rankings_path=dense_p,
                dataset_dir=ds_dir,
                manifest_path=manifest_p,
                pool_key_path=pool_key_p,
                judge_dir=judge_dir,
                cache_dir=unused_cache,
                output_json=out_p,
            )
            self.assertFalse(unused_cache.exists())  # No empty dir created when dataset_dir is passed
            self.assertEqual(rep["regime"], "primary")
            self.assertIn("locked_summary_sha256", rep["provenance"])
            self.assertEqual(rep["summary"]["total_rank1_misses"], 2)
            self.assertEqual(
                rep["summary"]["classification_counts"],
                {"judged_in_pool": 1, "out_of_pool_pisa_only": 1},
            )
            by_q = {m["qid"]: m for m in rep["misses"]}
            self.assertEqual(by_q["q1"]["grade_relation"], "tied_both_3_3_possible_false_negative")
            self.assertEqual(by_q["q2"]["classification"], "out_of_pool_pisa_only")
            self.assertTrue(by_q["q2"]["retrieved_by_pisa"])
            self.assertFalse(by_q["q2"]["retrieved_by_dense"])

            # Verify dense-only out-of-pool classification (not mislabeled as pisa_only)
            dense_out_p = root / "dense_only.json"
            bm25_out_p = root / "bm25_no_d4.json"
            dense_out_p.write_text(
                json.dumps(
                    {
                        "dataset": "arxiv_silver_synth",
                        "arm": "dense:Qwen/Qwen3-Embedding-0.6B",
                        "corpus_sha256": c_sha,
                        "queries_sha256": q_sha,
                        "qrels_sha256": qr_sha,
                        "qids": qids,
                        "top_k": 5,
                        "rankings": {
                            "q1": [["d2", 0.9], ["d1", 0.1]],
                            "q2": [["d4", 0.99], ["d3", 0.1]],
                            "q3": [["d5", 0.9], ["d1", 0.1]],
                        },
                    }
                )
            )
            bm25_out_p.write_text(
                json.dumps(
                    {
                        "dataset": "arxiv_silver_synth",
                        "arm": "pisa_bm25",
                        "corpus_sha256": c_sha,
                        "queries_sha256": q_sha,
                        "qrels_sha256": qr_sha,
                        "qids": qids,
                        "top_k": 5,
                        "rankings": {
                            "q1": [["d2", 9.0], ["d1", 1.0]],
                            "q2": [["d5", 9.0], ["d3", 0.2]],
                            "q3": [["d5", 10.0], ["d1", 1.0]],
                        },
                    }
                )
            )
            rep_d = miss_audit_300.run_miss_audit(
                locked_summary_path=summary_p,
                bm25_rankings_path=bm25_out_p,
                dense_rankings_path=dense_out_p,
                dataset_dir=ds_dir,
                manifest_path=manifest_p,
                pool_key_path=pool_key_p,
                judge_dir=judge_dir,
                cache_dir=root / "tmp_cache",
                output_json=root / "miss_audit_dense.json",
            )
            by_qd = {m["qid"]: m for m in rep_d["misses"]}
            self.assertEqual(by_qd["q2"]["classification"], "out_of_pool_dense_only")
            self.assertFalse(by_qd["q2"]["retrieved_by_pisa"])
            self.assertTrue(by_qd["q2"]["retrieved_by_dense"])

            # Verify out_of_pool_both AND out_of_pool_unknown (truncated-depth cutoff) + sensitivity_regime + unsafe cache_dir guard
            both_b = root / "bm25_both.json"
            both_d = root / "dense_both.json"
            both_b.write_text(
                json.dumps(
                    {
                        "dataset": "arxiv_silver_synth",
                        "arm": "pisa_bm25",
                        "corpus_sha256": c_sha,
                        "queries_sha256": q_sha,
                        "qrels_sha256": qr_sha,
                        "qids": qids,
                        "top_k": 5,
                        "rankings": {
                            "q1": [["d2", 9.0], ["d1", 1.0]],
                            "q2": [["d4", 9.0], ["d3", 0.2]],
                            "q3": [["d5", 10.0], ["d1", 1.0]],
                        },
                    }
                )
            )
            both_d.write_text(
                json.dumps(
                    {
                        "dataset": "arxiv_silver_synth",
                        "arm": "dense:Qwen/Qwen3-Embedding-0.6B",
                        "corpus_sha256": c_sha,
                        "queries_sha256": q_sha,
                        "qrels_sha256": qr_sha,
                        "qids": qids,
                        "top_k": 5,
                        "rankings": {
                            "q1": [["d2", 0.9], ["d1", 0.1]],
                            "q2": [["d4", 0.99], ["d3", 0.1]],
                            "q3": [["d5", 0.9], ["d1", 0.1]],
                        },
                    }
                )
            )
            rep_both = miss_audit_300.run_miss_audit(
                locked_summary_path=summary_p,
                bm25_rankings_path=both_b,
                dense_rankings_path=both_d,
                dataset_dir=ds_dir,
                manifest_path=manifest_p,
                pool_key_path=pool_key_p,
                judge_dir=judge_dir,
                cache_dir=root / "tmp_cache",
                output_json=root / "miss_audit_both.json",
            )
            self.assertEqual({m["qid"]: m["classification"] for m in rep_both["misses"]}["q2"], "out_of_pool_both")

            # Add depth=1 sensitivity regime where empty q2 gets no hits -> out_of_pool_unknown (even though d4 is at rank 2 > depth)
            sum_sens = json.loads(summary_p.read_text(encoding="utf-8"))
            sum_sens["provenance"]["arxiv_silver_synth"]["candidate_depth"] = {
                "requested_bm25_depth": 1,
                "requested_dense_depth": 1,
                "fusion_eval_top_k": 5,
            }
            sum_sens["sensitivity_analyses"] = {
                "max_drop_0.010": {
                    "encoders_summary": {
                        "dense:Qwen/Qwen3-Embedding-0.6B": {
                            "locked_config": "convex_minmax_a0.50",
                            "locked_config_params": {"method": "convex_minmax", "alpha_bm25": 0.5},
                            "datasets": {
                                "arxiv_silver_synth": {
                                    "locked_global": {
                                        "metrics": {"success@1": {"mean": round(1 / 3, 4)}}
                                    }
                                }
                            },
                        }
                    }
                }
            }
            sum_sens_p = root / "locked_sens.json"
            sum_sens_p.write_text(json.dumps(sum_sens), encoding="utf-8")
            empty_q2_b = root / "bm25_q2_empty.json"
            empty_q2_d = root / "dense_q2_empty.json"
            empty_q2_b.write_text(
                json.dumps(
                    {
                        "dataset": "arxiv_silver_synth",
                        "arm": "pisa_bm25",
                        "corpus_sha256": c_sha,
                        "queries_sha256": q_sha,
                        "qrels_sha256": qr_sha,
                        "qids": qids,
                        "top_k": 5,
                        "rankings": {
                            "q1": [["d2", 9.0], ["d1", 1.0]],
                            "q2": [["d99", 9.0], ["d4", 8.0]],
                            "q3": [["d5", 10.0], ["d1", 1.0]],
                        },
                    }
                )
            )
            empty_q2_d.write_text(
                json.dumps(
                    {
                        "dataset": "arxiv_silver_synth",
                        "arm": "dense:Qwen/Qwen3-Embedding-0.6B",
                        "corpus_sha256": c_sha,
                        "queries_sha256": q_sha,
                        "qrels_sha256": qr_sha,
                        "qids": qids,
                        "top_k": 5,
                        "rankings": {
                            "q1": [["d2", 0.9], ["d1", 0.1]],
                            "q2": [["d99", 0.9], ["d4", 0.8]],
                            "q3": [["d5", 0.9], ["d1", 0.1]],
                        },
                    }
                )
            )
            rep_sens = miss_audit_300.run_miss_audit(
                locked_summary_path=sum_sens_p,
                bm25_rankings_path=empty_q2_b,
                dense_rankings_path=empty_q2_d,
                dataset_dir=ds_dir,
                manifest_path=manifest_p,
                pool_key_path=pool_key_p,
                judge_dir=judge_dir,
                cache_dir=root / "tmp_cache",
                sensitivity_regime="max_drop_0.010",
                output_json=root / "miss_audit_sens.json",
            )
            self.assertEqual(rep_sens["regime"], "max_drop_0.010")
            self.assertEqual(rep_sens["sensitivity_regime"], "max_drop_0.010")
            # At depth=1, d99 won rank-1 via truncated lists; verify d99 retrieved_by_pisa=True at depth 1 while a true miss with empty lists produces unknown:
            empty_q2_b_data = json.loads(empty_q2_b.read_text())
            empty_q2_b_data["rankings"]["q2"] = [["d1", 9.0], ["d99", 8.0]]  # d99 beyond depth=1
            empty_q2_b.write_text(json.dumps(empty_q2_b_data))
            empty_q2_d_data = json.loads(empty_q2_d.read_text())
            empty_q2_d_data["rankings"]["q2"] = []
            empty_q2_d.write_text(json.dumps(empty_q2_d_data))
            # Both lists on q2 missing d99 within depth=1, let d1 win; now swap empty q2 lists for true out_of_pool_unknown:
            empty_q2_b_data["rankings"]["q2"] = []
            empty_q2_b.write_text(json.dumps(empty_q2_b_data))
            rep_unk = miss_audit_300.run_miss_audit(
                locked_summary_path=sum_sens_p,
                bm25_rankings_path=empty_q2_b,
                dense_rankings_path=empty_q2_d,
                dataset_dir=ds_dir,
                manifest_path=manifest_p,
                pool_key_path=pool_key_p,
                judge_dir=judge_dir,
                cache_dir=root / "tmp_cache",
                sensitivity_regime="max_drop_0.010",
                output_json=root / "miss_audit_unk.json",
            )
            q2_unk = {m["qid"]: m for m in rep_unk["misses"]}["q2"]
            self.assertEqual(q2_unk["classification"], "out_of_pool_unknown")
            self.assertFalse(q2_unk["retrieved_by_pisa"])

            unsafe_link = root / "bad_cache_link"
            unsafe_link.symlink_to("/home/rahul/searchis")
            with self.assertRaises(ValueError):
                miss_audit_300.run_miss_audit(
                    locked_summary_path=summary_p,
                    bm25_rankings_path=bm25_p,
                    dense_rankings_path=dense_p,
                    dataset_dir=ds_dir,
                    manifest_path=manifest_p,
                    pool_key_path=pool_key_p,
                    judge_dir=judge_dir,
                    cache_dir=unsafe_link,
                    output_json=root / "should_fail_cache.json",
                )


if __name__ == "__main__":
    unittest.main()
