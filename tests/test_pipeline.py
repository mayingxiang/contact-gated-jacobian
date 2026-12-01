import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from contact_gated_jacobian.core.bundle import load_bundle
from contact_gated_jacobian.evaluation import contiguity, dms, functional_sites, structure
from contact_gated_jacobian.pipeline import bundles
from contact_gated_jacobian.pipeline.shuffle_audit import hypergeometric_z, induced_edge_z, replicate_seed
from contact_gated_jacobian.stats.paired import cohort_hash, compare, paired
from tests.helpers import synthetic_protein, write_annotations, write_pdb


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.protein = synthetic_protein(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_gated_bundles_and_jacobian_convention(self):
        status = bundles.of3_gated_bundles(self.root, "toy", alphas=(5.0,), shuffle_rng=np.random.RandomState(0))
        self.assertEqual(status, "ok")
        gated = load_bundle(self.root, "toy", "esmc_of3gated_a5")
        esmc = load_bundle(self.root, "toy", "esmc")
        j = np.asarray(esmc["coupling"], dtype=np.float64)
        np.fill_diagonal(j, 0)
        c = self.protein["contacts"].astype(float)
        np.testing.assert_allclose(gated["coupling"], (j * (1 + 5 * c)).astype(np.float32))
        self.assertEqual(gated["eigenvectors"].dtype, np.float32)
        self.assertEqual(gated["eigenvectors"].shape, (60, 60))
        self.assertEqual(gated["coupling_apc"].dtype, np.float64)
        for method in ("esmc_of3gated_hard", "esmc_of3gated_shuf_a5", "esmc_of3gated_shuf_hard"):
            self.assertTrue((self.root / "toy" / method / f"{method}_data.npy").exists())

    def test_standard_convention_keeps_ten_modes(self):
        bundles.of3_gated_bundles(self.root, "toy", alphas=(5.0,), hard=False, convention="standard")
        self.assertEqual(load_bundle(self.root, "toy", "esmc_of3gated_a5")["eigenvectors"].shape, (60, 10))

    def test_low_coverage_is_skipped(self):
        oracle_path = self.root / "toy" / "oracle_of3pred_adj" / "oracle_of3pred_adj_data.npy"
        oracle = np.load(oracle_path, allow_pickle=True).item()
        oracle["position_map"] = np.arange(1000, 1060)
        np.save(oracle_path, oracle)
        self.assertTrue(bundles.of3_gated_bundles(self.root, "toy").startswith("low_coverage"))


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "results"
        self.protein = synthetic_protein(self.root)
        bundles.of3_gated_bundles(self.root, "toy", alphas=(5.0,), hard=False)
        self.metadata = Path(self.tmp.name) / "meta.csv"
        self.metadata.write_text("slug,uniprot_accession\ntoy,P00000\n")
        self.annotations = write_annotations(Path(self.tmp.name) / "sites.json", "P00000", self.protein["sequence"],
                                             [("Active site", p) for p in range(11, 23)])

    def tearDown(self):
        self.tmp.cleanup()

    def test_functional_sites_union_and_seeded_null(self):
        payload = json.loads(self.annotations.read_text())["annotations"]
        rows, summary = functional_sites.score(self.root, payload, {"toy": "P00000"},
                                               ["esmc", "esmc_of3gated_a5"], n_random=200)
        again, _ = functional_sites.score(self.root, payload, {"toy": "P00000"}, ["esmc_of3gated_a5"], n_random=200)
        gated = [r for r in rows if r["method"] == "esmc_of3gated_a5"][0]
        self.assertEqual(gated["enrich_z"], again[0]["enrich_z"])
        self.assertGreater(gated["enrich_z"], 2)
        self.assertEqual(len(summary), 2)

    def test_dms_contingency_and_haldane(self):
        positions = np.arange(1, 21)
        sensitivity = np.zeros(20)
        sensitivity[:3] = 10
        table = dms.contingency(positions, sensitivity, np.array([1, 2, 5]))
        self.assertEqual((table["a"], table["b"], table["c"], table["d"]), (2, 1, 1, 16))
        self.assertAlmostEqual(table["odds_ratio_haldane05"], (2.5 * 16.5) / (1.5 * 1.5))

    def test_dms_sensitivity_definitions(self):
        csv_path = Path(self.tmp.name) / "dms.csv"
        with csv_path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["mutant", "DMS_score"])
            writer.writerows([["A1C", -2], ["A1D", -4], ["G2C", 1], ["G2D", 3], ["A1C:G2C", 9]])
        data = dms.load_singles(csv_path)
        self.assertEqual(data["n_mutations"], 4)
        positions, values = dms.positional_sensitivity(data, "mean_abs_effect")
        np.testing.assert_allclose(values, [3, 2])
        _, negative = dms.positional_sensitivity(data, "neg_mean_effect")
        np.testing.assert_allclose(negative, [3, -2])

    def test_structure_axis_on_synthetic_structure(self):
        pdb = write_pdb(Path(self.tmp.name) / "toy.pdb", self.protein["coords"], self.protein["sequence"])
        from contact_gated_jacobian.core.structure import contact_map, load_chain

        coords, ids, seq = load_chain(pdb, "A")
        result = structure.score_method(load_bundle(self.root, "toy", "esmc_of3gated_a5"),
                                        {i: i for i in range(60)}, seq, contact_map(coords), ids, n_random=100)
        self.assertEqual(result["status"], "ok")
        self.assertIn("mean_density_zscore", result["summary"])

    def test_contiguity_on_own_graph(self):
        payload = json.loads(self.annotations.read_text())["annotations"]
        rows, summary = contiguity.score(self.root, payload, {"toy": "P00000"}, ["esmc_of3gated_a5"], "of3", n_random=50)
        self.assertEqual(summary[0]["n_proteins"], 1)


class StatsTests(unittest.TestCase):
    def test_paired_and_reflection(self):
        scores = {"a": {f"p{i}": float(i) for i in range(12)}, "b": {f"p{i}": float(i) - 1 for i in range(12)}}
        result = compare(scores, "z", ["a", "b"], n_boot=500)
        forward = [r for r in result["pairs"] if r["method"] == "a"][0]
        reverse = [r for r in result["pairs"] if r["method"] == "b"][0]
        self.assertAlmostEqual(forward["mean"], 1.0)
        self.assertAlmostEqual(reverse["mean"], -1.0)
        self.assertAlmostEqual(forward["ci95_lo"], -reverse["ci95_hi"])
        self.assertEqual(result["cohort"]["cohort_sha256"], cohort_hash(sorted(scores["a"])))

    def test_missing_values_give_no_interval(self):
        self.assertIsNone(paired([1.0, None], [0.0, 0.0], 100, 0, "k")["mean"])


class ClosedFormTests(unittest.TestCase):
    def test_hypergeometric_z_matches_simulation(self):
        rng = np.random.default_rng(0)
        mask = np.zeros(50, bool)
        mask[:10] = True
        draws = np.array([mask[rng.choice(50, 12, replace=False)].sum() for _ in range(20000)])
        z_sim = (6 - draws.mean()) / draws.std()
        self.assertAlmostEqual(hypergeometric_z(50, 10, 12, 6), z_sim, delta=0.05)

    def test_induced_edge_z_matches_simulation(self):
        rng = np.random.default_rng(1)
        g = (rng.random((30, 30)) < 0.2).astype(int)
        g = np.triu(g, 1)
        g = g + g.T
        chosen = np.arange(8)
        observed = g[np.ix_(chosen, chosen)].sum() / 2
        draws = []
        for _ in range(20000):
            s = rng.choice(30, 8, replace=False)
            draws.append(g[np.ix_(s, s)].sum() / 2)
        z_sim = (observed - np.mean(draws)) / np.std(draws)
        self.assertAlmostEqual(induced_edge_z(g, chosen), z_sim, delta=0.05)

    def test_replicate_seed_is_stable(self):
        self.assertEqual(replicate_seed("toy", 0), replicate_seed("toy", 0))
        self.assertNotEqual(replicate_seed("toy", 0), replicate_seed("toy", 1))


if __name__ == "__main__":
    unittest.main()


class ReleaseFixTests(unittest.TestCase):
    def test_pdb_chain_detected_without_chain_argument(self):
        from contact_gated_jacobian.core.structure import load_predicted_chain
        from tests.helpers import helix_coordinates

        with tempfile.TemporaryDirectory() as tmp:
            pdb = write_pdb(Path(tmp) / "x.pdb", helix_coordinates(20), "A" * 20, chain="B")
            coords, sequence = load_predicted_chain(pdb)
            self.assertEqual((coords.shape[0], sequence), (20, "A" * 20))

    def test_panel_inputs_write_manifest(self):
        from contact_gated_jacobian.core.bundle import read_csv
        from contact_gated_jacobian.data.panels import panel_inputs

        with tempfile.TemporaryDirectory() as tmp:
            seqs = Path(tmp) / "s.json"
            seqs.write_text(json.dumps({"p1": {"uniprot_acc": "P1", "sequence": "ACDE"}}))
            panel_inputs(seqs, Path(tmp) / "inputs", Path(tmp) / "meta.csv")
            row = read_csv(Path(tmp) / "inputs" / "panel_samples.csv")[0]
            self.assertEqual(row["status"], "ready")
            self.assertTrue(Path(row["sequence_file"]).exists())

    def test_esmfold2_rule_names(self):
        from contact_gated_jacobian.models.esmfold2 import method_name

        self.assertEqual(method_name(4), "esmfold2")
        self.assertEqual(method_name(1), "esmfold2_minsep1")

    def test_contiguity_common_cohort(self):
        rows = [{"slug": s, "method": m, "lcc_frac": 0.5, "lcc_frac_z": 1.0, "n_func_in_sector": 2, "n_func_in_lcc": 1}
                for s, m in (("a", "x"), ("a", "y"), ("b", "x"))]
        summary = contiguity.common_cohort_summary(rows, ["x", "y"])
        self.assertEqual([r["n_proteins"] for r in summary], [1, 1])

    def test_locked_cohort_is_read_not_derived(self):
        import tempfile

        from contact_gated_jacobian.pipeline import benchmark
        from contact_gated_jacobian.stats.paired import cohort_hash

        scores = {"x": {"a": 1.0, "b": 2.0, "c": 3.0}, "y": {"a": 1.0, "b": float("inf"), "c": 3.0}}
        key = cohort_hash(["a", "c"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ids.json"
            path.write_text(json.dumps({key: ["a", "c"], cohort_hash(["a", "b"]): ["a", "b"]}))
            self.assertEqual(benchmark.locked_identities(key, scores, ["x", "y"], path), ["a", "c"])
            with self.assertRaises(ValueError):
                benchmark.locked_identities(cohort_hash(["a", "b"]), scores, ["x", "y"], path)
            with self.assertRaises(KeyError):
                benchmark.locked_identities("0" * 64, scores, ["x", "y"], path)
        by_label = {a.label: a for a in benchmark.analyses()}
        reported = json.loads((benchmark.REPO_DATA / "reported/cohort_hashes.json").read_text())
        self.assertEqual(by_label["dms_parents"].locked_cohort, reported["dms_parents"]["cohort_sha256"])
        shipped = json.loads((benchmark.REPO_DATA / "reported/cohort_identities.json").read_text())
        self.assertEqual(len(shipped[benchmark.DMS_PARENTS_COHORT]), reported["dms_parents"]["n"])
        self.assertEqual(by_label["dms_parents_all_scored"].scores_from, "dms_parents")
        for label in ("dms_table1", "dms_conservation"):
            locked = by_label[label].locked_cohort
            self.assertEqual(locked, reported[label]["cohort_sha256"])
            self.assertEqual(len(shipped[locked]), reported[label]["n"])
            self.assertEqual(cohort_hash(shipped[locked]), locked)
        for definition in benchmark.DMS_ALTERNATIVE_SENSITIVITY:
            for base in ("dms_parents", "dms_conservation"):
                item = by_label[f"{base}_{definition}"]
                self.assertEqual(item.options["sensitivity_method"], definition)
                self.assertEqual(item.locked_cohort, by_label[base].locked_cohort)
                self.assertEqual(item.methods, by_label[base].methods)

    def test_benchmark_registry_labels(self):
        from contact_gated_jacobian.pipeline.benchmark import analyses

        labels = {a.label for a in analyses()}
        self.assertIn("gated_sca", labels)
        self.assertIn("heldout", labels)
        self.assertFalse({"curated_per_sector", "structure_exact_domain", "ood"} & labels)
        reported = set(json.loads((Path(__file__).resolve().parents[1] / "data/reported/cohort_hashes.json").read_text()))
        self.assertTrue({"curated_parents", "dms_parents", "heldout", "structure_parents"} <= reported)
