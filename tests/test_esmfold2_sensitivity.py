import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from contact_gated_jacobian.cli import main
from contact_gated_jacobian.core.bundle import load_bundle, read_csv, save_bundle
from contact_gated_jacobian.evaluation import functional_sites
from contact_gated_jacobian.models import esmfold2
from contact_gated_jacobian.pipeline import bundles, esmfold2_sensitivity as sensitivity
from contact_gated_jacobian.stats.paired import cohort_hash, paired
from tests.helpers import synthetic_protein, write_annotations


class Esmfold2ContactRuleTests(unittest.TestCase):
    def test_gate_rejects_equal_length_different_position_map(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protein = synthetic_protein(root)
            method = "esmfold2_minsep1"
            contact_dir = root / "toy" / method
            esmfold2.write_bundle(contact_dir, protein["contacts"], protein["sequence"], np.arange(59, -1, -1),
                                 plddt=0.5, min_separation=1, method=method)
            self.assertEqual(bundles.esmfold2_gated_bundles(root, "toy", (5,), method),
                             "sequence_or_position_map_mismatch")
            self.assertFalse((root / "toy/esmc_esmfold2gated_a5").exists())

    def test_summary_uses_the_specific_locked_cohort_and_historical_seed_keys(self):
        label, method, reference = sensitivity.COMPARISONS[0]
        cohorts = {key: ["a", "b", "c"] for key, _, _ in sensitivity.COMPARISONS}
        cohorts[label] = ["a", "b", "d"]
        original = {name: dict(a=0.0, b=0.3, c=100.0, d=0.9) for name in sensitivity.METHODS}
        original[method] = dict(a=0.5, b=0.0, c=-100.0, d=0.7)
        rows = sensitivity.geometry_rows(original, original, cohorts, n_boot=13, seed=0)
        got = next(row for row in rows if row["label"] == label and row["arm"] == "original"
                   and row["kind"] == "paired")
        expected = paired([0.5, 0.0, 0.7], [0.0, 0.3, 0.9], 13, 0,
                          label, "enrich_z", method, reference)
        self.assertEqual(len(rows), 45)
        self.assertEqual({key: got[key] for key in expected}, expected)
        del original[method]["d"]
        with self.assertRaisesRegex(ValueError, "no finite scores for 1 locked assays"):
            sensitivity.geometry_rows(original, original, cohorts, n_boot=13, seed=0)

    def test_cli_reads_alternate_bundles_under_canonical_names(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            results = work / "results"
            protein = synthetic_protein(results)
            bundles.of3_gated_bundles(results, "toy", alphas=(5,), hard=False)
            metadata = work / "metadata.csv"
            metadata.write_text("slug,uniprot_accession\ntoy,P00000\n")
            annotations = write_annotations(work / "sites.json", "P00000", protein["sequence"],
                                             [("Active site", p) for p in range(11, 23)])
            alt_graph = "esmfold2_minsep1"
            esmfold2.write_bundle(results / "toy" / alt_graph, protein["contacts"], protein["sequence"],
                                 np.arange(60), plddt=0.5, min_separation=1, method=alt_graph)
            self.assertEqual(bundles.esmfold2_gated_bundles(results, "toy", contacts_method=alt_graph,
                                                          prefix="esmc_esmfold2orig"), "ok")
            # Canonical filenames in a separate reference tree exercise the historical scorer keys.
            reference = work / "reference"
            for method in sensitivity.METHODS:
                source = sensitivity.ORIGINAL_BUNDLES.get(method, method)
                save_bundle(reference / "toy" / method, method, load_bundle(results, "toy", source), {})
            self.assertEqual(functional_sites.run(reference, annotations, metadata, work / "masked",
                                                  sensitivity.METHODS, seed=0, n_random=2000), 0)

            cohort_file = work / "cohorts.json"
            entries = [{"label": label, "metric": "enrich_z", "identities": ["toy"]}
                       for label, _, _ in sensitivity.COMPARISONS]
            cohort_file.write_text(json.dumps({"cohorts": entries[:-1]}))
            with self.assertRaisesRegex(ValueError, "missing locked geometry cohorts"):
                sensitivity.locked_cohorts(cohort_file)
            entries[0].update(n=1, sha256="mismatch")
            cohort_file.write_text(json.dumps({"cohorts": entries}))
            with self.assertRaisesRegex(ValueError, "digest does not match"):
                sensitivity.locked_cohorts(cohort_file)
            entries[0]["sha256"] = cohort_hash(["toy"])
            cohort_file.write_text(json.dumps({"cohorts": entries}))

            output = work / "analysis"
            masked = work / "masked/functional_site_per_sample.csv"
            self.assertEqual(main(["analysis", "esmfold2-contact-rule", "--results-root", str(results),
                                   "--annotations", str(annotations), "--metadata", str(metadata),
                                   "--masked-scores", str(masked), "--cohort-manifest", str(cohort_file),
                                   "--output", str(output), "--n-boot", "13", "--seed", "0"]), 0)
            self.assertEqual(read_csv(output / "original/functional_site_per_sample.csv"), read_csv(masked))
            comparisons = read_csv(output / "geometry_paired_summary.csv")
            contrasts = [row for row in comparisons if row["arm"] == "masked_minus_original"]
            self.assertEqual(len(contrasts), 5)
            self.assertTrue(all(float(row["mean"]) == 0.0 for row in contrasts))
            self.assertIn(str(cohort_file), json.loads((output / "run_meta.json").read_text())["inputs"])
