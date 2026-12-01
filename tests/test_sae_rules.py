import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from contact_gated_jacobian.models import esmc_sae


class SaeRuleTests(unittest.TestCase):
    def setUp(self):
        z = np.zeros((30, 4), dtype=np.float32)
        z[0:5, 0] = [1, 2, 3, 4, 5]        # 5 residues, total 15, peak 5
        z[0:20, 1] = 1.0                   # 20 residues: too broad for "specific"
        z[10:13, 2] = [9, 0.5, 0.5]        # 3 residues, total 10, peak 9
        z[25, 3] = 7.0                     # one residue: never a sector
        self.z = z

    def test_specific_rule(self):
        sectors, features = esmc_sae.rule_sectors(self.z, **esmc_sae.SELECTION_RULES["esmc_sae_specific"])
        self.assertEqual(features, [0, 2])
        self.assertEqual(sectors[0].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(sectors[1].tolist(), [10, 11, 12])

    def test_peak_rule_keeps_ten_most_active(self):
        sectors, features = esmc_sae.rule_sectors(self.z, **esmc_sae.SELECTION_RULES["esmc_sae_peak"])
        self.assertEqual(features, [2, 0, 1])
        self.assertEqual(sectors[0][0], 10)
        self.assertEqual(sorted(sectors[1].tolist()), [0, 1, 2, 3, 4])
        self.assertEqual(len(sectors[2]), 10)

    def test_concentration_rule(self):
        _sectors, features = esmc_sae.rule_sectors(self.z, **esmc_sae.SELECTION_RULES["esmc_sae_conc"])
        self.assertEqual(features, [2, 0, 1])  # 0.9, 0.33, 0.05

    def test_unknown_rule(self):
        with self.assertRaises(ValueError):
            esmc_sae.rule_sectors(self.z, "mass")


    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
    def test_checkpoint_round_trip(self):
        import torch

        sae = esmc_sae.make_sae(6, 12, 3)
        mean, std = np.zeros(6, dtype=np.float32), np.ones(6, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sae.pt"
            torch.save({"state_dict": sae.state_dict(), "mean": mean, "std": std, "layer": 24, "k": 3}, path)
            loaded, m, s, layer = esmc_sae.load(path, device="cpu")
        x = np.random.default_rng(0).normal(size=(5, 6)).astype(np.float32)
        self.assertEqual(layer, 24)
        np.testing.assert_array_equal(esmc_sae.encode(loaded, (x - m) / s, "cpu"), esmc_sae.encode(sae, x, "cpu"))
        self.assertTrue(np.all((esmc_sae.encode(loaded, x, "cpu") > 0).sum(axis=1) <= 3))


if __name__ == "__main__":
    unittest.main()
