import unittest

import numpy as np

from contact_gated_jacobian.core import gate, readout, seeds, structure
from contact_gated_jacobian.core.graph import clustering_coefficient, connected_components, contact_density, \
    largest_connected_component_size
from tests.helpers import helix_coordinates


class ReadoutTests(unittest.TestCase):
    def test_apc_matches_formula_and_zeroes_diagonal(self):
        rng = np.random.default_rng(1)
        m = np.abs(rng.normal(size=(8, 8)))
        m = (m + m.T) / 2
        out = readout.apc(m)
        expected = m - np.outer(m.mean(1), m.mean(0)) / m.mean()
        np.fill_diagonal(expected, 0)
        np.testing.assert_allclose(out, expected)

    def test_zero_input_diagonal_changes_means_only_when_diagonal_nonzero(self):
        m = np.ones((5, 5)) + np.eye(5)
        self.assertFalse(np.allclose(readout.apc(m), readout.apc(m, zero_input_diagonal=True)))
        z = m.copy()
        np.fill_diagonal(z, 0)
        np.testing.assert_allclose(readout.apc(z), readout.apc(z, zero_input_diagonal=True))

    def test_eigenmodes_sorted_descending(self):
        m = np.diag([1.0, 3.0, 2.0])
        vectors, values = readout.eigenmodes(m)
        np.testing.assert_allclose(values, [3, 2, 1])
        self.assertEqual(int(np.argmax(np.abs(vectors[:, 0]))), 1)

    def test_extract_sectors_threshold_rule(self):
        v = np.zeros((20, 2))
        v[[3, 7], 0] = 1.0
        v[:, 1] = 0.1
        sectors = readout.extract_sectors(v, n_sectors=5, threshold_std=1.5)
        self.assertEqual(len(sectors), 2)
        self.assertEqual(sectors[0].tolist(), [3, 7])
        self.assertEqual(sectors[1].tolist(), [])

    def test_gated_block_is_recovered(self):
        rng = np.random.default_rng(0)
        j = np.abs(rng.normal(size=(40, 40)))
        j = (j + j.T) / 2
        c = np.zeros((40, 40))
        c[5:15, 5:15] = 1
        np.fill_diagonal(c, 0)
        vectors, _ = readout.eigenmodes(readout.apc(gate.soft_gate(j, c, 5.0), zero_input_diagonal=True))
        top = set(readout.extract_sectors(vectors, 1)[0].tolist())
        self.assertTrue(top and top <= set(range(5, 15)))


class GateTests(unittest.TestCase):
    def test_gate_formulas(self):
        j = np.full((3, 3), 2.0)
        c = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=float)
        np.testing.assert_allclose(gate.soft_gate(j, c, 5.0)[0, 1], 12.0)
        np.testing.assert_allclose(gate.hard_mask(j, c)[0, 2], 0.0)
        self.assertEqual(gate.alpha_tag(0.5), "0p5")
        self.assertEqual(gate.alpha_tag(5.0), "5")

    def test_contacts_reindexed_through_canonical_positions(self):
        contacts = np.zeros((4, 4))
        contacts[0, 3] = contacts[3, 0] = 1
        out, coverage = gate.contacts_in_coupling_space(np.array([10, 13, 99]), contacts, np.array([10, 11, 12, 13]))
        self.assertEqual(out[0, 1], 1)
        self.assertAlmostEqual(coverage, 2 / 3)

    def test_shuffle_preserves_count_and_symmetry(self):
        c = np.zeros((30, 30))
        idx = np.triu_indices(30, 1)
        c[idx[0][:40], idx[1][:40]] = 1
        c = c + c.T
        s = gate.shuffled_contacts(c, np.random.RandomState(0))
        self.assertEqual(int(np.triu(s, 1).sum()), 40)
        np.testing.assert_array_equal(s, s.T)


class StructureTests(unittest.TestCase):
    def test_contact_map_excludes_near_neighbours(self):
        coords = helix_coordinates(30)
        c = structure.contact_map(coords)
        self.assertTrue(np.all(c[np.abs(np.subtract.outer(range(30), range(30))) <= 3] == 0))
        np.testing.assert_array_equal(c, c.T)
        self.assertGreater(c.sum(), 0)

    def test_global_alignment_identity_and_gap(self):
        self.assertEqual(structure.global_alignment("ACDEF", "ACDEF"), {i: i for i in range(5)})
        mapping = structure.global_alignment("ACDEFGH", "ACDGH")
        self.assertEqual(mapping[0], 0)
        self.assertEqual(mapping[6], 4)


class GraphTests(unittest.TestCase):
    def test_graph_statistics(self):
        a = np.zeros((5, 5), dtype=int)
        for i, j in ((0, 1), (1, 2), (0, 2), (3, 4)):
            a[i, j] = a[j, i] = 1
        self.assertEqual(largest_connected_component_size(a), 3)
        self.assertEqual(sorted(map(len, connected_components(a))), [2, 3])
        self.assertAlmostEqual(contact_density(a), 4 / 10)
        self.assertAlmostEqual(clustering_coefficient(a), 1.0)


class SeedTests(unittest.TestCase):
    def test_seed_is_stable_and_unit_specific(self):
        self.assertEqual(seeds.seed_for(0, "a", "m"), seeds.seed_for(0, "a", "m"))
        self.assertNotEqual(seeds.seed_for(0, "a", "m"), seeds.seed_for(0, "a", "n"))
        self.assertEqual(seeds.rng_for(0, "a").randint(1 << 30), seeds.rng_for(0, "a").randint(1 << 30))


if __name__ == "__main__":
    unittest.main()
