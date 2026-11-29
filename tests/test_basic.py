import unittest
import numpy as np
from cnsim.simulate import simulate_clones
from cnsim.trees import (neighbor_joining_clades, upgma_clades, rf_distance,
                         patristic_distances, l1_distance_matrix)


class TestSandbox(unittest.TestCase):
    def test_simulation_shape_and_range(self):
        sim = simulate_clones(10, np.random.default_rng(0))
        self.assertEqual(sim["cn"].shape, (10, 400))
        self.assertTrue(sim["cn"].min() >= 0)

    def test_nj_recovers_additive_tree(self):
        rng = np.random.default_rng(1)
        for _ in range(5):
            sim = simulate_clones(12, rng)
            D = patristic_distances(sim["children"], sim["branch_len"], 12)
            truth = list(sim["clades"].values())
            self.assertEqual(rf_distance(truth, neighbor_joining_clades(D), 12), 0.0)

    def test_upgma_recovers_ultrametric_tree(self):
        # distances from a perfectly clock-like tree: UPGMA must recover it
        D = np.array([[0, 2, 6, 6], [2, 0, 6, 6], [6, 6, 0, 2], [6, 6, 2, 0]], float)
        truth = [frozenset({0, 1}), frozenset({2, 3}), frozenset({0, 1, 2, 3})]
        self.assertEqual(rf_distance(truth, upgma_clades(D), 4), 0.0)

    def test_distance_matrix_is_symmetric(self):
        X = np.random.default_rng(2).normal(size=(6, 20))
        D = l1_distance_matrix(X)
        self.assertTrue(np.allclose(D, D.T))
        self.assertTrue(np.allclose(np.diag(D), 0))


if __name__ == "__main__":
    unittest.main()
