import unittest
from unittest.mock import patch

import igraph as ig
import numpy as np
import pandas as pd

from metrics.diffusion import calibrate_transmission_probabilities
from metrics.hierarchy import calc_s_core_max
from utils.graph_utils import build_graph_safe, get_clean_distances, get_clean_weights
from validation.null_models import run_statistical_significance_test
from validation.qap import paper_qap_snapshot


class PaperReproductionTests(unittest.TestCase):
    def test_graph_builder_matches_notebook_columns_and_nan_policy(self):
        frame = pd.DataFrame({
            "source_author_id": ["a", "b"],
            "target_author_id": ["b", "a"],
            "hybrid_weight": [0.4, np.nan],
            "cosine_similarity": [0.8, 0.9],
        })
        graph = build_graph_safe(frame, "hybrid_weight")
        self.assertEqual(graph.es.attributes(), ["hybrid_weight"])
        self.assertEqual(graph.es["hybrid_weight"], [0.4, 0.0])

    def test_clean_weight_and_distance_helpers_match_notebook(self):
        graph = ig.Graph(edges=[(0, 1)], directed=True)
        self.assertEqual(get_clean_weights(graph, "missing"), [1.0])
        graph.es["weight"] = [0.0]
        self.assertTrue(np.isclose(get_clean_distances(graph, "weight")[0], 1e9))

    def test_paper_s_core_fast_pruning(self):
        graph = ig.Graph(edges=[(0, 1), (1, 2), (2, 0)], directed=True)
        graph.es["weight"] = [1.0, 1.0, 1.0]
        self.assertAlmostEqual(calc_s_core_max(graph, "weight"), 2.0)

    def test_diffusion_probability_uses_weight_over_max(self):
        result = calibrate_transmission_probabilities(np.array([0.5, 1.0]))
        self.assertTrue(np.allclose(result, [0.08, 0.15]))

    def test_null_test_uses_paper_upper_tail(self):
        observed = ig.Graph(edges=[(0, 1)], directed=True)
        observed["score"] = 5.0
        null_one, null_two = observed.copy(), observed.copy()
        null_one["score"], null_two["score"] = 1.0, 2.0
        metric = lambda graph, _weight: graph["score"]
        with patch(
            "validation.null_models.generate_degree_preserving_null_graph",
            side_effect=[null_one, null_two],
        ):
            result = run_statistical_significance_test(observed, metric, n_permutations=2)
        self.assertAlmostEqual(result["p_value"], 1.0 / 3.0)

    def test_qap_snapshot_matches_paper_figure_cell(self):
        qap = paper_qap_snapshot()
        self.assertEqual(qap["Early_AvsB"]["obs"], 0.47727)
        self.assertEqual(qap["Dev_AvsPlacebo"]["obs"], 0.64387)


if __name__ == "__main__":
    unittest.main()
