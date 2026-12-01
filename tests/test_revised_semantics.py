"""Controlled regression checks for corrected analysis conventions."""
from itertools import combinations
import unittest

import igraph as ig
import numpy as np
import pandas as pd
from scipy import sparse

from semantic_decomposition.data import KEYS, aggregate
from semantic_decomposition.metrics import Network, empirical_test, exact_core, holm, rank_unit
from semantic_decomposition.supplementary import aligned_matrix, calibrate, cascade, indexed_for_cascade, qap_compare
from utils.graph_utils import log_minmax_normalize


class RevisionTests(unittest.TestCase):
    def setUp(self):
        self.edges = pd.DataFrame([(a,b,f,s) for a,b,f,s in
            [("a","b",0.,.2),("b","a",1.,.2),("b","c",.25,.6),("c","a",.4,.9)]],
            columns=KEYS+["frequency","semantic"])

    def test_aggregation_counts_replies_and_filters_loops_or_missing(self):
        records = pd.DataFrame([("a","b"),("a","b"),("b","a"),("c","c"),(None,"b")],columns=KEYS)
        self.assertEqual(aggregate(records).to_records(index=False).tolist(),[("a","b",2),("b","a",1)])
        np.testing.assert_allclose(log_minmax_normalize(pd.Series([1,3,7])),[0.,.5,1.])
        np.testing.assert_equal(log_minmax_normalize(pd.Series([1,1])).to_numpy(),[0.,0.])
        with self.assertRaises(ValueError):
            log_minmax_normalize(pd.Series([1,np.nan]))

    def test_offset_and_dyad_permutation(self):
        net = Network(self.edges)
        f = net.frequency
        ids, edges = net.names.tolist(), net.graph.get_edgelist()
        np.testing.assert_allclose(net.weights("O"),.5*f + .5*np.mean(self.edges.semantic))
        for model in ("A","B","O","P"):
            np.testing.assert_array_equal(net.weights(model,0),f)
            self.assertEqual(len(net.weights(model,seed=42)),len(self.edges))
            self.assertEqual(net.names.tolist(),ids)
            self.assertEqual(net.graph.get_edgelist(),edges)
        p = net.weights("P",seed=42)
        np.testing.assert_array_equal(p,net.weights("P",seed=42))
        assigned = (p - .5*f)*2
        self.assertAlmostEqual(assigned[0],assigned[1])
        np.testing.assert_allclose(np.sort(assigned[[0,2,3]]), np.sort(net.semantic))

    def test_invalid_weights_and_nonmatching_reciprocal_scores(self):
        net = Network(self.edges)
        with self.assertRaises(ValueError):
            net.metrics([np.nan,1,1,1])
        with self.assertRaises(ValueError):
            Network(self.edges.assign(semantic=[.1,.2,.6,.9]))
        values = net.metrics(np.zeros(len(self.edges)),rank=False)
        self.assertTrue(np.isnan(values["reciprocity"]))
        self.assertEqual(values["s_core_exact"],0)

    def test_known_reciprocity_and_identity_alignment(self):
        net = Network(self.edges)
        self.assertAlmostEqual(net.metrics(net.weights("B"))["reciprocity"],.2/1.775)
        shuffled = Network(self.edges.sample(frac=1,random_state=42))
        for data in (net,shuffled):
            data.metrics(data.weights("A"))
        b = net.metrics(net.weights("B"))
        b_shuffled = shuffled.metrics(shuffled.weights("B"))
        for metric in ["pagerank_tau","eigenvector_tau","reciprocity"]:
            self.assertAlmostEqual(b[metric],b_shuffled[metric])

    def test_exact_core_against_exhaustive_subsets(self):
        rng = np.random.default_rng(6)
        for _ in range(20):
            dense = np.triu(rng.integers(0,7,size=(6,6)),1)
            dense = dense + dense.T
            expected = max(dense[np.ix_(subset,subset)].sum(axis=1).min()
                           for size in range(1,7) for subset in combinations(range(6),size))
            self.assertAlmostEqual(exact_core(sparse.csr_matrix(dense)),expected)

    def test_qap_sparse_alignment_and_off_diagonal_correlation(self):
        g = ig.Graph(n=3,edges=[(1,2),(2,0)],directed=True)
        g.vs["name"]=["c","a","b"]
        g.es["w"]=[1.,3.]
        h = ig.Graph(n=3,edges=[(1,2),(0,1)],directed=True)
        h.vs["name"]=["a","b","c"]
        h.es["w"]=[4.,2.]
        a,b = [aligned_matrix(graph,"w",["a","b","c"]) for graph in (g,h)]
        self.assertEqual(a[0,1],1.)
        self.assertEqual(a[1,2],3.)
        self.assertEqual(b[0,1],2.)
        obs,samples = qap_compare(a,[b],30,41)
        select = ~np.eye(3,dtype=bool)
        self.assertAlmostEqual(obs[0], np.corrcoef(a.toarray()[select],b.toarray()[select])[0,1])
        np.testing.assert_array_equal(samples,qap_compare(a,[b],30,41)[1])

    def test_finite_sample_p_value_and_tails(self):
        for tail,lower,upper in [("upper",1.,.2),("lower",.2,1.),("two-sided",.4,.4)]:
            self.assertAlmostEqual(empirical_test(0,[1,2,3,4],tail)["p"],lower)
            self.assertAlmostEqual(empirical_test(5,[1,2,3,4],tail)["p"],upper)
        self.assertTrue(np.isnan(empirical_test(0,[1,1,1])["p"]))
        np.testing.assert_equal(holm([.05,.001,np.nan,.03]),[.06,.003,np.nan,.06])
        np.testing.assert_allclose(rank_unit([0,1,1,3]),[.125,.5,.5,.875])

    def test_matched_cascade_trials_and_probability_means(self):
        net = Network(self.edges)
        graph = indexed_for_cascade(net.src,net.dst,net.n)
        probes = np.array([0])
        uniforms = np.zeros(len(net.src))
        for model in ("A","B","O","P"):
            w = net.weights(model,seed=42)
            probs = calibrate(w)
            self.assertAlmostEqual(probs.mean(),.05)
            self.assertTrue(((probs >= 0)&(probs <= 1)).all())
            np.testing.assert_allclose(calibrate(w),calibrate(w*5+4))
            self.assertEqual(cascade(graph,probes,np.ones(len(w)),uniforms),(2,1.))
            self.assertEqual(cascade(graph,probes,np.zeros(len(w)),uniforms),(0,1/3))


if __name__ == "__main__":
    unittest.main()
