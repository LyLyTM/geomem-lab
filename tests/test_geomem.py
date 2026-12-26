import random
import unittest
from fractions import Fraction
from itertools import combinations, permutations, product

from geomem.core import (
    bandwidth_census, complete, context_states, correlation, cube, cycle,
    energy_mean, fit_reach_r, grid, hyper_span_R, joint, joint_hyper,
    kl_divergence, max_many_body, min_reach, min_reach_fast, odds_ratio,
    path, reach_r_exact, span_R, star, tv_distance, walsh_log_coefficients,
)

Q = Fraction(1, 2)


class TestThreshold(unittest.TestCase):
    def census(self, n, edges, q=Q, u=Fraction(1)):
        dist = joint(n, edges, q, u)
        for order in permutations(range(n)):
            self.assertEqual(min_reach_fast(dist, order), span_R(edges, order))

    def test_path6_census(self):
        self.census(6, path(6))

    def test_cycle6_census(self):
        self.census(6, cycle(6))

    def test_grid2x3_census(self):
        self.census(6, grid(2, 3))

    def test_star6_census(self):
        self.census(6, star(6))

    def test_complete5_census(self):
        self.census(5, complete(5))

    def test_temperature_independence(self):
        # cùng ngưỡng ở mọi q != 1, kể cả phản sắt từ q > 1 và có trường
        for q, u in [(Fraction(1, 3), Fraction(1)), (Fraction(2), Fraction(1)),
                     (Fraction(1, 2), Fraction(2)),
                     (Fraction(3, 2), Fraction(1, 3))]:
            dist = joint(6, grid(2, 3), q, u)
            for order in list(permutations(range(6)))[::37]:
                self.assertEqual(min_reach_fast(dist, order),
                                 span_R(grid(2, 3), order))

    def test_infinite_temperature_exception(self):
        dist = joint(6, cycle(6), Fraction(1))
        for order in list(permutations(range(6)))[::53]:
            self.assertEqual(min_reach_fast(dist, order), 0)

    def test_fast_matches_brute(self):
        random.seed(3)
        for n, edges in [(6, grid(2, 3)), (7, cycle(7)), (8, cube(3))]:
            dist = joint(n, edges, Q)
            for _ in range(10):
                order = tuple(random.sample(range(n), n))
                self.assertEqual(min_reach_fast(dist, order),
                                 min_reach(dist, order))

    def test_hyperedge_span(self):
        triples = [(0, 2, 5)]
        dist = joint_hyper(6, path(6), triples, Q, Fraction(1, 2))
        for order in permutations(range(6)):
            self.assertEqual(min_reach_fast(dist, order),
                             hyper_span_R(path(6), triples, order))

    def test_pure_triple(self):
        triples = [(0, 3, 5)]
        dist = joint_hyper(6, [], triples, Q, Fraction(2))
        for order in list(permutations(range(6)))[::29]:
            self.assertEqual(min_reach_fast(dist, order),
                             hyper_span_R([], triples, order))


class TestFitBelowThreshold(unittest.TestCase):
    def test_exact_at_threshold(self):
        n, edges, order = 8, cycle(8), (0, 2, 4, 6, 1, 3, 5, 7)
        dist = joint(n, edges, Q)
        model = fit_reach_r(dist, order, span_R(edges, order))
        self.assertEqual(tv_distance(dist, model), 0)

    def test_model_is_distribution(self):
        dist = joint(6, grid(2, 3), Q)
        model = fit_reach_r(dist, tuple(range(6)), 1)
        self.assertEqual(sum(model.values()), 1)

    def test_tv_plateau_no_new_span(self):
        # cycle8 even-odd: span cạnh chỉ {3,4,7} nên TV đứng yên r=4,5,6
        n, edges, order = 8, cycle(8), (0, 2, 4, 6, 1, 3, 5, 7)
        dist = joint(n, edges, Q)
        tvs = [tv_distance(dist, fit_reach_r(dist, order, r)) for r in (4, 5, 6)]
        self.assertEqual(tvs[0], tvs[1])
        self.assertEqual(tvs[1], tvs[2])
        self.assertGreater(tvs[0], 0)

    def test_tv_nonmonotone_kl_monotone(self):
        n, edges, order = 8, path(8), (0, 3, 6, 1, 4, 7, 2, 5)
        dist = joint(n, edges, Q)
        tvs = [float(tv_distance(dist, fit_reach_r(dist, order, r)))
               for r in range(4)]
        kls = [kl_divergence(dist, fit_reach_r(dist, order, r))
               for r in range(4)]
        self.assertLess(tvs[0], tvs[2])          # TV tăng khi r tăng
        self.assertTrue(all(a >= b for a, b in zip(kls, kls[1:])))

    def test_correlation_exact_despite_tv(self):
        n, edges, order = 8, cycle(8), (0, 2, 4, 6, 1, 3, 5, 7)
        dist = joint(n, edges, Q)
        model = fit_reach_r(dist, order, 4)
        self.assertEqual(correlation(model, 0, 1), correlation(dist, 0, 1))
        self.assertGreater(float(tv_distance(dist, model)), 0.13)
        self.assertNotEqual(energy_mean(model, edges),
                            energy_mean(dist, edges))


class TestOddsRatio(unittest.TestCase):
    def test_true_model_or(self):
        n, edges = 6, cycle(6)
        dist = joint(n, edges, Q)
        rest = {v: 1 for v in range(n) if v not in (0, 1)}
        self.assertEqual(odds_ratio(dist, 0, 1, rest), 4)   # q^-2
        rest = {v: -1 for v in range(n) if v not in (0, 2)}
        self.assertEqual(odds_ratio(dist, 0, 2, rest), 1)   # không cạnh

    def test_omitted_bond_or_is_one(self):
        # cạnh span > r: OR mô hình = 1 exact mọi rest; cạnh span <= r
        # trong ví dụ này OR = q^-2; cặp không cạnh span <= r có OR != 1
        n, edges, order = 8, cycle(8), (0, 2, 4, 6, 1, 3, 5, 7)
        pos = {v: k for k, v in enumerate(order)}
        eset = {tuple(sorted(e)) for e in edges}
        dist = joint(n, edges, Q)
        for r in range(7):
            model = fit_reach_r(dist, order, r)
            for i, j in combinations(range(n), 2):
                ors = set()
                for rv in product((1, -1), repeat=n - 2):
                    rest = dict(zip([v for v in range(n)
                                     if v not in (i, j)], rv))
                    ors.add(odds_ratio(model, i, j, rest))
                self.assertEqual(len(ors), 1)  # OR không phụ thuộc rest
                (value,) = ors
                span = abs(pos[i] - pos[j])
                if (i, j) in eset and span > r:
                    self.assertEqual(value, 1)
                if (i, j) in eset and span <= r:
                    self.assertEqual(value, 4)
                if (i, j) not in eset and span > r:
                    self.assertEqual(value, 1)


class TestWalsh(unittest.TestCase):
    def test_true_pair_only(self):
        dist = joint(6, cycle(6), Q)
        coeffs = walsh_log_coefficients(dist, 6)
        self.assertLess(max_many_body(coeffs)[0], 1e-9)

    def test_structured_fit_pair_only_but_compensating(self):
        n, edges, order = 6, cycle(6), (0, 2, 4, 1, 3, 5)
        dist = joint(n, edges, Q)
        coeffs = walsh_log_coefficients(fit_reach_r(dist, order, 1), n)
        self.assertLess(max_many_body(coeffs)[0], 1e-9)
        # cặp không cạnh (0,2) nhận tương tác bù trừ khác 0
        self.assertGreater(abs(coeffs[(0, 2)]), 0.1)

    def test_many_body_generic(self):
        random.seed(7)
        n = 8
        edges = [(i, j) for i in range(n) for j in range(i + 1, n)
                 if random.random() < 0.35]
        order = tuple(random.sample(range(n), n))
        dist = joint(n, edges, Q)
        coeffs = walsh_log_coefficients(fit_reach_r(dist, order, 4), n)
        self.assertGreater(max_many_body(coeffs)[0], 0.005)

    def test_field_creates_three_body(self):
        n, edges, order = 6, grid(2, 3), tuple(range(6))
        dist = joint(n, edges, Q, Fraction(2))
        coeffs = walsh_log_coefficients(fit_reach_r(dist, order, 2), n)
        self.assertGreater(max_many_body(coeffs)[0], 0.003)


class TestBandwidth(unittest.TestCase):
    def test_min_bandwidth(self):
        self.assertEqual(bandwidth_census(7, path(7))[0], 1)
        self.assertEqual(bandwidth_census(7, cycle(7))[0], 2)
        self.assertEqual(bandwidth_census(8, grid(2, 4))[0], 2)
        self.assertEqual(bandwidth_census(8, star(8))[0], 4)
        self.assertEqual(bandwidth_census(6, complete(6))[0], 5)
        self.assertEqual(bandwidth_census(8, cube(3))[0], 4)

    def test_context_states_growth(self):
        order = tuple(range(12))
        self.assertEqual(context_states(order, 0), 12)
        self.assertEqual(context_states(order, 3), 79)
        self.assertEqual(context_states(order, 7), 767)

    def test_reach_exact_definition(self):
        dist = joint(6, path(6), Q)
        self.assertTrue(reach_r_exact(dist, tuple(range(6)), 1))
        self.assertFalse(reach_r_exact(dist, tuple(range(6)), 0))


if __name__ == "__main__":
    unittest.main()
