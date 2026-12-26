"""Benchmark geomem-lab: 10 bảng, thư viện chuẩn thuần, số exact Fraction
trừ KL/Walsh (float). Chạy: PYTHONPATH=. python3 benchmarks/bench.py"""
import math
import random
import time
from fractions import Fraction
from itertools import combinations, permutations, product

from geomem.core import (
    bandwidth_census, complete, context_states, correlation, cube, cycle,
    energy_mean, fit_reach_r, grid, hyper_span_R, joint, joint_hyper,
    kl_divergence, max_many_body, min_reach_fast, odds_ratio, path,
    span_R, star, tv_distance, walsh_log_coefficients,
)

Q = Fraction(1, 2)


def table1_threshold_census():
    print("== 1. Census ngưỡng: reach tối thiểu == R(pi) mọi thứ tự sinh ==")
    for name, n, edges in [("path6", 6, path(6)), ("cycle6", 6, cycle(6)),
                           ("grid2x3", 6, grid(2, 3)), ("star6", 6, star(6)),
                           ("complete5", 5, complete(5))]:
        dist = joint(n, edges, Q)
        bad = sum(1 for o in permutations(range(n))
                  if min_reach_fast(dist, o) != span_R(edges, o))
        print(f"  {name}: sai lệch {bad}/{math.factorial(n)} thứ tự (q=1/2)")
    for q, u in [(Fraction(1, 3), Fraction(1)), (Fraction(2), Fraction(1)),
                 (Fraction(1, 2), Fraction(2))]:
        dist = joint(6, grid(2, 3), q, u)
        bad = sum(1 for o in permutations(range(6))
                  if min_reach_fast(dist, o) != span_R(grid(2, 3), o))
        print(f"  grid2x3 q={q} u={u}: sai lệch {bad}/720")
    dist = joint(6, cycle(6), Fraction(1))
    print("  q=1 (nhiệt độ vô hạn): reach tối thiểu =",
          {min_reach_fast(dist, o) for o in permutations(range(6))},
          "dù R tới 5")


def table2_hyperedge():
    print("== 2. Tương tác ba hạt: ngưỡng = span siêu cạnh ==")
    for triples, edges in [([(0, 2, 5)], path(6)), ([(0, 3, 5)], []),
                           ([(0, 1, 4), (2, 3, 5)], path(6))]:
        for v in [Fraction(1, 2), Fraction(2)]:
            dist = joint_hyper(6, edges, triples, Q, v)
            bad = sum(1 for o in permutations(range(6))
                      if min_reach_fast(dist, o)
                      != hyper_span_R(edges, triples, o))
            print(f"  triples={triples} cạnh={len(edges)} v={v}: "
                  f"sai lệch {bad}/720")


def table3_tv_kl():
    print("== 3. Dưới ngưỡng: TV/KL của chiếu KL theo r ==")
    cases = [("cycle8 tự nhiên", 8, cycle(8), tuple(range(8))),
             ("cycle8 chẵn-lẻ", 8, cycle(8), (0, 2, 4, 6, 1, 3, 5, 7)),
             ("grid3x3 hàng", 9, grid(3, 3), tuple(range(9))),
             ("path8 stride3", 8, path(8), (0, 3, 6, 1, 4, 7, 2, 5))]
    for name, n, edges, order in cases:
        dist = joint(n, edges, Q)
        R = span_R(edges, order)
        row = []
        for r in range(R + 1):
            m = fit_reach_r(dist, order, r)
            row.append(f"r{r}:{float(tv_distance(dist, m)):.4f}/"
                       f"{kl_divergence(dist, m):.4f}")
        print(f"  {name} R={R} TV/KL: " + " ".join(row))


def table4_tv_nonmonotone():
    print("== 4. TV không đơn điệu theo r (KL thì đơn điệu) ==")
    random.seed(1)
    n, edges = 9, grid(3, 3)
    dist = joint(n, edges, Q)
    inc = tot = 0
    worst = 0.0
    for _ in range(30):
        o = tuple(random.sample(range(n), n))
        tvs = [float(tv_distance(dist, fit_reach_r(dist, o, r)))
               for r in range(span_R(edges, o) + 1)]
        for a, b in zip(tvs, tvs[1:]):
            tot += 1
            if b > a + 1e-12:
                inc += 1
                worst = max(worst, b - a)
    print(f"  grid3x3, 30 thứ tự ngẫu nhiên seed1: TV tăng ở {inc}/{tot} "
          f"bước r->r+1, mức tăng lớn nhất {worst:.4f}")


def table5_odds_ratio():
    print("== 5. Test cục bộ tỉ số chéo OR của mô hình dưới ngưỡng ==")
    n, edges, order = 8, cycle(8), (0, 2, 4, 6, 1, 3, 5, 7)
    pos = {v: k for k, v in enumerate(order)}
    eset = {tuple(sorted(e)) for e in edges}
    dist = joint(n, edges, Q)
    for r in range(7):
        model = fit_reach_r(dist, order, r)
        cats = {}
        for i, j in combinations(range(n), 2):
            ors = {odds_ratio(model, i, j,
                              dict(zip([v for v in range(n)
                                        if v not in (i, j)], rv)))
                   for rv in product((1, -1), repeat=n - 2)}
            assert len(ors) == 1
            (value,) = ors
            key = ((i, j) in eset, abs(pos[i] - pos[j]) <= r)
            cats.setdefault(key, []).append(float(value))
        desc = "; ".join(
            f"{'cạnh' if k[0] else 'không cạnh'}"
            f"{' span<=r' if k[1] else ' span>r'}: "
            f"{len(v)} cặp OR {min(v):.3f}..{max(v):.3f}"
            for k, v in sorted(cats.items()))
        print(f"  r={r}: {desc}")


def table6_walsh():
    print("== 6. Hệ số Walsh log P mô hình: bù trừ cặp + nhiều hạt ==")
    cases = [("cycle6 chẵn-lẻ r1", 6, cycle(6), (0, 2, 4, 1, 3, 5), 1, Q,
              Fraction(1)),
             ("grid3x3 hàng r2", 9, grid(3, 3), tuple(range(9)), 2, Q,
              Fraction(1)),
             ("grid2x3 trường u=2 r2", 6, grid(2, 3), tuple(range(6)), 2, Q,
              Fraction(2))]
    for name, n, edges, order, r, q, u in cases:
        dist = joint(n, edges, q, u)
        coeffs = walsh_log_coefficients(fit_reach_r(dist, order, r), n)
        eset = {tuple(sorted(e)) for e in edges}
        nonedge = max(abs(v) for k, v in coeffs.items()
                      if len(k) == 2 and k not in eset)
        print(f"  {name}: max |cặp không cạnh| {nonedge:.4f}, "
              f"max |bậc>=3| {max_many_body(coeffs)[0]:.5f} "
              f"tại {max_many_body(coeffs)[1]}")
    random.seed(7)
    n = 8
    edges = [(i, j) for i in range(n) for j in range(i + 1, n)
             if random.random() < 0.35]
    order = tuple(random.sample(range(n), n))
    dist = joint(n, edges, Q)
    for r in range(1, span_R(edges, order)):
        coeffs = walsh_log_coefficients(fit_reach_r(dist, order, r), n)
        print(f"  đồ thị ngẫu nhiên seed7 ({len(edges)} cạnh) r={r}: "
              f"max |bậc>=3| {max_many_body(coeffs)[0]:.5f}")


def table7_observables():
    print("== 7. Quan sát được tái tạo dù sai cấu trúc (cycle8 chẵn-lẻ) ==")
    n, edges, order = 8, cycle(8), (0, 2, 4, 6, 1, 3, 5, 7)
    for q in [Fraction(1, 2), Fraction(1, 3)]:
        dist = joint(n, edges, q)
        print(f"  q={q} thật: corr(0,1)={float(correlation(dist, 0, 1)):.4f} "
              f"cạnh bất đồng kỳ vọng={float(energy_mean(dist, edges)):.4f}")
        for r in range(5):
            m = fit_reach_r(dist, order, r)
            print(f"    r={r} TV={float(tv_distance(dist, m)):.4f} "
                  f"exp(-KL)={math.exp(-kl_divergence(dist, m)):.4f} "
                  f"corr(0,1)={float(correlation(m, 0, 1)):.4f} "
                  f"corr(0,2)={float(correlation(m, 0, 2)):.4f} "
                  f"bất đồng={float(energy_mean(m, edges)):.4f}")


def table8_bandwidth():
    print("== 8. Census bandwidth: R tối thiểu theo đồ thị ==")
    for name, n, edges in [("path7", 7, path(7)), ("cycle7", 7, cycle(7)),
                           ("grid2x4", 8, grid(2, 4)), ("star8", 8, star(8)),
                           ("complete6", 6, complete(6)),
                           ("cube3", 8, cube(3))]:
        best, count, dist_R = bandwidth_census(n, edges)
        print(f"  {name}: R_min={best} ({count} thứ tự đạt), "
              f"phân phối R {sorted(dist_R.items())}")


def table9_high_temp():
    print("== 9. Nhiệt độ cao: tương tác bù trừ OR-1 ~ (1-q)^2 ==")
    n, edges, order = 6, cycle(6), (0, 2, 4, 1, 3, 5)
    for q in [Fraction(99, 100), Fraction(19, 20), Fraction(9, 10),
              Fraction(4, 5), Fraction(2, 3), Fraction(1, 2)]:
        dist = joint(n, edges, q)
        model = fit_reach_r(dist, order, 1)
        or02 = odds_ratio(model, 0, 2, {v: 1 for v in (1, 3, 4, 5)})
        print(f"  q={q}: OR(0,2)-1={float(or02 - 1):.5f}, "
              f"(OR-1)/(1-q)^2={float(or02 - 1) / float(1 - q) ** 2:.4f}")


def table10_cost():
    print("== 10. Chi phí ngữ cảnh theo reach (n=12) ==")
    order = tuple(range(12))
    for r in range(9):
        print(f"  r={r}: {context_states(order, r)} trạng thái ngữ cảnh/"
              f"tham số điều kiện")


if __name__ == "__main__":
    start = time.time()
    for fn in [table1_threshold_census, table2_hyperedge, table3_tv_kl,
               table4_tv_nonmonotone, table5_odds_ratio, table6_walsh,
               table7_observables, table8_bandwidth, table9_high_temp,
               table10_cost]:
        fn()
    print(f"Tổng thời gian: {time.time() - start:.1f} giây")
