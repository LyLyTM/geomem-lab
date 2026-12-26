"""Ngưỡng bộ nhớ hình học reach-r cho mô hình autoregressive học trạng thái cân bằng.

Hình thức hoá của lab (chỉ đọc abstract arXiv:2612.40083, không tái lập
chứng minh/folded-shell/Karakhanyan-Riordan/ESS/exponent gốc):

- Spin s_i ∈ {+1, -1} trên đồ thị tương tác; trọng số Boltzmann hữu tỉ exact
  w(s) = q^(số cạnh bất đồng) * u^(số spin +1), q, u là Fraction dương.
  q < 1: sắt từ (q = e^(-2βJ)); q = 1: nhiệt độ vô hạn; q > 1: phản sắt từ.
- Thứ tự sinh π: mô hình reach-r yêu cầu điều kiện P(s_{π_k} | các spin
  trước) chỉ phụ thuộc r spin sinh gần nhất. Biểu diễn exact khi mọi điều
  kiện thật thoả tính chất đó.
- R(π): span dài nhất của một cạnh theo vị trí trong π.
- Mô hình reach-r khớp tốt nhất theo KL (chiếu KL): điều kiện của mô hình
  bằng điều kiện biên thật cho trước r spin gần nhất; đo TV exact (Fraction),
  KL (float), hệ số Walsh của log-xác suất mô hình (tương tác nhiều hạt),
  và tỉ số chéo (odds ratio) cục bộ nhận diện cạnh bị bỏ sót.
"""
from fractions import Fraction
from itertools import combinations, permutations, product
import math


# ---------- đồ thị ----------

def path(n):
    return [(i, i + 1) for i in range(n - 1)]


def cycle(n):
    return [(i, (i + 1) % n) for i in range(n)]


def grid(rows, cols):
    edges = []
    for r in range(rows):
        for c in range(cols):
            v = r * cols + c
            if c + 1 < cols:
                edges.append((v, v + 1))
            if r + 1 < rows:
                edges.append((v, v + cols))
    return edges


def star(n):
    return [(0, i) for i in range(1, n)]


def complete(n):
    return list(combinations(range(n), 2))


def cube(d):
    edges = []
    for v in range(2 ** d):
        for b in range(d):
            w = v ^ (1 << b)
            if v < w:
                edges.append((v, w))
    return edges


# ---------- phân phối cân bằng exact ----------

def configs(n):
    return list(product((1, -1), repeat=n))


def joint(n, edges, q, u=Fraction(1)):
    """Phân phối cân bằng exact: dict cấu hình -> Fraction."""
    q = Fraction(q)
    u = Fraction(u)
    weights = {}
    for s in configs(n):
        disagree = sum(1 for i, j in edges if s[i] != s[j])
        plus = sum(1 for x in s if x == 1)
        weights[s] = q ** disagree * u ** plus
    z = sum(weights.values())
    return {s: w / z for s, w in weights.items()}


def marginal_conditional(dist, target, given):
    """P(s_target = +1 | s_i = given[i] với i trong given), exact.

    given: dict đỉnh -> giá trị spin. Trả Fraction, hoặc None nếu biến cố
    điều kiện có xác suất 0 (không xảy ra với trọng số dương hữu hạn).
    """
    num = Fraction(0)
    den = Fraction(0)
    for s, p in dist.items():
        if all(s[i] == v for i, v in given.items()):
            den += p
            if s[target] == 1:
                num += p
    if den == 0:
        return None
    return num / den


# ---------- reach-r exact ----------

def span_R(edges, order):
    pos = {v: k for k, v in enumerate(order)}
    if not edges:
        return 0
    return max(abs(pos[i] - pos[j]) for i, j in edges)


def reach_r_exact(dist, order, r):
    """Mọi điều kiện thật có chỉ phụ thuộc r spin sinh gần nhất không?"""
    n = len(order)
    for k in range(n):
        prev = order[:k]
        seen = {}
        for prefix in product((1, -1), repeat=k):
            given = dict(zip(prev, prefix))
            cond = marginal_conditional(dist, order[k], given)
            key = prefix[max(0, k - r):] if r > 0 else ()
            if key in seen and seen[key] != cond:
                return False
            seen[key] = cond
    return True


def min_reach(dist, order):
    for r in range(len(order) + 1):
        if reach_r_exact(dist, order, r):
            return r
    return len(order)


# ---------- mô hình reach-r khớp KL + sai số ----------

def fit_reach_r(dist, order, r):
    """Chiếu KL: điều kiện mô hình = điều kiện biên thật theo r spin gần nhất.

    Trả dict cấu hình -> Fraction (phân phối chung của mô hình).
    """
    n = len(order)
    cond_cache = {}
    model = {}
    for s in configs(n):
        p = Fraction(1)
        for k in range(n):
            ctx_vertices = order[max(0, k - r):k] if r > 0 else []
            ctx = tuple(s[v] for v in ctx_vertices)
            key = (k, ctx)
            if key not in cond_cache:
                given = dict(zip(ctx_vertices, ctx))
                cond_cache[key] = marginal_conditional(dist, order[k], given)
            c = cond_cache[key]
            p *= c if s[order[k]] == 1 else (1 - c)
        model[s] = p
    return model


def tv_distance(p, q):
    return sum(abs(p[s] - q[s]) for s in p) / 2


def kl_divergence(p, q):
    return sum(float(p[s]) * math.log(float(p[s] / q[s])) for s in p)


def correlation(dist, i, j):
    return sum(p * s[i] * s[j] for s, p in dist.items())


def mean_spin(dist, i):
    return sum(p * s[i] for s, p in dist.items())


def energy_mean(dist, edges):
    """Số cạnh bất đồng kỳ vọng (Fraction)."""
    return sum(p * sum(1 for i, j in edges if s[i] != s[j])
               for s, p in dist.items())


# ---------- tương tác nhiều hạt (Walsh của log P) ----------

def walsh_log_coefficients(dist, n):
    """Hệ số Walsh của log P: dict tập con (tuple) -> float.

    Phân phối Ising cặp thuần có hệ số khác 0 chỉ ở bậc 0, 1 (trường),
    2 (cạnh). Bậc >= 3 khác 0 = tương tác nhiều hạt phát sinh.
    """
    logp = {s: math.log(float(p)) for s, p in dist.items()}
    coeffs = {}
    for size in range(n + 1):
        for subset in combinations(range(n), size):
            total = 0.0
            for s, lp in logp.items():
                sign = 1
                for i in subset:
                    sign *= s[i]
                total += sign * lp
            coeffs[subset] = total / (2 ** n)
    return coeffs


def max_many_body(coeffs):
    """max |hệ số| bậc >= 3 và tập con đạt nó."""
    best = (0.0, ())
    for subset, c in coeffs.items():
        if len(subset) >= 3 and abs(c) > best[0]:
            best = (abs(c), subset)
    return best


# ---------- test cục bộ: tỉ số chéo / hiệu log hỗn hợp ----------

def odds_ratio(dist, i, j, rest):
    """OR = P(++)P(--) / (P(+-)P(-+)) cố định mọi spin còn lại (rest dict).

    Ising cặp: OR = q^(-2) nếu (i,j) là cạnh, = 1 nếu không, bất kể rest.
    """
    def prob(si, sj):
        s = [None] * len(next(iter(dist)))
        for v, val in rest.items():
            s[v] = val
        s[i] = si
        s[j] = sj
        return dist[tuple(s)]
    return prob(1, 1) * prob(-1, -1) / (prob(1, -1) * prob(-1, 1))


def mixed_log_difference(dist, i, j, rest):
    """Hiệu log-xác suất hỗn hợp = log OR (float)."""
    return math.log(float(odds_ratio(dist, i, j, rest)))


# ---------- thứ tự sinh: bandwidth census ----------

def bandwidth_census(n, edges):
    """Mọi hoán vị: R tối thiểu, phân phối R, số thứ tự đạt tối thiểu."""
    dist_R = {}
    best = None
    best_count = 0
    for order in permutations(range(n)):
        R = span_R(edges, order)
        dist_R[R] = dist_R.get(R, 0) + 1
        if best is None or R < best:
            best = R
            best_count = 1
        elif R == best:
            best_count += 1
    return best, best_count, dist_R


def context_states(order, r):
    """Số trạng thái ngữ cảnh / tham số điều kiện của mô hình reach-r."""
    return sum(2 ** min(r, k) for k in range(len(order)))


def joint_hyper(n, edges, triples, q, v):
    """Cạnh cặp trọng số q^(bất đồng) + tương tác ba hạt v^(s_a s_b s_c = -1)."""
    q = Fraction(q)
    v = Fraction(v)
    weights = {}
    for s in configs(n):
        disagree = sum(1 for i, j in edges if s[i] != s[j])
        odd = sum(1 for a, b, c in triples if s[a] * s[b] * s[c] == -1)
        weights[s] = q ** disagree * v ** odd
    z = sum(weights.values())
    return {s: w / z for s, w in weights.items()}


def hyper_span_R(edges, triples, order):
    pos = {v: k for k, v in enumerate(order)}
    spans = [abs(pos[i] - pos[j]) for i, j in edges]
    spans += [max(pos[a], pos[b], pos[c]) - min(pos[a], pos[b], pos[c])
              for a, b, c in triples]
    return max(spans) if spans else 0


def min_reach_fast(dist, order):
    """Reach tối thiểu qua phụ thuộc từng vị trí tiền tố (một lượt).

    Điều kiện tại bước k phụ thuộc vị trí t (t<k) nếu hai tiền tố chỉ khác
    nhau tại t cho điều kiện khác nhau; khi đó cần r >= k-t.
    """
    need = 0
    for k in range(len(order)):
        conds = {}
        for prefix in product((1, -1), repeat=k):
            given = dict(zip(order[:k], prefix))
            conds[prefix] = marginal_conditional(dist, order[k], given)
        for t in range(k):
            depends = False
            for prefix, c in conds.items():
                flipped = list(prefix)
                flipped[t] *= -1
                if conds[tuple(flipped)] != c:
                    depends = True
                    break
            if depends:
                need = max(need, k - t)
    return need
