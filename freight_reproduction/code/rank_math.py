from fractions import Fraction
from collections import Counter,defaultdict
import itertools,math
INDEPENDENT="ICM_INDEPENDENT"

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def mean(values):
    return sum(values, Fraction(0)) / len(values)

def signed_rank(differences):
    nonzero = [d for d in differences if d != 0]
    n = len(nonzero)
    ranks = [0] * n
    order = sorted(range(n), key=lambda k: abs(nonzero[k]))
    i = 0
    tied = 0
    while i < n:
        j = i + 1
        while j < n and abs(nonzero[order[j]]) == abs(nonzero[order[i]]):
            j += 1
        if j - i > 1:
            tied += 1
        for k in order[i:j]:
            ranks[k] = i + 1 + j
        i = j
    total = sum(ranks)
    positive = sum(r for r, d in zip(ranks, nonzero) if d > 0)
    distance = abs(2 * positive - total)
    distribution = Counter({0: 1})
    for rank in ranks:
        nxt = Counter(distribution)
        for subtotal, count in distribution.items():
            nxt[subtotal + rank] += count
        distribution = nxt
    denominator = 2 ** n
    require(sum(distribution.values()) == denominator, "Invalid exact distribution")
    numerator = sum(c for w, c in distribution.items()
                    if abs(2 * w - total) >= distance)
    return dict(n_nonzero=n, zeros=len(differences)-n, tied_rank_groups=tied,
        statistic=min(positive, total-positive)/2,
        W_plus=positive/2, W_minus=(total-positive)/2,
        p_raw=numerator/denominator,
        exact_tail_count=numerator, sign_assignments=denominator)

def holm(rows):
    secondary = sorted([r for r in rows if not r["primary"]],
                       key=lambda r: (r["p_raw"], r["other_method"]))
    require(len(secondary) == 10, "Holm family must contain ten comparisons")
    previous = 0.
    for i, row in enumerate(secondary):
        previous = max(previous, min(1., (10-i)*row["p_raw"]))
        row["p_holm"] = previous
        row["holm_family_size"] = 10
    for row in rows:
        p = row["p_raw"] if row["primary"] else row["p_holm"]
        row["significant_005"] = p < .05