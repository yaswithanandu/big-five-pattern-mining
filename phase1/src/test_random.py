"""Randomized correctness test on small clustered datasets where support ties (and hence
closure / generator pruning) are common. Every miner must equal the brute reference."""
import numpy as np

import fim

rng = np.random.default_rng(1)
bad, ties, pruned = 0, 0, 0
for trial in range(60):
    n, m = int(rng.integers(20, 60)), int(rng.integers(6, 12))
    base = rng.random((4, m)) < 0.6
    X = base[rng.integers(0, 4, n)] ^ (rng.random((n, m)) < 0.1)
    mc = int(rng.integers(3, 10))
    fi = fim.fpgrowth(X, mc)
    cfi, mfi = fim.closed_from_fi(fi), fim.maximal_from_fi(fi)
    ties += len(fi) - len(cfi)
    st = {}
    checks = {
        "apriori": fim.apriori(X, mc) == fi, "dic": fim.dic(X, mc, M=7) == fi,
        "dhp": fim.dhp(X, mc, buckets=7) == fi, "eclat": fim.eclat(X, mc) == fi,
        "eclat_set": fim.eclat(X, mc, tidset="set") == fi,
        "partition": fim.partition(X, mc, parts=3) == fi,
        "charm": fim.charm(X, mc) == cfi, "aclose": fim.aclose(X, mc, stats=st) == cfi,
        "maxminer": fim.maxminer(X, mc) == mfi, "mfi_from_cfi": fim.maximal_from_closed(cfi) == mfi,
    }
    pruned += st["pruned_non_generators"]
    for k, ok in checks.items():
        if not ok:
            bad += 1
            print("FAIL", trial, k)
print(f"failures={bad}  itemsets removed by closure={ties}  A-Close non-generators pruned={pruned}")
raise SystemExit(1 if bad else 0)
