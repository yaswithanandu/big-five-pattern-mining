"""Correctness check: every miner must reproduce mlxtend's itemsets and counts exactly."""
import sys
import time

import pandas as pd
from mlxtend.frequent_patterns import fpgrowth as mx_fpgrowth

import fim


def reference(X, minsup):
    r = mx_fpgrowth(pd.DataFrame(X), min_support=minsup)
    n = len(X)
    return {frozenset(s): int(round(v * n)) for s, v in zip(r.itemsets, r.support)}


def check(name, got, ref):
    ok = got == ref
    missing, extra = len(ref.keys() - got.keys()), len(got.keys() - ref.keys())
    bad = sum(got[k] != ref[k] for k in ref.keys() & got.keys())
    print(f"  {name:<10} {'PASS' if ok else 'FAIL'}  n={len(got)} missing={missing} extra={extra} wrong_count={bad}")
    return ok


if __name__ == "__main__":
    # usage: validate.py [n_rows] [supports]   (uses the cached matrix from bench.py prep)
    import numpy as np
    import config
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
    X = np.load(config.XPATH)[:n]
    miners = {"apriori": fim.apriori, "fpgrowth": fim.fpgrowth}
    for extra in ("dic", "dhp", "eclat", "partition"):
        if hasattr(fim, extra):
            miners[extra] = getattr(fim, extra)
    all_ok = True
    sups = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0.40, 0.30]
    for s in sups:
        ref = reference(X, s)
        print(f"minsup={s}  reference={len(ref)}")
        for name, f in miners.items():
            t = time.perf_counter()
            got = f(X, fim.min_count(len(X), s))
            print(f"    ({time.perf_counter() - t:.1f}s)", end="")
            all_ok &= check(name, got, ref)
        cfi_ref, t = fim.closed_from_fi(ref), time.perf_counter()
        cfi = fim.charm(X, fim.min_count(len(X), s))
        print(f"    ({time.perf_counter() - t:.1f}s)", end="")
        all_ok &= check("charm/CFI", cfi, cfi_ref)
        all_ok &= check("MFI", fim.maximal_from_closed(cfi), fim.maximal_from_fi(ref))
        print(f"    |FI|={len(ref)} >= |CFI|={len(cfi_ref)} >= |MFI|={len(fim.maximal_from_fi(ref))}")
    sys.exit(0 if all_ok else 1)
