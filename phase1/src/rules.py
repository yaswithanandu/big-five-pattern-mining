"""Phase 3 — Association rules and interest measures (incl. null-invariant ones).

For a rule A -> B with counts sA, sB, sAB over N transactions:
  confidence  sAB/sA                       null-invariant
  lift        N*sAB/(sA*sB)                depends on N  (null transactions)
  leverage    sAB/N - sA*sB/N^2            depends on N
  conviction  (1 - sB/N)/(1 - conf)        depends on N
  chi2        2x2 contingency chi-square   depends on N
  Kulczynski  (sAB/sA + sAB/sB)/2          null-invariant
  IR          |sA - sB|/(sA + sB - sAB)    null-invariant (imbalance, 0 = balanced)
A "null transaction" contains neither A nor B (e.g. a respondent neutral on both items).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def measures(sA, sB, sAB, N):
    sA, sB, sAB, N = (np.asarray(v, dtype=float) for v in (sA, sB, sAB, N))
    conf = sAB / sA
    exp = sA * sB / N
    with np.errstate(divide="ignore", invalid="ignore"):
        conviction = np.where(conf < 1, (1 - sB / N) / (1 - conf), np.inf)
        # chi-square over the 2x2 table (A/notA x B/notB)
        obs = [sAB, sA - sAB, sB - sAB, N - sA - sB + sAB]
        rA, rB = [sA, N - sA], [sB, N - sB]
        e = [rA[0] * rB[0] / N, rA[0] * rB[1] / N, rA[1] * rB[0] / N, rA[1] * rB[1] / N]
        chi2 = sum((o - x) ** 2 / x for o, x in zip(obs, e))
    return {
        "support": sAB / N, "confidence": conf, "lift": sAB / exp,
        "leverage": sAB / N - sA * sB / N ** 2, "conviction": conviction, "chi2": chi2,
        "kulc": 0.5 * (sAB / sA + sAB / sB), "ir": np.abs(sA - sB) / (sA + sB - sAB),
    }


def generate_rules(fi: dict, N: int, minconf: float = 0.6, max_len: int = 4,
                   names: list[str] | None = None) -> pd.DataFrame:
    """All rules A -> B with A ∪ B frequent, |A ∪ B| <= max_len, conf >= minconf."""
    rows = []
    for S, sS in fi.items():
        k = len(S)
        if k < 2 or k > max_len:
            continue
        for r in range(1, k):
            for A in combinations(sorted(S), r):
                A = frozenset(A)
                B = S - A
                sA = fi[A]
                if sS / sA >= minconf:
                    rows.append((A, B, sA, fi[B], sS))
    df = pd.DataFrame(rows, columns=["A", "B", "sA", "sB", "sAB"])
    if df.empty:
        return df
    m = measures(df.sA, df.sB, df.sAB, N)
    for k, v in m.items():
        df[k] = v
    if names is not None:
        fmt = lambda s: "{" + ", ".join(names[i] for i in sorted(s)) + "}"
        df["rule"] = df.A.map(fmt) + " -> " + df.B.map(fmt)
    return df


def null_injection(sA, sB, sAB, N, extra_nulls) -> pd.DataFrame:
    """Add k null transactions: sA, sB, sAB fixed, N -> N + k. Returns measures per k."""
    out = []
    for k in extra_nulls:
        m = measures(sA, sB, sAB, N + k)
        out.append({"nulls_added": k, **{a: float(b) for a, b in m.items()}})
    return pd.DataFrame(out)


def null_removal_curve(X: np.ndarray, a: int, b: int, fractions) -> pd.DataFrame:
    """Real-data version: keep all non-null transactions for (a, b) and only a fraction of
    the null ones (respondents with neither item), then recompute every measure."""
    A, B = X[:, a], X[:, b]
    nonnull = A | B
    n_null = int((~nonnull).sum())
    sA, sB, sAB, base = int(A.sum()), int(B.sum()), int((A & B).sum()), int(nonnull.sum())
    out = []
    for f in fractions:
        N = base + int(round(f * n_null))
        out.append({"null_fraction": f, "N": N,
                    **{k: float(v) for k, v in measures(sA, sB, sAB, N).items()}})
    return pd.DataFrame(out)


def improvement(df: pd.DataFrame, fi: dict) -> np.ndarray:
    """Bayardo's improvement: conf(A->B) - max conf(A'->B) over proper non-empty A' ⊂ A.
    A rule with improvement <= 0 is redundant: a simpler rule predicts B at least as well."""
    imp = []
    N = df.sAB.iloc[0] / df.support.iloc[0] if len(df) else 1
    for A, B, conf in zip(df.A, df.B, df.confidence):
        best = fi[B] / N                              # the empty-antecedent rule: P(B)
        for r in range(1, len(A)):
            for sub in combinations(sorted(A), r):
                s = frozenset(sub)
                best = max(best, fi[s | B] / fi[s])
        imp.append(conf - best)
    return np.array(imp)


def filter_rules(df: pd.DataFrame, fi: dict, min_lift=1.1, min_imp=0.01) -> tuple[pd.DataFrame, dict]:
    """Generated -> positively correlated (lift > min_lift; lift in (1, 1.1] on this data is
    mostly two very common answers co-occurring by chance) -> productive (improvement >
    min_imp). Returns survivors ranked by Kulczynski, plus counts after each step."""
    steps = {"generated": len(df)}
    df = df[df.lift > min_lift].copy()
    steps[f"positively correlated (lift > {min_lift})"] = len(df)
    df["improvement"] = improvement(df, fi)
    df = df[df.improvement > min_imp]
    steps[f"productive (improvement > {min_imp})"] = len(df)
    return df.sort_values(["kulc", "confidence"], ascending=False), steps
