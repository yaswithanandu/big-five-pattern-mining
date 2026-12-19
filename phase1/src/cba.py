"""Phase 3 — CBA: Classification Based on Associations (Liu, Hsu & Ma, 1998).

CBA-RG: mine class association rules (CARs) A -> c, A a set of feature items,
        sup(A ∪ c) >= minsup*N (global, as in CBA), conf >= minconf, |A| <= max_len.
        Implemented per class with ECLAT on that class's rows (vertical bitsets).
CBA-CB (M1): sort by precedence (conf desc, sup desc, |A| asc); walk the list, keep a rule
        only if it correctly classifies >= 1 still-uncovered training case, then remove ALL
        cases it covers; after each kept rule record default class (majority of the rest)
        and total errors; finally cut the list at the minimum-total-error rule.
"""
from __future__ import annotations

import numpy as np

import fim


def _bits(col: np.ndarray) -> int:
    return int.from_bytes(np.packbits(col, bitorder="little").tobytes(), "little")


class CBA:
    def __init__(self, minsup=0.01, minconf=0.5, max_len=3):
        self.minsup, self.minconf, self.max_len = minsup, minconf, max_len

    # ------------------------------------------------------------------ CBA-RG
    def mine_cars(self, X: np.ndarray, y: np.ndarray) -> list[tuple]:
        N = len(y)
        mc = int(np.ceil(self.minsup * N))
        tids = [_bits(X[:, j]) for j in range(X.shape[1])]
        cars = []
        for c in np.unique(y):
            ruleitems = fim.eclat(X[y == c], mc, max_len=self.max_len)   # sup(A ∪ c)
            for A, sAc in ruleitems.items():
                t = -1
                for j in A:
                    t &= tids[j]
                sA = t.bit_count()
                conf = sAc / sA
                if conf >= self.minconf:
                    cars.append((A, int(c), conf, sAc / N))
        # precedence: conf desc, support desc, shorter antecedent first
        cars.sort(key=lambda r: (-r[2], -r[3], len(r[0]), sorted(r[0])))
        return cars

    # ------------------------------------------------------------------ CBA-CB (M1)
    def fit(self, X: np.ndarray, y: np.ndarray):
        X = X.astype(bool)
        cars = self.mine_cars(X, y)
        self.n_cars = len(cars)
        N = len(y)
        tids = [_bits(X[:, j]) for j in range(X.shape[1])]
        cls = {int(c): _bits(y == c) for c in np.unique(y)}
        remaining = (1 << N) - 1
        kept, rule_err, history = [], 0, []
        for A, c, conf, sup in cars:
            if remaining == 0:
                break
            t = remaining
            for j in A:
                t &= tids[j]
            if t == 0:
                continue
            correct = (t & cls[c]).bit_count()
            if correct == 0:
                continue
            rule_err += t.bit_count() - correct
            remaining &= ~t
            counts = {k: (remaining & v).bit_count() for k, v in cls.items()}
            default = max(counts, key=counts.get)
            def_err = remaining.bit_count() - counts[default]
            kept.append((A, c, conf, sup))
            history.append((rule_err + def_err, default))
        if not kept:                                   # degenerate: majority classifier
            self.rules, self.default = [], int(np.bincount(y).argmax())
            return self
        cut = int(np.argmin([h[0] for h in history]))
        self.rules = kept[:cut + 1]
        self.default = history[cut][1]
        self.train_errors = history[cut][0]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = X.astype(bool)
        pred = np.full(len(X), -1, dtype=int)
        for A, c, _, _ in self.rules:
            free = pred == -1
            if not free.any():
                break
            m = free & X[:, list(A)].all(axis=1)
            pred[m] = c
        pred[pred == -1] = self.default
        return pred

    def describe(self, names: list[str], labels=("Low", "Moderate", "High"), top=10):
        out = []
        for A, c, conf, sup in self.rules[:top]:
            ante = ", ".join(names[j] for j in sorted(A))
            out.append(f"{{{ante}}} -> {labels[c]}  (conf={conf:.3f}, sup={sup:.3f})")
        out.append(f"default -> {labels[self.default]}")
        return out
