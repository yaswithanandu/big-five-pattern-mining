"""Phase 4 — Traditional classifiers vs CBA, predicting each trait's tertile class
(Low / Moderate / High) from the OTHER four traits' answers (no target leakage).

Feature views
  likert : 40 reverse-scored Likert answers (1..5)        -> DT, NB, kNN
  items  : 80 binary High/Low items (same as ARM input)   -> DT(items), CBA
Split: 80/20 stratified, seed 42. Hyper-parameters picked on a 20% validation slice
of the training set (macro-F1). A 'leaky' row (own-trait items) is an upper bound.
Output: results/classification.csv, results/confusion.json, results/cba_rules.txt
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from cba import CBA
from data import (TRAITS, cross_trait_columns, cross_trait_item_mask, item_names,
                  load_raw, prepare)

import config

RES, SEED = config.RES, config.SEED


def tune(make, grid, Xtr, ytr):
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.2, random_state=SEED, stratify=ytr)
    scores = {g: f1_score(yv, make(g).fit(Xa, ya).predict(Xv), average="macro") for g in grid}
    return max(scores, key=scores.get)


def evaluate(name, view, model, Xtr, ytr, Xte, yte, trait, param=None):
    t = time.perf_counter()
    model.fit(Xtr, ytr)
    p = model.predict(Xte)
    sec = time.perf_counter() - t
    auc = np.nan
    if hasattr(model, "predict_proba"):
        auc = roc_auc_score(yte, model.predict_proba(Xte), multi_class="ovr", average="macro")
    row = {"trait": trait, "model": name, "features": view, "param": param,
           "accuracy": accuracy_score(yte, p),
           "precision_macro": precision_score(yte, p, average="macro", zero_division=0),
           "recall_macro": recall_score(yte, p, average="macro"),
           "f1_macro": f1_score(yte, p, average="macro"), "auc_macro": auc, "seconds": sec}
    print(f"  {name:<16} {view:<6} F1={row['f1_macro']:.3f} acc={row['accuracy']:.3f} "
          f"param={param} ({sec:.1f}s)", flush=True)
    return row, confusion_matrix(yte, p, labels=[0, 1, 2]).tolist()


def main(path):
    d = prepare(load_raw(path))
    q, X, Y = d["q"], d["X"], d["y"]
    names = np.array(item_names())
    rows, cms, rules_txt = [], {}, []
    for trait in TRAITS:
        print(trait, flush=True)
        y = Y[trait].to_numpy()
        idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.2,
                                          random_state=SEED, stratify=y)
        ytr, yte = y[idx_tr], y[idx_te]
        L = q[cross_trait_columns(trait)].to_numpy()
        im = cross_trait_item_mask(trait)
        B = X[:, im]
        Ltr, Lte, Btr, Bte = L[idx_tr], L[idx_te], B[idx_tr], B[idx_te]

        depth = tune(lambda g: DecisionTreeClassifier(max_depth=g, random_state=SEED),
                     [4, 6, 8, 10, 12], Ltr, ytr)
        k = tune(lambda g: KNeighborsClassifier(n_neighbors=g), [15, 35, 75, 151, 301], Ltr[:30000], ytr[:30000])
        kcap = min(len(ytr), config.KNN_MAX_TRAIN)            # kNN cost grows with train x test
        models = [
            ("DecisionTree-CART", "likert", DecisionTreeClassifier(max_depth=depth, random_state=SEED), depth),
            ("DecisionTree-C4.5", "likert", DecisionTreeClassifier(criterion="entropy", max_depth=depth, random_state=SEED), depth),
            ("NaiveBayes-Cat", "likert", CategoricalNB(min_categories=6), None),
            ("NaiveBayes-Gauss", "likert", GaussianNB(), None),
            ("kNN", "likert", KNeighborsClassifier(n_neighbors=k), k),
        ]
        for name, view, m, prm in models:
            cap = kcap if name == "kNN" else len(ytr)
            r, cm = evaluate(name, view, m, Ltr[:cap], ytr[:cap], Lte, yte, trait, prm)
            r["train_rows"] = cap
            rows.append(r); cms[f"{trait}|{name}|{view}"] = cm

        depth_b = tune(lambda g: DecisionTreeClassifier(max_depth=g, random_state=SEED),
                       [4, 6, 8, 10, 12], Btr, ytr)
        r, cm = evaluate("DecisionTree-CART", "items",
                         DecisionTreeClassifier(max_depth=depth_b, random_state=SEED),
                         Btr, ytr, Bte, yte, trait, depth_b)
        rows.append(r); cms[f"{trait}|DecisionTree-CART|items"] = cm

        sup, conf = tune(lambda g: CBA(minsup=g[0], minconf=g[1], max_len=3),
                         [(0.01, 0.4), (0.01, 0.5), (0.02, 0.4), (0.02, 0.5)], Btr, ytr)
        cba = CBA(minsup=sup, minconf=conf, max_len=3)
        r, cm = evaluate("CBA", "items", cba, Btr, ytr, Bte, yte, trait, f"sup={sup},conf={conf},len<=3")
        r["n_cars"], r["n_rules"] = cba.n_cars, len(cba.rules)
        rows.append(r); cms[f"{trait}|CBA|items"] = cm
        rules_txt += [f"== {trait}: {cba.n_cars} CARs -> {len(cba.rules)} rules after M1 pruning"]
        rules_txt += cba.describe(list(names[im]), top=10) + [""]

        own = ~im                                         # leakage upper bound
        r, cm = evaluate("DecisionTree-CART", "LEAKY", DecisionTreeClassifier(max_depth=depth, random_state=SEED),
                         q[[c for c in q.columns if c.startswith(trait)]].to_numpy()[idx_tr], ytr,
                         q[[c for c in q.columns if c.startswith(trait)]].to_numpy()[idx_te], yte, trait, depth)
        rows.append(r); cms[f"{trait}|DecisionTree-CART|LEAKY"] = cm

    os.makedirs(RES, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "classification.csv"), index=False)
    json.dump(cms, open(os.path.join(RES, "confusion.json"), "w"), indent=1)
    open(os.path.join(RES, "cba_rules.txt"), "w").write("\n".join(rules_txt))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else config.DATA)
