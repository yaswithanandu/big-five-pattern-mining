"""Export everything the profiler demo needs to results/profiler_model.json:
item wording + reverse key, tertile cut-offs, score percentiles, one CBA model per trait
(trained on the same 80% split and tuned parameters as classify.py), the test macro-F1 of
each, and the top pure cross-trait association rules."""
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from cba import CBA
from data import (ITEM_TEXT, QUESTIONS, REVERSE_COLS, TRAIT_NAMES, TRAITS, cross_trait_item_mask,
                  item_names, load_raw, prepare)

import config

RES = config.RES
d = prepare(load_raw(config.DATA))
X, Y, S = d["X"], d["y"], d["scores"]
names = item_names()
cls = pd.read_csv(os.path.join(RES, "classification.csv"))

model = {"items": [{"code": q, "text": ITEM_TEXT[q], "reverse": q in REVERSE_COLS} for q in QUESTIONS],
         "item_names": names, "traits": [], "n_rows": int(len(Y)),
         "n_train_rows": int(round(0.8 * len(Y)))}
for t in TRAITS:
    row = cls[(cls.trait == t) & (cls.model == "CBA")].iloc[0]
    sup, conf = map(float, re.findall(r"sup=([\d.]+),conf=([\d.]+)", row.param)[0])
    y = Y[t].to_numpy()
    itr, _ = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
    m = cross_trait_item_mask(t)
    idx = np.flatnonzero(m)                                  # local -> global item index
    cba = CBA(sup, conf, 3).fit(X[itr][:, m], y[itr])
    best = cls[(cls.trait == t) & (cls.features == "likert")].sort_values("f1_macro").iloc[-1]
    model["traits"].append({
        "code": t, "name": TRAIT_NAMES[t],
        "cut_low": d["target_info"][t]["cut_low"], "cut_high": d["target_info"][t]["cut_high"],
        "percentiles": np.percentile(S[t], np.arange(0, 101)).round(2).tolist(),
        "cba": {"rules": [{"items": [int(idx[j]) for j in sorted(A)], "cls": int(c),
                           "conf": round(cf, 3), "sup": round(sp, 4)} for A, c, cf, sp in cba.rules],
                "default": int(cba.default), "n_cars": int(cba.n_cars),
                "minsup": sup, "minconf": conf, "test_f1": round(float(row.f1_macro), 3),
                "test_acc": round(float(row.accuracy), 3)},
        "best_model": {"name": best.model, "test_f1": round(float(best.f1_macro), 3)},
    })
    print(t, len(cba.rules), "rules")

top = pd.read_csv(os.path.join(RES, "rules_top_cross.csv"))
nm = {n: i for i, n in enumerate(names)}
parse = lambda s: [nm[x.strip()] for x in s.strip("{} ").split(",")]
model["assoc_rules"] = [{"A": parse(r.rule.split("->")[0]), "B": parse(r.rule.split("->")[1]),
                         "conf": round(r.confidence, 3), "lift": round(r.lift, 3),
                         "kulc": round(r.kulc, 3)} for r in top.itertuples()]
# raw (un-reversed) answers of held-out respondents: 3 samples for the page, 3000 for parity
q = d["q"]
raw = q.copy()
raw[REVERSE_COLS] = 6 - raw[REVERSE_COLS]
_, ite = train_test_split(np.arange(len(q)), test_size=0.2, random_state=42, stratify=Y["EXT"])
rng = np.random.default_rng(7)
pick = rng.choice(ite, 3000, replace=False)
parity = {"answers": raw.iloc[pick][QUESTIONS].to_numpy().tolist(), "pred": {}, "level": {}}
for k, t in enumerate(TRAITS):
    m = cross_trait_item_mask(t)
    tm = model["traits"][k]
    rules_ = [(frozenset(np.searchsorted(np.flatnonzero(m), r["items"])), r["cls"], 0, 0) for r in tm["cba"]["rules"]]
    c = CBA(); c.rules, c.default = rules_, tm["cba"]["default"]
    parity["pred"][t] = c.predict(X[pick][:, m]).tolist()
    parity["level"][t] = Y[t].to_numpy()[pick].tolist()
json.dump(parity, open(os.path.join(RES, "profiler_parity.json"), "w"))
# show the realistic range: first held-out respondents with 4, 3 and 2 of 5 traits predicted right
hits = sum(np.array(parity["pred"][t]) == np.array(parity["level"][t]) for t in TRAITS)
chosen = [int(np.flatnonzero(hits == h)[0]) for h in (4, 3, 2)]
model["samples"] = [{"label": f"Held-out respondent {'ABC'[i]}", "answers": parity["answers"][r]}
                    for i, r in enumerate(chosen)]
print("match distribution over 3000 held-out respondents:", np.bincount(hits, minlength=6).tolist())
json.dump(model, open(os.path.join(RES, "profiler_model.json"), "w"), separators=(",", ":"))
print("bytes", os.path.getsize(os.path.join(RES, "profiler_model.json")))
