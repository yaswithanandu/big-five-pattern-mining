"""Mine rules on the full cleaned data, filter them, and export report tables.
Output: results/rules_top_cross.csv, rules_top_within.csv, rules_misleading.csv,
        rules_filter_steps.csv"""
import os

import numpy as np
import pandas as pd

import fim
import rules
from data import describe_item, item_names

import config

RES = config.RES
MINSUP, MINCONF, MAXLEN = 0.15, 0.6, 3

X = np.load(config.XPATH)
N, names = len(X), item_names()
fi = fim.eclat(X, fim.min_count(N, MINSUP), max_len=MAXLEN)
R = rules.generate_rules(fi, N, minconf=MINCONF, max_len=MAXLEN, names=names)
R = R[R.B.map(len) == 1]                                    # single-consequent rules
F, steps = rules.filter_rules(R, fi)

trait = lambda i: names[i][:3]
def kind(A, B):
    ta, tb = {trait(i) for i in A}, trait(next(iter(B)))
    if ta == {tb}:
        return "within-trait"
    return "mixed" if tb in ta else "cross-trait"     # cross: consequent trait not in antecedent


F["kind"] = [kind(A, B) for A, B in zip(F.A, F.B)]
cross = F[F.kind == "cross-trait"]
steps["within-trait"] = int((F.kind == "within-trait").sum())
steps["mixed (consequent trait also in antecedent)"] = int((F.kind == "mixed").sum())
steps["pure cross-trait"] = len(cross)
steps["pure cross-trait, balanced (IR < 0.3)"] = int((cross.ir < 0.3).sum())

F["rule_text"] = [" AND ".join(describe_item(names[i]) for i in sorted(A)) + "  =>  "
                  + describe_item(names[next(iter(B))]) for A, B in zip(F.A, F.B)]
cross = F[F.kind == "cross-trait"]
cols = ["rule", "rule_text", "support", "confidence", "lift", "kulc", "ir", "improvement", "chi2"]
cross.head(200)[cols].to_csv(os.path.join(RES, "rules_top_cross.csv"), index=False)
F[F.kind == "within-trait"].head(25)[cols].to_csv(os.path.join(RES, "rules_top_within.csv"), index=False)
# high confidence but ~independent: the response-bias trap
mis = R[(R.confidence >= 0.8) & (R.lift.between(0.95, 1.05))].sort_values("confidence", ascending=False)
mis.head(15)[["rule", "support", "confidence", "lift", "kulc", "ir"]].to_csv(
    os.path.join(RES, "rules_misleading.csv"), index=False)
pd.DataFrame(list(steps.items()), columns=["step", "rules"]).to_csv(
    os.path.join(RES, "rules_filter_steps.csv"), index=False)

pd.set_option("display.width", 200)
print(f"N={N} minsup={MINSUP} minconf={MINCONF} max_len={MAXLEN}  frequent itemsets={len(fi)}")
print(pd.DataFrame(list(steps.items()), columns=["step", "rules"]).to_string(index=False))
print("\nTop cross-trait rules:")
for _, r in cross.head(8).iterrows():
    print(f"  lift={r.lift:.2f} kulc={r.kulc:.2f}  {r.rule_text}")
print("\nMisleading (conf>=0.8, lift~1):\n", mis.head(5)[["rule", "confidence", "lift", "kulc", "ir"]].round(3).to_string(index=False))
